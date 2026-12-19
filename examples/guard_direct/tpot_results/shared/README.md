<!-- SPDX-License-Identifier: Apache-2.0 -->

# Does sharing store readiness events speed up GLM-5.3?

**It lowered median time per output token by 3.44 ms against Guard’s per-job events. Throughput was unchanged within uncertainty.** Native Mooncake still averaged 1.17 more output tokens/s than Guard with shared events. The 95% paired interval for Guard minus Mooncake was −2.89 to +0.45 tokens/s.

A single scheduler pass can ask several requests to store pages already written on the same CUDA stream. The [Guard implementation](https://github.com/Flasew/kvcr/commit/a68990d10c9b3363b9a083ae5a6e888b9c6aba28) can record one readiness event for that dispatch and notify the I/O thread once. The ownership, hazard checks, deposits and completion reports remain per job. G used the original per-job events. U set `D35_SHARED_STORE_EVENT=1` on the same build. Z used native Mooncake Store.

![Matched output throughput, median TPOT, send and ready TTFT by block](recovery.svg)

## Client results

Each value is a mean of 12 per-replay statistics. The cold prefill column counts fresh prompt positions per second across the pair. The output rate counts generated tokens per second. Time per output token (TPOT) excludes each request’s first token. Weighted TPOT divides total post-first-token time by 2,944 output tokens. We measured the 16-token subset separately to reduce variation due to response length.

| Configuration | Cold prefill/s | Output/s | Median ms | 16-token median ms | Weighted ms | p95 ms | Send p99 s | Ready p99 s | GPU busy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| G · Guard | 57,171 | 214.65 | 36.75 | 32.19 | 82.46 | 409.08 | 4.574 | 8.276 | 96.57% |
| U · Shared event | 57,171 | 214.51 | 33.30 | 30.73 | 81.55 | 402.41 | 4.266 | 8.212 | 96.42% |
| Z · Mooncake | 57,171 | 215.68 | 32.54 | 29.21 | 81.49 | 411.05 | 4.151 | 8.255 | 96.30% |

Send TTFT starts at HTTP submission. Ready TTFT starts when dependencies clear and includes waiting for a client slot. Each p99 is the third-slowest request on that clock. The requests can differ. Subtracting the p99s does not measure queueing time. For U minus Z, the paired interval was −250 to +505 ms for send and −128 to +30 ms for ready.

| Contrast | Cold prefill/s | Output/s change [95%] | Wins | Pair I | Pair K | Left first | Right first | Median TPOT change [95%] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| U − Z | 57,171 | −1.17 [−2.89, +0.45] | 5/12 | −0.70 | −1.64 | −2.00 | −0.34 | +0.76 [−1.02, +2.52] ms |
| U − G | 57,171 | −0.13 [−1.56, +1.27] | 6/12 | +0.87 | −1.14 | −1.11 | +0.84 | −3.44 [−5.32, −1.73] ms |
| G − Z | 57,171 | −1.03 [−2.09, +0.13] | 4/12 | −1.57 | −0.50 | −1.51 | −0.56 | +4.21 [+1.54, +7.12] ms |

The middle four columns are output tokens/s differences under the named condition. The primary contrast was U minus Z throughput. Its two-sided paired sign-flip p-value was 0.226. Intervals enumerate bootstrap resamples of six intact blocks within each pair. Repeated service on two host pairs and one trace does not establish generality across models or clusters. The other contrasts and endpoints are exploratory.

## What changed on the critical path

* **Fewer synchronization operations.** U recorded 4,740 events for 11,232 rank stores, a 57.8% reduction against one per store. It launched 3,772 wait tasks. G recorded 11,264 events and launched 7,797 wait tasks. U had a lower median TPOT than G in ten blocks. The weighted change of −0.91 ms [−2.50, +0.72] was much smaller. Individual requests can finish earlier while batch shape or a different request still determines the final response.
* **Very little remaining prefix work.** Reuse of the 2,303,616 potentially reusable prompt positions averaged 99.990% for G, 99.987% for U and 99.981% for Z. At the cold reference, recovering the average 299 extra fresh positions on U would save about 5.2 ms if fully exposed at that rate. U’s measured client wall deficit averaged 81.6 ms. The cold conversion ignores contention and batching and is only a scale comparison.
* **A repeatable delay after restores.** In [one-position rounds](rounds.csv) following asynchronous KV admission, the duration weighted by post-first outputs averaged 12.81 ms on U and 11.49 ms on Z. The duration term raised weighted TPOT in all 12 blocks. Those rounds differ in context, width and transfer overlap. This observation motivates timing copy progress, input submission and cleanup separately.
* **First use matters.** The [rank sampler](front.csv) found process waits only in the first trial on each deployment, I1G and K1U, during the first 0.88 s of service. All 72 worker logs contained three Triton JIT warnings. The counters cannot identify which operation blocked a rank. Removing the entire first block on both pairs changes U minus Z to −0.20 output tokens/s with 5/10 wins. All first trials remain in the primary result.

## Scope and checks

Each replay started fresh vLLM 0.35.0 engines and empty caches on two aggregate TP4 GB200 replicas. Each rank had 10 GiB of GPU KV and 8 GiB of host KV. The identical finish-aware bounded-wait scheduler allowed up to three productive passes. All arms kept the original live router, 32 concurrent clients at most, 217 dependent requests, 2,962,816 prompt positions, 659,200 compulsory positions and 3,161 output tokens. Guard kept the copy-only prefetch hints, UCX RC, one owner per replicated MLA page, gated post-sample submission and two rolling 16-page DMA windows. Model initialization and warmup were outside the client timer. Each pair ran each permutation of G, U and Z once.

All 7,812 primary requests completed. The audit found zero initial credit mismatches, failed Guard rank keys, failed receives or shared-reader misses. There were two preemptions on G, one on U and zero on Z. Ordered owner reconstruction found four re-offers on G and five on U, including one recomputed page on U. Replaying the receipts against the archived source reproduced the 36 ledgers, all 48 Guard worker owner reconstructions and the per-worker activation checks.

First-token and whole-output agreement against same-block Mooncake was 80.53% and 11.83% for G, 81.80% and 11.60% for U. Same-host Mooncake repeats matched at 81.94% and 11.49%. Different live batch orders produce divergent sequences. These checks can reveal gross drift but cannot establish numerical equivalence or validate individual KV values.

**Interrupted deployment.** Kubernetes terminated one worker during initialization of J2U, before client measurement. [Four prior J replays](supplement.csv) remain separate. Including J1 as a thirteenth complete block changes U minus Z to −1.39 tokens/s and G minus Z to −1.12. J2Z measured 215.51 tokens/s and has no matched Guard run. The replacement pair K ran all six orders on fresh pods, with the same source and settings. Its first replica reused one of J’s physical hosts. K and I used four distinct hosts. One replacement host already met the staging balance threshold. Its immutable shards were verified in place without an extra cache rewarm.

[Per-replay results](endpoints.csv) · [Paired effects](contrasts.csv) · [Job counts and agreement](summary.csv) · [Counter definitions](METHODS.md) · [Prior decode analysis](../decode/README.md)

Run `python3 -B check_series.py` with NumPy to verify the published arithmetic and event counters. The private prompts and worker logs are excluded.
