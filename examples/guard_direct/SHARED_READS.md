<!-- SPDX-License-Identifier: Apache-2.0 -->

# Four readers of one Guard page

The [larger same-scheduler study](PARITY.md) follows up with per-owner store suppression and adjusted copy timing. It includes 12 fresh pairs and the full tuning ledger. This page preserves the earlier baseline.

This experiment targets GLM-5.3 aggregate serving with vLLM 0.35 on a single TP4 group per replica. MLA replicates the same payload on the four GPUs. Keep one host slot for the group, owned by the existing hash-selected Guard rank. Change how the GPUs restore it.

* The existing direct path calls `deliver` on the owner, then redistributes the page via a private NCCL group. A post-forward fence protects the order of NCCL collectives. Finishing the owner read early still leaves the exchange on the critical path.
* With `D35_READERS=1`, the owner calls `fetch` on local keys to obtain claims. Every rank reads the same pinned files into its own reserved GPU blocks with `swap_blocks_batch`. No second host cache or custom GPU peer transport is involved. This spends up to four times the host read traffic per restored page.

## What changed in the benchmark

With the bounded batching rule below, Direct Guard won **four of four** matched replays against stock Mooncake. The tradeoff was a higher p99 from HTTP send. **Giving Mooncake the same batching rule reversed the result** in both follow-ups. The improvement over the existing stack comes chiefly from batching short prefills. There is no evidence here that Guard moves KV faster than Mooncake.

| Study and serving stack | Runs | Cold prefill tok/s | Output tok/s | Send p99 | Ready p99 | Median TPOT |
|---|---:|---:|---:|---:|---:|---:|
| Shared reads study · stock Mooncake | 4 | 57,171 | 209.88 | 4.839 s | 8.305 s | 46.3 ms |
| Shared reads study · Guard with one-step join | 4 | 57,171 | 208.47 | 4.211 s | 8.288 s | 44.3 ms |
| Main comparison · stock Mooncake | 4 | 57,171 | 207.60 | 3.954 s | 8.125 s | 44.4 ms |
| Main comparison · Guard with bounded wait | 4 | 57,171 | 212.66 | 4.316 s | 8.132 s | 38.2 ms |
| Same scheduler · Mooncake with bounded wait | 2 | 57,171 | 214.49 | 4.387 s | 8.387 s | 36.0 ms |
| Same scheduler · Guard with bounded wait | 2 | 57,171 | 209.06 | 4.656 s | 8.618 s | 39.6 ms |
| Earlier query study · Mooncake with bounded wait | 2 | 57,171 | 214.60 | 4.441 s | 8.335 s | 42.1 ms |
| Earlier query study · Guard with bounded wait and query ahead | 2 | 57,171 | 208.76 | 4.445 s | 8.228 s | 36.8 ms |

Each line is the arithmetic mean of per-run measurements. Compare adjacent rows within each study only. The main comparison used a balanced crossover on the same two hosts with a frozen implementation. The four advantages were 1.69%, 2.98%, 3.11% and 1.94%. The ratio of means gives **+2.44%**. Omitting any one pair leaves a lead of 4.56 to 5.57 output tokens/s. Four wins have one-sided sign-flip probability 0.0625 under exchangeability. Tuning used the same trace. Generalization is untested.

The main comparison averaged 94 versus 59.5 steps with 1 to 4,095 fresh prompt positions across the replicas. Average time charged to these steps dropped by 860 ms. Other intervals absorbed 500 ms of that saving, leaving 360 ms per replay. Reuse of eligible positions was 99.981% and 99.990%. Only 224 additional prompt positions were saved per replay, worth about 4 ms at the measured cold prefill rate. Pipelined intervals include overlapped work.

Send time to first token (TTFT) starts at HTTP dispatch. Ready TTFT starts when dependencies are satisfied and includes waiting for a client slot. Per-run p99 is the third largest of 217 observations for each clock. The requests at these ranks may differ. Time per output token (TPOT) measures time after the first token divided by the remaining token count, excluding one-token replies.

### Why the same-scheduler result matters

Guard lost 2.53% against Mooncake with the same batching rule. In those two pairs only 109 and 96 requests out of 217 landed on the same replica across arms. One Guard request needed a repeated restore after preemption. Timing, placement and transfer costs interact.

To reduce batch differences, compare decode-only steps in each pair with the same decode width and number of new restores, mean context within 2,048 tokens and restore size within 4,096 tokens. Greedily match the closest shapes without replacement using the sum of absolute differences divided by these tolerances. Only 30 of 91 Guard steps admitting restores had a match. Guard's median interval penalty was 2.24 and 1.50 ms in the two pairs. For 266 matched steps without new restores it was 0.33 and 0.06 ms. This is a small, selected sample. A restore can include waiting for other ranks. In one case 130.84 ms separated the first and last submissions and the job finished 14.59 ms later.

Starting queries earlier on the same hint stream lost both additional pairs against Mooncake using the same scheduler. That switch stays off in the main configuration.

### Replay and verification

Two GB200 TP4 replicas served GLM-5.3 NVFP4 revision `6e389189d564d9d3e4ea7fa284fe91f136d8ae2a` with FP8 MLA KV. Each replay started fresh engines. The timer spans the first client dispatch loop through the last completion, excluding model startup. At concurrency 32 the 217 dependent requests contained 2,962,816 prompt positions and 3,161 generated tokens. Both arms had 10 GiB of GPU KV and 8 GiB of host KV per rank. Mooncake pools host capacity and uses separate staging buffers. Guard partitions storage by owner. Physical KV budgets match while total footprints differ.

Stock Mooncake used the native Store connector with an event naming adapter, common instrumentation and default vLLM admission. The router score, hint settings and trace were held fixed. Only Guard uses the existing peer-prefetch mechanism. In the same-scheduler study both arms loaded identical batching code. Requests still routed live. Placement and actual transfer volumes could change from run to run.

Use `python3 examples/guard_direct/check_measurements.py` from the repository root to recompute all paired comparisons from [the run data](glm53_agg.csv). Labels are in execution order. Pilots and follow-ups are separate. Five interrupted launches lacked complete evidence, including one larger-chunk pilot with only a client result. They are excluded from the verified rows. The input trace SHA-256 was `7274d920237816799d36326463922a71c3566d1472202e5cb368606f20c1b05f`. Replay requires that external trace, client and cluster harness. The CSV contains metrics and ledger digests, without prompts or worker logs.

The main eight runs had no client errors, failed receive records or initial cache-credit mismatches. One Guard request was preempted and counted. Of 376 Guard load jobs, 305 used shared reads. The byte checks below use synthetic pages. Live first-token agreement was 82.1% across Guard and Mooncake runs and 82.9% across distinct Mooncake runs. These comparisons cannot establish exact generated-token equivalence.

## Safety and scope

Use `D35_OVERLAP=1` with the V2 runner. The scheduler marks only asynchronous batches with a real forward pass, disjoint destinations and no scheduled request that can read those pages. A batch containing any hinted job retains the original delivery and NCCL path. Synchronous and no-forward batches retain their normal submission timing.

Each rank opens the other three Guard files in the same private deployment, verifies their identities and geometry, and registers the data regions. The existing slot count does not change. Account separately for address mappings, pinning limits, descriptors and NCCL scratch. Do not run this between mutually untrusted processes.

For each eligible job, all owners hold public KVCR claims. An ordered per-rank executor exchanges job numbers, key digests, miss indicators and indices over Unix sockets. An owner miss cancels the entire job before the copy. Destination indices may differ by rank. The executor synchronizes its CUDA event and participates in an all-reader completion barrier before the owner releases any claims. The ordinary vLLM four-rank completion and failed-block accounting still apply.

An ambiguous DMA, a lost peer or mismatched metadata is fatal to the TP group. Shut down the entire group on failure. File mappings do not preserve slot claims across owner death. This example does not support restarting a single rank in place. A coordinated missing-page reply is different and follows normal recomputation handling.

## Reproduce the four-rank correctness check

Run on an idle TP4 host from the repository root with the dependencies in [the aggregate profile](AGGREGATE.md). This uses a separate 1 GiB per-rank test pool and synthetic packed pages. The live replay uses the model's actual page layout.

```bash
set -eu
export D35_RECEIPTS="$(mktemp -d)"
mkdir "$D35_RECEIPTS/src"
git archive HEAD src/kvcr examples/guard_direct | tar -xf - -C "$D35_RECEIPTS/src"
export D35_ROLE=agg D35_FAMILY=glm53 D35_N196=prefetch
export D35_READERS=1 D35_LOCAL_BATCH=1 D35_TP_BATCH=1
export D35_EARLY_READERS=1 D35_STRIPED_H2D=1
export DIRECT_CHECK_OVERLAP=1 DIRECT_MLA_SINGLE=1 DIRECT_RANK_NICS=1
export UCX_TLS=rc,cuda_copy VLLM_KV_CACHE_LAYOUT=BLHNC
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 -Bu "$D35_RECEIPTS/src/examples/guard_direct/run.py" --smoke
```

Require four ranks each reporting `DIRECT_BYTES_VERIFIED`, `DIRECT_MISSING_OWNER_VERIFIED` and `DIRECT_GATE_VERIFIED`, followed by `DIRECT_SMOKE_PASS`. Check the `shared_h2d_bytes` fields too. The smoke includes native fallback traffic. Larger exchange chunks are enabled in this smoke to cover that optional path.

## Live settings

Start from the isolated two-host setup in [AGGREGATE.md](AGGREGATE.md). These overrides replace the lower-pressure assumptions in that example. Use the same executable and fixed model revision on both workers. Use a new directory and engine for each replay.

```bash
export DIRECT_MLA_SINGLE=1 DIRECT_POOL_GIB_PER_RANK=8 DIRECT_WORKER_EVENTS=1
export DIRECT_RANK_NICS=1 DIRECT_SKIP_READY=1 D35_PLACE=1 D35_LOCAL_BATCH=1
export D35_FAST=0 D35_EARLY=0 D35_READY=0
export D35_PROBE=1 D35_OVERLAP=1 D35_READERS=1
export D35_JOIN_WINDOW=3 D35_SCAN_LOADS=1 D35_PARTNER=1
unset D35_TP_BATCH D35_NEXT_FENCE D35_SKIP_STORES D35_LOW_OWNER D35_QUERY_AHEAD
unset D35_MULTI_JOIN D35_EARLY_READERS D35_STRIPED_H2D
```

Use `--kv-cache-memory-bytes 10737418240`, `--max-num-batched-tokens 16384`, `--max-num-seqs 32`, `--freeze-gc-after-init` and `--scheduler-cls gd35.join.JoinScheduler`. Leave the maximum in-flight loads at the vLLM default. The instrumented comparison wraps the same join mixin with the shared timing probe. Publish worker-specific CPU events on the same topic as each worker's GPU events. Advertise 4 × 2,488 host slots per replica to the existing peer-fetch hint plugin. Preserve the peer prefetch setting and the 64-token hash and page size.

Read `DIRECT_JOB.requested` and `bytes` as owner accounting, not total bus traffic. For a successful shared job, sum the four `shared_h2d_bytes` fields for host-to-GPU payload. A GLM-5.3 page is 3,452,528 bytes on each GPU. The native path can include peer transfers and a separate collective.

## The bounded partner wait

An extra small prefill can consume a separate model launch. Waiting costs time as well, especially when it delays the next turn in a dependent conversation. The scheduler uses the native prefill throttle for at most three consecutive scheduling passes while at least five eligible decoders can run. It avoids running prefill chunks, paused scheduling, speculative decoding and failed, aborted or deferred loads. A pass is an admission decision. It has no fixed duration.

* Consider holders with 2 to 4,095 positions left. If a short suffix is ready and another is loading, hold while the ready suffixes total less than 4,096 positions. Release as soon as the trigger clears or the budget expires.
* If all holders are ready and the ordinary queue head fits in free GPU pages along with their suffixes, allow one pass to look for a load. During a hold, keep healthy short completed loads in the native holding queue, leaving their reservations intact. This lets the scheduler reach subsequent asynchronous loads before the first multi-token prefill would stop it. A pending short restore can justify another pass.
* With no ready holder, require a short local suffix at the ordinary queue head, enough free blocks and either a short pending load or evidence of a finishing request. A read-only GPU cache probe estimates the suffix. The next open pass still runs normal vLLM admission and transfer checks.

The rule reads neither future arrivals nor the trace. It changes admission timing, which can change subsequent queueing, routing and hit locations. The trigger only predicts an opportunity to share work. A hold does not guarantee a merge.

## Other experimental switches

The main comparison uses the three scheduler switches in the live settings above. The other options below were screened separately.

* `D35_NEXT_FENCE=1` moves the wait for gated jobs to the start of the next worker step, before a model collective. This can delay the scheduler's observation of completed restores.
* `D35_TP_BATCH=1` combines header and index uploads and increases the NCCL chunk from 8 to 32 pages per rank. Temporary scratch increases accordingly.
* `D35_SKIP_STORES=1` suppresses eligible redundant store offers under conservative capacity and publication checks. A withdrawal invalidates the optimization.
* With that setting, `D35_LOW_OWNER=1` places a single-copy GLM page on the rank selected by the low two bits of the router hash. Enable it on both aggregate replicas at fresh startup. Each `DIRECT_READY` receipt must show `mla_owner=last-hash-byte-mod4-v1`. The layout has a separate compatibility digest. The broadcast still carries every original hash to all ranks. Since only one source rank can own a matching key and KVCR rejects ambiguous hashes, the scheduler reserves one potential prefetch slot on that owner for each occurrence. It also counts distinct full keys from store offers, publications and hinted demand loads. Reaching any rank’s capacity restores the ordinary post-store fence. This bound assumes the paired launcher's fresh pools and exclusive hint traffic.
* `D35_QUERY_AHEAD=1` starts metadata checks at hinted arrival under the existing authorization, with at most one early recheck of transient responses.
* `D35_MULTI_JOIN=1` extends the one-step join to multiple ready short suffixes totaling less than 4,096 tokens.
* Without `D35_PARTNER=1`, `D35_JOIN_WINDOW` defers more broadly when eligible work is queued. Values from 1 to 4 require at least five eligible decodes. The scheduler switches use private vLLM 0.35 interfaces.
* `D35_EARLY_READERS=1` allows earlier CPU claims. With complete scheduler history and deferred frees, the scheduler can also certify disjoint GPU writes against all current and unretired model steps including zeroing and copy-on-write. An uncertified job keeps its event. The worker still checks outstanding GPU transfers. The smoke supplies a test certificate after a device sync and tests the worker side. Run `check_early_readers.py` separately for scheduler lifetime coverage.
* `D35_STRIPED_H2D=1` alternates host memory pools after up to four pages, starting on each GPU's own rank. This changes descriptor order only.
* `D35_READER_OFFSET_US` is a timing experiment for individual, certified post-sampling restores. On a batch with exactly one scheduled token per request, the worker starts host fetches immediately but waits until the offset from submission to enqueue the scatter. Values from 1 to 8,000 µs are supported. Zero disables the offset. The actor continues other work during the delay. This can delay a suffix even when no input copy competes for the device.
* `D35_READER_TRITON=1` selects a mapped-memory gather with `D35_READER_SMS` thread blocks. The default uses the kernel for every page. Set `D35_GATHER_PERCENT` to 40, 50 or 60 to divide a batch between a gather and a concurrent DMA. Batches below 16 pages use DMA alone. At 64 pages and above the split rounds to a 16-page boundary. The DMA stream waits for the gather before recording completion. Each owner retains every claim through the four-reader barrier. The two paths share physical CPU memory bandwidth.
