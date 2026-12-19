<!-- SPDX-License-Identifier: Apache-2.0 -->

# Can Direct Guard lower decode latency and beat Mooncake?

[Follow-up analysis of twelve matched replays](decode/README.md) separates the time spent on one-position rounds from the number of those rounds. It also tracks KV restores still pending at retirement.

**The input gate helped, but Direct Guard has yet to beat Mooncake consistently.** In the fresh six-block comparison gated Guard reached **214.14 vs 215.39 output tokens/s** (−0.58%, two wins). Median TPOT was essentially tied at **33.49 vs 33.53 ms**. There was a tradeoff before the first token. Dispatch p99 improved by 265 ms while readiness p99 worsened by 125 ms.

I would keep the sample callback and input gate, and use the finish rule on both stacks. The progress port did not improve serving. The separate NIXL experiment saved almost eight CPU cores per TP4 worker and won three of eight throughput comparisons against Mooncake across two deployments. It is an option for CPU cost. The evidence does not justify enabling it by default for latency.

![Throughput and median decode latency differences in paired replays](paired.svg)

**What the dots mean.** Each dot compares two fresh deployments on the same physical pair in one block. The top two rows use 14 pairs already published in [the earlier study](../IDLE.md). The new experiments comprise **96 live replays, 20,832 requests and 303,456 output tokens**. No simulated performance enters the comparisons.

The workload was one dependent GLM-5.3 NVFP4 trace at concurrency 32 on two aggregate TP4 GB200 replicas. Each run used vLLM 0.35.0, 10 GiB device KV and 8 GiB host KV per rank. Direct Guard bypasses the CPU primary. Native Mooncake Store uses the existing event adapter. The live router, workload, copy-only hint settings and bounded-wait rule matched within each stack comparison. Guard uses its peer-prefetch channel. The systems can route differently, transfer different amounts and allocate different staging buffers.

**Reading the tables.** Rate divides 3,161 outputs by wall time from the original client dispatch loop through final completion. Timing excludes startup and cache setup. Each run begins with empty KV. TPOT in milliseconds per token divides the time from first token to response completion by the remaining output count. The main column averages the 217-request median in each run. The next restricts this median to the 186 requests generating 16 tokens. Weighting pools all 2,944 post-first intervals. The p95 ranks requests by TPOT.

Both TTFT columns are seconds. Send starts at HTTP submission. Ready starts when dependencies are satisfied and includes the wait for a client slot. Each p99 is the third slowest observation in a run. The two observations may come from different requests, so their difference cannot estimate p99 queue time. All reported tail metrics average per-run percentiles.

## Does native polling matter?

Each Guard rank launches two NIXL agents. NIXL 1.5.2's Python wrapper sets the shared progress poll delay to zero. An idle UCX worker can repeatedly enter the kernel. We staged the same version-checked wrapper for both Guard modes. The event mode changes that delay to 1,000 µs for direct and standby agents. The backend drains and arms the worker before polling. An event can wake it immediately. The timeout provides a fallback and gives no bound on end-to-end latency. Both arms keep the sample callback, input gate, finish-aware scheduler and original Python progress code.

| Configuration | Cold prefill tok/s | Runs | Out tok/s ↑ | TPOT ↓ | 16 tokens | Weighted | p95 | Send p99 | Ready p99 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Guard · busy poll | 57,171 | 8 | 211.65 | 37.39 | 33.80 | 83.01 | 393.9 | 4.516 | 8.326 |
| Guard · event wait | 57,171 | 8 | 211.51 | 37.77 | 34.30 | 83.63 | 401.3 | 4.623 | 8.254 |
| Mooncake | 57,171 | 8 | 215.70 | 33.30 | 30.43 | 80.54 | 389.6 | 4.507 | 8.033 |

| Left minus right | Cold prefill tok/s | Mean Δ | 95% interval | Left wins | Flip p | Left first | Right first |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Wait vs Mooncake · tok/s | 57,171 | −4.19 | [−9.54, +0.33] | 3/8 | 0.195 | −6.99 | −1.40 |
| Wait vs Mooncake · ms | 57,171 | +4.47 | [+1.71, +7.37] | 2/8 | 0.031 | +3.12 | +5.82 |
| Wait vs poll · tok/s | 57,171 | −0.14 | [−6.01, +4.72] | 5/8 | 0.953 | −4.08 | +3.79 |
| Wait vs poll · ms | 57,171 | +0.38 | [−2.88, +3.37] | 3/8 | 0.812 | +1.15 | −0.40 |
| Poll vs Mooncake · tok/s | 57,171 | −4.05 | [−6.56, −1.26] | 1/8 | 0.031 | −4.51 | −3.58 |
| Poll vs Mooncake · ms | 57,171 | +4.09 | [+0.41, +7.12] | 2/8 | 0.078 | +5.08 | +3.10 |

We used four blocks on each of two new, disjoint replica pairs. A block ran sequentially on its assigned pair while the pairs ran concurrently. Each condition preceded each other condition twice per pair.

| Pair and control | Cold prefill tok/s | Δ tok/s | Rate wins | Δ TPOT ms | Δ send p99 s | Δ ready p99 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| X · wait vs Mooncake | 57,171 | +0.83 | 2/4 | +2.33 | +0.16 | +0.12 |
| X · wait vs poll | 57,171 | +3.65 | 3/4 | +1.22 | −0.02 | −0.22 |
| Y · wait vs Mooncake | 57,171 | −9.21 | 1/4 | +6.61 | +0.08 | +0.32 |
| Y · wait vs poll | 57,171 | −3.94 | 2/4 | −0.46 | +0.23 | +0.07 |

**The CPU saving was consistent.** Waiting reduced pre-run CPU by 7.93 cores per worker and active CPU by 7.93 cores (paired 95% interval for the active reduction, 7.89–7.99). Active kernel CPU fell by 5.85 cores. Every block showed a reduction. Every sampling window covered at least 98.8% of its target. Median TPOT and throughput did not improve over busy polling in the pooled comparison.

![CPU use and matched wall time with observed host waits](host.svg)

**Why X and Y differ.** With event waits, X averaged 215.50 vs 214.67 output tokens/s but won only two blocks. Y averaged 207.52 vs 216.73. The rank sampler found no migration waits on X. On Y it saw 301 worker samples with a migration wait on the event arm, 151 with busy polling and 11 on Mooncake. Every affected rank was rank 2 or 3. The same first-time startup cost could affect different arms because each host pair starts once. We include those blocks. X reused the physical hosts from the previous experiments with new pods. Y used two other hosts.

On Y, event mode took **662 ms longer per replay** than Mooncake. The [wall-time ledger](glm53-nap-wall.csv) assigns −22 ms to batch shape, +572 ms to time beyond that fit and +112 ms outside the average worker timeline, including unequal finish times. Intervals containing a sampled long migration wait accounted for 282 ms of the 572 ms. These overlapping measurements do not identify which pages moved or establish the speedup from preventing migration. X gained 58 ms of wall time despite an 86 ms larger residual. Differences in batch shape and the final drain outweighed the residual there.

The diagnostic fits separate least-squares models to prefill and one-position intervals using the other three Mooncake runs on the same deployment. Features include batch size, context, prefill positions and adjacent transfer activity. The absolute residual on held-out Mooncake replays reached 72 ms. The migration component charges an entire retirement interval when a rank logs a migration wait during a long off-CPU sample. This can include work unrelated to the wait. Every comparison above retains all 24 replays.

## Do Python progress notifications help?

The [#263](https://github.com/ai-dynamo/kvcr/pull/263) port makes active waits interruptible and reuses peer-region validation. [#264](https://github.com/ai-dynamo/kvcr/pull/264) adds a callback that wakes the owner to poll for completions. The port retains periodic deadlines. We counted 1,531 owner and 3,491 background signals on the 48 rank runs. This is a joint test on the independent hint branch. It cannot distinguish the two changes. The native NIXL timeout remained zero.

| Configuration | Cold prefill tok/s | Runs | Out tok/s ↑ | TPOT ↓ | 16 tokens | Weighted | p95 | Send p99 | Ready p99 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Gated Guard | 57,171 | 6 | 214.14 | 33.49 | 30.69 | 80.31 | 391.0 | 4.398 | 8.205 |
| Guard + progress port | 57,171 | 6 | 213.87 | 36.02 | 33.11 | 83.52 | 400.9 | 4.528 | 8.194 |
| Mooncake | 57,171 | 6 | 215.39 | 33.53 | 30.82 | 79.03 | 386.6 | 4.663 | 8.080 |

| Left minus right | Cold prefill tok/s | Mean Δ | 95% interval | Left wins | Flip p | Left first | Right first |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Port vs Mooncake · tok/s | 57,171 | −1.52 | [−4.83, +1.98] | 2/6 | 0.375 | −2.26 | −0.79 |
| Port vs Mooncake · ms | 57,171 | +2.49 | [+0.86, +4.12] | 1/6 | 0.062 | +2.36 | +2.61 |
| Port vs gated · tok/s | 57,171 | −0.27 | [−2.25, +1.62] | 3/6 | 0.844 | +0.77 | −1.32 |
| Port vs gated · ms | 57,171 | +2.52 | [−0.86, +5.64] | 1/6 | 0.219 | +0.39 | +4.65 |
| Gated vs Mooncake · tok/s | 57,171 | −1.25 | [−4.10, +1.38] | 2/6 | 0.406 | −0.82 | −1.68 |
| Gated vs Mooncake · ms | 57,171 | −0.04 | [−3.87, +4.62] | 3/6 | 1.000 | −2.02 | +1.94 |

The port increased median TPOT by 2.52 ms versus gated Guard, with 2.12 ms of that difference in steps processing at least 4,096 prompt positions. It lost five of six median comparisons against both controls. The paired interval against gated Guard includes zero. A faster wakeup in isolation does not ensure that a decode escapes a long prefill step. Gated Guard alone had a 1.28 ms disadvantage in token-weighted TPOT against Mooncake despite the close request medians.

[#265](https://github.com/ai-dynamo/kvcr/pull/265) was checked separately. Its advisory probe reports piece availability. A hit need not cover a full fetch, and a miss can still be followed by a successful framework delivery. Direct Guard already requires a source-confirmed answer with generation and expiry checks. We kept this probe out of the live path.

## How we selected the Guard configuration

### Protect model inputs and let short decodes finish

Bulk host-to-device restores and small model inputs share a copy path. The **input gate** records a CUDA event after input preparation and before graph execution on an eligible step. The independent reader waits on that event just before bulk submission. The model does not wait for the reader. Only certified one-position steps without earlier multi-token work awaiting retirement qualify. Existing ownership, overwrite and completion checks remain.

The **partner rule** can hold a restored short suffix to batch it with another arriving restore. The **finish rule** adds one reason to wait when the partner check fails. With at least five eligible decoders, no prefill chunk in progress and a healthy restore with 2–4,095 remaining positions, a decoder within the remaining wait budget of its requested limit can finish first. The request limit is known at admission. The scheduler has no future EOS or arrival information. Both reasons share one cap of three productive passes. A deferred target keeps its reservation and prevents repeated holds until released.

| Configuration | Cold prefill tok/s | Runs | Out tok/s ↑ | TPOT ↓ | 16 tokens | Weighted | p95 | Send p99 | Ready p99 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Partner · Guard | 57,171 | 6 | 211.74 | 41.41 | 37.39 | 85.52 | 404.3 | 4.604 | 8.311 |
| Partner · gated Guard | 57,171 | 6 | 213.39 | 37.89 | 34.62 | 82.20 | 387.4 | 4.675 | 8.198 |
| Partner · Mooncake | 57,171 | 6 | 214.67 | 34.82 | 31.96 | 80.49 | 394.4 | 4.512 | 8.199 |
| Finish · Guard | 57,171 | 6 | 212.59 | 37.15 | 32.42 | 81.76 | 393.3 | 4.872 | 8.181 |
| Finish · gated Guard | 57,171 | 6 | 214.79 | 35.12 | 32.17 | 80.36 | 394.4 | 4.621 | 8.100 |
| Finish · Mooncake | 57,171 | 6 | 215.62 | 32.59 | 29.71 | 79.93 | 408.7 | 4.433 | 8.161 |

| Left minus right | Cold prefill tok/s | Mean Δ | 95% interval | Left wins | Flip p | Left first | Right first |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Gated vs Mooncake, finish · tok/s | 57,171 | −0.83 | [−2.73, +1.48] | 2/6 | 0.562 | −0.54 | −1.12 |
| Gated vs Mooncake, finish · ms | 57,171 | +2.53 | [−0.80, +7.26] | 2/6 | 0.344 | −0.48 | +5.54 |
| Gate effect, finish · tok/s | 57,171 | +2.20 | [+0.11, +4.14] | 4/6 | 0.125 | +0.76 | +3.64 |
| Gate effect, finish · ms | 57,171 | −2.03 | [−6.58, +1.54] | 3/6 | 0.500 | −4.30 | +0.24 |
| Gate effect, partner · tok/s | 57,171 | +1.65 | [−2.13, +4.63] | 5/6 | 0.469 | +1.30 | +1.99 |
| Gate effect, partner · ms | 57,171 | −3.52 | [−5.09, −2.05] | 6/6 | 0.031 | −3.95 | −3.09 |
| Finish effect, ungated · tok/s | 57,171 | +0.85 | [−2.20, +3.88] | 4/6 | 0.656 | +3.34 | −1.64 |
| Finish effect, ungated · ms | 57,171 | −4.26 | [−8.10, −0.50] | 4/6 | 0.188 | −6.17 | −2.36 |
| Finish effect, gated · tok/s | 57,171 | +1.41 | [−0.25, +3.23] | 4/6 | 0.250 | +1.63 | +1.18 |
| Finish effect, gated · ms | 57,171 | −2.78 | [−5.46, +0.87] | 5/6 | 0.156 | −3.19 | −2.36 |
| Finish effect, Mooncake · tok/s | 57,171 | +0.95 | [−2.06, +3.97] | 4/6 | 0.656 | +3.16 | −1.26 |
| Finish effect, Mooncake · ms | 57,171 | −2.23 | [−5.66, +1.39] | 4/6 | 0.344 | −3.09 | −1.37 |

With the finish scheduler the gate improved Guard throughput by 2.20 output tokens/s. Median TPOT fell 2.03 ms. Mooncake also benefited from finish awareness. The gated Guard median was 35.12 ms with finish awareness versus 37.89 ms with the partner rule, so we carried the finish rule into fresh validation on every stack. Guard's mean TPOT was lower than Mooncake's in the selection blocks (94.35 vs 96.21 ms), but its median was 2.53 ms higher. Token weighting reduced the difference to 0.43 ms.

### Moving dispatch earlier

We first tried sending certified work when the forward graph was submitted, before sampling. It worsened median TPOT in five of six blocks against sample dispatch. We retained the sample callback for the later studies.

| Configuration | Cold prefill tok/s | Runs | Out tok/s ↑ | TPOT ↓ | 16 tokens | Weighted | p95 | Send p99 | Ready p99 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sample | 57,171 | 6 | 212.52 | 38.93 | 34.75 | 84.91 | 403.7 | 4.473 | 8.134 |
| Earlier dispatch | 57,171 | 6 | 213.14 | 40.99 | 37.02 | 84.29 | 392.7 | 4.188 | 8.123 |
| Mooncake | 57,171 | 6 | 213.78 | 35.46 | 33.04 | 82.29 | 393.3 | 4.473 | 8.166 |

| Left minus right | Cold prefill tok/s | Mean Δ | 95% interval | Left wins | Flip p | Left first | Right first |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Earlier vs Mooncake · tok/s | 57,171 | −0.64 | [−3.06, +2.34] | 2/6 | 0.750 | −0.64 | −0.64 |
| Earlier vs Mooncake · ms | 57,171 | +5.53 | [+4.35, +6.46] | 0/6 | 0.031 | +5.98 | +5.08 |
| Earlier vs sample · tok/s | 57,171 | +0.62 | [−1.54, +2.54] | 4/6 | 0.594 | −1.14 | +2.38 |
| Earlier vs sample · ms | 57,171 | +2.05 | [+0.08, +4.70] | 1/6 | 0.156 | +4.02 | +0.08 |

## Where the time went

**The 55 ms replay gap was already there before the final response started streaming.** In the six finish-rule crossover blocks with gated Guard, the last first token arrived 57.29 ms later than Mooncake's. The remaining drain was 2.61 ms shorter. Aggregate output rate follows the last completion, while TPOT gives each response a vote. A change that protects many decoders need not move that last completion.

**The gate removed one source of delay.** On consecutive one-position steps with a first restore of at least 180 pages, the median excess over the fitted Mooncake step time fell from 4.46 to 0.34 ms with finish awareness. Pooling the two scheduler rules, 100 of 116 gated decode intervals exceeding the fit by 3 ms still had a previous restore awaiting cleanup. With a new restore alone the count was 1 of 272. Cleanup includes host work. These host timestamps cannot isolate actual DMA or prove it caused the delay.

![Timing decomposition of request medians](timing.svg)

The colored segments attribute observed median differences. We match request keys, split each first-to-last interval by the scheduler retirements it spans and average each component's marginal contribution over all substitution orders (Shapley values). The blue segment includes steps with only one position per row, which may include a one-token prompt suffix. The prefill bins split at 4,096 prompt positions. Gaps and client residuals close the identity. In the gated finish comparison 1.80 of 2.53 ms accumulated while decode shared a step with multi-position prefill. Removing such a step would change downstream schedules. The decomposition makes no prediction about that intervention.

**Two smaller costs merit a separate test.** In 802 one-position intervals matched by width, with no nearby restore, the median excess on gated Guard was 0.32 ms. Consecutive 16,384-position prefills without an adjacent restore were slower on Guard in 35 of 36 block contrasts across the callback and scheduler studies. Their average excess was 1.78 ms under gated finish awareness. Those contrasts share controls. A useful next measurement is the model thread's wait for store completion before GPU page reuse, aligned to the actual device completion event. The CPU savings above leave the store path unresolved.

### CPU use per TP4 worker

| Stack | Cold prefill tok/s | Pre-run cores | Active cores | Kernel cores | Rank off CPU ms | Runnable delay ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Finish · gated Guard (crossover) | 57,171 | 8.14 | 14.70 | 7.04 | 250.61 | 3.58 |
| Finish · Mooncake (crossover) | 57,171 | 0.18 | 14.39 | 1.23 | 126.42 | 4.40 |
| Gated Guard (progress) | 57,171 | 8.14 | 14.71 | 7.08 | 251.77 | 2.80 |
| Guard + progress port (progress) | 57,171 | 8.14 | 14.69 | 7.05 | 248.61 | 3.93 |
| Mooncake (progress) | 57,171 | 0.18 | 14.38 | 1.23 | 124.51 | 2.96 |
| Guard · busy poll (NIXL) | 57,171 | 8.14 | 14.66 | 7.10 | 316.46 | 3.05 |
| Guard · event wait (NIXL) | 57,171 | 0.21 | 6.73 | 1.25 | 400.11 | 3.12 |
| Mooncake (NIXL) | 57,171 | 0.18 | 14.43 | 1.23 | 127.56 | 2.23 |

Pre-run cores subtract the four rank main threads from cgroup usage between 25 and 10 seconds before the measured schedule. Active and kernel cores are cgroup totals during serving. Rank columns average the four main threads. Off CPU excludes time runnable but waiting for a core. The native polling experiment requires at least 95% sampling coverage in each window.

### Remaining cache opportunity

| Configuration | Cold prefill tok/s | Mean TPOT | GPU busy | Reuse | Extra fresh | Width | Fresh skew | Preemptions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sample | 57,171 | 100.22 | 96.79% | 99.9935% | 149 | 8.04 | 20,373 | 2 |
| Earlier dispatch | 57,171 | 97.83 | 96.80% | 99.9870% | 299 | 8.13 | 19,755 | 2 |
| Mooncake | 57,171 | 98.51 | 96.26% | 99.9806% | 448 | 7.77 | 20,779 | 3 |
| Partner · Guard | 57,171 | 102.27 | 96.40% | 99.9935% | 149 | 8.03 | 21,035 | 0 |
| Partner · gated Guard | 57,171 | 96.32 | 96.83% | 99.9806% | 448 | 8.04 | 18,859 | 2 |
| Partner · Mooncake | 57,171 | 94.68 | 96.32% | 99.9806% | 448 | 7.98 | 11,029 | 1 |
| Finish · Guard | 57,171 | 96.83 | 96.19% | 99.9870% | 299 | 8.02 | 25,131 | 0 |
| Finish · gated Guard | 57,171 | 94.35 | 97.13% | 99.9806% | 448 | 7.99 | 14,293 | 0 |
| Finish · Mooncake | 57,171 | 96.21 | 96.26% | 99.9806% | 448 | 7.95 | 14,784 | 0 |
| Gated Guard | 57,171 | 96.43 | 96.51% | 99.9870% | 299 | 8.07 | 18,624 | 1 |
| Guard + progress port | 57,171 | 99.38 | 96.87% | 99.9870% | 299 | 7.93 | 12,075 | 2 |
| Mooncake | 57,171 | 94.26 | 96.69% | 99.9806% | 448 | 7.85 | 17,365 | 4 |
| Guard · busy poll | 57,171 | 98.03 | 96.26% | 99.9899% | 232 | 7.81 | 14,568 | 1 |
| Guard · event wait | 57,171 | 99.94 | 96.55% | 99.9903% | 224 | 8.02 | 13,568 | 1 |
| Mooncake | 57,171 | 95.02 | 96.34% | 99.9806% | 448 | 8.05 | 17,616 | 4 |

Each trace has 2,962,816 prompt positions. At least 659,200 require fresh computation. Reuse divides GPU plus external hits by the remaining 2,303,616. Extra fresh counts work above the compulsory count. Fresh skew is the absolute difference between replica fresh-position counts. Width divides post-first tokens by rounds with at least one such token across the two workers. Preemptions are totals. GPU busy is sampled activity and cannot establish arithmetic or bandwidth saturation.

At the measured cold pair rate of 57,171 fresh prompt positions/s the compulsory work alone equals 11.53 s, or about 274 output tokens/s if all other work were free. Cached-prefix attention, mixed batches, decode and imbalance all consume time. That optimistic conversion overstates the achievable output rate if those costs cannot be hidden. Both gated Guard and Mooncake with finish awareness in the selection comparison left about 448 extra fresh positions, only 7.8 ms at that rate. The 54.67 ms wall gap is too large to explain by additional misses on this accounting.

## Reliability and interpretation

Across the new studies the client checked the prompt signature, expected output length and normal completion on every request. We recorded 0 client errors, 0 failed rank keys and 0 initial credit mismatches. The 512 Guard rank shutdown records showed zero shared-reader misses. We checked rank-specific UCX RC transport, native 16-page DMA, shared host claims and per-owner submissions. One hash-selected owner stores each replicated MLA page. Four ranks read it from pinned host memory into their own reserved GPU pages. Physical storage deduplication still permits four host reads.

The gate covered 1,603 of 6,184 logged Guard restores across all configurations, including the ungated controls in the denominator. Finish decisions scheduled a decoder on 1,599 of 1,599 holds. Of 1,735 deferred targets, 1,724 entered on the release pass and 11 later. All preemptions count. The initial owner check missed two cases. A resumed prefill in the progress experiment offered 19 cached pages again and recomputed one page. In the NIXL test, two requests shared a 14-page prompt. The second hit 13 GPU pages and recomputed one. It submitted all 14 before the earlier owner's publication was visible according to the reconstructed timing. These repeats explain the discrepancies without changing the original traces. The inventory visibility times are inferred. The checks ledger separates cached repeats from recomputed pages.

**Output agreement.** Cells show identical first token / identical complete output. G is sample or gated control. U is earlier dispatch, gated reads, the progress port or native event waits, respectively. Each Guard run is matched to its block's Mooncake. The last column uses all distinct Mooncake pairs with the same rule and physical deployment.

| Test | Cold prefill tok/s | G vs Mooncake | U vs Mooncake | Mooncake repeats |
| --- | ---: | ---: | ---: | ---: |
| Callback | 57,171 | 81.0% / 11.9% | 79.6% / 9.8% | 79.9% / 10.4% |
| Crossover · finish | 57,171 | 80.2% / 12.9% | 81.6% / 10.6% | 80.9% / 11.3% |
| Crossover · partner | 57,171 | 81.4% / 12.0% | 81.4% / 12.4% | 81.2% / 11.1% |
| Progress | 57,171 | 80.5% / 12.7% | 81.0% / 12.4% | 80.9% / 12.4% |
| NIXL X | 57,171 | 81.8% / 13.5% | 82.5% / 12.0% | 82.0% / 12.1% |
| NIXL Y | 57,171 | 82.5% / 12.1% | 82.4% / 11.4% | 79.8% / 12.2% |

Live batching changes numerical results, including between Mooncake repeats. These comparisons check for gross disagreement. They do not prove numerical equivalence or model accuracy.

**Inference.** Each comparison averages per-block differences, resampling intact blocks with replacement for the equal-tail 95% percentile interval. Flip p enumerates all two-sided paired sign changes. Last columns split by which arm ran earlier. Higher throughput and lower TPOT are wins. The callback and progress studies used all six permutations. The crossover used every position once per condition across six blocks. The NIXL interval pools eight blocks. The two Guard arms occupied positions one, two and three in 3, 2 and 3 blocks each. Mooncake occupied them in 2, 4 and 2. The separate pair estimates show deployment sensitivity. These are descriptive results for one trace, with few blocks and multiple comparisons.

**Coverage.** Original clients were retained through local observer reconnects. A separate host migration monitor timed out during the crossover and covered only 30 of 72 worker windows. Missing burst counters are blank. That monitor is independent of client, scheduler and GPU logs. It covered 34 of 36 progress windows and all 48 NIXL windows. The rank-level wait sampler was separate and remained active.

## Reproduce the summaries

Run from this directory with Python 3.10 or newer. Plotting needs matplotlib. The checker recomputes the contrasts from the de-identified run ledgers and checks the timing components, block order and receipt counts.

```sh
python3 check_tpot.py
python3 plot_tpot.py --out .
```

The files use `tpot` for the callback study, `finish` for the scheduler crossover, `confirm` for the Python progress study and `nap` for the NIXL comparison. `immediate` and `paced` are the earlier controls. In the crossover, case prefixes U and S identify partner and finish. X and Y identify the two NIXL deployments. The last letter selects G, U or Z (Mooncake). The middle digit is the within-deployment block. The pooled NIXL ledger numbers the second deployment's blocks 5 through 8.

The [tested Guard baseline](https://github.com/Flasew/kvcr/commit/52f56a414f8046254525c9bd97e9fd4d464a1734) contains the finish rule and input gate. The progress integration and version-specific NIXL wrapper were separate experimental builds. Replaying the workload requires the external trace, router, model, pinned serving runtime and cluster harness. The ledgers contain aggregate metrics and client digests only.

To reproduce the opt-in NIXL intervention, run `python3 stage_overlay.py WORKER_DIR` in an environment containing the matching NIXL 1.5.2 cu13 wheel. Use a fresh private directory placed first on the Python path for that worker and its child processes. The helper verifies the two source file digests and writes a private wrapper. Installed libraries stay in place. Set `D35_NIXL_WAKE=all` for the experimental timeout or `off` for the comparison. Check the `D35_NIXL_WAKE` startup records on every direct and standby agent. `python3 check_overlay.py /path/to/nixl/src/api/python` tests the wrapper against that version's source with inert bindings.
