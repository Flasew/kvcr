<!-- SPDX-License-Identifier: Apache-2.0 -->

# GLM-5.3 aggregate serving with Direct Guard and Mooncake

**None of the completed comparisons demonstrated a repeatable throughput win for Guard.** In the closest complete comparison here, Guard averaged 212.47 output tokens/s versus 213.06 for Mooncake. Guard spent less time between asynchronous admission and resumption on matched requests and formed wider decode batches. Slower individual steps and an uneven finish across replicas consumed the advantage. I would keep the changes opt-in.

![Guard throughput relative to Mooncake in seven separate series](summary.svg)

These 118 live replays include 53 Guard versus Mooncake pairs and 12 additional Guard controls. One series stopped during startup after three completed pairs. Its values are shown separately. The [previous 12-pair result](PARITY.md) with the simpler stack was 214.31 versus 214.61 output tokens/s, a difference of −0.14%. Those replays are outside this count.

Direct Guard and Mooncake both reused **99.981%** of the reusable prompt positions in the primary study. Guard still took **344 ms longer** per replay. Skipping empty store scans and bounding metadata receives shortened the scheduler calls in quiet decode steps, with essentially no change in throughput.

## How to read the comparisons

Every run replays the same 217 requests with a concurrency limit of 32, 2,962,816 prompt positions and 3,161 generated tokens. Two aggregate TP4 GB200 workers run GLM-5.3 NVFP4 under vLLM 0.35.0. Each rank has 10 GiB of device KV and 8 GiB of host KV. The live router can place requests differently in different runs. We keep copy-only hints and the same scheduler with a three-pass wait limit. Both stacks start fresh for each replay. Loading, compilation and cache setup precede the timed window.

* **Output tokens/s** divides 3,161 by the wall time through the final response. Higher is better. **Cold prefill** is the measured reference for fresh prompt positions per second across both replicas. These are different units of work.
* **Send TTFT** starts at HTTP dispatch. **Ready TTFT** starts when dependencies allow a request to run, including time spent waiting for a client slot. Both end on the first token. Each p99 is the third slowest of 217 requests on that clock. The two p99s can select different requests, so subtracting them does not give the p99 queue time.
* **TPOT** divides time after the first token by the number of remaining tokens, omitting requests with just one token. Tables average per-replay values, including each replay's p99 and median TPOT. Preemptions are totals. GPU busy is sampled utilization. Reuse divides cached positions by the 2,303,616 positions beyond compulsory prompt work.

## Original deployments

Each deployment used two aggregate TP4 GB200 replicas. We ran all six orders of three configurations on each of two deployments, with fresh engines and a fresh cache for every replay. The 12 blocks include all stalls and preemptions. G is Guard with per-owner store suppression, TP4 shared readers and a 5 ms offset for eligible restore submissions. U adds the two CPU changes. Z is native Mooncake Store with the existing event adapter. The three stacks share the same three-pass scheduler.

| Stack | Cold prefill tok/s | Output tok/s | Send p99 | Ready p99 | Median TPOT | GPU busy | Reuse | Preemptions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| U · Guard with CPU changes | 57,171 | 210.61 | 4.494 s | 8.237 s | 38.71 ms | 96.12% | 99.981% | 0 |
| G · Guard control | 57,171 | 210.59 | 4.652 s | 8.231 s | 37.66 ms | 96.23% | 99.987% | 4 |
| Z · Mooncake | 57,171 | 215.49 | 4.567 s | 8.051 s | 36.38 ms | 96.49% | 99.981% | 1 |

The primary comparison U against Z was **−2.266%**. U won 3 of 12, with a 95% block bootstrap interval of −3.603% to −1.005% and a one-sided sign-flip p-value of 0.9968 for a Guard advantage. The two deployments gave −1.93% and −2.60%. U gave −2.20% when it ran before Z and −2.34% when it ran after Z. U against G was **+0.008%**, 8 of 12, interval −1.975% to +1.859%, p = 0.4954. The two switches were tested together.

### What the CPU changes saved

All 24 U replicas activated the store shortcut. They skipped 2,339 of 4,728 scans and 18,155 of 38,235 rows over the engine lifetimes. We verified bounded draining in the configuration and deployed source. It has no separate runtime counter. On quiet decode steps, the median of per-replay median scheduler calls dropped from 0.516 ms on G to 0.428 ms on U. Mooncake took 0.120 ms. Scheduling overlaps other work and the subset of quiet steps differs across runs.

Of 1,157 U loads, 1,146 used the shared reader. Only one TP owner stores each MLA host page. All four GPUs still need that page, so the readers copy from the same pinned host slot and retain the claim until the last reader finishes. We checked reliable-connected UCX over the assigned mlx5 NIC on all four Guard ranks per replica. U suppressed 151,807 redundant page offers and submitted 123,684 pages. These offer counts measure logical work. They do not measure link traffic.

### Why elapsed time grew

U and Z each computed 448 extra prompt positions on average above the 659,200 compulsory positions. G averaged 299 extra positions. Even eliminating all 448 saves only 7.8 ms at the cold reference. The run-level breakdown assigns 179 ms of the excess to decode-only intervals, 134 ms to short prefill intervals, 20 ms to larger prefills and 11 ms to other time. Guard had a mean decode width of 7.94 versus 8.11 and ran about eight more decode rounds. The same scheduler can form different batches when pages become available at different times.

A separate timing model fit on the other eleven Mooncake controls in each block attributes 30 ms to the observed batch shapes, 303 ms to slower intervals after that adjustment and 11 ms to time outside worker intervals. This is an alternative decomposition of the same 344 ms. The residual includes timing error, host pauses and work that the model does not capture.

Two hosts repeatedly compacted memory. We sampled a tensor-parallel rank waiting for page migration in 7 of 12 U runs, 6 of 12 G runs and 2 of 12 Z runs. At roughly 20 ms cadence the corresponding counts were 271, 296 and 29 replica samples. Each sample counts once even if multiple ranks waited. During the 62 of 72 replica windows with independent node counters, all 509 in-service wait samples fell within migration bursts. The node monitor started after the first runs. The thread samples span all runs.

Intervals with migration waits accounted for about 95 ms more adjusted time on U than on Z. This association cannot identify which pages moved, the process that initiated compaction or how much time is recoverable. We therefore kept this entire study and ran the same U and Z configurations on the other two hosts together.

## Selecting two hosts with no recent migration bursts

We paired the two hosts with no bursts during a 29-minute window, before seeing results from that new deployment. We kept the original U and Z code and ran all eight pairs in the frozen order, four with Guard first. Both replicas were sampled continuously. Three short bursts occurred on one host during the extended monitoring window. No burst intersected a measured service window, and the rank sampler observed no migration waits.

| Stack | Cold prefill tok/s | Output tok/s | Send p99 | Ready p99 | Median TPOT | GPU busy | Reuse | Preemptions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| U · Guard with CPU changes | 57,171 | 213.23 | 4.822 s | 8.228 s | 38.76 ms | 96.69% | 99.985% | 3 |
| Z · Mooncake | 57,171 | 214.60 | 4.562 s | 8.112 s | 34.78 ms | 96.41% | 99.981% | 2 |

Guard finished **0.642% behind** and won 3 of 8 pairs. The 95% paired bootstrap interval is −1.862% to +0.521%, with one-sided p = 0.8281 for an advantage. The change was −0.005% when Guard went first and −1.269% when it went second. Selection, elapsed time and other host differences confound the change from −2.266%. The host comparison makes a role for compaction plausible. It cannot assign the entire difference to compaction.

### Could better batching close the gap?

Here Guard already batched decodes more densely, averaging 8.00 versus 7.82, and ran 368.5 versus 377.4 decode rounds. Short prefills went the other way at 63.1 versus 59.1 steps. The fit on the other seven Mooncake runs valued Guard's batch shapes at 43 ms less. Adjusted interval times increased by 125 ms and other time by 12 ms, leaving a 93 ms loss after rounding. The largest adjusted difference was 69 ms in decode. With only 336 extra fresh prompt positions on Guard, more hits alone would save just 5.9 ms at the cold reference.

In the earlier 12 held-out pairs the rank main thread spent 336 ms blocked per Guard replay versus 124 ms for Mooncake, averaged over ranks. Guard's fraction of time blocked in sampled windows with no transfers was close to Mooncake's overall rate. This motivated testing work that the model thread repeats during transfers, including key partitioning, metadata work and waking the I/O actor. Blocking can overlap GPU work. Those 212 ms are not a wall-time prediction.

## Combined Guard changes

The [implementation](https://github.com/Flasew/kvcr/commit/73f40d14d2afe9a0e1cc0c09eaa1c610297badbe) leaves all four additions disabled by default. It preserves the earlier scheduler, prefetch hints, per-owner budget and reader fences. The local suite passed 263 CPU tests, including coverage of TTL boundaries, aliasing, in-flight block tables, a real eventfd wakeup and TP socket exchange with emulated CUDA.

* `D35_PACK_ONCE` validates lengths, keys and GPU pointers, then partitions by the low two hash bits once. The reader can reuse those ordered groups. This path requires the original low-byte owner and packed single-copy layout.
* `D35_LAZY_TABLES` captures fresh lists of integer GPU page IDs from vLLM 0.35. It delays scanning them until an early write needs certification. It keeps the same retirement horizon and includes zeroed pages and copy destinations.
* `D35_HOST_HITS` counts sources over contiguous accepted hit ranges in linear time. It still checks each key's status and expiry. It falls back to the original sweep for hints, gaps, overlaps and unsupported layouts. It grants no credit.
* `D35_READER_WAKE` uses the idle poller while the claimed exchange or offset timer owns progress. A new job, callback or metadata message can wake it. The timeout is capped at 2 ms. Unknown work keeps the earlier polling cadence. This study also turns on the existing `D35_IDLE_POLL` and `D35_STORE_WAKE` paths.

### Did reduced CPU work improve service?

Kubernetes terminated the second pod during engine startup for pair four. The client was still waiting for workers. The three completed pairs averaged 214.10 output tokens/s for Guard versus 214.22 for Mooncake, with one Guard win. Guard's p99 from send was 4.082 s versus 4.529 s. From readiness it was 8.166 s versus 8.021 s. The rank samples were saved on both replicas. The independent node monitor on the lost pod was unavailable. These six replays remain a separate, incomplete series with no confirmatory interval.

We retained the first worker and provisioned one new worker. Kubernetes placed the new pod on the same physical node as the lost worker. We verified and warmed its private checkpoint again. We then ran eight pairs from the start with new controls. The previous results do not enter the estimates below.

| Stack | Cold prefill tok/s | Output tok/s | Send p99 | Ready p99 | Median TPOT | GPU busy | Reuse | Preemptions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| U · Guard combined | 57,171 | 213.16 | 4.571 s | 8.169 s | 38.18 ms | 96.56% | 99.976% | 2 |
| Z · Mooncake | 57,171 | 215.62 | 4.672 s | 8.232 s | 33.92 ms | 96.68% | 99.981% | 0 |

The combined stack finished **1.138% behind**, 2 of 8 wins, paired interval −1.922% to −0.248%, one-sided p = 0.9766. Differences were −1.064% with Guard first and −1.212% with Mooncake first. Guard used the linear source tally in 672 of 756 calls. We checked all packed job counts against TP4 receipts and recorded 18,663 reader waits over 64 rank lifetimes.

Each Guard main thread averaged 8,236 scheduled CPU slices, down from 15,195 on the preceding complete comparison. Time blocked fell from 324 to 272 ms. This excludes time runnable on the CPU queue. The matched Mooncake values were 1,922 slices and 125 ms. Compaction returned on the newly staged host. We observed 74 samples with migration waits across two Guard replays and none in Mooncake service. These changes in host conditions rule out a clean before-and-after estimate of the CPU patch.

The mean 168 ms loss decomposes into 22 ms in predicted shape cost, 81 ms in adjusted intervals and 65 ms outside the averaged worker intervals. The latter includes imbalance between replicas. Guard used wider decode batches on average, 8.05 versus 7.97. The short prefill count was higher, 62.1 versus 59.5. A mean of 33.75 deferred passes and 37,383 metadata keys queried per replay made earlier local answers worth testing.

## Using recent local publications

The next experiment kept the combined configuration and added only `D35_PUBLISHED_LOOKUP=1` on Guard. Each pair still compares to a fresh Mooncake control. This is a direct comparison to Mooncake. The change from the preceding test is observational because there is no simultaneous Guard arm with this switch disabled.

An unhinted request can use a recent positive from complete local TP4 inventory for up to five seconds. A read cannot extend the original deadline. Pending queries, prior misses, hinted requests and incomplete owner sets stay on the original lookup path. A withdrawal, unsafe capacity, invalid clock or worker error disables the shortcut. All GPU loads still require real claims and transfer completion. The queue override stays off.

| Stack | Cold prefill tok/s | Output tok/s | Send p99 | Ready p99 | Median TPOT | GPU busy | Reuse | Preemptions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| U · Guard with local publications | 57,171 | 209.37 | 4.686 s | 8.434 s | 37.88 ms | 95.95% | 99.985% | 3 |
| Z · Mooncake | 57,171 | 213.96 | 4.730 s | 8.255 s | 34.86 ms | 96.38% | 99.981% | 5 |

Guard finished **2.142% behind**, winning 1 of 8 pairs. The 95% paired interval runs from −3.700% to −0.872%, with one-sided p = 0.9961 for a Guard advantage. Guard was 3.457% behind when it went first and 0.830% behind when second.

**Fewer queries did not buy fewer deferrals.** Guard served an average of 9,027 key observations locally across 70.5 requests per replay. All 16 Guard replica logs reported positive lookups and no disabling event or load failure. Guard sent 102 metadata queries covering 20,877 keys per replay, down from 152 and 37,383 in the preceding series. Recorded deferred steps rose from 33.75 to 46.38. The counts include repeated keys. Neither a key observation nor an avoided query constitutes a completed GPU load.

Host migration also intensified. We observed 354 rank-wait samples across five Guard replays and 33 across four Mooncake replays. The fitted batch mix favored Guard by 34 ms. Adjusted worker intervals cost an extra 331 ms and the remainder rose by 35 ms. Intervals containing migration waits accounted for 163 ms of the adjusted difference. The association cannot tell us what removing those waits would save. The lookup shortcut remains opt-in.

## Reducing interference between a restore and a small input

The model and the cache share the host-to-device copy path. A large restore can keep a small model input waiting even after the CPU submits it. In a separate four-GPU probe we placed a 64 KiB transfer at random offsets during a 256-page restore. For the slowest rank, the median time from issuing the small transfer on the host through synchronization was 6.06 ms with a single large restore batch. This includes enqueue time. Limiting the queue to two submissions of 16 pages brought it down to 1.71 ms. Four-rank wall time through completion of both the restore and the probe had medians of 10.46 ms and 10.30 ms respectively. Eight-page submissions reduced the small transfer delay further but increased the overall median to 12.82 ms.

The service comparison uses two new TP4 replicas and fresh controls. We returned to the combined Guard configuration with the 5 ms offset, disabled direct publication lookup and enabled `D35_READER_NATIVE=1` with `D35_DMA_WINDOW_PAGES=16`. The CPU submits pinned-memory DMA batches in C, waits for the earlier of the two outstanding batches before reusing its event and returns to Python after the final event. Ownership and completion checks stay in place.

| Stack | Cold prefill tok/s | Output tok/s | Send p99 | Ready p99 | Median TPOT | GPU busy | Reuse | Preemptions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| U · Guard with 16-page submissions | 57,171 | 210.95 | 4.301 s | 8.393 s | 39.86 ms | 96.62% | 99.990% | 1 |
| Z · Mooncake | 57,171 | 213.59 | 4.671 s | 8.336 s | 35.76 ms | 96.47% | 99.981% | 0 |

Guard was **1.238% behind** with 2 of 8 wins. The paired interval was −2.221% to −0.164%, one-sided p = 0.9727. The change was −0.642% with Guard first and −1.836% with Guard second. All 64 Guard rank shutdown records confirmed native submission and 16-page batches. The shared path restored 163,300 pages, each read by four GPUs. Send p99 was 370 ms lower. Ready p99 was 56 ms higher, and median TPOT rose by 4.10 ms.

Guard had the wider mean decode batch, 8.04 versus 7.72, and its fitted batch mix saved 40 ms. Yet adjusted worker intervals cost 211 ms more, including 130 ms more in decode. Other time added 15 ms, leaving a 186 ms gap. We saw 89 migration-wait samples on Guard and 10 on Mooncake. Intervals containing those waits contributed 57 ms of adjusted cost. The mean of the median decode intervals with a newly admitted restore was 12.31 ms for Guard and 11.11 ms for Mooncake. Even without a new admission those values were 11.55 and 10.85 ms. A submission from an earlier step can still be active.

### Does the shorter copy queue still need a timer?

The 5 ms offset was chosen with large DMA batches. Once smaller submissions limited the queue, the timer could itself be delaying useful work. We kept both hosts and the entire preceding configuration, setting only `D35_READER_OFFSET_US=0` on Guard. A transfer can proceed when claims, prior readers and the safety fence allow it. We planned six fresh pairs with balanced order to fit the remaining authenticated cluster window, including release. This compares Guard directly to Mooncake. The comparison with the previous eight pairs on the same hosts remains observational.

| Stack | Cold prefill tok/s | Output tok/s | Send p99 | Ready p99 | Median TPOT | GPU busy | Reuse | Preemptions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| U · Guard with 16-page submissions and no timer | 57,171 | 212.47 | 4.565 s | 8.184 s | 42.07 ms | 96.59% | 99.987% | 0 |
| Z · Mooncake | 57,171 | 213.06 | 4.662 s | 8.212 s | 34.99 ms | 96.31% | 99.981% | 1 |

Guard finished **0.280% behind** and won 2 of 6 pairs. The 95% paired interval was −1.042% to +0.582%, one-sided p = 0.7344. The change was −0.695% with Guard first and +0.138% with Guard second. The interval includes small gains and losses. These observations do not establish a throughput advantage or formal equivalence. Send p99 improved by 97 ms and readiness p99 improved by 28 ms. Median TPOT was 7.08 ms higher.

The 48 rank shutdown records confirmed the same submission mode and no job recorded a timer. The median time from first worker submission to last cleanup of a shared restore was **15.91 ms** across 558 jobs, compared with 20.85 ms in the preceding series. The median wait after claims and other prerequisites fell from 4.28 ms to zero. No rank migration waits were sampled in either arm in this series. Host conditions and request batches changed, so the difference in overall throughput between these series cannot be attributed to the timer alone.

### Where the remaining 43 ms went

Guard batched 8.18 decode positions per round versus 7.63, averaging 360.5 versus 386.0 rounds. It ran 64.2 versus 64.3 short prefill steps. In 89 matched restores the interval from asynchronous admission to the scheduler pass that resumed work averaged 107.41 ms for Guard versus 173.46 ms for Mooncake. This 66 ms difference uses admission as its starting point. Admission itself may occur at a different time relative to client dispatch. Yet the median decode interval on steps admitting a restore averaged 13.24 versus 11.22 ms. Without a new admission, the comparison was 11.37 versus 10.85 ms.

* The fitted batch mix favored Guard by 152 ms. Adjusted intervals cost 112 ms more, of which 93 ms was in decode. Together the mean of the two workers' retiring intervals favored Guard by 40 ms.
* The remainder through the last response cost Guard 83 ms more. To see why, sum the intervals in which each worker retired an output. The longer sum exceeds the two-worker mean by half the absolute difference between the sums. That difference from the mean averaged 123 ms on Guard and 63 ms on Mooncake. The other 22 ms came from the difference between wall time and the longer sum. This arithmetic separates unequal worker durations from other time. It does not establish a routing error or a measure of GPU idleness.

The same router can make different placements when completions arrive at different times. Even a system with faster restores and wider batches can take longer if some steps are more expensive and one replica finishes later. The highest-value measurement now is a synchronized trace of model input copies, KV DMA, CUDA graph execution, host waits and the final retirement on both replicas. That would distinguish a blocked model input from CPU scheduling or a late batch without changing the routing policy.

## Why faster restores did not guarantee faster service

![Matched restore timing and the components of whole-replay time](mechanisms.svg)

For each pair we matched requests with identical GPU and external prefix credits, on the same replica and with the same type of step when the restore began. We counted from the asynchronous admission to entry into the first scheduler pass that resumed the request. This includes waiting for the scheduler. Restricting the analysis to requests that landed in the same circumstances on both stacks selects a subset, so these differences are descriptive.

* For the combined stack, 129 matched restores resumed after **150 ms on Guard versus 176 ms on Mooncake** on average. Their average resumed batch contained 3.47 versus 3.42 multi-token prompt rows. This matched subset gives little support to the idea that earlier visibility necessarily fragments prefill.
* With the 16-page queue, 113 matches resumed after **141 ms versus 158 ms**. Resumed batch widths were 3.27 versus 3.46. More Guard restores resumed as the only short prefill in a step, 12.4% versus 5.3%. The wider decode batches still gave Guard a favorable overall fitted batch mix.
* Across all 757 Guard and 760 Mooncake async loads in the combined study, the scheduler saw 78.2% and 57.4% respectively as ready by the third pass. The aggregate result and the matched subset answer different questions. Requests overlap, so multiplying milliseconds saved by the request count greatly overstates the available wall-time saving.

We also checked whether the store actor made the model wait before reusing pages. Of 4,340 short nonempty rank stores in the combined study, just one recorded cleanup after the earliest possible reuse fence. That occurred during preemption. A later serialized actor marker shows at least 4,254 completions had already entered the queue before the possible fence. This evidence makes shorter polling for these stores a low priority. We did not measure the actual time the worker spent waiting on the queue.

### Decode time when restores span a scheduler boundary

**All 38 pairs showed a larger median decode penalty when a transfer spanned a scheduler boundary.** The effect survived a restriction to pure decode steps that admitted no new restore on either side. Guard also had a smaller excess on steps with no observed nearby transfer.

| Guard study | Cold pair prompt tok/s | Pairs | Spanning intervals matched | Median excess | Clear intervals matched | Median excess |
|---|---:|---:|---:|---:|---:|---:|
| Selected hosts | 57,171 | 8 | 61 / 61 | +6.09 ms | 1,133 / 1,144 | +0.35 ms |
| Combined changes | 57,171 | 8 | 54 / 54 | +4.76 ms | 1,157 / 1,172 | +0.36 ms |
| Local inventory | 57,171 | 8 | 62 / 62 | +5.36 ms | 1,229 / 1,243 | +0.34 ms |
| Native 16-page DMA | 57,171 | 8 | 86 / 86 | +6.03 ms | 1,107 / 1,124 | +0.47 ms |
| No timer | 57,171 | 6 | 28 / 28 | +4.95 ms | 817 / 835 | +0.33 ms |

We applied the same timing rule as in the previous comparison to the five complete follow-ups. For each Guard output-retirement interval, subtract the median in the paired Mooncake run at the same decode width. A control interval can be reused. For each category, take the median per pair and then the median across pairs. Counts show matched over eligible intervals. We exclude unmatched widths without imputing values.

A spanning interval has a shared restore in progress from at least 2 ms before to at least 3 ms after the scheduler entry starting the interval. For a shared load we count from the latest of claim acquisition, CUDA eligibility, intentional enqueue delay and preceding cleanup through last-rank cleanup. A clear interval has no recorded restore or store activity from 1 ms before entry through the next entry. Other steps are omitted from this contrast. The comparison uses CPU timestamps, not the start and end of a GPU copy. The Mooncake control has no comparable per-transfer receipts, so it can include transfers from prior steps.

**Causal limit.** Longer processing can itself extend the measured cleanup interval. Width matching leaves context, earlier work and host stalls uncontrolled. The width-matched penalties cannot be summed, converted to a throughput forecast or attributed uniquely to DMA. The result motivates collecting the actual model input, graph, large DMA and host completion timelines on both stacks. The no-timer arm has only 28 eligible spanning intervals, despite a consistent direction by pair. [Per-pair values](glm53-boundaries.csv)

## How much can cache hits still buy?

Only 659,200 positions require computation under perfect prefix reuse. At 57,171 fresh prompt positions/s, those positions would take **11.53 s**. Dividing the fixed output count by this interval gives **274.1 output tokens/s** with zero cost for decoding, cached context, dependencies, transfer or queueing. This is an optimistic compute reference. It is neither a measured oracle policy nor a guarantee that 274.1 is attainable.

The cache-hit margin is much smaller. On the combined stack, the mean 560 fresh positions beyond compulsory work correspond to **9.8 ms** at that rate. The measured deficit was **168 ms**. A better decision could still help by reducing stalls, avoiding contention or finishing the slower replica earlier. Increasing the number of reused positions has little room left on this trace.

## Reading the evidence

* **Comparisons.** The change is the ratio of arithmetic mean output rates minus one. Pair wins use the two raw rates. Intervals use 20,000 paired block resamples with replacement, stratified by deployment for the original 12 blocks. The one-sided reference enumerates all sign flips of paired differences for a Guard advantage. This assumes independent blocks and symmetry under the null. The orders were balanced and fixed. Shared hosts, drift and tuning on one trace limit generalization. The interrupted series is descriptive only. We keep the studies separate and do not select a winner by pooling them.
* **Timings.** We assign time between consecutive scheduler entries to the previously scheduled batch whose output retired. The two replica intervals are averaged. The remainder to the final response includes load imbalance and work outside the worker intervals. For each paired comparison the fit uses other Mooncake replays. Its residual includes both real slowdown and unmodeled effects. We cannot infer isolated device time or add concurrent per-request delays to estimate a speedup.
* **Checks.** We regenerated the prompt hashes and requested lengths, verified unique client ledgers and reconciled prompt work and external credits. Every measured replay used the same scheduler source. We checked per-rank UCX RC and owner counts on Guard, reconciled shared jobs and pages with all four reader shutdown records per worker and checked that service intervals did not overlap on the same pod. An initial startup of a6g failed before service and used the same manifest on retry. Where a local observer stopped we reattached to the original clients. No measured replay was replaced.
* **Output agreement.** In the combined study, matched Guard and Mooncake runs agreed on the first token for 80.7% of requests and on the entire output for 12.2%, averaged over eight pairs. Across the 28 pairs of Mooncake controls these rates were 80.0% and 12.2%. These checks do not establish accuracy, identical KV bytes or bitwise reproducibility.

### What the transfer audit could establish

We compared ordered transfer counts on each rank with a replay of the observed schedule and regenerated request keys. The simple assumption that only fresh prompt pages are offered once failed on several runs. We retained the failed comparisons and separately tested whether the observed schedule could explain the excess.

* a5g, w5u, e3u, t2u and t4u each had four additional page offers. A new 256-token GPU hit shared the first four pages with a sibling starting to compute after a 4,096-token restore. The same-step rule missed e7u. Its sibling was still decoding two passes later, when its first batch retired. Modeling four additional offers then accounted for that case.
* After preemption, a6g matched with seven pages offered again from a 448-token suffix. The e5u case needed a whole 233-page prompt offered again after a full external hit, preemption and full GPU resume.

These are post hoc explanations of counts. With these exceptions the modeled job order and per-rank page counts agree. The replay uses synthetic GPU positions and the logs lack per-job key digests. It cannot prove that the same keys or payloads were transferred. The exceptions affect the audit model only. They do not change the measured metrics.

### Reproduce the summaries

Run `python3 check_idle_results.py` with assertions enabled. It requires only the Python standard library. The public ledgers contain anonymous per-run summaries and source, plan and client digests. The script verifies consistency and reproduces the comparisons. Raw GPU logs, request payloads and host names remain private.

[Original deployments](glm53-idle.csv) · [Selected hosts](glm53-steady.csv) · [Interrupted study](glm53-active.csv) · [Combined stack](glm53-light.csv) · [Local publications](glm53-published.csv) · [Native DMA](glm53-paced.csv) · [No timer](glm53-immediate.csv) · [Reproduction script](check_idle_results.py) · [Previous matched comparison](PARITY.md)
