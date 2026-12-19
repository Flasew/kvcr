# GLM-5.3 aggregate service measurements

Use Python 3.10 or newer with assertions enabled. `verify.py --include-metadata` checks the phase, refill, joint queue and metadata comparisons. Run `verify_retest.py` for the replication. It checks the reversed order against the original schedule and applies the same worker and endpoint checks. `check_timing.py` reconstructs the uncertainty estimates and duration identities. `check_host.py` checks the joins and recomputes the host sensitivity summaries. All four checks use the standard library. To regenerate the client time figure, run `python3 -B plot_time.py` with Matplotlib.

The checks use anonymized replay and worker summaries. The original request and rank traces remain private. These checks cannot independently authenticate hardware activity or recompute request percentiles from aggregate data.

Each cold replay serves the same 217 dependent requests at concurrency 32 on two TP4 GB200 replicas. Each rank has 10 GiB of GPU KV and 8 GiB of host KV. GLM-5.3 NVFP4 runs on vLLM 0.35.0. Each table carries the measured cold prefill reference of **57,171 fresh positions/s per replica pair**. This rate applies to fresh prefill alone. It does not bound output tokens/s under concurrent prefill and decode.

## Reading the comparisons

In a case label such as `h7p`, the first character denotes the host pair within its study, the second character identifies a cold replay block and the final letter identifies the configuration. Worker 0 and worker 1 are the two TP4 replicas on the pair. The common finish-aware scheduler and workload stay fixed. Z uses the native Mooncake Store control.

- **Phase** has four blocks across H and D. P enables reader timing and G disables it in the same Guard build. Both use a rolling 16-page submission window. The orders are PGZ and ZGP. G always runs second, so position effects may affect P minus G.
- **Refill** has 16 blocks across V and O. Each pair runs four RZ and four ZR blocks. R combines compact LRU with one 32-page submission at a time, blocking events and no phase timing. The comparison measures their joint effect.
- **Joint queue** is a follow-up with 12 blocks across N and P, numbered 2 through 7. Each pair runs three RZ and three ZR blocks. In this directory R denotes R′, which adds shared CUDA readiness events for stores to the refill configuration. Every comparison uses new matched Mooncake runs. Changes across studies may include time effects.
- **Metadata** keeps the joint queue stack and adds quiet polling and compact readiness replies to Guard. The two host pairs use labels 1 and 2. Blocks 12–17 and 22–27 pair R and Z in opposite orders. R denotes the metadata variant here. Cross-study differences cannot isolate the two controls. The `leave-one-out.csv` table measures how the mean paired output rate difference changes when each complete block is omitted.
- **Replication** uses new clients and engines on the same two deployments. Pair 5 corresponds to N and pair 6 to P. Every execution order reverses its original block. The R suffix again means R′. All metadata controls are off.

### Choice of replication

After the original R′ comparison and three early metadata blocks on one deployment, we chose a rule for selecting a configuration. We would switch from R′ to metadata if the first two metadata blocks on each deployment together showed at least three wins, a mean gain of at least 1.0 output token/s, positive means on each deployment and successful checks. This was an exploratory choice using results already seen. The four blocks had three wins and a mean gain of 1.29 tokens/s, with deployment means of +3.13 and −0.55. The second deployment missed the threshold. We finished the metadata study and used R′ for the replication.

Before the replication started, we fixed the 12 new blocks and their primary outcome, the mean within-block difference in output tokens/s. We retained every completed replay. The plan digest was `d1dbdfa0fe60938b53fcdb88048b174df889138c7e09f920bf2cab91a6b4723c`. The execution order on the first deployment was ZR, RZ, RZ, ZR, ZR, RZ. The other deployment ran the opposite order within each block. Neither series reuses a control from the earlier comparisons. The original and reversed comparisons use the same trace and hardware. Reversing order also changes the time of day, so their difference cannot isolate an order effect.

### Endpoints


`endpoints.csv` contains one row per replay. Throughput divides 3,161 output tokens by client wall seconds. TPOT divides each request's time after the first token by its remaining tokens. The median, mean, p95 and p99 columns are request statistics in milliseconds. `median16_ms` uses the 186 requests with 16 output tokens. `weighted_ms` divides total post-first time by 2,944 tokens. `slow_pct` counts requests above 100 ms TPOT. `send99_ms` and `ready99_ms` measure p99 time to first token from client send and from dependency readiness, respectively. Readiness includes waiting for a send slot.

Of 2,962,816 prompt positions, 659,200 require fresh computation. Reuse divides GPU plus external hits by the remaining 2,303,616. Fresh skew is the absolute difference in fresh positions between replicas. Mean width divides 2,944 post-first tokens by rounds that include such tokens. GPU busy is sampled activity.

`contrasts.csv` subtracts the reference from the left replay on the same host pair in the same block. `summary.csv` groups the resulting pairs by study-wide total, host pair or execution order. Every complete block receives equal weight. Positive throughput and negative latency differences favor the left replay. The higher counts refer to numerical values. Percentage differences use percentage points. CPU metrics average the two workers before subtraction, with both workers required on both sides.

## Worker and output checks

- `cpu.csv` covers the 15-second window ending 10 seconds before the first scheduled step and the active schedule. Core usage sums the four main rank threads and other cgroup work. System CPU overlaps both. Queue and off-CPU milliseconds average across the main threads, with runnable delay excluded from off-CPU time. Windows below 95% coverage have blank usage values.
- `workers.csv` has one row per Guard worker. The exporter checks all four shutdown receipts against load sizes. Shared jobs, pages and expected DMA counts apply **per rank**. H2D bytes, misses and gathered pages sum over the four ranks. Each rank restores 3,452,528 bytes per shared page. Owner counts describe storage across the worker. Submitted pages equal distinct fresh pages plus reconstructed cached reoffers and `recomputed_submitted`. When a request restarts, it may compute a page again after the first store became visible. The owner can suppress the second store. Such pages count toward both `recomputed_suppressed` and total `suppressed`. The two recomputation subsets sum to `recomputed_pages`, which bounds repeated computation independently of store submissions.
- `sizes.csv` counts jobs by page count. Only shared jobs contribute to reader totals. For a job of n pages the predicted submissions are ceil(n / window). The predicted periodic drains are floor((n − 1) / drain) when enabled, excluding the final wait. These predictions use the schedule and job sizes. No device launch counters are inferred. The separate reader drain switch is enabled in all studies. Phase drain interval, compact LRU and spin fields reflect disabled features in the original build. All two-arm studies record these settings explicitly.
- `store-events.csv` describes **stores** across all four ranks per Guard worker. Here `shared_jobs` counts rank jobs using a grouped event. The exporter verifies group anchors, lengths, store success and launched waits against individual receipts. The verifier checks that saved events equal both rank jobs minus event count and shared rank jobs minus groups. Every Guard worker in the joint queue, metadata and replication studies must save events. `store-summary.csv` pools counts by arm and host pair. Its percentage divides saved events by rank jobs. These counts measure activation. Client latency and throughput measure the service effect.
- `agreement.csv` compares each Guard replay with Z in its own block and every unordered pair of Z repeats on the same host pair. `both_external` restricts to requests with an external hit on both sides, including local host restores. `agreement-summary.csv` pools matching first tokens and matching complete outputs by request count. The ZZ rows describe control variability. Repeated comparisons share requests and replays.

## Metadata receipts

The exporter checks the five pinned patches, deployed source digests and both supervisor fingerprints. It also checks for both controls on all four Guard ranks and their absence on Mooncake. These checks use private receipts.

`metadata-counts.csv` records one row per Guard worker. Quiet polling lets an idle worker skip a poll when no requests, notices or transfers need attention. The summary divides skipped polls by skipped plus sent polls. An enabled worker can skip zero polls. Compact readiness replaces an all-local rank reply with its exact local hit count. `compact_queries` counts fully packed queries, while `compact_rank_replies` and `compact_keys` also include the compact portions of mixed queries. `metadata-summary.csv` pools these counts by host pair and across the study. Counts of active ranks and workers include repeated replays.

### Why a single preemption can suppress several stores

The metadata study includes two restart tables. Each row describes one preemption that led to a suppressed recomputation. A table with only a header means no such event of that type was recorded. The verifier adds suppressed **pages** across these rows for each worker and separately checks the number of **events** against replay preemptions.

In `immediate-restarts.csv`, `stored_rN` counts pages in the original store on rank N. Of those pages, `gpu_rN` survived on the GPU. The difference gives recomputed suffix pages. `delta_rN_ms` is the rank’s last host API timestamp for that store minus the end of the preemption step, in milliseconds. A positive difference sets `late_rN` to one. This timing rule estimates what the scheduler could see. The scheduler’s exact inventory at that instant was unobserved.

For a late rank, the owner model predicts a repeated offer of its GPU prefix and a submission of its recomputed suffix. For the other ranks it predicts suppression of the recomputed suffix. In 17R, worker 0 first stored 13 pages. Three GPU hits left ten pages to recompute on immediate restart. Ranks 0 and 3 were late and accounted for six recomputed submissions plus two prefix reoffers. Ranks 1 and 2 accounted for four suppressed pages. The owner therefore received eight additional page submissions.

In `restored-restarts.csv`, the earlier terminal page store completed before a subsequent external restore. This path accounts for one suppressed terminal page. The two elapsed fields use the original store cleanup as their origin. Only relative times are exported.

## Phase observations

`intervals.csv` groups timed restores by case, worker and scheduler step. Each interval starts at observed retirement of a nonempty restore admission round. The next round schedules one position per request with no new asynchronous restore. Both retirement observations must be available. Full-hit prompts can qualify. The table covers 200 restores in 128 intervals.

The `ranks_` and `next_` columns count rank observations per job at adjacent retirements. Each sums to four times the job count. The state labels report the least advanced observation. `native_at_retirement` records whether any rank was in the native call. `native_overlap_ms` takes the union of the observed native spans across ranks and jobs, clipped to the interval. A call can start after the first retirement. Cleanup is signed relative to that retirement. Host observations can include scheduling and GIL reacquisition. Overlap alone cannot quantify recoverable GPU time.

`interval-summary.csv` gives means for elapsed time and native overlap, with medians labeled separately. Its groups split intervals by presence of a native call at the first observation, least advanced state, number of jobs and presence of a gate. The additional splits of native activity by job count and by replay are exploratory. Each split reuses the same intervals.

## Timing and uncertainty files

Each row of `timing.csv` compares Guard with its matched Mooncake control. Time columns use milliseconds. Within a replica, the retirement intervals cover the time from the previous observed model output to the next. We average over the two replicas. Intervals with only one scheduled position per sequence are separated from mixed intervals. The count and duration terms split the difference of two products using the average count and average duration of each pair. The remainder of mean replica time appears in edges. Adding half the gap between final responses recovers the last completion. First backend ingress, first scheduler request arrival and first scheduler execution are local worker timestamps. Different requests may set the first timestamps. Start time is part of the edges term.

For `two_jobs.csv`, the host interval spans first rank submission through final cleanup for the two restores. The following round must schedule one position per sequence and admit no new restore. We split rows according to overlap with this next retirement interval. The timestamps include queueing, claim handling and host work. They cannot isolate the underlying device copy.

For `quiet.csv`, require three consecutive decoder-only rounds without admission, synchronous restores, preemption or pending transfers. We exclude recorded Guard job overlap. The next scheduler call has no queue, stall, arrival or departure. Match to the same replay block, decoder count and phase before or after the final prefill. Rank up to three nearby controls by context history, progress, neighboring batch widths and replica. Controls can recur. Elapsed and scheduler-call differences are milliseconds. Mooncake lacks equivalent per-job timestamps. Hidden background work can still occur on either engine.

The `uncertainty.csv` files use the lower inverse CDF at 2.5% and 97.5% of the stratified paired bootstrap distribution. Each of the two deployments contributes the same number of independent block draws with replacement. For the sign-flip probability, enumerate all possible sign assignments to observed within-pair differences and compare absolute sums. These procedures treat complete blocks as independent units conditional on deployment. Time trends and common environmental effects can violate this assumption.

## Host sampling

The serving window spans the first through the last scheduler entry on each replica. A host observer samples the four rank main threads roughly every 20 ms. For each thread, subtract changes in running time and runnable queue time from the gap between consecutive scheduler statistics samples. Flag an interval for inspection if the remainder exceeds 13 ms or the full gap exceeds 45 ms. Attach the first sampled wait state after the start of that interval, using the final sample if needed. An observed `migration_entry_wait_on_locked` counts as one Linux memory migration flag. A long stall can appear in several neighboring intervals or affect several ranks at once.

`host-samples.csv` sums observations across both replicas. `process_samples` counts thread observations. `uninterruptible` counts observations in Linux state D. `host-pairs.csv` classifies the pair by which replays had at least one migration flag. The subset labeled neither has no observed flags. The observer may miss short stalls, and a sampled wait can cover only part of an interval. The comparison by flag is exploratory. Memory access patterns can affect whether a flag occurs. Every primary estimate includes all blocks.

## Time decomposition

The time figure separates the number of one-position rounds from their average duration. For each matched pair we charge the change in count at the midpoint of the two durations and the change in duration at the midpoint of the two counts. These contributions sum to the difference in one-position time. The separate mixed-round term includes prompt work and any concurrent decoding. The edge term includes startup within the measured client interval and time after the last observed retirement. The final term adjusts the replica mean to the last response. These are measured partitions of elapsed time. Changing a connector can also change when work arrives and how requests batch.
