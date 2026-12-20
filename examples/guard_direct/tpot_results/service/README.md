<!-- SPDX-License-Identifier: Apache-2.0 -->

# Can Direct Guard beat Mooncake on aggregated GLM-5.3?

**Direct Guard won 5 of 6 matched pairs, averaging 215.71 versus 213.19 output tokens/s (+1.18%).** The [shared reader comparison](diagnostic/actor/readers/README.md) uses the same bounded-wait scheduler on both stacks. Four pairs ran on one allocation and two on fresh workers. Each allocation used both launch orders.

Weighted TPOT changed by -2.50 ms and median request TPOT by +2.51 ms. First-token p99 changed by +0.640 s from dispatch and -0.032 s from dependency release. [The request timeline](diagnostic/actor/readers/README.md#why-send-and-ready-ttft-differ) shows where long, uncached prompts waited. Test the opt-in `D35_READERS_ONLY=1` path against the latency target before enabling it for interactive serving.

The change removes the private KV broadcast group. Model collectives stay active. Both stacks already reuse almost all eligible prefix positions. The improvement coincides with fewer rounds emitting later tokens and a smaller isolated decode gap.

## Matched comparisons

![Throughput, weighted TPOT and time to first token in each live pair, Guard minus Mooncake](paths.svg)

Each dot represents one live comparison with a fresh Mooncake control. Each diamond is a row mean. The same finish-aware bounded-wait scheduler ran on both stacks. The seven rows use 50 different pairs. Compare within a row because hosts, deployment times and memory conditions varied between experiments. The later sections detail the original controls.

| Guard path | Cold prefill/s | Wins | Guard tok/s | Mooncake tok/s | Δ tok/s | Δ median ms | Δ weighted ms | Δ send p99 s | Δ ready p99 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Shared readers](diagnostic/actor/readers/README.md) | 57,171 | 5/6 | 215.71 | 213.19 | +2.52 | +2.51 | −2.50 | +0.640 | −0.032 |
| [Original Guard R′](README.md#live-serving-results) | 57,171 | 14/24 | 215.35 | 215.58 | −0.23 | +1.73 | +1.06 | −0.025 | +0.078 |
| [One copy stream](diagnostic/replay/README.md) | 57,171 | 0/2 | 212.32 | 217.67 | −5.35 | −0.47 | +0.52 | −0.068 | +0.237 |
| [First owner transfer](diagnostic/replay/README.md) | 57,171 | 2/4 | 212.29 | 214.79 | −2.50 | +0.44 | +0.47 | +0.606 | +0.040 |
| [Adaptive placement](diagnostic/placement/README.md) | 57,171 | 1/4 | 214.72 | 215.38 | −0.65 | +2.29 | +5.14 | −0.720 | −0.087 |
| [Early short prefill](diagnostic/short/controls/README.md) | 57,171 | 3/6 | 215.01 | 215.07 | −0.06 | −0.68 | −1.26 | +0.001 | +0.174 |
| [Both restore changes](diagnostic/combined/README.md) | 57,171 | 1/4 | 214.68 | 216.19 | −1.50 | +3.82 | +2.87 | −0.721 | −0.025 |

All differences subtract Mooncake. Higher output rate and lower latencies are better. Send time to first token (TTFT) starts at dispatch. Ready TTFT includes waiting for a client slot after dependencies clear. Each tail statistic averages replay p99s. The cold prefill reference is measured in fresh prompt positions/s across both replicas.

## Earlier restore experiments

**Guard won both follow-up comparisons against Mooncake, by 0.38% and 1.31%. Across all six early-restore pairs, Guard won three and averaged 215.01 versus 215.07 output tokens/s.** The descriptive 95% interval for Guard minus Mooncake was −4.33 to +4.22 tokens/s. These results leave a sustained lead unproven.

**[Where does the decode gap start?](diagnostic/actor/live/README.md)** Starting Guard I/O after graph capture slowed the same graph by a median 319 µs relative to the eager control. No requests had arrived. A [component test](diagnostic/actor/resources/README.md) located a 317 µs increase at Fanout initialization. Opening the KVCR client changed timing by only +0.2 µs.

**What got faster?** With the [short-prefill change](diagnostic/short/impl/README.md), all 81 targeted jobs finished by the time the scheduler observed the step retiring. On [324 matched restores](visibility.md), Guard reached the first scheduled use 38.2 ms sooner after admission. Requiring the same replica reduced that advantage to 16.5 ms. Guard still spent longer in [one-position rounds](account.md#does-the-gap-persist-away-from-restores), even away from observed transfers.

**What did clients see?** Weighted time per output token (TPOT) fell 1.26 ms. The first token arrived 20.2 ms later on average from dependency release, and the remaining response took 17.2 ms less. Mean [time to the full answer](account.md) rose 3.1 ms. In every pair, both first-token p99s moved in the opposite direction to weighted TPOT.

**What did the earlier trials support?** Use the 32-page restore window and shared store events (R′). Leave early dispatch opt-in. In [two direct comparisons](diagnostic/short/controls/README.md) against the same Guard build with early dispatch disabled, it improved throughput once. I would also leave the [combined owner and early-restore path](diagnostic/combined/README.md) off. The combination won one of four pairs and averaged 214.68 versus 216.19 output tokens/s.

**[The gap appeared before any requests arrived.](diagnostic/shapes/README.md)** With the same inputs on the same GPUs, Guard took 299.5 µs longer per graph across 12 fixed comparisons. During serving, the median across 28 matched steps was +302.0 µs. Added copies cost both stacks about 50 µs. Guard ran first and paid for kernel tuning, so this pair leaves startup order unresolved.

[The time breakdown](diagnostic/timing/README.md) puts the graph gap in context. Saving 299.5 µs per full replay at the same call count would account for about 46 ms of the 402 ms client difference on the mean replica clock. Steps with new prompt work also differed in duration and batch composition.

[Reversing stack order](diagnostic/actor/README.md) did not eliminate the service gap. In 24 original pairs with cached FlashInfer settings, Guard took longer in isolated decode steps every time. The linked report includes a CPU-tested patch to isolate the effect of I/O initialization. The [startup measurements](diagnostic/actor/live/README.md) test this explanation directly.

The [GPU clock check](diagnostic/clocks/README.md) found that removing runs with sampled clock dips left 223 µs of the 250 µs median gap in isolated decode. The sensors sample every 250 ms, so they can miss brief dips.

## Original comparison and replication

The initial R′ comparison led by 0.50 tokens/s. In the reversed-order replication, Guard won seven of twelve pairs but four losses exceeded 4 tokens/s. The replication averaged 215.05 versus 216.02 tokens/s, a difference of −0.97 tokens/s with a paired 95% interval of −2.79 to +0.80. We used the earlier results to select R′. The pooled 24-pair estimate in the chart is descriptive.

![Guard minus Mooncake with matched 95% intervals for output throughput, median time per token and two measures of first-token latency](overview.svg)

## What stayed fixed

Each live replay served the same 217 dependent requests at concurrency 32 on **two TP4 GB200 replicas**. Each rank had 10 GiB of GPU KV and 8 GiB of host KV. Both stacks used GLM-5.3 NVFP4, vLLM 0.35.0, the same live router and the same finish-aware bounded-wait scheduler. Guard used single-owner MLA storage, shared readers and the existing copy-only peer hints. The control used native Mooncake Store with the existing event naming adapter.

The two deployments ran independently. Each compared one stack at a time on the same hosts. Every replay started fresh engines with empty caches. Timing ran from the start of the client through its last response, excluding model loading. The router was free to react to each run’s timing. A pair can therefore differ in assignment, cache location and batching.

## What we changed

- **R** limits each reader to one outstanding 32-page submission and uses compact local LRU accounting. Draining after 32 pages gives small model inputs a chance to run between large restores. In a [four-host transfer test](../../RESTORE.md), this reduced the average host p95 of the slowest rank’s 64 KiB input from 8.09 to 1.45 ms. The 256-page restore alone took 0.40 ms longer.
- **R′** lets eligible deferred stores in one dispatch share a CUDA readiness event on each rank. Each job keeps its claims, hazards and completion record. Guard saved [6,528 of 11,296 events](joint_queue/store-summary.csv) originally and [6,512 of 11,280](retest/store-summary.csv) in the repeat.
- **R′ + metadata** skips a poll when the worker has no work requiring attention and compresses a fully local reply into a hit count. It [skipped 565 of 4,573 polls](metadata/metadata-summary.csv) and compressed 6,592 rank replies covering 415,393 keys. Median time per output token rose by 3.33 ms relative to its own Mooncake control. I would leave these [optional settings](../../METADATA.md) off for this workload.

The [selection rule](METHODS.md#choice-of-replication) favored R′ after the early metadata improvement failed to appear on both deployments. We finished all 12 metadata pairs. Each deployment then ran six new R′ pairs, reversing the execution order within each original block. The repeated comparison used no metadata changes.

## Live serving results

Each row averages per-replay metrics. Compare each Guard row with the Mooncake row immediately below. Output rate divides 3,161 generated tokens by client seconds. Median, p95 and p99 TPOT summarize individual requests. Weighted TPOT divides total post-first-token time by the remaining 2,944 tokens. Cold prefill is the measured rate of fresh prompt positions per second across both replicas.

| Serving stack | Cold prefill/s | Output/s | Median TPOT ms | Weighted ms | p95 ms | p99 ms | Send p99 s | Ready p99 s | GPU busy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R | 57,171 | 215.11 | 34.98 | 81.14 | 390.61 | 462.31 | 4.493 | 8.212 | 96.48% |
| Mooncake | 57,171 | 215.35 | 33.97 | 80.04 | 391.55 | 441.90 | 4.683 | 8.147 | 96.66% |
| R′ original | 57,171 | 215.64 | 37.63 | 81.51 | 397.96 | 462.12 | 4.579 | 8.202 | 96.74% |
| Mooncake | 57,171 | 215.14 | 34.65 | 80.88 | 401.47 | 483.24 | 4.727 | 8.118 | 96.41% |
| R′ + metadata | 57,171 | 214.07 | 37.10 | 82.05 | 409.06 | 470.89 | 4.579 | 8.343 | 96.84% |
| Mooncake | 57,171 | 214.75 | 33.78 | 80.74 | 396.29 | 462.75 | 4.644 | 8.276 | 96.36% |
| R′ reversed | 57,171 | 215.05 | 35.02 | 81.81 | 402.80 | 478.40 | 4.608 | 8.214 | 96.88% |
| Mooncake | 57,171 | 216.02 | 34.54 | 80.33 | 398.68 | 467.13 | 4.510 | 8.143 | 96.48% |

**Time to first token (TTFT)** starts at HTTP dispatch for the send metric. Ready TTFT starts when dependencies clear, so it includes waiting for a client slot. With 217 requests the p99 is the third-slowest request on each clock. Different requests can set the two tails. Subtracting those percentiles cannot recover a request’s queue time.

In the repeat, Guard’s send p99 was 98 ms higher [−203, +378] and ready p99 was 71 ms higher [−72, +209]. Median TPOT was 0.48 ms higher [−2.34, +3.53]. Weighted TPOT was 1.49 ms higher [−1.02, +4.14]. The intervals span zero for all four metrics.

![Reversed-order comparison with one point per stack in each matched block](retest/results.svg)

[Original R′ pairs](joint_queue/results.svg) · [R pairs](refill/results.svg) · [Metadata pairs](metadata/results.svg) · [Earlier store event study](../shared/README.md)

### Throughput sensitivity

The following differences are Guard minus Mooncake in output tokens/s. Positive values favor Guard. Each block has equal weight. The intervals resample complete blocks within each deployment. The final columns give the range of estimates from leaving one pair out and a two-sided sign-flip probability.

| Study | Cold prefill/s | Output/s [95%] | Wins | Deployment 1 | Deployment 2 | Guard first | Mooncake first | Omit one pair | Flip p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [R](refill/uncertainty.csv) | 57,171 | −0.23 [−1.67, +1.29] | 7/16 | +1.49 | −1.96 | −0.71 | +0.24 | −0.71 to +0.11 | 0.797 |
| [R′ original](joint_queue/uncertainty.csv) | 57,171 | +0.50 [−0.58, +1.59] | 7/12 | +0.08 | +0.93 | +0.51 | +0.50 | +0.12 to +0.86 | 0.420 |
| [R′ + metadata](metadata/uncertainty.csv) | 57,171 | −0.67 [−3.44, +2.01] | 6/12 | +0.16 | −1.51 | −0.67 | −0.68 | −1.36 to +0.09 | 0.653 |
| [R′ reversed](retest/uncertainty.csv) | 57,171 | −0.97 [−2.79, +0.80] | 7/12 | −2.42 | +0.49 | −1.14 | −0.79 | −1.40 to −0.43 | 0.374 |

The repeat split sharply by deployment. Guard won 2 of 6 on the first and 5 of 6 on the second. Both deployment means were positive in the original R′ study. Changing execution order also changes when a trial runs, so these studies cannot separate order from changing host conditions. Every leave-one-out estimate for the replication was negative.

## Why did the lead disappear?

**The per-round penalty stayed, while the batching advantage shrank.** In the original comparison, fewer one-position rounds saved 29.6 ms and mixed rounds saved 90.4 ms. In the repeat, extra one-position rounds cost 22.5 ms and the mixed-round saving fell to 24.6 ms. Longer one-position rounds cost about 50 ms in both studies. They include one position per sequence and sometimes the last prompt token. Mixed rounds include multi-position work.

![Elapsed time difference by component on both host pairs in the original and the reversed comparison](time.svg)

All timing entries below are milliseconds. Positive values mean Guard took longer. Round count and duration split the one-position time difference. Edges include client time before and after observed rounds. We average the replicas and add half the gap between their last responses to recover the final client time.

| Study | Cold prefill/s | Round count | Round duration | Mixed rounds | Edges | Half finish gap | Client time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [R](refill/timing.csv) | 57,171 | −13.0 | +51.0 | −63.0 | +23.9 | +16.8 | +15.7 |
| [R′ original](joint_queue/timing.csv) | 57,171 | −29.6 | +54.5 | −90.4 | +28.8 | +1.0 | −35.7 |
| [R′ + metadata](metadata/timing.csv) | 57,171 | −54.9 | +104.4 | −29.9 | +39.6 | −10.2 | +49.0 |
| [R′ reversed](retest/timing.csv) | 57,171 | +22.5 | +50.5 | −24.6 | +2.3 | +16.3 | +67.0 |

The first deployment spent an extra 119 ms on the number of one-position rounds in the repeat. On the second, this term saved 74 ms. Longer rounds cost Guard time on both deployments. In [279 matched quiet decoder intervals](retest/quiet.csv), the median difference was +0.27 ms, including a +0.26 ms difference in scheduler calls. Scheduler work can overlap execution, so these medians cannot identify the cause of the wall-time difference.

The interval from first backend receipt to first scheduler step averaged 55.10 vs 26.98 ms originally, then 36.58 vs 35.02 ms in the repeat. The startup penalty varied by deployment and time. It was smaller in the slower comparison.

## How much more could prefix reuse buy?

Of 2,962,816 prompt positions, 659,200 require fresh computation and 2,303,616 can be reused. Extra fresh counts recomputed positions above that minimum. Decode rounds count steps emitting post-first tokens across the two replicas. Fresh skew is the absolute difference in fresh positions between replicas. Preemptions are totals across each series. The other columns are means.

| Study | Cold prefill/s | Reusable positions hit | Extra fresh | Decode rounds | Tokens/round | Fresh skew | Preemptions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R′ original | 57,171 | 99.984% | 368.0 | 369.4 | 7.98 | 11,920 | 1 |
| Mooncake | 57,171 | 99.981% | 448.0 | 375.1 | 7.86 | 18,144 | 4 |
| R′ reversed | 57,171 | 99.994% | 149.3 | 373.0 | 7.90 | 17,835 | 0 |
| Mooncake | 57,171 | 99.978% | 517.3 | 370.0 | 7.98 | 13,179 | 2 |

Guard reached 99.994% reuse in the repeat. Its remaining 149 fresh positions per replay represent **2.6 ms at the measured cold prefill rate**, against a measured 67 ms average deficit. This is a scale estimate assuming balanced, exposed compute. It says little about the value of having KV on the right GPU before demand. GPU busy samples near 97% can include small batches and overlapping copies.

One example is [block 56](retest/endpoints.csv). Guard reused every eligible position yet lost 6.15 output tokens/s. It ran 384 decode rounds against 347, and the fresh work split differed by 25,216 positions across replicas against Mooncake’s 3,264. The same scheduling rules can produce different batches as requests and restored prefixes become ready.

## Did host memory migration explain the losses?

The [host samples](host-samples.csv) identified migration waits on Guard in blocks 52, 53 and 55 and on Mooncake in block 67. The first two coincided with large Guard losses. Guard won block 55 and lost block 56 without an observed migration wait. Across the eight unflagged pairs Guard still trailed by 0.55 tokens/s. In the original R′ study the corresponding seven pairs averaged −0.36 tokens/s. Every primary comparison retains all blocks.

![Throughput differences on all 52 pairs by observed Linux migration wait state](sensitivity.svg)

This is a post hoc sensitivity check. The observer can miss short stalls, and each stack’s memory accesses can influence which runs show a flag. Removing flagged runs cannot establish how the system would behave without those waits.

## Verification and limitations

We verified 104 serving replays in the original four comparisons and 12 diagnostic replays in the separate [copy timing study](phase_study.svg). We checked the scheduler source, TP4 ownership, pinned H2D transfers, UCX RC on each Guard rank, worker accounting, client completion and token counts. Interrupted observers resumed the original clients. We preserved preemptions, timing extremes and both execution orders.

Two preemptions required more detailed offline accounting. In [P3R](joint_queue/restart.csv), an earlier store completed 10.5 ms before a restore. A terminal page was recomputed after that restore and its duplicate store was suppressed. In [17R](metadata/immediate-restarts.csv), a request stored 13 pages, was preempted and resumed immediately with three GPU pages. Of ten recomputed pages, six were submitted again and four suppressed. Two cached pages were reoffered. The reconstruction reconciles the per-rank records. The scheduler’s exact inventory at the decision time was unobserved. In the repeat, worker 0 of 65R had four reconstructed reoffers and no recomputed pages.

**Output agreement.** The table compares each Guard run to its paired control and every pair of Mooncake repeats on the same deployment. The first two percentages refer to the initial generated token and the last two to the complete output. These rates describe variability. They cannot prove byte-identical KV or output equivalence.

| Study | Cold prefill/s | Guard vs control, first | Control repeats, first | Guard vs control, complete | Control repeats, complete |
| --- | ---: | ---: | ---: | ---: | ---: |
| [R](refill/agreement-summary.csv) | 57,171 | 80.79% | 82.21% | 12.27% | 12.01% |
| [R′ original](joint_queue/agreement-summary.csv) | 57,171 | 80.99% | 81.01% | 12.10% | 13.23% |
| [R′ + metadata](metadata/agreement-summary.csv) | 57,171 | 78.92% | 78.59% | 12.37% | 12.49% |
| [R′ reversed](retest/agreement-summary.csv) | 57,171 | 80.57% | 80.43% | 11.79% | 12.26% |

See [methods and field definitions](METHODS.md) for the timing splits, polling rules, host samples, reoffer limitations and bootstrap assumptions. Repeated tuning on one workload limits generalization. The public data contain anonymized aggregates. Private per-request traces are excluded.

Run the following checks in this directory with Python 3.10 or later.

```bash
python3 -B verify.py --include-metadata
python3 -B verify_retest.py
python3 -B check_timing.py
python3 -B check_host.py
python3 -B compare_paths.py
python3 -B account.py
python3 -B visibility.py
python3 -B diagnostic/combined/check.py
```
