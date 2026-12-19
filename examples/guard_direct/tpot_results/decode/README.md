<!-- SPDX-License-Identifier: Apache-2.0 -->

# What slows GLM-5.3 after the first token?

**Gated Direct Guard averaged 214.47 output tokens/s and Mooncake averaged 215.51.** Guard won four of twelve matched replays. The clearest repeatable difference was a longer interval between batches retiring when each sequence processed one position. The difference was largest just after the scheduler admitted a KV restore.

These are archived live measurements. The [shared store event](https://github.com/Flasew/kvcr/commit/a68990d10c9b3363b9a083ae5a6e888b9c6aba28) was introduced afterward and has no measured serving result here.

## Same scheduler, two stacks

Each comparison used two TP4 GB200 replicas, GLM-5.3 NVFP4 on vLLM 0.35.0 and the same finish-aware bounded wait. Each rank had 10 GiB of GPU KV and 8 GiB of host KV. The original router and copy-only hint settings stayed fixed. The systems could make different routing decisions and use hints differently. Guard used the post-sample restore callback and input gate. Mooncake used its native store. Every run began with a fresh engine and empty KV, with startup excluded from timing.

This analysis pools the six SU versus SZ blocks in the [scheduler study](../glm53-finish-runs.csv) and six ZG versus ZZ blocks in the [progress study](../glm53-confirm-runs.csv). Both studies used the same host pair. The optional Python progress port was absent or disabled. [The original report](../TPOT.md) covers the full set of comparisons.

| Stack | Cold prompt positions/s per pair | Output tok/s | Median TPOT ms | Weighted TPOT ms | p95 TPOT ms | Send p99 s | Ready p99 s | GPU busy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Gated Direct Guard | 57,171 | 214.47 | 34.30 | 80.34 | 392.69 | 4.509 | 8.152 | 96.82% |
| Native Mooncake | 57,171 | 215.51 | 33.06 | 79.48 | 397.69 | 4.548 | 8.121 | 96.48% |

Each replay served 217 dependent requests at concurrency 32. Weighted TPOT divides the sum of durations from first token to completion by 2,944 post-first output intervals. Percentiles are per run and then averaged. Send TTFT starts at HTTP submission. Ready TTFT starts when the request's dependencies are satisfied and includes the wait for a client slot. The two p99 values can refer to different requests.

Guard minus Mooncake was −1.04 output tokens/s (95% paired bootstrap interval −2.77 to +0.70) and +0.85 ms of weighted TPOT (−2.01 to +3.70). The [paired estimates](prior-effects.csv) resample intact blocks within each study and include all replays. This analysis is exploratory and does not estimate variation between hosts.

All 5,208 requests completed. The archived checks recorded zero failed rank keys and zero failed Guard receives. The two stacks agreed on 81.0% of first tokens and 11.6% of complete sequences. Mooncake agreed with other Mooncake runs from the same study on 80.9% and 11.9%, respectively. This comparison checks for gross divergence. Numerical equivalence remains unproven.

## Time per output token

![Weighted TPOT differences by paired block and duration versus frequency](decode-1.svg)

For each class of steps, multiply the number of post-first tokens emitted by their mean retirement interval and divide by 2,944. In a paired comparison, multiply the difference in counts by the average duration and the difference in durations by the average count. The two terms sum to the exact contribution difference after dividing by 2,944. Counts weight each step by the number of outputs it produced. The client timing residual and intervals skipped by a preempted request are retained.

One-position rounds contributed **+0.459 ms** of weighted TPOT. Their duration term was +0.463 ms (95% interval +0.423 to +0.502) and positive in all twelve blocks. Their count term was −0.004 ms. The contribution of mixed steps with at least 4,096 fresh positions varied more, averaging +0.423 ms (−2.36 to +3.33). Batch width, context length and routing can all affect these times. See the [paired breakdown](prior-exposure.csv).

## What was still pending at the previous retirement?

![Restore timing and retirement intervals](decode-2.svg)

A one-position round advances every scheduled sequence by one position. A few rows finish a prompt. A retirement interval runs between the scheduler entries that first observe the previous and current batches retired. It can include overlapping host and GPU work. Each round enters the first applicable category listed in the plot. After an async restore admission, one-position rounds without another async admission took **12.79 ms on Guard and 11.41 ms on Mooncake**, weighted by post-first outputs. The [per-block data](prior-decode.csv) and [averages](prior-decode-effects.csv) give counts and durations.

The Guard-only follow-up considers 376 such rounds. Eleven included a final prompt position. The scheduler had already encoded every one of the 376 batches before the preceding batch's retirement was observed. The left endpoint is therefore a scheduling observation, **not the start of the next GPU forward**. At that endpoint at least one rank still had a restore outstanding in 167 cases. The other 209 had completed cleanup.

For each pending case, compare its duration with the median among completed controls within the same run. Require equal width, restore job count, input-gate status, equal presence of prefill on the admitting round, and a difference of at most 128 restored pages. Controls may be reused. The stricter comparisons check for changes in neighboring work.

| Extra matching conditions | Cold prompt positions/s per pair | Pending cases | Unique controls | Median gap ms | Blocks with positive median |
|---|---:|---:|---:|---:|---:|
| None | 57,171 | 36 | 35 | +1.83 | 11/12 |
| Same async admission status one round later | 57,171 | 26 | 24 | +1.50 | 9/10 |
| Also match final prompt positions | 57,171 | 25 | 23 | +1.39 | 8/10 |

Only a subset of the 167 pending intervals had close controls. These are overlapping sensitivity checks. The gaps cannot be interpreted as recoverable wall time or attributed solely to DMA.

## Where to instrument next

Of the 167 intervals with cleanup pending, 80 involved ungated restores. For the other 87, the rank timestamps show that at least one rank had yet to enter the input wait in 37 intervals. One had an outstanding wait after all ranks entered. In the remaining **49 intervals all input waits had already returned**. Protecting the admitting step alone still leaves copying, peer coordination and cleanup to inspect. A diagnostic should time the host-side submission, native completion wait, reader barrier and release separately before changing the copy window.

The [interval records](prior-after.csv) use milliseconds relative to the previous observed retirement for submission, encoding, input wait completion and cleanup. The overlap column covers the submission-to-cleanup envelope clipped to the retirement interval. It is not a measurement of DMA utilization.

## Reproduction

From this directory, run `python3 -B check_decode.py` with Python 3.10+ and NumPy. It reconciles both sets of client results with the original report, checks all 12 paired contributions and their bootstrap intervals, and reproduces the three matching calculations from the published records. The bootstrap groups equal draws and retains each draw's exact multiplicity. To regenerate the two charts, run `python3 -B plot.py` with Matplotlib and NumPy. The public records omit request contents and identifiers, worker names and raw worker logs.
