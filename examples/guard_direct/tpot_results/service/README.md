<!-- SPDX-License-Identifier: Apache-2.0 -->

# GLM-5.3 aggregate serving with a bounded restore queue

**Direct Guard with shared store events averaged 215.64 output tokens/s against Mooncake’s 215.14.** Guard won 7 of 12 paired replays. Its mean lead was positive on both deployments and in both execution orders. The 95% interval for Guard minus Mooncake ran from −0.58 to +1.59 tokens/s. The data leave a small loss plausible. Median request time per output token (TPOT) was **2.97 ms higher** on Guard.

![Mean Guard minus matched Mooncake differences and paired bootstrap intervals](overview.svg)

Each measurement served the same 217 dependent requests at concurrency 32 on two TP4 GB200 replicas. The two independent deployments ran concurrently, each testing one condition at a time. The controls used native Mooncake Store with the existing event naming adapter. Both engines used vLLM 0.35.0, GLM-5.3 NVFP4, the same live router and the same finish-aware bounded-wait scheduler. Each rank had 10 GiB of GPU KV and 8 GiB of host KV. Guard kept its existing copy-only peer hints and single-owner MLA storage. The live router could make different decisions as the two systems progressed.

## Why change the restore queue?

With a rolling pair of 16-page submissions, the reader can queue more work before the previous copies drain. Small model inputs on another stream can wait through several refills. In a [four-host transfer experiment](../../RESTORE.md), draining the queue after every 32 pages reduced the average host p95 of the slowest rank’s 64 KiB input from 8.09 to 1.45 ms. The 256-page restore alone cost 0.40 ms more on average.

We tested two Guard configurations against fresh controls. **R** combined a single outstanding 32-page submission with compact accounting for the default local LRU. **R′** added one shared CUDA readiness event per eligible dispatch and rank. Individual jobs retained their own claims, hazards and completion records. R′ saved [6,528 of 11,296 events](joint_queue/store-summary.csv). The two series ran at different times. The change in their margins cannot isolate the effect of sharing events.

## Live client results

Each row averages per-replay statistics. Each measured replay starts with empty caches. Timing covers the client through its last response and excludes model loading. Cold prefill is the measured pair rate in fresh prompt positions/s. Output rate divides 3,161 generated tokens by client seconds. Weighted TPOT divides total time after first tokens by the remaining 2,944 output tokens.

| Configuration | Pairs | Cold prefill/s | Output/s | Median TPOT ms | Weighted ms | TPOT p95 ms | TPOT p99 ms | Send p99 s | Ready p99 s | GPU busy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R | 16 | 57,171 | 215.11 | 34.98 | 81.14 | 390.61 | 462.31 | 4.493 | 8.212 | 96.48% |
| Mooncake for R | 16 | 57,171 | 215.35 | 33.97 | 80.04 | 391.55 | 441.90 | 4.683 | 8.147 | 96.66% |
| R′ | 12 | 57,171 | 215.64 | 37.63 | 81.51 | 397.96 | 462.12 | 4.579 | 8.202 | 96.74% |
| Mooncake for R′ | 12 | 57,171 | 215.14 | 34.65 | 80.88 | 401.47 | 483.24 | 4.727 | 8.118 | 96.41% |

**Time to first token (TTFT)** has two clocks. Send TTFT starts at HTTP dispatch. Ready TTFT starts when the request’s dependencies clear and includes waiting for a client slot. With 217 requests, each p99 is the third-slowest observation on its clock. Different requests can determine the two tails. R′ reduced mean send p99 by 147 ms [−610, +314] and increased ready p99 by 84 ms [−53, +224]. Neither change has a clear direction across repetitions.

| Guard minus control | Cold prefill/s | Output/s [95%] | Wins | First deployment | Second deployment | Guard first | Control first | Leave one pair out |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [R](refill/uncertainty.csv) | 57,171 | −0.23 [−1.67, +1.29] | 7/16 | +1.49 | −1.96 | −0.71 | +0.24 | −0.71 to +0.11 |
| [R′](joint_queue/uncertainty.csv) | 57,171 | +0.50 [−0.58, +1.59] | 7/12 | +0.08 | +0.93 | +0.51 | +0.50 | +0.12 to +0.86 |

All columns after wins measure output tokens/s differences. The bootstrap enumerates complete matched blocks with replacement separately within each deployment. The two-sided paired sign-flip probabilities were 0.797 and 0.420. The unit of comparison is a cold pair, even when the trace repeats thousands of tokens. The intervals describe these deployments. Tuning across several studies on this trace creates selection bias.

![Shared-event and 32-page Guard against Mooncake by deployment block](joint_queue/results.svg)

[Per-block plot for R](refill/results.svg) · [Earlier store-event study](../shared/README.md) · [Methods and field definitions](METHODS.md)

## What determined the last response?

We measured successive step retirements on each replica. A one-position round schedules one position per sequence and can include a prompt’s final token. Mixed rounds include multi-position work. Edges cover client time outside those intervals. Half the gap between the replicas’ final response times converts the two-replica mean to the last completion. The four components sum to the change in client wall time, within rounding.

| Guard minus control | Cold prefill/s | One-position ms | Mixed ms | Edges ms | Half finish gap ms | Client ms |
|---|---:|---:|---:|---:|---:|---:|
| [R](refill/timing.csv) | 57,171 | +38.1 | −63.0 | +23.9 | +16.8 | +15.7 |
| [R′](joint_queue/timing.csv) | 57,171 | +24.9 | −90.4 | +28.8 | +1.0 | −35.7 |

R′ gained time in mixed rounds, even as the median request waited longer between tokens. Fewer one-position rounds saved 29.6 ms, but their longer duration added 54.5 ms. The split uses the count difference times the average duration and the duration difference times the average count. The mixed-round contribution to the median TPOT difference was +2.60 ms. Batching can reduce the time to drain the workload while leaving individual requests waiting for a longer prefill.

**Copy interference fell.** In the [instrumented study](phase/interval-summary.csv), two-job restores averaged 441–442 pages. When any rank remained in the native copy call at retirement, the following one-position round took 14.28 ms on average over 17 observations. It took 11.65 ms over the other 23. The native call includes host waits and time to reacquire the Python interpreter. Timing instrumentation changed throughput by −1.14 tokens/s against its own Guard control over four blocks. We kept those runs out of the serving comparisons.

In uninstrumented replays, we used the wider host interval from submission until cleanup. For two-job restores overlapping the next one-position round, its mean was 14.75 ms in the earlier per-job study, [12.08 ms on R](refill/two_jobs.csv) and [12.27 ms on R′](joint_queue/two_jobs.csv). When both jobs finished before the next interval the means were 11.59, 11.54 and 11.83 ms. Job size and batch composition vary. These are associations across studies.

**Two delays remain.** Across [418 quiet decode matches](joint_queue/quiet.csv), R′ took 0.38 ms longer at the median, including a 0.26 ms difference in scheduler call time. The median difference was positive in all twelve blocks. Before any model step, the first local backend ingress to first scheduler entry averaged 55.10 ms on R′ and 26.98 ms on Mooncake. Most of this delay preceded the scheduler receiving a request. There were no peer-hint blocks in the initial burst.

**Cache coverage is nearly saturated.** Of 2,962,816 prompt positions, 659,200 are compulsory and 2,303,616 potentially reusable. R′ reused 99.984% of the latter against Mooncake’s 99.981%. Recovering the remaining 368 fresh positions on R′ would equate to 6.4 ms at the measured cold rate. This conversion assumes balanced, fully exposed compute. It cannot predict the impact of different placement or overlap. With 96–97% sampled GPU busy time, throughput can still change when the same amount of work runs in fewer rounds.

## Verification and limitations

The 12 diagnostic and 56 comparison replays passed the client and rank checks. The offline audit reconstructed the source and owner accounting. We verified TP4 ownership, the UCX RC path on each rank and the same scheduler source. All completed measurements were retained, including preemptions and host stalls. Interrupted observers resumed the original clients.

One preemption exposed a counting error in the initial audit. The worker had stored a terminal page before preemption and computed it again on restart. The original checker expected a second store. The [reconstructed sequence](joint_queue/restart.csv) places prior store completion 10.5 ms before the restore step and 144.0 ms before the resumed computation. Suppression of that duplicate reconciles all 11,010 page offers, 5,750 skips and 5,260 submissions for that replica, including every later per-rank job count. We added that specific case to the offline check. The worker did not log the exact readiness snapshot, so this is a reconstruction.

Generated text varied across repeated runs. [R′ and its paired controls](joint_queue/agreement-summary.csv) agreed on 80.99% of first tokens and 12.10% of entire outputs. Repeated Mooncake runs on the same deployment agreed on 81.01% and 13.23%. For [R](refill/agreement-summary.csv) those comparisons were 80.79% and 12.27% versus 82.21% and 12.01%. Agreement rates and job checks do not establish byte-identical KV tensors or output equivalence.

Run the following in this directory using Python 3.10 or later. These checks rebuild the client contrasts, uncertainty estimates, timing sums and worker accounting from the published aggregates. The per-request traces remain private.

```bash
python3 -B verify.py
python3 -B check_timing.py
```

[Diagnostic plot](phase_study.svg) · [Guard settings](../../RESTORE.md) · [Shared store events](../shared/METHODS.md)
