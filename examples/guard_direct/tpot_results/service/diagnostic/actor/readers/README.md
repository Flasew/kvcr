<!-- SPDX-License-Identifier: Apache-2.0 -->

# Shared readers versus Mooncake on GLM-5.3

**Direct Guard won 5 of 6 matched pairs, averaging 215.71 versus 213.19 output tokens/s (+1.18%).** Both stacks used the same finish-aware bounded-wait scheduler on two aggregated TP4 GB200 replicas. The four original pairs used one allocation. On a second allocation with fresh kernel tuning, Guard won one of two pairs and averaged 0.71% more throughput. The descriptive 95% interval across all six pairs includes zero. The measured lead is small and workload-specific.

**The tradeoff is first-token latency.** Weighted TPOT changed by -2.50 ms and median request TPOT by +2.51 ms. First-token p99 changed by +0.640 s from dispatch and -0.032 s from dependency release. Guard improved weighted TPOT in five pairs, but send p99 rose in all six. I would use the shared reader path for a throughput trial and check the first-token service target separately.

![Throughput, weighted TPOT and both first-token clocks for each live pair](paired.svg)

| Workers | Cold prefill/s | Guard wins | Guard tok/s | Mooncake tok/s | Rate Δ | Weighted Δ ms | Median Δ ms | Send p99 Δ ms | Ready p99 Δ ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 57,171 | 4/4 | 215.22 | 212.21 | +1.42% | -2.96 | +2.43 | +509 | -3 |
| Fresh | 57,171 | 1/2 | 216.67 | 215.15 | +0.71% | -1.56 | +2.67 | +901 | -90 |
| All | 57,171 | 5/6 | 215.71 | 213.19 | +1.18% | -2.50 | +2.51 | +640 | -32 |

Each rate is an arithmetic mean over complete client replays. The relative change divides the two means. All differences subtract Mooncake. Higher throughput and lower latency are better. Each p99 is the third-highest of 217 observations, averaged across replays. We do not pool requests across runs.

## What changed

[Guard’s private Fanout initialization](../resources/README.md) added a median 317 µs to identical captured decode graphs before the first client request. The effect appeared on all 12 shape and replica combinations. Starting the KVCR client alone changed the median by 0.2 µs. This isolates a group of resources. It does not identify a specific kernel.

The [opt-in worker](../../../../../gd35/worker.py) uses `D35_READERS_ONLY=1` on all four ranks. It skips the private NCCL communicator, stream, startup collective and about 132 MiB of scratch per GPU. The model still uses its normal TP collectives.

1. One owner fetches each MLA page into a host pool. The four ranks read their destinations directly from the mapped pools with the existing native 32-page copy path.
2. A valid early-read certificate permits immediate submission. For other restores, DMA waits for the model-stream CUDA event.
3. The ranks check their transfer plans and acknowledge completion before the owners release the pages. All 561 observed restores used shared readers, including 3 without a certificate. The owners reported 117,588 pages in total.

This is a stack change. The router, Guard copy hints, physical cache budgets and bounded-wait decisions use the same configuration as before. The two stacks can schedule different batches because their operations finish at different times.

## Where the time went

**The cache hit rate left very little room.** Each replay has 2,962,816 prompt positions and 659,200 compulsory positions. Guard recomputed an average of 149 positions beyond that minimum and Mooncake 448. At the measured cold prefill rate of 57,171 fresh positions/s across both replicas the difference corresponds to 5.2 ms. The measured client wall difference was -173.8 ms. Compulsory work alone would take 11.53 s, or 274 output tokens/s if all other costs were free. That reference ignores decode, overlap, batch shape and routing. Use it for scale only.

| Workers | Cold prefill/s | One position Δ ms | Short prompt Δ ms | Long prompt Δ ms | Imbalance Δ ms | Other Δ ms | Client wall Δ ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 57,171 | -53.8 | -108.8 | -62.2 | -26.6 | +42.3 | -209.1 |
| Fresh | 57,171 | -14.0 | -182.3 | +125.4 | -56.3 | +24.0 | -103.2 |
| All | 57,171 | -40.6 | -133.3 | +0.3 | -36.5 | +36.2 | -173.8 |
| Pair 11 | 57,171 | -35.6 | -428.6 | +184.6 | -83.5 | +61.0 | -302.2 |
| Pair 18 | 57,171 | +7.6 | +64.1 | +66.3 | -29.1 | -13.0 | +95.8 |

On the mean replica clock, steps with short prompts accounted for 133 ms of the 174 ms lead. One-position steps accounted for another 41 ms. **Pair 18 was the exception.** Even with 14 fewer rounds emitting later tokens, Guard spent 64 ms more in short-prompt steps and 66 ms more in long ones. It emitted 35 more later tokens during large prefill steps. The final wall-time loss was 96 ms. Saving rounds alone does not guarantee a faster replay.

We place each retirement interval in exactly one category. In a one-position step every request advances at most one position. The other steps have prompt work, split at 4,096 prefill positions. We sum scheduler-clock durations and divide by two because the replicas overlap. Imbalance is half the difference between the two last client completion times. Other includes the edges between the client clock and measured work. These columns sum to client wall time before rounding.

**Batch composition matters.** Guard averaged 367.5 rounds emitting later tokens versus 386.8 for Mooncake, with 8.02 versus 7.61 later tokens per such round. The change in later tokens issued during large prefill steps was -21.5 per replay. Their contribution to weighted TPOT changed by -3.00 ms. This statistic depends on the duration of a step and on how many active responses experience it.

The [original Guard study](../README.md) measured slower isolated decode in 24 of 24 pairs. Here the median interval difference favors Guard in 4 of 6 pairs with 112 matched intervals in total. The large, consistent gap is absent. The wall-time breakdown also changes across allocations. We compared two complete stacks and did not run an extra Guard arm with Fanout enabled on these nodes. The evidence cannot assign every saved millisecond to the communicator.

| Pair | First | Cold prefill/s | Output Δ % | Wall Δ ms | Weighted Δ ms | Send p99 Δ ms | Ready p99 Δ ms | Decode matches | Median interval Δ µs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 05 | Guard | 57,171 | +0.11 | -16 | -4.67 | +320 | -165 | 14 | -310.3 |
| 06 | Mooncake | 57,171 | +1.72 | -253 | -3.99 | +23 | -4 | 23 | -24.9 |
| 07 | Mooncake | 57,171 | +2.12 | -312 | -0.23 | +1605 | +335 | 23 | -17.0 |
| 08 | Guard | 57,171 | +1.76 | -256 | -2.96 | +90 | -176 | 17 | +76.9 |
| 11 | Guard | 57,171 | +2.09 | -302 | -7.39 | +1511 | -18 | 27 | -58.6 |
| 18 | Mooncake | 57,171 | -0.65 | +96 | +4.27 | +292 | -161 | 8 | +281.8 |

We paired decode intervals without replacement within replica, width, emitted token count, scheduling lag, drain phase and neighboring work. We limited mean and maximum context differences to 2,048 and 8,192 positions, and progress differences to ten percentage points. We excluded adjacent multi-position work and asynchronous admissions, observed Guard copy overlap and pending transfers. The intervals are observations within the replay. They are not additional independent trials.

## Why send and ready TTFT differ

The **ready** clock starts when dependencies clear. The client waits for one of 32 slots. The **send** clock starts at dispatch. Both clocks stop at the first token. Send includes worker queueing, so moving a request from one queue to the other changes send TTFT even if it gets its first token at the same time.

![Time waiting at the client, waiting for worker admission and completing the first token](latency.svg)

The same **30 dependency-free prompts of at least 4,096 positions** contained the three worst send and ready observations in every replay. Each had zero GPU and external KV credit at first admission. These requests had no prefix to restore. Other work can still delay them.

Across these 30 prompts Guard changed client-slot wait by -223 ms, worker admission wait by +228 ms and time from admission to the first output step retiring by -29 ms. Their mean send TTFT changed by +210 ms and ready TTFT by -14 ms. This is a post hoc diagnostic using the same requests on both stacks.

| Requests | Stack | Cold prefill/s | Client slot ms | Worker wait ms | Admission to first retirement ms | Other ms | Send ms | Ready ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 30 cold prompts | Guard | 57,171 | 1,924.3 | 1,285.8 | 1,365.0 | 27.4 | 2,678.2 | 4,602.5 |
| 30 cold prompts | Mooncake | 57,171 | 2,147.6 | 1,057.4 | 1,393.8 | 17.4 | 2,468.6 | 4,616.3 |
| Send p99 | Guard | 57,171 | 3,522.8 | 3,732.6 | 1,064.7 | 9.5 | 4,806.9 | 8,329.7 |
| Send p99 | Mooncake | 57,171 | 4,080.5 | 2,817.9 | 1,340.0 | 9.1 | 4,167.0 | 8,247.4 |
| Pair 07, request 56 | Guard | 57,171 | 3,346.2 | 4,142.4 | 1,159.0 | 10.4 | 5,311.7 | 8,657.9 |
| Pair 07, request 56 | Mooncake | 57,171 | 4,300.5 | 1,968.8 | 1,729.0 | 9.4 | 3,707.2 | 8,007.7 |

Worker wait runs from scheduler arrival to the first successful slot allocation. Service runs from that allocation until the step producing the first token retires. It includes interleaved work. Other is the remaining send time outside those intervals. We subtract durations measured on their own clocks. The **Send p99** rows follow each replay’s third-slowest request through every phase. Worker admission wait averaged 915 ms longer on Guard, while admission to the first output step took 275 ms less. The ready time of the selected request generally differs from the ready p99. Adding separate p99s is invalid.

In pair 07 the same 16,320-position prompt on replica 0 set send p99 for both stacks. It left the Guard client queue 954 ms sooner relative to readiness, then waited 2,174 ms longer for worker admission. Service after admission saved 570 ms. That request still got its first token 650 ms later from readiness. This example shows why a change in queue location only partly explains the tail.

For **all 217 requests**, the mean ready-to-first difference was +3.5 ms. Mean post-first time changed by -33.9 ms. Together these give -30.3 ms from dependency release to final answer. Weighted time per output token divides total post-first time by 2,944 later tokens. Median TPOT gives each request equal weight and takes the middle value. The two measures can move in opposite directions.

## All scored replays

| Pair | Stack | Cold prefill/s | Output tok/s | Weighted TPOT ms | Median TPOT ms | Send p99 s | Ready p99 s | GPU busy % | Excess fresh |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 05 | Guard | 57,171 | 214.28 | 79.61 | 35.22 | 4.843 | 7.870 | 97.2 | 0 |
| 05 | Mooncake | 57,171 | 214.05 | 84.27 | 36.42 | 4.523 | 8.035 | 97.0 | 448 |
| 06 | Mooncake | 57,171 | 211.07 | 85.44 | 33.20 | 4.499 | 8.307 | 95.2 | 448 |
| 06 | Guard | 57,171 | 214.71 | 81.45 | 35.83 | 4.522 | 8.303 | 96.5 | 896 |
| 07 | Mooncake | 57,171 | 210.18 | 81.22 | 31.74 | 3.707 | 8.008 | 96.0 | 448 |
| 07 | Guard | 57,171 | 214.63 | 80.99 | 37.42 | 5.312 | 8.342 | 96.3 | 0 |
| 08 | Guard | 57,171 | 217.28 | 81.72 | 38.74 | 4.442 | 8.097 | 97.0 | 0 |
| 08 | Mooncake | 57,171 | 213.53 | 84.68 | 36.15 | 4.352 | 8.273 | 96.5 | 448 |
| 11 | Guard | 57,171 | 218.22 | 75.36 | 34.78 | 5.625 | 8.364 | 96.3 | 0 |
| 11 | Mooncake | 57,171 | 213.76 | 82.74 | 37.48 | 4.115 | 8.383 | 95.9 | 448 |
| 18 | Mooncake | 57,171 | 216.53 | 79.34 | 29.46 | 3.806 | 8.408 | 96.0 | 448 |
| 18 | Guard | 57,171 | 215.12 | 83.61 | 37.50 | 4.097 | 8.248 | 97.1 | 0 |
| Mean | Guard | 57,171 | 215.71 | 80.45 | 36.58 | 4.807 | 8.204 | 96.7 | 149 |
| Mean | Mooncake | 57,171 | 213.19 | 82.95 | 34.08 | 4.167 | 8.236 | 96.1 | 448 |

The two launch orders gave mean differences of +2.81 output tokens/s with Guard first and +2.22 with Mooncake first. Omitting any single pair leaves a mean difference between +2.13 and +3.30 tokens/s. A descriptive paired 95% t interval is [-0.09, +5.13] tokens/s. Replays share one trace and only two allocations, and we selected this path after earlier experiments. The interval assumes independent pairs and does not capture hardware or workload generalization.

## Controls and correctness

- Each scored engine restarted with the original dependency trace, 217 prompts, 3,161 output tokens, concurrency 32, patched vLLM 0.35.0, GLM-5.3 NVFP4, FP8 MLA KV, 64-position pages, 10 GiB GPU and 8 GiB host KV per rank. Each TP4 replica used a 16,384-position step budget. Throughput divides 3,161 by the last client completion time. GPU busy is sampled activity.
- Both sides use the same [scheduler sources and flags](controls.csv), including the three-step join window and finish-aware holds. Guard also certifies eligible reader transfers in connector metadata. Native Mooncake Store is the control. Guard keeps copy-only prefetch, UCX RC with CUDA copies and native batched H2D. The same 141 false, 30 true and 46 absent session-final hints were attached to the same requests in every Guard trial. There are no extra device probes.
- Each allocation ran one unscored Mooncake warmup. The original workers reused cached FlashInfer choices. The fresh workers tuned from scratch during warmup. All scored ranks loaded their replica’s 22 cached choices. We fixed both confirmation pairs after seeing early results, kept both orders and included every scored run. Controller reconnections during startup used the same workers and never reran a scored client.
- The request keys, prompt hashes, dependencies, random seeds and requested lengths matched across all runs. All requests reached their requested length. No client, rank-key, initial credit or reported receive failures appeared. The branch passed 140 CPU tests. The [worker tests](../../../../../check_readers_only.py) cover event ordering, failed transfers, claim lifetimes and mixed rank configurations.

| Comparison | Cold prefill/s | Pairs | Same first token out of 217 | Same whole output out of 217 |
| --- | ---: | ---: | ---: | ---: |
| Guard vs Mooncake | 57,171 | 6 | 166–176 | 23–30 |
| Guard repeats | 57,171 | 7 | 170–187 | 20–31 |
| Mooncake repeats | 57,171 | 7 | 166–174 | 17–29 |

Independent repetitions on the same stack also produced different outputs. This check describes observed agreement under dynamic batching. It cannot establish numerical equivalence or byte-level KV integrity.

Mooncake logged a conditional DMA-BUF alignment warning in pairs 05, 06, 11, 18. The warning depends on kernel fix `15fe76e23615`. The logs do not establish the kernel patch status or a bad transfer. Excluding the flagged pairs leaves 2 wins in 2 comparisons and a mean difference of +4.10 output tokens/s. The primary analysis retains all pairs.

## Reproduction

The [measured patch](measured.patch) applies to the [pinned R′ base](https://github.com/Flasew/kvcr/tree/0a1b758c53e229790a94d10693718e5913b4d8be). We verified all 71 [source hashes](sources.csv) under gd35 and src/kvcr against the deployed source files. The current [branch implementation](../../../../../gd35/worker.py) preserves separate optional metadata code. We measured the pinned overlay. To reproduce that worker, save the patch outside a clean checkout of the pinned commit and run `git apply /path/to/measured.patch` from the repository root. Verify the checkout by running `python3 -B check.py --verify-source /path/to/checkout` from this results directory.

Run `python3 -B check.py` in this directory to check the tables, accounting identities, p99 selection, time matches and controls. Run `python3 -B plot.py` with Matplotlib and `python3 -B latency.py` to redraw the charts. The exported CSVs omit prompts, generated tokens, host identifiers and credentials.

- The original allocation has [clients](endpoints.csv), [worker receipts](receipts.csv), [step accounting](account.csv), [matched decode](timings.csv), [cold requests](roots.csv) and [agreement](agreement.csv).
- The confirmation allocation has [clients](fresh-endpoints.csv), [worker receipts](fresh-receipts.csv), [step accounting](fresh-account.csv), [matched decode](fresh-timings.csv), [cold requests](fresh-roots.csv) and [agreement](fresh-agreement.csv).

[All Guard paths and controls](../../../README.md)
