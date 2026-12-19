<!-- SPDX-License-Identifier: Apache-2.0 -->

# Why does decode still cost more between restores?

[Main comparison](../../README.md) · [First restore experiment](../README.md) · [Paired interval summaries](paired.csv)

The extra time is present even between transfers. In the 24 earlier pairs with the same bounded-wait scheduler, 506 tightly matched decode intervals had no adjacent restore admission or multi-position work, no pending KV signal on either stack and no recorded overlapping Guard job. **Guard was slower in every pair**, by a median 0.390 ms across the 24 pair medians. Removing the observations after a natural fallback leaves 504 intervals and the same median to three decimal places.

![Guard minus Mooncake by nearby admissions, prefill and transfer activity](matched.svg)

The first three rows split 1,699 matches by nearby work. A restore takes precedence if both a restore and a prefill were nearby. The bottom two rows repeat the matching with stricter tolerances and select subsets. Restricting to empty queues and no arrivals, admissions, stalls, finishes, preemptions or synchronous loads leaves 187 matches in 23 pairs. The leftmost point is 52r versus 52z, with just one eligible interval. All qualifying pairs are shown.

In the single **89r** experiment the strict no-transfer subset included 23 matches against 86z, with a median difference of +0.302 ms. This is within the earlier range. The one-time restore could still have an effect. The pilot gives no evidence that it eliminated the delay.

## How the intervals were matched

For each nonempty scheduled batch containing only decode positions, take the time between successive scheduler observations where the processed sequence advances by one. Only emitted tokens after the first count. Inside each matched replay pair, require the same replica index, active width, output count, pipeline lag and side of the last prefill. Require identical patterns of async restore admissions and multi-position work at offsets −1, 0 and +1 in the nonempty schedule. An admission is evidence of scheduling. The traces cannot reveal the timing of Mooncake DMA.

The primary comparison limits differences to 4,096 mean and 12,288 maximum context positions and 20 percentage points of schedule progress. Rank the candidate pairs by the sum of absolute differences in mean context divided by 1,024, maximum context divided by 8,192, fractional progress times ten and total adjacent restore pages divided by 384. Select the closest available pair first, breaking ties by sequence order and using each interval at most once. Elapsed time plays no role in selection.

The strict comparison also requires equal pending-KV flags and limits differences to 2,048 mean and 8,192 maximum context positions, ten percentage points of progress and 128 pages. The last two rows exclude any Guard submit-to-cleanup window crossing the interval and require both pending flags to be false. Aggregate within a replay pair by median, then take the median across pairs. Multiple intervals in a replay are correlated. The design covers a subset of decode and cannot forecast throughput.

## Can cheaper polling close that gap?

We tested an opt-in scheduler change on CPU. The flag `D35_SHARED_POLL=1` reuses one immutable encoded message for a standalone poll when the TP4 quorum is idle. Each rank still receives its own request on its sequenced channel. Only four fully empty typed replies can bypass the normal merge. Order, rank validation, backpressure, inventory changes, statistics, errors and the post-store barrier remain in place. The option defaults off.

| CPU measurement | Cold prefill reference, positions/s | Paired blocks | CPU saving per call, µs | Blocks faster |
| --- | ---: | ---: | ---: | ---: |
| Fixed wire traffic, four immediate replies | 57,171 | 16 | 5.59 | 16 |
| Four local sockets, 6 decoders | 57,171 | 12 | 15.40 | 8 |
| Four local sockets, 9 decoders | 57,171 | 12 | 10.29 | 10 |

Each result is the median paired difference in block means, with alternating order. The fixed test verifies identical bytes for each rank and executes 3,000 measured cycles per block and arm. The socket test times the full scheduler manager with four local responders in a separate process, 64 calls per block and 10 ms sleeps. The existing manager defers another poll while an earlier one is outstanding. Over 768 calls per arm there were 767 polls on both arms at width six, and 768 baseline versus 764 optimized at width nine.

The CPU effect is small compared with the measured interval gap. Scheduling overlaps device work. The 57,171 positions/s reference comes from the live two-replica GLM-5.3 setup and supplies context only. **No serving run used this patch.** Device timing in a separate diagnostic run would distinguish time inside the CUDA graph from gaps between launches.

## Reproduce

Run `python3 -B matched.py` to verify the reported aggregate comparisons and hashes. Add `--plot` with Matplotlib installed to regenerate the figure. This script reads the [24-pair summary](paired.csv), two neighboring comparison manifests and the three [fixed](fixed.csv), [six-decoder](bench-6.csv) and [nine-decoder](bench-9.csv) CPU measurements. Private worker and client traces are required to redo the original interval selection.

Apply exactly one patch with `git apply` from the repository root in an isolated checkout. The [measured-source patch](measured.patch) targets the [pre-metadata implementation](https://github.com/Flasew/kvcr/commit/0a1b758c53e229790a94d10693718e5913b4d8be). The [fork patch](fork.patch) targets the later source with compact READY replies. Verify the matching input and output hashes in [identity.json](identity.json). Both passed the eight focused tests and the five bounded-drain checks. The fork also passed eleven compact READY checks.

Use the existing Direct Guard CPU test environment with the repository's examples/guard_direct, src, root and tests/unit on PYTHONPATH and VLLM_SOURCE_ROOT pointing to the vLLM 0.35 source. Run `python3 -B check_poll_once.py` and `python3 -B fixed.py` from this directory. For the socket witness run `python3 -B bench_ipc.py --width 6 --ms 10 --iterations 64 --rounds 12` and repeat with width 9. The standalone socket harness retains just the two measured variants. Socket tests require permission to create local Unix sockets.
