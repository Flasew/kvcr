<!-- SPDX-License-Identifier: Apache-2.0 -->

# Does Guard lose time inside the CUDA graph?

**Most of the usual Guard gap fell inside graph replay.** Against Mooncake, the median difference across 26 matched decode steps was +80 µs inside and +8 µs outside. Even when both runs had already submitted the graph, the estimate stayed near +82 µs inside. This makes a late host launch an unlikely explanation for that subset. The measurements do not isolate a kernel or prove that KV traffic caused the gap.

These five **instrumented replays** stand apart from the [throughput comparison](../replica/README.md). Each served the same 217 GLM-5.3 requests on two TP4 GB200 replicas with the same bounded-wait scheduler, router and KV budgets. **31r** deferred initialization of Guard’s private TP4 communicator until after graph capture. **32r** kept usual initialization. Both share the **31z** Mooncake control. **33r** routed [one real restore](../first_restore/README.md) through the page owners against a fresh control, **33z**.

![Median paired decode time inside and outside full CUDA graph replay](timing.svg)

**Compare the two Guard settings directly.** The two comparisons against 31z share only six Mooncake steps. Just three of those steps link the same Guard steps as the direct comparison. Subtracting the two estimates would suggest a 160 µs penalty for deferral. Direct matching gives −11 µs, switching to +74 µs after filtering. Neither setting wins consistently.

## Timing with and without the queue filter

Values are median paired differences in **µs**, first run minus second. Each fraction counts pairs with a longer graph in the first run over all matched pairs in that column. Cycle includes the gap since the previous sampling step. Cold prefill is the measured reference in fresh prompt positions/s across the replica pair.

| Runs | Steps | Cold prefill/s | Longer / n | Cycle | Filtered longer / n | Filtered inside | Filtered outside | Filtered cycle |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 31r − 31z | all | 57,171 | 24/31 | +269.1 | 17/22 | +261.4 | +8.6 | +269.6 |
| 31r − 31z | separated | 57,171 | 13/16 | +255.1 | 11/14 | +243.5 | +9.0 | +255.1 |
| 32r − 31z | all | 57,171 | 21/26 | +87.6 | 14/17 | +81.9 | +4.9 | +85.9 |
| 32r − 31z | separated | 57,171 | 14/17 | +88.5 | 11/13 | +81.9 | +4.2 | +85.9 |
| 31r − 32r | all | 57,171 | 13/28 | −10.0 | 9/16 | +74.2 | +0.04 | +74.2 |
| 31r − 32r | separated | 57,171 | 8/18 | −10.0 | 6/13 | −4.1 | +0.03 | −2.7 |
| 33r − 33z | all | 57,171 | 9/18 | −12.9 | 5/12 | −80.9 | +4.9 | −77.5 |
| 33r − 33z | separated | 57,171 | 4/10 | −77.5 | 2/8 | −107.0 | +3.7 | −104.2 |

**33r includes three matches before activation.** Restricting it to the 15 steps scheduled after all four ranks completed the selected restore gives −64 µs inside. All 12 queue-filtered matches follow activation. This one comparison lacks a simultaneous usual Guard control.

**Event boundaries.** Same-stream events surround the worker step from execution through sampling and bracket the FULL graph call. Outside equals step minus graph on each rank. We take each metric’s median over four ranks, subtract within each pair, then take the median across pairs. Medians need not add. Graph time includes dependencies and resource contention. Work on other streams can overlap.

**Queue filter.** All eight rank observations must have a host replay interval below 100 µs and an estimated submission lead above 1 ms. Starting at scheduler exit, propagate earliest device marker times by adding 99.5% of each same-stream interval and taking the later of that estimate and the previous marker’s host timestamp. Subtract the host timestamp after recording the graph end marker from the estimated earliest graph start. This sensitivity check assumes timer accuracy. It changes the sample and cannot rule out waits inside the graph.

**Matching.** We independently match emitting decode steps with equal replica, width, padding, output count, pipeline lag, pending KV state, side of final prefill and nearby prefill and restore patterns. Limits are 2,048 mean and 8,192 maximum context positions, 128 nearby pages and ten percentage points of progress. Separated steps exclude asynchronous restore admissions and multi-position work at that step and its two neighbors. Earlier transfers can still overlap. The matched steps share a replay and are correlated.

Run `python3 -B check.py` here to reproduce the [summary](summary.csv) and figure from [rank medians](steps.csv), [pairings](matches.csv) and [eligible counts](eligible.csv). The summaries omit raw traces. The [observer](observe.py) ran on both stacks with `D35_DEVICE_OBSERVER=1`. The [deferral patch](defer.patch) ran with `D35_DEFER_FANOUT=1` on 31r and `0` on 32r.
