<!-- SPDX-License-Identifier: Apache-2.0 -->

# Does going first explain Guard’s slower decode?

**Guard had longer isolated decode steps in all 24 original comparisons, including all 12 that started Mooncake first.** Both engines loaded cached FlashInfer settings on both replicas. Cold tuning is therefore insufficient to explain the repeated service gap. In the [live delayed-startup test](live/README.md), the graph slowed by 319 µs when Guard initialized I/O after capture, after adjusting for drift in the eager control.

[The component experiment](resources/README.md) located a 317 µs increase at Fanout initialization. Opening the KVCR client and registering the cache had a median effect of +0.2 µs.

![Difference in isolated decode step duration across orders](order.svg)

## Evidence from the earlier clients

| Comparison | First stack | Cold prefill/s | Pairs | Longer Guard steps | Median gap µs | Mean output Δ tok/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Original Guard | Guard | 57,171 | 12 | 12 | +408.7 | -0.32 |
| Original Guard | Mooncake | 57,171 | 12 | 12 | +378.4 | -0.15 |
| All variants including original | Guard | 57,171 | 22 | 22 | +352.0 | -0.95 |
| All variants including original | Mooncake | 57,171 | 22 | 20 | +370.8 | -0.65 |

The unit is one pair of complete replays. Positive times mean Guard took longer. Positive rates mean Guard delivered more output tokens/s. Each step estimate is the median of the pair’s matched [isolated scheduler intervals](../clocks/README.md). The table uses the median of these estimates and the mean of the throughput differences. The last two rows include the first two. Cold prefill is the measured reference in fresh prompt positions/s for the two replicas.

We checked that the earlier run finished before the next one began on the same two workers. We required both replica logs in each arm to report loading 22 configurations at the same cache key with no new FP4 MoE tuning pass. The [order records](ordering.csv) use R for Guard and Z for Mooncake. The key identifies the cache path. We did not compare the bytes of the tuning files.

**How can a consistent step loss coexist with occasional throughput wins?** A busy server also spends time on prefill, overlapping transfers and waiting for other work. A bigger batch completes more tokens per step. The two replicas progress at the same time. The number of isolated steps on the critical path varies, so these medians alone cannot predict the winning stack. They do make isolated decode a better target for a controlled experiment than another change to prefix admission.

## Experiment to distinguish capture from runtime effects

The private I/O thread creates the KVCR client, registers memory, pins host buffers, attaches shared readers and starts its own TP collective group. In standard Guard this happens before CUDA graph capture. Moving this initialization to the cache-ready callback lets us measure a single captured graph both before and after creating those resources.

1. Time the [same inputs](../shapes/shape.py) after graph capture and again after the cache-ready callback. Run Mooncake, eager Guard and delayed Guard on the same two TP4 workers. Use the same scheduling, routing, hints and budgets.
2. For each replica and shape subtract the first timing from the second. Subtract the same change on eager Guard to account for repeating the probe. Check that hidden-state digests and capacity agree.
3. If the graph becomes slower as the actor starts, examine resources that remain active while serving. If both timings remain faster than eager Guard, examine allocations or choices made during capture. If both remain slow, look at earlier initialization, including model and cache setup.
4. Verify a promising change separately with repeated, order-balanced live clients. Check throughput, both first-token clocks, weighted TPOT and completed work together.

The [opt-in patch](branch.patch) changes two Direct Guard files on this branch. Set `D35_DEFER_ACTOR=1` to start the I/O thread after capture or `0` to instrument the original order. An unset variable preserves eager startup. The new path requires all four ranks to finish capture and agree on settings. It rejects early dispatch and verifies the actor and allocations before returning control to vLLM. CPU Guard services still start during the original layout exchange.

**The portable branch patch passed CPU tests.** All 120 checks in the portable suite passed with simulated GPU operations and local sockets. The [GPU study](live/README.md) used the equivalent patch on the pinned experimental build. The [source manifest](identity.json) identifies the branch version, file hashes and the source patch used on the pinned experimental build. The branch contains optional metadata changes, so its patch has different context. Both variants make the same line additions and deletions.

From this folder, `python3 -B check.py` checks the order table and plot against the [step estimates](../clocks/pairs.csv) and [client clocks](../../account.csv). With the project’s test dependencies and `VLLM_SOURCE_ROOT` pointing to the source tree of the patched vLLM 0.35.0, run `python3 -B cpu.py` on Linux. It applies the patch to a temporary copy of the committed checkout, checks [startup](test_actor.py), [optional metadata](metadata_startup.py) and worker behavior, and leaves the checkout unchanged. The [log checker](receipts.py) validates each rank’s startup relative to capture.
