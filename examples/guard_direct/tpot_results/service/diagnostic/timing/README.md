<!-- SPDX-License-Identifier: Apache-2.0 -->

# How much client time can faster graph replay recover?

**A 300 µs saving per graph would cover about 46 ms of the 402 ms difference in the latest instrumented replay**, assuming the original work and timing outside the graphs stayed fixed. This is a sensitivity calculation. It predicts neither how scheduling would change nor a hard upper bound.

![Difference in elapsed time by component for six comparisons](parts.svg)

## What changed in the fixed-input study?

The [fixed-input check](../shapes/README.md) measured a 299.5 µs difference for the same tokens and contexts before client traffic. In the subsequent live trace, 71r ran 306 full decode graphs across its two replicas and 71z ran 274. Holding other time constant and giving all 306 Guard graphs the same 299.5 µs reduction removes 45.8 ms on the mean replica clock. That would move the client from **208.55 to 209.19 output tokens/s**. Mooncake delivered 214.23.

**Why did the total time in graphs differ by 150.8 ms?** At Mooncake’s observed mean duration the 32 extra calls cost 171.4 ms on the mean replica clock. Guard’s shorter unadjusted mean offsets 20.6 ms of this. Guard ran more narrow batches. A shorter raw average can coexist with a slower graph for identical inputs. The [matched steps](../shapes/service.csv) and the average over all executed batches answer different questions.

**Where did the rest go?** The steps outside full graph mode contributed a 245.5 ms difference. Each of these steps processed new prompt positions. They also processed decode tokens in 95 of 100 Guard steps and 98 of 101 Mooncake steps. No step matched across stacks on all of replica, total positions, request count, fresh and decode counts, and total context. The 245.5 ms figure combines batch composition, initialization, execution and contention. It cannot identify a per-token prefill penalty.

## Time accounting

| Pair | Cold prefill/s | Inside FULL | Rest of FULL step | Other steps | Between steps | Residual | Wall Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 31r − 31z | 57,171 | -119.1 | +4.6 | +97.7 | -164.1 | +65.0 | -115.8 |
| 32r − 31z | 57,171 | -30.1 | +7.7 | -41.3 | -61.3 | +44.6 | -80.3 |
| 33r − 33z | 57,171 | -25.4 | +22.4 | +308.5 | +9.8 | -5.5 | +309.8 |
| 34r − 34z | 57,171 | +91.6 | +7.7 | -100.5 | +2.9 | -50.3 | -48.6 |
| 36r − 36z | 57,171 | -80.5 | +4.3 | +157.3 | -5.7 | +9.7 | +85.0 |
| 71r − 71z | 57,171 | +150.8 | +9.8 | +245.5 | +66.9 | -71.4 | +401.6 |

Values are milliseconds per replay, Guard minus Mooncake. FULL is vLLM’s full CUDA graph replay mode. We first average the four rank measurements at each step, then sum by replica and average the two totals. The full graph plus the rest of that step equals the device time through sampling. Other steps include the **entire** step when it does not use a full graph. Between steps is the gap from one end marker to the next start marker on the same rank. The residual is the client wall time minus these intervals. It includes startup and completion edges, replica imbalance and any timing differences between clocks.

This partition adds to elapsed time by construction. Replicas overlap, so it does not identify the causal path through the request dependencies. An earlier graph can change arrivals, batching, routing and the time a replica waits for more work. For example, Guard’s longest gap on replica 0 was about 211 ms. After the previous request finished, the scheduler had no waiting request. The next arrival appeared about 168 ms later. Crediting the entire gap to the connector would overstate its cost.

## Sensitivity to the first large step

At the 16,384-position cap, dropping each replica’s first such step reduced the mean difference from 5.5 to 1.0 ms. The median stayed slightly lower on Guard. Both stacks logged first-use Triton warnings. Those warnings do not time compilation. The capped batches still contain different mixes of contexts and decode work, so we retain every step in the accounting above.

| Run | Cold prefill/s | Drops per replica | Capped steps | Mean ms | Median ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 71r | 57,171 | 0 | 24 | 583.33 | 575.03 |
| 71r | 57,171 | 1 | 22 | 575.40 | 574.84 |
| 71z | 57,171 | 0 | 26 | 577.81 | 575.55 |
| 71z | 57,171 | 1 | 24 | 574.37 | 575.26 |

## Individual client results

| Client | Cold prefill/s | FULL calls | Mean graph ms | Other steps | Mixed | Output tok/s | Weighted TPOT ms | Send p99 s | Ready p99 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 31r | 57,171 | 253 | 11.44 | 104 | 102 | 212.44 | 83.10 | 4.675 | 8.372 |
| 31z | 57,171 | 299 | 10.47 | 101 | 97 | 210.80 | 78.19 | 5.077 | 8.281 |
| 32r | 57,171 | 278 | 11.05 | 97 | 94 | 211.94 | 79.78 | 3.914 | 8.199 |
| 33r | 57,171 | 289 | 10.81 | 108 | 103 | 207.54 | 90.14 | 4.405 | 8.452 |
| 33z | 57,171 | 304 | 10.44 | 105 | 100 | 211.85 | 78.92 | 5.173 | 8.100 |
| 34r | 57,171 | 278 | 10.89 | 101 | 98 | 215.62 | 85.02 | 4.311 | 7.998 |
| 34z | 57,171 | 264 | 10.78 | 105 | 103 | 214.91 | 82.51 | 4.439 | 8.367 |
| 36r | 57,171 | 262 | 11.03 | 103 | 101 | 210.54 | 85.22 | 4.119 | 8.077 |
| 36z | 57,171 | 275 | 11.09 | 104 | 102 | 211.74 | 79.60 | 4.524 | 7.913 |
| 71r | 57,171 | 306 | 10.58 | 100 | 95 | 208.55 | 81.73 | 3.997 | 8.594 |
| 71z | 57,171 | 274 | 10.71 | 101 | 98 | 214.23 | 79.60 | 5.127 | 7.858 |

Cold prefill is the separately measured reference in fresh positions/s for two TP4 replicas. Weighted TPOT uses 2,944 post-first tokens. Send p99 starts at dispatch and ready p99 at dependency release. Counts sum both replicas. Mixed counts refer to other steps that included decode. The client trace, scheduling rule and budgets are held fixed. These are instrumented diagnostics and remain separate from the [ordinary replays](../../README.md).

[31r and 32r](../device/README.md) tested deferred and standard communicator initialization against the same 31z. 33r forced a first restore through page owners. [34r and 36r](../queues/README.md) kept the deferred communicator and respectively tested 32 CUDA connections on both stacks and kernel profiling on both stacks. Profiling changed launch overhead. [71r and 71z](../shapes/README.md) used the pre-service input probe. These comparisons are not independent repeats of a single treatment.

Run `python3 -B check.py` and `python3 -B plot.py` to reproduce the report from [Guard steps](guard.csv), [Mooncake steps](moon.csv) and [client measurements](clients.csv). These files contain 4,211 worker steps from 11 clients and omit request identifiers.
