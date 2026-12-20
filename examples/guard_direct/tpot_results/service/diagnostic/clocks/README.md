<!-- SPDX-License-Identifier: Apache-2.0 -->

# Does clock drift explain slower isolated decode?

**Sustained clock drift looks unlikely on the deployment with clock telemetry.** Across 20 matched comparisons against Mooncake, Guard took 250 µs longer per isolated interval. The gap was 223 µs when both workers held the same sampled clock throughout service. Brief dips could go unseen. GPU readings are about 250 ms apart and typical intervals last 11 ms.

![Observed Guard minus Mooncake time per replay pair, with and without the constant-clock filter](clocks.svg)

## Results

The [serving analysis](../../account.md) matches isolated one-position intervals by schedule and context. Each comparison below uses the median of within-pair medians. The last column subtracts Mooncake from Guard. Cold prefill is measured in fresh positions/s across both TP4 replicas. The 20 later pairs cover several Guard variants and test a shared hardware explanation. They do not estimate one policy’s effect.

<!-- RESULTS -->
| Comparison or filter | Cold prefill/s | Matches | Guard slower | Median gap (µs) |
| --- | ---: | ---: | ---: | ---: |
| Original R′, power available | 57,171 | 506 | 24/24 | +390 |
| Original R′, power and queue limits | 57,171 | 225 | 23/23 | +387 |
| Later trials with clock telemetry | 57,171 | 472 | 18/20 | +250 |
| No sampled dip throughout service | 57,171 | 292 | 18/20 | +223 |
| Guard’s hottest GPU no hotter | 57,171 | 303 | 17/20 | +217 |
| Every Guard GPU no hotter | 57,171 | 179 | 14/19 | +187 |
| Mean power within 20 W | 57,171 | 163 | 17/20 | +294 |
| Queue delay at most 100 µs | 57,171 | 463 | 19/20 | +250 |
| Early short prefill | 57,171 | 144 | 5/6 | +216 |
| Early short prefill, no sampled dip | 57,171 | 69 | 6/6 | +213 |
| Combined changes | 57,171 | 73 | 3/4 | +103 |
| Combined changes, no sampled dip | 57,171 | 45 | 3/4 | +137 |

Of 20,476 GPU readings with clock data, 20,455 showed 2,062 MHz on the streaming multiprocessors (SMs). Of the 21 lower readings, 18 fell in the first 500 ms. All reported 3,996 MHz memory and P0. Temperatures ranged from 24 to 45 °C. The median increase between the first and last ten readings per GPU was 2.4 °C.

Median sampling periods were 250 ms for GPU readings and 20.3 ms for rank scheduling. The largest within-worker spread of the wall-to-monotonic clock offset was 21.44 µs.

All 472 matched intervals in the later Mooncake comparisons had identical sampled clocks on all ranks on both sides, including the bracketing readings. Only 2 had timestamps from all ranks inside both intervals. Requiring a 2 ms margin at both edges leaves 1.
<!-- END -->

## Interpretation

The chart’s model assumes identical work and time inversely proportional to the worker’s mean SM clock. The sampled differences predict between −4.6 and +1.8 µs across the 20 pairs. To explain the observed differences by frequency alone at a 2,062 MHz reference would require a median deficit of 46 MHz. Different work or synchronization can also change elapsed time. Power draw responds to the workload and cannot identify a power cap.

## Verification

Run `python3 -B check.py` here with standard Python 3. It reconstructs [pair summaries](pairs.csv), [filter results](sensitivity.csv), the table and chart from [rank summaries](ranks.csv) and [matched intervals](intervals.csv). It also checks counts and medians against the [original matches](../../retire.csv) when available. Four extra Guard comparisons in the CSVs reuse clients and stay outside the Mooncake totals.

The original 48 clients recorded power and utilization. The later 44 added clocks and temperature. Each replica’s scheduler recorded paired wall and monotonic timestamps. GPU timestamps bracket each interval on that worker’s wall clock. Durations and the enclosing Linux scheduling samples use monotonic time. The power filter compares the four-GPU mean at the prior sample. The temperature filters compare the prior maximum or corresponding ranks. The queue filter limits runnable delay for each rank’s main thread across the enclosing samples on both sides. It misses blocked waits.

These exploratory filters change which intervals contribute. Intervals can share a replay or sensor sample. The public data start after matching and clock alignment. To investigate shorter dips, measure GPU cycles and elapsed time around the same graph replay on each rank, and compare with the [existing device measurements](../device/README.md).
