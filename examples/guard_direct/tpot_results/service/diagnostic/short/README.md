<!-- SPDX-License-Identifier: Apache-2.0 -->

# Earlier KV restores for short prefills

Can a short prefill hide the remaining restore work? The candidate submits a certified shared read **before the forward pass** if any row advances more than one position and the entire batch schedules at most 2,048 positions. Other certified reads keep their usual post-sampling dispatch. The guard still checks reservations and fallbacks. The change leaves routing, hints, scheduling and 32-page DMA windows intact. See [Tested implementation](impl/README.md).

**New [same-build controls](controls/README.md) measured late cleanup in 7 of 12 eligible batches with the switch off and 0 of 8 with it on.** Guard beat Mooncake twice in those triplets, bringing its count to three wins out of six. The overall difference was −0.06 output tokens/s. The original comparison follows.

The restore timing worked as intended. No targeted batch missed retirement in four replays. The throughput benefit did not repeat. In [two of the slower runs](skew.md) the last response came from the replica with substantially more fresh prefill work. One restored just three pages for that last request and the other restored none. All comparisons use the [same socket-local memory setup](impl/README.md) after restaging one portion of the private model mirror.

<!-- BEGIN RESULTS -->
**Against Mooncake.** Guard had higher throughput in 1/4 completed pairs. The mean difference was −0.99 output tok/s. Median and weighted TPOT changed by −0.87 and −3.39 ms. Send and ready TTFT p99 changed by +0.418 and +0.303 s.

**Against the historical Guard runs.** The late fraction changed by −65.6 percentage points and the sum of positive offsets by −37.55 ms per replica. The median retirement interval changed by −3.13 ms. A longer interval can hide a slow restore.

![Paired client outcomes and historical versus live restore timing](short.svg)

### Client results in execution order

| Run | Cold prefill/s | Output tok/s | Median TPOT ms | Weighted ms | Send p99 s | Ready p99 s | Decode rounds | GPU busy | Preemptions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 74r | 57,171 | 219.77 | 33.11 | 81.04 | 5.068 | 8.537 | 339 | 97.5% | 0 |
| 74z | 57,171 | 213.85 | 38.94 | 84.23 | 4.693 | 8.188 | 378 | 95.6% | 0 |
| 75z | 57,171 | 217.06 | 29.77 | 80.99 | 4.618 | 8.049 | 375 | 97.0% | 0 |
| 75r | 57,171 | 214.84 | 33.39 | 83.34 | 3.955 | 7.935 | 358 | 96.8% | 0 |
| 76z | 57,171 | 214.61 | 34.82 | 83.20 | 3.937 | 7.742 | 378 | 96.1% | 3 |
| 76r | 57,171 | 212.45 | 31.61 | 77.39 | 5.138 | 8.511 | 398 | 96.6% | 0 |
| 77r | 57,171 | 209.52 | 35.11 | 79.70 | 4.707 | 8.155 | 410 | 96.3% | 0 |
| 77z | 57,171 | 215.00 | 33.18 | 86.60 | 3.948 | 7.947 | 374 | 97.0% | 0 |

Guard and Mooncake within pairs matched on 81.1% of first tokens and 12.2% of full outputs.

Mooncake repeats matched on 80.3% of first tokens and 12.7% of full outputs.

### Eligible restore batches

| Run | Cold prefill/s | Replicas | Batches | Jobs | Late | Submit ms | Retire ms | Cleanup ms | Overhang ms/replica |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R′ archive | 57,171 | 48 | 218 | 337 | 143 | 73.26 | 82.27 | 5.28 | 37.55 |
| 74r | 57,171 | 2 | 6 | 9 | 0 | -2.18 | 66.55 | -45.34 | 0.00 |
| 75r | 57,171 | 2 | 16 | 20 | 0 | -3.57 | 76.29 | -64.90 | 0.00 |
| 76r | 57,171 | 2 | 10 | 14 | 0 | -1.09 | 85.15 | -77.31 | 0.00 |
| 77r | 57,171 | 2 | 11 | 18 | 0 | 0.41 | 79.15 | -61.96 | 0.00 |
| Early dispatch | 57,171 | 8 | 43 | 61 | 0 | -2.20 | 79.15 | -65.60 | 0.00 |
<!-- END RESULTS -->

## What the comparisons measure

**Client performance.** Four pairs compare early dispatch Guard (r) with native Mooncake (z) in the order 74r → 74z, 75z → 75r, 76z → 76r and 77r → 77z. Each cold run replays 217 dependent requests at concurrency 32 on two TP4 GB200 replicas. Both stacks use GLM-5.3 NVFP4, vLLM 0.35, 10 GiB GPU and 8 GiB host KV per rank. Graph timing and kernel profiling are off. The measured cold prefill reference is 57,171 fresh prompt positions/s across both replicas.

- Output rate divides 3,161 tokens by client wall seconds. Median time per output token (TPOT) weights each request equally. Weighted TPOT divides total time after first tokens by 2,944 subsequent tokens.
- Send time to first token (TTFT) starts at dispatch. Ready TTFT starts at dependency release and includes waiting for a client slot. Each p99 is the 215th smallest observation among 217 requests. The two p99s may come from different requests.
- Decode rounds sum across both replicas. First-token and full-output agreement use shared prompts and controls. These checks cannot establish numerical equivalence.

**Restore timing.** The baseline is 24 earlier R′ runs, each with two replicas. They ran at different times and on different deployments. There is no simultaneous unmodified Guard control. The live pairs measure the full stack against Mooncake. A timing change relative to history cannot isolate the connector change.

Each timing observation is one admitting scheduler step on one replica. One batch can contain several restore jobs. The offset for the last cleanup spans all jobs and all four ranks. A batch counts once, even if several ranks finish late.

- **Submit** measures first submission relative to the first scheduler entry observing retirement of the preceding step. **Retire** is the interval from that entry to the first entry observing retirement of the admitting step.
- **Cleanup** measures last cleanup relative to the latter entry. Positive offsets count as late. Negative values mean cleanup finished earlier. The three timing columns show medians over eligible batches.
- **Overhang** sums positive cleanup offsets and divides by all replica runs, including those without an eligible batch. These offsets can overlap each other and other work. They cannot be interpreted as recoverable wall time.

## Verification

Run `python3 -B check.py` in this directory. The checker recomputes the summaries and figure from [client totals](clients.csv), [paired differences](contrasts.csv), [output comparisons](agreement.csv), [eligible historical batches](archive.csv), [all live certified batches](dispatch.csv) and [per-replica counts](replicas.csv). The preparation stage checks client timestamps, source and per-rank phase receipts privately. The standalone checker uses de-identified totals, relative timestamps and recorded client quantiles.
