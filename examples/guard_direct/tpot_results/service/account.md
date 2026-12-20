<!-- SPDX-License-Identifier: Apache-2.0 -->

# When does faster token delivery help the whole replay?

[Serving results](README.md) · [Per-run measurements](account.csv) · [Matched decode intervals by pair](retire.csv)

**On the six early-restore pairs, the average request spent 17.16 ms less waiting after its first token, but 20.22 ms longer getting that first token.** From dependency release to the final response, Guard averaged 2,422.67 ms and Mooncake 2,419.61 ms. The mean difference was +3.06 ms. This comparison uses the same 217 requests in each replay. Individual requests, including the slowest ones, can fare quite differently.

Each row uses its own controls on two TP4 GB200 replicas. The first six rows subtract Mooncake. The last two compare Guard to Guard and reuse the enabled arms. All differences are first minus second, so negative latency differences favor the first stack. The reference prefill rate measures fresh positions per second across the two replicas.

## Three different clocks

- **Queue** runs from dependency release to client dispatch. **Send TTFT** runs from dispatch to the first token. Their sum is **ready TTFT**.
- **After first** runs from the first token until completion. It equals weighted time per output token (TPOT) multiplied by 2,944 subsequent tokens and divided by 217 requests.
- **Ready to end** is ready TTFT plus time after the first token. We calculate the p99 directly from the 215th smallest request duration in each replay. Adding p99s would mix different requests.

All times below are in milliseconds. The entries are differences of request means averaged across pairs, except for the last column, which averages differences of per-replay p99s.

| Comparison | Pairs | Cold prefill/s | Queue | Send TTFT | Ready TTFT | After first | Ready to end | Ready to end p99 |
| --- | ---: | ---: |  ---: | ---: | ---: | ---: | ---: | ---: |
| Original Guard R′ | 24 | 57,171 | +2.60 | −10.08 | −7.48 | +14.32 | +6.84 | +121.24 |
| One copy stream | 2 | 57,171 | +5.68 | +23.17 | +28.84 | +7.11 | +35.95 | +102.12 |
| First owner transfer | 4 | 57,171 | +1.65 | +13.13 | +14.78 | +6.33 | +21.11 | +181.67 |
| Adaptive placement | 4 | 57,171 | +12.53 | −61.65 | −49.13 | +69.75 | +20.62 | +222.08 |
| Early short prefill | 6 | 57,171 | +4.10 | +16.11 | +20.22 | −17.16 | +3.06 | +38.20 |
| Both restore changes | 4 | 57,171 | +18.80 | −32.09 | −13.29 | +38.88 | +25.60 | +129.63 |
| Early − disabled Guard | 2 | 57,171 | +5.41 | −19.42 | −14.01 | +19.30 | +5.29 | −26.17 |
| Placement − local Guard | 2 | 57,171 | −25.87 | −3.18 | −29.05 | −17.23 | −46.29 | +101.71 |

The [two timing-switch comparisons](diagnostic/short/controls/README.md) show the opposite shift to the six comparisons against Mooncake. Enabling early dispatch saved 14.01 ms to the first token on average, then cost 19.30 ms after it. Different request assignments, batch shapes and arrival times can all contribute. A request that gets its first token later can have less remaining time even when it finishes at the same instant.

## What lowered weighted TPOT?

We classified each retirement interval by the work of the batch that just completed. A **one-position** batch advances each row by one position and can include the last token of a prompt. A **mixed** batch advances at least one row by more than one position. For this analysis large mixed batches process at least 4,096 prompt positions. This definition is independent of the 2,048-position dispatch rule.

Each interval contributes its duration times the number of post-first tokens it emitted, divided by 2,944. **Other** includes intervals where an active request emitted nothing and the difference between the client and scheduler clocks. The columns sum to the difference in weighted TPOT in ms, subject to rounding.

| Comparison | Pairs | Cold prefill/s | One position | Small mixed | Large mixed | Other | Weighted TPOT |
| --- | ---: | ---: |  ---: | ---: | ---: | ---: | ---: |
| Original Guard R′ | 24 | 57,171 | +0.28 | +0.72 | +0.07 | −0.01 | +1.06 |
| One copy stream | 2 | 57,171 | +0.63 | +0.93 | −1.03 | −0.01 | +0.52 |
| First owner transfer | 4 | 57,171 | +0.73 | +0.95 | −1.22 | −0.00 | +0.47 |
| Adaptive placement | 4 | 57,171 | +0.20 | −0.55 | +5.50 | −0.01 | +5.14 |
| Early short prefill | 6 | 57,171 | +0.48 | −0.69 | −1.03 | −0.01 | −1.26 |
| Both restore changes | 4 | 57,171 | +0.14 | +0.28 | +2.44 | −0.00 | +2.87 |
| Early − disabled Guard | 2 | 57,171 | +0.17 | −0.13 | +1.40 | −0.02 | +1.42 |
| Placement − local Guard | 2 | 57,171 | −0.15 | −1.08 | −0.03 | −0.01 | −1.27 |

Early dispatch had a **0.48 ms penalty** in one-position rounds. Tokens generated alongside prompt computation more than offset it. Pair 79 illustrates how the metrics can move in opposite directions. Guard finished the entire replay 191 ms sooner, but 40 more decode tokens shared large prefill rounds. The contribution of those rounds to weighted TPOT rose 6.37 ms and total weighted TPOT rose 5.13 ms.

## What determined throughput?

For each replay, client time in milliseconds is the time to finish all 3,161 output tokens. It depends on when the slower replica finishes. Sum the round durations for each replica, average the two totals, add the time outside those rounds (edges), then add half the gap between their final responses. The count term prices the difference in one-position round counts at the midpoint of the two average durations. The duration term prices the difference in durations at the midpoint of the counts. We calculate both terms per pair before averaging.

| Comparison | Pairs | Cold prefill/s | Round count | Round duration | Mixed rounds | Edges | Half finish gap | Client time |
| --- | ---: | ---: |  ---: | ---: | ---: | ---: | ---: | ---: |
| Original Guard R′ | 24 | 57,171 | −3.5 | +52.5 | −57.5 | +15.5 | +8.6 | +15.6 |
| One copy stream | 2 | 57,171 | +44.4 | +106.0 | +148.2 | +69.6 | −3.0 | +365.3 |
| First owner transfer | 4 | 57,171 | −21.9 | +144.5 | +89.0 | +14.2 | −49.3 | +176.5 |
| Adaptive placement | 4 | 57,171 | +24.0 | +39.6 | −6.5 | +19.3 | −33.2 | +43.3 |
| Early short prefill | 6 | 57,171 | −28.2 | +64.2 | −79.7 | +31.1 | +19.3 | +6.8 |
| Both restore changes | 4 | 57,171 | +48.7 | +12.5 | −10.9 | +46.7 | +6.0 | +102.9 |
| Early − disabled Guard | 2 | 57,171 | −83.7 | +29.2 | −13.6 | +8.6 | +12.7 | −46.7 |
| Placement − local Guard | 2 | 57,171 | +20.1 | −29.2 | −90.2 | −2.4 | −93.7 | −195.4 |

Across all six early pairs, one-position rounds took longer on average within **each** pair. The duration term cost 64.2 ms per replay. Fewer one-position rounds saved 28.2 ms and mixed work saved 79.6 ms. The edges and finish gap added 50.5 ms. The result was a 6.8 ms mean disadvantage over roughly 14.7 s. These are measured partitions of elapsed time. They do not show what would happen if we sped up just one operation and let the scheduler react.

**Scale of the remaining cache opportunity.** Early Guard averaged 299 recomputed prompt positions above the compulsory 659,200. At 57,171 fresh positions/s, computing those extra positions takes about 5.2 ms if fully exposed at the reference rate. A 1% throughput gain at this wall time requires about 146 ms. Avoiding recomputation alone offers little leverage at that scale. Moving an already reusable page earlier can also change queueing and batch formation. GPU busy samples averaged 96.80% for early Guard and 96.66% for Mooncake. These values do not tell us how efficiently each batch used the GPU.

## Does the gap persist away from restores?

We repeated the [strict within-pair matching](diagnostic/decode/README.md) on the new clients. We match one-position intervals by replica, width, output count, scheduler lag, prefill and admission pattern, pending status, and phase of the replay, with tolerances on context lengths, progress and pages. **Isolated** requires no adjacent prefill or restore admission, no pending KV on either side and no recorded overlapping Guard transfer in the first arm. The Mooncake logs do not expose comparable per-job timings. Neither filter guarantees an idle GPU.

Each latency below is the median of the paired replay medians. The slower-pair count refers to the isolated subset. Interval counts are descriptive. Many intervals share the same replay.

| Comparison | Cold prefill/s | All matches | Median Δ µs | Isolated matches | Median Δ µs | Slower pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original Guard R′ | 57,171 | 819 | +389 | 506 | +390 | 24/24 |
| One copy stream | 57,171 | 87 | +802 | 58 | +1107 | 2/2 |
| First owner transfer | 57,171 | 181 | +432 | 134 | +316 | 4/4 |
| Adaptive placement | 57,171 | 115 | +361 | 63 | +333 | 4/4 |
| Early short prefill | 57,171 | 226 | +277 | 144 | +216 | 5/6 |
| Both restore changes | 57,171 | 140 | +157 | 73 | +103 | 3/4 |
| Early − disabled Guard | 57,171 | 65 | +103 | 36 | +59 | 2/2 |
| Placement − local Guard | 57,171 | 72 | −203 | 45 | −337 | 1/2 |

The early path still trailed on 5 of 6 isolated pair medians. The 216 µs median gap cannot be assigned entirely to transfer traffic. In an [earlier instrumented comparison](diagnostic/device/README.md), most of the matched gap appeared inside CUDA graph replay. These measurements cannot identify an individual kernel or establish that the two runs executed identical GPU work.

## Where to look next

The [dispatch records](diagnostic/short/controls/dispatch.csv) explain why fixing every targeted batch can still leave a timing problem. Only 81 of 587 certified jobs qualified. Across the six enabled clients, all 51 eligible batches finished by the scheduler observation of retirement. Among the remaining batches, **153 of 302 one-position batches** and 6 of 49 longer mixed batches finished later. The sums of positive offsets averaged 128.70 and 5.87 ms per replica respectively. These intervals can overlap other work and one another. Their sum cannot predict a change in client time.

We [traced the first scheduled use](visibility.md) of each restored prefix. Among matched requests, early Guard reached that step sooner after admission than Mooncake in all six pairs. This makes the time before admission and the longer one-position rounds better candidates for the next experiment. For the isolated penalty, compare GPU execution at fixed batch shapes and identical inputs, with and without outstanding transfers. The [input-matched pilot](diagnostic/token/README.md) found too few exact matches in ordinary replays to settle this.

Run `python3 -B account.py` to verify the per-run timing identities against the published endpoints, the dispatch counts and all four tables. The archived aggregate data cover 44 Mooncake pairs and four additional Guard controls. They omit private prompts and per-request identifiers. Replay matching and token-to-round attribution use the original worker and client records and cannot be reconstructed from the aggregates alone.
