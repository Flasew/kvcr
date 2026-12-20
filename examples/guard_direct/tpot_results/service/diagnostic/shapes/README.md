<!-- SPDX-License-Identifier: Apache-2.0 -->

# Does the decode gap survive fixed inputs?

**Guard took 299.5 µs longer per decode graph before the first client arrived. During serving it took 302.0 µs longer across 28 matched steps.** Every one of the 12 fixed comparisons favored Mooncake. This reproduces the gap without request scheduling, routing or a real cache transfer. Startup order remains a possible cause.

[The time breakdown](../timing/README.md) puts the graph gap in context. Saving 299.5 µs per full replay at the same call count would account for about 46 ms of the 402 ms client difference on the mean replica clock. Steps with new prompt work also differed in duration and batch composition.

![Graph timing at six fixed shapes on both TP4 replicas](shape.svg)

## What the GPU measured

Each replica ran the same GLM-5.3 weights and six one-token decode batches before admitting any client. Width is the number of simultaneous requests. History counts prior positions per request. “Idle” means no added scratch copies. Positive idle differences mean Guard took longer. Copy cost is each stack’s own increase over idle. Cold prefill is a separate measured reference in fresh prompt positions/s across two replicas.

| Replica | Width | History | Cold prefill/s | Guard idle µs | Mooncake idle µs | Idle Δ µs | Guard copy cost µs | Mooncake copy cost µs |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 8 | 4,095 | 57,171 | 10,118.0 | 9,818.5 | +299.5 | +40.1 | +42.1 |
| 0 | 1 | 16,383 | 57,171 | 8,012.6 | 7,624.7 | +387.9 | +51.4 | +50.6 |
| 0 | 4 | 16,383 | 57,171 | 9,694.1 | 9,290.7 | +403.4 | +43.8 | +55.9 |
| 0 | 8 | 16,383 | 57,171 | 10,274.6 | 9,980.3 | +294.3 | +44.6 | +39.4 |
| 0 | 10 | 16,383 | 57,171 | 10,853.5 | 10,546.1 | +307.4 | +60.5 | +64.2 |
| 0 | 12 | 16,383 | 57,171 | 11,229.1 | 10,937.2 | +291.8 | +62.2 | +60.2 |
| 1 | 8 | 4,095 | 57,171 | 10,137.0 | 9,843.6 | +293.4 | +42.7 | +42.0 |
| 1 | 1 | 16,383 | 57,171 | 8,021.9 | 7,643.1 | +378.9 | +53.8 | +55.5 |
| 1 | 4 | 16,383 | 57,171 | 9,665.5 | 9,279.9 | +385.6 | +44.4 | +45.7 |
| 1 | 8 | 16,383 | 57,171 | 10,297.6 | 10,006.4 | +291.3 | +41.3 | +44.7 |
| 1 | 10 | 16,383 | 57,171 | 10,847.6 | 10,551.1 | +296.5 | +55.3 | +59.7 |
| 1 | 12 | 16,383 | 57,171 | 11,220.3 | 10,920.8 | +299.5 | +56.6 | +67.3 |

**Inputs and checks.** The [startup probe](shape.py) zeroed the KV tensors and used vLLM’s synthetic context builder with fixed token IDs, real sequence lengths and non-padding inputs. At the largest shape the batch addresses 3,072 of 3,110 blocks per rank. We checked token IDs and sequence lengths, finite nonzero hidden states, and the contents of the copy destination. First and last hidden-state digests agreed for 96 of 96 rank and shape combinations. The final digests agreed across stacks in 48 of 48 matched comparisons. These checks concern hidden states at two endpoints. They cannot establish that every real request was decoded correctly.

**Timing.** Each shape had four warmups and four phases of 12 graph replays. Even-indexed shapes used idle, copy, copy, idle. Odd-indexed shapes reversed that order. CUDA events bracketed the captured full graph on the compute stream. We took the median of the four TP ranks per replay and the median of 20 replays per mode after skipping two at each phase start. Keeping all replays gave a median idle difference of +299.5 µs. Skipping four gave +300.2 µs. The 12 cells share two engine launches per replica and do not constitute 12 independent trials.

**Copy stress.** On another stream, each rank copied the same 110,480,896 bytes from pinned host memory into private GPU scratch eight times per stressed replay. The next replay waited for completion. The graph end event precedes that wait, so the result measures contention during graph execution. All 1,152 stressed rank windows per stack overlapped the corresponding graph. Median graph cost rose 48.0 µs on Guard and 53.0 µs on Mooncake. The median difference between stacks with those copies active was still +298.5 µs. These copies omit real transfer bookkeeping, page scattering and collectives. They also repeat the same addresses. This test measures one source of contention. Real transfers can cost more.

## What happened when clients arrived?

After the probe, each stack processed the same 217 requests and 3,161 output tokens with zero client errors. These instrumented replays stay separate from the [main throughput results](../../README.md). Both ran the same finish-aware bounded-wait scheduler, router and trace at concurrency 32 with 10 GiB of GPU KV and 8 GiB of host KV per rank.

| Instrumented client | Cold prefill/s | Output tok/s | Weighted TPOT ms | Median TPOT ms | Send TTFT p99 s | Ready TTFT p99 s | GPU busy % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Guard | 57,171 | 208.55 | 81.73 | 30.72 | 3.997 | 8.594 | 94.7 |
| Mooncake | 57,171 | 214.23 | 79.60 | 32.82 | 5.127 | 7.858 | 96.7 |

Guard’s rate was 2.65% lower. It computed the compulsory 659,200 new prompt positions. Mooncake computed 448 more, equivalent to 7.8 ms at the measured cold rate. The client elapsed time differed by 402 ms in Mooncake’s favor. The difference in prefix hits cannot explain this result. Guard ran 401 decode rounds against 372, averaging 7.34 versus 7.91 post-first tokens per round across two replicas. Multiplying all rounds by the single-step difference would double-count concurrent work.

Weighted TPOT divides total time after the first token by 2,944 subsequent tokens. Median TPOT gives each request one vote. Send TTFT starts when the client sends a request. Ready TTFT starts when its dependencies clear and includes waiting to send. The two p99 values can represent different requests.

The [live-step comparison](service.csv) uses only full decode graphs with matching replica, padding, batch width, output count and scheduler state. Context lengths and nearby work follow the [matching limits](../device/README.md). Separated steps have no restore admission or multi-position work in the step or its two neighbors. Quiet steps also exclude pending KV work, recorded overlap and scheduler activity such as arrivals and completions. Each subset is matched independently. The optional queue filter requires all eight rank observations to have more than 1 ms estimated submission lead and a host replay call below 100 µs.

| Matched steps | Cold prefill/s | Count | Graph Δ µs | Outside graph Δ µs | Cycle Δ µs |
| --- | ---: | ---: | ---: | ---: | ---: |
| All | 57,171 | 28 | +302.0 | +10.5 | +312.2 |
| All with queue filter | 57,171 | 13 | +309.2 | +10.1 | +317.4 |
| Separated | 57,171 | 14 | +302.0 | +10.3 | +311.2 |
| Separated with queue filter | 57,171 | 9 | +307.0 | +10.1 | +313.7 |
| Quiet | 57,171 | 3 | +288.1 | +9.1 | +297.9 |
| Quiet with queue filter | 57,171 | 2 | +346.9 | +8.4 | +355.5 |

Cells show median paired Guard minus Mooncake times across matched steps. Outside graph is the rest of the worker step. Cycle also includes the gap since the previous step. Medians do not add. The fixed-input experiment removes client-dependent routing and batch formation. Serving reintroduces both, along with real data and connector traffic.

## What can this pair tell us?

The gap showed up in the graph even when there was no client traffic. A different mean batch width during serving cannot create the earlier fixed-input result. The similar cost of synthetic transfers also weakens the case for reducing copy bandwidth as the first fix. This experiment cannot distinguish capture-time state from work that remains active after initialization.

Guard ran first on both hosts. It tuned FlashInfer and saved 22 configurations. Mooncake loaded the resulting cache. The first engine on replica 0 spent 216 s in profiling, cache creation and warmup, compared with 44 s for the second. That time is outside both the CUDA intervals and the timed client. It could still change execution state. The next control should reverse stack order and compare the same graphs before and after initializing Guard’s I/O resources.

Both launches used the same startup probe. A cold tuning pass consumed part of the temporary allocation. Before Guard finished, we set a later latest start for Mooncake within the existing pod lifetime and shortened the controller’s wait to notice a completed client. The service configuration and validation requirements stayed fixed.

Run `python3 -B check.py` to verify [Guard](71r.csv), [Mooncake](71z.csv), [input and output digests](fingerprints.csv), [client receipts](clients.csv) and the tables. Run `python3 -B plot.py` to verify the plot. Both checks use the Python standard library.
