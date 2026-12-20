<!-- SPDX-License-Identifier: Apache-2.0 -->

# Guard’s private Fanout initialization slows GLM decode

**[Shared readers versus Mooncake](../readers/README.md)** · Direct Guard won 5 of 6 matched pairs, averaging 215.71 versus 213.19 output tokens/s (+1.18%). Weighted TPOT changed by -2.50 ms and median request TPOT by +2.51 ms. First-token p99 changed by +0.640 s from dispatch and -0.032 s from dependency release.

**The same captured graph took 317 µs longer after Guard initialized Fanout.** The increase appeared in every one of 12 shape and replica comparisons, ranging from 279 to 402 µs. It persisted with no outstanding copy or transfer. Initializing the KVCR client changed timing by only +0.2 µs. This accounts for essentially the entire [effect of starting the I/O thread](../live/README.md) on the six fixed decode shapes.

![Time per replay jumps when the private Fanout resources are initialized and stays high](stages.svg)

[The opt-in implementation](../../../../../gd35/worker.py) skips this initialization with `D35_READERS_ONLY=1`. [Tests](../../../../../check_readers_only.py) cover ordinary and early restores, release ordering, failures and rank agreement. The [worker diff](reader.patch) also lets the original startup harness reconstruct its pre-experiment source in a disposable directory. This preserves the earlier experiment independently of the feature flag.

## Which resource changed the timing?

Fanout restores a page to one GPU and replicates it across the tensor parallel group. Its constructor creates a stream, a private NCCL process group, 131.7 MiB of scratch per rank and a first all-gather. Guard also has a shared reader that can restore directly from the four host pools. These timings identify a step in initialization. They do not isolate a specific NCCL kernel, GPU memory effect or stream assignment. The normal model collectives stayed in place throughout.

We parked the actor between setup steps and replayed the **same captured graphs** on the original model thread. The model started with no client work or retained blocks. Each checkpoint zeroed KV. We compared six fixed decode shapes on each of two GB200 TP4 replicas, with matching input and output signatures across stages and stacks. The [graph measurements](graph.csv) are in µs. Each Guard column subtracts the immediately preceding checkpoint on each shape. The total subtracts the first checkpoint from the last. Mooncake drift spans its own two checkpoints. Medians of differences need not add. Cold prefill/s is the two-replica reference in fresh prompt positions per second.

| Extra H2D | Replica | Cold prefill/s | Mooncake drift | Thread | CUDA flag | KVCR client | Fanout | Peer readers | Ready | Guard total |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No | 0 | 57,171 | +0.8 | -1.0 | -0.3 | +0.5 | +313.4 | +0.5 | -1.1 | +311.6 |
| No | 1 | 57,171 | -0.0 | -0.2 | -0.6 | +0.2 | +322.6 | +0.5 | +2.3 | +321.0 |
| No | Both | 57,171 | +0.8 | -0.9 | -0.3 | +0.2 | +317.0 | +0.5 | -0.2 | +316.7 |

The thread step binds the device and initializes visibility checks. The next step sets the synchronization flag on the current CUDA context while preserving prior flags. All [eight ranks](flags.csv) changed from 24 to 152 before opening the transport. Client setup includes NIXL, VRAM registration and the local pool. Peer readers add host mappings. Ready includes the executor, control channel and return to vLLM. The [GPU process samples](contexts.csv) showed one compute process per GPU in each of 83 observations, spaced approximately 500 ms apart.

Each [event](events.csv) is the median across four correlated ranks. The main estimate discards two warmup replays per phase and takes the median of the remaining 20. Keeping all 24 gave +317.4 µs. Dropping four per phase gave +316.4 µs. These are repeated measurements on one startup per replica.

**Excluded copy control.** The original overlap check failed at the client checkpoint. All 1,152 added-copy rank samples started after their graph ended, a median of 2.14 µs later. We verified the [offsets](offsets.csv) against the original events and excluded every added-copy phase from this analysis. The chart and table use only the separate phases without added copies. The affected checkpoint does not measure concurrent transfer performance.

## End-to-end diagnostic

The original 217 dependent requests ran after all probes on vLLM 0.35 with concurrency 32, the same router and bounded-wait scheduler, copy hints for Guard and 10 GiB GPU plus 8 GiB host KV per rank. Mooncake went first and tuned kernels. Guard loaded the same replica’s settings. **Both clients are unscored.** The study used the original Fanout path throughout service.

| Diagnostic | Cold prefill/s | Output tok/s | Weighted TPOT ms | Median TPOT ms | Send p99 s | Ready p99 s | GPU busy % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mooncake | 57,171 | 207.83 | 72.66 | 29.47 | 5.165 | 8.765 | 94.9 |
| Guard | 57,171 | 209.37 | 83.54 | 30.00 | 4.747 | 8.237 | 95.9 |

[Client validation](clients.csv) found 3,161 output tokens in each replay and no reported transfer, client or initial credit errors. Guard computed exactly the 659,200 compulsory positions. Mooncake computed another 448 positions. The first token agreed on 176 of 217 requests and the whole output agreed on 25. This is a consistency check under varying batches, which cannot establish numerical equivalence. Send TTFT starts at dispatch. Ready TTFT includes waiting after dependency release. Weighted time per output token divides total post-first-token time by 2,944 later tokens.

## Checks without GLM

Simpler GPU graphs did not reproduce the size of the effect. The [independent test](independent.py) used pointwise kernels and matrix multiplies. The [TP4 test](tp.py) used FlashInfer reductions, matrix multiplies over 32 GiB of weights, and an interleaved graph. It registered the full GLM cache extent, pinned 8 GiB per rank and created a second NCCL group. Its all-gather and scratch differ from the full Fanout constructor. Both tests enabled UCX RC and CUDA copies. They did not send live payloads.

Numbers after the baseline are **changes versus the same baseline**, in µs. We took medians across 30 intervals per rank, then the median paired difference across treated ranks. For the first two rows, ranks 0 and 1 set the context flag deliberately and ranks 2 and 3 were untreated controls. All four TP ranks set it in the remaining rows. The cold reference belongs to GLM and does not scale these synthetic timings.

| Control graph | Cold prefill/s | Baseline µs | Flag | Agent | Register | Pin | NCCL | Release VRAM registration |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pointwise | 57,171 | 1,989.6 | -2.0 | +0.3 | -2.4 | +0.1 | — | -2.0 |
| 4 GiB reads | 57,171 | 2,112.5 | +1.0 | +0.5 | +1.0 | +0.0 | — | +1.0 |
| TP4 reductions | 57,171 | 2,178.0 | +0.0 | +0.0 | +0.0 | +0.0 | -0.0 | -0.4 |
| 32 GiB reads | 57,171 | 5,017.3 | +0.0 | +0.3 | -0.5 | +0.3 | +0.5 | +0.2 |
| TP4 with matrix multiplies | 57,171 | 3,848.2 | -0.0 | -0.0 | +1.0 | -0.0 | +1.4 | +2.0 |

Run `python3 -B check.py` to reproduce the tables from [control timings](micro.csv), [model timings](events.csv) and [client metrics](clients.csv). Run `python3 -B plot.py` with Matplotlib for the figure. The two control scripts use [driver.py](driver.py). To repeat one in an empty directory on an idle four-GPU worker with the benchmark environment, run one process per local rank and use a fresh directory for each test.

```bash
export UCX_TLS=rc,cuda_copy UCX_MAX_RMA_RAILS=1 NIXL_UCX_SGL_ENABLE=1
for i in 0 1 2 3; do
    UCX_NET_DEVICES="mlx5_${i}:1" python3 -Bu tp.py "$i" >"rank-$i.log" 2>&1 &
done
wait
```
