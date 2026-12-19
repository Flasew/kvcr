<!-- SPDX-License-Identifier: Apache-2.0 -->

# Limiting interference from Guard restores

The [shared event comparison](tpot_results/shared/README.md) found a repeatable delay in one-position rounds following KV restores. Under tensor parallelism, all four ranks need their model inputs. A single late host-to-device copy can delay the entire group.

## Why a short queue can still cause long waits

The reader submits batches of copies from pinned, claimed CPU slots into disjoint GPU reservations. It can keep two batches outstanding. When the older of the two completes, the host immediately posts another. A model input on a different stream can wait through several refills. Reducing launch size alone left substantial delays.

The optional drain waits for the most recently submitted batch before refilling the reader stream. When the launch size and drain interval are both 32 pages, the reader can have one batch in flight. The previous rolling queue could also hold up to 32 pages in two 16-page launches. The difference is whether more copies can be submitted before the reader stream empties.

## Four-host GPU experiment

On each of four GB200 hosts we restored 256 GLM pages of 3,452,528 bytes to each of four GPUs. A separate thread issued a pinned 64 KiB input on the default stream at a randomized offset. Each of 64 rounds used the same target offset for all conditions and randomized their order. The input measurement includes submission and completion on the slowest rank. Sixteen additional restore-only trials per mode measured bulk cost. We verified the patterned destination bytes on all four devices after every measured round. This is a synthetic transfer test. No model was serving during it.

| Active batches × pages | Pair cold prefill/s | Input median ms | Input p95 ms | Input over 4 ms | Restore median ms | Paired mean change in restore ms |
|---|---:|---:|---:|---:|---:|---:|
| Rolling 2 × 16 | 57,171 | 1.85 | 8.09 | 85/256 | 10.29 | Reference |
| 1 × 4 | 57,171 | 0.35 | 0.48 | 0/256 | 13.95 | +3.41 |
| 1 × 8 | 57,171 | 0.43 | 0.55 | 0/256 | 12.11 | +1.75 |
| 1 × 16 | 57,171 | 0.66 | 0.88 | 0/256 | 11.17 | +0.90 |
| 1 × 32 | 57,171 | 1.06 | 1.45 | 0/256 | 10.63 | +0.40 |

The table averages per-host percentiles. The cold reference measures fresh prompt positions/s on the two-replica serving setup. Restore differences average paired durations. The [full comparison](queue_probe/drain-all.csv) includes hybrids. With one 32-page batch, the paired mean input delay fell by 2.22 ms. Input enqueue p95 was 0.27 ms versus 0.29 ms on the rolling control. The large change occurred after enqueue. In a [separate sweep](queue_probe/spin-all.csv), switching to active event waits at 2 × 16 increased mean per-host input p95 from 8.53 to 9.40 ms with a large increase in reader CPU.

We selected 1 × 32 from the first two hosts for the follow-up service test because smaller batches slowed bulk restores. Real model inputs may arrive outside the transfer and real restores differ in size. Multiplying the microbenchmark savings by the number of loads would overstate their potential impact.

## Controls

The following example is for the existing native, blocking TP4 reader setup with one owner per replicated MLA page. It does not change the router, hints or token scheduler.

```bash
export D35_READER_NATIVE=1 D35_READER_BLOCKING=1
export D35_DMA_WINDOW_PAGES=32 D35_DMA_DRAIN_PAGES=32
export D35_NATIVE_EVENT_SPIN=0
export KVCR_COMPACT_LRU=1
```

* `D35_DMA_WINDOW_PAGES` selects 4, 8, 16 or 32 pages per native launch. `D35_DMA_DRAIN_PAGES` defaults to zero for continuous refill. A positive value must be 4, 8, 16, 32, 48 or 64 and a multiple of the launch size. The final event, TP acknowledgement and claim lifetime still protect every destination and source.
* `D35_NATIVE_EVENT_SPIN=1` requests events without the blocking synchronization flag. It is incompatible with periodic drains. The reader mode and the native event wait mode are distinct. Verify `dma_window_pages`, `dma_drain_pages` and `native_event_spin` in the reader records.
* `KVCR_COMPACT_LRU=1` specializes the existing implicit LRU policy when using a single local pool with no G3 or caller-supplied policy. It avoids preparing metadata for default no-op callbacks, preserves the score expression and can reserve a single free slot when no waiter has priority. The normal path handles other configurations. Use `DIRECT_COMPACT_LRU` to check per-rank activation. On 96 synthetic rank workloads using measured batch sizes and mock transfers, median paired CPU cost fell by 21.44 ms. This saving can overlap model computation.

## Reproduce the queue experiment

Run from this directory on an idle, dedicated four-GPU GB200 host with the benchmark CPU topology, CUDA 13 development files, vLLM 0.35.0 and PyTorch. The probe assumes CPUs 10/11, 44/45, 80/81 and 114/115 are available. It checks actual NUMA placement. Keep Python assertions enabled.

```bash
PYTHONPATH="$PWD/gd35:$PYTHONPATH" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -Bu queue_probe/native_ce.py > native.log
python3 -B queue_probe/check_native.py native.log
python3 -B queue_probe/summarize.py native.log > results.csv
```

Pass one log per host to the summarizer to reproduce the multi-host layout. The [copy loop](gd35/reader_submit.c) and [loader](gd35/reader_submit.py) are the ones used in the drain experiment. The compiled recording-driver tests exercise tail launches, failure handling and ordering. The [LRU tests](../../tests/unit/test_compact_lru.py) check slot ownership, policy callbacks, scoring and recovery.
