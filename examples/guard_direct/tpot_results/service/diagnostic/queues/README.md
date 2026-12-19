<!-- SPDX-License-Identifier: Apache-2.0 -->

# Can CUDA queues or TP4 warmup close the decode gap?

**The gap persisted with 32 CUDA connections. A full TP4 warmup split the two comparisons.** Warm Guard won by 0.42% when it ran first and lost by 1.91% in reverse order. Across these two pairs, Guard averaged 1.63 fewer output tokens/s and 2.22 ms higher weighted time per output token (TPOT). The second pair also saw host memory stalls. Two pairs give little precision.

## Warmup under normal serving conditions

After graph capture, each Guard replica exchanged 256 synthetic pages through its private TP4 group in two stripes. The [startup receipts](activation.csv) confirm all 16 enabled ranks ran the exchanges before serving, taking 6.51–16.64 ms per rank outside the client clock. The PyTorch allocator showed no net increase. The flag-off run kept the same startup rendezvous. This tests collective initialization and leaves real KV pages untouched.

All five [unprofiled clients](warm.csv) ran 217 dependent GLM-5.3 NVFP4 requests and 3,161 output tokens at concurrency 32. Both stacks used vLLM 0.35, two TP4 GB200 replicas, the same bounded-wait scheduler and router, and 10 GiB GPU plus 8 GiB host KV per rank. Guard retained copy-only hints. Cold prefill measures fresh prompt positions/s across the pair. Rows follow execution order.

| Run | Arm | Cold prefill/s | Output tok/s | Median TPOT ms | Weighted ms | Send p99 s | Ready p99 s | GPU busy |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 37r | Warm | 57,171 | 215.20 | 36.11 | 78.66 | 4.699 | 8.100 | 97.4% |
| 37z | Mooncake | 57,171 | 214.31 | 38.58 | 77.81 | 5.304 | 8.099 | 97.6% |
| 39r | Flag off | 57,171 | 214.01 | 34.81 | 87.44 | 3.853 | 8.391 | 97.2% |
| 38z | Mooncake | 57,171 | 216.74 | 34.74 | 83.57 | 3.533 | 8.390 | 97.0% |
| 38r | Warm | 57,171 | 212.59 | 38.19 | 87.16 | 4.115 | 8.585 | 96.5% |

Median TPOT weights each request equally. Weighted TPOT divides summed post-first-token time by 2,944 later tokens. Time to first token starts at HTTP dispatch for send and dependency release for ready, which includes client queueing.

![Direct comparisons of warm and flag-off Guard, then CPU wait times across all completed runs](warm.svg)

**Host effects.** [Time off CPU](host.csv) subtracts running and runnable time from the sampled interval. In 38r, replica 0 recorded 61 slow rank samples in Linux page migration waits and averaged 676 ms off CPU per main thread, versus 226 ms on replica 1. Ranks can stall together and overlap GPU work. These samples cannot tell us how much client time migration cost. [Quiet decode](retirement.csv) was also inconclusive. Only eight matched intervals qualified in 37r versus 37z and one in 38r versus 38z. Warm minus flag off had no quiet matches.

## What the instrumented runs showed

**32 connections, 34z then 34r.** We set `CUDA_DEVICE_MAX_CONNECTIONS=32` on both stacks and deferred Guard’s private communicator until after graph capture. Guard spent longer inside the FULL CUDA graph in 14 of 15 [matched steps](matches.csv). Median paired time grew **397.6 µs inside and 10.5 µs outside**. All six pairs passing the [queue filter](../device/README.md) still showed a longer graph, with a median gap of 398 µs. This confirms the gap under that setting. Different step matches preclude estimating the causal effect of changing the queue limit.

**CUPTI, 36r then 36z.** Run 35r stopped during capture. Both original workers were released. The fresh pair left the connection limit unset on new hosts and profiled rank zero of each replica. Median [host time around graph launch](launch.csv) jumped to **1.69 ms on Guard and 1.71 ms on Mooncake**, compared with 37 and 39 µs in 34r and 34z. Across the lighter studies, rank medians ranged from 35 to 43 µs. None of the 37 matched steps passed the queue filter. The [kernel trace](kernels.csv) showed a median +6.8 µs in time covered by at least one kernel. Profiling changed the launch timing too much to isolate the original slowdown. We exclude both instrumented pairs from throughput comparisons.

[Per-owner counts](owners.csv) reconciled on every Guard replica. [Output agreement](agreement.csv) for warm Guard against Mooncake was 171 and 179 matching first tokens out of 217. Mooncake repeats matched 174. Full outputs matched on 28, 27 and 25 requests respectively. This screen cannot establish numerical equivalence.

Run `python3 -B check.py` here to reproduce the [paired differences](pairs.csv), timing summaries and figure from the released CSVs.
