<!-- SPDX-License-Identifier: Apache-2.0 -->

# When does Guard’s decode graph slow down?

**[A second run isolated the step.](../resources/README.md)** The captured graph slowed by 317 µs as Guard initialized the private Fanout resources.

**Starting the Guard I/O thread and its resources added 319 µs per replay after subtracting the change in the eager control.** Before startup, the median gap to Mooncake was −8 µs. After startup it was +360 µs. All 12 comparisons slowed down. Moving startup past graph capture isolates the effect but leaves it in the serving path.

![Fixed decode graph time differences before and after startup on the same GPUs](hooks.svg)

We ran the original GLM-5.3 NVFP4 benchmark on two TP4 GB200 replicas in this order. Mooncake tuned kernels on the fresh workers. Eager Guard and delayed Guard loaded cached settings. This reverses the stack order in the [earlier fixed-input experiment](../../shapes/README.md). We used the same vLLM 0.35 build, router, bounded-wait scheduler and 10 GiB GPU plus 8 GiB host KV per rank. Guard retained its copy hints. Cold prefill/s gives the measured two-replica reference in fresh prompt positions per second.

## What changed on the same graph?

Each engine replayed six captured decode shapes on zeroed KV before and after the cache-ready callback, before any client traffic. Eager Guard initialized the I/O thread before capture. Delayed Guard initialized it during the callback. Both had the CPU services in place. The [startup receipts](startup.csv) cover all 16 Guard ranks. For each replica, [input and output signatures](armed.csv) agreed across both checkpoints and all three engines for every rank and shape.

All timing columns below are in µs. Δ means after minus before on the same graph. Net shift subtracts eager Δ from delayed Δ within each shape and replica. Each gap subtracts Mooncake from the named Guard arm. Entries are medians of paired differences, so subtracting two displayed medians can give a different answer.

| Copy | Replica | Cold prefill/s | Mooncake Δ | Eager Δ | Delayed Δ | Net shift | Eager gap after | Delayed gap after | Delayed − eager before |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No | 0 | 57,171 | +1.0 | -0.5 | +837.1 | +836.2 | +355.0 | +849.5 | -317.3 |
| No | 1 | 57,171 | -1.8 | -1.0 | +318.1 | +319.3 | +355.9 | +352.7 | -313.8 |
| No | Both | 57,171 | +0.5 | -0.7 | +318.3 | +319.3 | +355.5 | +360.1 | -317.3 |
| Yes | 0 | 57,171 | -0.1 | +1.1 | +734.9 | +733.8 | +357.7 | +745.4 | -317.8 |
| Yes | 1 | 57,171 | +0.1 | +2.0 | +313.9 | +312.2 | +352.4 | +349.6 | -308.7 |
| Yes | Both | 57,171 | -0.1 | +1.1 | +317.2 | +316.1 | +355.5 | +359.8 | -317.1 |

Replica 0 had three unusually slow shapes after startup. We retained them. Replica 1 independently showed a +319 µs net shift. With extra transfers the pooled shift was still +316 µs. The experiment narrows the cause to the resources initialized with the actor or their side effects. It cannot separate transport registration, GPU context changes, host mappings and the private TP communicator.

Each [sample](event-median.csv) takes the median CUDA-event time across four correlated ranks. Four phases of 12 replays per shape alternated the two copy conditions in ABBA or BAAB order. We discarded the first two replays of each phase and took the median of 20 samples per condition. The net shift was +319 µs with no trimming and +322 µs with four discarded. The copy stressor adds eight private 110,480,896-byte transfers per rank per replay. These repeated observations share hardware and a single startup.

## Why exclude cold clients from a throughput claim?

The [earlier controls](prior.csv) and this run show a large first-use cost on both stacks. This check selects workers whose first measured serving step was exactly 128 fresh positions. The duration averages the four ranks of a worker. The small sample mixes studies, so we do not subtract a synthetic correction from any client time.

| Tuning cache | Stack | Cold prefill/s | Workers starting at 128 | Mean TP4 step range ms |
| --- | --- | ---: | ---: | ---: |
| tuned | Guard | 57,171 | 2 | 245.6–246.9 |
| tuned | Mooncake | 57,171 | 1 | 248.1–248.1 |
| warm | Guard | 57,171 | 5 | 46.7–47.7 |
| warm | Mooncake | 57,171 | 3 | 45.9–47.0 |

## What clients saw

| Diagnostic | Cold prefill/s | Output tok/s | Weighted TPOT ms | Median TPOT ms | Send p99 s | Ready p99 s | GPU busy % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mooncake | 57,171 | 212.43 | 77.74 | 33.43 | 5.175 | 8.351 | 95.1 |
| Guard, eager | 57,171 | 205.65 | 89.58 | 44.50 | 4.052 | 8.898 | 95.2 |
| Guard, delayed | 57,171 | 214.07 | 84.09 | 30.92 | 4.190 | 8.418 | 97.5 |

Every [diagnostic client](clients.csv) finished 217 requests and 3,161 output tokens at concurrency 32. All ownership checks reconciled. There were no client errors, reported receive failures, initial credit mismatches or preemptions. First tokens agreed with Mooncake on 182 requests for eager Guard and 170 for delayed Guard. Entire outputs matched on 26 and 23 respectively. Concurrent serving produces different batches, and these checks do not establish numerical equivalence.

Send TTFT starts at dispatch. Ready TTFT also includes queueing after dependencies resolve. Median TPOT weights requests equally. Weighted TPOT divides all post-first-token time by 2,944 later tokens. Delayed Guard finished 114 ms earlier than the cold Mooncake client but took 6.35 ms longer per later token on that weighted metric. The two Guard clients computed the same 660,096 fresh positions and differed by 604 ms in elapsed time. One diagnostic sequence cannot resolve a throughput advantage.

Run `python3 -B check.py` to reproduce the tables. Run `python3 -B plot.py` with Matplotlib for the chart. See the [startup patch and validation](../README.md) and the [serving time breakdown](../../timing/README.md).
