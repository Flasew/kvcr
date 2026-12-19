<!-- SPDX-License-Identifier: Apache-2.0 -->

# Host page migration and aggregate decode

**Guard overlapped with 12.02 seconds of page migration versus 3.21 for Mooncake across 24 pairs.** Once migration was underway, neither implementation consistently spent more time waiting per second of the episode. Guard ran through more seconds of migration. The node counters are consistent with compaction repeatedly encountering pages that it cannot move. They cannot identify those pages, prove that a Guard allocation caused a failed migration or assign every delay to the cache.

**This difference does not predict the winner.** In the 24 pairs, the correlation of Guard’s throughput lead with its excess wait samples was −0.017. With the excess time off CPU during those samples it was −0.011. A long stall can overlap other work or occur on a replica that finishes early. It can also change batching and routing. These aggregate counters do not measure critical-path time.

![Median episode duration before pool allocation, during startup and during service, with paired waits versus the throughput lead](migration.svg)

## Service exposure

The first two rows cover the 24 paired R′ comparisons. The pooled rows add instrumented variants and startup treatments, so they describe the hosts and cannot establish a throughput improvement. Each row counts replica windows with complete node monitoring. One comparison contains two replicas for each arm.

| Cohort | Arm | Cold pair compute ref. (tok/s) | Replica windows | Windows overlapping migration | Windows with sampled rank wait | Service overlap (s) | Off CPU in wait bins (ms) | Off CPU per overlap second (ms/s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 24 pairs | Guard | 57,171 | 48 | 10 | 6 | 12.02 | 2,578 | 215 |
| 24 pairs | Mooncake | 57,171 | 48 | 7 | 7 | 3.21 | 549 | 171 |
| Pooled | Guard | 57,171 | 76 | 20 | 14 | 48.09 | 8,082 | 168 |
| Pooled | Mooncake | 57,171 | 68 | 9 | 9 | 4.22 | 719 | 171 |

Among 13 original pairs in which neither arm had a sampled migration wait, Guard averaged 216.23 output tok/s and Mooncake 216.26. In the full 24 pairs these were 215.35 and 215.58. The subset is descriptive. Filtering after the run introduces selection bias and 20 ms polling misses short waits.

## What changed around pool allocation

For the original pairs, the table groups complete node episodes by when they began. The allocation marker is approximate. It follows an increase of more than 16 GiB of cgroup shared memory for Guard or 8 GiB of anonymous memory for Mooncake clients. Mooncake's separate server can start earlier. The pre-allocation window spans up to 48 seconds before that marker. Startup ends at the first engine step.

| Phase at episode start | Arm | Cold pair compute ref. (tok/s) | Episodes | Median duration (s) | Median failure fraction |
| --- | --- | ---: | ---: | ---: | ---: |
| Before marker | Guard | 57,171 | 46 | 0.40 | 6.3% |
| Before marker | Mooncake | 57,171 | 37 | 0.40 | 7.6% |
| Startup | Guard | 57,171 | 28 | 3.62 | 77.9% |
| Startup | Mooncake | 57,171 | 25 | 0.40 | 5.1% |
| Service | Guard | 57,171 | 8 | 1.40 | 70.2% |
| Service | Mooncake | 57,171 | 7 | 0.40 | 2.9% |

Across the 36 Guard episodes starting after the marker, the correlation of duration with failed migration counts was 0.991 and with successful moves was −0.181. Counts accumulate over time, so this is an association. In a later run with unusually long startup, case 87r, worker 0 repeatedly saw about 47,000 failed moves every 35 s even between model activity. Waiting longer at startup is unlikely to fix a recurring event.

## CPU scheduling and limitations

All 162 unique replica windows used the same rank masks. Ranks 0 and 1 used CPUs 10–23 and 44–57 on NUMA node 0. Ranks 2 and 3 used CPUs 80–93 and 114–127 on node 1. No sampled main thread crossed its mask. Median changes in sampled CPU across the four main threads were 14 for Guard and 5 for Mooncake. The medians of summed runnable queue time were 8.02 and 8.12 ms per replica. This gives little reason to pin model threads more narrowly. Auxiliary threads were not individually traced. CPU clock frequency was unavailable. The 40 later replica windows with GPU clock data had a median mean SM clock of 2,062 MHz in both arms.

A node episode joins changes of the 200 ms counters for successful migration, failed migration or background compaction scans across gaps shorter than one second. The failure fraction is failed divided by failed plus successful moves. The service window runs from first to last engine step. Each 20 ms sample with any TP main thread in a migration wait counts once. Off-CPU exposure uses the maximum over those ranks of elapsed time less scheduled and runnable time, floored at zero. This proxy includes unrelated sleep in the same bin and is not additive request latency. Episodes that begin before service can overlap it. All 519 wait bins in windows with full node coverage fell within an episode. The remaining 18 windows lack continuous node monitoring and appear only in the worker sampler counts.

The host allocation already uses tmpfs fallocate and a PMD-aligned mapping. The 100 MiB journal precedes the payload. Virtual alignment and a pre-faulted page table do not establish physical contiguity.

## Can shared memory use large pages here?

We tested one aligned 512 MiB block on each of two idle GB200 workers, without CUDA registration. For each of tmpfs and memfd the probe tried an untouched allocation, a touched allocation and one populated at mapping time. All 12 shared mappings reported no huge-page eligibility. Explicit collapse returned EINVAL on every one. Each private anonymous control obtained a huge page. That control cannot provide the shared allocation used by the four GPU readers. This is a finding about these hosts and kernel settings.

Run `python3 -B check.py` to recompute the service contrasts and verify the backing results. Add `--plot` with Matplotlib to redraw the figure. The optional [standalone probe](scratch.py) used `--private --populate` on idle hosts with 64 KiB base pages and 512 MiB huge pages.

[Backing results](backing.csv) · [Full serving study](../../README.md)

[Summary](migration-summary.csv) · [Per-replica samples](migration-windows.csv) · [Episode traces](migration-waves.csv) · [Paired throughput](migration-pairs.csv)
