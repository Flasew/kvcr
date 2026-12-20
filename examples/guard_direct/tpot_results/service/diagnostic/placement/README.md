<!-- SPDX-License-Identifier: Apache-2.0 -->

# Does moving the host KV pools improve aggregate serving?

A GPU worker can wait while Linux migrates a page. Allocating the host KV pools on the socket with more large free blocks could reduce those waits. It can also force two GPUs to reach across sockets for every transfer. We measure both effects on two TP4 GB200 replicas serving GLM-5.3 NVFP4.

**Adaptive placement beat the same Guard build with local memory twice, by 0.45% and 2.22%.** Against Mooncake it lost the initial pairs by 1.22% and 2.19%. The two follow-ups measured −0.007% and +2.28%. Across all four the means were 214.72 and 215.38 output tokens/s. Send p99 improved by 720 ms, ready p99 by 87 ms and weighted TPOT worsened by 5.14 ms. These results favor keeping socket-local allocation as the default and addressing memory fragmentation before serving.

<!-- BEGIN RESULTS -->
Each row averages two within-block differences. Wins count higher output throughput. Wins preserving latency also require both TPOT measures and both TTFT p99s to hold steady or improve.

| Contrast | Cold prefill/s | Wins | Wins preserving latency | Δ tok/s | Δ median ms | Δ weighted ms | Δ send p99 s | Δ ready p99 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pairs, adaptive − Mooncake | 57,171 | 0/2 | 0/2 | −3.70 | −1.46 | +2.55 | −0.556 | −0.271 |
| Triplets, adaptive − Mooncake | 57,171 | 1/2 | 0/2 | +2.40 | +6.03 | +7.73 | −0.884 | +0.098 |
| Triplets, adaptive − local | 57,171 | 2/2 | 0/2 | +2.83 | −3.65 | −1.27 | +0.499 | +0.062 |
| Triplets, local − Mooncake | 57,171 | 1/2 | 0/2 | −0.43 | +9.68 | +9.00 | −1.383 | +0.035 |

The adaptive rule changed 2 of four replica allocations in the triplets. Variation in workload timing and background migration can dominate two comparisons. Each triplet has one shared Mooncake reference. The evidence is too limited to establish a reliable winner.

![Throughput and latency differences for each comparison](outcomes.svg)

| Run | Mode | Moved replica | Cold prefill/s | Out tok/s | Median ms | Weighted ms | Send p99 s | Ready p99 s | GPU busy | Preemptions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 47r | adaptive | R0 | 57,171 | 214.42 | 33.46 | 81.01 | 4.103 | 8.553 | 96.5% | 0 |
| 47z | Mooncake | — | 57,171 | 217.05 | 35.42 | 80.14 | 4.797 | 8.512 | 96.9% | 0 |
| 48z | Mooncake | — | 57,171 | 217.44 | 35.70 | 76.65 | 4.897 | 8.552 | 96.5% | 0 |
| 48r | adaptive | R0 | 57,171 | 212.68 | 34.74 | 80.89 | 4.478 | 7.969 | 95.8% | 0 |
| 49r | adaptive | R0 | 57,171 | 215.58 | 34.10 | 82.24 | 4.621 | 8.502 | 98.5% | 0 |
| 49z | Mooncake | — | 57,171 | 215.59 | 28.80 | 74.88 | 5.498 | 8.378 | 95.8% | 0 |
| 90r | local | none | 57,171 | 214.61 | 36.31 | 82.24 | 3.954 | 8.483 | 97.2% | 0 |
| 91r | local | none | 57,171 | 211.53 | 44.14 | 88.28 | 3.871 | 8.407 | 98.0% | 0 |
| 50z | Mooncake | — | 57,171 | 211.41 | 32.29 | 77.65 | 5.094 | 8.442 | 95.6% | 0 |
| 50r | adaptive | R0 | 57,171 | 216.23 | 39.05 | 85.74 | 4.202 | 8.513 | 97.6% | 0 |

**Output agreement in the pairs.** Adaptive Guard matched Mooncake on 78.8% of first tokens and 10.6% of full outputs. The Mooncake repeat matched 77.4% of first tokens and 7.8% of full outputs.

**Output agreement in the triplets.** Adaptive Guard matched Mooncake on 80.9% of first tokens and 12.2% of full outputs. Local Guard matched Mooncake on 79.3% of first tokens and 11.1% of full outputs. The Mooncake repeat matched 76.0% of first tokens and 11.5% of full outputs.

The agreement checks share prompts and controls and cannot establish numerical equivalence.

## Host waits and transfer cost by placement

**Replica 0.** Across both triplets the mean differences (adaptive minus local) were −24.00 wait bins, +18.22 µs/page on gated restores, +0.16 in the fill ratio. Fewer sampled waits came with slower gated restores. These measures overlap other work, so their net contribution to throughput remains unknown.

**Replica 1.** Across both triplets the mean differences (adaptive minus local) were +0.00 wait bins, +0.16 µs/page on gated restores, +0.01 in the fill ratio. Both modes allocated locally here, so differences reflect run variation.

![Placement, migration and transfer diagnostics by replica](tradeoff.svg)
<!-- END RESULTS -->

Runs 41–46 give historical context only. They used [one shared stream or one owner restore](../replay/README.md). Their results do not enter the placement contrasts.

**How to read the transfer plot.** A wait bin is a roughly 20 ms sample with at least one TP main thread waiting on Linux page migration. Multiple ranks can wait together. Failed moves count node-wide migration failures, including unrelated activity. Counts cover the first through last scheduler steps. Startup in [placement.csv](placement.csv) runs from the first observed shared-memory increase above 16 GiB to the first step. The file includes coverage, successes, failures, episode overlap and wait bins. Counter changes use sampling interval midpoints. Closely spaced changes less than one second apart form one episode. A blank counter means coverage was insufficient.

- **Host to GPU (H2D)** shows median µs per page for gated restores of 192–319 pages, from the latest input wait completion to the final rank cleanup. Queuing, barriers and host work contribute.
- **GPU to host (D2H)** shows the median ratio of fill API time per page on ranks 2–3 to ranks 0–1 within the same store. Each rank contributes 32–95 pages. A value above one means the second pair took longer. Both transfer metrics are elapsed time proxies. Neither gives isolated DMA bandwidth or the cost on the client critical path.

## Study design

Runs 47r → 47z and 48z → 48r compare adaptive Guard with native Mooncake. Two subsequent triplets compare adaptive and explicit local Guard against each other and against a shared Mooncake control. The first triplet is 49r → 49z → 90r and the reverse order is 91r → 50z → 50r. Each run starts fresh, even when the placement decision stays local.

Each replica chooses once at startup. The default places host pools for ranks 0–1 on NUMA node 0 and ranks 2–3 on node 1. Adaptive Guard binds the second service's memory to node 0 if node 0 has more than 100 GiB free, more than 18% of its free bytes in 512 MiB blocks and node 1 has less than 8% in those blocks. CPU affinity and GPU assignment stay fixed. “Moved” means a different initial allocation. Startup samples at least 64 resident pages in every pool. See [Placement rule and observed allocations](impl/README.md) for the patch and the recorded decisions.

Each unprofiled run uses vLLM 0.35, the same scheduler and router, 10 GiB GPU and 8 GiB host KV per rank, and 217 dependent requests at concurrency 32. The measured cold prefill reference is 57,171 fresh prompt positions/s across both replicas. Output throughput is 3,161 tokens divided by client wall seconds. Median time per output token (TPOT) weights requests equally. Weighted TPOT divides total time after the first token by 2,944 subsequent tokens. Send time to first token (TTFT) starts at dispatch. Ready TTFT starts at dependency release and includes the wait for a client slot. Each p99 is the 215th smallest time among 217 requests.

## Verification

Run `python3 -B check.py` in this directory to check [client totals](clients.csv), [contrasts](contrasts.csv), [allocation decisions](placement.csv), [per-rank page accounting](owners.csv), [output agreement](agreement.csv), the tables and both figures. The offline preparation checks the original timestamps, source and rank receipts. This independent checker uses de-identified aggregates and the recorded quantiles. It cannot reconstruct individual requests.
