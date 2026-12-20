<!-- SPDX-License-Identifier: Apache-2.0 -->

# Combining an owner transfer with earlier short-prefill dispatch

This study tests whether two changes to the Guard restore path help together against native Mooncake. The [tested implementation](impl/README.md) keeps the router, bounded-wait scheduler, hints, memory budgets and DMA windows fixed.

- **First owner transfer.** Once per replica, Guard uses the native owner path and TP4 distribution on the first pure decode step with one asynchronous restore of at least 32 pages. Each row must be an existing request advancing one decode position. A forward gate protects the transfer.
- **Short prefills.** For a certified shared-reader batch, Guard submits before the forward pass if any row advances more than one position and the batch schedules at most 2,048 positions. Other certified reads retain post-sampling dispatch. Neither this rule nor a zero-position fallback consumes the first owner transfer.

<!-- BEGIN RESULTS -->
**Combined Guard versus Mooncake.** Guard had higher throughput in 1 of four pairs. The mean difference was −1.50 output tok/s. The descriptive 95% interval includes zero. Removing pairs 80, 81, 68 and 69 in turn gave means of −0.68, −1.19, −1.50, −2.65 tok/s.

![Paired throughput, latency and receipt timing on both replicas](combined.svg)

| Guard − Mooncake | Cold prefill/s | Δ tok/s | Δ output % | Δ median ms | Δ weighted ms | Δ send p99 s | Δ ready p99 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 80r − 80z | 57,171 | −3.99 | −1.84 | −3.58 | +1.22 | −0.870 | −0.118 |
| 81r − 81z | 57,171 | −2.45 | −1.13 | −1.43 | +1.10 | +0.081 | +0.061 |
| 68r − 68z | 57,171 | −1.51 | −0.70 | +11.44 | +3.27 | −0.175 | +0.186 |
| 69r − 69z | 57,171 | +1.94 | +0.90 | +8.85 | +5.87 | −1.920 | −0.229 |
| **Mean** | 57,171 | −1.50 | −0.69 | +3.82 | +2.87 | −0.721 | −0.025 |

| Difference | Cold prefill/s | Mean | Descriptive 95% CI | Leave-one-out range |
| --- | ---: | ---: | ---: | ---: |
| Output tok/s | 57,171 | −1.50 | −5.50 to +2.49 | −2.65 to −0.68 |
| Output % | 57,171 | −0.69 | −2.54 to +1.16 | −1.22 to −0.31 |
| Median TPOT ms | 57,171 | +3.82 | −8.00 to +15.65 | +1.28 to +6.29 |
| Weighted TPOT ms | 57,171 | +2.87 | −0.69 to +6.42 | +1.86 to +3.45 |
| Send p99 s | 57,171 | −0.721 | −2.145 to +0.703 | −0.988 to −0.321 |
| Ready p99 s | 57,171 | −0.025 | −0.319 to +0.269 | −0.095 to +0.043 |

Each interval is the mean of four within-pair differences ± 3.18245 times their sample standard deviation divided by two. This is a two-sided paired Student t interval with three degrees of freedom. The percentage row averages the four pairwise percentage changes. The deployment and workload are shared, execution is sequential and four observations provide little evidence for normality or independence. These intervals describe this sample and make no adjustment for multiple endpoints or earlier tuning.

## Which restores changed?

The owner route fired once in each of 8 audited replica runs. Guard submitted 64 eligible shared jobs before the forward pass. Of these, 0 jobs finished late across 0 batches. Each row below combines two replicas.

| Run | Cold prefill/s | Shared jobs | Eligible jobs | Early jobs | Late eligible jobs | Late / eligible batches | Overhang ms/replica |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 80r | 57,171 | 99 | 16 | 16 | 0 | 0 / 8 | 0.000 |
| 81r | 57,171 | 93 | 18 | 18 | 0 | 0 / 12 | 0.000 |
| 68r | 57,171 | 107 | 14 | 14 | 0 | 0 / 13 | 0.000 |
| 69r | 57,171 | 96 | 16 | 16 | 0 | 0 / 11 | 0.000 |

The [first owner transfer](restores.csv) runs through a forward gate. The tail in the chart runs from the latest rank's forward-ready event through the final cleanup. The shared-reader timing uses the first scheduler entry observing retirement of the admitting step. A job is late if its last rank finishes cleanup after that entry. A batch counts once if any of its jobs is late. Overhang sums the positive batch offsets and divides by two replicas, including a replica with no eligible jobs. These times can overlap other work.

## Client measurements in execution order

| Run | Stack | Cold prefill/s | Output tok/s | Median TPOT ms | Weighted ms | Send p99 s | Ready p99 s | Decode rounds | GPU busy | Preemptions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 80z | Mooncake | 57,171 | 217.18 | 40.72 | 81.82 | 4.561 | 8.306 | 346 | 96.8% | 0 |
| 80r | Combined | 57,171 | 213.18 | 37.14 | 83.04 | 3.691 | 8.188 | 395 | 96.3% | 0 |
| 81r | Combined | 57,171 | 213.85 | 36.16 | 84.02 | 4.389 | 8.259 | 380 | 96.2% | 0 |
| 81z | Mooncake | 57,171 | 216.30 | 37.58 | 82.92 | 4.309 | 8.198 | 374 | 96.5% | 0 |
| 68r | Combined | 57,171 | 214.75 | 44.51 | 84.16 | 4.256 | 8.594 | 352 | 96.4% | 0 |
| 68z | Mooncake | 57,171 | 216.26 | 33.07 | 80.89 | 4.431 | 8.408 | 368 | 97.9% | 0 |
| 69z | Mooncake | 57,171 | 215.01 | 35.70 | 79.65 | 5.463 | 8.423 | 364 | 95.9% | 0 |
| 69r | Combined | 57,171 | 216.95 | 44.55 | 85.53 | 3.543 | 8.194 | 351 | 96.0% | 0 |

All clients completed 217 requests with zero initial credit mismatches, failed rank keys or client errors. Of 238 deferred targets across both stacks, 234 entered on release and 4 entered later.

Within each pair, Guard and Mooncake agreed on 80.2% of first tokens and 11.2% of full outputs.

Mooncake repeats agreed on 83.4% of first tokens and 11.8% of full outputs.
<!-- END RESULTS -->

## How the earlier tests inform this comparison

The [owner-only replays](../replay/README.md) split the throughput wins and trailed Mooncake on average. In the [four short-prefill pairs](../short/README.md), every targeted batch finished by retirement, yet the throughput advantage appeared in only one pair. An earlier completion can leave wall time unchanged if other work was already hiding the restore. The first owner transfer also introduces a wait of its own.

Only the four fresh comparisons enter this estimate. Their order is 80z → 80r, 81r → 81z, 68r → 68z and 69z → 69r. The label r means combined Guard and z means Mooncake. The earlier trials ran separately under different conditions. Without concurrent single-change controls, the new comparison cannot establish whether the changes reinforce each other.

## Why throughput fell

The [214 matches by request and restore size](../../visibility.md) reached their first scheduled use 38.5 ms sooner after admission on average with Guard. That comparison favored Guard in every pair. Weighted TPOT still rose in all four pairs. Of the 2.87 ms increase, 2.44 ms came from tokens emitted in batches with at least 4,096 prompt positions.

The [time breakdown](../../account.md#what-determined-throughput) shows where the whole replay slowed down. Guard averaged 102.9 ms longer to serve all 217 requests. More one-position rounds accounted for 48.7 ms and time outside the observed rounds for 46.7 ms. The remaining terms mostly offset each other. A faster restore can change which requests run together, and the same scheduler can then assemble different batches.

## Host observations

The local 81r observer disconnected twice, and the 81z observer disconnected once during startup. We reattached to the same remote processes after checking their state. A GPU process query during 81r could have perturbed its timing. Each client ran once. Both observations remain in the comparison. The [host counters](impl/migration.csv) recorded 0 failed page migrations across the 16 replica windows.

## Measurement and verification

Each unprofiled run starts cold and serves 217 dependent requests at concurrency 32 on two TP4 GB200 replicas. Both stacks use GLM-5.3 NVFP4, vLLM 0.35, 10 GiB GPU KV and 8 GiB host KV per rank. Cold prefill is the measured reference of 57,171 fresh positions/s across both replicas. Output rate divides 3,161 tokens by client wall seconds.

Median time per output token (TPOT) weights requests equally. Weighted TPOT divides total time after first tokens by 2,944 subsequent tokens. Time to first token (TTFT) starts at dispatch for send and dependency release for ready. The ready clock includes the wait for a client slot. Each p99 is the 215th smallest of 217 times. Output comparisons reuse prompts and controls and cannot establish numerical equivalence.

Run `python3 -B check.py` here to check [clients](clients.csv), [differences](contrasts.csv), [output agreement](agreement.csv), [admissions](decisions.csv), [page ownership](owners.csv), [owner transfers](restores.csv), [shared batches](dispatch.csv), [eligible jobs](jobs.csv), tables and chart. The offline preparation recomputes timing from client clocks and checks admission order, actual connector source, rank phases and the frozen plan. The standalone checker uses de-identified totals, relative job offsets and recorded quantiles. It reconciles every load and page with one of the three paths, including zero-position fallbacks.
