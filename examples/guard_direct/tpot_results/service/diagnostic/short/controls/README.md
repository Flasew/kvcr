<!-- SPDX-License-Identifier: Apache-2.0 -->

# Does earlier dispatch help on the same Guard build?

Two triplets compare Guard with the feature enabled and explicitly disabled. Each triplet also includes one native Mooncake run. The direct Guard comparison isolates the timing flag more closely than the full-stack comparison. Run order reverses across triplets. The runs still encounter different queueing, routing decisions and background activity.

The [first four pairs](../README.md) precede the same-build controls. The [implementation](../impl/README.md) advances a certified shared restore to before the forward pass when at least one row advances more than one position and the batch schedules at most 2,048 positions. Disabled Guard dispatches those same kinds of reads after sampling. The rule leaves the router, hint policy, scheduler, transfer windows and memory budgets unchanged.

Early Guard beat Mooncake in both new triplets and lost three of the original four pairs. Across the six pairs it averaged **215.01 versus 215.07 output tokens/s**. All 81 targeted jobs in 51 batches completed by the scheduler’s first observation of their model step retiring. In the two explicit off controls, 10 of 15 targeted jobs in 7 of 12 batches finished late. The difference in cleanup timing did not translate into a consistent throughput gain. [Host samples](migration.csv) show no failed migrations in the 12 replica windows for these triplets.

**When we chose the controls.** The original plan file was frozen at 23:43 UTC on December 19 and the separate triplet plan at 00:05 UTC on December 20. By then the first Guard client had finished, and its Mooncake control was still loading. The first complete pair finished at 00:08 UTC. The six-pair summary is a supplementary analysis of the two plans. It includes the three preemptions on 76z. The same-build comparison also retains the preemption on 94r.

<!-- BEGIN RESULTS -->
**Effect of enabling early dispatch.** The two same-build throughput differences were +2.19 and −0.82 tok/s, averaging +0.69 tok/s. Two blocks give limited evidence about repeatability.

![All paired effects in planned order, including the same-build comparisons](controls.svg)

### Original four pairs

| Runs | Comparison | Cold prefill/s | Δ tok/s | Δ output % | Δ median ms | Δ weighted ms | Δ send p99 s | Δ ready p99 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 74r − 74z | Early − Mooncake | 57,171 | +5.92 | +2.77 | −5.83 | −3.19 | +0.375 | +0.349 |
| 75r − 75z | Early − Mooncake | 57,171 | −2.23 | −1.03 | +3.62 | +2.35 | −0.663 | −0.114 |
| 76r − 76z | Early − Mooncake | 57,171 | −2.16 | −1.01 | −3.20 | −5.81 | +1.202 | +0.768 |
| 77r − 77z | Early − Mooncake | 57,171 | −5.48 | −2.55 | +1.93 | −6.90 | +0.759 | +0.208 |
| **Mean** (1/4 faster) | Early − Mooncake | 57,171 | −0.99 | −0.45 | −0.87 | −3.39 | +0.418 | +0.303 |

### Two control triplets

| Runs | Comparison | Cold prefill/s | Δ tok/s | Δ output % | Δ median ms | Δ weighted ms | Δ send p99 s | Δ ready p99 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 78r − 78z | Early − Mooncake | 57,171 | +0.82 | +0.38 | −0.00 | +0.84 | −1.291 | −0.137 |
| 78r − 94r | Early − Disabled | 57,171 | +2.19 | +1.02 | +6.34 | −0.55 | −0.379 | −0.254 |
| 94r − 78z | Disabled − Mooncake | 57,171 | −1.37 | −0.63 | −6.34 | +1.39 | −0.912 | +0.117 |
| 79r − 79z | Early − Mooncake | 57,171 | +2.79 | +1.31 | −0.58 | +5.13 | −0.375 | −0.031 |
| 79r − 95r | Early − Disabled | 57,171 | −0.82 | −0.38 | −5.80 | +3.40 | −0.248 | −0.213 |
| 95r − 79z | Disabled − Mooncake | 57,171 | +3.61 | +1.69 | +5.22 | +1.73 | −0.127 | +0.182 |
| **Mean** (2/2 faster) | Early − Mooncake | 57,171 | +1.81 | +0.84 | −0.29 | +2.98 | −0.833 | −0.084 |
| **Mean** (1/2 faster) | Early − Disabled | 57,171 | +0.69 | +0.32 | +0.27 | +1.42 | −0.313 | −0.233 |
| **Mean** (1/2 faster) | Disabled − Mooncake | 57,171 | +1.12 | +0.53 | −0.56 | +1.56 | −0.519 | +0.149 |

### Supplementary six-pair estimate

| Early minus Mooncake | Cold prefill/s | Mean | Descriptive 95% CI | Leave-one-out means |
| --- | ---: | ---: | ---: | ---: |
| Output tok/s | 57,171 | −0.06 | −4.33 to +4.22 | −1.25 to +1.03 |
| Output % | 57,171 | −0.02 | −2.02 to +1.97 | −0.58 to +0.48 |
| Median TPOT ms | 57,171 | −0.68 | −4.28 to +2.92 | −1.54 to +0.35 |
| Weighted TPOT ms | 57,171 | −1.26 | −6.29 to +3.76 | −2.54 to −0.14 |
| Send p99 s | 57,171 | +0.001 | −0.984 to +0.986 | −0.239 to +0.260 |
| Ready p99 s | 57,171 | +0.174 | −0.192 to +0.539 | +0.055 to +0.236 |

Throughput was higher in 3 of six pairs. The throughput interval includes zero. Omitting one pair at a time in order 74 through 79 gave −1.25, +0.38, +0.37, +1.03, −0.23, −0.63 tok/s.

Each of the six early Guard versus Mooncake differences contributes once. The disabled controls are excluded from this calculation to keep one Mooncake reference per block. The percentage row averages within-pair percentage changes. Each two-sided paired Student t interval is the mean difference ± 2.57058 times the sample standard deviation of the differences divided by √6, with five degrees of freedom. The pairs share a deployment and workload, and run conditions can drift. Independence and normality are uncertain. Treat these intervals as descriptive. They do not account for selecting this change after earlier experiments or for multiple endpoints.

### Did eligible jobs actually move earlier?

| Run | Mode | Cold prefill/s | Certified jobs | Eligible jobs | Early jobs | Late eligible jobs | Late / eligible batches | Overhang ms/replica |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 74r | Early | 57,171 | 90 | 9 | 9 | 0 | 0 / 6 | 0.00 |
| 75r | Early | 57,171 | 110 | 20 | 20 | 0 | 0 / 16 | 0.00 |
| 76r | Early | 57,171 | 94 | 14 | 14 | 0 | 0 / 10 | 0.00 |
| 77r | Early | 57,171 | 103 | 18 | 18 | 0 | 0 / 11 | 0.00 |
| 78r | Early | 57,171 | 94 | 4 | 4 | 0 | 0 / 2 | 0.00 |
| 94r | Disabled | 57,171 | 88 | 5 | 0 | 2 | 2 / 5 | 10.05 |
| 95r | Disabled | 57,171 | 92 | 10 | 0 | 8 | 5 / 7 | 43.81 |
| 79r | Early | 57,171 | 96 | 16 | 16 | 0 | 0 / 6 | 0.00 |

### Client measurements in execution order

| Run | Mode | Cold prefill/s | Output tok/s | Median TPOT ms | Weighted ms | Send p99 s | Ready p99 s | Decode rounds | GPU busy | Preemptions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 74r | Early | 57,171 | 219.77 | 33.11 | 81.04 | 5.068 | 8.537 | 339 | 97.5% | 0 |
| 74z | Mooncake | 57,171 | 213.85 | 38.94 | 84.23 | 4.693 | 8.188 | 378 | 95.6% | 0 |
| 75z | Mooncake | 57,171 | 217.06 | 29.77 | 80.99 | 4.618 | 8.049 | 375 | 97.0% | 0 |
| 75r | Early | 57,171 | 214.84 | 33.39 | 83.34 | 3.955 | 7.935 | 358 | 96.8% | 0 |
| 76z | Mooncake | 57,171 | 214.61 | 34.82 | 83.20 | 3.937 | 7.742 | 378 | 96.1% | 3 |
| 76r | Early | 57,171 | 212.45 | 31.61 | 77.39 | 5.138 | 8.511 | 398 | 96.6% | 0 |
| 77r | Early | 57,171 | 209.52 | 35.11 | 79.70 | 4.707 | 8.155 | 410 | 96.3% | 0 |
| 77z | Mooncake | 57,171 | 215.00 | 33.18 | 86.60 | 3.948 | 7.947 | 374 | 97.0% | 0 |
| 78r | Early | 57,171 | 217.08 | 36.99 | 83.96 | 3.875 | 7.954 | 364 | 97.0% | 0 |
| 78z | Mooncake | 57,171 | 216.26 | 36.99 | 83.13 | 5.165 | 8.091 | 372 | 97.1% | 0 |
| 94r | Disabled | 57,171 | 214.89 | 30.65 | 84.52 | 4.253 | 8.207 | 392 | 97.0% | 1 |
| 95r | Disabled | 57,171 | 217.24 | 38.49 | 85.24 | 3.713 | 8.293 | 354 | 97.0% | 0 |
| 79z | Mooncake | 57,171 | 213.63 | 33.27 | 83.51 | 3.840 | 8.111 | 392 | 97.1% | 0 |
| 79r | Early | 57,171 | 216.42 | 32.68 | 88.64 | 3.465 | 8.080 | 347 | 96.7% | 0 |

### Output agreement against the matched Mooncake runs

**Original pairs.** First tokens agreed on 81.1% of requests and full outputs on 12.2%.

**Early in triplets.** First tokens agreed on 82.3% of requests and full outputs on 10.8%.

**Disabled in triplets.** First tokens agreed on 80.6% of requests and full outputs on 9.9%.

**Mooncake repeats in triplets.** First tokens agreed on 80.6% of requests and full outputs on 11.1%.
<!-- END RESULTS -->

## Measurement and verification

**Study design.** The original four pairs and the two triplets are reported separately. A triplet's two Guard contrasts share its Mooncake result. All completed runs enter their assigned comparisons, including any without eligible restores. The client tables follow execution order. The counts beside the means show how often the left run achieved higher throughput. A positive difference favors the left run for throughput and the right run for latency.

**Client clocks.** Each unprofiled run serves 217 dependent requests at concurrency 32 on two TP4 GB200 replicas with GLM-5.3 NVFP4, vLLM 0.35, 10 GiB GPU KV and 8 GiB host KV per rank. The measured reference for cold prefill is 57,171 fresh prompt positions/s across both replicas. Output throughput divides 3,161 tokens by client wall seconds. Median time per output token (TPOT) weights requests equally. Weighted TPOT divides total time after the first token by 2,944 subsequent tokens. Time to first token (TTFT) starts at dispatch for send and dependency release for ready. Each p99 is the 215th smallest of 217 observations. Shared prompts and controls limit what output agreement can establish.

**Job and batch timing.** A job is late if the last of its four ranks finishes cleanup after the scheduler first observes retirement of the admitting step. A batch can contain several jobs. It counts as late once if any eligible job finishes late. Overhang sums the positive final cleanup offsets of eligible batches and divides by two replicas, including any replica with no eligible jobs. These intervals can overlap other work. The exposed time cannot be converted directly to recoverable wall time.

Run `python3 -B check.py` in this directory to verify [clients](clients.csv), [contrasts](contrasts.csv), [agreement](agreement.csv), [certified batches](dispatch.csv), [eligible jobs](jobs.csv), tables and chart. The preparation step checks both frozen plans, worker sources, all rank phases and private client timestamps. The standalone checker uses de-identified aggregates and relative timing offsets. Batch and job numbers in these files are local ordinals.
