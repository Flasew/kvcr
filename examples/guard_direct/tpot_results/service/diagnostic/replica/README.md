<!-- SPDX-License-Identifier: Apache-2.0 -->

# Does one early restore make Guard faster?

**Keep the usual shared readers.** Against Mooncake the [pilot](../README.md) win reversed in block A (−3.09%) and held in B (+0.65%). Against unchanged Guard, throughput rose 0.26% and 0.66%, but weighted time per output token (TPOT) rose 7.57 and 4.27 ms.

The [patch](../first_restore/README.md) routes one restore per replica through page owners and the private TP4 group during the timed replay. It selects the first decode-only step with one asynchronous restore of at least 32 pages, then resumes shared reads.

![Throughput and latency changes for the early restore against each control in each block](paired.svg)

## All six cold replays in execution order

Both stacks served 217 dependent GLM-5.3 NVFP4 requests and 3,161 output tokens at concurrency 32 on two TP4 GB200 replicas. We fixed vLLM 0.35, the bounded-wait scheduler, router and per-rank KV budgets (10 GiB GPU, 8 GiB host). Both Guard arms used copy-only hints and 32-page restore windows. Cold prefill measures fresh prompt positions/s across the pair.

| Block | Run | Arm | Cold prefill/s | Output tok/s | Median TPOT ms | Weighted ms | Send p99 s | Ready p99 s | GPU busy | Wait samples |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 87r | One restore | 57,171 | 208.59 | 34.44 | 85.33 | 4.275 | 9.101 | 94.4% | 96 |
| A | 87z | Mooncake | 57,171 | 215.24 | 35.03 | 78.07 | 5.372 | 8.590 | 96.5% | 0 |
| A | 97r | Usual Guard | 57,171 | 208.06 | 36.84 | 77.76 | 5.100 | 8.046 | 96.4% | 9 |
| B | 98r | Usual Guard | 57,171 | 213.53 | 34.14 | 79.15 | 4.544 | 8.572 | 96.7% | 0 |
| B | 88z | Mooncake | 57,171 | 213.54 | 36.13 | 80.36 | 4.367 | 8.005 | 96.8% | 7 |
| B | 88r | One restore | 57,171 | 214.93 | 39.10 | 83.41 | 4.696 | 8.341 | 97.0% | 15 |

**TPOT and batch composition.** Median TPOT weights each request equally. Weighted TPOT divides summed time after the first token by 2,944 subsequent tokens. Compared with usual Guard, 31 and 33 more of these tokens shared rounds with at least 4,096 prefill positions. The extra time in those rounds averaged 6.13 ms per token across blocks, close to the 5.92 ms overall increase.

**Time to first token.** Send starts at HTTP dispatch. Ready starts when dependencies clear and includes waiting for a client slot. Against Mooncake, send p99 fell 0.384 s on average but ready p99 rose 0.424 s. Different requests can set each percentile.

**Timing and limitations.** The [four activations](restores.csv) occurred at steps 25 and 27 in A, then 26 and 24 in B. First rank submission to last rank cleanup took 27.74, 32.33, 21.64 and 21.98 ms, including overlap with compute. Waits count slow rank samples during Linux page migration. Ranks can stall together. The 96 samples in 87r complicate attribution, and two blocks give little precision.

**Correctness.** All prompts and output lengths passed validation. [Ownership](owners.csv) reconciled for all 10,300 deposited pages per Guard run. Against same-block Mooncake, one restore matched 176 and 170 first tokens out of 217, and 19 and 22 full outputs. [Mooncake repeats](output-check.csv) matched 175 first tokens and 18 full outputs. Agreement alone cannot establish numerical equivalence.

Run `python3 -B check.py` here to verify the [clients](verified-clients.csv), [contrasts](verified-contrasts.csv), owner counts, agreement rates, table and plot.
