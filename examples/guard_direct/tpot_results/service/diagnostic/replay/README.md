<!-- SPDX-License-Identifier: Apache-2.0 -->

# Reusing one copy stream or changing one restore

These two GLM-5.3 NVFP4 experiments ask whether the delivery path can speed up aggregate serving. We compare each Guard variant with its own native Mooncake controls and keep the studies separate.

<!-- BEGIN RESULTS -->
| Variant | Wins | Cold prefill/s | Guard tok/s | Mooncake tok/s | Δ tok/s | Δ median ms | Δ weighted ms | Δ send p99 s | Δ ready p99 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| One stream | 0/2 | 57,171 | 212.32 | 217.67 | −5.35 | −0.47 | +0.52 | −0.068 | +0.237 |
| First restore | 2/4 | 57,171 | 212.29 | 214.79 | −2.50 | +0.44 | +0.47 | +0.606 | +0.040 |

![Guard minus Mooncake for every completed pair, ordered by replay](paired.svg)

**First restore by order.** Guard minus Mooncake averaged −3.71 tok/s with Guard first and −1.29 tok/s with Mooncake first. Omitting one pair at a time gave means from −3.95 to −0.36 tok/s. These four pairs share one deployment.

Cold prefill is the measured reference in fresh prompt positions/s across both replicas. The next table shows each client in order. The last two columns count preemptions and slow rank samples in Linux page migration waits. Multiple ranks can wait together, so these counts cannot be converted to wall time.

| Run | Cold prefill/s | Output tok/s | Median TPOT ms | Weighted ms | Send p99 s | Ready p99 s | GPU busy | Preemptions | Wait samples |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 41z | 57,171 | 219.26 | 30.11 | 79.16 | 3.412 | 8.019 | 96.5% | 0 | 0 |
| 41r | 57,171 | 212.80 | 32.30 | 82.90 | 4.015 | 7.798 | 96.6% | 0 | 24 |
| 42r | 57,171 | 211.83 | 31.04 | 78.48 | 4.064 | 8.578 | 97.1% | 0 | 20 |
| 42z | 57,171 | 216.07 | 34.18 | 81.18 | 4.803 | 7.883 | 95.9% | 0 | 0 |
| 43r | 57,171 | 214.67 | 35.63 | 77.90 | 4.783 | 8.436 | 96.4% | 0 | 0 |
| 43z | 57,171 | 213.17 | 33.04 | 82.55 | 4.317 | 8.333 | 96.3% | 0 | 2 |
| 44z | 57,171 | 216.19 | 37.72 | 83.12 | 3.153 | 7.796 | 97.3% | 0 | 0 |
| 44r | 57,171 | 211.77 | 32.51 | 83.70 | 4.187 | 8.084 | 97.1% | 0 | 10 |
| 45z | 57,171 | 213.84 | 32.37 | 77.56 | 5.203 | 7.971 | 95.5% | 0 | 0 |
| 45r | 57,171 | 215.69 | 34.08 | 78.72 | 5.482 | 8.110 | 96.5% | 0 | 1 |
| 46r | 57,171 | 207.02 | 38.52 | 82.93 | 4.607 | 8.043 | 95.3% | 0 | 26 |
| 46z | 57,171 | 215.94 | 35.87 | 78.14 | 3.961 | 8.413 | 96.4% | 0 | 0 |

**One stream output agreement.** Guard and Mooncake matched on 82.0% of first tokens and 13.1% of full outputs within pairs. Mooncake repeats matched on 78.3% of first tokens and 10.1% of full outputs.

**First restore output agreement.** Guard and Mooncake matched on 81.3% of first tokens and 11.8% of full outputs within pairs. Mooncake repeats matched on 81.0% of first tokens and 12.5% of full outputs.

The agreement checks share prompts and controls and cannot establish numerical equivalence.
<!-- END RESULTS -->

## What changed

- **One stream, pairs 41–42.** In the [tested patch](stream/stream.patch), shared readers use the CUDA stream that already delivers local pages from CPU to GPU. The store stream stays separate. Both producers retain their own completion fences. Reusing the stream also changes stream allocation before graph capture.
- **First restore, pairs 43–46.** Once per replica, the [owner path](../first_restore/README.md) handles the first eligible asynchronous restore of at least 32 pages on a decode-only step with exactly one such job. Each owner fetches its pages and the private TP4 group distributes them after the forward pass. Later nonempty steps resume shared reads. The client clock includes this work. These are fresh confirmation pairs, separate from [earlier replays](../replica/README.md).

Both changes were tested separately against the R′ build. Apply the chosen patch at the repo root of that build. The [file hashes](stream/identity.json) identify the stream variant, and the [activation check](stream/receipts.py) verifies four distinct workers and the expected stream handles.

All clients start with empty caches after engine startup. Each replays the same 217 dependent requests at concurrency 32, with 2,962,816 prompt positions and 3,161 output tokens. Both stacks use vLLM 0.35, the same bounded-wait scheduler and router, two TP4 GB200 replicas, and 10 GiB GPU plus 8 GiB host KV per rank. Guard retains copy-only hints and 32-page restore windows. The runs use CUDA graphs with graph timing probes and kernel profiling disabled.

## Reading the results

Each pair contributes one Guard minus Mooncake difference. Throughput is 3,161 divided by client wall seconds. Median time per output token (TPOT) gives every request equal weight. Weighted TPOT divides total post-first-token time by 2,944 subsequent tokens. Time to first token (TTFT) starts at HTTP dispatch for send and at dependency release for ready. Ready includes waiting for a client slot. Each p99 is the 215th smallest time among 217 requests. Different requests can set the two p99s.

The [decode intervals](retirement.csv) use the [same schedule matching](../decode/README.md) as earlier studies. Quiet intervals exclude nearby prefill or restore admissions, visible Guard transfers and queue activity. They can include unobserved work. Repeated steps within a run are correlated. Each study has only a few pairs and no simultaneous unchanged Guard arm. The comparison measures the full stack and cannot isolate the code change.

Run `python3 -B check.py` here to recompute the [client](clients.csv) and [pair](pairs.csv) summaries and verify the figure, [activation](activation.csv), [ownership](owners.csv), [host observations](host.csv) and [agreement counts](agreement.csv). Before release, we recompute the wall time, both TPOT measures and both TTFT percentiles from client timestamps. The standalone checks use the released totals and per-client quantiles. They cannot reconstruct the quantiles from individual requests.
