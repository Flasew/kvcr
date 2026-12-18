<!-- SPDX-License-Identifier: Apache-2.0 -->

# GLM-5.3 with identical bounded waiting

[Follow-up with 118 live replays](IDLE.md) · [Throughput and TTFT](summary.svg) · [Restore and step timing](mechanisms.svg)

**Mooncake averaged 214.61 output tokens/s and Guard averaged 214.31.** Guard won 5 of 12 matched pairs. The difference of −0.14% was small compared with variation between trials. We have no evidence of a sustained throughput advantage here.

| Two aggregate TP4 replicas | Replays | Cold prefill tok/s | Output tok/s | Send p99 | Ready p99 | Median TPOT | GPU busy |
|---|---:|---:|---:|---:|---:|---:|---:|
| Guard with per-owner store suppression and 5 ms offset | 12 | 57,171 | 214.31 | 4.354 s | 8.231 s | 38.63 ms | 96.70% |
| Mooncake Store | 12 | 57,171 | 214.61 | 4.299 s | 8.054 s | 38.39 ms | 96.65% |

The [previous experiment](SHARED_READS.md) found a 2.44% gain against stock Mooncake. When Mooncake received the same scheduling rule, Guard lost both follow-ups. Here both stacks again used identical scheduling code. We kept the router cost function and each stack's original hint behavior. Guard used its copy-only peer hint and prefetch path. Mooncake used native Store with the existing event adapter. Actual destinations changed with live queue state.

## What changed in Guard

1. One owner stores each replicated MLA page. All four ranks can restore from its pinned host slot, including eligible copy-only peer fetches. The owner holds the claim through reader completion. Disjoint GPU reservations can proceed without waiting for a model-stream fence. Uncertified reservations retain their original ordering.
2. The low two bits of the final hash byte select the owner. Local and potential peer allocations are charged to each pool's conservative capacity bound. While that bound fits, a published page can suppress an otherwise redundant store during other active stores. The filter grants no cache credit. Across confirmation it rejected 164,110 of 287,752 candidate offers. Submitted offers and physical writes are different counts.
3. For certified restores, submit after sampling and acquire host claims immediately. On steps scheduling one position per request, enqueue the GPU copy at least 5 ms after CPU submission. This leaves room for small model inputs on the copy engine. A slow restore can still miss the next batch.

These settings are experimental. The low-byte placement needs fresh, consistently configured pools. The [ledger](glm53-parity.csv) lists exact arm switches in `flags` in addition to the common single-copy, probe and overlap configuration. Cases h1–h6 and d1–d6 are the fixed comparison. Each pairs a Guard g run and a Mooncake z run. Both enable `D35_JOIN_WINDOW=3`, `D35_SCAN_LOADS=1` and `D35_PARTNER=1`. Neither enables the later full-hit experiment.

## Time accounting

Guard spent 120 ms less per replay in short prefill intervals. Larger prefills cost 82 ms more, decode-only intervals 52 ms more, and remaining time 7 ms more. That leaves 21 ms more from first dispatch to the final response. Times average the two replicas. Prefill intervals may also contain decode work. Guard used fewer short prefill steps (58.9 vs 61.5) and fewer decode rounds (361.1 vs 372.6). Its median decode-only intervals averaged 11.89 vs 11.21 ms when admitting new restores and 11.41 vs 10.94 ms on other passes. These groups can differ in context and overlap.

Of 2,962,816 prompt positions, 659,200 were compulsory. Guard and Mooncake reused 99.990% and 99.978% of the remainder. Their extra fresh positions were worth 3.9 and 9.0 ms per replay at the cold prefill rate. That reference ignores decode and contention. Both stacks have more opportunity in the timing and placement of work than in recovering additional hits.

Send time to first token starts at HTTP dispatch. Ready time begins when dependencies are satisfied and includes waiting for a client slot. The third slowest request defines p99. Only four of the 24 runs had the same request at both p99 ranks. All three slowest requests on either clock in every run had zero cache hits. Subtracting the two p99s cannot isolate client wait.

## Evidence

Each fresh-engine replay used two GB200 TP4 replicas, vLLM 0.35.0, GLM-5.3 NVFP4 revision `6e389189d564d9d3e4ea7fa284fe91f136d8ae2a`, FP8 MLA KV, 64-token pages, a 16,384-token batch limit, 10 GiB GPU KV and 8 GiB host KV per rank. Total RAM and staging allocations can differ. The same 217 dependent requests ran with concurrency 32. Output rate divides 3,161 tokens by client wall time, excluding model load and warmup. Statistics average per-replay values.

We screened 39 variants in 97 runs, sometimes sharing a control. One test host repeatedly stalled on page migration. We replaced that worker before the last screen, retained the affected runs and held both host pairs fixed throughout confirmation. Configuration g led by 1.50% in its two screening pairs. The predeclared comparison used 24 new replays on the same trace, with six pairs per deployment and three of each order per deployment. The effect was +0.03% on F and −0.32% on C2. A one-sided paired sign-flip test gave p = 0.647. An approximate 95% paired t interval was [−2.07, +1.45] output tokens/s, assuming independent pairs. The experiment covers one workload on two host pairs.

Prompt hashes and requested lengths matched on all 24 replays. No client errors, failed receives, failed rank keys or initial credit discrepancies were observed. All preemptions count. Guard logged reliable-connected UCX RMA on all ranks, 1,134 successful loads including 1,126 shared reads, and the expected four-rank split on every load. Reconstructed per-owner store counts agreed. At most 1,729 of 2,488 slots were needed on any rank for its assigned prefixes. First tokens agreed on 79.8% of matched requests versus 80.2% between Mooncake repeats. Whole outputs agreed on 11.6% versus 10.3%. Dynamic batching varies, and these checks cannot establish output accuracy.

Run `python3 examples/guard_direct/check_parity.py` for a standard-library consistency check and recomputation from the ledger. The frozen Git tree is `4a5f416e575417ab8aff141d68fe038aa081fd81` at [the tested revision](https://github.com/Flasew/kvcr/commit/bbbf3793abc990bf8e9ecc19db57af804762a8cb). The ledger records local build revisions. The same tree was published in a separate Git commit. Replaying requires the external trace, client, serving environment and cluster harness. The ledger includes digests and metrics only.

## Separate follow-up on full hits

With `D35_FULL_HIT_PARTNER=1` on both stacks, a fully covered prompt can still run while one short suffix waits for another. The pending partner must fit, cannot be replaced with another target, and has only the remaining original three-pass budget. Guard used the exception once per replay. Both suffixes joined a pending partner one pass later. Neither Mooncake run used the exception.

In [two additional pairs](glm53-full-hit.csv) Guard led by 0.9 ms on one deployment and lost by 38.5 ms on the other, averaging 213.60 vs 213.87 output tokens/s. These are pilots. The local observers exited after launching the second replay on each host pair. We resumed observation of the same live processes, but GPU and host samplers did not start in those two replays. The blank utilization cells reflect missing samples. All four had complete client, prompt and transfer checks. The pilot is excluded from the main comparison. The option stays off by default.

## Next experiment, CPU tests only

Even when neither the decode scheduling pass nor the pass spanning its retirement showed arrivals, admissions, stalls, completions, queues or pending KV work, scheduler calls took a median 0.512 ms on Guard versus 0.116 ms on Mooncake. The filter selected 844 intervals on each stack, with median decode width six. Prior actor activity and GPU transfers may still overlap an interval.

Two additional options are disabled in all the measured replays above. Both leave the scheduling rule, hint protocol, metadata poll frequency and GPU fences intact.

* `D35_IDLE_STORE=1` installs a connector-local vLLM 0.35.0 handler only for the fresh, single full-attention group configuration. If every scheduled row is an ongoing decode and every store cursor covers every keyed chunk, there is no candidate or cursor update. Any new request, preemption, finish, new key or outstanding retry falls through to the original selector. Check the initialization and shutdown markers for activation and skipped steps.
* `D35_BOUNDED_DRAIN=1` bounds nonblocking receives by outstanding sent messages. It skips an empty quorum drain. A delayed duplicate is rejected on a subsequent receive. A client with no outstanding sent request will not check the socket again until it sends something. The protocol assumes exactly one response per request.

The focused CPU tests are in `check_idle_store.py` and `check_bounded_drain.py`. They include comparisons with the pinned vLLM store handler and partial, out-of-order or malformed metadata replies. Live throughput and TTFT for these switches remain unmeasured.

Preflight caught a configuration error before any live trial enabled these options. vLLM 0.35 defaults to a retention interval of zero. The first selector accepted only `None`. The revised check accepts both in this full-attention configuration. On the local CPU with six decoders, the median paired thread time saved was 25.9 µs for an empty store scan and 23.3 µs for a separate empty four-rank socket drain. Each figure uses ten alternating pairs. Actual polls with outstanding requests still require receives.

Replaying the 12 Guard traces through the original and optimized selectors on CPU skipped 2,235 of 4,542 steps (49.2%) and 18,056 of 38,236 scheduled rows. Both selectors produced identical ordered candidates, jobs, fence arguments, store events and cursor states. We reconstructed hashes from the prompts and matched the recorded kind and per-rank counts of 2,819 stores and 1,134 loads in job order. The replay models store acceptance from each recorded prefix cut, assumes no retries and substitutes positional GPU block IDs. This checks the selector logic. It cannot verify payloads, GPU lifetimes or a speedup.
