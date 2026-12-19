<!-- SPDX-License-Identifier: Apache-2.0 -->

# Does the first full restore change subsequent decode time?

This diagnostic changes the transfer path of one scheduled batch on each aggregate GLM-5.3 TP4 replica. The scheduler sends a genuine request through the existing owner delivery and TP4 fanout code. Later eligible loads resume using shared host readers. The patched connector does not issue an extra request, reserve new pages, send a startup probe, or change the policy on hints. The private exchange was already part of this stack.

## Motivation

The earlier archived runs show a shorter quiet decode interval after a natural fallback. They do not isolate its cause. An initialization check of the communicator exercises a small control exchange. A real fallback additionally issues native delivery, indexes KV pages, transfers the payload over the private TP4 group and waits for completion. The extra wait can cost more than subsequent rounds recover. Charge the entire operation to the measured client interval, including any change in routing, load order and queueing caused by elapsed time.

## Decision and safety

Apply [first.patch](first.patch) to the R′ snapshot identified by [identity.json](identity.json). Only the Guard connector changes. An absent or zero `D35_FIRST_RESTORE` preserves normal scheduling. The value `1` enables the diagnostic and any other value rejects startup. The normal single-copy GLM-5.3 aggregate checks and the TP4 layout constraints in the spec still apply. Activation also requires overlap, early shared readers, copy-only peer prefetch, post-sample submission, no group mode and the ordinary same-step fence. The two startup header experiments must be off.

The scheduler first runs all existing reservation checks. For each async load, destinations must be unhashed, distinct, positive and disjoint from all scheduled model pages. Mixed, synchronous and zero-token steps retain their original path. The probe fires once on the first batch satisfying all of the following.

- The batch has exactly one eligible shared-reader job with at least 32 reserved pages. Both local and copy-only peer reads qualify. The threshold gives room for a payload spanning multiple owners. It does not guarantee a particular owner distribution.
- All scheduled rows have one token. No new request is scheduled. The cached request IDs cover the scheduled set, with a positive output count for every row. vLLM 0.35 includes pending output placeholders in this count. If present, the iteration counters must show zero prefill tokens.
- The connector has not already selected such a batch. The state belongs to the scheduler instance and is never reset by a completion, failure or empty step. An unrelated fallback on a zero-token step does not advance it.

For that one job, the scheduler preserves the ordered list of asynchronous jobs and turns off shared reads before issuing any early reader certificate. All ranks receive the same decision in the existing serialized metadata. The owner may begin native delivery while the model runs. The forward gate orders the private collective after model work, and the normal completion fence and failed-page checks apply. The certificate history advances over this step so a subsequent ordinary shared read can still be certified. All other jobs retain their previous behavior.

## Verification

The [opt-in patch](first.patch) changes only the Guard connector. Apply it from a clean checkout of the [serving implementation](https://github.com/Flasew/kvcr/commit/0a1b758c53e229790a94d10693718e5913b4d8be) with `git apply`. Verify the connector digest in [identity.json](identity.json). Use this patch separately from the two header tests. The full test ran ten [focused tests](test_first.py) and 69 existing checks of fences, shared stores, early certificates and reader grouping. The tests include a failed completion and four separately deserialized worker bridges. They exercise control flow on CPU. They cannot establish live CUDA or transport correctness.

The [offline audit](receipts.py) checks that the selected step is the first eligible one, compares page counts with the admission, matches the job ID on all four ranks and requires successful completion. It also checks that subsequent nonempty loads return to shared readers. Zero-token fallbacks remain possible. The reported job latency runs from first rank submission to last rank cleanup and may overlap computation.

## Expected coverage on earlier traffic

[Offline scan](coverage.py) · [Per-worker counts](coverage.csv)

| Earlier study | Cold prompt tok/s per pair | Eligible traces | First step, median (range) | Median pages | Median later decode-only rounds |
|---|---:|---:|---:|---:|---:|
| Reversed replication | 57,171 | 24/24 | 27.5 (23–33) | 209 | 121 |
| Original R′ | 57,171 | 24/24 | 26.5 (23–38) | 208 | 122.5 |

The local scan uses the private replay archives, which are excluded from this export. The scan uses recorded prefill and decode classifications, async admissions and prompt page counts as proxies for eligibility. It does not reconstruct private connector state, simulate a changed schedule, or estimate a throughput gain. These later rounds include rounds with active KV work. A timing comparison should separately examine quiet intervals at matched width, context and progress. GPU event times and clock samples are useful controls because scheduler wall intervals alone cannot locate the change.
