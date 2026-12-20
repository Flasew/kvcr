<!-- SPDX-License-Identifier: Apache-2.0 -->

# Large fresh-token gaps in 76r and 77r

**The trace evidence points to where a handful of large prompts landed.** It gives little reason to change KVCR event publication to fix this skew. Across 24 earlier R′ and 24 Mooncake runs, both reached at least 30,000 tokens of absolute skew four times. Mean absolute skew was 14,877 for R′ and 15,661 for Mooncake. The earlier pairs are a descriptive check, across different host conditions.

## Which requests created the gap?

Every entry below is signed fresh tokens on replica 1 minus replica 0. The same 72 requests with no previous matching block anywhere cost 518,656 tokens. Six requests with a reusable prefix each required at least 4,096 fresh positions, together 52,416 tokens. The other 139 include any lost reuse.

| Case | Cold pair tok/s | No prior prefix | Six large suffixes | Others | Total gap | Last response 1−0, ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 74r | 57,171 | +15,104 | −28,352 | +2,752 | −10,496 | −77 |
| 75r | 57,171 | −12,672 | +17,984 | −960 | +4,352 | −151 |
| 76r | 57,171 | +34,432 | +5,184 | −2,752 | +36,864 | +158 |
| 77r | 57,171 | +8,448 | +32,576 | −9,792 | +31,232 | +175 |

In 76r, replica 1 had been assigned 21,312 more fresh tokens before the first peer fetch at 6.84 s. It then got all four remaining uncached requests larger than 3,000 tokens. In 77r, replica 1 got five of six large suffixes, including the last 11,456-token suffix at 13.92 s. The router credited all previously seen local blocks on the chosen worker for all twelve large suffix decisions in these two runs.

## Check against what the router could see

I joined the client ledger to the frontend’s selected worker, reported overlap and Guard booking by request ID, then to worker usage by request key. I sorted by selection time and tracked the longest prefix of 64-token block hashes previously assigned to each worker. The booking chains agree across the 28 Guard runs. Mooncake uses the same manifest and request keys. The maximum earlier local prefix is only an upper bound on residency. It counts even concurrent, incomplete and evicted sequences.

The default scorer gives local CPU blocks 0.95 credit and shared blocks zero credit. The host reports rounded weighted overlap. With disk absent, add `floor((host_pinned_blocks + 9) / 20)` blocks back to `overlap_blocks` to estimate the unweighted local match. Sum positive shortfalls against the smaller of the previous local prefix and actual reuse. This flags potentially missing local credit even when no usable local page existed at selection.

| Case | Cold pair tok/s | Actual reuse minus reported overlap, replica 0 / 1 | Reuse beyond prior local history, replica 0 / 1 | Potentially missed local credit |
| --- | ---: | ---: | ---: | ---: |
| 76r | 57,171 | 109,056 / 17,984 | 94,912 / 15,808 | 0 |
| 77r | 57,171 | 139,328 / 58,368 | 127,744 / 50,688 | 384 |

Most of the discrepancy comes from a peer supplying pages after selection. The rest is mainly the configured host discount. There are unresolved metadata notices in both runs, but the selected-worker trace shows no large missing local credit. The 384-token exception is a six-block shortfall on a 192-fresh-token request. Across the earlier 24 pairs this diagnostic averaged 2,693 tokens per Guard run and 7,621 per Mooncake run. The selected-worker logs cannot rule out incorrect events on an unselected alternative, or tell us which choices a different arrival sequence would have produced.

Guard reused all previously matched blocks in 76r. In 77r one 896-token prompt was recomputed while the earlier matching request was still running on the other replica. The hint plan recorded no peer holder. Even eliminating all 896 tokens at fixed placement would leave 30,336 tokens of skew.

## Is a slow restore holding up the last response?

The earlier finisher, replica 0, handled 15,203 versus 3,932 restore pages in 76r and 15,439 versus 8,715 in 77r. It also emitted more tokens in both. In 76r the final request on replica 1 restored only three pages, spanning 4.75 ms from first submit through last cleanup. In 77r that request hit 214 GPU blocks and needed no external read. Replica 1’s last restore finished 1.67 s before its last scheduler entry. Earlier contention can still affect the whole closed-loop arrival order.

I would keep the current event semantics. A KVCR-only optimization should reduce common-step time on both workers and show it at matched batch shapes. A tail-only restore tweak has little direct leverage on these two finishes. Keep every observed outcome in the primary comparison. The skew breakdown is for diagnosis only.

Inputs are `short_prefill`, `joint_queue` and `retest` under this study directory. Use `requests.csv`, `rank-jobs.csv` and the worker and client paths recorded in `audited/*.json`. The overlap calculation follows Dynamo’s `plugins/builtin/src/default/scorer.rs` and `host/src/lib.rs`.
