<!-- SPDX-License-Identifier: Apache-2.0 -->

# Does the decode gap persist on identical inputs?

**Yes, in the single-request rounds we could match.** In 24 standard R′ pairs, Guard took longer than Mooncake at all 31 matched positions before any fallback. These positions came from three requests. After a natural fallback the median difference fell to +36 µs, but those 14 positions came from a single request. Comparing Guard directly with itself across replays, all 14 matched positions from two requests were faster after a natural fallback, by a median 357 µs. There were no exact first-only matches in the fresh replays. The observations share requests and engines. They cannot establish that deliberately choosing the owner path causes a speedup across a replay.

The table gives median Guard minus Mooncake time in microseconds. A dash means no matches. The cold reference is fresh prompt positions/s across both replicas.

| Guard state | Cold prefill/s | Exact positions | Requests | Exact Δ µs | Relaxed pairs | Relaxed Δ µs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| R′ before either path | 57,171 | 31 | 3 | +382 | 72 | +380 |
| R′ after natural fallback | 57,171 | 14 | 1 | +36 | 33 | +17 |
| Pilot after first restore only | 57,171 | 0 | 0 | — | 0 | — |
| Fresh after first restore only | 57,171 | 0 | 0 | — | 8 | +640 |
| Fresh after both | 57,171 | 0 | 0 | — | 3 | -18 |

- A **natural fallback** sends pages through their owners on a step with no model tokens. A **first restore** deliberately does so once during a nonempty decode step. A path counts only after all four ranks complete it. First-only observations exclude any earlier natural fallback.
- A **quiet position** measures the interval between scheduler entries that retires one single-decoder step. We exclude nearby asynchronous admissions and multi-position rounds, pending KV work, queue activity and any recorded Guard transfer overlapping the interval. Mooncake lacks equivalent transfer receipts. The interval includes pipeline and host effects.
- **Exact matches** require the same replica on the same deployment, request, prompt digest, offset and generated prefix including the token fed into the model. We pool replays within a campaign, take each side’s median at each position, then take the median of differences. [Sensitivity checks](matches.csv) restrict pipeline lag, allow different hosts or borrow earlier controls.
- **Relaxed matches** retain the replica, current input token, pipeline lag and side of the final prefill. Context can differ by up to 4,096 positions. Greedy matching takes the smallest context gaps first without replacement. Requests and earlier tokens can differ.

Run `python3 -B check.py` here to reproduce the summaries from [replica counts](replicas.csv) and [deidentified timing rows](positions.csv). Request, prefix and token group numbers indicate equality only. The public checker cannot reconstruct private inputs. [Relaxed results](relaxed.csv) · [Unmatched replica medians](unmatched.csv)
