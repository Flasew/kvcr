<!-- SPDX-License-Identifier: Apache-2.0 -->

# How long did it take to use a restored prefix?

[Serving results](README.md) · [Elapsed time and TPOT](account.md) · [All load summaries](visibility.csv) · [Matched subsets](matched_loads.csv)

**On equal-size restores of the same request, early Guard got to the first scheduled use 38.2 ms sooner after admission than Mooncake.** This held in all six pairs. Requiring the same replica reduced the estimate to 16.5 ms and four wins. Neither comparison holds the surrounding batch or queue fixed.

## Where the time went

We trace four events in order on one worker. The request arrives, the scheduler admits its asynchronous restore, the scheduler first sees the restore as ready, then a scheduled batch first includes the request. The comparison measures host observations. A scheduled batch can wait to execute on the GPU.

For each pair, match the request key and prompt digest, the number of already resident GPU positions and the number of 64-position pages to restore. Only the initial restore before any model computation for that request qualifies. Compare the mean elapsed time over these matches, then weight each replay pair equally. The same request can occur in several pairs. The last three columns repeat the analysis with an additional constraint that both runs selected the same replica.

Entries are differences in **ms**. Negative values favor the first stack. The first six rows compare a Guard configuration against its own native Mooncake controls. The last two rows reuse the enabled Guard clients with controls on the same build. The reference prefill rate is in fresh positions per second across the replica pair.

| Comparison | Cold prefill/s | Matches | Before load | To ready | Ready to use | Load to use | Faster pairs | Same replica n | Same replica Δ | Faster pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original Guard R′ | 57,171 | 1307 | +2.0 | −18.0 | +2.3 | −15.7 | 17/24 | 707 | −15.2 | 16/24 |
| One copy stream | 57,171 | 120 | +40.7 | −40.3 | +3.1 | −37.3 | 2/2 | 57 | −4.3 | 1/2 |
| First owner transfer | 57,171 | 222 | +2.7 | −44.0 | −7.3 | −51.3 | 4/4 | 116 | −56.8 | 4/4 |
| Adaptive placement | 57,171 | 225 | −0.7 | −24.0 | +3.8 | −20.2 | 4/4 | 119 | −27.3 | 4/4 |
| Early short prefill | 57,171 | 324 | +22.1 | −37.7 | −0.4 | −38.2 | 6/6 | 149 | −16.5 | 4/6 |
| Both restore changes | 57,171 | 214 | −12.6 | −42.6 | +4.1 | −38.5 | 4/4 | 123 | −46.1 | 4/4 |
| Early − disabled Guard | 57,171 | 117 | +27.4 | −9.3 | −2.5 | −11.8 | 1/2 | 60 | −18.7 | 2/2 |
| Placement − local Guard | 57,171 | 112 | +0.4 | −14.4 | +4.3 | −10.1 | 1/2 | 56 | −1.2 | 1/2 |

**Before load** runs from arrival at the worker to admission. **To ready** starts at admission and ends at the first scheduler entry observing a ready receipt. **Ready to use** ends at the scheduler entry for the first batch that includes this request. The last two durations sum to **load to use**. Faster-pair counts refer to load to use.

- In the 324 early-path matches, Guard spent 22.1 ms longer before admission. That consumed more than half the subsequent 38.2 ms advantage. The mean difference in send TTFT was −13.0 ms for these requests.
- In the 149 same-replica matches, Guard spent 28.7 ms longer before admission. Send TTFT was 39.0 ms higher. Restricting the comparison changes which requests qualify.
- Over the full workload, [mean send TTFT](account.md) was 16.1 ms higher. Eligibility for a restore depends on routing, page residency, prior completions and cache pressure. The matched subset cannot predict throughput across all requests.

## Were the pages still in transit?

These rows pool **all** asynchronous loads in the six early Guard pairs, weighting each job equally within its stack. The counts differ because the router and GPU cache respond to the live execution. This table reports elapsed times in milliseconds.

| Stack | Cold prefill/s | Jobs | To ready ms | Ready to use ms | Load to use ms | Scheduled immediately | Delayed with throttle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Early Guard | 57,171 | 590 | 137.75 | 18.15 | 155.90 | 273 | 316 |
| Mooncake | 57,171 | 574 | 163.39 | 21.42 | 184.81 | 196 | 370 |

For Guard, 137.75 ms to ready comprised three measured intervals on average.

1. **79.89 ms** elapsed from scheduling the load to the last cleanup observation on any of the four ranks. This includes pipeline wait, submission, claims, transfer and release.
2. **40.39 ms** elapsed from that cleanup to the next scheduler entry. The engine could be processing another batch.
3. **17.47 ms** elapsed from that entry until the scheduler reported readiness. For 469 of 590 jobs it reported readiness at the first entry. For 121 it needed at least one more pass. Worker cleanup precedes publication to the engine, so these timestamps alone cannot tell whether a previous response could have carried the receipt.

After the scheduler saw readiness, 317 Guard loads did not run on that pass. The scheduler recorded throttling on 316 of those passes. Mooncake delayed 378 loads, with throttling on 370. A throttle flag is a property of the scheduler pass and does not establish the cause of any particular delay. This also explains why a sum of [late cleanup offsets](account.md#where-to-look-next) would overstate the evidence for a copy bottleneck. Mooncake lacks equivalent per-job cleanup receipts here.

## Checks

We joined asynchronous admissions to rank receipts by worker and ordered job ID, checked the requested page totals and success on four ranks, then followed each request through the scheduler's pending and ready sets. We stop the search at any new admission for the same ID. All differences use one worker's monotonic clock or the client clock. No calculation subtracts timestamps from different machines.

Run `python3 -B visibility.py` to verify the published per-run and per-pair timing identities and reproduce the tables. The public CSVs contain aggregates. The event joins use private worker receipts, request keys and prompt digests.
