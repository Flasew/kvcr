# What the receipt counts measure

Run `python3 -B verify_effects.py` beside the four CSVs. It checks coverage, identities and counters and rebuilds every summary row. The private audit also reads client token sequences, dispatch receipts, admissions, owner decisions and reader totals. The public verifier can check their exported arithmetic. It cannot reproduce the private trace or attest to KV contents.

Each replay covers the same 217 requests. The two TP4 workers together have a cold prefill reference of 57,171 fresh prompt positions/s. In a case such as `i2u`, `i` identifies the host pair, `2` the block on those hosts and `u` the treatment. G records a readiness event per Guard rank store. U shares an event within eligible deferred dispatches. Z uses native Mooncake. Blank Guard counters for Z indicate that its backend lacks these receipts.

## Reading the files

* [effects.csv](effects.csv) covers all 36 trials. G and U compare against their own block’s Z. Each Z trial compares with the five other Z trials on its hosts.
* [agreement.csv](agreement.csv) covers 24 same-block comparisons, 120 other-block comparisons to Z and 30 distinct Z repeat pairs. `first` counts requests with identical first output token IDs. `whole` counts requests with identical complete token sequences. `both_ext_` restricts both runs to the same requests that used external KV in each. This includes local host restores.
* [summary.csv](summary.csv) uses the same-block comparisons and counts each unordered repeat pair once. `ik` pools both host pairs. `minus_repeat_pp` subtracts the same-host Z repeat agreement in percentage points. For each Guard arm there are 2,604 matched requests across both pairs, against 6,510 comparisons for Z repeats. Reusing runs and requests makes these descriptive rates. Output agreement alone cannot establish correctness.
* [ranks.csv](ranks.csv) covers 24 Guard trials × two workers × four ranks. Each logical store yields four rank receipts, including ranks assigned no pages. The two backends share client checks. Rank-key, receive, exchange and reader failures refer to Guard.

## Counting events and waits

The [measured implementation](https://github.com/Flasew/kvcr/commit/a68990d10c9b3363b9a083ae5a6e888b9c6aba28) records one blocking CUDA event for each ungrouped rank store and one per actual shared group. The audit groups receipts by worker, rank and dispatch anchor. It checks that the anchor belongs to the group and that every member reports its exact size. `events` counts ungrouped rank stores plus groups. `events_saved` compares that run with recording one marker for each of its own rank stores. The realized G and U runs may submit different job counts. Rates per 100 stores use all rank stores as the denominator.

A store can find its event ready without scheduling a wait. For an ungrouped store, `store_waited` reports a submitted synchronization task. In a group, one rank job may launch the task and several siblings can observe the same pending future. A late sibling can see it completed. Count only `store_wait_launched` within groups. Thus `waiters = waited_jobs - grouped_waited_jobs + grouped_waiters`. The counts describe executor submissions. They do not measure time blocked, CUDA queries or actor wakeups. Grouping also changes when the actor is notified.

## Ownership and copies

The audit regenerates prompt page hashes and predicts each job’s per-rank page count using the last hash byte modulo four. Ordered store predictions separate distinct fresh pages on each worker, already-credited prefixes offered again, and fresh pages computed again. Their sum equals `stored_pages`. Re-offers are reconstructed from scheduling and earlier completion evidence. The receipts contain counts, so equal counts cannot prove byte identity.

Each logical load sums pages assigned to owners. Multiplying `owner_load_pages` by 64 gives external tokens plus resumed tokens, including reloads after preemption. A shared page is read by four ranks. Physical host-to-device traffic in bytes is `3452528 × (owner_load_pages + 3 × shared_load_pages)`. The input gate count covers logical load jobs. CPU cores are the average across both workers’ active cgroup samples when each covers at least 95% of its measured interval.
