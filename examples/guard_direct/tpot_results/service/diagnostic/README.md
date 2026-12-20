<!-- SPDX-License-Identifier: Apache-2.0 -->

# Why does Guard spend more time in some decode rounds?

**[Shared readers versus Mooncake](actor/readers/README.md)** · Direct Guard won 5 of 6 matched pairs, averaging 215.71 versus 213.19 output tokens/s (+1.18%). Weighted TPOT changed by -2.50 ms and median request TPOT by +2.51 ms. First-token p99 changed by +0.640 s from dispatch and -0.032 s from dependency release.

[Full serving comparison](../README.md) · [Pilot clients](clients.csv) · [Per-replica checks](activation.csv) · [Wall time](timing.csv)

**[Fanout initialization added 317 µs per replay.](actor/resources/README.md)** The same captured graph slowed on all 12 fixed comparisons immediately after Guard created the private TP stream, NCCL group and scratch buffers.

**[The gap appeared before any requests arrived.](shapes/README.md)** With the same inputs on the same GPUs, Guard took 299.5 µs longer per graph across 12 fixed comparisons. During serving, the median across 28 matched steps was +302.0 µs. Added copies cost both stacks about 50 µs. Guard ran first and paid for kernel tuning, so this pair leaves startup order unresolved.

[The time breakdown](timing/README.md) puts the graph gap in context. Saving 299.5 µs per full replay at the same call count would account for about 46 ms of the 402 ms client difference on the mean replica clock. Steps with new prompt work also differed in duration and batch composition.

[Reversing stack order](actor/README.md) did not eliminate the service gap. In 24 original pairs with cached FlashInfer settings, Guard took longer in isolated decode steps every time. [Starting I/O after capture](actor/live/README.md) slowed the same graph in all 12 comparisons. The median excess shift was 319 µs. Delaying initialization left the slowdown in place during service.

**[Sustained GPU clock differences](clocks/README.md) explain little of the observed gap.** Among the 20 comparisons with clock telemetry, the median difference was +250 µs on isolated decode steps. It remained +223 µs after excluding workers with any sampled clock dip. Transients shorter than the sampling interval could escape detection.

**[Earlier dispatch on short prefills](short/controls/README.md) helped some requests without a clear throughput win.** All 51 targeted batches in six enabled clients finished by the scheduler observation of retirement. Weighted TPOT averaged 1.26 ms lower than Mooncake and ready TTFT p99 averaged 174 ms higher. See [when the pages became usable](../visibility.md) and [how latency moved between phases](../account.md).

**[Combining the first owner transfer with early dispatch](combined/README.md) did not establish a speedup.** The combination won one of four pairs and averaged 214.68 versus 216.19 output tokens/s.

The [initial four early-dispatch pairs](short/README.md) averaged 3.39 ms lower weighted TPOT and 0.99 fewer output tokens/s than Mooncake. All 43 eligible batches finished by the scheduler observation of retirement. [The distribution of fresh work](short/skew.md) helps explain the last two pairs.

**[NUMA placement](placement/README.md) reduced migration waits but slowed copies.** Guard moved buffers on one of the two replicas. It beat local Guard by 0.45% and 2.22% in the two matched controls. Across four comparisons with Mooncake it averaged 214.72 versus 215.38 output tokens/s. Send p99 improved by 720 ms and ready p99 by 87 ms. Weighted TPOT rose 5.14 ms. Keep local memory as the default.

**[Four more pairs](replay/README.md) put the forced restore behind Mooncake by 1.16% on average.** Two wins did not offset the losses. Even the best leave-one-pair-out mean was negative. Sharing one CUDA stream averaged 5.35 output tokens/s behind Mooncake in two separate pairs.

- [Matched inputs](token/README.md) narrow the historical comparison to identical prompts, generated prefixes and single-decoder positions. Only three requests contributed exact matches before the natural fallback. The new forced restore had no exact matches to its own control under these criteria.
- [Page migration](migration/README.md) occupied more of Guard’s serving time. On the earlier 24 pairs, excess wait samples were nearly uncorrelated with the throughput difference. Comparing individual episodes with the slower replica helps distinguish a pause that delayed the client from one hidden by other work.

**The [queue and warmup experiments](queues/README.md) did not produce a consistent win.** The gap persisted with 32 CUDA connections on both stacks. Warming a full private exchange before serving won one of two pairs and increased weighted TPOT in both.

**Most of the matched decode gap was [inside the CUDA graph](device/README.md).** With the usual Guard setup we measured a median 80 µs more in replay and 8 µs more outside it across 26 matched steps. These instrumented replays are separate from the throughput results.

**The [six-run replication](replica/README.md) split the two comparisons with Mooncake.** The change gained 0.26% and 0.66% against unchanged Guard, with higher weighted TPOT in both runs. The earlier pilot follows.

**One real restore beat the immediately preceding Mooncake run by 1.64%**, 215.29 versus 211.81 output tokens/s. Median time per output token (TPOT) worsened by 8.13 ms. Mooncake’s rate was the lowest among five controls, and the two unchanged Guard runs averaged 216.35. This one pair does not establish a repeatable speedup.

A geometry message alone gave no clear gain. Sending it before CUDA graph capture averaged −6.53 tokens/s over four pairs. Sending it after capture measured −2.51 tokens/s in one pair. Keep the existing Guard settings while testing the real restore with fresh controls.

The [main replication](../README.md#why-did-the-lead-disappear) put the throughput deficit at about 67 ms per replay. Longer one-position rounds contributed about 50 ms. Two observations suggested experiments we could run without changing routing, scheduling or the cache budget.

## 1. What changes after the first fallback?

Guard normally lets all four GPUs read the restored pages from shared host memory. When a restore lands on a step with no model tokens, Guard can instead deliver each page to its owner and distribute it over the existing private TP4 group. We call that a *fallback*. We split the trace at the last rank’s completion of the first such restore.

![One-decoder intervals before and after the first fallback with within-worker controls](fallback.svg)

In nine archived studies, 116 of 456 Guard replica traces contained at least one fallback. All 146 were on zero-token steps. Only 43 traces had quiet single-decoder intervals on both sides. All 43 got faster. The median across these replicas fell from **8.146 to 7.822 ms**. The median of the paired reductions was **0.327 ms**. The scheduler itself took 0.264 and 0.263 ms respectively. A separate replication had just two eligible traces. Both improved, with a median reduction of 0.432 ms.

The [first natural fallback](original-fallbacks.csv) happened between scheduler steps 163 and 280, with a median of 192.5. A [scan of the 48 R′ replica traces](first_restore/coverage.csv) found a candidate for a real restore around step 27, leaving a median 121 to 122.5 decode-only rounds across the two studies. **A scale estimate** is 121 × 0.327 ms ≈ 40 ms per replica. Both replicas run in parallel. This figure assumes every such round saves as much as a quiet single-decoder interval. It ignores the extra restore cost, overlap and schedule changes. The 67 ms deficit in the main repeat is larger.

A quiet interval runs from one scheduler entry to the next, surrounded by three consecutive steps that each decode one position per active request. We exclude admissions, queue changes, blocked work and overlapping Guard transfers. This clock includes work outside the scheduler and can include GPU execution. It measures elapsed time between scheduling decisions, which is different from a request’s TPOT during a busy replay.

Matching on decoder count, context within 4,096 positions and schedule progress within 20 percentage points left 25 eligible replicas. All 25 improved. Requiring the same side of the final prefill left seven, all faster. Splitting at an empty Guard step before fallback or at the first empty-step Mooncake restore yielded only 2 of 8 and 7 of 17 improvements. The selection of traces and shared controls preclude treating rounds as independent experimental units.

[Paired replicas](original-within-worker.csv) · [Alternative splits](original-controls.csv) · [Replication](retest-controls.csv)

## 2. Does a one-time transfer reproduce the change?

The private group already runs a scratch collective at initialization. We added a 48-byte geometry message on each rank using the real exchange thread. Early runs send it before CUDA graph capture. The late run sends the same message during the readiness hook after graph capture. The two startup probes send no KV data, launch no model requests and leave the caches empty. Startup time is outside the client clock.

Each cold client runs the original 217 dependent requests at concurrency 32, generating 3,161 output tokens. Both stacks use the same bounded-wait scheduler, two GB200 TP4 replicas, 10 GiB of GPU KV and 8 GiB of host KV per rank. Guard uses the R′ settings, including the 32-page restore window, shared store events and copy-only hints. The unchanged controls disable the extra message on the same source. The real-restore run instead changes how Guard delivers the first eligible batch of KV pages during service. Each Guard row below shares its workload and deployment with the Mooncake row immediately below it. Cold prefill is the measured rate of fresh prompt positions across both replicas.

![Every matched throughput, median TPOT and time-to-first-token contrast](pilot.svg)

| Condition | Runs | Cold prefill/s | Output/s | Median TPOT ms | Weighted ms | Send p99 s | Ready p99 s | GPU busy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unchanged | 2 | 57,171 | 216.35 | 33.77 | 81.46 | 4.206 | 8.013 | 97.48% |
| Mooncake | 2 | 57,171 | 215.73 | 35.85 | 81.80 | 4.277 | 8.159 | 97.19% |
| Early header | 4 | 57,171 | 209.18 | 36.96 | 84.33 | 4.330 | 8.539 | 96.47% |
| Mooncake | 4 | 57,171 | 215.71 | 33.42 | 79.74 | 4.454 | 8.221 | 97.19% |
| Late header | 1 | 57,171 | 209.30 | 39.97 | 86.55 | 4.117 | 8.158 | 95.49% |
| Mooncake | 1 | 57,171 | 211.81 | 32.19 | 78.47 | 5.419 | 8.188 | 96.65% |
| Real restore | 1 | 57,171 | 215.29 | 40.33 | 87.76 | 4.212 | 8.412 | 96.94% |
| Mooncake | 1 | 57,171 | 211.81 | 32.19 | 78.47 | 5.419 | 8.188 | 96.65% |

We average replay-level measurements. Weighted TPOT sums post-first-token time and divides by 2,944. Send TTFT starts at HTTP dispatch. Ready TTFT includes time waiting for a client slot after the request’s dependencies clear. The p99s can come from different requests.

The chronological blocks were 82r → 82z → 92r, 93r → 83z → 83r, 84z → 84r and 85r → 85z, then 86r → 86z → 89r. In each of the first two blocks, both Guard configurations share a Mooncake control. Run 86z also serves as the reference for 86r and 89r. The comparisons are correlated. This is one deployment and the unchanged controls cover just the first two blocks.

### Where the time went

Each row measures Guard minus Mooncake in milliseconds. A positive value means Guard took longer. We split one-position rounds into the contribution from the number of rounds and the contribution from their average duration. Mixed rounds include multi-position prompt work. Edges cover the time outside the scheduler trace. Half the gap between replicas’ finish times converts the replica mean into client completion time.

| Guard run | Cold prefill/s | Count | Duration | Mixed | Edges | Half finish gap | Total | Migration samples G / M |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 92r | 57,171 | −66.7 | +74.0 | +24.5 | +12.3 | −76.2 | −32.1 | 0 / 0 |
| 93r | 57,171 | −66.7 | +47.7 | −81.8 | +10.1 | +38.1 | −52.5 | 0 / 0 |
| 82r | 57,171 | −38.7 | +58.3 | +427.4 | +27.5 | −62.9 | +411.6 | 0 / 0 |
| 83r | 57,171 | +332.8 | +220.9 | +325.4 | +16.7 | −15.9 | +879.9 | 132 / 0 |
| 84r | 57,171 | −205.0 | +111.0 | −68.4 | +18.6 | +40.7 | −103.1 | 0 / 0 |
| 85r | 57,171 | +51.4 | +136.9 | +473.9 | +21.1 | −16.4 | +666.9 | 103 / 0 |
| 86r | 57,171 | −214.1 | +414.4 | −81.8 | +50.9 | +9.5 | +178.9 | 43 / 0 |
| 89r | 57,171 | −180.6 | +69.5 | −199.8 | +40.1 | +29.7 | −241.2 | 0 / 0 |

In 83r one replica recorded **132 slow rank samples** in Linux’s page migration wait path, against zero on 83z. The host recorded 29,596 successful page migrations during that replica’s observation window. A sample counts a rank, several ranks can stall at once, and the counters are node-wide. We cannot charge every migration to Guard or convert those counts directly to seconds. All affected runs remain in the comparison.

![Migration waits by host cohort and GPU rank](migration.svg)

The [rank distribution](rank-migration.csv) changed between deployments. In the four main studies, 579 of Guard’s 580 slow migration samples appeared on ranks 0–1, pinned to NUMA node 0. Mooncake had 50 samples, all on ranks 0–1. On this deployment, 278 of 278 Guard samples were on ranks 2–3, pinned to NUMA node 1. These waits affected 3 of 8 Guard runs and 0 of 5 Mooncake runs. That shift points to a host-dependent effect.

[Node counters](node-samples.csv) give a second check. On the first replica, migration bursts overlapped 9.8 s in 83r, 12.4 s in 85r, 7.1 s in 86r. We group adjacent 200 ms samples when migration or compaction counters change no more than 1.2 s apart. All sampled migration waits on those replicas fell inside these bursts. These durations measure exposure to migration. They cannot tell us how long inference was blocked. A useful follow-up would balance both stacks over the host’s migration cycle, recording the same counters before launch.

Before the first natural fallback, the [quiet single-decoder intervals](intervals.csv) had these pooled medians, with interval counts in parentheses. Mooncake 7.777 ms (81) · Unchanged 8.117 ms (9) · Early header 8.122 ms (24) · Late header 8.084 ms (1). These are correlated observations. The number of requests still active at the end of a replay changes which intervals qualify.

### What happened with a real transfer?

After starting the late probe, we froze a separate [one-run extension](real-plan.md) before the 86z control started. In 89r, Guard sent the first eligible decode-only restore with at least 32 pages through native owner delivery and the existing TP4 exchange. The full transfer and completion checks are inside the timed replay. All later eligible jobs returned to shared reads. There were no synthetic requests. The comparison shares 86z with 86r. This single order gives no estimate of run-to-run uncertainty.

The [four-rank receipts](deliveries.csv) show that replica 1 restored 256 pages at step 26 in 22.73 ms and replica 2 restored 239 pages at step 31 in 21.76 ms. The intervals from last forward readiness to final cleanup were 4.57 and 4.29 ms. The two workers can overlap each other, and both intervals include work that can overlap other activity.

**The original single-decoder mechanism remains unresolved.** No quiet interval in 89r had just one decoder. The Mooncake control had 7.769 ms (18 rounds). The earlier unchanged controls had 8.117 ms (9 rounds) before a fallback. We could match only nine of 33 quiet intervals across widths against Mooncake within 4,096 context positions and ten percentage points of schedule progress. The median difference for these nine was −0.165 ms. They are correlated observations from one pair.

### Why did throughput improve while TPOT got worse?

![Wall time and weighted TPOT contributions from the same measured client pair](exposure.svg)

**Guard finished 241 ms earlier.** It ran 253 one-position rounds across both replicas versus 286 for Mooncake. The 33 fewer rounds saved 181 ms in the replica mean. Each round was still slower, costing 69 ms. Mixed prompt and decode work saved another 200 ms. Startup, final delivery and imbalance between replicas gave back about 70 ms.

**More output tokens shared expensive prefill rounds.** For each of the 2,944 output tokens after the first, we tracked the scheduler interval that produced it. Guard produced 409 of these tokens alongside at least 4,096 prompt positions, versus 340 for Mooncake. The average such interval experienced by a token was actually shorter for Guard, 482 versus 497 ms. Exposing 69 more tokens to these intervals raised their contribution to weighted TPOT by 9.63 ms. The remaining components offset 0.34 ms. A mixed round counts once on a replica’s clock and once for each active decoder that experiences it.

The [per-request breakdown](token-time.csv) also explains the median. Swapping the five measured components between paired requests in every order assigns 7.15 ms of the 8.13 ms median difference to large-prefill rounds. This is a descriptive Shapley allocation. It uses the 217 observed request pairs and makes no prediction about the result of changing a single component.

Relative to 86z, send p99 improved by 1.207 seconds. Ready p99 rose by 224 ms. Guard completed the trace faster, but users waiting for a free client slot could still see worse tail latency.

**How much confidence should we place in this win?** Mooncake 86z was the slowest of five controls on the deployment. The median was 215.32 output tokens/s. The 215.29 measured with a real restore also trailed the two earlier unchanged Guard runs, which averaged 216.35. The matched result is real, but these other runs weaken the case that the transfer caused it. Repeat with both controls and reverse the order before adopting it.

### Which delay repeats across the earlier 24 pairs?

![Paired one-position intervals and large-prefill contributions to time per output token](repeat.svg)

In each one-position round, every scheduled request advances by one position. We exclude each request’s first token. Each later token gets the time between its round’s completion and the previous round’s completion. A round with eight such tokens contributes eight observations to this average. These intervals include host and device work, including time near restores. They cannot isolate the GPU kernel or the connector.

**Guard took longer per token in these rounds in all 24 pairs** from the two earlier comparisons. The average gap was 0.464 ms in the original comparison and 0.467 ms with reversed order. The median across pairs was 0.425 ms. In the separate first-restore pilot the gap was 0.298 ms. The pilot sits inside the earlier range of 0.242 to 1.365 ms. We need both controls on each deployment to tell whether the transfer changed this gap.

For weighted TPOT, divide each category’s summed token intervals by all 2,944 output tokens after the first responses. This counts how often each token encountered that work. Across the 24 pairs, Guard’s weighted TPOT averaged **1.056 ms higher**. One-position rounds contributed 0.275 ms, rounds with fewer than 4,096 fresh prompt positions and some multi-position work contributed 0.721 ms, and larger prefills contributed 0.069 ms. Gaps and the client timing residual contributed −0.009 ms. The small-prefill contribution fell from 1.396 to 0.045 ms across the two series.

The pilot’s 69 extra tokens in large-prefill rounds exceeded every paired difference in the earlier series, which ranged from −66 to +63. To estimate the contribution of those extra tokens, multiply 69 by the average of the two interval lengths and divide by 2,944. This gives +11.47 ms per output token. The shorter intervals in Guard offset 1.84 ms at the average token count. The resulting +9.63 ms describes that replay. The contribution changed sign between the two earlier series.

[Token counts and elapsed times](rounds.csv) · [Reconstruct the breakdown](repeat.py)

[Matching individual decode intervals](decode/README.md) on the same replica, batch width, similar context and nearby restores left **0.390 ms of extra time** in 506 comparisons with no pending KV work or recorded Guard transfer. This is the median across 24 replay pairs. Reusing a single encoded poll for all four ranks saved only 5.59 µs per cycle in a fixed CPU test. The patch remains experimental.

### Integrity checks

All 13 clients completed the same trace with zero client errors. The [worker logs](activation.csv) show 4 preemptions. 85z recorded 3 on replica 1 at scheduler step 68. 86r recorded 1 on replica 1 at scheduler step 46. All preemptions count toward the measured time. Each Guard job passed the four-rank checks. We verified 40 geometry messages across the enabled replicas and zero in the controls. The offline owner reconstruction used 4 cached-page reoffers in 92r. Those extra offers were inferred after the run.

Across 8 matched comparisons, first-token agreement averaged 82.0% and full-output agreement averaged 12.6%. Across 6 Mooncake repeat comparisons on this deployment, the corresponding figures were 81.7% and 11.1%. These comparisons share controls and screen for gross discrepancies. They cannot establish bitwise KV correctness.

[Early agreement](hdr_trial-agreement.csv) · [Owner counts](hdr_trial-owners.csv) · [Late agreement](late_trial-agreement.csv) · [Owner counts](late_trial-owners.csv) · [Real agreement](real_trial-agreement.csv) · [Owner counts](real_trial-owners.csv)

## 3. Where does the first request wait?

![First scheduler start and Python handler timing for each replica in both traced pairs](dispatch.svg)

A **separate** deployment ran two pairs in opposite orders with the [same Python observer](observe.py) on each stack. We joined all 32 initial requests in each replay. The left panel measures the time from the first ingress event to the first scheduler entry. The right panel measures the first Python handler’s entry to token mode on that replica. These spans overlap. The first incoming request can differ from the first admitted one.

| Replay | Cold prefill/s | First step ms | Handler span ms | Handler CPU ms |
| --- | ---: | ---: | ---: | ---: |
| 72r Guard | 57,171 | 33.98 | 25.23 | 0.89 |
| 72z Mooncake | 57,171 | 17.56 | 9.27 | 0.87 |
| 73z Mooncake | 57,171 | 21.16 | 12.08 | 0.86 |
| 73r Guard | 57,171 | 46.52 | 37.66 | 1.09 |

The handler gap was 15.96 ms in the first block and 25.58 ms in the second. Those figures are close to the first-step gaps of 16.42 and 25.36 ms. The other 120 entries each spent less than 0.067 ms in this interval. Multiple requests asked vLLM for supported tasks, but there was only one executor call per replica in each initial burst. That work starts **after** the handler delay.

Dynamo imports an error translator on this path. The low thread CPU time is consistent with waiting, but the data do not identify the import, GIL, I/O or OS scheduling as the cause. The [proposed import test](lazy/README.md) isolates the interval, then moves the import to initialization on both stacks. Tracing can affect timing. A one-time startup saving cannot explain the steady decode effect.

[First-step components](dispatch.csv) · [Initial bursts](burst.csv) · [Handler and CPU intervals](handler.csv)

## Reproduce the comparisons

Run `python3 -B check.py` from this directory. The public check verifies the tables, pairing, geometry-message counts, per-owner totals, first-burst joins, and the wall-time decomposition. With Matplotlib installed, run `python3 -B plot.py`, `python3 -B transition.py`, `python3 -B cold.py` and `python3 -B memory.py`. Run `python3 -B why.py` for the client latency breakdown. Run `python3 -B repeat.py` for the 24 earlier pairs and pilot. The comparison uses the deidentified endpoint tables in the neighboring joint_queue and retest directories.

The isolated [early](fanout_probe/header.patch) and [late](late_probe/late.patch) patches apply in that order to the [serving implementation](https://github.com/Flasew/kvcr/commit/0a1b758c53e229790a94d10693718e5913b4d8be). The exported patches normalize blank context lines. We applied these copies and verified the patched file hashes against the benchmark sources. The [first real restore experiment](first_restore/README.md) is a separate opt-in patch. Source, job, request, placement and rank checks use the private archives, which contain request identifiers and host details.

During collection, local observers disconnected for 73r, 84r, 86r, 86z and 89r. We recovered the original workers and clients. We checked completed validations before teardown and resumed live monitoring during model startup. No completed client was retried. Run 89r began within its original launch window.
