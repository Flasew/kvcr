<!-- SPDX-License-Identifier: Apache-2.0 -->

# Combine an owner transfer with earlier prefill restores

The two changes target different steps. The [owner experiment](../../first_restore/README.md) tested whether using the existing private exchange once helps later decode rounds. The [prefill experiment](../../short/README.md) gave certified restores more time before the scheduler observes a step finishing. We combined them in one [connector patch](combined.patch) with one opt-in flag.

1. When all scheduled requests are already decoding one position, select the first eligible step with one asynchronous restore of at least 32 pages. The scheduler makes a single decision for the replica. It sends the load to its owners for delivery and uses the existing TP4 exchange after the forward gate. Subsequent eligible decode steps return to the shared reader.
2. If any scheduled request advances more than one position and the entire batch has at most 2,048 positions, start each certified shared read before forward. This condition cannot fire on the owner step. Keep the original reservation checks and completion barrier.
3. Other certified reads stay on the sampling callback. Existing zero-position fallback transfers do not count as deliberate owner selections. No transfer is reissued.

Apply the patch to the R′ example and set `D35_COMBINED_EARLY=1` on the scheduler and all four ranks. Both separate experiment flags must remain off. The default is off. This experiment keeps the same bounded-wait scheduler, copy-only hints, ownership map, native copy batches, UCX RC transport and local memory placement. Both stacks ran under the [same host conditions](../../short/impl/README.md) as the short-prefill comparison.

The [source hashes](identity.json) identify the exact connector before and after applying the patch. The plan field pins the earlier R′ source configuration. The separate eight-client run plan has SHA-256 digest `13fcfc73eca68af751dbbc35703b9e8b8a7ff919e719597a93ff88675b190379`. The distributed patch trims whitespace from blank context lines. Applying it in a temporary copy reproduced the live source digest. [Owner tests](test_first.py) and [short-prefill tests](test_short.py) exercise the scheduler, serialization and mocked worker bridge using the pinned vLLM 0.35 dependencies. The live audit independently checks every phase, job, owner and rank.

[Joint comparison](../README.md) · [Host migration during each service window](migration.csv)
