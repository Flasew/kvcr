<!-- SPDX-License-Identifier: Apache-2.0 -->

# Earlier submission during a short prefill

A restore can be ready to submit while the engine is still executing a prefill. In the standard R′ stack the certified reader normally waits until sampling. This protects model inputs on decode steps, but it can leave only a few milliseconds to complete a substantial restore. Our [historical measurements](../README.md) motivated a narrower rule.

1. Keep Guard’s existing reservation and reader checks. In particular, the destination blocks must be unhashed, reserved for the incoming request and disjoint from the batch being executed. Synchronous and empty steps keep their original paths.
2. For an eligible batch, require at least one scheduled row with more than one position and at most **2,048 scheduled positions total**, including any decode work. The scheduler decides once for all four ranks. This threshold was chosen from the historical traces. It is experimental.
3. Submit the certified asynchronous restore before the model forward pass on this step. Record the phase as `short_prefill`. All other eligible batches keep their normal post-sampling timing. Single-position steps retain their input gate.
4. Keep the same control messages, physical pages, owner map, 32-page copy window, reader completion barrier and retention behavior. The change does not alter routing, worker selection, batch admission or hints.

The [patch](short.patch) targets `examples/guard_direct/gd35/connector.py` in the measured R′ build. Unset or zero leaves the option disabled. Set `D35_SHORT_PREFILL_OVERLAP=1` for the pinned GLM-5.3 aggregate TP4 configuration on the scheduler and workers. The [source hashes](identity.json) record the exact connector before and after applying the patch. Only whitespace on blank patch context lines differs from the live patch file.

The [CPU tests](test_short.py) exercise the vLLM 0.35 worker bridge, boundary conditions, serialization, four-rank dispatch, rejection of invalid certificates and preservation of the default path. They require the same vLLM source and test dependencies as `examples/guard_direct/check_single_fence.py`. Run them with the patched example directory on `PYTHONPATH`. The separate live audit joins each transfer to the scheduler output and validates the observed phase on all ranks.

[Comparison](../README.md) · [Applied placement experiment](../../placement/README.md)

## Host conditions for this comparison

Before starting the new pairs, we reloaded the second socket’s portion of the private checkpoint mirror on replica 0 while the two engines were stopped. We verified the file inventory, exclusive ownership, absence of active GPU clients and mappings, and took the mirror lock. We applied `POSIX_FADV_DONTNEED` to only those 24 local shards and read them again on the same NUMA node using six threads, verifying every shard against the original digest. This did not change the checkpoint, host settings or KV capacities.

[Restaging](reload.csv) took 40.25 s outside the timed clients. It verified 234,915,158,896 bytes. The number of free contiguous 512 MiB blocks rose from 16 to 95. Dividing their bytes by the node’s reported free bytes gives 5.54% before and 32.18% afterward. The file cache returned to within 1 GiB of its previous size. This addresses the [earlier fragmentation](../../placement/README.md) without changing the local pool mapping. We gave both Guard and Mooncake this same starting condition. Absolute scores cannot isolate the effect of the reload relative to older runs.

[Per-replica migration counts](migration.csv) are deltas between the last host sample before the first scheduler entry and the first sample after the last entry. The lead and lag columns bound the extra sampled time. These counters include all processes on the node.
