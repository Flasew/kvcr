<!-- SPDX-License-Identifier: Apache-2.0 -->

# One placement decision before the first Guard allocation

The [patch](pool.patch) changes only `examples/guard_direct/gd35/place.py`. Each replica reads both Normal zones from Linux buddy allocator counters once, before starting either Guard service. No extra work runs in the inference loop.

Each order-13 block holds 8,192 base pages of 64 KiB, or 512 MiB. For each socket we divide bytes in these blocks by all free bytes listed in the Normal zone. This measures the size distribution of free memory. It does not imply that any of Guard’s mappings will use huge pages.

- **Unset** keeps the original behavior.
- **`D35_POOL_MEMORY=0`** records both histograms and uses local memory for each pair of GPUs.
- **`D35_POOL_MEMORY=1`** binds the second Guard service’s memory to socket 0 only if socket 1 has less than 8% of free bytes in 512 MiB blocks, socket 0 has more than 18%, and socket 0 has more than 100 GiB free. Equality at any boundary keeps the local placement.

These are experimental thresholds chosen from earlier measurements on two hosts. The rule addresses fragmentation on socket 1 only. The 100 GiB check leaves room for four 8 GiB pools plus four 100 MiB journals. Binding applies to other allocations by that service too. The CPU masks, GPU and NIC bindings and rank ownership remain unchanged. With both pools on socket 0, stores by ranks 2 and 3 and their reads can cross the socket boundary. This can increase copy latency.

The live runs used the R′ build based on 7727d10. In an unmodified checkout of that base, run `python3 -B check.py --source /path/to/kvcr` here. The checker applies the patch in a temporary copy and verifies that it produces the exact source deployed. [File hashes](identity.json) include the original patch digest and the distributed patch digest, which differ only in blank context lines.

Run `python3 -B check.py` to recompute the decision from [each recorded histogram](allocation.csv) and check the observed rank placement. At startup the launcher faulted in 64 sampled pages per pool and inspected their resident NUMA node. This checks the sample, not every page in the pool.

[Results and copy timings](../README.md) · [Earlier host observations](../../migration/README.md)
