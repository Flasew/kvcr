<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Direct Guard validation

Use a fresh Linux environment with pytest, NumPy, the vLLM 0.35.0 source and NIXL.
Set `VLLM_SOURCE_ROOT` to the checkout containing the `vllm/` directory.
From the repository root run the following commands.

```bash
bash tests/direct/check.sh
KVCR_FT_PAGE=3503040 bash tests/direct/ft_helpers/run.sh
```

The first suite uses simulated GPU transfers. The second uses real NIXL on
loopback. It also runs vLLM 0.35 scheduler request construction and prefix
lookup against the Direct manager with host buffers and a simulated local
exchange. It starts disposable workers and kills its own test child between
a physical write and journal publication. The published block must remain
readable and the unpublished block must miss. Use isolated test machines
for the separate cross-host tests. Run the following on both hosts from
the repository root with the same two peer addresses and the rank map
above. Leave the private ports free. The GPU test launches fresh services,
so unset any previous service configuration first.

```bash
unset DIRECT_GUARD_DIR DIRECT_INSTANCE_HOST DIRECT_PRIVATE_BASE
helpers=tests/direct/ft_helpers
# Run the first command on the source. After GPU_SOURCE_READY run the
# second command on the destination. Set SRC and DST to routable IPv4s.
python3 -Bu "$helpers/gpu_request.py" source "$SRC:21710" "$DST:21710" --tp 4
python3 -Bu "$helpers/gpu_request.py" target "$SRC:21710" "$DST:21710" --tp 4
```

Require `GPU_REQUEST_PASS` on both hosts and check each GPU's byte counts.
The test first fetches an entirely remote prefix. It then places half
the prefix locally, restores the mixed prefix, and checks source eviction.
No model or predictor is involved.

For host-buffer RDMA checks, use `UCX_TLS=rc,self,cuda_copy` and set
`UCX_NET_DEVICES` to a local RDMA device with connectivity to the peer.
Set `TMPDIR=/dev/shm` and `KVCR_FT_PAGE=3503040` for the GLM page size.
Use the same role and address arguments for each script in turn.

* `request_rdma.py` starts source first. Allow an extra test-only barrier
  on source port + TP + 1. This checks request fetch before and after a
  writer crash, including a missing uncommitted row.
* `rdma.py` starts target first. This checks independent prefetch and
  acknowledgment across promoted owners.

The external KVCR service must outlive the vLLM workers for recovery.
After worker loss, replacement workers receive the committed local inventory.
The restarted scheduler waits for an inventory from every rank and verifies
hits with the owners. The service does not restore in-flight requests or
provide replication across hosts. Keep both peers on the same protocol,
TP width and cache layout. Independent router hints use the standard
envelope. Native shard messages add the KVCRsh01 header. The public control
port is for use in a trusted network.


## Restore microbenchmark

Follow the [launcher setup](../../examples/guard_direct/README.md) on a disposable host.
The benchmark uses 32 GiB across all shards. These four concurrent loads
are independent of TP. They move 21,886,993,920 host bytes per wave in the
packed GLM example, plus one peer copy per other GPU. The harness checks
all destination bytes after each wave. Exclude iteration zero as warmup.

```bash
unset PYTHONUNBUFFERED
export DIRECT_BENCH_BURST=4 DIRECT_BENCH_BLOCKS=6248
python3 -B examples/guard_direct/run.py --bench > single-restore.log 2>&1
```

Use `tests/direct/parse_burst.py` for capture analysis. Name public endpoint
captures with a `single-` prefix and per-rank captures with `legacy-`.
