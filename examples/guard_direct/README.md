<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Sharded Direct Guard for GLM-5.3 on vLLM 0.35.0

One server process manages one local Guard per tensor-parallel worker. Each
existing vLLM GPU worker runs its own KVCR client with exclusive ownership of
one shard, one private control channel and its own NIXL registrations. No separate
service per GPU is needed. Each replicated MLA block has exactly one host
copy. No CPU primary is allocated.

This external plugin descends from the [Direct adapter](https://github.com/hxieustc/vllm/tree/239b61aae8ab62114a8543891c769ca6f0d664e0/vllm/distributed/kv_transfer/kv_connector/v1/kvcr/guard_direct).
This branch includes the four-Guard implementation with KVCR PRs 263 and 264
already ported. This prototype changes the KVCR service, transport and Direct
adapter. It uses vLLM 0.35.0 without an additional vLLM source patch.

## Placement and constraints

With `DIRECT_INSTANCE_HOST` set, the owner is the router's unsigned
64-bit hash modulo TP, excluding the cache group suffix. The legacy
per-rank port mode still uses the first hash byte modulo TP. Loads read one local Guard and distribute
the result directly into each peer's final GPU slot with NIXL. Rank-local
page indices may differ. All ranks join every exchange, including ranks
with zero local hits. A missing owner fails the logical load. Only one
complete local TP group is supported, with DP, PP, PCP and DCP equal to 1,
replicated packed MLA, 64-token blocks and one block per chunk.

Use `DIRECT_POOL_GIB` for the **total host KV budget** in whole GiB
(1 through 640). Each Guard gets an equal share rounded down to the
host page size. For TP4 a 640 GiB total yields 160 GiB per rank. For
TP8 it yields 80 GiB. Journals, mapping alignment, RAM used by vLLM,
and other service overhead require additional host memory. Capacity
cannot move between shards. Check each shard individually. A skewed
hash distribution can fill one early. Changing TP requires a fresh
service and empty pools.

## Launch

Use a trusted isolated development host with vLLM 0.35.0, NIXL 1.5.x,
the CUDA and UCX runtimes, msgspec 0.21 or later below 1, pyzmq 25 through
27, packaging, NumPy and libatomic. Verify sufficient free host RAM,
shared memory, locked memory, GPU capacity and peer access. Confirm the
rank-ordered NIC map using `nvidia-smi topo -m` and `ibdev2netdev`.
The example below assumes the measured GB200 mapping. Substitute the actual
NIC and port for each local GPU. Duplicate entries intentionally share a
NIC. The launcher never guesses the topology.

From the KVCR tree run the model-free smoke test before full serving.

```bash
export DIRECT_INSTANCE_HOST="${POD_IP:-127.0.0.1}"
export DIRECT_INSTANCE_PORT=17771 DIRECT_PRIVATE_BASE=27771
export DIRECT_TP_SIZE=4
export DIRECT_RANK_DEVICES=mlx5_0:1,mlx5_1:1,mlx5_2:1,mlx5_3:1
export VLLM_KV_CACHE_LAYOUT=BLHNC DIRECT_MLA_SINGLE=1 DIRECT_RANK_NICS=1
export DIRECT_MLA_FANOUT=nixl DIRECT_ASYNC_NIXL=1 DIRECT_SKIP_READY=1
export DIRECT_SAFE_STORE_SKIP=0 DIRECT_MLA_PREFETCH=0 DIRECT_BATCH_LOOKUP=1
export DIRECT_PEER_SGL=1 OPENBLAS_NUM_THREADS=1
unset DIRECT_POOL_GIB_PER_RANK
python3 -B examples/guard_direct/run.py --smoke
```

The smoke test uses a 4 GiB host budget. Require one `DIRECT_READY` and
`DIRECT_BYTES_VERIFIED` per GPU, duplicate suppression, missing-owner
failure on every rank and a final `DIRECT_SMOKE_PASS`. Check each
`DIRECT_READY` for zero primary bytes and the expected Python and libc
UCX device. Use the instance IP to serve matching remote peers.
Loopback is sufficient for the local smoke test. One public control
port defaults to 17771. Reserve a non-overlapping loopback range of TP
ports for each instance sharing a network namespace. The service
reserves the whole range before accepting any public traffic. For the four-concurrent-restore benchmark, retain the
exports above and run the following.

```bash
unset PYTHONUNBUFFERED
export DIRECT_BENCH_BURST=4 DIRECT_BENCH_BLOCKS=6248
python3 -B examples/guard_direct/run.py --bench > sharded.log 2>&1
```

The benchmark uses 32 GiB total across all shards. Four concurrent
1,562-block loads are independent of TP. Each restore wave moves
21,886,993,920 host bytes, plus one peer copy per other GPU. It verifies
all destination bytes after each wave. Exclude iteration 0 as warmup.
For the TP4 two-layout comparison see
`validation/parse_burst.py`. That parser expects filenames starting
with `single-` for public instance IPs and `legacy-` for per-rank ports. Per-rank sample sizes count locally owned blocks.
`DIRECT_SHARD_SOURCE_ROWS` and `DIRECT_SHARD_DEST_ROWS` describe
rank-dependent rotations.

To launch a separate local benchmark server using a trusted
[GLM-5.3-NVFP4 snapshot](https://huggingface.co/RadixArk/GLM-5.3-NVFP4/tree/6e389189d564d9d3e4ea7fa284fe91f136d8ae2a),
retain the rank map and set the aggregate host budget.

```bash
export DIRECT_POOL_GIB=640
bash examples/guard_direct/launch_packed.sh /path/to/GLM-5.3-NVFP4
```

This shell example retains the synthetic MTP acceptance setting of 3.61
tokens for benchmarking. It changes generated output. Its maximum of four
active sequences is a workload choice independent of TP. The external
Dynamo replay wrapper has separate event, routing and GPU-block settings.
Neither shell command starts a distributed replay.

## Using router hints

Run the two peers with matching TP width, model revision, packed cache
layout, hash function and hash seed. Set `PYTHONHASHSEED` consistently before
starting Python. Use the source instance's advertised control address and
the unsigned 64-bit hashes from its KV events. The source port is shared by
all owners. Never use a rank's private port.

| Action | Send to | Effect |
| --- | --- | --- |
| `kv.fetch` | Destination request | Read confirmed blocks on demand and retain the source. |
| `kv.evict_on_fetch` | Destination request | Remove eligible source blocks after successful whole-block transfer. Local hits leave the source untouched. |
| `kv.prefetch` | Source | Stage blocks at the destination independently of a request. |
| `kv.move` | Source | Stage at the destination and retire eligible source copies after success. |
| `kv.no_retain` | Instance that should change its admission policy | Set or clear persistent advice for subsequent optional deposits. |
| `kv.invalidate` | Instance holding the rows | Withdraw the specified blocks from use. |

For a request that should read from a peer, pass a vLLM 0.35 envelope
to the destination engine. The following example assumes an existing
`AsyncLLM` engine and a prefix shared with the source.

```python
from vllm.v1.kv_hints import KvHintAction, KvHintsEnvelope

hint = KvHintsEnvelope("0.1", request_id, [
    KvHintAction("load", "kv.fetch", "1.0", {
        "source_control_endpoint": source_uri,  # tcp://<source-ip>:17771
        "block_hashes": list(prefix_hashes),
    })
])
stream = engine.generate(prompt, sampling_params, request_id, kv_hints=hint)
```

The request path requires a frontend that passes `kv_hints` through to
vLLM. The stock OpenAI completion endpoint does not expose this argument.
The public control socket accepts independent actions. It has no request
context and cannot authorize a fetch. A fetch can also carry
`no_retain=True` or `False` to set or clear the destination's retention
advice on arrival. Omitting it leaves existing advice unchanged.

The vLLM request parameter `kv_transfer_params["kv_load_tiers"]` controls
which reads can satisfy a prefix. Direct classifies Guard DRAM as CPU,
with locality LOCAL or REMOTE. An empty matcher list disables all external
reads. A LOCAL-only matcher prevents peer probes. A REMOTE-only matcher
cannot count a locally resident row as a remote hit. A filtered-out row
can shorten the reusable prefix. These filters leave independent actions
and retention advice intact.

The Direct manager sends the envelope before the first lookup, even if
the request finishes before a scheduling step. Independent actions in
the envelope run only on the owners of their keys. A request can name one
remote source. The last valid fetch from that source replaces its hash
list. Every remote hit requires a live source observation for the owning
shard. If the probe queue is full the affected lookup batch misses.
Delivery transfers into the owner's GPU, followed by local NIXL fanout.
Failed loads enter vLLM's recompute path. A remote hit never establishes a
local Guard residency. The legacy per-rank port layout remains local-only
for request hints.

## Validate deployment and recovery

Use a fresh Linux environment with the pinned vLLM 0.35.0 source and NIXL.
Set `VLLM_SOURCE_ROOT` to the checkout containing the `vllm/` directory.
From the repository root run the following commands.

```bash
bash examples/guard_direct/validation/check.sh
KVCR_FT_PAGE=3503040 bash examples/guard_direct/validation/ft_helpers/run.sh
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
helpers=examples/guard_direct/validation/ft_helpers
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
