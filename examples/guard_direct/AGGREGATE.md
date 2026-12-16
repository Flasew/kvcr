<!-- SPDX-License-Identifier: Apache-2.0 -->

# Two aggregate TP4 replicas with Direct Guard

This opt-in benchmark profile targets GLM-5.3 with packed MLA pages. Each
host runs a complete model on four GPUs. The original single-host launcher
and smoke test work without the environment variables below.

## What happens to a reusable prefix

1. The router selects a replica. A request-scoped `kv.fetch` identifies
   matching engine block hashes and the source replica. It authorizes an
   eventual demand read. The source keeps its copy.
2. At admission, the selected replica sends independent `kv.prefetch` actions
   to the four source ranks over nonblocking PUSH sockets. Matching ranks
   copy missing blocks to the destination Guard in host memory. A dropped
   send leaves the demand path intact.
3. The scheduler can use recent all-rank publications and initiate an early
   local metadata query. A pending transfer or a partial publication is
   insufficient. A remote observation must match its rank and epoch.
   Withdrawal, a failed load or exceeding the 12,000-key inventory bound
   disables the fast path. Observations expire within five seconds.
4. The connector can flag a plausible read for vLLM's asynchronous queue
   even when compute is full. vLLM decides whether to admit it and assigns
   GPU blocks. Actual load completion and failure handling still apply.
5. The local transfer adapter pins one 100 GiB Guard mapping per rank.
   It submits vLLM `swap_blocks_batch` operations on dedicated CUDA streams
   while retaining KVCR's claims until completion. An ambiguous launch or
   poll failure requires the stream to quiesce. Peer traffic uses NIXL
   over UCX RC, one NIC per rank. There is no GPU-to-GPU forwarding.

## Required environment

Use two dedicated GB200 hosts on an isolated trusted network. The listeners
do not authenticate peers. Each needs two NUMA nodes, ranks 0–1 on node 0
and 2–3 on node 1, matching mlx5_0 through mlx5_3 devices, more than 400 GiB
of free shared memory, permission to pin the pools and inspect placement,
and the CPU sets below. Verify these first. The placement checks reject
unexpected layouts. Each rank has a separate copy of the replicated KV.

The tested environment used vLLM 0.35.0 with the offloading and hint
interfaces, NIXL 1.5.2, msgspec 0.23.0, pyzmq 27.3.0 and a separate Dynamo
1.9.0 build with the `kvcr-peer-fetch` router plugin. This checkout provides
the KVCR core and example. The external Dynamo build, worker discovery,
model and replay client are separate prerequisites. A generic vLLM server
alone will receive no peer advice. This adapter depends on private APIs.

## Start each worker

Run from the repository root with a clean, committed checkout. Set
`POD_IP` to this worker's routable IPv4 address, `PEER_IP` to the other
worker's address, and `REPLICA` to 0 or 1. Set `MODEL` to the absolute
path of the pinned snapshot directory named
`6e389189d564d9d3e4ea7fa284fe91f136d8ae2a`. Configure the same isolated
Dynamo namespace and discovery service on both workers. Use identical
model settings on both. Run once per fresh directory. The source location
is checked before the private CUDA adapter can be installed.

```bash
set -eu
export D35_RECEIPTS="$(mktemp -d)"
mkdir "$D35_RECEIPTS/src"
git archive HEAD src/kvcr examples/guard_direct | tar -x -C "$D35_RECEIPTS/src"
export POD_IP="${POD_IP:?}"
export VLLM_USE_RUST_FRONTEND=0 VLLM_ENGINE_READY_TIMEOUT_S=5400
export D35_FAMILY=glm53 D35_ROLE=agg D35_N196=prefetch
export D35_HOST="${POD_IP:?}" D35_N196_PEER="${PEER_IP:?}" D35_REPLICA="${REPLICA:?}"
export D35_PORT=17771 DIRECT_RANK_NICS=1 DIRECT_SKIP_READY=1
export D35_FAST=1 D35_EARLY=1 D35_READY=1 D35_PLACE=1 D35_LOCAL_BATCH=1
export CUDA_VISIBLE_DEVICES=0,1,2,3 VLLM_KV_CACHE_LAYOUT=BLHNC
export VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES=1 PYTHONHASHSEED=0
export UCX_TLS=rc,cuda_copy UCX_RCACHE_MAX_UNRELEASED=1024
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 "$D35_RECEIPTS/src/examples/guard_direct/run.py" -- \
  python3 -m dynamo.vllm --disaggregation-mode agg --model "${MODEL:?}" \
  --tensor-parallel-size 4 --dtype bfloat16 --block-size 64 \
  --enable-prefix-caching --disable-hybrid-kv-cache-manager \
  --max-model-len 32768 --kv-cache-memory-bytes 5368709120 \
  --distributed-executor-backend mp --gpu-memory-utilization 0.90 \
  --kv-cache-dtype fp8_ds_mla --kv-cache-metrics \
  --max-num-batched-tokens 8192 --max-num-seqs 32 \
  --numa-bind --numa-bind-nodes 0 0 1 1 \
  --numa-bind-cpus 10-23 44-57 80-93 114-127 --max-num-inflight-kv-loads 8
```

Use the Dynamo frontend in KV mode with the default worker cost function.
Configure its aggregate `kvcr-peer-fetch` plugin for two workers named
`replica0` and `replica1`, each with its own host IP and base control port
17771, 64 tokens per block, minimum 1 and maximum 512 blocks, and
`aggregate_fetch: fetch`. ZMQ event ports are 29907 and 29908 with topics
`kvcr-replica0` and `kvcr-replica1`. The benchmark used a logical router
`pool_blocks` setting of 1024. This is separate from the physical pool size.

Check that all four ranks emit `DIRECT_READY`, transport shows RC, and
`DIRECT_LOCAL_BATCH` records both fill and deliver operations. Join
`observer.jsonl` by action tag to the per-rank dispatcher logs on both
hosts. A queued send alone gives no evidence of completion or reuse.
Check `fast-local.jsonl` for fallback. This path assumes copy-only hints
and a workload that fits in host memory. Do not use it to test destructive
actions. To run the simpler demand-only configuration, use
`D35_N196=fetch` and disable FAST, EARLY and READY together. This changes
the metadata path too, so it cannot isolate the effect of Prefetch.

## CPU checks

Run each script in a fresh interpreter with the repository's test dependencies.
Set `VLLM_SOURCE_ROOT` to the directory containing the pinned vLLM package.
These checks use stand-ins for hardware.

```bash
for test in offline store aggregate local_batch transport_stub; do
    python3 "examples/guard_direct/check_${test}.py" || exit 1
done
```
