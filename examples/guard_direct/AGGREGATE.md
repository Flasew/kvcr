<!-- SPDX-License-Identifier: Apache-2.0 -->

# Two aggregate TP4 replicas with Direct Guard

This opt-in benchmark profile targets GLM-5.3 with packed MLA pages. Each
host runs a complete model on four GPUs. The original single-host launcher
and smoke test work without the environment variables below.

For the 8 GiB per-rank host profile and the controlled GLM-5.3 measurements,
see [shared reads and bounded batching](SHARED_READS.md). That profile
overrides the larger default pool in the launch example.

## What happens to a reusable prefix

1. The router selects a replica. A request-scoped `kv.fetch` identifies
   matching engine block hashes and the source replica. It authorizes an
   eventual demand read. The source keeps its copy.
2. At admission, the selected replica sends independent `kv.prefetch` actions
   to the four source ranks over nonblocking PUSH sockets. Matching ranks
   copy missing blocks to the destination Guard in host memory. A dropped
   send leaves the demand path intact.
3. The scheduler can use recent publications from every required owner and initiate an early
   local metadata query. A pending transfer or a partial publication is
   insufficient. A remote observation must match its rank and epoch.
   Withdrawal, a failed load or exceeding the 12,000-key inventory bound
   disables the fast path. Observations expire within five seconds.
4. The connector can flag a plausible read for vLLM's asynchronous queue
   even when compute is full. vLLM decides whether to admit it and assigns
   GPU blocks. Actual load completion and failure handling still apply.
5. The local transfer adapter pins one Guard mapping (100 GiB by default) per rank.
   It submits vLLM `swap_blocks_batch` operations on dedicated CUDA streams
   while retaining KVCR's claims until completion. An ambiguous launch or
   poll failure requires the stream to quiesce. Peer traffic uses NIXL
   over UCX RC, one NIC per rank. The default mode keeps one host copy per rank.

## Required environment

Use two dedicated GB200 hosts on an isolated trusted network. The listeners
do not authenticate peers. Each needs two NUMA nodes, ranks 0–1 on node 0
and 2–3 on node 1, matching mlx5_0 through mlx5_3 devices, free shared
memory for all four pools, permission to pin the pools and inspect placement,
and the CPU sets below. Verify these first. The placement checks reject
unexpected layouts.

The tested environment used vLLM 0.35.0 with the offloading and hint
interfaces, NIXL 1.5.2, msgspec 0.23.0, pyzmq 27.3.0 and a separate Dynamo
1.9.0 build with the `kvcr-peer-fetch` router plugin. This checkout provides
the KVCR core and example. The external Dynamo build, worker discovery,
model and replay client are separate prerequisites. A generic vLLM server
alone will receive no peer advice. This adapter depends on private APIs.

## Store one copy per replica

For certified replicated MLA only, enable the following on **both** workers
before invoking the supervisor. This example gives each TP4 replica 32 GiB
of host capacity and allows ordinary eviction.

```bash
export DIRECT_MLA_SINGLE=1 DIRECT_POOL_GIB_PER_RANK=8
export D35_FAST=0 D35_EARLY=0 D35_READY=0
```

These values override the corresponding defaults in the launch example.
Use the three fast options only with the 100 GiB per-rank profile and a
working set that fits. The worker reports the actual page geometry in
`DIRECT_POOLS`. Set the frontend's logical `pool_blocks` to four times
`minimum_blocks` for a single-copy replica, or to `minimum_blocks` for a
replicated one. This is nominal capacity. Check per-rank occupancy under
`vllm:kvcr_state` because the busiest owner can evict first.

The scheduler partitions queries and touches by the low two bits of the
first offload hash byte. It reconstructs request order and checks the
owner’s endpoint and epoch for each peer proof. Independent Prefetch
still sends control messages to four ranks because vLLM's router hashes
omit the owner byte. A rank can resolve only the keys it owns. Count
transferred pages separately from hint acknowledgments.

The owner reads a page using KVCR `deliver`. A local NCCL all-gather
distributes the bytes to all TP ranks. This extra GPU traffic and scratch
space are the cost of eliminating the other three host reads. The connector
submits all restores for a step, then waits for those exchanges before
model execution can start another collective. Stores stay asynchronous.
Every GPU participates even if it has no rows. Any owner miss invalidates
the load on all ranks. See [single-copy MLA](README.md#single-copy-mla-on-one-tp4-host)
for the scratch budget and the standalone hardware smoke test.

### Optional scheduling experiments for the 8 GiB profile

The following switches are independent and default to off. Set them on
both aggregate workers with the single-copy configuration above and
`D35_N196=prefetch`. Keep FAST, EARLY and READY off. These experiments
use vLLM 0.35.0 and the V2 GPU runner with multiprocessing.

* `D35_PROBE=1` asks the owners about published local pages when an
  unhinted request arrives. The scheduler collects available replies
  before the first lookup of the next pass. Only a positive local reply
  for the same request, key position, inventory epoch and deadline can
  supply a hit. A missed deadline, withdrawal or late reply takes the
  ordinary path. The query acquires no storage claim. Guard still checks
  the actual delivery. There are at most 16 outstanding probes of up to
  1,024 positions each. A probe can duplicate demand metadata work.
  Compare `queried`, `positive` and `used` in `early-local.jsonl`.
* `D35_OVERLAP=1` starts the native reads for an asynchronous batch
  after the previous store fences and before GLM-5.3 forward. Each
  destination must be an unhashed GPU reservation disjoint from all
  scheduled model pages. Only the host reads can overlap the model.
  A CUDA event recorded after forward releases the private TP exchange.
  The existing wait still protects the next model collective and the
  worker still reports failed restores to vLLM. Synchronous loads, mixed
  batches and steps without model work keep the standard path. Use only
  on the tested packed `fp8_ds_mla` layout without speculative decoding.
  The `DIRECT_JOB` timestamps `post_forward_record_ns` and
  `post_forward_ready_ns` are CPU observations of the gate.
  An exception between submission and the gate is fatal to the TP
  group. Cancellation is local to one rank and peers may time out.

Run the following on one idle four-GPU test host to check the event gate
and restored bytes. The synthetic page fixture exercises the worker
directly. The scheduler checks require a serving replay.

```bash
DIRECT_MLA_SINGLE=1 DIRECT_CHECK_OVERLAP=1 VLLM_KV_CACHE_LAYOUT=BLHNC \
    python3 examples/guard_direct/run.py --smoke
```

## Combine two short prefills on vLLM 0.35

Pass `--scheduler-cls gd35.join.JoinScheduler` to the aggregate worker
to try one extra scheduling rule. This uses the vLLM 0.35 scheduler
extension point and requires DP1 and PP1. Use it with the same
single-copy settings, `D35_PROBE=1` and `D35_OVERLAP=1`, on both replicas.
It requires no change to the router or its hints.

One request whose KV restore has completed may have only a short
suffix to compute. If another short suffix is waiting on a restore,
running both together can save a prefill launch. The scheduler asks
vLLM to defer multi-token prefills for one pass when exactly one
reserved request is ready, another is still waiting and both have
2–4,095 tokens left. A running decode must be eligible. A running
prefill chunk, a failed or deferred restore, a preempted holder or
a hold on the previous pass suppresses the rule. The native scheduler
still checks allocation, completion and recovery and keeps queue order.
The rule stays inactive during pauses and with speculative decoding,
encoder transfers or pipeline microbatch caps.

The hold can delay unrelated prefills, and the partner can arrive too
late to combine them. Compare time to first token with throughput.
Run `python3 examples/guard_direct/check_join.py` for the decision tests.

## Publish ephemeral host residency to the worker index

Set `DIRECT_WORKER_EVENTS=1` on both workers for the pinned Dynamo 1.9
aggregate peer plugin with host-aware scoring. Enable router KV events
and set the desired host-cache hit weight. Keep the default event topics.
Use this only with the supervisor's private pools, a single 64-token
group, no other host tier and no cache reattachment. Start a fresh
namespace for each new pair.

The GLM-5.3 pressure run used the following settings. The Bash variables
apply to the worker example below. Change its GPU cache limit to
10,737,418,240 bytes, its step budget to 16,384 tokens, and omit the
optional `--max-num-inflight-kv-loads` override for the FCFS comparison.

```bash
export DIRECT_MLA_SINGLE=1 DIRECT_POOL_GIB_PER_RANK=8 DIRECT_WORKER_EVENTS=1
export D35_FAST=0 D35_EARLY=0 D35_READY=0
```

On the frontend pass `--router-kv-events --router-host-cache-hit-weight 0.95`.
Under `worker_selection.aggregated` keep the `kvcr-peer-fetch` hints
and configure the following selector. Each worker has 9,952 nominal
blocks for a 3,452,528-byte page at this budget.

```yaml
type: dynamo-default-cost-fn
parameters:
  overlap_score_credit: 1.0
  overlap_score_credit_decay: 0.0
  host_cache_hit_weight: 0.95
  disk_cache_hit_weight: 0.25
  prefill_load_scale: 4.0
  decode_active_request_weight: 0.0
  shared_cache_multiplier: 0.0
  router_temperature: 0.0
```

For verification enable `aggregate_booking_trace` on the paired plugin.
Check the control address on each booking, `host_pinned_blocks` on
worker selections and the transfer counters.
The receiving replica logs the request and the independent sends in
`observer.jsonl`. Its remote-fetch counters show physical progress.
For successful direct loads, sum the bytes across all rank jobs, divide
by the actual page size and compare with external-hit tokens divided by
64. The expected ratio is one in single-copy mode and four in the
original mode. GPU exchange traffic is separate.

One store or withdrawal describes a single physical block. The connector
publishes it in the two representations required by the readers. The
peer plugin keeps the Guard pool bit on the hash, while the worker index
accepts the CPU event with framework ownership. The latter filters out
the KVCR-owned event and can report `unsupported_ownership` for it.
Neither representation creates another copy. Project only complete local
CPU events after vLLM metadata resolution. A clear, remote event or
unidentified store cannot manufacture a worker hit.

## Optional state-agent visibility

Use this alternative for separate cache-owner indexing. It is mutually
exclusive with `DIRECT_WORKER_EVENTS=1`. In this Dynamo revision the
state agent exposes the cache-owner endpoint separately. The aggregate
peer plugin requires a worker control endpoint, so a state-agent run
can score host hits while emitting **zero** peer hints. Inspect
`aggregate-kv-booking` for a non-null control address before comparing
hint performance.

The peer hint plugin and the Dynamo selector have separate views of KV.
To publish host state to the selector, run a Dynamo KV state agent for
the same namespace and discovery service (`python3 -m dynamo.kv_state_agent
--max-slots 2`). Enable router KV events and choose a host-cache hit
weight on the frontend. Configure one unique DP0 owner per worker in
`KVA_STATE_AGENT` using Dynamo's cache owner format. Choose one domain for both workers
and a distinct ID for each worker. The following example uses the format
`<32 hex>:<32 hex>/<16 hex>/<32 hex>` for `OWNER_ID`.

```bash
export KVA_STATE_AGENT="$(printf '{"raw_advertise_host":"%s","cache_owner_ids":{"0":"%s"}}' "$POD_IP" "$OWNER_ID")"
```

The supervisor sets the worker's event topic to the first 16 hex digits
of SHA-256 of the UTF-8 owner ID. Set the corresponding peer subscriber to
that topic. A real Guard READY event can precede vLLM’s attribution of the block to a request. The
connector recovers metadata using exact offload keys in live request
contexts. It drops unidentified placeholder stores and counts them as
`unresolved` in `DIRECT_EVENT_METADATA`. Removals still propagate. Audit
the agent’s owner health and the frontend’s `host_pinned_blocks` field
alongside actual external-hit tokens.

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
export D35_FAST="${D35_FAST:-1}" D35_EARLY="${D35_EARLY:-1}" D35_READY="${D35_READY:-1}"
export D35_PLACE=1 D35_LOCAL_BATCH=1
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
`aggregate_fetch: fetch`. ZMQ event ports are 29907 and 29908 with default topics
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
for test in offline store aggregate local_batch single_peer single_fence state_agent transport_stub; do
    python3 "examples/guard_direct/check_${test}.py" || exit 1
done
```
