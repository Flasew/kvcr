<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Direct Guard for GLM-5.3 on vLLM 0.35.0

The optional [shared reader path](tpot_results/service/diagnostic/actor/resources/README.md)
avoids initializing a separate NCCL group for KV restores. The model's own
TP collectives are unchanged. See the [worker tests](check_readers_only.py).

The optional [metadata controls](METADATA.md) compress complete local
hits and skip quiet polls when all four ranks can defer the next check.

The [aggregate serving comparison](tpot_results/service/README.md)
measures the impact of the restore queue and shared store events on
throughput, time per output token and both first-token clocks.

See [restore queue controls](RESTORE.md) for optional native DMA and
local LRU settings and the four-host transfer tests.

The [shared store event study](tpot_results/shared/README.md) compares
Guard and native Mooncake on two host pairs, including the separate
effects on TPOT and throughput.

The [matched TPOT study](tpot_results/TPOT.md) covers 96 new aggregate
replays. It compares the input gate, finish-aware scheduling, Python
progress notifications and an optional NIXL wait. It includes paired plots,
anonymous run ledgers and the [reproduction script](tpot_results/check_tpot.py).

This experimental connector moves KV pages between GPU memory and KVCR Guard
through NIXL. It allocates zero bytes for a vLLM CPU primary. Each of four TP
workers owns its own Guard and GPU registrations on one host.

The adapter ports the [Guard-direct connector](https://github.com/hxieustc/vllm/tree/239b61aae8ab62114a8543891c769ca6f0d664e0/vllm/distributed/kv_transfer/kv_connector/v1/kvcr/guard_direct)
to vLLM 0.35.0 and the GLM-5.3 TP4 layout. The launcher puts this checkout's
[src/kvcr](../../src/kvcr) and the plugin on the child processes' Python path.
It starts `kvcr.service.server` and prints a digest of both Python source trees
in `DIRECT_VERSIONS.source_sha256`. Use a checkout with native independent
hints and the `query_ready` and `query_ready_observations` APIs. The original
[KVCR base](https://github.com/ai-dynamo/kvcr/commit/0cc2cc94b987cadce6c65eb000b61f425ab1ee7a)
predates this port.

## Run on a dedicated development host

Use four idle GB200 GPUs, one local RDMA device per GPU and a trusted,
isolated network. The benchmark API and worker control sockets listen on
loopback. Worker control ports run from 17771 through 17774 in TP rank order.
The original ARM64 environment used vLLM 0.35.0, NIXL 1.5.2, msgspec 0.23.0,
pyzmq 27.3.0, NumPy and libatomic. The wrapper requires `packaging` and
accepts `nixl>=1.5,<1.6`, `msgspec>=0.21,<1` and `pyzmq>=25,<28`.

Verify that the four local devices match the mapping below with
`nvidia-smi topo -m` and `ibdev2netdev`. Check free space with
`df -h /dev/shm`. The model-free test uses 1 GiB of Guard per rank.
Full serving needs 400 GiB plus space for journals and framework overhead.
By default, replicated MLA occupies four copies, giving about 100 GiB of
distinct KV. The optional single-copy mode below stores each key once.
This example assumes TP4, 64-token blocks, one KV cache group and local
Guard ownership. See [the aggregate profile](AGGREGATE.md) for an opt-in two-host setup.

From the repository root, verify byte equality on each GPU first.

```bash
VLLM_KV_CACHE_LAYOUT=BLHNC python3 examples/guard_direct/run.py --smoke
```

Expect `DIRECT_SKIP_VERIFIED 2`, four `DIRECT_BYTES_VERIFIED` records, and
`DIRECT_SMOKE_PASS`. The packed test checks 7,006,080 bytes per GPU across
two blocks, including padding. Unset the layout to exercise the original
layer-major test fixture instead.

Run the benchmark server with a trusted local copy of
[GLM-5.3-NVFP4](https://huggingface.co/RadixArk/GLM-5.3-NVFP4/tree/6e389189d564d9d3e4ea7fa284fe91f136d8ae2a).

```bash
bash examples/guard_direct/launch_packed.sh /path/to/GLM-5.3-NVFP4
```

**Benchmark only.** The script enables vLLM development mode and synthetic MTP
acceptance of 3.61 tokens. This changes generation behavior. Use the
lower-level wrapper for custom settings and avoid synthetic acceptance when
evaluating output quality.

## Single-copy MLA on one TP4 host

Set `DIRECT_MLA_SINGLE=1` to assign each offload key to one of the four
Guard pools. The default is 0. This requires vLLM to certify a replicated
MLA layout, four local TP ranks, one packed tensor and 64-token blocks.
Never use this for sharded KV. The adapter checks the layout and trusts
vLLM's replication flag. It does not compare GPU contents during serving.

```bash
export VLLM_KV_CACHE_LAYOUT=BLHNC
DIRECT_MLA_SINGLE=1 python3 examples/guard_direct/run.py --smoke
for mode in 0 1 1 0; do
  DIRECT_MLA_SINGLE=$mode python3 examples/guard_direct/run.py --bench
done
DIRECT_MLA_SINGLE=1 bash examples/guard_direct/launch_packed.sh /path/to/GLM-5.3-NVFP4
```

The owner is the low two bits of the first hash byte. Only that rank deposits,
publishes, withdraws, checks and reads this key. All four workers still take
part in the scheduler's completion protocol. On restore each owner reads its
rows from local Guard through its own NIC. A separate NCCL group distributes
the rows to the other three GPUs while the next Guard batch runs. Each batch
has up to 64 rows per owner. The communicator and 40 packed rows of scratch
(about 134 MiB per GPU here) are initialized at startup. Budget additional
memory for NCCL itself. The tested PyTorch build is 2.14.0+cu132.

On the aggregate 0.35 GLM-5.3 TP4 path, set `D35_READERS_ONLY=1` on
all four ranks to omit this private communicator. This setting requires
single-copy MLA, low-byte ownership, copy-only prefetch, local batch copies,
early shared readers with blocking native DMA and submission after sampling.
The input gate and completion checks still apply. Use the existing
[restore queue configuration](RESTORE.md). Keep TP batching and reader
grouping off. Leaving the variable unset retains the original Fanout path.

Owners still fetch the pages and hold the host claims. Each rank reads its
destination pages directly from the four mapped CPU pools. An ordinary
restore without an early-read certificate waits on the model-stream CUDA
event before copying and must finish before model execution resumes. The
ranks compare their transfer plans and complete the acknowledgment before
releasing claims. Startup rejects mixed reader modes. In a clean run directory
each enabled rank emits `DIRECT_READERS_ONLY 1 <rank> <pid> 0 END_READERS_ONLY`.

All ranks must submit loads in the same order. Before each exchange the
ranks compare the job ID, key counts, ordered key digest and row length.
Destination page IDs can differ across ranks. The worker holds each load
until Guard and the CUDA stream finish. An owner miss invalidates the whole
load on every rank so vLLM can recompute. A mismatched schedule or a broken
collective stops the worker.

Serving still reserves 100 GiB per rank by default. The four pools now hold
up to roughly 400 GiB of distinct KV, subject to skew and allocation
overhead. To reduce the reservation set `DIRECT_POOL_GIB_PER_RANK` to a
whole number of GiB from 1 through 160. Check the most loaded owner for
evictions before shrinking pools. The supervisor isolates the layout with a
separate compatibility digest. A `kv.no_retain` hint alone would leave peer
readers without a copy of their rows. This mode routes reads to the owner
and exchanges the restored rows explicitly.

The model-free smoke checks concurrent single-key loads with different
page IDs and an intentional missing key. Expect four
`DIRECT_MISSING_OWNER_VERIFIED` records and `DIRECT_SMOKE_PASS`. The benchmark
reserves 8 GiB per rank and generates identical synthetic GLM-shaped rows.
It deposits 1,562 rows, verifies the READY inventory and duplicate filter,
then restores 1,562, 1, 16, 128 and 512 rows. Each size has one initial
trial and ten repeats. Each GPU clears the destination before timing and
compares the restored bytes after timing.

For each `DIRECT_SAMPLE` kind and iteration, subtract the earliest
`start_ns` from the latest `end_ns` across the four ranks. Sum `bytes` for
the accepted Guard payload. This excludes GPU peer traffic, padding
between unequal NCCL batches and protocol overhead. The elapsed time
includes pointer construction, submission, transfers and completion.
The model is absent, so this test cannot establish serving latency.

Set `DIRECT_BENCH_BLOCKS` to vary the initial load from 512 through 2,452
rows in either mode. For a capacity check, single-copy mode also accepts up
to 8,986 rows (575,104 tokens). This needs about 59 GiB of GPU memory per rank
for the two test tensors. With the fixed test keys, the busiest owner gets
2,285 rows. The four-copy path can hold only 2,452 distinct rows at this budget.

```bash
VLLM_KV_CACHE_LAYOUT=BLHNC DIRECT_MLA_SINGLE=1 DIRECT_BENCH_BLOCKS=8986   python3 examples/guard_direct/run.py --bench
```

## How the fixes work

| Setting | Behavior |
| --- | --- |
| `DIRECT_SKIP_READY=1` | Before building GPU descriptors, drop store keys that are already READY on all required owners. Preserve source order. Forward requests conservatively during outstanding writes and inventory refresh. |
| `DIRECT_RANK_NICS=1` | Select `mlx5_0:1` through `mlx5_3:1` in TP rank order before starting each worker's NIXL agent. Keep one RMA rail per worker. |
| `VLLM_KV_CACHE_LAYOUT=BLHNC` | Pack all 101 MLA and indexer page references into a single 3,503,040-byte block for this model with MTP. |

The shell launcher sets all three. With the Python wrapper alone the two
connector switches default to 1 and vLLM chooses its layout unless specified.
For comparison, set either switch to 0 or use `LBHNC` before the Python
wrapper, passing the normal vLLM command after `--`. The wrapper supplies
`--kv-transfer-config`.

Check the four `DIRECT_READY` records for one pool per rank, zero primary
bytes, and the correct per-rank UCX device. The CPU Guard service retains
its default NIC. Monitor the scheduler counters
`vllm:kvcr_direct_store_offered_keys_total`,
`vllm:kvcr_direct_store_skipped_keys_total` and
`vllm:kvcr_direct_store_unsettled_keys_total`. A skipped deposit is a
metadata optimization. A subsequent read still requires owner confirmation
and the usual GPU completion checks.

## Source selection and hints

Each worker registers GPU memory for its own deposits and loads. It omits
framework pin callbacks, so remote reads can only use Guard blocks. The old
`guard_only_sources` and `guard_only_source_proof` flags are obsolete.
Verify `framework_pinning=false` and `primary_host_data_bytes=0` in each
`DIRECT_READY` record. `DIRECT_JOB` records include completion timestamps.

The wrapper sets `VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES=1`. Each rank removes
the vLLM group ID from the offload key and uses the low 64 bits of the
big-endian block hash. A router can send an independent `kv.prefetch` envelope
to each source rank's existing control socket with a matching destination
rank's endpoint. The source resolves the hashes and sends a plan to the
destination. Only a successful transfer makes the destination copy READY.
The standalone TP4 scheduler accepts local requests only. Distributed
request routing and per-rank endpoint selection require a separate router.

## CPU checks

These standalone scripts use test doubles for GPU and NIXL operations.
They need Python, NumPy, msgspec, pyzmq, libatomic and loopback sockets.
The store and transport checks load vLLM 0.35.0 interfaces from the
installed package or from `VLLM_SOURCE_ROOT`, the directory containing
the `vllm/` package. Run each in its own Python process.
The transport check sends a native MessagePack `kv.prefetch` on each
source socket and verifies the outgoing plan at a mock destination. Expect
four `DIRECT_PREFETCH_RESOLVED` records. The store/load byte comparison uses
the local Guard. These checks do not measure GPU throughput or cross-host
transfer completion.

```bash
python3 examples/guard_direct/check_offline.py
python3 examples/guard_direct/check_store.py
python3 examples/guard_direct/check_transport_stub.py
VLLM_KV_CACHE_LAYOUT=BLHNC python3 examples/guard_direct/check_transport_stub.py
DIRECT_MLA_SINGLE=1 VLLM_KV_CACHE_LAYOUT=BLHNC python3 examples/guard_direct/check_transport_stub.py
```
