<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Direct Guard for GLM-5.3 on vLLM 0.35.0

This experimental connector moves KV pages between GPU memory and KVCR Guard
through NIXL. It allocates zero bytes for a vLLM CPU primary. Each of four TP
workers owns its own Guard and GPU registrations on one host.

The adapter ports the [Guard-direct connector](https://github.com/hxieustc/vllm/tree/239b61aae8ab62114a8543891c769ca6f0d664e0/vllm/distributed/kv_transfer/kv_connector/v1/kvcr/guard_direct)
to vLLM 0.35.0 and the GLM-5.3 TP4 layout. It uses this checkout's
[src/kvcr](../../src/kvcr) at the tested [KVCR base](https://github.com/ai-dynamo/kvcr/commit/0cc2cc94b987cadce6c65eb000b61f425ab1ee7a).
The launcher puts the checkout and the plugin on the child processes' Python
path. No vLLM source patch is required.

## Run on a dedicated development host

Use four idle GB200 GPUs, one local RDMA device per GPU and a trusted,
isolated network. The benchmark API listens on loopback. The worker
control sockets bind on all interfaces on ports 17771 through 17774.
The tested ARM64 environment used vLLM 0.35.0, NIXL 1.5.2, msgspec 0.23.0,
pyzmq 27.3.0, NumPy and libatomic. The wrapper accepts NIXL 1.5.x and uses
the source checkout directly. The base package metadata pins NIXL 1.5.0.

Verify that the four local devices match the mapping below with
`nvidia-smi topo -m` and `ibdev2netdev`. Check free space with
`df -h /dev/shm`. The model-free test uses 1 GiB of Guard per rank.
Full serving needs 400 GiB plus space for journals and framework overhead.
Replicated MLA data occupies four copies, giving about 100 GiB of distinct KV.
This example assumes TP4, 64-token blocks, one KV cache group and local
Guard ownership. It does not implement cross-host routing.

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

## How the fixes work

| Setting | Behavior |
| --- | --- |
| `DIRECT_SKIP_READY=1` | Before building GPU descriptors, drop store keys that are already READY on all four ranks. Preserve source order. Forward requests conservatively during outstanding writes and inventory refresh. |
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
metadata optimization. A subsequent read still requires the four-rank
quorum and the usual GPU completion checks.

## CPU checks

These standalone scripts use test doubles for GPU and NIXL operations.
They need Python, NumPy, msgspec, pyzmq, libatomic and loopback sockets.
The store and transport checks load vLLM 0.35.0 interfaces from the
installed package or from `VLLM_SOURCE_ROOT`, the directory containing
the `vllm/` package. Run each in its own Python process.

```bash
python3 examples/guard_direct/check_offline.py
python3 examples/guard_direct/check_store.py
python3 examples/guard_direct/check_transport_stub.py
VLLM_KV_CACHE_LAYOUT=BLHNC python3 examples/guard_direct/check_transport_stub.py
```
