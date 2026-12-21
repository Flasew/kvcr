# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Two-host, model-free request fetch through the actual GPU Direct workers.

Run on two disposable development hosts with the same TP and GLM page layout.
Set DIRECT_RANK_DEVICES in local GPU order. Run this file on the source as
    python3 -Bu gpu_request.py source SOURCE_IP:21710 TARGET_IP:21710 --tp 4
Then, after GPU_SOURCE_READY, repeat on the target with role 'target'.
Both processes must print GPU_REQUEST_PASS. Only the two advertised Guard
ports carry cross-host traffic. Each host starts its own ephemeral service.

Use vLLM 0.35.0. For a hardware-only compatibility check on a 0.34 image,
set VLLM_SOURCE_ROOT to the checkout containing vllm/ for the 0.35 Python
offloading protocol. That mixed-version test does not run an inference server.
"""

import argparse
import hashlib
import ipaddress
import json
import multiprocessing
import os
import signal
import sys
import tempfile
import time
from importlib.metadata import version
from pathlib import Path

CHECKS = Path(__file__).resolve().parents[1]
DIRECT = CHECKS.parents[1] / "examples"
SRC = CHECKS.parents[1] / "src"
sys.path[:0] = [str(DIRECT), str(SRC), str(CHECKS)]

import smoke  # noqa: E402
from guard_direct import run  # noqa: E402


def _protocol():
    # Select only the protocol package. Keep native modules and CUDA libraries
    # from the actual runtime image and record the path used by the test.
    import vllm.v1.kv_offload as protocol

    root = os.environ.get("VLLM_SOURCE_ROOT")
    if root:
        path = (Path(root) / "vllm/v1/kv_offload").resolve(strict=True)
        protocol.__path__.insert(0, str(path))
    elif version("vllm").split("+")[0] != "0.35.0":
        raise RuntimeError(
            "Install vLLM 0.35.0 or set VLLM_SOURCE_ROOT for the protocol"
        )

    from vllm.v1.kv_offload import base, config

    if root and any(Path(m.__file__).resolve().parent != path for m in (base, config)):
        raise RuntimeError("Unexpected offloading protocol source")
    print("GPU_PROTOCOL", version("vllm"), base.__file__, version("nixl"), flush=True)


def _finish(manager, ctx):
    manager.on_request_finished(ctx)
    deadline = time.monotonic() + 30
    while manager.has_pending_work():
        manager.on_schedule_end(None)
        if time.monotonic() > deadline:
            raise TimeoutError("Request metadata still pending")
        time.sleep(0.002)


def _lookup(
    manager, keys, req_id, endpoint=None, action="kv.fetch", *, advertised=None
):
    from guard_direct.worker import Keys
    from vllm.v1.kv_hints import KvHintAction, KvHintsEnvelope
    from vllm.v1.kv_offload.base import LookupResult, ReqContext

    envelope = None
    if endpoint:
        payload = dict(
            source_control_endpoint=endpoint,
            block_hashes=[Keys.encode_to_router(k) for k in (advertised or keys)],
        )
        envelope = KvHintsEnvelope(
            "0.1", req_id, [KvHintAction(req_id, action, "1.0", payload)]
        )
    ctx = ReqContext(req_id, kv_hints=envelope)
    for i, key in enumerate(keys, 1):
        ctx.set_offload_key_position(key, 64 * i)
    manager.on_new_request(ctx)
    deadline = time.monotonic() + 20
    while True:
        states = [manager.lookup(k, ctx) for k in keys]
        if LookupResult.RETRY not in states:
            return ctx, states
        manager.on_schedule_end(None)
        if time.monotonic() > deadline:
            raise TimeoutError(f"Lookup did not settle {req_id}: {states}")
        time.sleep(0.002)


def _local(manager, keys, req_id, hits):
    from vllm.v1.kv_offload.base import LookupResult as L

    ctx, states = _lookup(manager, keys, req_id)
    expected = [L.HIT] * hits + [L.MISS] * (len(keys) - hits)
    if states != expected:
        raise RuntimeError(f"{req_id}: local states {states}, expected {expected}")
    _finish(manager, ctx)


def _exercise(rank, role, source, transfer, barrier, pipes):
    import torch

    torch.cuda.set_device(rank)
    _protocol()
    from guard_direct.spec import KVCRDirectGuardSpec
    from vllm.v1.kv_offload.base import (
        CanonicalKVCacheRef,
        CanonicalKVCaches,
        CanonicalKVCacheTensor,
        GPULoadStoreSpec,
        LookupResult,
        ReqContext,
        StoreTrigger,
        make_offload_key,
    )
    from vllm.v1.kv_offload.config import (
        OffloadingCacheConfig,
        OffloadingConfig,
        OffloadingGroupConfig,
        OffloadingModelConfig,
        OffloadingParallelConfig,
    )
    from vllm.v1.kv_offload.pointer_utils import resolve_device_pointers
    from vllm.v1.metrics.cache_hit_source import CacheHitSource

    tp = run.tp_size()
    count = 2 * tp
    (page,) = smoke.block_sizes()
    config = OffloadingConfig(
        groups=(OffloadingGroupConfig(64, ("0",), 0),),
        worker_kv_bytes_per_block=page,
        enable_kv_cache_events=False,
        extra_config=transfer["kv_connector_extra_config"],
        engine_id="gpu-request",
        model=OffloadingModelConfig("glm-smoke", "fp8_ds_mla", 4096),
        cache=OffloadingCacheConfig(64, 1),
        parallel=OffloadingParallelConfig(rank, tp, tp, tp, 1, 1, 1, 0, 1, None, False),
        replicated_layout=True,
        canonical_layout=False,
    )
    spec = KVCRDirectGuardSpec(config)
    src, dst = smoke.page_maps(count, rank, tp)
    data = torch.zeros((2 * count + 1, page), dtype=torch.int8, device=f"cuda:{rank}")
    torch.manual_seed(64000)
    for row in src:
        data[row].random_(-128, 128)
    caches = CanonicalKVCaches(
        [CanonicalKVCacheTensor(data, page)], [[CanonicalKVCacheRef(0, page)]]
    )
    # Unique router hashes, including two different keys per TP owner.
    keys = tuple(
        make_offload_key(
            hashlib.sha256(i.to_bytes(4, "big")).digest()[:24] + i.to_bytes(8, "big"), 0
        )
        for i in range(count)
    )
    worker = spec.get_worker(caches)
    manager = spec.get_manager() if rank == 0 else None

    def transfer_job(job_id, selected, job_spec, *, store=False):
        # Distribute the actual scheduler spec locally, as the engine would.
        if rank == 0:
            for pipe in pipes:
                pipe.send(job_spec)
        else:
            job_spec = pipes.recv()
        if tuple(job_spec.keys) != selected:
            raise RuntimeError("Wrong transfer keys")
        rows = src if store else dst
        slots = [rows[keys.index(k)] for k in selected]
        ptrs = resolve_device_pointers(
            GPULoadStoreSpec(slots, [len(slots)], [0]), caches
        )
        fanout = worker.actor.fanout
        before = fanout.nbytes
        if store:
            ok = worker.submit_store(job_id, ptrs, job_spec)
        else:
            data[count + 1 :].zero_()
            torch.cuda.synchronize()
            ok = worker.submit_load(job_id, job_spec, ptrs)
        if not ok:
            raise RuntimeError(f"Job {job_id} refused")
        worker.wait({job_id})
        (result,) = worker.get_finished()
        size = (len(selected) // tp) * page
        if (
            not result.success
            or result.job_id != job_id
            or result.transfer_size != size
        ):
            raise RuntimeError(f"Job {job_id} failed on rank {rank}: {result}")
        if not store:
            torch.cuda.synchronize()
            if fanout.nbytes - before != (tp - 1) * size:
                raise RuntimeError("Incorrect NIXL peer byte count")
            for key, slot in zip(selected, slots, strict=True):
                if not torch.equal(data[src[keys.index(key)]], data[slot]):
                    raise RuntimeError(f"Corrupt page at rank {rank}, slot {slot}")
            print(
                f"GPU_VERIFIED job={job_id} rank={rank} owner_bytes={size} "
                f"peer_bytes={fanout.nbytes - before} checked={len(slots) * page}",
                flush=True,
            )
        barrier.wait()

    try:
        barrier.wait()
        if role == "source":
            store = None
            if manager:
                ctx = ReqContext("publish")
                manager.on_new_request(ctx)
                trigger = StoreTrigger.ON_COMPUTE
                store = manager.prepare_store(
                    list(keys), ctx, trigger=trigger
                ).store_spec
            transfer_job(1, keys, store, store=True)
            if manager:
                manager.complete_store(keys, ctx, trigger=trigger, success=True)
                _finish(manager, ctx)
                _local(manager, keys, "published", count)
                print(f"GPU_SOURCE_READY keys={count} bytes={count * page}", flush=True)
                # The target evicts the second half. Verify withdrawals on the
                # source and independently query the retained first half.
                deadline = time.monotonic() + 360
                while manager._local_ready.intersection(keys[tp:]):
                    manager.on_schedule_end(None)
                    if time.monotonic() > deadline:
                        raise TimeoutError("Timed out waiting for evict-on-fetch")
                    time.sleep(0.01)
                _local(manager, keys, "after-fetch", tp)
                print(f"GPU_SOURCE_CONFIRMED retained={tp} evicted={tp}", flush=True)
        else:
            if manager:
                _local(manager, keys, "initial", 0)
            for num, action in ((1, "kv.fetch"), (3, "kv.evict_on_fetch")):
                local = 0 if num == 1 else tp
                if local:
                    # Exercise local and remote reads within each owner's stripe.
                    first = keys[:local]
                    store = None
                    if manager:
                        ctx = ReqContext("local-store")
                        manager.on_new_request(ctx)
                        trigger = StoreTrigger.ON_COMPUTE
                        store = manager.prepare_store(
                            list(first), ctx, trigger=trigger
                        ).store_spec
                    transfer_job(2, first, store, store=True)
                    if manager:
                        manager.complete_store(
                            first, ctx, trigger=trigger, success=True
                        )
                        _finish(manager, ctx)
                        _local(manager, keys, "mixed-ready", local)
                job = None
                if manager:
                    ctx, states = _lookup(
                        manager,
                        keys,
                        f"read-{num}",
                        source,
                        action,
                        advertised=keys[local:],
                    )
                    expected = [CacheHitSource.HOST] * local + [CacheHitSource.P2P] * (
                        count - local
                    )
                    actual = [manager.get_load_source(k, ctx) for k in keys]
                    if any(s != LookupResult.HIT for s in states) or actual != expected:
                        raise RuntimeError(f"{action} missing remote READY: {states}")
                    job = manager.prepare_load(keys, ctx)
                transfer_job(num, keys, job)
                if manager:
                    manager.complete_load(keys, ctx)
                    _finish(manager, ctx)
                    _local(manager, keys, f"local-{num}", local)
                    print(
                        f"GPU_REMOTE_VERIFIED action={action} "
                        f"bytes={(count - local) * page} local_bytes={local * page}",
                        flush=True,
                    )
        barrier.wait()
    finally:
        if manager:
            manager.shutdown()
        worker.shutdown()


def _launch(role, source, root):
    tp = run.tp_size()
    devices = run.rank_devices(tp)
    budget = run.pool_budget(smoke=True)
    os.environ.update(
        PYTHONPATH=os.pathsep.join(
            [str(DIRECT), str(SRC), os.environ.get("PYTHONPATH", "")]
        ),
        DIRECT_RUN_DIR=str(root),
        KVCR_DIRECT_META_DIR=str(root / "rpc"),
        KVCR_NVTX_LEVEL="off",
        VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES="1",
        NIXL_UCX_SGL_ENABLE="1",
        UCX_NET_DEVICES=devices[0],
        UCX_TLS="rc,cuda_copy",
        UCX_MAX_RMA_RAILS="1",
        UCX_PROTO_ENABLE="y",
        UCX_MEMTYPE_CACHE="n",
        UCX_RNDV_THRESH="4096",
        UCX_ZCOPY_THRESH="4096",
        UCX_RNDV_SCHEME="get_zcopy",
        UCX_REG_NONBLOCK_MEM_TYPES="",
        KVCR_UCX_HOST_REGISTRATION="",
        UCX_REG_NONBLOCK_FALLBACK="n",
    )
    (root / "pools").mkdir()
    (root / "rpc").mkdir()
    sock = root / "guard.sock"
    digest = run.source_digest()
    transfer = run.config_for(sock, digest, budget)
    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(tp, timeout=420)
    channels = [ctx.Pipe(duplex=False) for _ in range(tp - 1)]
    workers = []
    guard = None
    try:
        for rank in range(tp):
            pipes = (
                channels[rank - 1][0] if rank else [sender for _, sender in channels]
            )
            proc = ctx.Process(
                target=_exercise, args=(rank, role, source, transfer, barrier, pipes)
            )
            proc.start()
            workers.append(proc)
        plans = [root / f"regions-{r}.json" for r in range(tp)]
        deadline = time.monotonic() + 660
        while any(p.is_alive() for p in workers):
            if any(p.exitcode not in (None, 0) for p in workers):
                raise RuntimeError("GPU request worker failed")
            if guard is None and all(p.exists() for p in plans):
                guard = run.start_guard(
                    root,
                    os.environ.copy(),
                    sock,
                    digest,
                    budget,
                    [json.loads(p.read_bytes()) for p in plans],
                )
            if guard is not None:
                if guard.poll() is not None:
                    raise RuntimeError(f"Service exited {guard.returncode}")
                if sock.is_socket() and not (root / "guard-ready").exists():
                    (root / "guard-ready").touch()
            if time.monotonic() > deadline:
                raise TimeoutError("GPU request test deadline")
            time.sleep(0.1)
        if guard is None or any(p.exitcode for p in workers):
            raise RuntimeError("GPU request test failed")
    finally:
        barrier.abort()
        for p in workers:
            if p.is_alive():
                p.terminate()
        for p in workers:
            p.join(5)
            if p.is_alive():
                p.kill()
                p.join()
        run.terminate(guard)
    print(f"GPU_REQUEST_PASS {role} tp={tp} digest={digest}", flush=True)


def _address(value):
    host, port = value.rsplit(":", 1)
    address = ipaddress.IPv4Address(host)
    if address.is_unspecified or address.is_multicast or not 0 < int(port) < 65536:
        raise ValueError("Expected concrete IPv4:port")
    return str(address), str(int(port))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("source", "target"))
    parser.add_argument("source", type=_address)
    parser.add_argument("target", type=_address)
    parser.add_argument("--tp", type=int, default=os.getenv("DIRECT_TP_SIZE", "4"))
    args = parser.parse_args()
    if not 2 <= args.tp <= 256 or args.source == args.target:
        parser.error("Specify TP >= 2 and distinct service addresses")
    host, port = args.source if args.role == "source" else args.target
    if (
        os.getenv("DIRECT_INSTANCE_HOST", host) != host
        or "DIRECT_GUARD_DIR" in os.environ
    ):
        parser.error("Use only a fresh local service on the assigned host")
    os.environ.update(
        DIRECT_INSTANCE_HOST=host,
        DIRECT_INSTANCE_PORT=port,
        DIRECT_TP_SIZE=str(args.tp),
        DIRECT_MLA_SINGLE="1",
        DIRECT_RANK_NICS="1",
        VLLM_KV_CACHE_LAYOUT="BLHNC",
        DIRECT_MLA_FANOUT="nixl",
        DIRECT_ASYNC_NIXL="1",
        DIRECT_SKIP_READY="1",
        DIRECT_SAFE_STORE_SKIP="0",
        DIRECT_MLA_PREFETCH="0",
        DIRECT_PEER_SGL="1",
    )

    def interrupt(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, interrupt)
    with tempfile.TemporaryDirectory(prefix="kvcr-gpu-", dir="/dev/shm") as directory:
        _launch(args.role, "tcp://" + ":".join(args.source), Path(directory))


if __name__ == "__main__":
    main()
