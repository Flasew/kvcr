# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Model-free TP4 smoke, actual vLLM descriptors, NIXL, GPU and Guard."""

import hashlib
import json
import multiprocessing
import os
import sys
import time


def block_sizes():
    if os.environ.get("VLLM_KV_CACHE_LAYOUT") == "BLHNC":
        # GLM-5.3 with MTP, rounded up to a 656-byte FlashMLA stride.
        return [41984 * 79 + 8448 * 22 + 448]
    return [41984] * 78 + [8448] * 21


def exercise(rank, barrier, transfer, after_store=None):
    import torch

    torch.cuda.set_device(rank)
    from gd35.connector import KVCRDirectGuardConnector
    from gd35.protocol import DirectSpec
    from vllm.config.kv_transfer import KVTransferConfig
    from vllm.v1.kv_offload.base import (
        CanonicalKVCacheRef,
        CanonicalKVCaches,
        CanonicalKVCacheTensor,
        CanonicalPageMapping,
        CopyRun,
        GPULoadStoreSpec,
        LookupResult,
        ReqContext,
        ScheduleEndContext,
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
    from vllm.v1.kv_offload.factory import OffloadingSpecFactory
    from vllm.v1.kv_offload.pointer_utils import resolve_device_pointers

    cfg = KVTransferConfig(**transfer)
    if cfg.kv_connector != KVCRDirectGuardConnector.__name__:
        raise ValueError("Wrong connector")
    sizes = block_sizes()
    config = OffloadingConfig(
        groups=(OffloadingGroupConfig(64, tuple(map(str, range(len(sizes)))), 0),),
        worker_kv_bytes_per_block=sum(sizes),
        enable_kv_cache_events=False,
        extra_config=cfg.kv_connector_extra_config,
        engine_id="glm-direct-smoke",
        model=OffloadingModelConfig("glm-smoke", "fp8_ds_mla", 4096),
        cache=OffloadingCacheConfig(64, 1),
        parallel=OffloadingParallelConfig(rank, 4, 4, 4, 1, 1, 1, 0, 1, None, False),
        replicated_layout=True,
        canonical_layout=False,
    )
    spec = OffloadingSpecFactory.create_spec(config)
    if not spec.build_metric_definitions(spec.extra_config) or spec.replicated_layout:
        raise ValueError("Unexpected metric or replicated layout")
    device = torch.device(f"cuda:{rank}")
    layers = [torch.zeros([16, n], dtype=torch.int8, device=device) for n in sizes]
    torch.manual_seed(64000 + rank)
    for layer in layers:
        for row in [1, 3]:
            layer[row].random_(-128, 128)
    caches = CanonicalKVCaches(
        [CanonicalKVCacheTensor(layer, n) for layer, n in zip(layers, sizes)],
        [[CanonicalKVCacheRef(0, sizes[0])]]
        if len(sizes) == 1
        else [
            [
                CanonicalKVCacheRef(
                    i,
                    n,
                    CanonicalPageMapping(
                        n,
                        n,
                        (CopyRun(0, 0, n, 1, n, n),),
                        4,
                        rank,
                        True,
                    ),
                )
                for i, n in enumerate(sizes)
            ]
        ],
    )
    keys = tuple(
        make_offload_key(hashlib.sha256(bytes([i])).digest(), 0) for i in [1, 3]
    )

    def ptrs(rows):
        return resolve_device_pointers(GPULoadStoreSpec(rows, [len(rows)], [0]), caches)

    worker = spec.get_worker(caches)
    manager = spec.get_manager() if rank == 0 else None

    def expect_success(job_id):
        worker.wait({job_id})
        results = worker.get_finished()
        if len(results) != 1 or (
            results[0].job_id,
            results[0].success,
            results[0].transfer_size,
        ) != (job_id, True, len(keys) * sum(sizes)):
            raise RuntimeError(f"TP{rank} failed job {job_id}: {results}")

    def drain_scheduler():
        deadline = time.monotonic() + 30
        while manager.has_pending_work():
            manager.on_schedule_end(ScheduleEndContext([], []))
            if time.monotonic() > deadline:
                raise TimeoutError("Scheduler still awaiting metadata")
            time.sleep(0.001)

    try:
        put, get = ReqContext("store"), ReqContext("reload")
        store = DirectSpec(keys, put.req_id)
        if manager:
            manager.on_new_request(put)
            store = manager.prepare_store(
                keys, put, trigger=StoreTrigger.ON_COMPUTE
            ).store_spec
            # vLLM can retire a completed prompt before its last transfer acks.
            manager.on_request_finished(put)
            drain_scheduler()
        barrier.wait()
        if not worker.submit_store(1, ptrs([1, 3]), store):
            raise RuntimeError("Store refused")
        expect_success(1)
        if after_store is not None:
            after_store(rank, config.extra_config, keys)
        barrier.wait()
        load = DirectSpec(keys, get.req_id)
        if manager:
            manager.complete_store(
                keys, put, trigger=StoreTrigger.ON_COMPUTE, success=True
            )
            drain_scheduler()
            manager.on_new_request(get)
            if config.extra_config.get("direct_skip_ready", False):
                repeat = manager.prepare_store(
                    keys, get, trigger=StoreTrigger.ON_COMPUTE
                )
                if repeat.keys_to_store or repeat.store_spec.keys:
                    raise RuntimeError(
                        "Confirmed TP4 duplicate generated another store"
                    )
                print("DIRECT_SKIP_VERIFIED", len(keys), flush=True)
            if any(manager.lookup(key, get) == LookupResult.MISS for key in keys):
                raise RuntimeError("Completed store missing after scheduler went idle")
            deadline = time.monotonic() + 30
            while True:
                manager.on_schedule_end(ScheduleEndContext([], []))
                states = [manager.lookup(key, get) for key in keys]
                if all(state == LookupResult.HIT for state in states):
                    break
                if time.monotonic() > deadline:
                    raise RuntimeError(
                        f"No TP quorum: {states}, inventory={manager._local_ready}"
                    )
                time.sleep(0.001)
            load = manager.prepare_load(keys, get)
            print(
                "DIRECT_QUORUM",
                len(load.keys),
                "confirmed hits on all four ranks",
                flush=True,
            )
        barrier.wait()
        if not worker.submit_load(2, load, ptrs([2, 4])):
            raise RuntimeError("Load refused")
        expect_success(2)
        torch.cuda.synchronize()
        for i, layer in enumerate(layers):
            for src, dst in [(1, 2), (3, 4)]:
                if not torch.equal(layer[src], layer[dst]):
                    raise RuntimeError(
                        f"TP{rank} layer {i}, row {dst} failed byte check"
                    )
        print("DIRECT_BYTES_VERIFIED", rank, len(keys) * sum(sizes), flush=True)
        barrier.wait()
        if manager:
            manager.complete_load(keys, get)
            manager.on_request_finished(get)
    finally:
        if manager:
            manager.shutdown()
        worker.shutdown()


def main(*, after_store=None):
    assert sys.argv[1] == "--kv-transfer-config"
    cfg = json.loads(sys.argv[2])
    context = multiprocessing.get_context("spawn")
    barrier = context.Barrier(4, timeout=300)
    workers = [
        context.Process(target=exercise, args=(r, barrier, cfg, after_store))
        for r in range(4)
    ]
    for worker in workers:
        worker.start()
    try:
        while any(worker.is_alive() for worker in workers):
            if any(worker.exitcode not in (0, None) for worker in workers):
                raise RuntimeError("Direct GPU smoke failed")
            time.sleep(0.2)
        for worker in workers:
            worker.join()
            if worker.exitcode != 0:
                raise RuntimeError(f"GPU smoke worker exited {worker.exitcode}")
    finally:
        barrier.abort()
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
                worker.join(5)
    print("DIRECT_SMOKE_PASS", flush=True)


if __name__ == "__main__":
    main()
