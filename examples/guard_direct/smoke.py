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
    from gd35.ownership import low_owner, placement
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
    single = cfg.kv_connector_extra_config.get("direct_mla_single", False)
    bench = os.environ.get("DIRECT_BENCH") == "1"
    if (single or bench) and len(sizes) != 1:
        raise ValueError("Use VLLM_KV_CACHE_LAYOUT=BLHNC for packed MLA")
    count = 8 if single else 2
    if (
        single
        and not bench
        and int(os.getenv("D35_GATHER_PERCENT", "0")) in (40, 50, 60)
    ):
        count = 257
    if single and not bench and int(os.getenv("D35_DMA_WINDOW_PAGES", "0")):
        # Exercise both event slots, event reuse and a short final DMA batch.
        count = 2 * int(os.environ["D35_DMA_WINDOW_PAGES"]) + 5
    if bench:
        count = int(os.environ.get("DIRECT_BENCH_BLOCKS", "1562"))
        if not 512 <= count <= (8986 if single else 2452):
            raise ValueError("Benchmark exceeds the tested 8 GiB per-rank range")
    src_rows = list(range(1, count + 1))
    dst_rows = list(range(count + 1, count * 2 + 1))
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
    layers = [
        torch.zeros([max(16, 2 * count + 1), n], dtype=torch.int8, device=device)
        for n in sizes
    ]
    torch.manual_seed(64000 if single or bench else 64000 + rank)
    for layer in layers:
        for row in src_rows:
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

    owner = placement(config)

    def test_key(i):
        digest = hashlib.sha256(i.to_bytes(4, "big")).digest()
        if single and not bench:
            # Exercise every ordered reader/owner pair in the small test.
            if owner is low_owner:
                # Deliberately disagree with first-byte ownership.
                digest = bytes([(i + 1) % 4]) + digest[1:-1] + bytes([i % 4])
            else:
                digest = bytes([i % 4]) + digest[1:]
        return make_offload_key(digest, 0)

    keys = tuple(test_key(i) for i in range(count))
    stored = sum(owner(k) == rank for k in keys) if single else count

    def ptrs(rows):
        return resolve_device_pointers(GPULoadStoreSpec(rows, [len(rows)], [0]), caches)

    worker = spec.get_worker(caches)
    manager = spec.get_manager() if rank == 0 else None

    def expect_success(job_id, expected):
        worker.wait({job_id})
        results = worker.get_finished()
        if len(results) != 1 or (
            results[0].job_id,
            results[0].success,
            results[0].transfer_size,
        ) != (job_id, True, expected * sum(sizes)):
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
        torch.cuda.synchronize()
        barrier.wait()
        begin = time.monotonic_ns()
        if not worker.submit_store(1, ptrs(src_rows), store):
            raise RuntimeError("Store refused")
        expect_success(1, stored)
        if bench:
            sample(rank, "store", 0, stored, begin)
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
                "confirmed owners" if single else "confirmed hits on all four ranks",
                flush=True,
            )
        for iteration in range(11 if bench else 1):
            if bench:
                # A skipped or stale transfer must fail the byte check.
                layers[0][count + 1 :].zero_()
                torch.cuda.synchronize()
            barrier.wait()
            begin = time.monotonic_ns()
            worker.use_readers = os.getenv("D35_READERS") == "1"
            spec_target = GPULoadStoreSpec(dst_rows, [len(dst_rows)], [0])
            target = resolve_device_pointers(spec_target, caches)
            if worker.use_readers and os.getenv("D35_EARLY_READERS") == "1":
                # Exercise the worker-side event-free path behind a real
                # device sync. Scheduler history is tested separately.
                from types import SimpleNamespace

                torch.cuda.synchronize()
                worker.reader_meta = SimpleNamespace(
                    _gd35_reader_seq=(2, 1),
                    load_jobs={2: SimpleNamespace(dst_spec=spec_target)},
                )
            if not worker.submit_load(2 + iteration, load, target):
                raise RuntimeError("Load refused")
            worker.reader_meta = None
            expect_success(2 + iteration, stored)
            if bench:
                sample(rank, "load", iteration, stored, begin)
            torch.cuda.synchronize()
            for i, layer in enumerate(layers):
                if bench:
                    ok = torch.equal(layer[1 : count + 1], layer[count + 1 :])
                else:
                    ok = all(
                        torch.equal(layer[src], layer[dst])
                        for src, dst in zip(src_rows, dst_rows, strict=True)
                    )
                if not ok:
                    raise RuntimeError(
                        f"TP{rank} layer {i}, trial {iteration} failed byte check"
                    )
        if bench:
            # Keep the same store resident. Measure short prefixes separately
            # to expose fixed per-load overhead as well as sustained throughput.
            job_id = 13
            for n in (1, 16, 128, 512):
                piece = DirectSpec(keys[:n], get.req_id)
                owned = sum(owner(k) == rank for k in piece.keys) if single else n
                dst = layers[0][count + 1 : count + 1 + n]
                for iteration in range(11):
                    dst.zero_()
                    torch.cuda.synchronize()
                    barrier.wait()
                    begin = time.monotonic_ns()
                    worker.submit_load(job_id, piece, ptrs(dst_rows[:n]))
                    expect_success(job_id, owned)
                    sample(rank, f"load_{n}", iteration, owned, begin)
                    if not torch.equal(layers[0][1 : n + 1], dst):
                        raise RuntimeError(f"TP{rank} prefix of {n} rows failed")
                    job_id += 1
        if single and not bench:
            worker.use_readers = False
            if os.environ.get("DIRECT_CHECK_OVERLAP") == "1":
                from gd35.jobs import ForwardGate

                # In serving only reserved rows receive native writes. Run
                # independent GPU work against the other rows while the gate
                # is closed and verify both inputs and outputs byte-for-byte.
                layer = layers[0]
                expected = layer[1 : count + 1].clone()
                restored = layer[count + 1 : 2 * count + 1]
                restored.zero_()
                gate = worker.forward_gate = ForwardGate()
                if not worker.submit_load(9, load, ptrs(dst_rows)):
                    raise RuntimeError("Gated load refused")
                verify = layer[1 : count + 1].clone()
                barrier.wait()
                if worker.get_finished():
                    raise RuntimeError("Async restore acknowledged before forward")
                gate.record(torch.cuda.Event(), torch.cuda.current_stream(rank))
                worker.forward_gate = None
                worker.actor.wakeup.set()
                expect_success(9, stored)
                if not torch.equal(expected, verify) or not torch.equal(
                    expected, restored
                ):
                    raise RuntimeError("Gated transfer corrupted source or destination")
                print("DIRECT_GATE_VERIFIED", rank, expected.numel(), flush=True)
            # A store for just one key leaves three ranks with no work.
            # Their vLLM completion must still be emitted, with zero bytes.
            one = DirectSpec(keys[:1], put.req_id)
            worker.submit_store(3, ptrs(src_rows[:1]), one)
            expect_success(3, int(owner(keys[0]) == rank))
            # Four loads issued together, each with three empty ranks. Vary
            # destination slots by rank to catch a global page-ID assumption.
            worker.use_readers = os.getenv("D35_READERS") == "1"
            slots = {i: dst_rows[(i + rank + 1) % count] for i in range(4)}
            for i, slot in slots.items():
                sub = DirectSpec((keys[i],), get.req_id)
                if not worker.submit_load(4 + i, sub, ptrs([slot])):
                    raise RuntimeError("Concurrent load refused")
            worker.wait(set(range(4, 8)))
            results = {r.job_id: r for r in worker.get_finished()}
            for i, slot in slots.items():
                result = results[4 + i]
                if (
                    not result.success
                    or result.transfer_size != sum(sizes) * int(owner(keys[i]) == rank)
                    or not torch.equal(layers[0][src_rows[i]], layers[0][slot])
                ):
                    raise RuntimeError(f"Bad concurrent single-owner load {result}")
            # A post-query eviction on one owner must fail the load on every rank.
            missing = DirectSpec((test_key(count + 3),), get.req_id)
            worker.submit_load(8, missing, ptrs([dst_rows[0]]))
            worker.wait({8})
            [result] = worker.get_finished()
            if (
                result.success
                or result.failed_keys != missing.keys
                or result.failed_block_ids != (dst_rows[0],)
            ):
                raise RuntimeError(f"Missing owner did not fail closed {result}")
            print("DIRECT_MISSING_OWNER_VERIFIED", rank, flush=True)
            if os.getenv("D35_READER_GROUP") == "1":
                from types import SimpleNamespace

                # Test fused scatter and its per-job fallback using a
                # different destination permutation on every rank.
                for base, bad in ((10, False), (12, True)):
                    dst = dst_rows[rank:] + dst_rows[:rank]
                    cut = count // 2
                    slices = (slice(None, cut), slice(cut, None))
                    ids = (base, base + 1)
                    targets = {
                        job_id: SimpleNamespace(
                            dst_spec=GPULoadStoreSpec(dst[s], [len(dst[s])], [0])
                        )
                        for job_id, s in zip(ids, slices, strict=True)
                    }
                    layers[0][count + 1 :].zero_()
                    torch.cuda.synchronize()
                    worker.reader_meta = SimpleNamespace(
                        _gd35_reader_seq=(base, base - 1), load_jobs=targets
                    )
                    worker.reader_group = []
                    for job_id, s in zip(ids, slices, strict=True):
                        part = keys[s]
                        if bad and job_id == base + 1:
                            part = missing.keys + part[1:]
                        worker.submit_load(
                            job_id, DirectSpec(part, get.req_id), ptrs(dst[s])
                        )
                    worker.submit_reader_group(ids)
                    worker.reader_group = worker.reader_meta = None
                    worker.wait({base})
                    done = {r.job_id: r for r in worker.get_finished()}
                    if (
                        set(done) != set(ids)
                        or not done[base].success
                        or done[base + 1].success == bad
                    ):
                        raise RuntimeError("Incorrect grouped completion")
                    for i, row in enumerate(dst):
                        restored = layers[0][row]
                        if bad and i >= cut:
                            if torch.count_nonzero(restored).item():
                                raise RuntimeError("Partial grouped miss was copied")
                        elif not torch.equal(layers[0][src_rows[i]], restored):
                            raise RuntimeError("Incorrect grouped GPU payload")
                print(f"DIRECT_GROUP_VERIFIED {rank}", flush=True)
        print("DIRECT_BYTES_VERIFIED", rank, len(keys) * sum(sizes), flush=True)
        barrier.wait()
        if manager:
            manager.complete_load(keys, get)
            manager.on_request_finished(get)
    finally:
        if manager:
            manager.shutdown()
        worker.shutdown()


def sample(rank, kind, iteration, count, start_ns):
    end_ns = time.monotonic_ns()
    print(
        "DIRECT_SAMPLE",
        json.dumps(
            {
                "rank": rank,
                "kind": kind,
                "iteration": iteration,
                "blocks": count,
                "bytes": count * sum(block_sizes()),
                "start_ns": start_ns,
                "end_ns": end_ns,
            }
        ),
        flush=True,
    )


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
