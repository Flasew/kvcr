# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Direct request hints on two single-endpoint, sharded Guard instances.

Run as a separate process with ft_helpers/run.sh's loopback environment and
the vLLM 0.35 sources. The test uses Direct's manager and workers with vLLM's
request types and CPU stubs for CUDA and TP fanout. Query, transfer, eviction,
inventory and IPC use native KVCR and NIXL.
"""

import os
import sys
import tempfile
import threading
from contextlib import ExitStack
from types import SimpleNamespace as NS
from unittest.mock import patch

import msgspec
import nixl
import numpy as np
import zmq
from check_failover import (
    DIGEST,
    LAYOUT,
    PAGE,
    _hash,
    _key,
    _payload,
    _refs,
    _result,
    _write,
    client,
    services,
)
from check_invalidate import _invalidate
from check_router import _observe
from ft_helpers.fixtures import _wait_until

from kvcr.hints.results import HintStatus
from kvcr.runtime import progress
from kvcr.types import CacheTier, OpEntryStatus, QueryStatus


def _harness(stack, service, destination):
    # check_transport_stub supplies CPU tensors and the pinned vLLM classes.
    # Keep KVCR's native NIXL implementation loaded before installing stubs.
    import check_transport_stub as stub

    sys.modules["nixl"] = nixl
    assert progress.nixl_agent is nixl.nixl_agent
    from guard_direct import worker
    from guard_direct.manager import DirectGuardManager

    width = destination.guard_count
    stub.FakeFanout.barrier = threading.Barrier(
        width, action=stub.FakeFanout.exchange_all, timeout=15
    )
    stack.enter_context(patch.object(worker, "Fanout", stub.FakeFanout))
    stack.enter_context(
        patch.object(worker, "PackedLayout", lambda cfg, layout: layout)
    )
    # Keep the caller's UCX transport and suppress the production GPU attestation.
    stack.enter_context(
        patch.object(
            worker,
            "prepare_direct_transport",
            lambda *a, **kw: dict(effective=worker.direct_transport_environment()),
        )
    )
    stack.enter_context(patch.object(worker.DirectIOActor, "_proof", lambda self: None))
    workers, buffers = [], []
    for rank in range(width):
        config = NS(
            engine_id="request-fetch",
            parallel=NS(
                rank=rank, world_size=width, tp_size=width, data_parallel_index=0
            ),
            groups=[NS(group_id=0, tokens_per_block=64)],
            cache=NS(blocks_per_chunk=1, tokens_per_hash=64),
            enable_kv_cache_events=False,
            extra_config=dict(
                guard_socket_path=str(service.socket_path),
                compatibility_digest=DIGEST,
                direct_private_base=destination.private_base,
                control_ports=[destination.port],
                control_advertise_host=destination.host,
                direct_mla_single=True,
                router_hint_block_size=64,
                metadata_inventory_gate=True,
                direct_skip_ready=True,
            ),
        )
        pages = np.zeros((width, PAGE), dtype=np.uint8)
        layout = NS(
            labels=("p0",),
            page_bytes=PAGE,
            pool_layouts=LAYOUT,
            tp_size=width,
            caches=NS(tensors=[NS(tensor=NS(data=pages))]),
            device_index=rank,
            regions=[dict(label="p0", addr=pages.ctypes.data, size=PAGE, count=width)],
            wait_for_guard=lambda config: None,
            map_indices=lambda keys, slots: dict(zip(keys, slots, strict=True)),
        )
        instance = worker.DirectGuardWorker(config, layout)
        stack.callback(instance.shutdown)
        assert instance.actor.control.endpoint == destination.uri
        workers.append(instance)
        buffers.append(pages)
    manager = DirectGuardManager(workers[0].config)
    stack.callback(manager.shutdown)
    return manager, workers, buffers


def _begin(
    manager, name, keys, source=None, *, action="kv.fetch", hinted=None, **options
):
    from vllm.v1.kv_hints import KvHintAction, KvHintsEnvelope
    from vllm.v1.kv_offload.base import ReqContext

    hint = None
    if source is not None:
        allowed = keys if hinted is None else hinted
        payload = dict(
            source_control_endpoint=source,
            block_hashes=list(map(_hash, allowed)),
            **options,
        )
        hint = KvHintsEnvelope(
            "0.1", name, [KvHintAction("fetch", action, "1.0", payload)]
        )
    context = ReqContext(name, kv_hints=hint)
    for row, key in enumerate(keys, 1):
        context.set_offload_key_position(key, row * 64)
    manager.on_new_request(context)
    return context


def _load(manager, workers, buffers, keys, ctx, job_id):
    for pages in buffers:
        pages.fill(0)
    spec = manager.prepare_load(keys, ctx)
    results = _transfer(workers, spec, job_id)
    owners = [_hash(key) % len(workers) for key in keys]
    for rank, result in enumerate(results):
        assert result.success and result.transfer_size == owners.count(rank) * PAGE, (
            result
        )
    for pages in buffers:
        assert pages[: len(keys)].tobytes() == b"".join(map(_payload, keys))
    manager.complete_load(keys, ctx)
    _finish(manager, ctx)


def _lookup(manager, ctx, keys):
    from vllm.v1.kv_offload.base import LookupResult

    def resolved():
        nonlocal statuses
        statuses = [manager.lookup(key, ctx) for key in keys]
        manager.on_schedule_end(None)
        return LookupResult.RETRY not in statuses

    statuses = []
    _wait_until(resolved, timeout=15)
    return statuses


def _finish(manager, ctx):
    manager.on_request_finished(ctx)

    def done():
        manager.on_schedule_end(None)
        return not manager.has_pending_work()

    _wait_until(done, timeout=15)


def _transfer(workers, spec, job_id, *, store=False):
    slots = range(len(spec.keys))
    for instance in workers:
        if store:
            assert instance.submit_store(job_id, slots, spec)
        else:
            assert instance.submit_load(job_id, spec, slots)
    results = []
    for instance in workers:

        def done():
            result = instance.get_finished()
            if result:
                [entry] = result
                assert entry.job_id == job_id
                results.append(entry)
            return bool(result)

        _wait_until(done, timeout=20)
    return results


def _store(manager, workers, keys, job_id):
    from vllm.v1.kv_offload.base import StoreTrigger

    ctx = _begin(manager, f"store-{job_id}", keys)
    trigger = StoreTrigger.ON_COMPUTE
    store = manager.prepare_store(keys, ctx, trigger=trigger)
    assert store.keys_to_store == keys
    results = _transfer(workers, store.store_spec, job_id, store=True)
    manager.complete_store(
        keys, ctx, trigger=trigger, success=all(r.success for r in results)
    )
    _finish(manager, ctx)
    return results


def _exercise(source, primaries, manager, workers, buffers):
    from vllm.v1.kv_offload.base import LookupResult as L
    from vllm.v1.metrics.cache_hit_source import CacheHitSource

    width = len(workers)
    keys = [_key(rank, 1) for rank in reversed(range(width))]
    for key in keys:
        _write(primaries[_hash(key) % width], key)

    # A request with no hint cannot discover another instance's inventory.
    other = _begin(manager, "plain", keys)
    assert _lookup(manager, other, keys) == [L.MISS] * width
    _finish(manager, other)
    # With no READY probe capacity, only this owner's keys should miss.
    # The same external ID can immediately return with fresh authority.
    from kvcr.backends import ready_query

    with patch.object(ready_query, "MAX_REQUESTS", 0):
        capped = _begin(manager, "read", keys, source.uri)
        assert _lookup(manager, capped, keys) == [L.MISS] * width
        old_id = manager._requests[capped.req_id].hint_id
        _finish(manager, capped)
    ctx = _begin(manager, "read", keys, source.uri, no_retain=True)
    assert manager._requests[ctx.req_id].hint_id != old_id
    statuses = _lookup(manager, ctx, keys)
    assert statuses == [L.HIT] * width, statuses
    assert all(manager.get_load_source(k, ctx) == CacheHitSource.P2P for k in keys)
    assert not any(buf.any() for buf in buffers)
    # A concurrent request with less authority must not inherit the first
    # request's remote hit or erase the first request's authorization.
    limited = _begin(manager, "limited", keys, source.uri, hinted=keys[1:])
    assert _lookup(manager, limited, keys) == [L.MISS] + [L.HIT] * (width - 1)
    _finish(manager, limited)
    _load(manager, workers, buffers, keys, ctx, 1)
    for key in keys:
        native, _ = primaries[_hash(key) % width]
        assert native.query([key]) == [(QueryStatus.HIT, CacheTier.LOCAL_G2)]
    # no_retain applies to later destination deposits, even after the
    # request that supplied the advice has finished. No local hit may leak.
    dropped = _store(manager, workers, keys, 2)
    assert all(not r.success and r.transfer_size == 0 for r in dropped), dropped
    plain = _begin(manager, "check-dropped", keys)
    assert _lookup(manager, plain, keys) == [L.MISS] * width
    _finish(manager, plain)

    # A confirmed lookup alone must never remove the source. Deliver with
    # evict_on_fetch, wait for the remote release and clear no_retain.
    ctx = _begin(
        manager, "move", keys, source.uri, action="kv.evict_on_fetch", no_retain=False
    )
    assert _lookup(manager, ctx, keys) == [L.HIT] * width
    for key in keys:
        native, _ = primaries[_hash(key) % width]
        assert native.query([key]) == [(QueryStatus.HIT, CacheTier.LOCAL_G2)]
    _load(manager, workers, buffers, keys, ctx, 3)

    def evicted():
        return all(
            primaries[_hash(k) % width][0].query([k]) == [(QueryStatus.MISS, None)]
            for k in keys
        )

    _wait_until(evicted, timeout=10)
    retained = _store(manager, workers, keys, 4)
    assert all(r.success and r.transfer_size == PAGE for r in retained), retained
    plain = _begin(manager, "check-retained", keys)
    assert _lookup(manager, plain, keys) == [L.HIT] * width
    assert all(manager.get_load_source(k, plain) == CacheHitSource.HOST for k in keys)
    _finish(manager, plain)

    # Invalidate one source after its affirmative reply but before deliver.
    # One owner's failed read must invalidate the stripe on every worker.
    keys = [_key(rank, 2) for rank in range(width)]
    for primary, key in zip(primaries, keys, strict=True):
        _write(primary, key)
    ctx = _begin(manager, "gone", keys, source.uri)
    assert _lookup(manager, ctx, keys) == [L.HIT] * width
    cores = {rank: native._core for rank, (native, _) in enumerate(primaries)}
    with zmq.Context() as context, context.socket(zmq.PUSH) as sock:
        sock.linger = 0
        sock.sndtimeo = 5000
        sock.connect(source.uri)
        _invalidate(sock, cores, "remove-before-load", [keys[0]])
    assert primaries[0][0].query([keys[0]]) == [(QueryStatus.MISS, None)]
    results = _transfer(workers, manager.prepare_load(keys, ctx), 5)
    assert all(
        not r.success and r.failed_block_ids == tuple(range(width)) for r in results
    ), results
    manager.mark_load_failure(ctx.req_id)
    assert _lookup(manager, ctx, keys) == [L.MISS] * width
    manager.complete_load(keys, ctx)
    _finish(manager, ctx)

    # The next request sees the current owner state and can still fetch
    # the surviving key. Other ranks participate only in redistribution.
    ctx = _begin(manager, "retry", keys, source.uri)
    assert _lookup(manager, ctx, keys) == [L.MISS] + [L.HIT] * (width - 1)
    _load(manager, workers, buffers, keys[1:], ctx, 6)


def _independent(source, destination, primaries, manager, workers, buffers):
    """Mix moved, locally resident rows with rows fetched on demand."""
    from vllm.v1.kv_hints import KvHintAction, KvHintsEnvelope
    from vllm.v1.kv_offload.base import LookupResult as L
    from vllm.v1.metrics.cache_hit_source import CacheHitSource

    width = len(workers)
    keys = [_key(rank, 3) for rank in range(width)]
    for primary, key in zip(primaries, keys, strict=True):
        _write(primary, key)
    hashes = list(map(_hash, keys[::2]))
    message = KvHintsEnvelope(
        "0.1",
        "public",
        [
            # The malformed action must be isolated before owner partitioning.
            KvHintAction(
                "invalid",
                "kv.invalidate",
                "1.0",
                dict(block_hashes=[_hash(keys[1]), True]),
            ),
            KvHintAction(
                "mark", "kv.no_retain", "1.0", dict(block_hashes=hashes, no_retain=True)
            ),
            KvHintAction(
                "move",
                "kv.move",
                "1.0",
                dict(block_hashes=hashes, destination_control_endpoint=destination.uri),
            ),
        ],
    )
    with ExitStack() as stack:
        sent = [_observe(stack, native._core) for native, _ in primaries]
        received = [_observe(stack, w.actor.client._core) for w in workers]
        with zmq.Context() as context, context.socket(zmq.PUSH) as router:
            router.linger = 0
            router.sndtimeo = 5000
            router.connect(source.uri)
            router.send(msgspec.msgpack.encode(message))
            _wait_until(lambda: all(received[::2]), timeout=15)
        for rank in range(width):
            if rank % 2:
                assert not sent[rank] and not received[rank]
                continue
            assert [(r.action_id, r.status) for r in sent[rank]] == [
                ("mark", HintStatus.COMPLETED),
                ("move", HintStatus.ACCEPTED),
            ], sent[rank]
            [done] = received[rank]
            assert done.status == HintStatus.COMPLETED and not done.failures, done
            assert done.action_id == "move" and done.message_id == "public"

    for key, (native, _) in zip(keys[::2], primaries[::2], strict=True):
        # A source can withdraw from lookup while its last reader still
        # holds the row. Test retention only after physical retirement.
        def retired():
            native.poll_completed()
            with native._core._state_lock:
                record = native._core._block_record_map.get(key)
                return record is None or record.local_dram is None

        _wait_until(retired, timeout=10)
        assert native.query([key]) == [(QueryStatus.MISS, None)]
        op = native.deposit(_refs(native, key), expected_layout=["p0"])
        result = _result(native, op, key)
        assert result.status == OpEntryStatus.DROPPED, result

    # Only remote keys are hinted.
    ctx = _begin(manager, "mixed", keys, source.uri, hinted=keys[1::2])
    assert _lookup(manager, ctx, keys) == [L.HIT] * width
    for rank, key in enumerate(keys):
        expected = CacheHitSource.P2P if rank % 2 else CacheHitSource.HOST
        assert manager.get_load_source(key, ctx) == expected
    _load(manager, workers, buffers, keys, ctx, 7)


def _mixed_request(source, primaries, manager, workers, buffers):
    """A bad fetch cannot suppress its siblings. Do not replay mutations."""
    from vllm.v1.kv_hints import KvHintAction, KvHintsEnvelope
    from vllm.v1.kv_offload.base import LookupResult as L
    from vllm.v1.kv_offload.base import ReqContext

    keys = [_key(rank, 4) for rank in range(len(workers))]
    for primary, key in zip(primaries, keys, strict=True):
        _write(primary, key)
    # _exercise left generation 1 resident on all destination shards.
    victim, kept = _key(0, 1), _key(1, 1)
    hint = KvHintsEnvelope(
        "0.1",
        "combined",
        [
            KvHintAction(
                "bad",
                "kv.fetch",
                "1.0",
                dict(source_control_endpoint=source.uri, block_hashes=[True]),
            ),
            KvHintAction(
                "read",
                "kv.fetch",
                "1.0",
                dict(
                    source_control_endpoint=source.uri,
                    block_hashes=list(map(_hash, keys)),
                ),
            ),
            KvHintAction(
                "withdraw", "kv.invalidate", "1.0", dict(block_hashes=[_hash(victim)])
            ),
        ],
    )
    ctx = ReqContext("combined", kv_hints=hint)
    for row, key in enumerate(keys, 1):
        ctx.set_offload_key_position(key, row * 64)
    with ExitStack() as stack:
        reports = [_observe(stack, w.actor.client._core) for w in workers]
        manager.on_new_request(ctx)
        for _ in range(3):
            assert _lookup(manager, ctx, keys) == [L.HIT] * len(keys)
        _load(manager, workers, buffers, keys, ctx, 8)
        _wait_until(
            lambda: any(r.action_id == "withdraw" for r in reports[0]), timeout=10
        )
        plain = _begin(manager, "after-withdraw", [victim, kept])
        assert _lookup(manager, plain, [victim, kept]) == [L.MISS, L.HIT]
        _finish(manager, plain)
        withdrawals = [
            (rank, r.status)
            for rank, rows in enumerate(reports)
            for r in rows
            if r.action_id == "withdraw"
        ]
        assert withdrawals == [(0, HintStatus.COMPLETED)], reports


def _cancel_before_lookup(source, manager, workers, buffers):
    """Honor retention advice when a request never needs a load."""
    from vllm.v1.kv_offload.base import LookupResult as L

    keys = [_key(rank, 5) for rank in range(len(workers))]
    for pages in buffers:
        pages[:] = np.frombuffer(b"".join(map(_payload, keys)), dtype=np.uint8).reshape(
            pages.shape
        )
    for job_id, drop in ((9, True), (10, False)):
        ctx = _begin(manager, "cancelled", keys, source.uri, no_retain=drop)
        _finish(manager, ctx)
        results = _store(manager, workers, keys, job_id)
        assert all(r.success != drop for r in results), results
        plain = _begin(manager, f"after-{job_id}", keys)
        expected = L.MISS if drop else L.HIT
        assert _lookup(manager, plain, keys) == [expected] * len(keys)
        _finish(manager, plain)


def _run(width):
    with ExitStack() as stack:
        root = stack.enter_context(tempfile.TemporaryDirectory(prefix="kvreq-"))
        stack.enter_context(
            patch.dict(
                os.environ,
                {
                    "DIRECT_MLA_SINGLE": "1",
                    "DIRECT_MLA_FANOUT": "nccl",
                    "DIRECT_TP_SIZE": str(width),
                    "KVCR_DIRECT_META_DIR": root,
                },
            )
        )
        (src, source), (dst, destination) = stack.enter_context(services(width))
        primaries = [
            stack.enter_context(client(src, source, rank)) for rank in range(width)
        ]
        manager, workers, buffers = _harness(stack, dst, destination)
        _exercise(source, primaries, manager, workers, buffers)
        _independent(source, destination, primaries, manager, workers, buffers)
        _mixed_request(source, primaries, manager, workers, buffers)
        _cancel_before_lookup(source, manager, workers, buffers)
        print("DIRECT_REQUEST_FETCH_VERIFIED", width)


def test_request_fetch():
    _run(2)
    _run(4)


if __name__ == "__main__":
    test_request_fetch()
