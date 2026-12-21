# SPDX-License-Identifier: Apache-2.0
"""One unmodified router hint, two KVCR instances, native CPU NIXL over loopback.

Each instance owns a separate public socket, independent Guard leases, journals
and registered pools. Only KVCR control traffic goes through the public socket.
The assertions read back the transferred bytes through the destination API.
"""

from contextlib import ExitStack
from unittest.mock import patch

import msgspec
import zmq
from check_failover import (
    PAGE,
    _hash,
    _key,
    _payload,
    _refs,
    _result,
    _Worker,
    client,
    services,
)
from ft_helpers.fixtures import _wait_until
from guard_direct.placement import owner

from kvcr.hints.results import HintStatus
from kvcr.types import BlockKey, CacheTier, QueryStatus


def _router_send(source, destination, keys):
    """The router knows neither the TP width nor the individual owners."""
    message = {
        "protocol_version": "0.1",
        "message_id": "router-test",
        "actions": [
            {
                "action_id": "prefetch",
                "action_type": "kv.prefetch",
                "action_version": "1.0",
                "payload": {
                    "destination_control_endpoint": destination,
                    "block_hashes": [_hash(key) for key in keys],
                },
            },
        ],
    }
    with zmq.Context() as ctx, ctx.socket(zmq.PUSH) as sock:
        sock.linger = 2000
        sock.immediate = 1
        sock.sndtimeo = 5000
        sock.connect(source)
        sock.send(msgspec.msgpack.encode(message))


def _observe(stack, core):
    # Record native receipts too. Broadcasting the whole hint to every owner
    # can copy the right bytes yet produce spurious unresolved hashes.
    dispatcher = core._hints_dispatcher
    original = dispatcher.report
    results = []

    def report(result):
        results.append(result)
        original(result)

    stack.enter_context(patch.object(dispatcher, "report", report))
    return results


def _verify_receipts(sources, targets, rejected):
    try:
        _wait_until(lambda: all(sources) and all(targets), timeout=15)
    except AssertionError:
        raise AssertionError((sources, targets)) from None
    for receipts, status in [
        (sources, HintStatus.ACCEPTED),
        (targets, HintStatus.COMPLETED),
    ]:
        for rank, record in enumerate(receipts):
            assert len(record) == 1, (sources, targets)
            result = record[0]
            assert (result.action_id, result.action_type) == ("prefetch", "kv.prefetch")
            assert result.message_id == "router-test"
            failures = {
                _hash(k): reason
                for k, reason in rejected.items()
                if receipts is sources and _hash(k) % len(sources) == rank
            }
            assert result.status == status and (result.failures or {}) == failures, (
                result
            )


def _run(width, crash_rank=None, *, with_collision=False):
    ranks = range(width)
    with services(width) as ((src, a), (dst, b)), ExitStack() as stack:
        assert a.uri != b.uri
        sources, targets, readers, requested, omitted = [], [], [], {}, []
        rejected = {}
        for rank in ranks:
            target, buffer = stack.enter_context(client(dst, b, rank))
            assert target._core.framework_control.endpoint == b.uri
            readers.append((target, buffer))
            targets.append(_observe(stack, target._core))
            if rank == crash_rank:
                worker = _Worker(src, a, rank)
                stack.callback(worker.close)
                worker.wait_for("ready")
                worker.crash()
                guard = src._registry._guards[rank]
                _wait_until(lambda: guard._serving, timeout=30)
                assert guard._core.framework_control.endpoint == a.uri
                sources.append(_observe(stack, guard._core))
                key = _key(rank, 1)
                assert _hash(key) % width == rank and owner(key, width) == rank
                requested[key] = _payload(key)
                # Request the unpublished write alongside the committed one.
                partial = _key(rank, 2)
                omitted.append(partial)
                rejected[partial] = "not_found"
                continue
            source, stage = stack.enter_context(client(src, a, rank))
            assert source._core.framework_control.endpoint == a.uri
            sources.append(_observe(stack, source._core))
            for index in range(3):
                # Exercise full unsigned hash values, including values above
                # INT64_MAX. Keep the leading byte independent of the owner.
                raw = ((1 << 63) // width + index) * width + rank
                key = BlockKey(raw.to_bytes(32, "big") + bytes(4))
                assert owner(key, width) == rank
                stage.raw = raw.to_bytes(8, "big") * (PAGE // 8)
                op = source.deposit(_refs(source, key), expected_layout=["p0"])
                assert _result(source, op, key).success
                if index == 2:
                    omitted.append(key)
                else:
                    requested[key] = stage.raw
            if with_collision and rank == 0:
                # Both full keys map to the same router hash. Separating them
                # by their leading byte would let an ambiguous request succeed.
                rejected[key] = "ambiguous_hash"
                other = BlockKey(b"\x01" + key[1:])
                assert _hash(other) == _hash(key) and owner(other, width) == rank
                stage.raw = bytes([0xDA]) * PAGE
                op = source.deposit(_refs(source, other), expected_layout=["p0"])
                assert _result(source, op, other).success
                omitted.append(other)

        keys = [*requested, *omitted]
        miss = (QueryStatus.MISS, None)
        for target, _ in readers:
            assert target.query(keys) == [miss] * len(keys)
        _router_send(a.uri, b.uri, [*reversed(requested), *rejected])
        _verify_receipts(sources, targets, rejected)
        assert not src._router.dropped and not dst._router.dropped

        for rank, (target, buffer) in enumerate(readers):
            expected = [
                (QueryStatus.HIT, CacheTier.LOCAL_G2)
                if k in requested and _hash(k) % width == rank
                else miss
                for k in keys
            ]
            assert target.query(keys) == expected, (rank, expected, target.query(keys))
            for key, payload in requested.items():
                if _hash(key) % width == rank:
                    buffer.raw = bytes(PAGE)
                    op = target.deliver(_refs(target, key))
                    assert _result(target, op, key).success
                    assert buffer.raw == payload, (rank, key)
    print(
        f"ROUTER_PASS tp={width} promoted={crash_rank} hints=1 "
        f"rejected={list(rejected.values())} "
        f"blocks={len(requested)} verified_bytes={len(requested) * PAGE}"
    )


def test_router():
    _run(2)
    _run(3, with_collision=True)
    _run(4, crash_rank=1)


if __name__ == "__main__":
    test_router()
