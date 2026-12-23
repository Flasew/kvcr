# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Check confirmation through the public API on two progress loops."""

import ctypes
from types import SimpleNamespace

import msgspec
import pytest
from _kvcr_test_utils import (
    FakeBytesControl,
    FakeNixlAgent,
    _buffer_region,
    _mem_descriptor,
    _new_kvcr,
    _op_entries,
    _poll_until,
    _router_hint,
    _wait_until,
)

from kvcr.backends.remote_ops import _TargetMetadataAck
from kvcr.config import LocalDramOptions, RemoteFWDramOptions
from kvcr.types import CacheTier, QueryStatus

_PENDING = (QueryStatus.FETCHING, CacheTier.REMOTE_G2)
_REMOTE = (QueryStatus.FETCHABLE, CacheTier.REMOTE_G2)
_MISS = (QueryStatus.MISS, None)


def _read(target, keys):
    return target.query_ready(keys, "req"), target.query_ready_observations(keys, "req")


@pytest.fixture
def peers():
    left = FakeBytesControl("tcp://source:1", answers=False)
    right = FakeBytesControl("tcp://target:1", answers=False)
    pins = SimpleNamespace(request_pin=None, poll_pin_results=None, release_pin=None)
    front, pool = ctypes.create_string_buffer(16), ctypes.create_string_buffer(16)
    agent = FakeNixlAgent()
    source = _new_kvcr(
        agent,
        pins,
        left,
        name="source",
        framework_regions=[_buffer_region(front, 16)],
        local_dram=LocalDramOptions([("", ctypes.addressof(pool), 16)]),
    )
    agent.state = "DONE"
    op = source.deposit({b"a": [_mem_descriptor(0, end_point_name="source")]})
    assert _poll_until(source, bool) == [(op, _op_entries({b"a": True}))]
    target = _new_kvcr(
        FakeNixlAgent(),
        pins,
        right,
        remote_options=RemoteFWDramOptions(
            eager_ctrl_connect=False, opportunistic_query=True
        ),
    )
    target.submit_hint(_router_hint(left.endpoint, [97, 98]), "req")

    def confirm(keys):
        # Only forward control frames. The source caller never polls.
        def complete():
            for src, dst in ((left, right), (right, left)):
                frames = src.sent.copy()
                del src.sent[: len(frames)]
                dst.incoming.extend(raw for _, raw in frames)
            return _PENDING not in target.query_ready(keys, "req")

        _wait_until(complete, timeout=2)
        return _read(target, keys)

    yield source, target, confirm


def test_observations_respect_scope_order_and_copy_ownership(peers):
    source, target, confirm = peers
    keys = [b"a", b"outside", b"b", b"a"]
    assert target.query([b"b"], "req") == [_REMOTE]
    assert _read(target, keys) == (
        [_PENDING, _MISS, _PENDING, _PENDING],
        [None] * 4,
    )
    with source._core._state_lock:
        rows, proofs = confirm(keys)
        assert source._core._local_dram._pools.source_operations == 0
    assert rows == [_REMOTE, _MISS, _MISS, _REMOTE]
    assert proofs[1] is None and proofs[2]["status"] == "MISS"
    assert proofs[0] == proofs[3] and proofs[0]["residency_generation"] > 0
    proofs[0].clear()
    assert proofs[3]["status"] == "FETCHABLE"
    assert _read(target, [b"a"]) == ([_REMOTE], [proofs[3]])
    assert source.query_ready([b"a"], "local") == [
        (QueryStatus.HIT, CacheTier.LOCAL_G2)
    ]


def test_same_label_with_different_pool_size_is_a_miss(peers):
    _, target, confirm = peers
    target._core.pool_layouts = [("", 32)]
    assert confirm([b"a"])[0] == [_MISS]


@pytest.mark.parametrize("change", ["expired", "replacement", "membership", "discard"])
def test_obsolete_confirmation_cannot_authorize_another_read(peers, change):
    _, target, confirm = peers
    states, proofs = confirm([b"a"])
    assert states == [_REMOTE]
    proof = proofs[0]
    assert proof is not None
    expected = _PENDING
    if change == "expired":
        target._core._clock = lambda: proof["valid_until_monotonic"] + 0.01
    elif change == "replacement":
        backend = target._core._remote_fw_dram
        endpoint = proof["source_endpoint"]
        ack = _TargetMetadataAck(
            sender_control_endpoint=endpoint, sender_incarnation="new"
        )
        backend._control.incoming.append(msgspec.msgpack.encode(ack))
        _wait_until(lambda: backend._dangling_ops.sources.get(endpoint) == "new")
    elif change == "membership":
        target.submit_hint(_router_hint(proof["source_endpoint"], [98]), "req")
        expected = _MISS
    else:
        target.discard_hint("req")
        expected = _MISS
    assert _read(target, [b"a"]) == ([expected], [None])


def test_snapshot_matches_two_calls_without_rescanning_observations(peers, monkeypatch):
    source, target, confirm = peers
    keys = [b"a", b"outside", b"b", b"a"]
    assert target.query_ready_snapshot(keys, "req") == (
        [_PENDING, _MISS, _PENDING, _PENDING],
        [None] * 4,
    )
    expected = confirm(keys)

    def second_read(*args):
        pytest.fail("snapshot made a second observation pass")

    queries = target._core._remote_fw_dram._ready_queries
    monkeypatch.setattr(queries, "observations", second_read)
    rows, proofs = target.query_ready_snapshot(keys, "req")
    assert (rows, proofs) == expected
    proofs[0].clear()
    assert proofs[3]["status"] == "FETCHABLE"
    assert target.query_ready_snapshot(keys, "req") == expected
    assert source.query_ready_snapshot([b"a"], "local") == (
        [(QueryStatus.HIT, CacheTier.LOCAL_G2)],
        [None],
    )


def test_snapshot_preserves_the_matching_proof_across_discard(peers, monkeypatch):
    _, target, confirm = peers
    expected = confirm([b"a"])
    query = target._core.query_ready

    def discard_after_unlock(*args, **kwargs):
        rows = query(*args, **kwargs)
        target.discard_hint("req")
        return rows

    with monkeypatch.context() as patch:
        patch.setattr(target._core, "query_ready", discard_after_unlock)
        assert target.query_ready_snapshot([b"a"], "req") == expected
    assert _read(target, [b"a"]) == ([_MISS], [None])
