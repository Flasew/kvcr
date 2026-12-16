# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Confirmed availability uses real core/progress with byte-address SDK fakes."""

import ctypes
import time
from types import SimpleNamespace

import msgspec
import pytest
from _kvcr_test_utils import (
    FakeBytesControl,
    FakeNixlAgent,
    FakePrimaryPinning,
    _mem_descriptor,
    _new_kvcr,
    _op_entries,
    _poll_until,
    _router_hint,
    _start_write_message,
    _wait_until,
)

from kvcr.backends.local_dram_pools import _LocalDramState
from kvcr.backends.remote_fw_dram import _RemoteFWDram
from kvcr.backends.remote_ops import (
    _CONTROL_DECODER,
    _TargetMetadataAck,
    _TargetPullOp,
    _TargetPullState,
    _WriteProbeAck,
    _WriteRefused,
)
from kvcr.config import LocalDramOptions, RemoteFWDramOptions
from kvcr.types import CacheTier, QueryStatus, RegionDescriptor


def _no_pinning():
    return SimpleNamespace(request_pin=None, poll_pin_results=None, release_pin=None)


def _source(*, framework_pinning=False):
    memory = ctypes.create_string_buffer(b"a" * 16 + b"b" * 16 + b"c" * 16, 48)
    agent, control = FakeNixlAgent(), FakeBytesControl("tcp://source:1")
    pinning = FakePrimaryPinning() if framework_pinning else _no_pinning()
    source = _new_kvcr(
        agent,
        pinning,
        control,
        name="source",
        framework_regions=[
            RegionDescriptor(addr=ctypes.addressof(memory), size=16, count=3)
        ],
        local_dram=LocalDramOptions([("", ctypes.addressof(memory), 48)]),
    )
    agent.state = "DONE"
    deposit = source.deposit({b"a": [_mem_descriptor(0, end_point_name="source")]})
    assert _poll_until(source, bool) == [(deposit, _op_entries({b"a": True}))]
    return source, agent, control, pinning, memory


def pair(*, framework_pinning=False):
    source, agent, source_control, pins, memory = _source(
        framework_pinning=framework_pinning
    )
    target_control = FakeBytesControl("tcp://target:1")
    target = _new_kvcr(
        FakeNixlAgent(),
        _no_pinning(),
        target_control,
        remote_options=RemoteFWDramOptions(
            eager_ctrl_connect=False, opportunistic_query=True
        ),
    )
    target.submit_hint(_router_hint(source_control.endpoint, [97, 98]), "req")
    return source, target, source_control, target_control, agent, pins, memory


def exchange(left, right):
    for origin, destination in ((left, right), (right, left)):
        sent = list(origin.sent)
        del origin.sent[: len(sent)]
        destination.incoming.extend(payload for _, payload in sent)


def confirmed(target, left, right, keys=(b"a", b"b"), timeout_ms=5000):
    until = time.monotonic() + 2
    while time.monotonic() < until:
        exchange(left, right)
        result = target.query_ready(keys, "req", timeout_ms=timeout_ms)
        if all(status is not QueryStatus.FETCHING for status, _ in result):
            return result
        time.sleep(0.001)
    raise AssertionError("READY observation never completed")


def test_hint_is_authorization_not_confirmed_availability():
    source, target, left, right, agent, pins, memory = pair()
    assert target.query([b"b"], "req") == [(QueryStatus.FETCHABLE, CacheTier.REMOTE_G2)]
    assert target.query_ready([b"b"], "req") == [
        (QueryStatus.FETCHING, CacheTier.REMOTE_G2)
    ]
    assert confirmed(target, left, right) == [
        (QueryStatus.FETCHABLE, CacheTier.REMOTE_G2),
        (QueryStatus.MISS, None),
    ]
    # The opt-in did not change advisory legacy queries, even after a READY miss.
    assert target.query([b"b"], "req") == [(QueryStatus.FETCHABLE, CacheTier.REMOTE_G2)]


def test_probe_does_not_need_source_caller_or_take_any_native_ownership():
    source, target, left, right, agent, pins, memory = pair()
    before = len(agent.xfers)
    with source._core._state_lock:
        assert confirmed(target, left, right)[0] == (
            QueryStatus.FETCHABLE,
            CacheTier.REMOTE_G2,
        )
        assert source._core._local_dram._pools.source_operations == 0
        assert pins.request_pin is None
        assert len(agent.xfers) == before
        assert not source._core._remote_fw_dram._dangling_ops.source_writes
        assert not source._core._remote_fw_dram._remote_agents_by_target
    observation = target.query_ready_observations([b"a"], "req")[0]
    assert observation["valid_until_monotonic"] <= time.monotonic() + 5
    assert (
        observation["source_incarnation"]
        == source._core._remote_fw_dram._dangling_ops.incarnation
    )
    assert observation["residency_generation"] is not None


def helper():
    clock = [100.0]
    messages = []
    control = SimpleNamespace(
        endpoint="tcp://target:1",
        send=lambda endpoint, raw: (
            messages.append((endpoint, msgspec.msgpack.decode(raw))) or True
        ),
    )
    core = SimpleNamespace(
        _clock=lambda: clock[0],
        pool_layouts=[("", 16)],
        _progress=SimpleNamespace(_signal_wake=lambda: None),
        config=SimpleNamespace(operation_timeout_ms=1000, enable_telemetry=False),
        framework_control=control,
        _request_pin_callback=None,
        _poll_pin_results_callback=None,
        _release_pin_callback=None,
        _cancel_pin_request_callback=None,
    )
    backend = _RemoteFWDram(core, RemoteFWDramOptions())
    backend._dangling_ops.sources["tcp://source:1"] = "inc"
    return (
        backend._ready_queries,
        backend,
        clock,
        messages,
        SimpleNamespace(_stop_requested=False),
    )


def receive(q, payload):
    try:
        message = _CONTROL_DECODER.decode(msgspec.msgpack.encode(payload))
    except msgspec.ValidationError:
        return
    q.receive(message)


def response(message, **changes):
    value = dict(
        type="ready_probe_reply",
        probe_id=message["probe_id"],
        request_generation=message["request_generation"],
        keys=list(message["keys"]),
        deadline=message["deadline"],
        sender_control_endpoint="tcp://source:1",
        sender_incarnation="inc",
        requested_epoch=message["source_progress_epoch"],
        requested_incarnation=message["source_incarnation"],
        sender_progress_epoch=0,
        state="ready",
        ready=[True] * len(message["keys"]),
        generations=[1] * len(message["keys"]),
        export_sequence=2,
    )
    value.update(changes)
    return value


def test_cache_uses_target_clock_five_seconds_and_reprobes_after_expiry():
    q, b, clock, messages, p = helper()
    q.query((b"a",), "r", "tcp://source:1", 5000)
    q.poll(p)
    receive(q, response(messages[-1][1]))
    q.poll(p)
    observation = q.observations((b"a",), "r")[0]
    assert observation["observed_at_monotonic"] == 100
    assert observation["valid_until_monotonic"] == 105
    clock[0] = 101
    assert q.query((b"a",), "r", "tcp://source:1", 5000) == [
        (QueryStatus.FETCHABLE, CacheTier.REMOTE_G2)
    ]
    assert q.observations((b"a",), "r")[0]["valid_until_monotonic"] == 105
    clock[0] = 105.01
    assert q.observations((b"a",), "r") == [None]
    assert q.query((b"a",), "r", "tcp://source:1", 5000) == [
        (QueryStatus.FETCHING, CacheTier.REMOTE_G2)
    ]


def test_known_new_source_incarnation_or_epoch_invalidates_cached_positive():
    for change in ("incarnation", "epoch"):
        q, b, clock, messages, p = helper()
        q.query((b"a",), "r", "tcp://source:1", 5000)
        q.poll(p)
        receive(q, response(messages[-1][1]))
        q.poll(p)
        if change == "incarnation":
            b._dangling_ops.sources["tcp://source:1"] = "replacement"
        else:
            q._remember_peer("tcp://source:1", "inc", 1)
        assert q.observations((b"a",), "r") == [None]
        assert q.query((b"a",), "r", "tcp://source:1", 5000) == [
            (QueryStatus.FETCHING, CacheTier.REMOTE_G2)
        ]


@pytest.mark.parametrize(
    "mutation",
    [
        {"sender_control_endpoint": "tcp://wrong:1"},
        {"sender_incarnation": "other"},
        {"request_generation": "other"},
        {"keys": [b"b"]},
        {"deadline": 999},
        {"ready": [1]},
        {"generations": [None]},
        {"export_sequence": -1},
        {"requested_epoch": True},
        {"sender_progress_epoch": True},
        {"ready": []},
        {"state": "unavailable", "ready": [True]},
    ],
)
def test_malformed_stale_or_wrong_source_reply_never_authorizes(mutation):
    q, b, clock, messages, p = helper()
    q.query((b"a",), "r", "tcp://source:1", 5000)
    q.poll(p)
    receive(q, response(messages[-1][1], **mutation))
    q.poll(p)
    assert q.query((b"a",), "r", "tcp://source:1", 5000) == [
        (QueryStatus.FETCHING, CacheTier.REMOTE_G2)
    ]


def test_deadline_is_from_first_admission_and_late_reply_cannot_revive():
    q, b, clock, messages, p = helper()
    q.query((b"a",), "r", "tcp://source:1", 100)
    q.poll(p)
    wire = messages[-1][1]
    clock[0] = 100.09
    q.query((b"a",), "r", "tcp://source:1", 5000)
    assert next(iter(q.active.values())).deadline == 100.1
    clock[0] = 100.11
    receive(q, response(wire))
    q.poll(p)
    assert q.query((b"a",), "r", "tcp://source:1", 5000) == [(QueryStatus.MISS, None)]


def test_busy_is_pending_and_stale_epoch_retries_without_deadline_refresh():
    q, b, clock, messages, p = helper()
    q.query((b"a",), "r", "tcp://source:1", 100)
    q.poll(p)
    wire = messages[-1][1]
    receive(q, response(wire, state="busy"))
    q.poll(p)
    assert q.observations((b"a",), "r") == [None]
    receive(q, response(wire, state="stale", sender_progress_epoch=1))
    q.poll(p)
    clock[0] = 100.02
    q.poll(p)
    assert messages[-1][1]["source_progress_epoch"] == 1
    assert messages[-1][1]["deadline"] == 100.1


def test_batches_concurrency_deadlines_and_no_reordered_keys():
    q, b, clock, messages, p = helper()
    keys = tuple(str(i).encode() for i in range(5000))
    q.query(keys, "r", "tcp://source:1", 100)
    q.poll(p)
    assert len(q.active) == 16 and len(messages) == 16
    assert all(len(m["keys"]) <= 256 for _, m in messages)
    wire = messages[0][1]
    receive(q, response(wire, keys=list(reversed(wire["keys"]))))
    q.poll(p)
    assert len(q.active) == 16
    clock[0] = 100.11
    for _ in range(3):
        q.poll(p)
    assert all(
        s == QueryStatus.MISS for s, _ in q.query(keys, "r", "tcp://source:1", 5000)
    )
    assert (
        len(messages) == 16
    )  # queued work expired without sending or refreshed deadlines


@pytest.mark.parametrize("bound", ["MAX_KEYS", "MAX_REQUESTS", "MAX_QUEUED"])
def test_explicit_bounds_and_shutdown(monkeypatch, bound):
    import kvcr.backends.ready_query as module

    q, b, clock, messages, p = helper()
    monkeypatch.setattr(module, bound, 1)
    q.query((b"a",), "r", "tcp://source:1", 5000)
    with pytest.raises(BufferError):
        q.query((b"b",), "other", "tcp://source:1", 5000)
    q.close()
    q.poll(p)
    assert not q.requests and not q.active and not q.queued and not q.incoming
    assert q.key_count == 0 and not messages


@pytest.mark.parametrize("case", ["retired", "incomplete", "layout", "not_ready"])
def test_source_snapshot_requires_complete_nonretired_exact_layout(case):
    source, agent, control, pins, memory = _source()
    pools = source._core._local_dram._pools
    entry = pools._source_state.index[b"a"]
    if case == "retired":
        entry.retire_on_release = True
    elif case == "incomplete":
        entry.refs = (None,)
    elif case == "layout":
        entry.key_layout = ("other",)
    else:
        entry.state = _LocalDramState.FILLING
    assert pools.probe_export_subset((b"a",), ("",))[0] == [False]
    assert pools.source_operations == 0


def test_framework_pinning_does_not_substitute_for_confirmed_guard_residency():
    source, target, left, right, agent, pins, memory = pair(framework_pinning=True)
    assert confirmed(target, left, right) == [(QueryStatus.MISS, None)] * 2
    assert not pins.searches and not pins.unpins


def test_duplicate_keys_retain_order_and_share_one_observation():
    source, target, left, right, agent, pins, memory = pair()
    assert confirmed(target, left, right, (b"b", b"a", b"a", b"c")) == [
        (QueryStatus.MISS, None),
        (QueryStatus.FETCHABLE, CacheTier.REMOTE_G2),
        (QueryStatus.FETCHABLE, CacheTier.REMOTE_G2),
        (QueryStatus.MISS, None),
    ]
    assert target._core._remote_fw_dram._ready_queries.key_count == 2


def test_global_budget_admits_multiple_full_size_requests_without_queue_failure():
    q, b, clock, messages, p = helper()
    keys = tuple(str(i).encode() for i in range(65536))
    for request_id in ("first", "second"):
        statuses = q.query(keys, request_id, "tcp://source:1", 5000)
        assert all(status == QueryStatus.FETCHING for status, _ in statuses)
    assert q.key_count == 131072
    q.poll(p)
    assert len(q.active) == 16 and len(messages) == 16


def test_ready_observation_budget_covers_maximum_five_group_model_context():
    from kvcr.backends.ready_query import MAX_REQUEST_KEYS

    max_tokens = 1_048_576
    required = sum(max_tokens // size for size in (64, 64, 256, 8, 4))
    assert required == 430_080
    assert MAX_REQUEST_KEYS >= required


def test_source_restart_requires_fresh_handshake_without_refreshing_deadline():
    q, b, clock, messages, p = helper()
    invalidated = []
    b._invalidate_control_peer = lambda endpoint: invalidated.append(endpoint)
    q.query((b"a",), "r", "tcp://source:1", 100)
    q.poll(p)
    old = messages[-1][1]
    receive(q, response(old, state="stale", sender_incarnation="replacement"))
    q.poll(p)
    assert not invalidated
    assert (
        b._dangling_ops.sources["tcp://source:1"] == "inc"
    )  # native state is untouched
    clock[0] = 100.02
    q.poll(p)
    assert messages[-1][1]["source_incarnation"] == "replacement"
    assert messages[-1][1]["deadline"] == 100.1
    # A late prior-generation response cannot revert the current handshake.
    receive(q, response(old))
    q.poll(p)
    assert q.peers["tcp://source:1"][0] == "replacement"
    assert q.observations((b"a",), "r") == [None]


def test_probe_peer_discovery_is_bounded_and_does_not_modify_native_peer_state():
    q, b, clock, messages, p = helper()
    b._dangling_ops.sources.clear()
    q.query((b"a",), "r", "tcp://source:1", 5000)
    q.poll(p)
    receive(q, response(messages[-1][1], state="stale"))
    q.poll(p)
    assert not b._dangling_ops.sources
    assert q.peers["tcp://source:1"][0] == "inc"
    q.discard("r")
    assert not q.peers


def test_malformed_oversize_control_fields_are_not_retained():
    q, b, clock, messages, p = helper()
    q.query((b"a",), "r", "tcp://source:1", 5000)
    q.poll(p)
    wire = response(messages[-1][1], request_generation="x" * 10000)
    receive(q, wire)
    assert not q.incoming


def test_frame_byte_bound_with_large_keys_and_receive_budget():
    q, b, clock, messages, p = helper()
    keys = tuple(i.to_bytes(4, "little") + b"x" * 4092 for i in range(256))
    q.query(keys, "r", "tcp://source:1", 5000)
    q.poll(p)
    assert len(messages) == 16
    assert all(sum(map(len, m["keys"])) <= 65536 for _, m in messages)


def test_real_source_busy_then_ready():
    source, target, left, right, agent, pins, memory = pair()
    local = source._core._local_dram
    with local._pools._source_state.lock:
        target.query_ready([b"a"], "req")
        until = time.monotonic() + 0.05
        while time.monotonic() < until:
            exchange(left, right)
            assert target.query_ready([b"a"], "req") == [
                (QueryStatus.FETCHING, CacheTier.REMOTE_G2)
            ]
            time.sleep(0.001)
    assert confirmed(target, left, right, (b"a",)) == [
        (QueryStatus.FETCHABLE, CacheTier.REMOTE_G2)
    ]


def test_exact_membership_and_discard_reject_old_reply():
    source, target, left, right, agent, pins, memory = pair()
    assert target.query_ready([b"unauthorized"], "req") == [(QueryStatus.MISS, None)]
    target.query_ready([b"a"], "req")
    until = time.monotonic() + 1
    while time.monotonic() < until:
        exchange(left, right)
        if target._core._remote_fw_dram._ready_queries.active:
            break
        time.sleep(0.001)
    target.discard_hint("req")
    exchange(left, right)
    assert target.query_ready([b"a"], "req") == [(QueryStatus.MISS, None)]
    assert target.query_ready_observations([b"a"], "req") == [None]


def test_probe_preserves_concurrent_native_reader_claim():
    source, target, left, right, agent, pins, memory = pair()
    agent.state = "PROC"
    before = len(agent.xfers)
    try:
        left.incoming.append(_start_write_message(12, b"a", target_agent="target"))
        _wait_until(lambda: len(agent.xfers) > before)
        readers = source._core._local_dram._pools.source_operations
        assert readers == 1
        assert confirmed(target, left, right, (b"a",)) == [
            (QueryStatus.FETCHABLE, CacheTier.REMOTE_G2)
        ]
        assert source._core._local_dram._pools.source_operations == readers
        assert len(agent.xfers) == before + 1
    finally:
        agent.state = "DONE"
        _wait_until(lambda: source._core._local_dram._pools.source_operations == 0)


def test_full_pool_byte_geometry_is_required_even_for_matching_key():
    source, target, left, right, agent, pins, memory = pair()
    target._core.pool_layouts = [("", 32)]
    assert confirmed(target, left, right, (b"a",)) == [(QueryStatus.MISS, None)]


def test_duplicate_reply_does_not_extend_observation_and_discard_clears_all_metadata():
    q, b, clock, messages, p = helper()
    q.query((b"a",), "r", "tcp://source:1", 5000)
    q.poll(p)
    wire = response(messages[-1][1])
    receive(q, wire)
    q.poll(p)
    clock[0] = 101
    receive(q, wire)
    q.poll(p)
    assert q.observations((b"a",), "r")[0]["valid_until_monotonic"] == 105
    q.discard("r")
    assert q.observations((b"a",), "r") == [None] and q.key_count == 0


@pytest.mark.parametrize("timeout", [0, -1, True, 5001, 1.5])
def test_invalid_timeout_does_not_admit_pending_work(timeout):
    source, target, left, right, agent, pins, memory = pair()
    with pytest.raises(ValueError):
        target.query_ready([b"a"], "req", timeout_ms=timeout)
    assert not target._core._remote_fw_dram._ready_queries.requests


def test_actual_local_fill_pending_converges_to_ready_without_any_hint():
    source, agent, control, pins, memory = _source()
    agent.state = "PROC"
    handle = source.deposit({b"b": [_mem_descriptor(1, end_point_name="source")]})
    try:
        assert source.query_ready([b"b"], "without-hint") == [
            (QueryStatus.FETCHING, CacheTier.LOCAL_G2)
        ]
    finally:
        agent.state = "DONE"
    assert _poll_until(source, bool)[0][0] == handle
    assert source.query_ready([b"b"], "without-hint") == [
        (QueryStatus.HIT, CacheTier.LOCAL_G2)
    ]
    source._core._block_record_map[b"b"].local_dram.pending_labels = {""}
    assert source.query_ready([b"b"], "without-hint") != [
        (QueryStatus.HIT, CacheTier.LOCAL_G2)
    ]


@pytest.mark.parametrize("old_location", ["queued", "active"])
def test_expired_old_probe_cannot_finish_renewed_key_observation(
    monkeypatch, old_location
):
    import kvcr.backends.ready_query as module

    q, b, clock, messages, p = helper()
    monkeypatch.setattr(module, "CONCURRENT", 0 if old_location == "queued" else 1)
    q.query((b"a",), "r", "tcp://source:1", 100)
    q.poll(p)
    generation = q.requests["r"].generation
    clock[0] = 100.2
    assert q.query((b"a",), "r", "tcp://source:1", 5000) == [(QueryStatus.MISS, None)]
    clock[0] = 105.21
    assert q.query((b"a",), "r", "tcp://source:1", 5000) == [
        (QueryStatus.FETCHING, CacheTier.REMOTE_G2)
    ]
    assert q.requests["r"].generation == generation
    new_deadline = q.requests["r"].observations[b"a"].deadline
    monkeypatch.setattr(module, "CONCURRENT", 1)
    q.poll(p)  # expires the OLD queued/active probe after the key was renewed
    assert q.requests["r"].observations[b"a"].ready is None
    assert q.requests["r"].observations[b"a"].deadline == new_deadline
    q.poll(p)
    receive(q, response(messages[-1][1]))
    q.poll(p)
    assert q.query((b"a",), "r", "tcp://source:1", 5000) == [
        (QueryStatus.FETCHABLE, CacheTier.REMOTE_G2)
    ]


def test_queue_bound_counts_actual_byte_limited_frames_before_admission(monkeypatch):
    import kvcr.backends.ready_query as module

    q, b, clock, messages, p = helper()
    monkeypatch.setattr(module, "MAX_QUEUED", 1)
    keys = tuple(i.to_bytes(4, "little") + b"x" * 4092 for i in range(17))
    with pytest.raises(BufferError):
        q.query(keys, "r", "tcp://source:1", 5000)
    assert not q.queued and q.key_count == 0
    assert "r" not in q.requests


def test_pending_invalidation_withdraws_publication_and_reopen_versions_it():
    source, target, left, right, agent, pins, memory = pair()
    initial = confirmed(target, left, right, (b"a",))
    before = target.query_ready_observations([b"a"], "req")[0]

    def reprobe():
        target.discard_hint("req")
        target.submit_hint(_router_hint(left.endpoint, [97]), "req")
        status = confirmed(target, left, right, (b"a",))
        return status, target.query_ready_observations([b"a"], "req")[0]

    with source._core._state_lock:
        invalidation = source._core._invalidation_handler
        assert invalidation.submit([b"a"]) == (b"a",)
        assert source.query_ready([b"a"], "local") == [(QueryStatus.MISS, None)]
        status, withdrawn = reprobe()
        assert status == [(QueryStatus.MISS, None)]
        assert withdrawn["export_sequence"] > before["export_sequence"]
        assert withdrawn["residency_generation"] is None
        invalidation.reopen([b"a"])
        status, after = reprobe()
        assert status == initial == [(QueryStatus.FETCHABLE, CacheTier.REMOTE_G2)]
        assert after["residency_generation"] > before["residency_generation"]
        assert after["export_sequence"] > withdrawn["export_sequence"]


@pytest.mark.parametrize("replacement", ["conflict", "membership"])
def test_hint_replacement_removes_authorization_and_cached_proof(replacement):
    source, target, left, right, agent, pins, memory = pair()
    assert confirmed(target, left, right, (b"a",)) == [
        (QueryStatus.FETCHABLE, CacheTier.REMOTE_G2)
    ]
    assert target.query_ready_observations([b"a"], "req")[0] is not None
    hint = (
        _router_hint("tcp://other:1", [97])
        if replacement == "conflict"
        else _router_hint(left.endpoint, [98])
    )
    target.submit_hint(hint, "req")
    assert target.query_ready([b"a"], "req") == [(QueryStatus.MISS, None)]
    assert target.query_ready_observations([b"a"], "req") == [None]


def test_probe_traffic_uses_no_native_payload_or_peer_ack():
    source, target, left, right, agent, pins, memory = pair()
    target.query_ready([b"a"], "req")
    _wait_until(lambda: bool(right.sent))
    for endpoint, raw in list(right.sent):
        wire = msgspec.msgpack.decode(raw)
        assert wire["type"] == "ready_probe"
        assert endpoint == left.endpoint
        assert not set(wire).intersection(
            ("target_regions", "target_agent_metadata", "op_handle")
        )
    assert confirmed(target, left, right, (b"a",)) == [
        (QueryStatus.FETCHABLE, CacheTier.REMOTE_G2)
    ]
    for kvcr in (source, target):
        remote = kvcr._core._remote_fw_dram
        assert not remote._metadata_acked_sources
        assert not remote._source_answered_at
        assert not remote._dangling_ops.sources
        assert not remote._remote_agents_by_target


def test_stalled_source_requires_new_epoch_and_drained_native_writes():
    q, b, clock, messages, progress = helper()
    b._framework_pinning = False
    b._dangling_ops.source_writes["writing"] = SimpleNamespace(submitted=True)
    b._kvcr._local_dram = SimpleNamespace(
        _pools=SimpleNamespace(probe_export_subset=lambda *args: ([True], [1], 1))
    )
    probe = dict(
        type="ready_probe",
        probe_id="probe",
        request_generation="request",
        sender_control_endpoint="tcp://peer:1",
        sender_incarnation="peer",
        keys=[b"a"],
        deadline=9876.5,  # Opaque peer time.
        remaining_timeout_ms=4000,
        source_incarnation=b._dangling_ops.incarnation,
        source_progress_epoch=0,
        pool_layouts=b._kvcr.pool_layouts,
    )
    q.poll(progress)
    clock[0] += 1.1
    receive(q, probe)
    q.poll(progress)
    assert messages[-1][1]["state"] == "stale"
    assert messages[-1][1]["sender_progress_epoch"] == 1
    probe["source_progress_epoch"] = 1
    receive(q, probe)
    q.poll(progress)
    assert messages[-1][1]["state"] == "unavailable"
    b._dangling_ops.source_writes.clear()
    receive(q, probe)
    q.poll(progress)
    assert messages[-1][1]["state"] == "ready"


def test_late_ready_cannot_undo_newer_epoch_learned_from_another_probe():
    q, backend, clock, messages, progress = helper()
    endpoint = "tcp://source:1"
    for key in (b"a", b"b"):
        q.query([key], "req", endpoint, 5000)
    q.poll(progress)
    first, second = (message for _, message in messages)
    receive(q, response(second, state="stale", sender_progress_epoch=2))
    receive(q, response(first))
    receive(q, response(first, state="stale", sender_progress_epoch=1))
    q.poll(progress)
    assert q.observations([b"a"], "req") == [None]
    assert q._peer(endpoint) == ("inc", 2)
    clock[0] += 0.02
    q.poll(progress)
    assert messages[-1][1]["source_progress_epoch"] == 2
    assert messages[-1][1]["deadline"] == first["deadline"]


@pytest.mark.parametrize("keys", [[b""], ["not bytes"], [b"x" * 4097], [b"x"] * 65537])
def test_invalid_key_batches_do_not_reach_progress(keys):
    source, target, left, right, agent, pins, memory = pair()
    with pytest.raises(ValueError, match="byte-key"):
        target.query_ready(keys, "req")
    assert not right.sent
    assert not target._core._remote_fw_dram._ready_queries.requests


def native_pull(backend, progress, incarnation):
    progress._in_flight_ops = {
        ("target", 7): _TargetPullOp(
            op_id=("target", 7),
            keys=frozenset([b"a"]),
            started_at=100,
            deadline=110,
            state=_TargetPullState.WAITING_WRITE_DONE,
            local_fill=False,
            remote_ctrl_ep="tcp://source:1",
            source_incarnation=incarnation,
            _backend=backend,
        )
    }


@pytest.mark.parametrize("ack", ["new", "same", "death", "none"])
def test_native_refusal_cannot_restore_superseded_probe_proof(ack):
    q, backend, clock, messages, progress = helper()
    endpoint = "tcp://source:1"
    native = backend._dangling_ops
    native.sources.clear()
    q.query([b"a"], "r", endpoint, 5000)
    q.poll(progress)
    receive(q, response(messages[-1][1], state="stale"))
    q.poll(progress)
    receive(q, response(messages[-1][1]))
    q.poll(progress)
    assert q.observations([b"a"], "r")[0]["source_incarnation"] == "inc"

    q.query([b"pending"], "r", endpoint, 100)
    q.poll(progress)
    delayed = messages[-1][1]
    current = "replacement" if ack in ("new", "death") else "inc"
    if ack == "death":
        native_pull(backend, progress, "inc")
        native.handle_probe_ack(
            progress,
            _WriteProbeAck(
                op_handle=7,
                terminal=False,
                sender_control_endpoint=endpoint,
                sender_incarnation=current,
                dead_incarnation="inc",
            ),
        )
    elif ack != "none":
        backend._handle_target_metadata_ack(
            progress,
            _TargetMetadataAck(
                sender_control_endpoint=endpoint, sender_incarnation=current
            ),
        )
    if current != "inc":
        assert q.observations([b"a"], "r") == [None]
    # A different write now loses the native identity. Neither a cached proof
    # nor a late reply from the first source can authorize the next read.
    native_pull(backend, progress, current)
    backend._handle_write_refused(
        progress,
        _WriteRefused(
            op_handle=7,
            reason="source_restarted",
            sender_control_endpoint=endpoint,
            sender_incarnation="next",
        ),
    )
    assert endpoint not in native.sources
    assert q.observations([b"a"], "r") == [None]
    receive(q, response(delayed))
    clock[0] += 0.01
    q.poll(progress)
    assert q.observations([b"pending"], "r") == [None]
    wire = messages[-1][1]
    assert wire["deadline"] == delayed["deadline"]
    assert wire["request_generation"] != delayed["request_generation"]
    assert wire["source_incarnation"] is None
    # Even if discovery observes the same source again, the old reply's
    # identity, keys, and deadline match. Only its generation is stale.
    receive(q, response(wire, state="stale"))
    q.poll(progress)
    fresh = messages[-1][1]
    assert fresh["source_incarnation"] == delayed["source_incarnation"]
    receive(q, response(delayed))
    q.poll(progress)
    assert q.observations([b"pending"], "r") == [None]
    receive(q, response(fresh))
    q.poll(progress)
    assert q.observations([b"pending"], "r")[0]["status"] == "FETCHABLE"
    assert q.query([b"a"], "r", endpoint, 5000) == [
        (QueryStatus.FETCHING, CacheTier.REMOTE_G2)
    ]


def test_delayed_native_refusal_does_not_erase_a_newer_confirmation():
    q, backend, clock, messages, progress = helper()
    endpoint = "tcp://source:1"
    q.query([b"a"], "r", endpoint, 5000)
    q.poll(progress)
    receive(q, response(messages[-1][1]))
    q.poll(progress)
    native_pull(backend, progress, "obsolete")
    backend._handle_write_refused(
        progress,
        _WriteRefused(
            op_handle=7,
            reason="source_restarted",
            sender_control_endpoint=endpoint,
            sender_incarnation="inc",
        ),
    )
    assert q.observations([b"a"], "r")[0]["source_incarnation"] == "inc"
    assert backend._dangling_ops.sources[endpoint] == "inc"


def test_native_ack_rebinds_queued_probe_on_original_deadline():
    q, backend, clock, messages, progress = helper()
    endpoint = "tcp://source:1"
    q.query([b"pending"], "r", endpoint, 100)
    original = q.requests["r"].generation
    clock[0] += 0.05
    backend._handle_target_metadata_ack(
        progress,
        _TargetMetadataAck(
            sender_control_endpoint=endpoint, sender_incarnation="replacement"
        ),
    )
    q.poll(progress)
    wire = messages[-1][1]
    assert wire["source_incarnation"] == "replacement"
    assert wire["request_generation"] != original
    assert wire["deadline"] == 100.1
    receive(q, response(wire, sender_incarnation="replacement"))
    q.poll(progress)
    assert q.observations([b"pending"], "r")[0]["source_incarnation"] == "replacement"


def test_observations_use_a_separate_transport_when_available():
    q, backend, clock, messages, progress = helper()
    control = backend._control
    control.send_observation = control.send
    control.send = lambda *args: pytest.fail("READY used native traffic socket")
    q.query([b"a"], "r", "tcp://source:1", 100)
    q.poll(progress)
    assert messages[-1][1]["type"] == "ready_probe"
    receive(q, messages[-1][1])
    q.poll(progress)
    assert messages[-1][1]["type"] == "ready_probe_reply"
