# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from typing import ClassVar
from unittest.mock import Mock

import msgspec
import pytest

from kvcr import InstanceEndpoint, ShardChannel
from kvcr.hints import dispatcher
from kvcr.hints.dispatcher import decode_hint_envelope
from kvcr.hints.hint_types import HintType, _Hint
from kvcr.hints.parser import _parse_block_hashes
from kvcr.hints.partition import independent_hints, last_fetch_index, request_hints


def action(kind, hashes, **extras):
    return dict(
        action_id=kind,
        action_type=kind,
        action_version="1.0",
        payload=dict(block_hashes=hashes, **extras),
    )


def encode(*actions):
    return msgspec.msgpack.encode(
        dict(protocol_version="0.1", message_id="m", actions=list(actions))
    )


def test_one_registration_routes_an_independent_action_on_both_ingresses(monkeypatch):
    class Probe(_Hint):
        ACTION_TYPE: ClassVar[str] = "kv.probe"
        block_hashes: frozenset[int]

    entry = HintType(
        Probe.ACTION_TYPE,
        "1.0",
        lambda i, p: Probe(i, _parse_block_hashes(p)),
        lambda core, dispatcher: core._independent_hint_handler,
        route="independent",
    )
    local = HintType("kv.local", "1.0", Mock(), Mock())
    monkeypatch.setattr(
        dispatcher, "_HINT_TYPES", (*dispatcher._HINT_TYPES, entry, local)
    )
    probe, unknown = action("kv.probe", [2, 0, 6]), action("kv.unknown", [1])
    wire = encode(probe, unknown, action("kv.local", [7]))
    hint = msgspec.msgpack.decode(wire)
    assert last_fetch_index(hint) is None
    assert [p["actions"] for p in request_hints(hint, 4)] == [
        [action("kv.probe", [0]), unknown],
        [],
        [action("kv.probe", [2, 6])],
        [],
    ]
    parts = dict(independent_hints(decode_hint_envelope(wire), 4))
    assert set(parts) == {0, 2}
    for rank, hashes in [(0, {0}), (2, {2, 6})]:
        core = Mock()
        receiver = dispatcher.HintDispatcher(core)
        receiver.submit_raw(msgspec.msgpack.encode(parts[rank]))
        receiver.poll()
        receiver.poll()
        core._independent_hint_handler.submit.assert_called_once_with(
            Probe("kv.probe", frozenset(hashes)), None, "m"
        )


def test_request_advice_limit_never_splits_an_oversized_envelope(monkeypatch):
    monkeypatch.setattr(dispatcher, "_MAX_ISOLATED_ACTIONS", 1)
    fetch = action("kv.fetch", [1], source_control_endpoint="tcp://peer:1234")
    hint = msgspec.msgpack.decode(encode(fetch))
    assert last_fetch_index(hint) == 0
    assert all(p["actions"] == [fetch] for p in request_hints(hint, 2))
    hint["actions"].append(action("kv.invalidate", [0]))
    assert last_fetch_index(hint) is None
    assert not any(p["actions"] for p in request_hints(hint, 2))


def test_bad_action_does_not_block_a_valid_sibling():
    good = action("kv.invalidate", [1])
    hint = msgspec.msgpack.decode(encode(None, {}, good))
    first, second = request_hints(hint, 2)
    assert first["actions"] == [None, {}]
    assert second["actions"] == [good]


def test_independent_actions_do_not_create_request_scope():
    peer = {"source_control_endpoint": "tcp://127.0.0.1:10000"}
    envelope = decode_hint_envelope(
        encode(
            action("kv.fetch", [1], **peer),
            action("kv.invalidate", [1, 0, 4]),
            action("kv.move", [0, 1]),
        )
    )
    parts = {
        rank: msgspec.to_builtins(part)["actions"]
        for rank, part in independent_hints(envelope, 3)
    }
    assert parts == {
        0: [action("kv.invalidate", [0])],
        1: [action("kv.invalidate", [1, 4])],
    }


@pytest.mark.parametrize("rank_local", [False, True])
def test_fetch_retention_follows_the_same_owners_as_a_standalone_clear(rank_local):
    instance = InstanceEndpoint("127.0.0.1", 8000, 9000, 2, rank_local=rank_local)
    peer = "tcp://127.0.0.1:10000"
    fetch = action("kv.fetch", [1, 2, 3], source_control_endpoint=peer, no_retain=True)
    clear = action("kv.no_retain", [1, 2], no_retain=False)
    hint = msgspec.msgpack.decode(encode(fetch, clear))
    for rank, part in enumerate(request_hints(hint, 2, rank_local=rank_local)):
        core = Mock(framework_control=ShardChannel(instance, rank), _no_retain=set())
        receiver = dispatcher.HintDispatcher(core)
        receiver.report = Mock()
        receiver.submit(decode_hint_envelope(msgspec.msgpack.encode(part)), "req")
        core._remote_fw_dram.submit_hint.assert_called_once_with(
            peer, frozenset({1, 2, 3}), "req", evict_on_finish=False
        )
        assert receiver.report.call_count == 2
        assert core._no_retain == ({3} if rank_local or rank == 1 else set())


def test_request_actions_preserve_order_scope_and_whole_action_rejection():
    peer = {"source_control_endpoint": "tcp://127.0.0.1:10000"}
    first = action("kv.fetch", [1], **peer)
    replacement = action("kv.evict_on_fetch", [0], **peer)
    bad = action("kv.fetch", [0, True], **peer)
    invalid = action("kv.move", [0, 1])
    hint = msgspec.msgpack.decode(
        encode(first, action("kv.invalidate", [1, 0, 4]), invalid, replacement, bad)
    )
    parts = request_hints(hint, 3)
    assert last_fetch_index(hint) == 3
    assert [part["actions"] for part in parts] == [
        [first, action("kv.invalidate", [0]), invalid, replacement, bad],
        [first, action("kv.invalidate", [1, 4]), replacement],
        [first, replacement],
    ]
    assert hint["actions"][1]["payload"]["block_hashes"] == [1, 0, 4]
    assert all(part["message_id"] == "m" for part in parts)
    local = request_hints(hint, 3, rank_local=True)
    valid = [first, action("kv.invalidate", [1, 0, 4]), replacement]
    assert [part["actions"] for part in local] == [hint["actions"], valid, valid]
    with pytest.raises(ValueError):
        request_hints(hint, 0)
