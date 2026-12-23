# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import msgspec
import pytest

from kvcr.hints.dispatcher import decode_hint_envelope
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
    assert set(parts) == {0, 1}
    for rank, keys in [(0, [0]), (1, [1, 4])]:
        (only,) = parts[rank]
        assert only["action_type"] == "kv.invalidate"
        assert only["payload"]["block_hashes"] == keys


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
