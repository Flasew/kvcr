# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Native peer routes and independent hints across a shared control address."""

import socket
from contextlib import closing

import msgspec
import pytest
import zmq
from _kvcr_test_utils import _wait_until, free_port, listening_socket

from kvcr import InstanceEndpoint, KVCRServiceError, ShardChannel, shard_for_hash
from kvcr.runtime.instance import HEADER, MAGIC, RANK_MAGIC
from kvcr.service.instance_router import InstanceRouter, route
from kvcr.service.server import _KVCRService, _parse_args

_LOCAL = "127.0.0.1"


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


def test_partition_keeps_ids_order_and_placement():
    other = {"destination_control_endpoint": "tcp://127.0.0.1:17771"}
    last = (1 << 64) - 1
    prefetch = "kv.prefetch"
    data = encode(
        action(prefetch, [0, 1, 2, 3, last], **other),
        action("kv.no_retain", [1, 2], no_retain=True),
        action("kv.move", [2, 3], **other),
        action("kv.invalidate", [0, 3]),
    )
    assert [shard_for_hash(h, 3) for h in (0, 1, 2, 3, last)] == [0, 1, 2, 0, 0]
    assert route(data, 3, rank_local=True) == [(i, data) for i in range(3)]
    assert dict(route(data, 3)) == {
        0: encode(
            action(prefetch, [0, 3, last], **other),
            action("kv.move", [3], **other),
            action("kv.invalidate", [0, 3]),
        ),
        1: encode(
            action(prefetch, [1], **other), action("kv.no_retain", [1], no_retain=True)
        ),
        2: encode(
            action(prefetch, [2], **other),
            action("kv.no_retain", [2], no_retain=True),
            action("kv.move", [2], **other),
        ),
    }


def test_bad_actions_and_request_scoped_fetch_never_partially_apply():
    valid = action("kv.invalidate", [1])
    data = encode(
        action("kv.invalidate", [0, True]),
        action("kv.invalidate", [-1, 0]),
        action("kv.fetch", [0], source_control_endpoint="tcp://127.0.0.1:10000"),
        action("kv.move", [1]),
        "invalid",
        valid,
    )
    assert route(data, 2) == [(1, encode(valid))]
    assert route(data, 2, rank_local=True) == [(0, encode(valid)), (1, encode(valid))]


def test_rank_local_fanout_respects_total_control_budget(monkeypatch):
    data = encode(action("kv.invalidate", [1]))
    monkeypatch.setattr("kvcr.service.instance_router.MAX_CONTROL_BYTES", 2 * len(data))
    assert route(data, 2, rank_local=True) == [(0, data), (1, data)]
    with pytest.raises(ValueError, match="budget"):
        route(data, 3, rank_local=True)


@pytest.mark.parametrize(
    ("block", "width"), [(False, 3), (-1, 1), (1 << 64, 1), (2, 0), (2, True), (2, 257)]
)
def test_invalid_placement(block, width):
    with pytest.raises(ValueError):
        shard_for_hash(block, width)


def test_shard_rejects_wrong_listener_and_keeps_public_reply_address():
    with listening_socket() as listener:
        rank = 2
        ep = InstanceEndpoint(_LOCAL, free_port(), listener.getsockname()[1] - rank, 4)
        channel = ShardChannel.standby(ep, rank, listener.dup())
        with closing(channel):
            assert channel.control_bind_address() == listener.getsockname()
            assert channel.endpoint == ep.uri
            with pytest.raises(ValueError):
                ShardChannel.standby(ep, 1, listener.dup())
            with pytest.raises(ValueError):
                ShardChannel(ep, 0).adopt_listener(listener.fileno())
            assert listener.getsockname() == ep.private_address(rank)


@pytest.mark.parametrize("rank_local", [False, True])
def test_public_socket_drops_multipart_then_forwards_to_the_right_shard(rank_local):
    failures = []
    with listening_socket() as listener, zmq.Context() as ctx:
        ep = InstanceEndpoint(
            _LOCAL, free_port(), listener.getsockname()[1] - 1, 2, rank_local=rank_local
        )
        with (
            closing(ShardChannel.standby(ep, 1, listener.dup())) as channel,
            closing(InstanceRouter(ep, failures.append)) as router,
            ctx.socket(zmq.PUSH) as sender,
        ):
            channel.initialize()
            sender.linger = 0
            sender.connect(ep.uri)
            sender.send_multipart([b"bad", b"frame"])
            frame = encode(action("kv.invalidate", [0, 2] if rank_local else [1, 3]))
            sender.send(frame)
            probe = msgspec.msgpack.encode({"type": "ready_probe"})
            write = msgspec.msgpack.encode({"type": "start_write"})
            assert channel.send_observation(ep.uri, probe)
            assert channel.send(ep.uri, write)
            received = []

            def poll():
                received.extend(message for message, _ in channel.recv())
                return len(received) >= 3

            _wait_until(poll, timeout=2)
            assert sorted(received) == sorted([frame, probe, write])
            assert router.drops_by_kind == {"invalid": 1}
    assert not failures


@pytest.mark.parametrize("rank_local", [False, True])
def test_peer_tag_rejects_mismatches_and_cross_protocol_frames(rank_local):
    payload = msgspec.msgpack.encode({"type": "write_probe"})
    magic, other = (RANK_MAGIC, MAGIC) if rank_local else (MAGIC, RANK_MAGIC)
    header = HEADER.pack(magic, 4, 3)
    assert route(header + payload, 4, rank_local=rank_local) == [(3, payload)]
    for invalid in (
        payload,
        header,
        header + encode(action("kv.invalidate", [3])),
        HEADER.pack(magic, 4, 4) + payload,
        HEADER.pack(magic, 8, 1) + payload,
        HEADER.pack(other, 4, 3) + payload,
    ):
        with pytest.raises(ValueError):
            route(invalid, 4, rank_local=rank_local)


def test_shared_control_is_opt_in_and_validates_the_port_range():
    args = [
        "--socket-path",
        "guard.sock",
        "--pool-dir",
        "pools",
        "--guard-count",
        "2",
        "--pool-sizes-gb",
        "1",
        "--compatibility-digest",
        "2" * 64,
    ]
    assert _parse_args(args).instance is None
    assert _parse_args([*args, "--instance-host", _LOCAL]).instance == InstanceEndpoint(
        _LOCAL, 17771, 27771, 2
    )
    assert _parse_args(
        [*args, "--instance-host", _LOCAL, "--rank-local"]
    ).instance == InstanceEndpoint(_LOCAL, 17771, 27771, 2, rank_local=True)
    with pytest.raises(ValueError):
        InstanceEndpoint(_LOCAL, 17771, 27771, 2, rank_local="false")
    for config in (
        ["--rank-local"],
        ["--instance-port", "1"],
        ["--instance-host", "0.0.0.0"],
        ["--instance-host", _LOCAL, "--private-base", "17770"],
        ["--instance-host", _LOCAL, "--private-base", "65535"],
    ):
        with pytest.raises(SystemExit):
            _parse_args([*args, *config])


def start(root, instance):
    return _KVCRService(
        root / "guard.sock",
        root,
        instance.guard_count,
        (1 << 20,),
        "2" * 64,
        journal_bytes=1 << 20,
        instance=instance,
    )


def test_public_bind_failure_releases_socket_pools_and_private_listener(tmp_path):
    with listening_socket() as busy:
        ep = InstanceEndpoint(_LOCAL, busy.getsockname()[1], free_port(), 1)
        with pytest.raises(zmq.ZMQError):
            start(tmp_path, ep)
        assert not (tmp_path / "guard.sock").exists()
        assert not any(tmp_path.glob("kvcr-pool_*"))
        with socket.create_server(ep.private_address(0)):
            pass


def test_private_port_conflict_releases_earlier_shards_before_claim(tmp_path):
    with listening_socket() as busy:
        ep = InstanceEndpoint(_LOCAL, free_port(), busy.getsockname()[1] - 1, 2)
        with pytest.raises(KVCRServiceError, match="Guard 1 control listener"):
            start(tmp_path, ep)
        assert not (tmp_path / "guard.sock").exists()
        assert not any(tmp_path.glob("kvcr-pool_*"))
        with socket.create_server(ep.private_address(0)):
            pass


def test_request_actions_preserve_order_scope_and_whole_action_rejection():
    from kvcr.hints.partition import last_fetch_index, request_hints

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
