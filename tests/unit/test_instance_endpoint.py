# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Native peer routes and independent hints across a shared control address."""

import socket
from contextlib import closing

import msgspec
import pytest
import zmq
from _kvcr_test_utils import _router_hint, _wait_until, free_port, listening_socket

from kvcr import InstanceEndpoint, ShardChannel
from kvcr.runtime.instance import HEADER, MAGIC, RANK_MAGIC, unpack_shard
from kvcr.service.instance_router import InstanceRouter

_LOCAL = "127.0.0.1"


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


def test_mismatched_peer_header_never_selects_a_shard():
    payload = msgspec.msgpack.encode({"type": "write_probe"})
    assert unpack_shard(HEADER.pack(MAGIC, 4, 3) + payload, 4, False) == (
        3,
        payload,
        "write_probe",
    )
    for header in [(MAGIC, 4, 4), (MAGIC, 8, 1), (RANK_MAGIC, 4, 3)]:
        with pytest.raises(ValueError):
            unpack_shard(HEADER.pack(*header) + payload, 4, False)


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
            # A bind failure must reach the launcher, not the running service.
            with pytest.raises(zmq.ZMQError):
                InstanceRouter(ep, failures.append)
            channel.initialize()
            sender.linger = 0
            sender.connect(ep.uri)
            sender.send_multipart([b"bad", b"frame"])
            keys = [0, 2] if rank_local else [1, 3]
            hint = _router_hint(None, keys, action_type="kv.invalidate")
            frame = msgspec.msgpack.encode(hint)
            sender.send(frame)
            probe = msgspec.msgpack.encode({"type": "layout_probe", "nonce": "a"})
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


def test_observation_backlog_cannot_displace_native_acknowledgments():
    # Hold the private rank offline until observation backpressure is visible.
    errors = []
    with socket.socket() as offline, zmq.Context() as ctx:
        offline.bind((_LOCAL, 0))
        ep = InstanceEndpoint(_LOCAL, free_port(), offline.getsockname()[1], 1)
        with (
            closing(InstanceRouter(ep, errors.append)) as router,
            ctx.socket(zmq.PUSH) as sender,
            closing(ShardChannel(ep, 0)) as receiver,
        ):
            sender.linger = 0
            sender.sndtimeo = 2000
            sender.connect(ep.uri)
            header = HEADER.pack(MAGIC, 1, 0)
            first, second = (
                msgspec.msgpack.encode({"type": "write_accepted", "op_handle": i})
                for i in (1, 2)
            )
            probe = msgspec.msgpack.encode({"type": "layout_probe_ack", "nonce": "b"})
            sender.send(header + first)
            for _ in range(300):
                sender.send(header + probe)
            sender.send(header + second)
            _wait_until(lambda: router.dropped, timeout=2)
            offline.close()
            receiver.initialize()
            received = []

            def both_received():
                received.extend(payload for payload, _ in receiver.recv())
                return first in received and second in received

            _wait_until(both_received, timeout=2)
            assert set(router.drops_by_kind) == {"probe"}
            assert [item for item in received if item != probe] == [first, second]
    assert not errors
