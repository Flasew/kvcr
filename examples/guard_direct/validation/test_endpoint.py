# SPDX-License-Identifier: Apache-2.0
"""Control service routing invariants, including mixed valid/invalid actions."""

import socket
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import msgspec
import zmq

from kvcr.runtime.instance import HEADER, MAGIC, InstanceEndpoint, ShardChannel
from kvcr.service.instance_router import route
from kvcr.service.server import _KVCRService
from kvcr.service import memmap


def action(kind, hashes, **extras):
    return dict(action_type=kind, action_id=kind, action_version="1.0",
                payload=dict(block_hashes=hashes, **extras))


def encode(*actions):
    return msgspec.msgpack.encode(dict(actions=list(actions), protocol_version="0.1", message_id="m"))


class Routing(unittest.TestCase):
    def test_partition(self):
        other = {"destination_control_endpoint": "tcp://127.0.0.1:17771"}
        data = encode(
            action("kv.prefetch", [0, 1, 2, 3, (1 << 64) - 1], **other),
            action("kv.no_retain", [1, 2], no_retain=True),
            action("kv.move", [2, 3], **other),
            action("kv.invalidate", [0, 3]),
        )
        parts = {rank: msgspec.msgpack.decode(b) for rank, b in route(data, 3)}
        self.assertEqual(set(parts), {0, 1, 2})
        self.assertEqual(parts[0]["message_id"], "m")
        self.assertEqual(parts[0]["actions"], [
            action("kv.prefetch", [0, 3, (1 << 64) - 1], **other),
            action("kv.move", [3], **other), action("kv.invalidate", [0, 3])])
        self.assertEqual(parts[1]["actions"], [
            action("kv.prefetch", [1], **other), action("kv.no_retain", [1], no_retain=True)])
        self.assertEqual(parts[2]["actions"], [
            action("kv.prefetch", [2], **other), action("kv.no_retain", [2], no_retain=True),
            action("kv.move", [2], **other)])

    def test_isolate_invalid_actions(self):
        data = encode(action("kv.invalidate", [0, True]), action("kv.invalidate", [-1, 0]),
                      action("kv.fetch", [0], source_control_endpoint="tcp://127.0.0.1:10000"),
                      action("kv.move", [1]), "invalid", action("kv.invalidate", [1]))
        [(rank, frame)] = route(data, 2)
        self.assertEqual(rank, 1)
        self.assertEqual(msgspec.msgpack.decode(frame), msgspec.msgpack.decode(encode(action("kv.invalidate", [1]))))

    def test_channel(self):
        endpoint = InstanceEndpoint("127.0.0.1", 17771, 27771, 4)
        with socket.create_server(("127.0.0.1", 0)) as listener:
            rank = 2
            base = listener.getsockname()[1] - rank
            ep = InstanceEndpoint(endpoint.host, 17771, base, 4)
            channel = ShardChannel.standby(ep, rank, listener.dup())
            try:
                self.assertEqual(channel.control_bind_address(), listener.getsockname())
                self.assertEqual(channel.endpoint, ep.uri)
                with self.assertRaises(ValueError):
                    ShardChannel.standby(ep, 1, listener.dup())
            finally:
                channel.close()

    def test_peer_tag(self):
        payload = msgspec.msgpack.encode({"type": "ready_probe"})
        header = HEADER.pack(MAGIC, 4, 3)
        self.assertEqual(route(header + payload, 4), [(3, payload)])
        for invalid in (payload, header, header + encode(action("kv.invalidate", [3])),
                        HEADER.pack(MAGIC, 4, 4) + payload, HEADER.pack(MAGIC, 8, 1) + payload):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                route(invalid, 4)

    def test_config(self):
        for args in (("0.0.0.0", 17771, 27771, 2), ("127.0.0.1", 17771, 17770, 2),
                     ("127.0.0.1", 17771, 65535, 2), ("127.0.0.1", 17771, 27771, 0)):
            with self.assertRaises(ValueError):
                InstanceEndpoint(*args)

    def test_bind_failure_releases_socket_and_pools(self):
        with (socket.create_server(("127.0.0.1", 0)) as busy,
              tempfile.TemporaryDirectory() as root,
              patch.object(memmap, "hugetlb_enabled", False),
              patch.object(memmap, "_hugetlbfs_mounts", lambda: [])):
            ep = InstanceEndpoint("127.0.0.1", busy.getsockname()[1], 27771, 1)
            sock = Path(root) / "guard.sock"
            with self.assertRaises(zmq.ZMQError):
                _KVCRService(sock, root, 1, (1 << 20,), "2" * 64,
                             journal_bytes=1 << 20, instance=ep)
            self.assertFalse(sock.exists())
            self.assertFalse(any(Path(root).glob("pool_*")))

    def test_private_conflict_rejects_second_service_before_claim(self):
        from contextlib import ExitStack
        from kvcr.runtime.control_channels import KVCRServiceError
        from test_failover import _ports
        with ExitStack() as stack:
            stack.enter_context(patch.object(memmap, "hugetlb_enabled", False))
            stack.enter_context(patch.object(memmap, "_hugetlbfs_mounts", lambda: []))
            root1, root2 = [Path(stack.enter_context(tempfile.TemporaryDirectory())) for _ in range(2)]
            base = _ports(5)
            localhost = "127.0.0.1"

            def start(root, public, private, width):
                return _KVCRService(root / "guard.sock", root, width, (1 << 20,),
                                    "2" * 64, journal_bytes=1 << 20,
                                    instance=InstanceEndpoint(localhost, public, private, width))

            original = start(root1, base, base + 3, 2)
            stack.callback(original.close)
            # Only rank 1 collides. Roll back the other listener too.
            with self.assertRaises(KVCRServiceError):
                start(root2, base + 1, base + 2, 2)
            self.assertFalse((root2 / "guard.sock").exists())
            with socket.create_server((localhost, base + 2)):
                pass
            # A disjoint range in the same network namespace is allowed.
            other = start(root2, base + 1, base + 2, 1)
            stack.callback(other.close)
