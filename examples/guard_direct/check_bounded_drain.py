# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the optional receive bound with delayed and reordered TP replies."""

import os
import unittest
from collections import deque
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import check_transport_stub  # noqa: F401
import msgspec
import zmq
from gd35.protocol import MetadataClient, Request, Response
from gd35.tp import RankQuorum


class Socket:
    def __init__(self):
        self.sent = []
        self.incoming = deque()
        self.receives = 0
        self.block = False

    def setsockopt(self, *args):
        pass

    def connect(self, *args):
        pass

    def send(self, payload, flags):
        if self.block:
            raise zmq.Again()
        self.sent.append(msgspec.msgpack.decode(payload, type=Request))

    def recv(self, flags):
        self.receives += 1
        if not self.incoming:
            raise zmq.Again()
        return msgspec.msgpack.encode(self.incoming.popleft())


class DrainTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, D35_BOUNDED_DRAIN="1"))
        self.enterContext(patch("gd35.protocol.metadata_endpoint", return_value="test"))
        self.socket = Socket()
        self.client = self.make()

    def make(self):
        ctx = NS(socket=lambda kind: self.socket)
        return MetadataClient(None, context=ctx, rank=0, max_pending=4)

    def test_unsent_blocked_then_delivered(self):
        c = self.client
        sock = self.socket
        self.assertEqual(c.drain(), [])
        first = c.request("poll")
        c.flush()
        second = c.request("finish", "A")
        sock.block = True
        c.flush()
        sock.incoming.append(Response(id=first))
        self.assertEqual([x.id for x in c.drain()], [first])
        self.assertTrue(c.has_pending_work())
        self.assertEqual(c.drain(), [])
        self.assertEqual(sock.receives, 1)
        sock.block = False
        c.flush()
        self.assertEqual(c.drain(), [])
        sock.incoming.append(Response(id=second, error="failed"))
        self.assertEqual(c.drain()[0].error, "failed")
        self.assertFalse(c.has_pending_work())
        self.assertEqual([x.kind for x in sock.sent], ["poll", "finish"])
        self.assertEqual(sock.receives, 3)

    def test_duplicate_and_unknown_and_unsent_fail_closed(self):
        for bad in [0, 2, 50]:
            with self.subTest(bad=bad):
                self.socket = Socket()
                c = self.make()
                for _ in range(2):
                    c.request("poll")
                c.flush()
                c.request("poll")
                self.socket.incoming.extend([Response(id=0), Response(id=bad)])
                with self.assertRaisesRegex(ValueError, "unknown or duplicate"):
                    c.drain()

    def test_reordered_within_window_and_late_duplicate(self):
        c = self.client
        for _ in range(4):
            c.request("poll")
        with self.assertRaises(BufferError):
            c.request("poll")
        c.flush()
        order = [1, 0, 3, 2]
        self.socket.incoming.extend(Response(id=n) for n in order + [3])
        self.assertEqual([r.id for r in c.drain()], order)
        self.assertEqual(self.socket.receives, 4)
        c.request("poll")
        c.flush()
        with self.assertRaisesRegex(ValueError, "unknown or duplicate"):
            c.drain()

    def test_disabled_default_uses_unmodified_drain(self):
        with patch.dict(os.environ, D35_BOUNDED_DRAIN="0"):
            c = self.make()
        self.assertEqual(c.drain(), [])
        self.assertEqual(self.socket.receives, 1)

    def test_all_ranks_required_and_ordered(self):
        sockets = [Socket() for _ in range(4)]
        context = Mock()
        context.socket.side_effect = sockets
        cfg = NS(
            extra_config=dict(direct_mla_single=True, d35_family="glm53"),
            parallel=NS(world_size=4),
            groups=[NS(group_id=0)],
        )
        with patch.object(zmq.Context, "instance", return_value=context):
            q = RankQuorum(cfg, max_pending=4)
        self.assertEqual(q.drain(), [])
        self.assertEqual([s.receives for s in sockets], [0] * 4)
        a, b = q.request("poll"), q.request("poll")
        q.flush()
        for rank, sock in enumerate(sockets):
            sock.incoming.append(Response(id=b))
            if rank < 3:
                sock.incoming.append(Response(id=a))
        self.assertEqual(q.drain(), [])
        sockets[3].incoming.append(Response(id=a, error="late error"))
        first, second = q.drain()
        self.assertEqual((first.id, first.error, second.id), (a, "late error", b))
        self.assertEqual(q.drain(), [])
        self.assertEqual([s.receives for s in sockets], [2, 2, 2, 3])


if __name__ == "__main__":
    unittest.main()
