# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check compact single-owner READY replies without a network, CUDA or NIXL."""

import os
import random
import unittest
from collections import deque
from types import SimpleNamespace as NS
from unittest.mock import patch

import check_transport_stub  # noqa: F401
import msgspec
import zmq
from gd35.ownership import LOW
from gd35.protocol import Response, compact_ready
from gd35.tp import RankQuorum
from gd35.worker import DirectIOActor

from kvcr.types import CacheTier, QueryStatus

LOCAL = QueryStatus.HIT, CacheTier.LOCAL_G2
REMOTE = QueryStatus.FETCHABLE, CacheTier.REMOTE_G2
MISS = QueryStatus.MISS, None
FILLING = QueryStatus.FETCHING, CacheTier.LOCAL_G2
FETCHING = QueryStatus.FETCHING, CacheTier.REMOTE_G2


class Pipe:
    def __init__(self):
        self.sent = deque()
        self.incoming = deque()
        self.block = False

    def close(self, *args):
        pass

    def setsockopt(self, *args):
        pass

    def connect(self, *args):
        pass

    def send(self, payload, flags):
        self.incoming.append([b"owner", payload])

    def recv(self, flags):
        if not self.sent:
            raise zmq.Again()
        return self.sent.popleft()

    def recv_multipart(self, flags):
        if not self.incoming or self.block:
            raise zmq.Again()
        return self.incoming.popleft()

    def send_multipart(self, frames, flags):
        identity, payload = frames
        assert identity == b"owner"
        self.sent.append(payload)


class Backend:
    def __init__(self, results):
        self.results = results
        self.calls = []

    def query_ready(self, keys, request, *, timeout_ms):
        self.calls.append(("query", request, tuple(keys), timeout_ms))
        return [self.results[k][0] for k in keys]

    def query_ready_observations(self, keys, request):
        self.calls.append(("obs", request, tuple(keys)))
        return [self.results[k][1] for k in keys]


class Fixture:
    def __init__(self, enabled, results):
        cfg = NS(
            extra_config={
                "direct_mla_single": True,
                "direct_mla_owner": LOW,
                "direct_skip_ready": True,
                "d35_family": "glm53",
            },
            parallel=NS(world_size=4, tp_size=4, data_parallel_index=0),
            groups=[NS(group_id=0, tokens_per_block=64)],
            cache=NS(tokens_per_hash=64, blocks_per_chunk=1),
            engine_id="compact-ready",
        )
        self.cfg = cfg
        self.pipes = [Pipe() for _ in range(4)]
        ob = iter(self.pipes)
        ctx = NS(socket=lambda kind: next(ob))
        with (
            patch.dict(
                os.environ,
                D35_ROLE="agg",
                D35_FAMILY="glm53",
                D35_SKIP_STORES="1",
                D35_LOW_OWNER="1",
                DIRECT_MLA_SINGLE="1",
                D35_N196="prefetch",
                D35_COMPACT_READY=str(int(enabled)),
                D35_BOUNDED_DRAIN="1",
                KVCR_DIRECT_META_DIR="/synthetic",
            ),
            patch("gd35.protocol.zmq.Context.instance", return_value=ctx),
        ):
            self.q = RankQuorum(cfg, max_pending=128)
            self.actors = [DirectIOActor(cfg, NS(labels=("memory",))) for _ in range(4)]
        for actor in self.actors:
            actor.client = Backend(results)
            actor._stats = lambda: None

    def issue(self, keys):
        i = self.q.request("query", "req", keys)
        self.q.flush()
        return i

    def respond(self):
        for pipe, actor in zip(self.pipes, self.actors, strict=True):
            actor._metadata(pipe)

    def wire(self):
        return [
            [msgspec.msgpack.decode(r, type=Response) for r in p.sent]
            for p in self.pipes
        ]


def shaped(order):
    return [i.to_bytes(31, "big") + bytes([r]) + bytes(4) for i, r in enumerate(order)]


class TestReady(unittest.TestCase):
    def test_opt_in(self):
        with patch.dict(os.environ, clear=True):
            self.assertFalse(compact_ready(None))
            os.environ["D35_COMPACT_READY"] = "1"
            with self.assertRaises(ValueError):
                compact_ready(NS(extra_config={}))
        self.assertFalse(Fixture(False, {}).q._compact_ready)

    def paired(self, keys, results):
        left, right = Fixture(False, results), Fixture(True, results)
        for f in [left, right]:
            for rank, actor in enumerate(f.actors):
                actor.inventory = [
                    {
                        "tier": "LOCAL_G2",
                        "keys": [bytes([rank]) + bytes(4)],
                        "removed": False,
                    }
                ]
                actor.pending_stats = {("test", "counter", ()): rank}
            f.issue(keys)
            f.respond()
        wire = right.wire()
        a, b = left.q.drain(), right.q.drain()
        self.assertEqual(a, b)
        self.assertEqual(len(a), 1)
        self.assertEqual(len(b[0].events), 4)
        self.assertEqual(len(b[0].stats), 4)
        self.assertEqual(left.q.owners, right.q.owners)
        self.assertEqual(len(right.q.owners), 4)
        self.assertEqual(
            [x.client.calls for x in left.actors],
            [x.client.calls for x in right.actors],
        )
        self.assertEqual(right.q.drain(), [])
        return right, wire, b[0]

    def test_all(self):
        keys = shaped([0, 3, 2, 1, 0, 1, 1])
        f, w, out = self.paired(keys, dict.fromkeys(keys, (LOCAL, None)))
        self.assertEqual([r[0].local_hits for r in w], [2, 3, 1, 1])
        self.assertTrue(all(not r[0].statuses and not r[0].observations for r in w))
        self.assertEqual(
            (f.q._packed_queries, f.q._packed_ranks, f.q._packed_keys), (1, 4, 7)
        )
        out.statuses[0][0] = "MISS"
        self.assertEqual(out.statuses[1][0], "HIT")

    def test_partial_ranks(self):
        keys = shaped([3, 3, 1])
        f, w, _out = self.paired(keys, dict.fromkeys(keys, (LOCAL, None)))
        self.assertEqual([r[0].local_hits for r in w], [0, 1, 0, 2])
        self.assertEqual(
            (f.q._packed_queries, f.q._packed_ranks, f.q._packed_keys), (1, 2, 3)
        )

    def test_proofs(self):
        keys = shaped([3, 3, 1, 0, 2, 2])
        bundles = [
            (LOCAL, None),
            (LOCAL, None),
            (REMOTE, {"s": 1}),
            (FETCHING, None),
            (LOCAL, {"s": 2}),
            (REMOTE, None),
        ]
        f, w, out = self.paired(keys, dict(zip(keys, bundles, strict=True)))
        self.assertEqual([r[0].local_hits for r in w], [0, 0, 0, 2])
        self.assertEqual(out.observations[2], {"remote": {"1": {"s": 1}}})
        self.assertEqual(out.statuses[-1], ["MISS", None])
        self.assertEqual(
            (f.q._packed_queries, f.q._packed_ranks, f.q._packed_keys), (0, 1, 2)
        )

    def test_randomized(self):
        rnd = random.Random(91)
        for _ in range(112):
            keys = shaped([rnd.randrange(4) for _ in range(rnd.randrange(1, 260))])
            options = [(LOCAL, None)] * 12 + [
                (REMOTE, None),
                (REMOTE, {"a": 1}),
                (MISS, None),
                (FILLING, None),
                (FETCHING, None),
                (LOCAL, {"b": 0}),
            ]
            results = {k: rnd.choice(options) for k in keys}
            self.paired(keys, results)

    def test_out_of_order(self):
        keys = shaped([2, 1, 0, 3])
        f = Fixture(True, dict.fromkeys(keys, (LOCAL, None)))
        self.assertEqual(f.issue(keys), 0)
        self.assertEqual(f.issue(keys), 1)
        f.pipes[2].block = True
        f.respond()
        self.assertEqual(f.q.drain(), [])
        f.pipes[2].block = False
        f.respond()
        f.pipes[2].sent.reverse()
        self.assertEqual([r.id for r in f.q.drain()], [0, 1])

    def test_malformed(self):
        for bad in [
            {"local_hits": -1},
            {"local_hits": 2},
            {"local_hits": 1, "statuses": [["HIT", "LOCAL_G2"]]},
            {"local_hits": 1, "observations": [None]},
        ]:
            q = Fixture(True, {}).q
            with self.assertRaisesRegex(ValueError, "Invalid compact"):
                q._merge(
                    [Response(id=0, **bad), *[Response(id=0) for _ in range(3)]], b"\0"
                )
        for enabled, single, paired, order in [
            (False, True, True, b"\0"),
            (True, False, True, b"\0"),
            (True, True, False, b"\0"),
            (True, True, True, b"\0\4"),
            (True, True, True, b""),
            (True, True, True, b"\1"),
        ]:
            q = Fixture(enabled, {}).q
            q.single = single
            q.paired = paired
            with self.assertRaises(ValueError):
                q._merge(
                    [Response(id=0, local_hits=1), *[Response(id=0) for _ in range(3)]],
                    order,
                )
        with self.assertRaises(msgspec.ValidationError):
            msgspec.msgpack.decode(
                msgspec.msgpack.encode({"id": 0, "local_hits": True}), type=Response
            )

    def test_orphan_proofs(self):
        q = Fixture(True, {}).q
        for observations in ([None], [{"proof": "invalid"}]):
            replies = [
                Response(id=0, local_hits=1),
                Response(id=0),
                Response(id=0, observations=observations),
                Response(id=0),
            ]
            with self.assertRaisesRegex(ValueError, "proof count differs"):
                q._merge(replies, b"\0")

    def test_inventory(self):
        q = Fixture(True, {}).q
        r = Response(
            id=0,
            local_hits=1,
            events=[{"tier": "LOCAL_G2", "keys": [b"\1" + bytes(4)], "removed": False}],
        )
        with self.assertRaisesRegex(ValueError, "Invalid inventory"):
            q._merge([r, *[Response(id=0) for _ in range(3)]], b"\0")

    def test_worker_error(self):
        keys = shaped([0, 1, 2, 3])
        f = Fixture(True, dict.fromkeys(keys[1:], (LOCAL, None)))
        f.issue(keys)
        f.respond()
        out = f.q.drain()
        self.assertEqual(len(out), 1)
        self.assertTrue(out[0].error)
        self.assertEqual(out[0].statuses, [])
        self.assertEqual(f.q._packed_queries, 0)

    def test_fallback(self):
        keys = shaped([0, 1, 2, 3])
        f = Fixture(True, dict.fromkeys(keys, (LOCAL, None)))
        f.actors[1]._compact_hit = None
        f.issue(keys)
        f.respond()
        self.assertEqual(f.q.drain()[0].statuses, [["HIT", "LOCAL_G2"]] * 4)


if __name__ == "__main__":
    unittest.main()
