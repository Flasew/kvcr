# SPDX-License-Identifier: Apache-2.0
"""Verify one encoding and four sequenced, independently validated replies."""

import os
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import msgspec
import zmq
from check_bounded_drain import Socket
from gd35.protocol import Request, Response
from gd35.tp import RankQuorum


class Poll(unittest.TestCase):
    def make(self, flag=True, bounded=True, role="agg", cap=4):
        context = Mock()
        sockets = [Socket() for _ in range(4)]
        context.socket.side_effect = sockets
        cfg = NS(
            extra_config={"direct_mla_single": True, "d35_family": "glm53"},
            groups=[NS(group_id=0)],
            parallel=NS(world_size=4, tp_size=4),
        )
        with (
            patch.dict(
                os.environ,
                D35_SHARED_POLL=str(int(flag)),
                D35_BOUNDED_DRAIN=str(int(bounded)),
                D35_ROLE=role,
            ),
            patch("gd35.protocol.metadata_endpoint", return_value="test"),
            patch.object(zmq.Context, "instance", return_value=context),
        ):
            return RankQuorum(cfg, max_pending=cap), sockets

    def test_identity_and_encodings(self):
        for number in [0, 127, 128, 257, 65536]:
            for flag in (False, True):
                q, s = self.make(flag)
                for c in q.clients:
                    c._next_id = number
                with patch.object(
                    msgspec.msgpack, "encode", wraps=msgspec.msgpack.encode
                ) as encode:
                    self.assertEqual(q.request("poll"), number)
                    self.assertEqual(encode.call_count, 1 if flag else 4)
                blob = msgspec.msgpack.encode(Request(number, "poll", "", [], None))
                for c in q.clients:
                    self.assertEqual(list(c._outbox), [(number, blob)])
                    self.assertEqual(c._pending, {number})
                q.flush()
                for x in s:
                    self.assertEqual(x.sent, [Request(number, "poll")])
                    x.incoming.append(Response(number))
                with patch.object(q, "_merge", wraps=q._merge) as ordinary:
                    self.assertEqual(q.drain(), [Response(number)])
                    self.assertEqual(ordinary.call_count, int(not flag))
                self.assertFalse(q.pending)

    def test_partial_and_reordered(self):
        for last in range(4):
            q, s = self.make()
            n = q.request("poll")
            k = q.request("finish", "a")
            q.flush()
            for i, x in enumerate(s):
                x.incoming.append(Response(k))
                if i != last:
                    x.incoming.append(Response(n))
            self.assertEqual(q.drain(), [])
            s[last].incoming.append(Response(n, error="late"))
            self.assertEqual(q.drain(), [Response(n, error="late"), Response(k)])

    def test_nonempty_all_ranks(self):
        for rank in range(4):
            for what in [
                "stats",
                "error",
                "events",
                "statuses",
                "observations",
                "local_hits",
            ]:
                if what not in Response.__struct_fields__:
                    continue
                q, s = self.make()
                key = next(
                    k.to_bytes(1, "big") + bytes(35)
                    for k in range(256)
                    if q.owner(k.to_bytes(1, "big") + bytes(35)) == rank
                )
                item = {
                    "stats": [["x", "count", [], 2]],
                    "error": "failed",
                    "events": [{"tier": "LOCAL_G2", "keys": [key], "removed": False}],
                    "statuses": [["HIT", "LOCAL_G2"]],
                    "observations": [None],
                    "local_hits": 1,
                }[what]
                n = q.request("poll")
                q.flush()
                for i, x in enumerate(s):
                    x.incoming.append(
                        Response(n, **{what: item}) if i == rank else Response(n)
                    )
                with patch.object(q, "_merge", wraps=q._merge) as merge:
                    if what in ["statuses", "observations", "local_hits"]:
                        with self.assertRaises(ValueError):
                            q.drain()
                    else:
                        self.assertEqual(getattr(q.drain()[0], what), item)
                        if what == "events":
                            self.assertEqual(q.owners[key], 15)
                    self.assertEqual(merge.call_count, 1)

    def test_striped_and_noncanonical(self):
        for args in [
            ("poll", "request"),
            ("poll", "", []),
            ("query", "x", []),
            ("touch", "x", []),
            ("finish", "x"),
        ]:
            q, s = self.make()
            n = q.request(*args)
            self.assertIsNotNone(q.pending[n][1])
            q.flush()
            for x in s:
                x.incoming.append(Response(n))
            with patch.object(q, "_merge", wraps=q._merge) as merge:
                self.assertEqual(q.drain(), [Response(n)])
                merge.assert_called_once()

    def test_failed_preflight_is_atomic(self):
        for case in ["_next_id", "_closed", "_pending", "_outbox", "_max_pending"]:
            q, s = self.make()
            c = q.clients[-1]
            setattr(
                c,
                case,
                {
                    "_next_id": 100,
                    "_closed": True,
                    "_pending": {12},
                    "_outbox": [(12, b"old")],
                    "_max_pending": 0,
                }[case],
            )
            with self.assertRaises((RuntimeError, BufferError)):
                q.request("poll")
            self.assertFalse(q.pending)
            for c in q.clients[:-1]:
                self.assertFalse(c._pending or c._outbox or c._next_id)

    def test_blocked_send_no_early_completion(self):
        q, s = self.make(cap=1)
        n = q.request("poll")
        with self.assertRaises(BufferError):
            q.request("poll")
        s[3].block = True
        q.flush()
        for x in s[:3]:
            x.incoming.append(Response(n))
        self.assertEqual(q.drain(), [])
        self.assertEqual(s[3].receives, 0)
        s[3].block = False
        q.flush()
        self.assertEqual(q.drain(), [])
        s[3].incoming.append(Response(n))
        self.assertEqual(q.drain(), [Response(n)])

    def test_duplicates_and_unknown(self):
        for unknown in (True, False):
            q, s = self.make()
            q.request("poll")
            q.request("finish", "a")
            q.flush()
            s[1].incoming.extend([Response(0), Response(9 if unknown else 0)])
            with self.assertRaises(ValueError):
                q.drain()

    def test_bound_and_fast_timestamps(self):
        for kwargs in [{"bounded": False}, {"role": "prefill"}]:
            with self.assertRaises(ValueError):
                self.make(**kwargs)
        q, s = self.make()
        q._fast_sent = {}
        n = q.request("poll")
        self.assertIn(n, q._fast_sent)
        self.assertIsNotNone(q.pending[n][1])


if __name__ == "__main__":
    unittest.main()
