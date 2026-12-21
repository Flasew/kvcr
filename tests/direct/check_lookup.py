"""No sockets or GPUs. Exercise the actual TP quorum and manager with queued replies."""

import contextlib
import io
import json
import os
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import check_transport_stub  # noqa: F401  vLLM 0.35 interfaces with GPU imports stubbed
from guard_direct.manager import DirectGuardManager
from guard_direct.metadata import Response
from vllm.v1.kv_offload.base import LookupResult as L
from vllm.v1.kv_offload.base import ReqContext


class Mailbox:
    def __init__(self, config, *, rank, max_pending):
        self.id = self.drains = 0
        self.pending = []
        self.inbox = []

    def request(self, kind, request_id="", keys=()):
        self.id += 1
        self.pending.append(
            Response(id=self.id, statuses=[["HIT", "LOCAL_G2"] for _ in keys])
        )
        return self.id

    def deliver(self):
        self.inbox.extend(self.pending)
        self.pending.clear()

    def drain(self):
        self.drains += 1
        replies, self.inbox = self.inbox, []
        return replies

    def flush(self):
        pass

    def close(self):
        pass


class Check(unittest.TestCase):
    def setup_manager(self, enabled=True, size=4):
        self.now = 1.0
        self.output = io.StringIO()
        self.enterContext(contextlib.redirect_stdout(self.output))
        conf = NS(
            extra_config=dict(
                metadata_inventory_gate=True,
                direct_skip_ready=True,
                direct_mla_single=True,
            ),
            parallel=NS(world_size=4),
            groups=[NS(group_id=0)],
            enable_kv_cache_events=False,
        )
        with (
            patch("guard_direct.metadata.MetadataClient", Mailbox),
            patch.dict(os.environ, DIRECT_DRAIN_BEFORE_LOOKUP=str(int(enabled))),
        ):
            self.m = DirectGuardManager(conf, clock=lambda: self.now)
        self.addCleanup(self.m.shutdown)
        self.ranks = self.m._client.clients
        self.ctx = ReqContext("a")
        self.m.on_new_request(self.ctx)
        self.keys = [
            bytes([i % 4]) + i.to_bytes(8, "big") + bytes(4) for i in range(size)
        ]
        self.m._local_ready.update(self.keys)
        self.walk(L.RETRY)
        self.m.on_schedule_end(None)
        self.assertEqual(len(self.m._queries), 1)

    def walk(self, expected):
        for key in self.keys:
            self.assertEqual(self.m.lookup(key, self.ctx), expected)

    def deliver(self):
        for rank in self.ranks:
            rank.deliver()

    @patch("guard_direct.placement.INSTANCE_MODE", True)
    def test_incarnation_change_invalidates_only_its_owner(self):
        from guard_direct.manager import _RequestState

        self.setup_manager()
        manager = self.m
        self.now = 4.0
        state = _RequestState()
        first, other, sibling, _ = [
            n.to_bytes(8, "big") + bytes(4) for n in (2, 0, 6, 3)
        ]  # owners 2, 0, 2, 3

        def observe(key, generation, when):
            proof = dict(
                request_generation="r",
                source_endpoint="tcp://source:1",
                source_incarnation=generation,
                source_progress_epoch=1,
                residency_generation=1,
                observed_at_monotonic=when,
                valid_until_monotonic=5.0,
                status="FETCHABLE",
            )
            return manager._remote_observation_deadline(
                state, proof, "FETCHABLE", 6.0, {key}, key
            )

        for key, incarnation in ((first, "a"), (other, "b")):
            self.assertEqual(observe(key, incarnation, 2.0), 5.0)
            state.statuses[key] = ("FETCHABLE", "REMOTE_G2")
        self.assertIn(first, state.statuses)
        self.assertEqual(observe(sibling, "new", 3.0), 5.0)
        self.assertEqual(set(state.statuses), {other})
        self.assertEqual(set(state.queued), {first})
        self.assertIsNone(observe(first, "a", 2.0))
        self.assertEqual(set(state.statuses), {other})

    def test_long_prefix(self):
        self.setup_manager(size=10938)  # 700k tokens, one query for the full TP group
        self.deliver()
        before = [r.drains for r in self.ranks]
        self.walk(L.HIT)
        self.walk(L.HIT)
        self.assertEqual([r.drains for r in self.ranks], [n + 1 for n in before])
        self.m.shutdown()
        self.m.shutdown()
        rows = [
            json.loads(line.split(" ", 1)[1])
            for line in self.output.getvalue().splitlines()
        ]
        self.assertEqual([row["phase"] for row in rows], ["start", "sample", "stop"])
        self.assertEqual(
            rows[-1], dict(phase="stop", passes=2, query_replies=1, first_hits=1)
        )
        from verify import check_log

        lines = [
            'DIRECT_VERSIONS {"source_sha256":"test"}'
        ] + self.output.getvalue().splitlines()
        self.assertEqual(check_log(lines, "test"), rows[-1])
        self.assertEqual(check_log(lines[:-1], "test", live=True), rows[-2])
        with self.assertRaises(ValueError):
            check_log(lines[:-1], "test")

    def test_control(self):
        self.setup_manager(enabled=False)
        self.deliver()
        self.walk(L.RETRY)
        self.m.on_schedule_end(None)
        self.walk(L.HIT)
        self.m.shutdown()
        self.assertEqual(self.output.getvalue(), "")

    def test_partial_quorum_and_late_reply(self):
        self.setup_manager()
        for rank in self.ranks[:3]:
            rank.deliver()
        self.assertEqual(self.m.lookup(self.keys[0], self.ctx), L.RETRY)
        self.ranks[3].deliver()
        self.walk(L.RETRY)  # No second drain even when the fourth rank has replied.
        self.m.on_schedule_end(None)
        self.walk(L.HIT)
        self.assertEqual(self.m._lookup_replies, 0)

    def test_withdrawal_in_same_drain(self):
        self.setup_manager()
        self.ranks[0].pending[-1].events.append(
            dict(tier="LOCAL_G2", removed=True, keys=self.keys[:1])
        )
        self.deliver()
        self.assertEqual(self.m.lookup(self.keys[0], self.ctx), L.MISS)
        self.assertEqual(self.m._first_hits, 0)

    def test_expired(self):
        self.setup_manager()
        self.now += 6
        self.deliver()
        self.walk(L.RETRY)
        self.assertEqual(self.m._first_hits, 0)

    def test_failure(self):
        self.setup_manager()
        self.m.mark_load_failure(self.ctx.req_id)
        self.deliver()
        self.walk(L.MISS)

    def test_reused_request_id(self):
        self.setup_manager()
        self.m.on_request_finished(self.ctx)
        self.m.on_new_request(self.ctx)
        self.deliver()
        self.walk(L.RETRY)


if __name__ == "__main__":
    unittest.main()
