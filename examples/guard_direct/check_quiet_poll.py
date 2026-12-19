# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Guard manager, real CPU KVCR objects, synthetic TP4 channels, no device."""

import ctypes
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import check_compact_ready as ready
import check_idle_store as idle
from _kvcr_test_utils import (
    FakeNixlAgent,
    _buffer_region,
    _mem_descriptor,
    _new_local_kvcr,
    _poll_until,
)
from gd35 import protocol
from gd35.manager import DirectGuardManager


class QuietPoll(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(
            patch.object(
                protocol,
                "metadata_endpoint",
                lambda cfg, rank: f"ipc://{directory}/{rank}",
            )
        )
        self.enterContext(
            patch.dict(
                os.environ,
                D35_IDLE_STORE="1",
                D35_QUIET_POLL="1",
                D35_COMPACT_READY="1",
                D35_BOUNDED_DRAIN="1",
                D35_ROLE="agg",
                D35_FAMILY="glm53",
                D35_N196="prefetch",
                D35_SKIP_STORES="1",
                D35_LOW_OWNER="1",
                KVCR_COMPACT_LRU="1",
                DIRECT_MLA_SINGLE="1",
                D35_PROBE="1",
                D35_RECEIPTS=directory,
            )
        )
        self.f = ready.Fixture(True, {})
        self.buffers = []
        for rank, actor in enumerate(self.f.actors):
            actor._notice = protocol.notice_writer(NS(parallel=NS(rank=rank)))
            self.addCleanup(actor._notice.close)
            agent = FakeNixlAgent()
            agent.state = "DONE"
            src = ctypes.create_string_buffer(bytes(range(32)), 32)
            dst = ctypes.create_string_buffer(16)
            self.buffers.append((src, dst))
            kv = _new_local_kvcr(
                agent,
                dst,
                1,
                actor._enqueue_inventory,
                framework_regions=[_buffer_region(src, 16)],
            )
            self.addCleanup(kv.close)
            self.assertTrue(kv._core._compact_lru)
            actor.client = kv
        cfg = self.f.cfg
        cfg.enable_kv_cache_events = True
        cfg.worker_kv_bytes_per_block = 3452528
        cfg.extra_config.update(
            metadata_inventory_gate=True,
            guard_pool_bytes=8 * 1024**3,
            opportunistic_query=False,
            cpu_bytes_to_use=0,
            router_hint_block_size=64,
            d35_group_id=0,
        )
        self.now = 10.0
        with (
            patch("gd35.early_local.version", return_value="0.35.0"),
            patch("gd35.sender.Sender", return_value=None),
        ):
            self.m = DirectGuardManager(cfg, client=self.f.q, clock=lambda: self.now)
        self.addCleanup(self.m.shutdown)
        self.notice = self.m._notices
        s = self.scheduler = idle.scheduler()
        s.manager = self.m
        s._job_statuses = {}
        s._reset_fence = set()
        s._current_batch_load_jobs = {}
        s._current_batch_sync_loads = set()
        s._current_batch_jobs_to_flush = set()
        with patch.object(idle.idle, "version", return_value="0.35.0"):
            self.assertTrue(idle.idle.install(s))
        self.handler = s._store_handlers[idle.KEY]
        self.sink = NS(_scheduler=s, jobs={})
        self.states = {"r": idle.request(s.config, "r")}
        self.handler._next_stored_chunk_idxs["r"] = [2]
        self.m._state("r")
        self.out = NS(
            num_scheduled_tokens={"r": 1},
            finished_req_ids=set(),
            preempted_req_ids=set(),
            scheduled_new_reqs=[],
            has_pending_kv_transfers=False,
            has_sync_kv_loads=False,
        )
        self.context = NS(new_req_ids=(), preempted_req_ids=())
        self.step(poll=True)
        self.assertTrue(self.notice.clean(self.now))

    def step(self, *, poll):
        sent, skipped = self.notice.sent, self.notice.skipped
        self.handler.build_store_jobs(self.out, self.states, self.sink)
        self.m.on_schedule_end(self.context)
        self.assertEqual(
            (self.notice.sent - sent, self.notice.skipped - skipped),
            (int(poll), int(not poll)),
        )
        self.f.respond()
        self.m._drain()
        self.assertFalse(self.f.q.pending)
        self.assertIsNone(self.m._poll_id)

    def test_one_use_and_heartbeat(self):
        self.step(poll=False)
        self.now += 0.049
        self.step(poll=False)
        self.now += 0.002
        self.step(poll=True)
        before = self.notice.sent
        self.m.on_schedule_end(self.context)
        self.assertEqual(self.notice.sent, before + 1)

    def test_live_jobs_and_preemption_veto_skip(self):
        for attr in (
            "_job_statuses",
            "_reset_fence",
            "_current_batch_load_jobs",
            "_current_batch_sync_loads",
            "_current_batch_jobs_to_flush",
        ):
            with patch.object(self.scheduler, attr, {123}):
                self.step(poll=True)
        for attr in ("new_req_ids", "preempted_req_ids"):
            with patch.object(self.context, attr, ["r"]):
                self.step(poll=True)
        for attr in ("has_pending_kv_transfers", "has_sync_kv_loads"):
            with patch.object(self.out, attr, True):
                self.step(poll=True)
        self.step(poll=False)

    def test_store_fences(self):
        for success in (True, False):
            self.m._active_stores = 1
            self.step(poll=True)
            self.m.complete_store([b"key"], None, trigger=idle.KEY, success=success)
            self.assertTrue(self.m._post_store_poll)
            self.step(poll=True)
            self.assertFalse(self.m._post_store_poll)
            self.assertIsNone(self.m._store_poll_id)

    def test_fail_safe(self):
        path = Path(self.notice.paths[0])
        path.chmod(0o644)
        self.step(poll=True)
        path.chmod(0o600)
        self.step(poll=False)
        # A stale zero after a writer exits cannot suppress a poll.
        self.f.actors[0]._notice.close()
        self.assertEqual(path.read_bytes(), bytes(1))
        self.step(poll=True)
        path.unlink()
        self.step(poll=True)
        path.write_bytes(bytes(1))
        path.chmod(0o600)
        self.step(poll=True)

    def test_inventory_eviction_and_compact_reply(self):
        keys = ready.shaped([0, 1, 2, 3] * 2)
        for index in (0, 1):
            self.step(poll=False)
            current = keys[4 * index : 4 * index + 4]
            for rank, actor in enumerate(self.f.actors):
                kv = actor.client
                key = current[rank]
                handle = kv.deposit({key: [_mem_descriptor(index)]})
                [(op, result)] = _poll_until(kv, bool, timeout=5)
                self.assertEqual(op, handle)
                self.assertTrue(result[key].success)
                self.assertTrue(actor._notice_busy())
                self.assertFalse(self.notice.clean(self.now))
            self.step(poll=True)
            self.assertEqual(self.m._local_ready, set(current))
            self.assertEqual(set(self.f.q.owners), set(current))
            self.m.take_events()
            self.assertTrue(self.notice.clean(self.now))
            self.f.issue(current)
            self.f.respond()
            [reply] = self.f.q.drain()
            self.assertEqual(reply.statuses, [["HIT", "LOCAL_G2"]] * 4)
            self.assertEqual(self.f.q._packed_queries, index + 1)
            self.assertTrue(self.notice.clean(self.now))
        for src, dst in self.buffers:
            self.assertEqual(dst.raw, src.raw[16:])

    def test_write_failure_preserves_payload(self):
        actor = self.f.actors[0]
        key = ready.shaped([0])[0]
        with patch.object(os, "pwrite", side_effect=OSError("test")):
            actor._enqueue_inventory(
                NS(keys=[key], removed=False, tier=NS(name="LOCAL_G2"))
            )
        self.step(poll=True)
        self.assertEqual(self.m._local_ready, {key})
        self.m.take_events()
        self.step(poll=True)


if __name__ == "__main__":
    unittest.main()
