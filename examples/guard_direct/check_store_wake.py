# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise store fences with a real actor, eventfd, and controllable CUDA events."""

import json
import os
import threading
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, call, patch

import check_idle_poll as idle
from gd35.worker import DirectGuardWorker, DirectIOActor


class Fence:
    def __init__(self):
        self.started = threading.Event()
        self.ready = threading.Event()
        self.calls = 0
        self.recorded = False
        self.failure = None

    def record(self, stream):
        self.recorded = True

    def query(self):
        if not self.recorded:
            raise AssertionError("unrecorded event")
        self.calls += 1
        return self.ready.is_set()

    def synchronize(self):
        self.thread = threading.get_ident()
        self.started.set()
        if not self.ready.wait(5):
            raise TimeoutError("test fence was never signalled")
        if self.failure:
            raise self.failure


class StoreWake(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, D35_IDLE_POLL="1", D35_STORE_WAKE="1"))
        self.enterContext(patch.object(idle.IdlePoll, "max_idle_ms", 5000))
        self.log = self.enterContext(patch("builtins.print"))
        self.fences = [Fence(), Fence()]
        self.events = self.enterContext(
            patch("torch.cuda.Event", side_effect=self.fences)
        )
        self.enterContext(patch("torch.cuda.current_stream", return_value="model"))
        self.client = idle.client()
        self.sent = set()
        self.client.deposit = Mock(return_value=10)
        self.client.deliver = Mock(return_value=20)
        self.cfg = NS(parallel=NS(rank=0), extra_config={})
        self.layout = NS(
            labels=["kv"],
            device_index=0,
            page_bytes=64,
            map_indices=lambda keys, page: {keys[0]: page},
        )
        self.spec = NS(keys=[bytes(5)], request_id="store")

    def start(self):
        a = self.actor = DirectIOActor(
            self.cfg,
            self.layout,
            visibility=Mock(),
            client_factory=lambda _: self.client,
            device_setup=lambda: None,
            endpoint="inproc://guard-store-wake",
        )
        w = self.worker = object.__new__(DirectGuardWorker)
        w.actor, w.config, w.layout = a, self.cfg, self.layout
        w._active, w._finished = set(), {}
        self.addCleanup(self.close_actor)
        a.start()
        self.assertTrue(a.ready.wait(2))
        self.assertIsNone(a.error)

    def close_actor(self):
        for f in self.fences:
            f.ready.set()
        self.actor.stop_requested.set()
        self.actor.wakeup.set()
        self.actor.join(2)
        self.assertFalse(self.actor.is_alive())

    def test_requires_idle_and_preserves_default(self):
        with (
            patch.dict(os.environ, D35_IDLE_POLL="0"),
            self.assertRaisesRegex(ValueError, "D35_IDLE_POLL"),
        ):
            DirectIOActor(self.cfg, self.layout)
        with patch.dict(os.environ, D35_STORE_WAKE="0"):
            self.start()
            self.assertIsNone(self.actor.store_waiter)
            self.fences[0].ready.set()
            self.client.poll_completed = self.reply
            self.worker.submit_store(1, 7, self.spec)
            self.assertTrue(self.actor.completed.get(timeout=2).success)
            self.events.assert_called_once_with()
            self.assertFalse(self.fences[0].started.is_set())

    def reply(self):
        result = []
        for op in (self.client.deposit, self.client.deliver):
            if op.called and op.return_value not in self.sent:
                self.sent.add(op.return_value)
                result.append((op.return_value, {bytes(5): NS(success=True)}))
        return result

    def test_sleeping_store_allows_load_and_wakes_for_drain(self):
        self.client.poll_completed = self.reply
        self.start()
        a, w = self.actor, self.worker
        store, load = self.fences
        load.ready.set()
        sleeping = threading.Event()
        wait = a.idle_poll.wait_idle

        def covered(client):
            if a._store_waits and not a.wakeup.is_set():
                sleeping.set()
            wait(client)

        a.idle_poll.wait_idle = covered
        w.submit_store(1, 7, self.spec)
        self.assertTrue(store.started.wait(2))
        self.assertNotEqual(a.ident, store.thread)
        self.assertTrue(sleeping.wait(2))
        self.client.deposit.assert_not_called()
        sleeping.clear()
        w.submit_load(2, NS(keys=[bytes(5)], request_id="load"), 17)
        self.assertEqual(a.completed.get(timeout=2).job_id, 2)
        self.assertTrue(sleeping.wait(2))
        self.assertEqual(store.calls, 1)
        self.assertFalse(load.started.is_set())
        self.events.assert_has_calls([call(blocking=True), call()])
        self.client.deposit.assert_not_called()
        # Stop cannot discard a store or spin while its GPU work is pending.
        sleeping.clear()
        a.stop_requested.set()
        a.wakeup.set()
        self.assertTrue(sleeping.wait(2))
        store.ready.set()
        self.assertEqual(a.completed.get(timeout=2).job_id, 1)
        a.join(2)
        self.assertTrue(a.quiescent)
        self.assertFalse(a._store_waits)
        self.assertEqual(store.calls, 2)
        self.client.deposit.assert_called_once()
        receipts = [
            json.loads(c.args[1])
            for c in self.log.call_args_list
            if c.args[0] == "DIRECT_JOB"
        ]
        self.assertEqual([r["job_id"] for r in receipts], [2, 1])
        self.assertTrue(receipts[1]["store_waited"])
        self.assertNotIn("store_wake", receipts[0])

    def test_failed_wait_never_deposits_or_acknowledges(self):
        self.start()
        store = self.fences[0]
        store.failure = RuntimeError("GPU synchronization failed")
        self.worker.submit_store(1, 7, self.spec)
        self.assertTrue(store.started.wait(2))
        store.ready.set()
        self.actor.join(2)
        with self.assertRaisesRegex(RuntimeError, "GPU synchronization failed"):
            self.worker.get_finished()
        self.assertEqual(self.worker._active, {1})
        self.client.deposit.assert_not_called()
        self.assertTrue(self.actor.completed.empty())

    def test_handoff_and_already_ready_keep_the_original_fence(self):
        self.client.poll_completed = self.reply
        self.start()
        self.worker.store_ready = Mock()
        store = self.fences[0]
        store.ready.set()
        self.worker.submit_store(1, 7, self.spec)
        self.assertTrue(self.actor.completed.get(timeout=2).success)
        self.worker.store_ready.wait.assert_called_once_with("model")
        self.events.assert_called_once_with(blocking=True)
        self.assertFalse(store.started.is_set())


if __name__ == "__main__":
    unittest.main()
