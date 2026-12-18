# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check the IO actor never parks behind unsignaled work."""

import os
import threading
import unittest
from concurrent.futures import Future
from types import SimpleNamespace as NS
from unittest.mock import patch

import check_idle_poll as idle


class WakeTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, D35_READER_WAKE="1"))
        self.a = idle.actor()
        self.a.client = idle.client()
        self.a.hazards = NS(active={})
        self.future = Future()
        self.job = NS(
            owner_slots={},
            exchanges=[self.future],
            ready_event=None,
            pending_keys=set(),
            batches={},
        )
        self.a.jobs[1] = self.job

    def test_requires_idle_poll(self):
        with self.assertRaisesRegex(ValueError, "D35_IDLE_POLL"):
            idle.actor(False)

    def test_all_callbacks_armed(self):
        a = self.a
        with patch.object(a.idle_poll, "wait_idle") as sleep:
            a._wait()
            sleep.assert_called_once_with(a.client, cap_ms=2)
            sleep.reset_mock()
            a._store_waits[2] = Future()
            a.jobs[2] = NS(owner_slots=None)
            a._wait()
            sleep.assert_called_once_with(a.client, cap_ms=2)
            a._store_waits.clear()
            self.assertEqual(a._reader_timeout(), 0)

    def test_unknown_or_active_work_keeps_cadence(self):
        a = self.a
        for bucket in (a._replies, a.incoming.queue):
            bucket.append(True)
            self.assertEqual(a._reader_timeout(), 0)
            bucket.pop()
        for bucket in (a.operation_jobs, a.hazards.active):
            bucket[3] = 1
            self.assertEqual(a._reader_timeout(), 0)
            bucket.pop(3)
        core = a.client._core
        pools = core._local_dram._pools
        for obj, attr in (
            (core, "_outstanding_operations"),
            (pools, "source_operations"),
        ):
            with patch.object(obj, attr, 1):
                self.assertEqual(a._reader_timeout(), 0)
        pools._source_state.completions.put(True)
        self.assertEqual(a._reader_timeout(), 0)
        pools._source_state.completions.get()
        self.future.set_result(True)
        self.assertEqual(a._reader_timeout(), 0)

    def test_offset_guard(self):
        a = self.a
        j = self.job
        j.exchanges = []
        self.assertEqual(a._reader_timeout(), 0)
        with patch("time.monotonic_ns", return_value=777):
            j._earliest_exchange_ns = 1800000
            self.assertEqual(a._reader_timeout(), 1)
            for attr, val in (
                ("pending_keys", {0}),
                ("ready_event", True),
                ("batches", {1: False}),
                ("owner_slots", None),
            ):
                with patch.object(j, attr, val):
                    self.assertEqual(a._reader_timeout(), 0)
            j._earliest_exchange_ns = 999999
            self.assertEqual(a._reader_timeout(), 0)

    def test_future_wakes_real_eventfd(self):
        a = self.a
        context = idle.zmq.Context()
        socket = context.socket(idle.zmq.ROUTER)
        try:
            a.idle_poll.open(socket)
            self.future.add_done_callback(lambda _: a.wakeup.set())
            poll = a.idle_poll._poller.poll
            seen = []

            def wake_and_poll(timeout):
                # The descriptor is armed before wait_idle enters poll.
                t = threading.Thread(target=self.future.set_result, args=(True,))
                t.start()
                try:
                    seen.extend(poll(timeout))
                    return seen
                finally:
                    t.join()

            with (
                patch.object(a.idle_poll, "max_idle_ms", 2000),
                patch.object(a.idle_poll._poller, "poll", side_effect=wake_and_poll),
            ):
                a.idle_poll.wait_idle(a.client, cap_ms=2000)
            self.assertTrue(a.wakeup.is_set())
            self.assertIn((a.idle_poll._fd, idle.zmq.POLLIN), seen)
        finally:
            a.idle_poll.close()
            socket.close()
            context.term()
