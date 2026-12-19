# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU model of the pinned vLLM bridge, Guard worker, waiter and actor."""

import json
import os
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace as NS
from unittest.mock import Mock, call, patch

import check_pack_once as packed
import check_store_handoff as handoff
import check_store_wake as wake


class Shared(unittest.TestCase):
    meta = staticmethod(handoff.StoreHandoff.meta)

    def setUp(self):
        self.enterContext(patch.dict(os.environ, D35_IDLE_POLL="1", D35_STORE_WAKE="1"))
        handoff.StoreHandoff.setUp(self)
        self.enterContext(patch.dict(os.environ, D35_STORE_HANDOFF="0"))
        self.connector._enable_shared_store_event()
        self.stream.return_value = NS(cuda_stream=23, device=NS(index=0))
        self.events = [wake.Fence() for _ in range(5)]
        self.make_event.side_effect = self.events
        self.addCleanup(self.actor.store_waiter.shutdown)
        self.addCleanup(self.release)
        self.woke = threading.Event()
        self.actor.wakeup.set = Mock(side_effect=self.woke.set)
        self.log = self.enterContext(patch("builtins.print"))

    def release(self):
        for event in self.events:
            event.ready.set()

    def send(self, *jobs, immediate=None):
        c = self.connector
        c._connector_metadata = self.meta(*jobs)
        c.wait_for_save()
        self.assertEqual(
            [r[0] for r in self.bridge._unsubmitted_store_jobs], list(jobs)
        )
        c.handle_preemptions(immediate or self.meta())
        self.assertFalse(self.bridge._unsubmitted_store_jobs)
        self.assertIsNone(self.worker._store_dispatch)
        self.actor._ingest()
        return self.actor

    def test_prior_exchange_then_one_record_before_both_publications(self):
        c, a = self.connector, self.actor
        c._previous_exchange = {88}
        trace = []

        def record(stream):
            self.events[0].recorded = True
            trace.append(("record", stream.cuda_stream))

        self.events[0].record = record
        original = a.incoming.put

        def put(job, timeout):
            self.assertTrue(job.ready_event.recorded)
            trace.append(("enqueue", job.job_id))
            original(job, timeout=timeout)

        a.incoming.put = put
        self.worker.wait = lambda ids: trace.append(("wait", ids))
        a.wakeup.set = lambda: trace.append(("wake", set(self.worker._active)))
        self.stream.side_effect = [
            NS(cuda_stream=23, device=NS(index=0)) for _ in range(2)
        ]
        self.send(8, 3)
        self.assertEqual(
            trace,
            [
                ("wait", {88}),
                ("record", 23),
                ("enqueue", 8),
                ("enqueue", 3),
                ("wake", {3, 8}),
            ],
        )
        self.assertIsNone(c._previous_exchange)
        self.make_event.assert_called_once_with(blocking=True)
        self.assertEqual(list(a.jobs), [8, 3])
        self.assertIs(a.jobs[8].ready_event, a.jobs[3].ready_event)

    def test_wait_once_query_before_deposit_hazards_and_native_ack(self):
        a = self.send(1, 2)
        self.woke.clear()
        a._launch()
        f = self.events[0]
        self.assertTrue(f.started.wait(2))
        self.assertNotEqual(f.thread, threading.get_ident())
        self.assertEqual(set(a._store_waits), {1, 2})
        self.assertIs(a._store_waits[1], a._store_waits[2])
        self.assertEqual(f.calls, 1)
        a.client.deposit.assert_not_called()
        self.assertTrue(a.completed.empty())
        f.ready.set()
        self.assertTrue(self.woke.wait(2))
        self.assertEqual(a.wakeup.set.call_count, 2)
        a._launch()
        self.assertEqual(f.calls, 3)
        self.assertFalse(a._store_waits)
        self.assertEqual(a.client.deposit.call_count, 2)
        keys = [self.meta(i).store_jobs[i].dst_spec.keys[0] for i in (1, 2)]
        for i, row in enumerate(a.client.deposit.call_args_list):
            self.assertEqual(list(row.args[0]), [keys[i]])
            self.assertEqual(row.args[0][keys[i]][0].element_index, i + 1)
        a.hazards.active[72] = {1}
        a.client.poll_completed.return_value = [
            (101, {keys[0]: NS(success=True)}),
            (102, {keys[1]: NS(success=False)}),
        ]
        a._poll()
        self.assertEqual(list(a.jobs), [1])
        self.assertEqual(a.completed.qsize(), 1)
        a.hazards.active.clear()
        a.client.poll_completed.return_value = []
        a._poll()
        rows = [
            json.loads(m.args[1])
            for m in self.log.call_args_list
            if m.args[0] == "DIRECT_JOB"
        ]
        self.assertEqual(
            [
                (
                    r["job_id"],
                    r["store_event_first"],
                    r["store_event_jobs"],
                    r["store_wait_launched"],
                )
                for r in rows
            ],
            [(2, 1, 2, False), (1, 1, 2, True)],
        )
        self.connector.handle_preemptions(self.meta(flush={1, 2}))
        self.assertFalse(self.worker._active)
        api = self.bridge._connector_worker_meta
        api.mark_completed.assert_not_called()
        for _ in range(2):
            self.assertEqual(self.bridge.get_finished({"1"}), (set(), set()))
        self.assertEqual(
            api.mark_completed.call_args_list, [call(2, success=False), call(1)]
        )

    def test_late_job_must_observe_failed_wait_even_when_event_queries_ready(self):
        a = self.send(1, 2)
        self.assertFalse(a._store_ready(a.jobs[1]))
        f = self.events[0]
        self.assertTrue(f.started.wait(2))
        f.failure = RuntimeError("injected CUDA failure")
        f.ready.set()
        with self.assertRaisesRegex(RuntimeError, "injected CUDA"):
            a._store_waits[1].result(2)
        for i in (2, 1):
            with self.assertRaisesRegex(RuntimeError, "injected CUDA"):
                a._store_ready(a.jobs[i])
        self.assertEqual(f.calls, 1)
        a.client.deposit.assert_not_called()
        self.assertTrue(a.completed.empty())
        self.assertEqual(self.worker._active, {1, 2})

    def test_spurious_wakeup_and_incomplete_event(self):
        a = self.send(1, 2)
        a._launch()
        a.wakeup.set()
        a._launch()
        a.client.deposit.assert_not_called()
        self.events[0].ready.set()
        a._store_waits[1].result(2)
        self.events[0].ready.clear()
        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            a._launch()
        a.client.deposit.assert_not_called()

    def test_fast_path_ready_no_wait_and_no_reuse_between_dispatches(self):
        self.release()
        a = self.send(1, 2)
        self.send(3, 4)
        self.assertEqual(self.make_event.call_count, 2)
        self.assertIsNot(a.jobs[1].ready_event, a.jobs[3].ready_event)
        self.assertIs(a.jobs[3].ready_event, a.jobs[4].ready_event)
        a.client.deposit.side_effect = range(10, 14)
        a._launch()
        self.assertEqual(a.client.deposit.call_count, 4)
        self.assertFalse(a._store_waits)
        self.assertFalse(any(f.started.is_set() for f in self.events))

    def test_partial_error_retains_and_wakes_valid_prefix(self):
        self.stream.side_effect = [
            self.stream.return_value,
            NS(cuda_stream=24, device=NS(index=0)),
        ]
        with self.assertRaisesRegex(RuntimeError, "stream changed"):
            self.send(1, 2)
        self.assertIsNone(self.worker._store_dispatch)
        self.assertEqual(self.worker._active, {1})
        self.actor.wakeup.set.assert_called_once_with()
        self.actor._ingest()
        self.assertEqual(list(self.actor.jobs), [1])
        self.assertTrue(self.actor.completed.empty())
        self.actor.client.deposit.assert_not_called()
        self.assertFalse(self.bridge._unsubmitted_store_jobs)
        self.release()
        a = self.actor
        a._poll()
        a._launch()
        key = next(iter(a.client.deposit.call_args.args[0]))
        a.client.poll_completed.return_value = [(101, {key: NS(success=True)})]
        a._poll()
        a.client.poll_completed.return_value = []
        self.bridge.get_finished(set())
        self.assertFalse(self.worker._active)
        self.bridge._connector_worker_meta.mark_completed.assert_called_once_with(1)
        self.stream.side_effect = None
        with self.assertRaisesRegex(RuntimeError, "Cannot resume"):
            self.connector.handle_preemptions(self.meta())
        with self.assertRaisesRegex(RuntimeError, "Cannot resume"):
            self.connector.wait_for_save()
        a.client.deposit.assert_called_once()
        self.assertTrue(a.incoming.empty())

    def test_changed_source_queue_is_fatal(self):
        rows = [
            (i, e.src_spec, e.dst_spec) for i, e in self.meta(1, 2).store_jobs.items()
        ]

        def replace(_):
            jid, _, dst = rows[0]
            rows[0] = (jid, NS(page=3), dst)
            self.worker.submit_store(*rows[0])

        with self.assertRaisesRegex(RuntimeError, "queue changed"):
            self.worker.submit_deferred_stores(rows, replace, self.meta())
        self.make_event.assert_not_called()
        self.assertFalse(self.worker._active)
        self.actor.wakeup.set.assert_not_called()

    def test_record_failure_never_published(self):
        self.events[0].record = Mock(side_effect=RuntimeError("record failed"))
        with self.assertRaisesRegex(RuntimeError, "record failed"):
            self.send(1, 2)
        self.assertIsNone(self.worker._store_dispatch)
        self.assertFalse(self.worker._active)
        self.assertTrue(self.actor.incoming.empty())
        self.actor.wakeup.set.assert_not_called()

    def test_wrong_device_before_publication(self):
        self.stream.return_value.device.index = 1
        with self.assertRaisesRegex(RuntimeError, "identity or device"):
            self.send(1, 2)
        self.make_event.assert_not_called()
        self.assertIsNone(self.worker._store_dispatch)
        self.assertFalse(self.worker._active)
        self.actor.wakeup.set.assert_not_called()

    def test_immediate_flush_is_fully_native(self):
        self.worker.wait = Mock()
        immediate = self.meta(3, 4, flush={3})
        a = self.send(1, 2, immediate=immediate)
        self.assertEqual(list(a.jobs), [1, 2, 3])
        self.assertEqual(list(immediate.store_jobs), [4])
        self.worker.wait.assert_called_once_with({3})
        self.assertEqual(self.make_event.call_args_list, [call(blocking=True)] * 3)
        self.assertEqual(a.wakeup.set.call_count, 3)
        self.assertEqual(len({j.ready_event for j in a.jobs.values()}), 3)

    def test_queue_pressure_retains_native_notifications(self):
        self.actor.incoming.maxsize = 2
        a = self.send(1, 2)
        self.assertEqual(self.make_event.call_count, 2)
        self.assertEqual(a.wakeup.set.call_count, 2)

    def test_single_and_disabled_native_paths(self):
        self.send(1)
        self.connector._shared_store_event = False
        self.send(2, 3)
        self.assertEqual(self.make_event.call_count, 3)
        self.assertEqual(self.actor.wakeup.set.call_count, 3)

    def test_mismatched_dispatch_and_reentrancy(self):
        w = self.worker
        rows = [
            (jid, e.src_spec, e.dst_spec)
            for jid, e in self.meta(1, 2).store_jobs.items()
        ]
        jid, src, dst = rows[0]
        for callback, reason in [
            (lambda _: w.submit_store(2, src, dst), "identity"),
            (lambda _: w.submit_store(jid, src, NS(**vars(dst))), "identity"),
            (lambda _: w._submit(1, "load", dst, src), "Interleaved"),
            (lambda _: w.submit_deferred_stores(rows, None, self.meta()), "Invalid"),
            (lambda _: None, "Incomplete"),
        ]:
            with self.assertRaisesRegex(RuntimeError, reason):
                w.submit_deferred_stores(rows, callback, self.meta())
            self.assertIsNone(w._store_dispatch)
        with (
            ThreadPoolExecutor(max_workers=1) as pool,
            self.assertRaisesRegex(RuntimeError, "Interleaved"),
        ):
            w.submit_deferred_stores(
                rows,
                lambda _: pool.submit(w.submit_store, 1, src, dst).result(2),
                self.meta(),
            )
        self.assertFalse(w._active)
        self.make_event.assert_not_called()
        self.actor.wakeup.set.assert_not_called()

    def test_fail_closed_configuration(self):
        for name, value in (
            ("D35_IDLE_POLL", "0"),
            ("D35_STORE_WAKE", "0"),
            ("D35_STORE_HANDOFF", "1"),
            ("D35_ROLE", "p"),
        ):
            with patch.dict(os.environ, {name: value}), self.assertRaises(ValueError):
                self.connector._enable_shared_store_event()
        self.bridge._is_store_writer = False
        self.connector.wait_for_save()
        self.assertFalse(self.bridge._unsubmitted_store_jobs)
        self.connector.handle_preemptions(self.meta())
        self.make_event.assert_not_called()

    def test_packed_store_validation_and_owner(self):
        w = self.worker
        layout = packed.layout()
        layout.device_index = 0
        layout.page_bytes = 4096
        w.layout = layout
        w._pack_once = True
        w._packed_stores = 0
        meta = self.meta(1, 2, 3)
        for i, e in meta.store_jobs.items():
            e.src_spec = packed.pointers(layout, [i])
            e.dst_spec.keys = (bytes([i, 1 if i == 1 else 0]) + bytes(4),)
        meta.store_jobs[3].src_spec.ptrs[0] += 1
        self.connector._connector_metadata = meta
        self.connector.wait_for_save()
        with self.assertRaises(ValueError):
            self.connector.handle_preemptions(self.meta())
        a = self.actor
        a._ingest()
        self.assertEqual(w._packed_stores, 2)
        self.assertEqual(w._active, {1, 2})
        self.assertEqual(a.jobs[1].mapping, {})
        self.assertEqual(a.jobs[2].mapping, {meta.store_jobs[2].dst_spec.keys[0]: 2})
        self.assertIs(a.jobs[1].ready_event, a.jobs[2].ready_event)
        a.wakeup.set.assert_called_once_with()
        a._poll()
        self.assertEqual(a.completed.get_nowait().job_id, 1)
        self.assertEqual(list(a.jobs), [2])
        a.client.deposit.assert_not_called()

    def test_option_reaches_real_connector_constructor_and_defaults_off(self):
        def init(connector, config, role, cache):
            connector._kv_transfer_config = self.connector._kv_transfer_config
            connector._vllm_config = self.connector._vllm_config
            connector.connector_scheduler = None

        cls = type(self.connector)
        with patch.object(handoff.fixtures.Base, "__init__", init):
            self.assertFalse(cls(None, None, None)._shared_store_event)
            with patch.dict(os.environ, D35_SHARED_STORE_EVENT="1"):
                self.assertTrue(cls(None, None, None)._shared_store_event)
                self.connector._vllm_config.speculative_config = object()
                with self.assertRaisesRegex(ValueError, "single-copy"):
                    cls(None, None, None)

    def test_mutated_event_is_fatal(self):
        a = self.send(1, 2)
        a.jobs[1].ready_event = self.events[1]
        with self.assertRaisesRegex(RuntimeError, "fence changed"):
            a._launch()
        a.client.deposit.assert_not_called()
        self.assertTrue(a.completed.empty())

    def begin_idle_wait(self):
        # Real eventfd and actor thread. No mock scheduling or CUDA device.
        a = self.actor
        del a.is_alive
        del a.wakeup.set
        a.endpoint = "inproc://shared-store-shutdown"
        a.device_setup = lambda: None
        a.client = wake.idle.client()
        a.client_factory = lambda _: a.client
        self.enterContext(patch("gd35.worker.Fanout"))
        self.enterContext(patch.object(wake.idle.IdlePoll, "max_idle_ms", 5000))
        pending = []

        def deposit(refs, expected_layout):
            (key,) = refs
            jid = key[-1]
            pending.append((jid, {key: NS(success=True)}))
            return jid

        a.client.deposit = Mock(side_effect=deposit)

        def poll_completed():
            done = pending.copy()
            pending.clear()
            return done

        a.client.poll_completed = poll_completed
        asleep = threading.Event()
        wait_idle = a.idle_poll.wait_idle

        def wait(client, **kwargs):
            if len(a._store_waits) == 2 and not a.wakeup.is_set():
                asleep.set()
            wait_idle(client, **kwargs)

        a.idle_poll.wait_idle = wait
        a.start()

        def stop():
            self.release()
            a.stop_requested.set()
            a.wakeup.set()
            a.join(2)
            self.assertFalse(a.is_alive())

        self.addCleanup(stop)
        self.assertTrue(a.ready.wait(2))
        self.assertIsNone(a.error)
        self.connector.wait_for_save()
        self.connector.handle_preemptions(self.meta())
        f = self.events[0]
        self.assertTrue(f.started.wait(2))
        self.assertNotIn(f.thread, (a.ident, threading.get_ident()))
        self.assertTrue(asleep.wait(2))
        a.client.deposit.assert_not_called()
        self.assertIs(a._store_waits[1], a._store_waits[2])
        return a, f, asleep

    def test_real_idle_actor_wait_failure_retains_both_jobs(self):
        a, f, _ = self.begin_idle_wait()
        f.failure = RuntimeError("failed CUDA synchronize")
        f.ready.set()
        a.join(2)
        self.assertFalse(a.is_alive())
        with self.assertRaisesRegex(RuntimeError, "failed CUDA synchronize"):
            self.worker.get_finished()
        self.assertEqual(self.worker._active, {1, 2})
        self.assertTrue(a.completed.empty())
        a.client.deposit.assert_not_called()
        self.bridge._connector_worker_meta.mark_completed.assert_not_called()

    def test_real_idle_actor_one_waiter_during_shutdown(self):
        a, f, asleep = self.begin_idle_wait()
        asleep.clear()
        a.stop_requested.set()
        a.wakeup.set()
        self.assertTrue(asleep.wait(2))
        self.assertTrue(a.completed.empty())
        f.ready.set()
        a.join(2)
        self.assertFalse(a.is_alive())
        self.assertIsNone(a.error)
        self.assertTrue(a.quiescent)
        self.assertEqual(a.client.deposit.call_count, 2)
        self.assertEqual(f.calls, 3)
        self.assertFalse(a._store_waits)
        self.assertEqual([r.job_id for r in self.worker.get_finished()], [1, 2])
        self.assertFalse(self.worker._active)


if __name__ == "__main__":
    unittest.main(verbosity=2)
