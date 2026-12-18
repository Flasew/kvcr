# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU checks of scheduling, TP worker submission, claims and DMA eligibility."""

import os
import pickle
import unittest
from concurrent.futures import Future
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import check_single_fence as fixtures
import numpy as np
from gd35.early_readers import certify
from gd35.jobs import IOJob
from gd35.worker import DirectGuardWorker, DirectIOActor


class History(unittest.TestCase):
    def setUp(self):
        cache = NS(get_block_ids=lambda key: ([key, key + 1],))
        self.connector = NS(_kv_cache_manager=cache)
        self.scheduler = NS(
            kv_cache_manager=cache,
            kv_cache_config=NS(hisparse_host_num_blocks=None, kv_cache_groups=[0]),
            current_step=0,
            sched_step_seq=0,
            processed_step_seq=0,
            defer_block_free=True,
            defer_async_loads=False,
        )

    def run_step(self, page, *, done, target=3, zero=None, copies=None, shared=True):
        s = self.scheduler
        s.current_step += 1
        s.processed_step_seq = done
        out = NS(
            num_scheduled_tokens={page: 1} if page else {},
            total_num_scheduled_tokens=int(bool(page)),
            new_block_ids_to_zero=zero,
            kv_cache_block_copies=copies,
        )
        m = NS(
            _gd35_async=(9,),
            _gd35_readers=shared,
            load_jobs={9: NS(dst_spec=NS(block_ids=np.array([target])))},
        )
        certify(s, self.connector, out, m)
        s.sched_step_seq += int(bool(page))
        return getattr(pickle.loads(pickle.dumps(m)), "_gd35_reader_seq", None)

    def test_input_gate_keeps_overlap_with_all_unretired_prefills(self):
        self.connector._input_gate = True

        def step(work, done):
            s = self.scheduler
            s.current_step += 1
            s.processed_step_seq = done
            out = NS(
                num_scheduled_tokens={42: work} if work else {},
                total_num_scheduled_tokens=work,
                new_block_ids_to_zero=None,
                kv_cache_block_copies=[],
            )
            meta = NS(
                _gd35_async=(9,),
                _gd35_readers=True,
                _gd35_gate_inputs=work == 1,
                load_jobs={9: NS(dst_spec=NS(block_ids=np.array([3])))},
            )
            certify(s, self.connector, out, meta)
            s.sched_step_seq += int(bool(work))
            if done and work:
                self.assertEqual(meta._gd35_reader_seq, (s.sched_step_seq, done))
            return meta._gd35_gate_inputs

        self.assertFalse(step(5, 0))
        self.assertTrue(step(1, 1))
        self.assertFalse(step(4096, 1))
        self.assertFalse(step(0, 2))
        self.assertFalse(step(1, 2))
        self.assertFalse(step(1, 2))
        self.assertTrue(step(1, 3))

    def test_current_and_prior_live_pages_expire_on_processed_sequence(self):
        self.assertIsNone(self.run_step(1, done=0))
        self.assertIsNone(self.run_step(2, done=1))
        self.assertIsNone(self.run_step(4, done=1))
        self.assertIsNone(self.run_step(8, done=1))
        self.assertEqual(self.run_step(9, done=2), (5, 2))
        self.assertEqual(set(self.scheduler._gd35_history[-1]), {3, 4, 5})

    def test_idle_coalesces_zeroing_and_copy_pages_until_next_retirement(self):
        self.run_step(20, done=0)
        self.run_step(0, done=1, zero=[3])
        self.run_step(0, done=1, copies=[NS(src_block_id=7, dst_block_id=8)])
        self.assertIsNone(self.run_step(1, done=1))
        self.assertIsNone(self.run_step(1, done=1, target=7))
        self.assertIsNone(self.run_step(1, done=1, target=8))
        self.assertEqual(self.run_step(1, done=2), (5, 2))
        self.assertIsNone(self.run_step(1, done=4, zero=[3]))
        self.assertIsNone(
            self.run_step(1, done=5, copies=[NS(src_block_id=4, dst_block_id=3)])
        )

    def test_require_complete_history_and_eligible_shared_batch(self):
        self.run_step(1, done=0)
        self.assertIsNone(self.run_step(1, done=1, shared=False))
        self.assertEqual(self.run_step(1, done=2), (3, 2))
        self.scheduler.current_step += 1
        self.assertIsNone(self.run_step(1, done=3))
        self.assertIsNone(self.run_step(1, done=4))

    def test_hisparse_and_missing_fences_fall_back(self):
        self.run_step(1, done=0)
        self.scheduler.kv_cache_config.hisparse_host_num_blocks = 100
        self.assertIsNone(self.run_step(1, done=1))
        self.scheduler.kv_cache_config.hisparse_host_num_blocks = None
        self.scheduler.defer_block_free = False
        self.assertIsNone(self.run_step(1, done=2))


class LazyHistory(History):
    def setUp(self):
        super().setUp()
        self.connector._lazy_tables = True

    def test_snapshot_retained_as_list(self):
        self.run_step(41, done=0)
        touched, tables = self.scheduler._gd35_history[3][1]
        self.assertEqual(touched, set())
        self.assertEqual(tables, [[41, 42]])
        self.assertIsNone(self.run_step(11, done=0, target=42))


class Worker(unittest.TestCase):
    key = b"\x00abcd"

    def setUp(self):
        self.cfg = NS(parallel=NS(rank=0), extra_config={"direct_mla_single": True})
        layout = NS(
            labels=["kv"],
            page_bytes=64,
            device_index=0,
            map_indices=lambda keys, _: {self.key: 10},
        )
        self.actor = a = DirectIOActor(self.cfg, layout, visibility=Mock())
        a.is_alive = lambda: True
        a.readers = Mock()
        a.executor = Mock()
        a.executor.submit.return_value = Future()
        a.client = Mock()
        a.client.fetch.return_value = 10
        self.worker = w = object.__new__(DirectGuardWorker)
        w.actor = a
        w.config = self.cfg
        w.layout = layout
        w._active = set()
        w._finished = {}
        w.use_readers = True
        w.reader_meta = NS(load_jobs={7: NS(dst_spec=NS(block_ids=np.array([10])))})
        self.spec = NS(keys=(self.key,), request_id="R", hint=None)
        self.event = Mock()
        self.event.query.return_value = False
        self.make_event = self.enterContext(
            patch("torch.cuda.Event", return_value=self.event)
        )

    def launch(self):
        a = self.actor
        self.worker.submit_load(7, self.spec, None)
        a._ingest()
        a._launch()
        a.client.fetch.assert_called_once_with([self.key], expected_layout=["kv"])
        ref = NS(label="kv", element_index=9, end_point_name=a.agent)
        result = NS(success=True, descriptors=[ref], release_handle=2)
        a.client.poll_completed.return_value = [(10, {self.key: result})]
        a._poll()
        a.client.poll_completed.return_value = []
        a.client.release.assert_not_called()

    def test_claims_only_without_proof(self):
        self.launch()
        self.event.record.assert_called_once()
        self.actor.executor.submit.assert_not_called()
        self.event.query.return_value = True
        self.actor._poll()
        self.actor.executor.submit.assert_called_once()

    @patch.dict(os.environ, D35_PEER_READERS="1", D35_N196="prefetch")
    def test_peer_claim_binds_once_then_waits_for_gpu_reservation(self):
        self.spec.hint = {"peer": True}
        with self.assertRaisesRegex(RuntimeError, "Invalid shared reader"):
            self.worker.submit_load(7, self.spec, None)
        self.worker.reader_meta._gd35_peer_readers = True
        a = self.actor
        a._submit_hint = Mock()
        self.worker.submit_load(7, self.spec, None)
        a._ingest()
        with patch("gd35.worker.rank_hint", return_value="rank0"):
            a._launch()
            a._launch()
        a._submit_hint.assert_called_once_with("rank0", "R")
        a.client.fetch.assert_called_once_with(
            [self.key], request_id="R", expected_layout=["kv"]
        )
        ref = NS(label="kv", element_index=9, end_point_name=a.agent)
        result = NS(success=True, descriptors=[ref], release_handle=2)
        a.client.poll_completed.return_value = [(10, {self.key: result})]
        a._poll()
        a.executor.submit.assert_not_called()
        a.client.release.assert_not_called()
        self.event.query.return_value = True
        a.client.poll_completed.return_value = []
        a._poll()
        a.executor.submit.assert_called_once()

    def test_omit_event_only_with_proof_keep_hazards(self):
        self.worker.reader_meta._gd35_reader_seq = (3, 1)
        self.actor.hazards.active[3] = {10}
        self.launch()
        self.make_event.assert_not_called()
        self.actor.executor.submit.assert_not_called()
        self.actor.hazards.active.clear()
        self.actor._poll()
        self.actor.executor.submit.assert_called_once()

    def test_missing_input_marker_rejected_before_claim(self):
        meta = self.worker.reader_meta
        meta._gd35_reader_seq = (3, 1)
        meta._gd35_submit_phase = "sample"
        meta._gd35_gate_inputs = True
        with self.assertRaisesRegex(RuntimeError, "Invalid gated"):
            self.worker.submit_load(7, self.spec, None)
        self.assertTrue(self.actor.incoming.empty())
        self.actor.client.fetch.assert_not_called()

    def test_gate_failure_retains_claim_and_reservation(self):
        meta = self.worker.reader_meta
        meta._gd35_reader_seq = (3, 1)
        meta._gd35_submit_phase = "sample"
        meta._gd35_gate_inputs = True
        self.worker.input_event = self.event
        self.launch()
        result = self.actor.executor.submit.return_value
        result.set_exception(RuntimeError("input marker"))
        with self.assertRaisesRegex(RuntimeError, "input marker"):
            self.actor._poll()
        self.actor.client.release.assert_not_called()
        self.assertTrue(self.actor.completed.empty())
        self.assertEqual(self.actor.jobs[7].claims, {2})
        self.assertEqual(self.worker._active, {7})

    def test_input_marker_only_passed_to_reader(self):
        meta = self.worker.reader_meta
        meta._gd35_reader_seq = (3, 1)
        meta._gd35_submit_phase = "sample"
        meta._gd35_gate_inputs = True
        self.worker.input_event = self.event
        self.launch()
        self.actor.executor.submit.assert_called_once()
        gate = self.actor.executor.submit.call_args.kwargs["input_gate"]
        self.assertIs(gate.event, self.event)
        self.event.synchronize.assert_not_called()
        gate.wait()
        self.event.synchronize.assert_called_once()
        result = self.actor.executor.submit.return_value
        result.set_result(True)
        self.actor.client.release.return_value = [(2, True)]
        with patch("builtins.print") as log:
            self.actor._poll()
        self.actor.client.release.assert_called_once_with([2])
        import json

        report = json.loads(log.call_args.args[1])
        self.assertLessEqual(report["submit_ns"], report["input_wait_start_ns"])
        self.assertLessEqual(
            report["input_wait_start_ns"], report["input_wait_done_ns"]
        )
        self.assertLessEqual(
            report["input_wait_done_ns"], report["cleanup_complete_ns"]
        )

    def test_offset_holds_claims_without_new_work_or_blocking(self):
        meta = self.worker.reader_meta
        meta._gd35_reader_seq = (3, 1)
        meta._gd35_submit_phase = "sample"
        meta._gd35_reader_offset_us = 5000
        with patch("gd35.worker.time.monotonic_ns", return_value=0) as clock:
            self.launch()
            job = self.actor.jobs[7]
            self.assertEqual(job._earliest_exchange_ns, job.submitted_ns + 5000000)
            clock.return_value = job._earliest_exchange_ns - 1
            self.actor._poll()
            self.actor.executor.submit.assert_not_called()
            self.actor.client.release.assert_not_called()
            self.assertTrue(self.actor.completed.empty())
            clock.return_value += 1
            self.actor._poll()
            self.actor.executor.submit.assert_called_once()
            self.assertEqual(job._exchange_enqueue_ns, clock.return_value)
            self.actor.client.release.assert_not_called()

    def test_mismatch_between_physical_and_certified_pages(self):
        self.worker.reader_meta._gd35_reader_seq = (3, 1)
        self.worker.reader_meta.load_jobs[7].dst_spec.block_ids[0] = 9
        with self.assertRaisesRegex(RuntimeError, "certified GPU pages"):
            self.worker.submit_load(7, self.spec, None)
        self.assertTrue(self.actor.incoming.empty())

    def test_disallow_live_transfer_alias(self):
        self.actor.jobs[5] = IOJob(
            5, "store", "s", {self.key: 10}, self.event, None, 64
        )
        self.worker.reader_meta._gd35_reader_seq = (3, 1)
        self.worker.submit_load(7, self.spec, None)
        with self.assertRaisesRegex(RuntimeError, "aliases"):
            self.actor._ingest()

    @patch.dict(os.environ, D35_READERS="1", D35_EARLY_READERS="1")
    def test_native_flush_before_early_claims(self):
        f = fixtures.FenceTest()
        f.setUp()
        jobs = f.metadata()
        for job in jobs.load_jobs.values():
            job.src_spec.hint = None
        m = f.dispatch(jobs)
        m._gd35_reader_seq = (3, 1)
        m.jobs_to_flush = {2}

        def wait(ids):
            self.assertEqual(ids, {2})
            self.assertIsNone(f.worker.reader_meta)
            f.trace.append("flushed")

        def load(job, *args):
            self.assertIs(f.worker.reader_meta, m)
            f.trace.append(job)
            return True

        f.worker.submit_load = load
        f.worker.wait = wait
        f.connector.handle_preemptions(m)
        self.assertEqual(f.trace, [2, "flushed", *f.loads])
        self.assertIsNone(f.worker.reader_meta)


if __name__ == "__main__":
    unittest.main()
