# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the Guard TP4 step fence with CPU queues and vLLM 0.35 source.

Run with VLLM_SOURCE_ROOT pointing at the directory containing vllm/.
This checks submission, waiting and result ownership. It cannot test NCCL.
"""

from __future__ import annotations

import ast
import os
import pickle
import queue
import sys
import unittest
from collections import OrderedDict
from concurrent.futures import Future
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import check_transport_stub as stub
import numpy as np
from gd35.jobs import DirectResult, ForwardGate, IOJob


def upstream(path, cls, *methods):
    """Load only the real worker-side methods, avoiding vLLM's GPU imports."""
    file = stub.VLLM_ROOT / stub.v1.replace(".", "/") / path
    module = ast.parse(file.read_text())
    (body,) = [
        c.body for c in module.body if isinstance(c, ast.ClassDef) and c.name == cls
    ]
    module.body = [
        m for m in body if isinstance(m, ast.FunctionDef) and m.name in methods
    ]
    assert {m.name for m in module.body} == set(methods)
    scope = {
        "OffloadingConnectorMetadata": NS,
        "SchedulerOutput": NS,
        "KVConnectorMetadata": NS,
        "GPULoadStoreSpec": NS,
        "resolve_device_pointers": lambda spec, _: spec,
    }
    exec(compile(module, str(file), "exec"), scope)
    return type(cls, (), {name: scope[name] for name in methods})


Base = upstream(
    "offloading_connector.py",
    "OffloadingConnector",
    "handle_preemptions",
    "start_load_kv",
    "build_connector_meta",
)
Bridge = upstream(
    "offloading/worker.py",
    "OffloadingConnectorWorker",
    "handle_preemptions",
    "start_kv_transfers",
    "get_finished",
    "take_failed_recving",
)
with patch.dict(
    sys.modules, {stub.v1 + ".offloading_connector": NS(OffloadingConnector=Base)}
):
    from gd35.connector import KVCRDirectGuardConnector


class FenceTest(unittest.TestCase):
    def setUp(self):
        self.trace = []
        self.failed = set()
        self.sync = set()
        self.loads = (7, 1, 5, 3)  # Four concurrent restores on one TP4 worker.
        self.worker = w = object.__new__(stub.worker.DirectGuardWorker)
        w.actor = NS(
            single=True,
            completed=queue.Queue(),
            error=None,
            is_alive=lambda: True,
            wakeup=Mock(),
        )
        w.layout = NS(device_index=0)
        w._active = set()
        w._finished = OrderedDict()
        w.submit_load = self.submit
        w.submit_store = self.submit
        w.wait = self.wait
        self.bridge = b = Bridge()
        b.worker = w
        b._load_jobs = {}
        b._unsubmitted_store_jobs = [(2, NS(), NS())]  # Previous step's deferred store.
        b._failed_recving = set()
        b._kv_caches = None
        b._connector_worker_meta = Mock()
        b._is_store_writer = True
        self.connector = object.__new__(KVCRDirectGuardConnector)
        self.connector.connector_worker = b

    def submit(self, job, src, dst, expedited=False):
        self.assertEqual(expedited, job in self.sync)
        self.trace.append(job)
        self.worker._active.add(job)
        return True

    def wait(self, ids):
        # Act as the completion queue only once every step load was submitted.
        # Reject a store wait before entering DirectGuardWorker's long timeout.
        self.assertTrue(ids and ids <= set(self.loads))
        self.assertEqual(self.trace[: 1 + len(self.loads)], [2, *self.loads])
        self.trace.append(set(ids))
        for job in reversed(self.loads):
            if job in ids and job in self.worker._active:
                failed = job in self.failed
                result = DirectResult(
                    job, not failed, 64, 0.1, "load", (42,) if failed else ()
                )
                self.worker.actor.completed.put(result)
        stub.worker.DirectGuardWorker.wait(self.worker, ids)

    def metadata(self):
        return NS(
            load_jobs={
                j: NS(
                    sync=j in self.sync,
                    req_id=str(j),
                    src_spec=NS(),
                    dst_spec=NS(block_ids=np.array([j])),
                )
                for j in self.loads
            },
            store_jobs={4: NS()},
            offloading_enabled=True,
            jobs_to_flush=None,
        )

    def start(self):
        self.connector._connector_metadata = self.metadata()
        self.connector.start_load_kv(None, scheduler_output=NS())

    def test_submit_batch_before_wait_and_preserve_async_failure(self):
        self.failed = {5}
        self.start()
        self.assertEqual(self.trace, [2, *self.loads, set(self.loads)])
        self.assertEqual(self.worker._active, {2})
        self.assertEqual(self.worker._finished[5].failed_block_ids, (42,))
        self.assertEqual(self.bridge.get_finished(set()), (set(), {"7", "1", "5", "3"}))
        self.assertEqual(self.bridge.take_failed_recving(), {"5"})
        self.assertEqual(self.bridge.get_finished(set()), (set(), set()))
        self.assertFalse(self.bridge.take_failed_recving())

    def test_sync_subset_wait_does_not_skip_async_fence(self):
        self.sync = {1, 3}
        self.start()
        self.assertEqual(self.trace, [2, *self.loads, self.sync, set(self.loads)])
        self.assertEqual(self.bridge.get_finished(set()), (set(), {"7", "5"}))

    def test_no_load_jobs_keeps_stores_async(self):
        self.loads = ()
        self.start()
        self.assertEqual(self.trace, [2])

    def test_replicated_guard_stays_async(self):
        self.worker.actor.single = False
        self.start()
        self.assertEqual(self.trace, [2, *self.loads])
        self.assertEqual(self.worker._active, {2, *self.loads})

    def test_submit_error_does_not_wait_on_partial_batch(self):
        self.worker.submit_load = Mock(side_effect=RuntimeError("submit failed"))
        with self.assertRaisesRegex(RuntimeError, "submit failed"):
            self.start()
        self.assertEqual(self.trace, [2])

    def test_actor_fault_propagates(self):
        self.worker.actor.error = "fanout failed"
        with self.assertRaisesRegex(RuntimeError, "fanout failed"):
            self.start()

    def dispatch(self, meta, *, work=1, enabled=True, live_page=6):
        c = self.connector
        c._kv_transfer_config = NS(
            kv_connector_extra_config={
                "direct_mla_single": self.worker.actor.single,
                "d35_family": "glm53",
            }
        )
        c._vllm_config = NS(
            speculative_config=None, cache_config=NS(cache_dtype="fp8_ds_mla")
        )
        c._kv_cache_manager = NS(
            get_block_ids=lambda _: ([live_page],),
            get_blocks=lambda rid: NS(get_unhashed_block_ids=lambda: [int(rid)]),
        )
        c.connector_scheduler = NS(
            build_connector_meta=lambda _: meta,
            manager=NS(_fast_local=NS(enabled=False)),
        )
        out = NS(
            num_scheduled_tokens={"6": work} if work else {},
            total_num_scheduled_tokens=work,
            has_sync_kv_loads=bool(self.sync),
        )
        with patch.dict(os.environ, D35_OVERLAP=str(int(enabled)), D35_ROLE="agg"):
            return pickle.loads(pickle.dumps(c.build_connector_meta(out)))

    def test_overlap_defers_only_exchange_and_keeps_failure_ack(self):
        self.failed = {1}
        m = self.dispatch(self.metadata())
        m.jobs_to_flush = {2}

        def wait(ids):
            if ids == {2}:
                self.assertEqual(self.trace, [2])
                self.assertIsNone(self.worker.forward_gate)
                self.worker._active.remove(2)
                return
            self.wait(ids)

        self.worker.wait = wait
        self.connector.handle_preemptions(m)
        gate = self.worker.forward_gate
        self.assertEqual(self.trace, [2, *self.loads])
        self.assertFalse(gate.ready())
        self.assertEqual(self.bridge.get_finished(set()), (set(), set()))
        self.connector._connector_metadata = m
        self.connector.start_load_kv(None)
        self.assertTrue(gate.ready())
        self.assertIsNone(self.worker.forward_gate)
        self.assertEqual(self.trace, [2, *self.loads, set(self.loads)])
        self.assertEqual(
            self.bridge.get_finished(set()), (set(), set(map(str, self.loads)))
        )
        self.assertEqual(self.bridge.take_failed_recving(), {"1"})
        with self.assertRaisesRegex(RuntimeError, "repeated"):
            self.connector.start_load_kv(None)

    @patch.dict(os.environ, D35_NEXT_FENCE="1")
    def test_deferred_fence_runs_before_next_forward(self):
        self.failed = {5}
        m = self.dispatch(self.metadata())
        c = self.connector
        c.handle_preemptions(m)
        c._connector_metadata = m
        c.start_load_kv(None)
        self.assertEqual(self.trace, [2, *self.loads])
        self.assertEqual(self.bridge.get_finished(set()), (set(), set()))
        c.handle_preemptions(self.metadata())
        self.assertEqual(self.trace, [2, *self.loads, set(self.loads)])
        self.assertIsNone(c._previous_exchange)
        self.assertEqual(self.bridge.get_finished(set()), (set(), {"7", "1", "5", "3"}))
        self.assertEqual(self.bridge.take_failed_recving(), {"5"})
        self.assertEqual(self.bridge.get_finished(set()), (set(), set()))

    @patch.dict(os.environ, D35_NEXT_FENCE="1")
    def test_poll_drained_before_next_fence(self):
        m = self.dispatch(self.metadata())
        c = self.connector
        c.handle_preemptions(m)
        c._connector_metadata = m
        c.start_load_kv(None)
        for job in self.loads:
            self.worker.actor.completed.put(DirectResult(job, True, 64, 0.1, "load"))
        self.assertEqual(self.bridge.get_finished(set()), (set(), {"7", "1", "5", "3"}))
        c.handle_preemptions(self.metadata())
        self.assertEqual(self.bridge.get_finished(set()), (set(), set()))

    @patch.dict(os.environ, D35_READERS="1")
    def test_only_pure_local_ready_batches_use_shared_readers(self):
        m = self.metadata()
        for j in m.load_jobs.values():
            j.src_spec.hint = None
        m = self.dispatch(m)
        self.assertTrue(m._gd35_readers)
        m.load_jobs[7].src_spec.hint = {"peer": True}
        self.assertFalse(self.dispatch(m)._gd35_readers)
        m.load_jobs[7].src_spec.hint = None
        m = self.dispatch(m)
        c = self.connector
        c.handle_preemptions(m)
        c._connector_metadata = m
        c.start_load_kv(None)
        self.assertFalse(self.worker.use_readers)
        self.assertIsNone(self.worker.forward_gate)
        self.assertIsNone(c._overlap_meta)
        self.assertEqual(self.trace, [2, *self.loads])

    @patch.dict(os.environ, D35_READERS="1", D35_PEER_READERS="1", D35_N196="prefetch")
    def test_mixed_peer_batch_requires_copy_mode_and_forwards_proof(self):
        m = self.metadata()
        for job in m.load_jobs.values():
            job.src_spec.hint = None
        m.load_jobs[7].src_spec.hint = {"peer": True}
        with patch.dict(os.environ, D35_MOVES="1"):
            self.assertFalse(self.dispatch(m)._gd35_readers)
        with patch.dict(os.environ, D35_N196="fetch"):
            self.assertFalse(self.dispatch(m)._gd35_readers)
        with patch.dict(os.environ, D35_EARLY_READERS="1"):
            m = self.dispatch(m)
            self.assertTrue(m._gd35_readers and m._gd35_peer_readers)
            original = self.bridge.start_kv_transfers

            def check(meta):
                self.assertTrue(self.worker.use_readers)
                self.assertIs(self.worker.reader_meta, meta)
                return original(meta)

            with patch.object(self.bridge, "start_kv_transfers", check):
                self.connector.handle_preemptions(m)
            self.connector._connector_metadata = m
            self.connector.start_load_kv(None)
            self.assertIsNone(self.worker.forward_gate)

    def test_overlap_requires_safe_pages_and_geometry(self):
        m = self.metadata()
        with self.assertRaisesRegex(RuntimeError, "aliases"):
            self.dispatch(m, live_page=1)
        m.load_jobs[1].dst_spec.block_ids[:] = 7
        with self.assertRaisesRegex(RuntimeError, "reservation"):
            self.dispatch(m)
        self.worker.actor.single = False
        with self.assertRaisesRegex(ValueError, "single-copy"):
            self.dispatch(m)

    def test_no_forward_and_mixed_steps_stay_on_default_path(self):
        self.assertFalse(hasattr(self.dispatch(self.metadata(), work=0), "_gd35_async"))
        self.assertFalse(
            hasattr(self.dispatch(self.metadata(), enabled=False), "_gd35_async")
        )
        self.sync = {5}
        m = self.dispatch(self.metadata())
        self.connector.handle_preemptions(m)
        self.assertEqual(self.trace, [2])
        self.connector._connector_metadata = m
        self.connector.start_load_kv(None)
        self.assertEqual(self.trace, [2, *self.loads, self.sync, set(self.loads)])

    def test_partial_presubmit_and_mismatched_metadata_never_open_gate(self):
        gates = []

        def submit(*args):
            gates.append(self.worker.forward_gate)
            if len(gates) == 2:
                raise RuntimeError("partial batch")
            return True

        self.worker.submit_load = submit
        m = self.dispatch(self.metadata())
        with self.assertRaisesRegex(RuntimeError, "partial batch"):
            self.connector.handle_preemptions(m)
        self.assertTrue(gates[0].cancelled)
        self.assertIsNone(self.worker.forward_gate)
        self.worker.submit_load = self.submit
        self.connector.handle_preemptions(m)
        gate = self.worker.forward_gate
        self.connector._connector_metadata = self.metadata()
        with self.assertRaisesRegex(RuntimeError, "Mismatched"):
            self.connector.start_load_kv(None)
        self.assertTrue(gate.cancelled)
        self.assertIsNone(gate.event)


class ExchangeTest(unittest.TestCase):
    def shared_pending(self, peer=False):
        cfg = NS(parallel=NS(rank=0), extra_config={"direct_mla_single": True})
        actor = stub.worker.DirectIOActor(cfg, NS(labels=["kv"]), visibility=Mock())
        actor.readers = Mock()
        actor.executor = Mock()
        done = actor.executor.submit.return_value = Future()
        actor.client = Mock()
        actor.client.fetch.return_value = 10
        actor.client.release.return_value = [(0, True)]
        key = b"\x00abcd"
        full = {key: 10, b"\x01abcd": 11}
        actor.incoming.put(
            IOJob(
                7,
                "load",
                "rid",
                {key: 10},
                NS(query=lambda: True),
                None,
                64,
                full_mapping=full,
                owner_slots={},
            )
        )
        actor._ingest()
        if peer:
            actor.jobs[7].hint = {"peer": True}
            log = []
            actor._submit_hint = lambda h, rid: log.append(("bind", h, rid))
            actor.client.fetch.side_effect = lambda *a, **kw: log.append("claim") or 10
            with patch.object(stub.worker, "rank_hint", return_value="rank0"):
                actor._launch()
            self.assertEqual(log, [("bind", "rank0", "rid"), "claim"])
            actor.client.fetch.assert_called_once_with(
                [key], request_id="rid", expected_layout=["kv"]
            )
        else:
            actor._launch()
            actor.client.fetch.assert_called_once_with([key], expected_layout=["kv"])
        actor.client.deliver.assert_not_called()
        ref = NS(label="kv", element_index=0, end_point_name=actor.agent)
        result = NS(success=True, descriptors=[ref], release_handle=0)
        actor.client.poll_completed.return_value = [(10, {key: result})]
        actor._poll()
        actor.client.poll_completed.return_value = []
        actor.executor.submit.assert_called_once_with(
            actor.readers.exchange, 7, full, {key: 0}, False
        )
        actor.client.release.assert_not_called()
        self.assertTrue(actor.completed.empty())
        return actor, done

    def test_peer_fetch_holds_claim_until_every_reader_finishes(self):
        actor, done = self.shared_pending(peer=True)
        done.set_result(True)
        with patch("builtins.print"):
            actor._poll()
        actor.client.release.assert_called_once_with([0])
        self.assertTrue(actor.completed.get_nowait().success)

    def test_release_only_after_all_readers(self):
        for success in (True, False):
            actor, done = self.shared_pending()
            done.set_result(success)
            with patch("builtins.print"):
                actor._poll()
            actor.client.release.assert_called_once_with([0])
            result = actor.completed.get_nowait()
            self.assertIs(result.success, success)
            self.assertEqual(result.failed_block_ids, () if success else (10, 11))

    def test_reader_fault_retains_claim_and_gpu_job(self):
        actor, done = self.shared_pending()
        done.set_exception(RuntimeError("unconfirmed reader"))
        with self.assertRaisesRegex(RuntimeError, "unconfirmed reader"):
            actor._poll()
        self.assertTrue(actor.completed.empty())
        actor.client.release.assert_not_called()
        self.assertEqual(actor.jobs[7].claims, {0})

    def owner_load(self):
        cfg = NS(parallel=NS(rank=0), extra_config={"direct_mla_single": True})
        key = b"\x00abcd"
        layout = NS(
            labels=["kv"],
            device_index=0,
            page_bytes=64,
            map_indices=lambda keys, spec: {key: 42},
        )
        actor = stub.worker.DirectIOActor(cfg, layout, visibility=Mock())
        actor.client = NS(
            poll_completed=Mock(return_value=[]), deliver=Mock(return_value=66)
        )
        actor.fanout = Mock()
        done = Future()
        done.set_result(True)
        actor.executor = NS(submit=Mock(return_value=done))
        w = object.__new__(stub.worker.DirectGuardWorker)
        w.layout, w.config, w.actor = layout, cfg, actor
        w._active, w._finished = set(), OrderedDict()
        w.forward_gate = ForwardGate()
        with patch.object(actor, "is_alive", return_value=True):
            w.submit_load(7, NS(keys=[key], request_id="test"), NS())
        actor._ingest()
        actor._launch()
        actor.client.deliver.assert_called_once()
        self.assertIs(actor.jobs[7].forward_gate, w.forward_gate)
        actor.client.poll_completed.return_value = [(66, {key: NS(success=True)})]
        return w

    def test_native_read_finishes_while_post_forward_event_is_pending(self):
        w = self.owner_load()
        actor = w.actor
        actor._poll()
        actor.client.poll_completed.return_value = []
        gate = w.forward_gate
        evt = Mock()
        evt.record.side_effect = lambda _: self.assertFalse(gate.ready())
        evt.query.return_value = False
        gate.record(evt, None)
        actor._poll()
        actor.executor.submit.assert_not_called()
        self.assertTrue(actor.completed.empty())
        evt.query.return_value = True
        with patch("builtins.print"):
            actor._poll()
        actor.executor.submit.assert_called_once()
        self.assertTrue(actor.completed.get_nowait().success)
        self.assertGreaterEqual(gate.ready_ns, gate.recorded_ns)

    def test_interrupted_forward_drains_dma_without_starting_nccl(self):
        w = self.owner_load()
        actor = w.actor
        w.cancel_overlap()
        completion = actor.client.poll_completed.return_value
        actor.client.poll_completed.return_value = []
        actor._poll()
        self.assertTrue(actor.completed.empty())
        actor.client.poll_completed.return_value = completion
        with patch("builtins.print"):
            actor._poll()
        actor.executor.submit.assert_not_called()
        result = actor.completed.get_nowait()
        self.assertFalse(result.success)
        self.assertEqual(result.failed_block_ids, (42,))

    def test_empty_owner_obeys_stripe_order_and_failure(self):
        cfg = NS(
            parallel=NS(rank=0),
            extra_config={"direct_mla_single": True, "direct_keys_per_operation": 1},
        )
        actor = stub.worker.DirectIOActor(cfg, NS(labels=["kv"]), visibility=Mock())
        actor.client = NS(poll_completed=lambda: [])
        actor.fanout = Mock()
        futures = [Future() for _ in range(3)]
        actor.executor = NS(submit=Mock(side_effect=futures))

        # Rank 1 owns every row. Rank 0 still has to participate, in order,
        # and a failed stripe invalidates the full load on this rank too.
        ready = Mock(return_value=False)
        first = {b"\x01abcd": 10, b"\x05abcd": 11}
        second = {b"\x09abcd": 20}
        for jid, event, rows in [(7, ready, first), (1, lambda: True, second)]:
            actor.incoming.put(
                IOJob(
                    jid,
                    "load",
                    str(jid),
                    {},
                    NS(query=event),
                    None,
                    64,
                    full_mapping=rows,
                )
            )
        actor._ingest()
        actor._poll()
        actor.executor.submit.assert_not_called()
        ready.return_value = True
        actor._poll()
        self.assertEqual(
            [c.args[1] for c in actor.executor.submit.call_args_list], [7, 7, 1]
        )
        futures[0].set_result(True)
        actor._poll()
        self.assertTrue(actor.completed.empty())
        futures[1].set_result(False)
        futures[2].set_result(True)
        with patch("builtins.print"):
            actor._poll()
        failed, done = actor.completed.get_nowait(), actor.completed.get_nowait()
        self.assertEqual(
            (failed.job_id, failed.success, failed.failed_block_ids),
            (7, False, (10, 11)),
        )
        self.assertEqual((done.job_id, done.success), (1, True))


if __name__ == "__main__":
    unittest.main()
