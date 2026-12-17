# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU checks of the vLLM 0.35 store queue and Guard's post-sampling handoff."""

import json
import os
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, call, patch

import check_single_fence as fixtures
from gd35.worker import DirectGuardWorker, DirectIOActor


class StoreHandoff(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, D35_STORE_HANDOFF="1", D35_ROLE="agg"))
        base = fixtures.upstream(
            "offloading_connector.py", "OffloadingConnector", "wait_for_save"
        )
        bridge = fixtures.upstream(
            "offloading/worker.py", "OffloadingConnectorWorker", "prepare_store_kv"
        )
        self.enterContext(
            patch.object(
                fixtures.Base, "wait_for_save", base.wait_for_save, create=True
            )
        )
        self.enterContext(
            patch.object(
                fixtures.Bridge,
                "prepare_store_kv",
                bridge.prepare_store_kv,
                create=True,
            )
        )
        self.events = [Mock(), Mock(), Mock()]
        for event in self.events:
            event.query.return_value = False
        self.make_event = self.enterContext(
            patch("torch.cuda.Event", side_effect=self.events)
        )
        self.stream = self.enterContext(
            patch("torch.cuda.current_stream", return_value="model")
        )
        self.cfg = NS(
            parallel=NS(rank=0),
            extra_config={"direct_mla_single": True, "d35_family": "glm53"},
        )
        layout = NS(
            labels=["kv"],
            page_bytes=64,
            device_index=0,
            map_indices=lambda keys, gpu: {keys[0]: gpu.page},
        )
        self.actor = a = DirectIOActor(self.cfg, layout, visibility=Mock())
        a.is_alive = lambda: True
        a.client = Mock()
        a.client.deposit.side_effect = [101, 102, 103]
        a.client.poll_completed.return_value = []
        self.worker = w = object.__new__(DirectGuardWorker)
        w.config, w.actor, w.layout = self.cfg, a, layout
        w._active, w._finished = set(), {}
        self.bridge = b = fixtures.Bridge()
        b.worker, b._is_store_writer, b._kv_caches = w, True, None
        b._load_jobs, b._unsubmitted_store_jobs = {}, []
        b._connector_worker_meta = Mock()
        self.connector = c = object.__new__(fixtures.KVCRDirectGuardConnector)
        c.connector_worker = b
        c._kv_transfer_config = NS(kv_connector_extra_config=self.cfg.extra_config)
        c._vllm_config = NS(
            speculative_config=None, cache_config=NS(cache_dtype="fp8_ds_mla")
        )
        c._connector_metadata = self.meta(1, 2)

    @staticmethod
    def meta(*jobs, flush=None):
        stores = {}
        for jid in jobs:
            spec = NS(keys=(bytes([0, 0, 0, 0, jid]),), request_id=str(jid))
            stores[jid] = NS(src_spec=NS(page=jid), dst_spec=spec)
        return NS(
            load_jobs={},
            store_jobs=stores,
            jobs_to_flush=flush,
            offloading_enabled=True,
        )

    def test_one_event_per_step_keeps_order_and_does_not_submit_loads(self):
        c, a = self.connector, self.actor
        c._connector_metadata.load_jobs = {99: NS()}
        c.wait_for_save()
        self.assertIsNone(self.worker.store_ready)
        self.assertFalse(self.bridge._unsubmitted_store_jobs)
        self.assertFalse(self.bridge._load_jobs)
        with self.assertRaisesRegex(RuntimeError, "Invalid Guard store"):
            c.wait_for_save()
        c.handle_preemptions(self.meta())
        c._connector_metadata = self.meta(3)
        c.wait_for_save()
        a._ingest()
        self.assertEqual(list(a.jobs), [1, 2, 3])
        self.assertEqual(self.make_event.call_count, 2)
        for i in (0, 1):
            self.events[i].record.assert_called_once_with("model")
        for jid in (1, 2):
            self.assertIs(a.jobs[jid].ready_event, self.events[0])
        self.assertIs(a.jobs[3].ready_event, self.events[1])
        a._launch()
        a.client.deposit.assert_not_called()
        self.events[0].query.return_value = True
        a._launch()
        self.assertEqual(a.client.deposit.call_count, 2)
        self.assertEqual(a.jobs[3].unsent, [bytes([0, 0, 0, 0, 3])])

    def test_abort_and_flush_wait_for_native_results_and_preserve_failure(self):
        c, a, b = self.connector, self.actor, self.bridge
        c.wait_for_save()
        a._ingest()
        self.events[0].query.return_value = True
        a._launch()
        a.client.poll_completed.return_value = [
            (101, {next(iter(a.jobs[1].mapping)): NS(success=True)}),
            (102, {next(iter(a.jobs[2].mapping)): NS(success=False)}),
        ]
        a.finished_requests["1"] = None
        a.hazards.active[12] = {1}
        with patch("builtins.print") as log:
            a._poll()
            a.client.discard_hint.assert_not_called()
            self.assertIn(1, a.jobs)
            a.hazards.active.clear()
            a.client.poll_completed.return_value = []
            a._poll()
        a.client.discard_hint.assert_called_once_with("1")
        self.assertEqual(log.call_count, 2)
        for row in log.call_args_list:
            self.assertTrue(json.loads(row.args[1])["store_handoff"])
        c.handle_preemptions(self.meta(flush={1, 2}))
        self.assertFalse(self.worker._active)
        b._connector_worker_meta.mark_completed.assert_not_called()
        for _ in range(2):
            self.assertEqual(b.get_finished({"1"}), (set(), set()))
        self.assertEqual(
            b._connector_worker_meta.mark_completed.call_args_list,
            [call(2, success=False), call(1)],
        )

    def test_native_preemption_pop_prevents_second_submission(self):
        c = self.connector
        meta = c._connector_metadata = self.meta(1, 2, flush={1})
        with patch.object(self.worker, "wait") as wait:
            c.handle_preemptions(meta)
            c.wait_for_save()
            wait.assert_called_once_with({1})
        self.actor._ingest()
        self.assertEqual(list(self.actor.jobs), [1, 2])
        self.assertFalse(getattr(self.actor.jobs[1], "_store_handoff", False))
        self.assertTrue(self.actor.jobs[2]._store_handoff)
        self.assertEqual(set(meta.store_jobs), {2})

    def test_native_deferral_when_disabled_or_waiting_for_nccl(self):
        c = self.connector
        with patch.dict(os.environ, D35_STORE_HANDOFF="0"):
            c.wait_for_save()
        self.make_event.assert_not_called()
        self.assertEqual(len(self.bridge._unsubmitted_store_jobs), 2)
        c.handle_preemptions(self.meta())
        self.assertEqual(self.make_event.call_count, 2)
        c._connector_metadata = self.meta()
        c.wait_for_save()
        c._connector_metadata = self.meta(3)
        c._previous_exchange = {8}
        c.wait_for_save()
        self.assertEqual(self.make_event.call_count, 2)
        with patch.object(self.worker, "wait") as wait:
            c.handle_preemptions(self.meta())
            wait.assert_called_once_with({8})
        self.assertEqual(self.make_event.call_count, 3)

    def test_partial_submit_fails_closed(self):
        self.worker.layout.map_indices = Mock(
            side_effect=[{bytes(5): 1}, ValueError("malformed")]
        )
        with self.assertRaisesRegex(ValueError, "malformed"):
            self.connector.wait_for_save()
        self.assertIsNone(self.worker.store_ready)
        self.assertFalse(self.bridge._unsubmitted_store_jobs)
        self.assertEqual(self.worker._active, {1})
        self.actor._ingest()
        self.assertIs(self.actor.jobs[1].ready_event, self.events[0])
        self.bridge._connector_worker_meta.mark_completed.assert_not_called()
        with self.assertRaisesRegex(RuntimeError, "Cannot resume"):
            self.connector.handle_preemptions(self.meta())

    def test_failed_record_never_exposes_an_unrecorded_event(self):
        self.events[0].record.side_effect = RuntimeError("event failed")
        with self.assertRaisesRegex(RuntimeError, "event failed"):
            self.connector.wait_for_save()
        self.assertTrue(self.actor.incoming.empty())
        with self.assertRaisesRegex(RuntimeError, "Cannot resume"):
            self.connector.wait_for_save()

    def test_requires_single_copy_aggregate(self):
        with (
            patch.dict(os.environ, D35_ROLE="decode"),
            self.assertRaisesRegex(ValueError, "aggregate"),
        ):
            self.connector.wait_for_save()
        self.assertFalse(self.bridge._unsubmitted_store_jobs)
        self.make_event.assert_not_called()


if __name__ == "__main__":
    unittest.main()
