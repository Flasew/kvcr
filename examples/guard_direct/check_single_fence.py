# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the Guard TP4 step fence with CPU queues and vLLM 0.35 source.

Run with VLLM_SOURCE_ROOT pointing at the directory containing vllm/.
This checks submission, waiting and result ownership. It cannot test NCCL.
"""

from __future__ import annotations

import ast
import queue
import sys
import unittest
from collections import OrderedDict
from concurrent.futures import Future
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import check_transport_stub as stub
from gd35.jobs import DirectResult, IOJob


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
        "GPULoadStoreSpec": NS,
        "resolve_device_pointers": lambda spec, _: spec,
    }
    exec(compile(module, str(file), "exec"), scope)
    return type(cls, (), {name: scope[name] for name in methods})


Base = upstream("offloading_connector.py", "OffloadingConnector", "start_load_kv")
Bridge = upstream(
    "offloading/worker.py",
    "OffloadingConnectorWorker",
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
            single=True, completed=queue.Queue(), error=None, is_alive=lambda: True
        )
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

    def start(self):
        self.connector._connector_metadata = NS(
            load_jobs={
                j: NS(sync=j in self.sync, req_id=str(j), src_spec=NS(), dst_spec=NS())
                for j in self.loads
            },
            store_jobs={4: NS()},
            offloading_enabled=True,
        )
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


class ExchangeTest(unittest.TestCase):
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
