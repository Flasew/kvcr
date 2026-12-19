# SPDX-License-Identifier: Apache-2.0
"""Replay scheduler decisions through the pinned vLLM worker bridge on CPU."""

import os
import pickle
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import check_single_fence as fence
import numpy as np
from gd35.early_readers import certify

Guard = fence.KVCRDirectGuardConnector
FLAGS = {
    "D35_ROLE": "agg",
    "D35_OVERLAP": "1",
    "D35_READERS": "1",
    "D35_PEER_READERS": "1",
    "D35_N196": "prefetch",
    "D35_EARLY_READERS": "1",
    "D35_SUBMIT_AFTER": "sample",
    "D35_FIRST_RESTORE": "1",
}


def init(c, cfg, role, cache):
    c._vllm_config = cfg
    c._kv_transfer_config = NS(
        kv_connector_extra_config={"direct_mla_single": True, "d35_family": "glm53"}
    )
    c._kv_cache_manager = cache
    c.connector_worker = None
    c.connector_scheduler = (
        NS(manager=NS(_fast_local=NS(enabled=False))) if role == "scheduler" else None
    )


class FirstRestore(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, FLAGS, clear=True))
        self.enterContext(patch.object(fence.Base, "__init__", init))
        self.log = self.enterContext(patch("builtins.print"))
        self.cfg = NS(
            speculative_config=None, cache_config=NS(cache_dtype="fp8_ds_mla")
        )
        self.cache = NS(
            get_block_ids=lambda _: ([3, 4],),
            get_blocks=lambda rid: NS(
                get_unhashed_block_ids=lambda: range(
                    100 * int(rid), 100 * int(rid) + 64
                )
            ),
        )
        self.c = self.new()

    def new(self, role="scheduler"):
        return Guard(self.cfg, role, self.cache)

    @staticmethod
    def output(**kwargs):
        fields = {
            "num_scheduled_tokens": {"a": 1, "b": 1},
            "scheduled_cached_reqs": NS(req_ids=["b", "a"], num_output_tokens=[1, 3]),
            "scheduled_new_reqs": [],
            "iteration_details": None,
            "total_num_scheduled_tokens": 2,
            "has_sync_kv_loads": False,
            "new_block_ids_to_zero": None,
            "kv_cache_block_copies": None,
        }
        return NS(**(fields | kwargs))

    @staticmethod
    def metadata(pages=32, ids=(7,), hint=None, sync=False):
        return NS(
            load_jobs={
                j: NS(
                    req_id=str(j),
                    sync=sync,
                    src_spec=NS(
                        hint=hint,
                        request_id=str(j),
                        keys=tuple(range(100 * j, 100 * j + pages)),
                    ),
                    dst_spec=NS(block_ids=np.arange(100 * j, 100 * j + pages)),
                )
                for j in ids
            },
            store_jobs={4: NS()},
            offloading_enabled=True,
            jobs_to_flush=None,
        )

    def dispatch(self, m=None, out=None, c=None):
        c = c or self.c
        m = m or self.metadata()
        c.connector_scheduler.build_connector_meta = lambda _: m
        result = c.build_connector_meta(out or self.output())
        self.assertIs(result, m)
        return pickle.loads(pickle.dumps(result))

    def test_unset_and_zero_do_nothing(self):
        del os.environ["D35_FIRST_RESTORE"]
        for value in (None, "0"):
            if value is not None:
                os.environ["D35_FIRST_RESTORE"] = value
            m = self.dispatch(c=self.new())
            self.assertTrue(m._gd35_readers)
        self.log.assert_not_called()

    def test_only_scheduler_owns_pending_state(self):
        self.assertFalse(self.new("worker")._first_restore_pending)
        self.assertTrue(self.c._first_restore_pending)
        other = self.new()
        self.dispatch()
        self.assertTrue(other._first_restore_pending)
        self.assertFalse(self.c._first_restore_pending)

    def test_fail_closed(self):
        for k, v in (
            ("D35_FIRST_RESTORE", "yes"),
            ("D35_FIRST_RESTORE", ""),
            ("D35_ROLE", "prefill"),
            ("D35_MOVES", "1"),
            ("D35_RETENTION", "1"),
            ("D35_ACTIONS", "1"),
            ("D35_PEER_READERS", "0"),
            ("D35_READERS", "0"),
            ("D35_OVERLAP", "0"),
            ("D35_N196", "fetch"),
            ("D35_SUBMIT_AFTER", "graph"),
            ("D35_EARLY_READERS", "0"),
            ("D35_NEXT_FENCE", "1"),
            ("D35_READER_GROUP", "1"),
            ("D35_FANOUT_HEADER", "1"),
            ("D35_LATE_HEADER", "1"),
        ):
            with (
                self.subTest(k=k, v=v),
                patch.dict(os.environ, {k: v}),
                self.assertRaisesRegex(ValueError, "D35_FIRST_RESTORE"),
            ):
                self.new()
        with (
            patch.object(self.cfg, "speculative_config", object()),
            self.assertRaisesRegex(ValueError, "D35_FIRST_RESTORE"),
        ):
            self.new()
        for key, value in (("direct_mla_single", False), ("d35_family", "other")):
            with (
                patch.dict(
                    self.c._kv_transfer_config.kv_connector_extra_config, {key: value}
                ),
                self.assertRaisesRegex(ValueError, "D35_FIRST_RESTORE"),
            ):
                self.c._enable_first_restore()

    def test_no_consumption_on_empty_sync_or_mixed_step(self):
        for m, out in (
            (self.metadata(ids=()), self.output()),
            (
                self.metadata(),
                self.output(total_num_scheduled_tokens=0, num_scheduled_tokens={}),
            ),
            (self.metadata(sync=True), self.output()),
            (self.metadata(), self.output(has_sync_kv_loads=True)),
        ):
            self.assertFalse(hasattr(self.dispatch(m, out), "_gd35_async"))
            self.assertTrue(self.c._first_restore_pending)
        self.log.assert_not_called()

    def test_only_stable_single_job_decode(self):
        for out in (
            self.output(scheduled_new_reqs=[NS()]),
            self.output(
                scheduled_cached_reqs=NS(req_ids=["a", "b"], num_output_tokens=[0, 2])
            ),
            self.output(
                scheduled_cached_reqs=NS(req_ids=["c", "b"], num_output_tokens=[1, 2])
            ),
            self.output(
                scheduled_cached_reqs=NS(req_ids=["a", "b"], num_output_tokens=[1])
            ),
            self.output(iteration_details=NS(num_prefill_tokens=1)),
            self.output(
                num_scheduled_tokens={"a": 2, "b": 1}, total_num_scheduled_tokens=3
            ),
        ):
            self.assertTrue(self.dispatch(out=out)._gd35_readers)
        self.assertTrue(self.dispatch(self.metadata(pages=31))._gd35_readers)
        multi = self.dispatch(self.metadata(ids=(7, 1)))
        self.assertTrue(multi._gd35_readers)
        self.assertEqual(multi._gd35_async, (7, 1))
        self.assertTrue(self.c._first_restore_pending)
        self.log.assert_not_called()
        self.assertFalse(
            self.dispatch(
                out=self.output(iteration_details=NS(num_prefill_tokens=0))
            )._gd35_readers
        )
        self.log.assert_called_once_with("DIRECT_FIRST_RESTORE 7 32 2 0", flush=True)

    def test_preserves_allocation_checks(self):
        for invalid in (0, 700, 764):
            bad = self.metadata()
            bad.load_jobs[7].dst_spec.block_ids[1] = invalid
            with self.assertRaisesRegex(RuntimeError, "reservation"):
                self.dispatch(bad)
        with (
            patch.object(self.cache, "get_block_ids", lambda _: ([714],)),
            self.assertRaisesRegex(RuntimeError, "aliases"),
        ):
            self.dispatch()
        self.assertTrue(self.c._first_restore_pending)
        self.log.assert_not_called()

    def test_peer_hint_contents_and_order_survive(self):
        hint = {"peer": True, "keys": [1, 2]}
        for index in range(3):
            m = self.dispatch(self.metadata(hint=hint))
            self.assertEqual(m._gd35_async, (7,))
            self.assertEqual(m._gd35_readers, index > 0)
            self.assertEqual(m._gd35_peer_readers, index > 0)
            self.assertEqual(m.load_jobs[7].src_spec.hint, hint)
            self.assertEqual(
                tuple(m.load_jobs[7].dst_spec.block_ids), tuple(range(700, 732))
            )
            self.assertEqual(tuple(m.store_jobs), (4,))
        self.log.assert_called_once_with("DIRECT_FIRST_RESTORE 7 32 2 1", flush=True)

    def test_does_not_count_unavailable_shared_protocol(self):
        with patch.dict(os.environ, D35_PEER_READERS="0"):
            self.assertFalse(
                self.dispatch(self.metadata(hint={"peer": True}))._gd35_readers
            )
        self.assertTrue(self.c._first_restore_pending)
        self.log.assert_not_called()

    def test_certificate_history_advances_over_fallback(self):
        scheduler = NS(
            defer_block_free=True,
            defer_async_loads=False,
            kv_cache_config=NS(hisparse_host_num_blocks=None, kv_cache_groups=[NS()]),
            kv_cache_manager=self.cache,
            _gd35_history=(1, 1, 0, {}),
        )
        for step in (2, 3):
            scheduler.current_step = step
            scheduler.sched_step_seq = scheduler.processed_step_seq = step - 1
            out = self.output()
            m = self.dispatch(out=out)
            certify(scheduler, self.c, out, m)
            self.assertEqual(scheduler._gd35_history[:3], (step, step, step - 1))
            if step == 2:
                self.assertFalse(hasattr(m, "_gd35_reader_seq"))
            else:
                self.assertEqual(m._gd35_reader_seq, (3, 2))

    def test_one_scheduler_decision_four_worker_fences(self):
        data = pickle.dumps(self.dispatch(self.metadata(hint={"peer": True})))
        for rank in range(4):
            f = fence.FenceTest()
            f.setUp()
            f.loads = (7,)
            if rank == 3:
                f.failed = {7}
            m = pickle.loads(data)
            c = f.connector
            c.handle_preemptions(m)
            self.assertFalse(f.worker.use_readers)
            self.assertEqual(f.trace, [2, 7])
            gate = f.worker.forward_gate
            self.assertFalse(gate.ready())
            self.assertEqual(f.bridge.get_finished(set()), (set(), set()))
            c._connector_metadata = m
            c.start_load_kv(None)
            self.assertTrue(gate.ready())
            self.assertIsNone(f.worker.forward_gate)
            self.assertEqual(f.trace, [2, 7, {7}])
            self.assertEqual(f.bridge.get_finished(set()), (set(), {"7"}))
            self.assertEqual(
                f.bridge.take_failed_recving(), {"7"} if rank == 3 else set()
            )
            with self.assertRaisesRegex(RuntimeError, "repeated"):
                c.start_load_kv(None)
        self.log.assert_called_once_with("DIRECT_FIRST_RESTORE 7 32 2 1", flush=True)


if __name__ == "__main__":
    unittest.main()
