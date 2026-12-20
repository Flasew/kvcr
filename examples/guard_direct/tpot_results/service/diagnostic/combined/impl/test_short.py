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
    "D35_COMBINED_EARLY": "1",
    "D35_DMA_WINDOW_PAGES": "32",
    "D35_DMA_DRAIN_PAGES": "32",
    "D35_READER_NATIVE": "1",
    "D35_READER_BLOCKING": "1",
    "D35_READER_INPUT_GATE": "1",
    "D35_SHARED_STORE_EVENT": "1",
    "D35_IDLE_POLL": "1",
    "D35_STORE_WAKE": "1",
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


class ShortPrefill(unittest.TestCase):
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

    @staticmethod
    def batch(n):
        return ShortPrefill.output(
            num_scheduled_tokens={"a": n - 1, "b": 1}, total_num_scheduled_tokens=n
        )

    def verified(self, n=1024, *, peer=False, alias=False, c=None):
        sched = NS(
            defer_block_free=True,
            defer_async_loads=False,
            kv_cache_config=NS(hisparse_host_num_blocks=None, kv_cache_groups=[NS()]),
            kv_cache_manager=self.cache,
            _gd35_history=(1, 1, 0, {}),
            current_step=2,
            sched_step_seq=1,
            processed_step_seq=1,
        )
        out = self.batch(n)
        if alias:
            out.new_block_ids_to_zero = [700]
        c = c or self.c
        m = self.dispatch(
            self.metadata(ids=(7, 9), hint={"peer": True} if peer else None), out, c
        )
        certify(sched, c, out, m)
        return pickle.dumps(m)

    def test_off(self):
        del os.environ["D35_COMBINED_EARLY"]
        for v in (None, "0"):
            if v is not None:
                os.environ["D35_COMBINED_EARLY"] = v
            c = self.new()
            m = pickle.loads(self.verified(c=c))
            self.assertFalse(c._short_prefill)
            self.assertFalse(hasattr(m, "_gd35_prefill_overlap"))

    def test_inputs(self):
        for k, v in [
            ("D35_COMBINED_EARLY", "yes"),
            ("D35_COMBINED_EARLY", ""),
            ("D35_N196", "fetch"),
            ("D35_READER_INPUT_GATE", "0"),
            ("D35_SUBMIT_AFTER", "graph"),
            ("D35_DMA_WINDOW_PAGES", "16"),
            ("D35_DMA_DRAIN_PAGES", "0"),
            ("D35_MOVES", "1"),
            ("D35_RETENTION", "1"),
            ("D35_ACTIONS", "1"),
            ("D35_PREFILL_OVERLAP", "1"),
            ("D35_READER_GROUP", "1"),
            ("D35_READER_OFFSET_US", "7"),
            ("D35_FIRST_RESTORE", "1"),
            ("D35_SHORT_PREFILL_OVERLAP", "1"),
            ("D35_NEXT_FENCE", "1"),
            ("D35_ROLE", "decode"),
            ("D35_SHARED_STORE_EVENT", "0"),
            ("D35_OVERLAP", "0"),
            ("D35_READERS", "0"),
            ("D35_EARLY_READERS", "0"),
            ("D35_PEER_READERS", "0"),
            ("D35_READER_NATIVE", "0"),
            ("D35_READER_BLOCKING", "0"),
        ]:
            with (
                self.subTest(k=k, v=v),
                patch.dict(os.environ, {k: v}),
                self.assertRaises(ValueError),
            ):
                self.new()
        with (
            patch.object(self.cfg, "speculative_config", object()),
            self.assertRaises(ValueError),
        ):
            self.new()

    def test_boundaries(self):
        for n in (2, 3, 1024, 2048, 2049, 4096):
            m = pickle.loads(self.verified(n))
            self.assertEqual(m._gd35_reader_seq, (2, 1))
            self.assertEqual(m._gd35_gate_inputs, n == 2)
            self.assertEqual(m._gd35_prefill_overlap, 2 < n <= 2048)
            self.assertFalse(hasattr(m, "_gd35_submit_phase"))

    def test_disjoint_dispatch_in_both_orders(self):
        for owner_first in (True, False):
            c = self.new()
            if not owner_first:
                before = pickle.loads(self.verified(2048, peer=True, c=c))
                self.assertTrue(before._gd35_prefill_overlap)
                self.assertTrue(c._first_restore_pending)
            one = self.dispatch(c=c)
            self.assertFalse(one._gd35_readers)
            self.assertFalse(hasattr(one, "_gd35_prefill_overlap"))
            self.assertFalse(c._first_restore_pending)
            after = pickle.loads(self.verified(2048, c=c))
            self.assertTrue(after._gd35_prefill_overlap)
            self.assertTrue(after._gd35_readers)
            two = self.dispatch(c=c)
            self.assertTrue(two._gd35_readers)
            self.assertTrue(two._gd35_gate_inputs)
            self.assertFalse(two._gd35_prefill_overlap)
            self.log.assert_called_once_with(
                "DIRECT_FIRST_RESTORE 7 32 2 0", flush=True
            )
            self.log.reset_mock()

    def test_skip_sync_empty(self):
        for out, m in [
            (self.batch(17), self.metadata(sync=True)),
            (
                self.output(num_scheduled_tokens={}, total_num_scheduled_tokens=0),
                self.metadata(),
            ),
            (self.batch(17), self.metadata(ids=())),
        ]:
            self.assertFalse(hasattr(self.dispatch(m, out), "_gd35_prefill_overlap"))

    def worker(self):
        f = fence.FenceTest()
        f.setUp()
        f.loads = (7, 9)
        c = self.new("worker")
        c.connector_worker = f.bridge
        seen = []

        def submit(job, *args, **kwargs):
            meta = f.worker.reader_meta
            self.assertTrue(f.worker.use_readers)
            seen.append(
                (
                    job,
                    getattr(meta, "_gd35_submit_phase", None),
                    getattr(meta, "_gd35_reader_seq", None),
                )
            )
            return f.submit(job, *args, **kwargs)

        f.worker.submit_load = submit
        return f, c, seen

    def test_four_ranks_real_pre_forward_and_single_submit(self):
        for peer in (True, False):
            data = self.verified(peer=peer)
            for _ in range(4):
                f, c, seen = self.worker()
                m = pickle.loads(data)
                c.handle_preemptions(m)
                self.assertEqual(f.trace, [2, 7, 9])
                self.assertEqual(seen, [(k, "short_prefill", (2, 1)) for k in f.loads])
                self.assertFalse(f.worker.use_readers)
                self.assertIsNone(f.worker.forward_gate)
                self.assertIsNone(f.worker.reader_meta)
                self.assertIsNone(c._reserved_meta)
                c._connector_metadata = m
                c.start_load_kv(None)
                self.assertEqual(f.trace, [2, 7, 9])
                self.assertIsNone(c._overlap_meta)
                with self.assertRaisesRegex(RuntimeError, "repeated"):
                    c.start_load_kv(None)

    def test_large_batch_keeps_post_sample(self):
        f, c, seen = self.worker()
        m = pickle.loads(self.verified(2049))
        c.handle_preemptions(m)
        self.assertEqual(f.trace, [2])
        self.assertIs(c._reserved_meta, m)
        c._connector_metadata = m
        c.start_load_kv(None)
        self.assertEqual(f.trace, [2, 7, 9])
        self.assertEqual(seen, [(k, "sample", (2, 1)) for k in f.loads])

    def test_certificate_is_required(self):
        f, c, seen = self.worker()
        m = pickle.loads(self.verified(alias=True))
        self.assertTrue(m._gd35_prefill_overlap)
        self.assertFalse(hasattr(m, "_gd35_reader_seq"))
        c.handle_preemptions(m)
        self.assertEqual(seen, [(k, None, None) for k in f.loads])

    def test_inconsistent_early_gate_rejected(self):
        f, c, seen = self.worker()
        m = pickle.loads(self.verified())
        m._gd35_gate_inputs = True
        with self.assertRaisesRegex(RuntimeError, "Unexpected short prefill"):
            c.handle_preemptions(m)
        self.assertEqual(f.trace, [2])
        self.assertFalse(seen)


if __name__ == "__main__":
    unittest.main()
