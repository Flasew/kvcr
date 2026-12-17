# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Atomic TP4 restore groups, using CPU-only vLLM and Guard test fixtures."""

import json
import os
import unittest
from concurrent.futures import Future
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import check_readers as tp
import check_single_fence as vllm
import numpy as np
from gd35.worker import DirectIOActor


class Group(unittest.TestCase):
    def setUp(self):
        self.enterContext(
            patch.dict(
                os.environ,
                D35_READERS="1",
                D35_EARLY_READERS="1",
                D35_READER_GROUP="1",
                D35_READER_DRAIN="1",
                D35_SUBMIT_AFTER="",
            )
        )
        self.f = f = vllm.FenceTest()
        f.setUp()
        f.loads = (7, 1)
        f.bridge._unsubmitted_store_jobs.clear()
        self.w = w = f.worker
        del w.submit_load, w.submit_store, w.wait
        w.config = NS(parallel=NS(rank=0), extra_config={"direct_mla_single": True})
        w.layout = NS(
            labels=["kv"],
            page_bytes=64,
            device_index=0,
            map_indices=lambda keys, dst: dict(
                zip(keys, dst.block_ids.tolist(), strict=True)
            ),
        )
        self.a = w.actor = a = DirectIOActor(w.config, w.layout, visibility=Mock())
        a.is_alive = lambda: True
        a.readers = Mock()
        a.executor = Mock()
        self.exchange = a.executor.submit.return_value = Future()
        a.client = Mock()
        a.client.fetch.side_effect = [101, 102]
        a.client.poll_completed.return_value = []
        a.client.release.side_effect = lambda handles: [(h, True) for h in handles]

    def meta(self, duplicate=False):
        m = self.f.metadata()
        for i, j in enumerate(m.load_jobs.values()):
            key = bytes([0 if duplicate else i * 4, 1, 0, 0, 0])
            j.src_spec = NS(keys=(key,), request_id=j.req_id, hint=None)
        return m

    def dispatch(self, *, certified=True):
        m = self.f.dispatch(self.meta())
        if certified:
            m._gd35_reader_seq = (8, 6)
        self.f.connector.handle_preemptions(m)
        self.assertIsNone(self.w.reader_group)
        return m

    def test_whole_schedule_or_no_group(self):
        self.assertEqual(self.f.dispatch(self.meta())._gd35_reader_group, (7, 1))
        self.assertFalse(
            hasattr(self.f.dispatch(self.meta(True)), "_gd35_reader_group")
        )
        m = self.meta()
        m.load_jobs[1].src_spec.hint = {"peer": True}
        with patch.dict(os.environ, D35_PEER_READERS="1", D35_N196="prefetch"):
            self.assertFalse(hasattr(self.f.dispatch(m), "_gd35_reader_group"))
        with patch.dict(os.environ, D35_READER_GROUP="0"):
            self.dispatch()
        self.assertEqual(self.a.incoming.qsize(), 2)

    def test_group_cap(self):
        c = self.f.connector
        self.f.dispatch(self.meta())
        for pages in (768, 769):
            m = self.meta()
            for i, j in enumerate(m.load_jobs.values()):
                ids = np.array(list(range(10 + i, 10 + pages, 2)))
                j.dst_spec.block_ids = ids
                j.src_spec.keys = tuple(int(n).to_bytes(5, "little") for n in ids)
            c._kv_cache_manager.get_blocks = lambda rid: NS(
                get_unhashed_block_ids=lambda: m.load_jobs[
                    int(rid)
                ].dst_spec.block_ids.tolist()
            )
            out = NS(
                total_num_scheduled_tokens=1,
                has_sync_kv_loads=False,
                num_scheduled_tokens={"other": 1},
            )
            with patch.dict(os.environ, D35_ROLE="agg"):
                c._mark_overlap(out, m)
            self.assertEqual(hasattr(m, "_gd35_reader_group"), pages == 768)

    def test_uncertified_uses_individual_stream_events(self):
        with patch("torch.cuda.Event") as event:
            self.dispatch(certified=False)
        self.assertEqual(event.call_count, 2)
        self.assertEqual(self.a.incoming.qsize(), 2)

    def test_partial_dispatch_never_enters_actor(self):
        m = self.f.dispatch(self.meta())
        m._gd35_reader_seq = (8, 6)
        m.load_jobs[1].dst_spec.block_ids[0] = 7
        with self.assertRaisesRegex(RuntimeError, "reader group"):
            self.f.connector.handle_preemptions(m)
        self.assertTrue(self.a.incoming.empty())
        self.assertFalse(self.w._active)
        self.assertIsNone(self.w.reader_group)

    def test_reordered_claims_hazards_and_joint_completion(self):
        m = self.dispatch()
        a = self.a
        self.assertEqual(a.incoming.qsize(), 1)
        a._ingest()
        a._launch()
        a.executor.submit.assert_not_called()
        receipts = []
        for i, jid in enumerate((7, 1)):
            (key,) = m.load_jobs[jid].src_spec.keys
            ref = NS(label="kv", element_index=i, end_point_name=a.agent)
            receipts.append(
                (
                    101 + i,
                    {key: NS(success=True, descriptors=[ref], release_handle=10 + i)},
                )
            )
        a.client.poll_completed.return_value = [receipts[1]]
        a._poll()
        a.executor.submit.assert_not_called()
        a.hazards.active[3] = {1}
        a.client.poll_completed.return_value = [receipts[0]]
        a._poll()
        a.executor.submit.assert_not_called()
        a.hazards.active.clear()
        a.client.poll_completed.return_value = []
        a._poll()
        a.executor.submit.assert_called_once_with(
            a.readers.exchange_group, (a.jobs[7], a.jobs[1])
        )
        a.client.release.assert_not_called()
        self.assertFalse(self.w.get_finished())
        self.exchange.set_result((True, False))  # Another owner missed the second.
        a.hazards.active[4] = {7}
        a._poll()
        a.client.release.assert_not_called()
        a.hazards.active.clear()
        a.jobs.move_to_end(7)
        with patch("builtins.print") as log:
            a._poll()
        self.assertEqual(a.client.release.call_count, 2)
        self.assertEqual(a.completed.qsize(), 1)
        printed = [json.loads(call.args[1]) for call in log.call_args_list]
        self.assertEqual([x["reader_group"] for x in printed], [[7, 1]] * 2)
        self.w.wait({1})
        self.assertFalse(self.w._active)
        self.assertEqual(self.w._finished[1].failed_block_ids, (1,))
        self.assertEqual(self.f.bridge.get_finished(set()), (set(), {"1", "7"}))
        self.assertEqual(self.f.bridge.take_failed_recving(), {"1"})
        self.assertFalse(self.w.get_finished())

    def test_empty_rank_participates_and_retains_jobs_on_error(self):
        self.w.config.parallel.rank = 3
        self.dispatch()
        a = self.a
        a._ingest()
        a._poll()
        a.executor.submit.assert_called_once()
        a.client.fetch.assert_not_called()
        self.exchange.set_exception(RuntimeError("DMA uncertain"))
        with self.assertRaisesRegex(RuntimeError, "DMA uncertain"):
            a._poll()
        self.assertEqual(set(a.jobs), {7, 1})
        a.client.release.assert_not_called()
        self.assertTrue(a.completed.empty())


class FourRanks(unittest.TestCase):
    def setUp(self):
        self.f = f = tp.Readers()
        self.addCleanup(f.doCleanups)
        f.setUp()
        self.jobs = []
        for rank in tp.RANKS:
            batch = []
            for jid, keys in [(7, f.keys[:2]), (1, f.keys[2:])]:
                batch.append(
                    NS(
                        reader_seq=(8, 6),
                        job_id=jid,
                        failed=set(),
                        full_mapping={k: f.rows[rank][k] for k in keys},
                        owner_slots={
                            k: s for k, s in f.local[rank].items() if k in keys
                        },
                    )
                )
            self.jobs.append(batch)

    def issue(self):
        return [
            self.f.pool.submit(r.exchange_group, self.jobs[i])
            for i, r in enumerate(self.f.readers)
        ]

    def test_one_dma_and_final_barrier(self):
        self.f.readers[3].cuda.release.clear()
        futures = self.issue()
        for reader in self.f.readers:
            self.assertTrue(reader.cuda.issued.wait(3))
        self.assertFalse(any(f.done() for f in futures))
        self.f.readers[3].cuda.release.set()
        self.assertEqual([f.result(5) for f in futures], [(True, True)] * 4)
        for r in self.f.readers:
            r.cuda.torch.cuda.set_device.assert_called_once()
            self.assertEqual((r.jobs, r.pages), (2, 4))

    def test_one_missing_key_does_not_cancel_sibling(self):
        j = self.jobs[2][1]
        j.failed.add(self.f.keys[2])
        j.owner_slots.clear()
        self.assertEqual([f.result(5) for f in self.issue()], [(True, False)] * 4)
        for r in self.f.readers:
            self.assertEqual((r.jobs, r.pages, r.misses), (1, 2, 1))

    def test_equal_keys_different_job_ids_poison_before_copy(self):
        self.jobs[0][1].job_id = 2
        for task in self.issue():
            with self.assertRaises((RuntimeError, OSError)):
                task.result(7)
        self.assertTrue(
            all(r.poisoned and not r.cuda.issued.is_set() for r in self.f.readers)
        )


if __name__ == "__main__":
    unittest.main()
