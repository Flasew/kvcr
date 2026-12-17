# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check deferred async dispatch with vLLM 0.35's native store handoff."""

import os
import unittest
from unittest.mock import patch

import check_single_fence as fixtures


class Dispatch(unittest.TestCase):
    def setUp(self):
        base = fixtures.upstream("base.py", "KVConnectorBase_V1", "finish_forward")
        self.enterContext(
            patch.object(
                fixtures.Base, "finish_forward", base.finish_forward, create=True
            )
        )
        self.enterContext(
            patch.dict(
                os.environ,
                D35_READERS="1",
                D35_EARLY_READERS="1",
                D35_SUBMIT_AFTER="graph",
            )
        )
        self.f = fixtures.FenceTest()
        self.f.setUp()
        self.c = self.f.connector
        m = self.f.metadata()
        for j in m.load_jobs.values():
            j.src_spec.hint = None
        self.m = self.f.dispatch(m)
        self.m._gd35_reader_seq = (3, 1)
        self.full = [2, *self.f.loads]

    def reserve(self):
        self.c.handle_preemptions(self.m)
        self.assertEqual(self.f.trace, [2])
        self.assertIsNone(self.c._overlap_meta)
        self.assertIs(self.c._reserved_meta, self.m)
        self.c._connector_metadata = self.m

    @patch.dict(os.environ, D35_PREFILL_OVERLAP="1")
    def test_decode_keeps_deferred_dispatch(self):
        self.m = self.f.dispatch(self.m)
        self.assertFalse(self.m._gd35_prefill_overlap)
        self.reserve()
        self.c.finish_forward()
        self.c.start_load_kv(None)
        self.assertEqual(self.m._gd35_submit_phase, "graph")
        self.assertEqual(self.f.trace, self.full)

    @patch.dict(os.environ, D35_PREFILL_OVERLAP="1")
    def test_multitoken_pre_forward_after_flush(self):
        self.m = self.f.dispatch(self.m, work=2)
        self.assertTrue(self.m._gd35_prefill_overlap)
        self.c.handle_preemptions(self.m)
        self.assertEqual(self.f.trace, self.full)
        self.assertIsNone(self.c._reserved_meta)
        self.c._connector_metadata = self.m
        self.c.finish_forward()
        self.c.start_load_kv(None)
        self.assertFalse(hasattr(self.m, "_gd35_submit_phase"))
        self.assertEqual(self.f.trace, self.full)

    def test_graph_once_after_store_flush(self):
        self.reserve()
        self.c.finish_forward()
        self.assertEqual(self.f.trace, self.full)
        self.assertEqual(self.m._gd35_submit_phase, "graph")
        self.c.finish_forward()
        self.c.start_load_kv(None)
        self.assertEqual(self.f.trace, self.full)
        self.assertIsNone(self.c._reserved_meta)
        self.assertIsNone(self.c._overlap_meta)
        with self.assertRaisesRegex(RuntimeError, "repeated"):
            self.c.start_load_kv(None)

    def test_runner_without_finish_forward(self):
        self.reserve()
        self.c.start_load_kv(None)
        self.assertEqual(self.f.trace, self.full)
        self.assertEqual(self.m._gd35_submit_phase, "sample")

    @patch.dict(os.environ, D35_SUBMIT_AFTER="sample", D35_READER_OFFSET_US="5000")
    def test_only_single_token_steps_request_offset(self):
        self.m = self.f.dispatch(self.m, work=2)
        self.assertFalse(hasattr(self.m, "_gd35_reader_offset_us"))
        self.m = self.f.dispatch(self.m)
        self.assertEqual(self.m._gd35_reader_offset_us, 5000)
        self.reserve()
        self.c.start_load_kv(None)
        self.assertEqual(self.m._gd35_submit_phase, "sample")
        self.assertEqual(self.f.trace, self.full)

    @patch.dict(os.environ, D35_READER_OFFSET_US="5000")
    def test_reject_shift_without_sample_hook(self):
        with self.assertRaisesRegex(ValueError, "Reader offset"):
            self.f.dispatch(self.m)

    @patch.dict(os.environ, D35_SUBMIT_AFTER="sample")
    def test_after_sampling(self):
        self.reserve()
        self.c.finish_forward()
        self.assertEqual(self.f.trace, [2])
        self.c.start_load_kv(None)
        self.assertEqual(self.f.trace, self.full)
        self.assertEqual(self.m._gd35_submit_phase, "sample")

    def test_reservation_must_match(self):
        self.reserve()
        with self.assertRaisesRegex(RuntimeError, "Previous Guard"):
            self.c.handle_preemptions(self.m)
        self.c._connector_metadata = self.f.metadata()
        with self.assertRaisesRegex(RuntimeError, "Mismatched"):
            self.c.finish_forward()
        self.assertEqual(self.f.trace, [2])

    def test_uncertified_keeps_event_path(self):
        del self.m._gd35_reader_seq
        self.c.handle_preemptions(self.m)
        self.assertEqual(self.f.trace, self.full)
        self.assertIsNone(self.c._reserved_meta)

    def test_partial_dispatch_fails_closed(self):
        self.reserve()
        with patch.object(self.f.bridge, "start_kv_transfers", side_effect=ValueError):
            with self.assertRaises(ValueError):
                self.c.finish_forward()
        with self.assertRaisesRegex(RuntimeError, "Missing"):
            self.c.start_load_kv(None)
        self.assertEqual(self.f.trace, [2])
