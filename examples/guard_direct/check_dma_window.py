# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check the sequence of descriptors, event reuse and fail-closed behavior."""

import unittest
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, Mock

from gd35.readers import _windowed


class Vector(list):
    def split(self, n):
        return [self[i : i + n] for i in range(0, len(self), n)]


class Window(unittest.TestCase):
    def setUp(self):
        self.trace = []

        def batch(src, dst, sizes, *, is_src_access_order_any):
            self.assertFalse(is_src_access_order_any)
            self.assertEqual([i + 100 for i in src], dst)
            self.assertEqual(sizes, [64] * len(src))
            self.trace.append(tuple(src))

        self.cuda = NS(torch=MagicMock(), device=0, copy=batch)
        self.pending = NS(
            direction="deliver",
            stream=object(),
            event=Mock(),
            descriptors=(Vector(range(29)), Vector(range(100, 129)), Vector([64] * 29)),
        )
        self.fences = [Mock(), Mock()]
        for k, fence in enumerate(self.fences):
            fence.synchronize.side_effect = lambda n=k: self.trace.append(n)
            fence.record.side_effect = lambda s, n=k: self.trace.append((s, n))

    def test_window(self):
        _windowed(self.cuda, self.pending, 8, self.fences)
        s = self.pending.stream
        self.assertEqual(
            self.trace,
            [
                tuple(range(8)),
                (s, 0),
                tuple(range(8, 16)),
                (s, 1),
                0,
                tuple(range(16, 24)),
                (s, 0),
                1,
                tuple(range(24, 29)),
                (s, 1),
            ],
        )
        self.pending.event.record.assert_called_once_with(s)

    def test_no_final_record_after_failed_wait(self):
        self.fences[0].synchronize.side_effect = RuntimeError("failed DMA")
        with self.assertRaisesRegex(RuntimeError, "failed DMA"):
            _windowed(self.cuda, self.pending, 8, self.fences)
        self.assertEqual(len(self.trace), 4)
        self.pending.event.record.assert_not_called()

    def test_no_stores(self):
        self.pending.direction = "fill"
        with self.assertRaises(ValueError):
            _windowed(self.cuda, self.pending, 8, self.fences)
        self.assertFalse(self.trace)
