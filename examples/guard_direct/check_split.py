# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the two-stream shared-reader protocol."""

import unittest
from unittest.mock import MagicMock

from gd35.local_batch import _Pending
from gd35.readers import _Split


class SplitTests(unittest.TestCase):
    def setUp(self):
        self.cuda = MagicMock()
        self.kernel = MagicMock()
        self.dma = MagicMock()
        self.copier = _Split(self.cuda, self.kernel, 40)
        self.log = []
        self.kernel.submit.side_effect = lambda p: self.log.append("gather")
        self.cuda.copy.side_effect = lambda *a, **k: self.log.append("dma")
        self.dma.wait_event.side_effect = lambda e: self.log.append("wait")

    def batch(self, size):
        ds = (list(range(size)), list(range(5000, 5000 + size)), [8] * size)
        final = MagicMock()
        final.record.side_effect = lambda s: self.log.append("done")
        return _Pending("deliver", self.dma, final, ds)

    def test_all_pages_once_then_join(self):
        for percent in (40, 50, 60):
            self.copier.percent = percent
            for size in [16, 17, 21, 63, 64, 65, 255, 256, 768, 3108]:
                self.log.clear()
                batch = self.batch(size)
                cut = self.copier.submit(batch)
                self.assertEqual(self.log, ["gather", "dma", "wait", "done"])
                self.assertLessEqual(abs(cut - size * percent / 100), 8)
                if size >= 64:
                    self.assertEqual(cut % 16, 0)
                (first,) = self.kernel.submit.call_args.args
                self.assertIs(first.stream, self.kernel.stream)
                self.assertIs(first.event, self.copier.done)
                rest = self.cuda.copy.call_args.args
                for x, y, original in zip(
                    first.descriptors, rest, batch.descriptors, strict=True
                ):
                    self.assertEqual(len(x), cut)
                    self.assertEqual(x + y, original)
                self.dma.wait_event.assert_called_with(first.event)
                batch.event.record.assert_called_once_with(self.dma)

    def test_small(self):
        for n in (1, 15):
            batch = self.batch(n)
            self.assertEqual(self.copier.submit(batch), 0)
            self.cuda.launch.assert_called_with(batch)
        self.kernel.submit.assert_not_called()

    def test_no_early_completion_on_partial_failure(self):
        for op in (self.kernel.submit, self.cuda.copy, self.dma.wait_event):
            op.side_effect = RuntimeError()
            batch = self.batch(80)
            with self.assertRaises(RuntimeError):
                self.copier.submit(batch)
            batch.event.record.assert_not_called()
            op.side_effect = None

    def test_bad_geometry(self):
        batch = self.batch(64)
        batch.descriptors[1].pop()
        with self.assertRaises(ValueError):
            self.copier.submit(batch)
        with self.assertRaises(ValueError):
            self.copier.submit(self.batch(0))
        batch = self.batch(64)
        batch.stream = self.kernel.stream
        with self.assertRaises(ValueError):
            self.copier.submit(batch)
        self.kernel.submit.assert_not_called()


if __name__ == "__main__":
    unittest.main()
