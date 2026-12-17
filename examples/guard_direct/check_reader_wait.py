# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the blocking reader event with file-backed TP4 pools and fake DMA."""

import os
import unittest
from unittest.mock import Mock, patch

import check_readers as base
from gd35.local_batch import _Cuda


class BlockingReaders(base.Readers):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, D35_READER_BLOCKING="1"))
        super().setUp()
        for reader in self.readers:
            cuda = reader.cuda
            event = cuda.torch.cuda.Event.return_value
            event.synchronize.side_effect = cuda.synchronize
            # Keep the fake byte copy but exercise production event recording.
            cuda.torch.cuda.device = unittest.mock.MagicMock()
            cuda.torch.cuda.stream = unittest.mock.MagicMock()
            cuda.copy = Mock(side_effect=self._copy(cuda))
            cuda.launch = _Cuda.launch.__get__(cuda)

    @staticmethod
    def _copy(cuda):
        def copy(src, dst, sizes, *, is_src_access_order_any):
            base.FakeCuda.launch(cuda, base.NS(descriptors=(src, dst, sizes)))

        return copy

    def test_rerecord_and_wait_each_time(self):
        for iteration in (1, 2):
            stalled = self.readers[iteration].cuda
            stalled.release.clear()
            for reader in self.readers:
                reader.cuda.issued.clear()
            tasks = self.exchange()
            for reader in self.readers:
                cuda = reader.cuda
                self.assertTrue(cuda.issued.wait(3))
                cuda.torch.cuda.Event.assert_called_once_with(blocking=True)
                event = cuda.torch.cuda.Event.return_value
                self.assertEqual(event.record.call_count, iteration)
                self.assertEqual(event.synchronize.call_count, iteration)
            self.assertFalse(any(task.done() for task in tasks))
            stalled.release.set()
            self.assertTrue(all(task.result(timeout=5) for task in tasks))

    def test_failure_after_a_success_cannot_reuse_old_completion(self):
        self.assertTrue(all(task.result(timeout=5) for task in self.exchange()))
        cuda = self.readers[0].cuda
        cuda.fail = True
        self.assert_fatal()
        event = cuda.torch.cuda.Event.return_value
        self.assertEqual(event.record.call_count, 1)
        self.assertEqual(event.synchronize.call_count, 1)
        self.assertIsNotNone(self.readers[0].pending)


if __name__ == "__main__":
    unittest.main()
