# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the gather setup and event protocol. GPU byte checks use --smoke."""

import ctypes
import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call, patch


def _load():
    path = Path(__file__).resolve().parent / "gd35" / "reader_triton.py"
    spec = importlib.util.spec_from_file_location("candidate", path)
    module = importlib.util.module_from_spec(spec)
    triton = MagicMock()
    triton.cdiv.side_effect = lambda x, y: (x + y - 1) // y
    with patch.dict(
        sys.modules,
        {"torch": MagicMock(), "triton": triton, "triton.language": triton.language},
    ):
        spec.loader.exec_module(module)
    return module


class ReaderGather(unittest.TestCase):
    def setUp(self):
        self.module = _load()
        self.rt = Mock()
        self.stream = Mock()
        self.mapped = {}

        def lookup(out, address, flags):
            self.assertEqual(flags, 0)
            ctypes.cast(out, ctypes.POINTER(ctypes.c_void_p))[0] = self.mapped.get(
                address, address
            )
            return 0

        self.rt.lib.cudaHostGetDevicePointer.side_effect = lookup

    def kernel(self, size=3452528, programs=12):
        return self.module.ReaderKernel(
            self.rt, [4096, 8192], size, 32, programs, self.stream
        )

    def test_reject_non_uva_mapping_before_warmup(self):
        self.mapped[8192] = 12288
        with self.assertRaises(RuntimeError):
            self.kernel()
        self.module.torch.empty.assert_not_called()
        self.module._restore.__getitem__.assert_not_called()

    def test_geometry(self):
        for size, programs in [
            (-8, 12),
            (4097, 12),
            (4096, 0),
            (4096, 65),
            (2**44, 12),
        ]:
            with self.assertRaises(ValueError):
                self.kernel(size, programs)
        self.rt.lib.cudaHostGetDevicePointer.assert_not_called()

    def test_descriptor_upload_and_event_order(self):
        k = self.kernel()
        self.stream.synchronize.assert_called_once_with()
        grid = self.module._restore.__getitem__
        grid.assert_called_once_with((12,))
        issue = grid.return_value
        issue.assert_called_once_with(k.device, 3452528 // 8, 2048, num_warps=4)
        events = []
        issue.side_effect = lambda *_a, **_kw: events.append("kernel")
        k.device.__getitem__.return_value.copy_.side_effect = lambda *_a, **_kw: (
            events.append("upload")
        )
        event = Mock()
        event.record.side_effect = lambda *_: events.append("event")
        batch = SimpleNamespace(
            stream=self.stream,
            descriptors=([4096, 8192], [1024, 2048], [3452528] * 2),
            event=event,
        )
        k.submit(batch)
        k.host.__setitem__.assert_called_once_with(0, 2)
        self.assertEqual(
            k.host.__getitem__.call_args_list,
            [call(slice(1, 3)), call(slice(3, 5)), call(slice(None, 5))],
        )
        k.device.__getitem__.assert_called_once_with(slice(None, 5))
        event.record.assert_called_once_with(self.stream)
        self.assertEqual(events, ["upload", "kernel", "event"])
        batch.stream = Mock()
        with self.assertRaises(ValueError):
            k.submit(batch)
        self.assertEqual(events, ["upload", "kernel", "event"])


if __name__ == "__main__":
    unittest.main()
