# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the actual CPU submission loop against a recording driver."""

import ctypes
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from gd35.reader_submit import Submitter

DRIVER = """
#include <stddef.h>
#include <stdint.h>
typedef int CUresult;
typedef uint64_t CUdeviceptr;
typedef struct {int srcAccessOrder;} CUmemcpyAttributes;
typedef void *CUstream;
typedef int CUevent;
enum {CUDA_SUCCESS, CUDA_ERROR_INVALID_VALUE, CU_EVENT_BLOCKING_SYNC,
      CU_MEMCPY_SRC_ACCESS_ORDER_ANY, CU_EVENT_DISABLE_TIMING};
static int next, seq, done, submitted, destroyed;
static int events[3];
CUresult cuEventCreate(int *p, int flags) {
    if (flags != 6 || next >= 2) return 9;
    *p = ++next;
    return 0;
}
CUresult cuEventDestroy(int e) { destroyed++; return 0; }
CUresult cuEventSynchronize(int e) {
    done = events[e];
    return 0;
}
CUresult cuEventRecord(int e, CUstream stream) {
    if (events[e] > done) return 14;
    events[e] = ++seq;
    return 0;
}
CUresult cuMemcpyBatchAsync(CUdeviceptr *dst, CUdeviceptr *src, size_t *size,
                            size_t n, CUmemcpyAttributes *attrs, size_t *index,
                            size_t count, CUstream stream) {
    if (seq - done >= 2 || !n || n > 8 || attrs->srcAccessOrder != 3 ||
        *index || count != 1 || (uintptr_t)stream != 42) return 20;
    for (int i = 0; i < n; ++i) {
        if (src[i] != submitted+1 || dst[i] != submitted+1001 ||
            size[i] != 64) return 33;
        submitted++;
    }
    return 0;
}
int result(void) { return done*10000 + destroyed*1000 + submitted; }
"""


class Vector:
    device = SimpleNamespace(type="cpu")
    dtype = ctypes.c_int64
    ndim = 1

    def __init__(self, values):
        self.buffer = (ctypes.c_int64 * len(values))(*values)
        self.shape = (len(values),)

    def is_contiguous(self):
        return True

    def numel(self):
        return len(self.buffer)

    def data_ptr(self):
        return ctypes.addressof(self.buffer)


class SubmitTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(
            patch.dict(sys.modules, torch=SimpleNamespace(int64=Vector.dtype))
        )
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (folder / "cuda.h").write_text(DRIVER)
        lib = folder / "test.so"
        subprocess.run(
            [
                "cc",
                "-std=c11",
                "-shared",
                "-fPIC",
                "-I",
                str(folder),
                str(Path(__file__).parent / "gd35/reader_submit.c"),
                "-o",
                str(lib),
            ],
            check=True,
        )
        self.driver = ctypes.CDLL(str(lib))
        self.reader = object.__new__(Submitter)
        self.reader.fn = self.driver.gd35_restore
        self.reader.fn.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_size_t] * 3
        self.p = SimpleNamespace(
            direction="deliver",
            stream=SimpleNamespace(cuda_stream=42),
            descriptors=(
                Vector(range(1, 30)),
                Vector(range(1001, 1030)),
                Vector([64] * 29),
            ),
        )

    def test_native_event_flags(self):
        # Compile through the real constructor. Substitute only the CUDA
        # header, stub library and expected event flags.
        run = subprocess.run
        for option, expected in [("0", 6), ("1", 4)]:
            with (
                self.subTest(spin=option),
                patch.dict(os.environ, D35_NATIVE_EVENT_SPIN=option),
                tempfile.TemporaryDirectory() as folder,
            ):
                header = DRIVER.replace("flags != 6", f"flags != {expected}")
                (Path(folder) / "cuda.h").write_text(header)

                def compile_fake(command, **kwargs):
                    i = command.index("-I/usr/local/cuda/include")
                    command[i] = f"-I{folder}"
                    self.assertEqual(command[-1], "-lcuda")
                    return run(command[:-2], **kwargs)

                with patch("subprocess.run", side_effect=compile_fake):
                    reader = Submitter()
                self.assertEqual(reader.native_event_spin, option == "1")
                reader.submit(self.p, 8)

    def test_reject_invalid_native_event_setting(self):
        with patch.dict(os.environ, D35_NATIVE_EVENT_SPIN="maybe"):
            with self.assertRaisesRegex(ValueError, "D35_NATIVE_EVENT_SPIN"):
                Submitter()

    def test_native_drain_order(self):
        # The four 8-page batches end at 8, 16, 24 and 29 pages. Encode
        # the sequence number of the fence actually waited on each time.
        cases = [
            (0, 124),  # refill on oldest, final wait on latest
            (8, 1234),  # depth one
            (16, 24),  # two then empty
            (32, 124),  # no extra drain after a short last window
        ]
        self.enterContext(patch.dict(os.environ, D35_NATIVE_EVENT_SPIN="0"))
        run = subprocess.run
        for pages, waits in cases:
            with (
                self.subTest(drain=pages),
                patch.dict(os.environ, D35_DMA_DRAIN_PAGES=str(pages)),
                tempfile.TemporaryDirectory() as folder,
            ):
                header = DRIVER.replace(
                    "    done = events[e];",
                    "    static int log; log = log*10 + events[e];"
                    f" if (events[e] == 4 && log != {waits}) return 60;"
                    " done = events[e];",
                )
                (Path(folder) / "cuda.h").write_text(header)

                def compile_fake(command, **kwargs):
                    i = command.index("-I/usr/local/cuda/include")
                    command[i] = f"-I{folder}"
                    return run(command[:-2], **kwargs)

                with patch("subprocess.run", side_effect=compile_fake):
                    reader = Submitter()
                self.assertEqual(reader.drain_pages, pages)
                reader.submit(self.p, 8)

    def test_invalid_drain_settings(self):
        for drain, spin in [("-1", "0"), ("24", "0"), ("16", "1")]:
            with (
                self.subTest(drain=drain, spin=spin),
                patch.dict(
                    os.environ, D35_DMA_DRAIN_PAGES=drain, D35_NATIVE_EVENT_SPIN=spin
                ),
                self.assertRaises(ValueError),
            ):
                Submitter()

    def test_short_tail(self):
        self.reader.submit(self.p, 8)
        self.assertEqual(self.driver.result(), 42029)

    def test_native_four_pages(self):
        # Seven full batches and a one-page tail. The fake CUDA driver
        # rejects any out-of-order descriptor or third pending batch.
        self.reader.submit(self.p, 4)
        self.assertEqual(self.driver.result(), 82029)

    def test_four_pages_late_failure(self):
        self.p.descriptors[1].buffer[26] = 9
        with self.assertRaisesRegex(RuntimeError, "status 33"):
            self.reader.submit(self.p, 4)
        self.assertEqual(self.driver.result(), 52026)

    def test_native_reject_nonwindow(self):
        for n in (0, 1, 2, 3, 5, 7, 12, 64):
            with self.subTest(n=n), self.assertRaises(ValueError):
                self.reader.submit(self.p, n)
        self.assertEqual(self.driver.result(), 0)

    def test_partial_submit_is_fatal(self):
        self.p.descriptors[1].buffer[19] = 9
        with self.assertRaisesRegex(RuntimeError, "status 33"):
            self.reader.submit(self.p, 8)
        self.assertEqual(self.driver.result(), 12019)

    def test_reject_before_submit(self):
        self.p.direction = "fill"
        with self.assertRaises(ValueError):
            self.reader.submit(self.p, 8)
        self.p.direction = "deliver"
        self.p.descriptors[0].is_contiguous = lambda: False
        with self.assertRaises(ValueError):
            self.reader.submit(self.p, 8)
        self.assertEqual(self.driver.result(), 0)
