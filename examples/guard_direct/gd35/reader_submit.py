# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU submission loop for pinned, claimed host slots on the CUDA 13 driver."""

import ctypes
import subprocess
import tempfile
from pathlib import Path


class Submitter:
    def __init__(self):
        # Build once when the reader starts. No cross-process library cache,
        # imports on the copy path or fallback after an ambiguous CUDA error.
        with tempfile.TemporaryDirectory(prefix="gd35-copy-") as folder:
            lib = Path(folder) / "submit.so"
            subprocess.run(
                [
                    "cc",
                    "-std=c11",
                    "-O3",
                    "-fPIC",
                    "-shared",
                    "-I/usr/local/cuda/include",
                    str(Path(__file__).with_suffix(".c")),
                    "-o",
                    str(lib),
                    "-L/usr/local/cuda/lib64/stubs",
                    "-lcuda",
                ],
                check=True,
                timeout=60,
            )
            self.fn = ctypes.CDLL(str(lib)).gd35_restore
        ptr, size = ctypes.c_void_p, ctypes.c_size_t
        self.fn.argtypes = (ptr, ptr, ptr, size, size, ptr)
        self.fn.restype = ctypes.c_int

    def submit(self, pending, burst):
        import torch

        src, dst, sizes = pending.descriptors
        if (
            pending.direction != "deliver"
            or burst not in (8, 16, 32)
            or not pending.stream.cuda_stream
            or not src.numel()
            or any(
                d.device.type != "cpu"
                or d.dtype != torch.int64
                or d.ndim != 1
                or d.shape != src.shape
                or not d.is_contiguous()
                for d in (src, dst, sizes)
            )
        ):
            raise ValueError("Invalid shared restore descriptors")
        # CDLL releases the GIL until the last event has completed.
        status = self.fn(
            src.data_ptr(),
            dst.data_ptr(),
            sizes.data_ptr(),
            src.numel(),
            burst,
            pending.stream.cuda_stream,
        )
        if status:
            raise RuntimeError(f"TP restore failed with CUDA driver status {status}")
