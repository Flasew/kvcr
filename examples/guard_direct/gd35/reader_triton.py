# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Opt-in packed TP4 restore on a bounded number of CUDA thread blocks."""

import ctypes

import torch
import triton
import triton.language as tl


@triton.jit
def _restore(desc, WORDS: tl.constexpr, TILE: tl.constexpr):
    # Keep the page count on device. The zero-page startup pass specializes
    # exactly the same kernel as live requests of every size.
    pages = tl.load(desc).to(tl.int32)
    tiles: tl.constexpr = tl.cdiv(WORDS, TILE)
    pid = tl.program_id(0)
    step = tl.num_programs(0)
    for idx in tl.range(pid, pages * tiles, step, num_stages=2):
        page = idx // tiles
        offsets = (idx - page * tiles) * TILE + tl.arange(0, TILE)
        src = tl.load(desc + 1 + page).to(tl.pointer_type(tl.uint64))
        dst = tl.load(desc + 1 + pages + page).to(tl.pointer_type(tl.uint64))
        x = tl.load(src + offsets, mask=offsets < WORDS, other=0)
        tl.store(dst + offsets, x, mask=offsets < WORDS)


def _validate_mapped(rt, pools):
    # The gather receives the exact host addresses used by the DMA path.
    # Verify the device can dereference each mapping before accepting work.
    lookup = rt.lib.cudaHostGetDevicePointer
    lookup.restype = ctypes.c_int
    lookup.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
        ctypes.c_uint,
    ]
    for address in pools:
        device_ptr = ctypes.c_void_p()
        rt.CUDART_CHECK(lookup(ctypes.byref(device_ptr), address, 0))
        if device_ptr.value != address or address % 8:
            raise RuntimeError("TP4 gather requires a mapped, aligned UVA source")


class ReaderKernel:
    """Single outstanding gather. Reuse descriptors only after the reader fence."""

    def __init__(self, rt, pools, size, capacity, programs, stream):
        if (
            not 1 <= programs <= 64
            or not 0 < size <= 8 * 2**31
            or size % 8
            or not 1 <= capacity < 2**30
            or capacity * triton.cdiv(size, 16384) >= 2**31 - programs
        ):
            raise ValueError("Invalid TP4 gather geometry")
        _validate_mapped(rt, pools)
        self.size = size
        self.capacity = capacity
        self.programs = programs
        self.stream = stream
        self.host = torch.empty(1 + 2 * capacity, dtype=torch.int64, pin_memory=True)
        with torch.cuda.stream(stream):
            self.device = torch.zeros_like(self.host, device=stream.device)
            self._launch()
        stream.synchronize()

    def _launch(self):
        _restore[(self.programs,)](self.device, self.size // 8, 2048, num_warps=4)

    def submit(self, pending):
        sources, destinations, _ = pending.descriptors
        n = len(sources)
        if (
            pending.stream is not self.stream
            or not 0 < n <= self.capacity
            or len(destinations) != n
        ):
            raise ValueError("Unexpected TP4 gather batch")
        count = 1 + 2 * n
        self.host[0] = n
        self.host[1 : n + 1].copy_(sources)
        self.host[n + 1 : count].copy_(destinations)
        with torch.cuda.stream(self.stream):
            self.device[:count].copy_(self.host[:count], non_blocking=True)
            self._launch()
            pending.event.record(self.stream)
