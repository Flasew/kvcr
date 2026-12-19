# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Four GPU descriptor-order test. Run on an idle GB200 worker only."""

import ctypes
import mmap
import os
import random
from pathlib import Path

import torch
from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary

RANKS = range(4)
PAGE = 3452528
COUNT = 64
N = 4 * COUNT
SIZE = PAGE * COUNT
assert __debug__ and torch.cuda.device_count() == 4
rt = CudaRTLibrary()
regions = []
sources = []
dst = []
events = []
cpus = os.sched_getaffinity(0)


def allocate():
    for i, core in enumerate((10, 44, 80, 114)):
        os.sched_setaffinity(0, {core})
        m = mmap.mmap(-1, SIZE, flags=mmap.MAP_SHARED | mmap.MAP_ANONYMOUS)
        addr = ctypes.addressof(ctypes.c_char.from_buffer(m))
        for j in range(COUNT):
            ctypes.memset(addr + j * PAGE, i * COUNT + j, PAGE)
        line = next(
            x
            for x in Path("/proc/self/numa_maps").read_text().splitlines()
            if x.startswith(format(addr, "x") + " ")
        )
        nodes = {
            int(p[1]): int(p.split("=")[1])
            for p in line.split()
            if p.startswith("N") and "=" in p
        }
        assert set(nodes) == {i // 2}, nodes
        regions.append(m)
        sources.append(addr)
        print("placement", i, nodes, flush=True)
        torch.cuda.set_device(i)
        dst.append(torch.empty((N, PAGE), device=f"cuda:{i}", dtype=torch.uint8))
        events.append([torch.cuda.Event(enable_timing=True) for _ in range(2)])
        assert not rt.cudaHostRegister(addr, SIZE)
    os.sched_setaffinity(0, cpus)


def descriptors(rank, pattern):
    slots = list(range(COUNT))
    random.Random(53).shuffle(slots)
    if pattern == "group":
        order = [rank] + [i for i in RANKS if i != rank]
    else:
        order = [rank ^ x for x in (0, 2, 1, 3)]
    if pattern == "stripe":
        ids = [i * COUNT + s for s in slots for i in order]
    elif pattern == "zip":
        ids = [
            i * COUNT + s
            for j in range(0, COUNT, 4)
            for i in order
            for s in slots[j : j + 4]
        ]
    else:
        ids = [i * COUNT + s for i in order for s in slots]
    assert sorted(ids) == list(range(N))
    host = [sources[idx // COUNT] + idx % COUNT * PAGE for idx in ids]
    gpu = [dst[rank].data_ptr() + idx * PAGE for idx in ids]
    return tuple(
        torch.tensor(values, dtype=torch.int64, device="cpu")
        for values in (host, gpu, [PAGE] * N)
    )
