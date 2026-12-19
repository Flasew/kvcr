# SPDX-License-Identifier: Apache-2.0
"""Probe one aligned Linux PMD at a time, outside measured runs.

    python3 -B scratch.py [--populate] [--private]

No CUDA, service processes, persistent files, or host setting changes. JSONL
stdout. A successful MADV_COLLAPSE alone does not prove the PMD is mapped.
"""

import argparse
import contextlib
import ctypes
import errno
import json
import mmap
import os
import re
import tempfile
import time
from pathlib import Path

THP = Path("/sys/kernel/mm/transparent_hugepage")
SIZE = int((THP / "hpage_pmd_size").read_text())
PAGE = mmap.PAGESIZE
LIBC = ctypes.CDLL(None, use_errno=True)
LIBC.mmap.argtypes = (
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_longlong,
)
LIBC.mmap.restype = ctypes.c_void_p
FIELDS = {
    "Size",
    "KernelPageSize",
    "MMUPageSize",
    "Rss",
    "ShmemPmdMapped",
    "FilePmdMapped",
    "AnonHugePages",
    "THPeligible",
    "Locked",
    "VmFlags",
}
COUNTERS = {
    "pgmigrate_success",
    "pgmigrate_fail",
    "compact_stall",
    "compact_daemon_migrate_scanned",
    "thp_collapse_alloc",
    "thp_collapse_alloc_failed",
    "thp_fault_alloc",
    "thp_fault_fallback",
}


def ms(t):
    return round((time.monotonic_ns() - t) / 1e6, 3)


def vm():
    return {
        k: int(v)
        for k, v in (s.split() for s in Path("/proc/vmstat").read_text().splitlines())
        if k in COUNTERS
    }


def smaps(addr):
    selected = False
    fields = {}
    with open("/proc/self/smaps") as src:
        for line in src:
            match = re.match(r"^([a-f\d]+)-([a-f\d]+) ", line)
            if match:
                if selected:
                    break
                selected = int(match[1], 16) <= addr < int(match[2], 16)
            elif selected:
                key, _, data = line.partition(":")
                if key in FIELDS:
                    fields[key] = data.strip()
    if not fields:
        raise RuntimeError("Cannot identify probe VMA")
    return fields


def probe(backing, mode):
    row = {
        "cold_pair_tok_s": 57171,
        "backing": backing,
        "mode": mode,
        "page_bytes": PAGE,
        "pmd_bytes": SIZE,
    }
    start_vm = vm()
    started = time.monotonic_ns()
    with contextlib.ExitStack() as cleanup:
        if backing == "tmpfs":
            # O_TMPFILE or immediately unlinked. Never reuse a live pool.
            f = cleanup.enter_context(tempfile.TemporaryFile(dir="/dev/shm"))
            fd = f.fileno()
        elif backing == "memfd":
            fd = os.memfd_create("kvcr-probe", os.MFD_CLOEXEC)
            cleanup.callback(os.close, fd)
        else:
            fd = -1
        if fd >= 0:
            t = time.monotonic_ns()
            os.ftruncate(fd, SIZE)
            os.posix_fallocate(fd, 0, SIZE)
            row["fallocate_ms"] = ms(t)
        # MAP_FIXED replaces only part of this probe's own reservation. The
        # mmap object unmaps the complete range, including the replacement.
        reserve = cleanup.enter_context(
            mmap.mmap(-1, 2 * SIZE, flags=mmap.MAP_ANONYMOUS | mmap.MAP_PRIVATE)
        )
        base = ctypes.addressof(ctypes.c_char.from_buffer(reserve))
        offset = (-base) % SIZE
        addr = base + offset
        flags = mmap.MAP_SHARED if fd >= 0 else mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS
        if mode == "populate":
            flags |= getattr(mmap, "MAP_POPULATE", 0x8000)
        t = time.monotonic_ns()
        ptr = LIBC.mmap(
            addr,
            SIZE,
            mmap.PROT_READ | mmap.PROT_WRITE,
            flags | getattr(mmap, "MAP_FIXED", 0x10),
            fd,
            0,
        )
        if ptr != addr:
            raise OSError(ctypes.get_errno(), "aligned mmap")
        row["map_ms"] = ms(t)
        reserve.madvise(mmap.MADV_DONTFORK, offset, SIZE)

        def advise(key, advice):
            t = time.monotonic_ns()
            code = 0
            try:
                reserve.madvise(advice, offset, SIZE)
            except OSError as exc:
                code = exc.errno
            row[key] = {
                "errno": code,
                "status": errno.errorcode.get(code, "OK"),
                "ms": ms(t),
            }

        def touch():
            t = time.monotonic_ns()
            for pos in range(offset, offset + SIZE, PAGE):
                reserve[pos] = 1
            row["touch_ms"] = ms(t)

        advise("hugepage", mmap.MADV_HUGEPAGE)
        if mode != "untouched":
            touch()
        row["before"] = smaps(addr)
        advise("collapse", getattr(mmap, "MADV_COLLAPSE", 25))
        if mode == "untouched":
            touch()
        row["after"] = smaps(addr)
        field = "AnonHugePages" if fd < 0 else "ShmemPmdMapped"
        row["pmd_visible"] = int(row["after"].get(field, "0").split()[0]) * 1024 >= SIZE
        close_begin = time.monotonic_ns()
        reserve.close()
        row["unmap_ms"] = ms(close_begin)
        t = time.monotonic_ns()
    row["close_ms"] = ms(t)
    row["total_ms"] = ms(started)
    row["node_vm_delta"] = {
        k: v - start_vm[k] for k, v in vm().items() if k in start_vm
    }
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--populate", action="store_true", help="also test MAP_POPULATE plus touch"
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="also test an unshareable private anonymous control",
    )
    args = parser.parse_args()
    if not PAGE <= SIZE <= 512 << 20 or SIZE % PAGE or SIZE & (SIZE - 1):
        raise SystemExit("Unexpected Linux PMD size")
    backings = ["tmpfs", "memfd"] + (["anon_private"] if args.private else [])
    for backing in backings:
        modes = (
            ["touch"]
            if backing == "anon_private"
            else ["untouched", "touch"] + (["populate"] if args.populate else [])
        )
        for mode in modes:
            try:
                result = probe(backing, mode)
            except (OSError, AttributeError) as exc:
                result = {
                    "cold_pair_tok_s": 57171,
                    "backing": backing,
                    "mode": mode,
                    "error": type(exc).__name__,
                    "errno": getattr(exc, "errno", None),
                }
            print(json.dumps(result, sort_keys=True), flush=True)
