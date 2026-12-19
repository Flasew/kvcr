# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bound the DMA queue to two launches. Measure interference between TP4 KV restores and an independent input H2D.

Check locally with check_native.py. The timing loop runs on an idle, dedicated GB200 pod.
The helper module bandwidth.py is imported only inside main, after staging.
"""

import argparse
import json
import math
import os
import random
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

RANKS = range(4)
CORES = (10, 44, 80, 114)
PAGES = 256
PAGE = 3452528
INPUT = 64 * 1024
# (launch pages, full drain interval in pages). Zero drain means refill.
SEGMENTS = (
    (16, 0),
    (4, 4),
    (8, 8),
    (16, 16),
    (32, 32),
    (8, 16),
    (16, 32),
    (16, 48),
    (16, 64),
    (32, 64),
)
WARMUP = 3
DEFAULT_SEED = 196
DEFAULT_REPS = 64


def plan(reps, seed):
    """Use the same stratified random offset for every arm in a round."""
    rng = random.Random(seed)
    offsets = [0.5 + 7.5 * (j + rng.random()) / reps for j in range(reps)]
    rng.shuffle(offsets)
    for rep in range(-WARMUP, reps):
        variants = [(0, True)] + [(n, True) for n in SEGMENTS]
        if rep < 0 or rep % 4 == 0:
            variants += [(n, False) for n in SEGMENTS]
        rng.shuffle(variants)
        for n, probe in variants:
            yield rep, n, probe, offsets[rep] if probe else None


def disjoint(addr, size, base, length):
    return addr + size <= base or base + length <= addr


def prepare(b, torch, rank):
    """Prebuild the zip4 descriptors outside the timed batch loop."""
    default = torch.cuda.default_stream(rank)
    restore = torch.cuda.Stream(device=rank)
    assert torch.cuda.current_stream(rank) == default
    assert restore.cuda_stream and restore.cuda_stream != default.cuda_stream
    host = torch.empty(INPUT, dtype=torch.uint8, device="cpu", pin_memory=True)
    gpu = torch.empty(INPUT, dtype=torch.uint8, device=f"cuda:{rank}")
    assert host.is_pinned() and gpu.is_contiguous()
    assert all(disjoint(host.data_ptr(), INPUT, p, b.SIZE) for p in b.sources)
    base = b.dst[rank].data_ptr()
    assert disjoint(gpu.data_ptr(), INPUT, base, PAGES * PAGE)
    src, dst, sizes = b.descriptors(rank, "zip")
    # Each GPU writes the rows in reverse. Validate the exact permutation and
    # unique slots as well as the whole memory extent after every trial.
    ids = [(p - base) // PAGE for p in dst.tolist()]
    assert sorted(ids) == list(range(PAGES))
    assert dst.tolist() == [base + j * PAGE for j in ids]
    assert src.tolist() == [b.sources[j // b.COUNT] + j % b.COUNT * PAGE for j in ids]
    assert sizes.tolist() == [PAGE] * PAGES
    dst.copy_(2 * base + (PAGES - 1) * PAGE - dst)
    labels = torch.arange(PAGES, device=gpu.device).flip(0).to(torch.uint8).view(-1, 1)
    events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
    return default, restore, host, gpu, (src, dst, sizes), labels, events


def arm(row):
    n, d = row["pages_per_launch"], row["drain_pages"]
    assert type(n) is int and type(d) is int and row["spin"] is False
    assert (n, d) in SEGMENTS or (n, d) == (0, 0)
    return (n, d) if n else 0


def reader(b, torch, rank, trials, barrier, native):
    """One OS thread per device. No rank waits on another rank's CUDA event."""

    pool = None

    try:
        os.sched_setaffinity(0, {CORES[rank]})
        torch.cuda.set_device(rank)
        default, restore, host, gpu, descriptors, labels, events = prepare(
            b, torch, rank
        )
        first, last, begin, end = events
        # Keep a second host dispatcher free to enqueue independent model input.
        # Each launch still runs in order on the non-default restore stream.

        pending = SimpleNamespace(
            direction="deliver", stream=restore, descriptors=descriptors
        )
        pool = ThreadPoolExecutor(max_workers=1)

        def issue(n):
            os.sched_setaffinity(0, {CORES[rank] + 1})
            torch.cuda.set_device(rank)
            # The native call includes the final event synchronization, so
            # the two wrapper events include any idle gaps and return cost.
            cpu = time.thread_time_ns()
            native[n[1]].submit(pending, n[0])
            cpu = time.thread_time_ns() - cpu
            last.record(restore)
            return time.perf_counter_ns(), cpu

        results = []
        now = time.perf_counter_ns
        for index, (rep, n, probe, target) in enumerate(trials):
            # Poison the destinations and drain all setup work before timing.
            marker = (rank + 4 * index) % 256
            if n:
                b.dst[rank].copy_(~labels)
            if probe:
                host.fill_(marker)
                gpu.fill_(255 - marker)
            default.synchronize()
            barrier.wait()
            start = now()
            if n:
                first.record(restore)
                future = pool.submit(issue, n)
            if probe:
                # Sleep only until the target. A long enqueue or host scheduling
                # delay is visible in actual_ms and explicitly counted below.
                remaining = (start + target * 1e6 - now()) / 1e9
                if remaining > 0:
                    time.sleep(remaining)
                active = bool(n and (not future.done() or not last.query()))
                issued = now()
                begin.record(default)
                gpu.copy_(host, non_blocking=True)
                end.record(default)
                posted = now()
                end.synchronize()
                received = now()
            if n:
                returned, cpu = future.result()
                last.synchronize()
            done = now()
            # Prevent byte checks or next-round work on any rank from
            # contaminating another rank's outstanding probe or restore.
            barrier.wait()
            row = {"rank": rank, "start_ns": start, "done_ns": done}
            if n:
                assert torch.all(b.dst[rank] == labels).item(), (rank, index, "KV")
                row.update(
                    restore_stream_span_ms=first.elapsed_time(last),
                    restore_return_ms=(returned - start) / 1e6,
                    native_thread_ms=cpu / 1e6,
                )
            if probe:
                assert torch.all(gpu == marker).item(), (rank, index, "input")
                row.update(
                    active=active,
                    actual_ms=(issued - start) / 1e6,
                    cpu_ms=(received - issued) / 1e6,
                    enqueue_ms=(posted - issued) / 1e6,
                    cuda_ms=begin.elapsed_time(end),
                    cuda_offset_ms=first.elapsed_time(begin) if n else None,
                )
            if rep >= 0:
                results.append(row)
        return results
    except BaseException:
        barrier.abort()
        raise
    finally:
        if pool is not None:
            pool.shutdown(wait=True)


def stats(values):
    ordered = sorted(values)
    if not ordered:
        return None
    return {
        "p50": statistics.median(ordered),
        "p95": ordered[math.ceil(0.95 * len(ordered)) - 1],
    }


def summarize(trials):
    """Rank latencies and the slowest rank per trial. Throughput uses TP4 wall time."""
    idle = {
        (t["rep"], r["rank"]): r["cpu_ms"]
        for t in trials
        if not arm(t)
        for r in t["ranks"]
    }
    for n, probe in [(0, True)] + [
        (n, probe) for n in SEGMENTS for probe in (True, False)
    ]:
        selected = [t for t in trials if (arm(t), t["probe"]) == (n, probe)]
        rows = [r for t in selected for r in t["ranks"]]
        summary = {
            "pages_per_launch": n[0] if n else 0,
            "drain_pages": n[1] if n else 0,
            "spin": False,
            "probe": probe,
            "reps": len(selected),
            "verified": True,
            "cold_pair_tok_s": 57171,
            "launch_skew_ms": stats(
                (
                    max(r["start_ns"] for r in t["ranks"])
                    - min(r["start_ns"] for r in t["ranks"])
                )
                / 1e6
                for t in selected
            ),
        }
        if n:
            wall = stats(
                (
                    max(r["done_ns"] for r in t["ranks"])
                    - min(r["start_ns"] for r in t["ranks"])
                )
                / 1e6
                for t in selected
            )
            # With a probe, the denominator includes both transfers and any
            # late injection. The probe-free trials isolate restore bandwidth.
            summary.update(
                wall_ms=wall,
                aggregate_GB_s=4 * PAGES * PAGE / wall["p50"] / 1e6,
                restore_stream_span_ms=stats(r["restore_stream_span_ms"] for r in rows),
                restore_return_ms=stats(r["restore_return_ms"] for r in rows),
                native_thread_ms=stats(r["native_thread_ms"] for r in rows),
            )
        if probe:
            for key in ("actual_ms", "cpu_ms", "enqueue_ms", "cuda_ms"):
                summary[key] = stats(r[key] for r in rows)
            summary["slowest_cpu_ms"] = stats(
                max(r["cpu_ms"] for r in t["ranks"]) for t in selected
            )
            if n:
                active = [r for r in rows if r["active"]]
                summary.update(
                    active=len(active),
                    probes=len(rows),
                    paired_cpu_delta_ms=stats(
                        r["cpu_ms"] - idle[t["rep"], r["rank"]]
                        for t in selected
                        for r in t["ranks"]
                    ),
                    active_cpu_ms=stats(r["cpu_ms"] for r in active),
                    active_cuda_ms=stats(r["cuda_ms"] for r in active),
                    cuda_offset_ms=stats(r["cuda_offset_ms"] for r in rows),
                )
        yield summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=DEFAULT_REPS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("CUDA registration and byte checks require assertions")
    assert 20 <= args.reps <= 256

    import bandwidth as b
    import torch

    assert (b.N, b.PAGE, b.COUNT, b.SIZE) == (PAGES, PAGE, 64, PAGE * 64)
    assert torch.cuda.device_count() == 4
    assert set(CORES).union(c + 1 for c in CORES).issubset(b.cpus)
    print(
        "CE_CONFIG",
        json.dumps(
            {
                "model": "independent default-stream copy",
                "input_bytes": INPUT,
                "restore_bytes_per_gpu": PAGES * PAGE,
                "page_bytes": PAGE,
                "order": "zip4",
                "any_order": True,
                "native": True,
                "drain_comparison": True,
                "segments": SEGMENTS,
                "cold_pair_tok_s": 57171,
                "window": 2,
                "seed": args.seed,
                "reps": args.reps,
                "warmup": WARMUP,
                "cpus": CORES,
                "gpu": [torch.cuda.get_device_name(i) for i in RANKS],
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
            }
        ),
        flush=True,
    )
    from unittest.mock import patch

    from reader_submit import Submitter

    # The libraries are immutable and the CUDA event pairs are per-call.
    native = {}
    for d in sorted({entry[1] for entry in SEGMENTS}):
        with patch.dict(
            os.environ, D35_NATIVE_EVENT_SPIN="0", D35_DMA_DRAIN_PAGES=str(d)
        ):
            native[d] = Submitter()
        assert native[d].drain_pages == d and not native[d].native_event_spin
    schedule = list(plan(args.reps, args.seed))
    try:
        b.allocate()
        assert len(b.sources) == 4
        for rank, addr in enumerate(b.sources):
            assert all(disjoint(addr, b.SIZE, p, b.SIZE) for p in b.sources[:rank])
        barrier = threading.Barrier(4, timeout=45)
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [
                pool.submit(reader, b, torch, rank, schedule, barrier, native)
                for rank in RANKS
            ]
        for f in futures:
            if f.exception() and not isinstance(
                f.exception(), threading.BrokenBarrierError
            ):
                f.result()
        measured = [t for t in schedule if t[0] >= 0]
        trials = []
        for (rep, n, probe, target), *ranks in zip(
            measured, *(f.result() for f in futures), strict=True
        ):
            row = {
                "rep": rep,
                "pages_per_launch": n[0] if n else 0,
                "drain_pages": n[1] if n else 0,
                "spin": False,
                "probe": probe,
                "target_ms": target,
                "ranks": ranks,
            }
            trials.append(row)
            print("CE_TRIAL", json.dumps(row, separators=(",", ":")))
        for summary in summarize(trials):
            print("CE_SUMMARY", json.dumps(summary))
    finally:
        os.sched_setaffinity(0, b.cpus)
        for rank in RANKS:
            torch.cuda.synchronize(rank)
        for rank, addr in enumerate(b.sources):
            torch.cuda.set_device(rank)
            assert not b.rt.cudaHostUnregister(addr)
            b.regions[rank].close()
    print("CE_LATENCY_PASS", flush=True)


if __name__ == "__main__":
    main()
