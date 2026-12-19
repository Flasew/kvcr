# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Aggregate archived TP4 probes without printing machine identities or raw traces.

Pass the raw native_ce.py logs as positional arguments, one per host.
"""

import argparse
import csv
import itertools
import json
import math
import statistics
import sys
from pathlib import Path


def q95(a):
    return sorted(a)[math.ceil(0.95 * len(a)) - 1]


def key(t):
    return t["pages_per_launch"], t.get("drain_pages", 0), int(t["spin"])


def delta(x, y):
    assert len(x) == len(y)
    pair = [f - g for f, g in zip(x, y, strict=True)]
    return statistics.mean(pair), sum(x < 0 for x in pair), sum(x > 0 for x in pair)


def aggregate(index, path, mode, validate):
    raw = path.read_text()
    (cfg,) = [
        json.loads(s[len("CE_CONFIG ") :])
        for s in raw.splitlines()
        if s.startswith("CE_CONFIG ")
    ]
    summary = validate(raw, cfg["reps"], cfg["seed"])
    rows = [
        json.loads(s[len("CE_TRIAL ") :])
        for s in raw.splitlines()
        if s.startswith("CE_TRIAL ")
    ]
    groups = {}
    for t in rows:
        groups.setdefault((key(t), t["probe"]), []).append(t)
    for group in groups.values():
        assert all(a["rep"] < b["rep"] for a, b in itertools.pairwise(group))
    ctrl = (16, 0, 0)
    inputs = groups[ctrl, True]
    slowest = lambda t: max(r["cpu_ms"] for r in t["ranks"])

    def wall(t):
        return (
            max(r["done_ns"] for r in t["ranks"])
            - min(r["start_ns"] for r in t["ranks"])
        ) / 1e6

    control = [slowest(t) for t in inputs]
    ctrl_walls = [wall(t) for t in groups[ctrl, False]]
    for r in summary:
        if not r["probe"] or not r["pages_per_launch"]:
            continue
        arm = key(r)
        tests = groups[arm, True]
        idle = groups[arm, False]
        assert all(
            t["rep"] == ref["rep"] and t["target_ms"] == ref["target_ms"]
            for t, ref in zip(tests, inputs, strict=True)
        )
        worst = [max(t["ranks"], key=lambda q: q["cpu_ms"]) for t in tests]
        slow = [q["cpu_ms"] for q in worst]
        silent = [wall(t) for t in idle]
        assert q95(slow) == r["slowest_cpu_ms"]["p95"]
        counts = [sum(q["cpu_ms"] > 4 for q in t["ranks"]) for t in tests]
        slow_mean, slow_wins, _ = delta(slow, control)
        rest_mean, rest_wins, _ = delta(silent, ctrl_walls)
        end = [
            q["actual_ms"] + q["cpu_ms"] - q["restore_return_ms"]
            for q in worst
            if q["cpu_ms"] > 4
        ]
        yield {
            "host_index": index,
            "mode": mode,
            "cold_pair_tok_s": 57171,
            "launch": arm[0],
            "drain": arm[1],
            "spin": arm[2],
            "trials": len(tests),
            "restore_only_trials": len(idle),
            "input_slowest_p50_ms": statistics.median(slow),
            "input_slowest_p95_ms": q95(slow),
            "input_slowest_enqueue_p95_ms": q95([q["enqueue_ms"] for q in worst]),
            "input_slowest_device_p95_ms": q95([q["cuda_ms"] for q in worst]),
            "input_slowest_delta_mean_ms": slow_mean,
            "input_slowest_wins": slow_wins,
            "input_over_4ms": sum(n > 0 for n in counts),
            "only_one_over_4ms": counts.count(1),
            "all_four_over_4ms": counts.count(4),
            "long_input_end_delta_p50_ms": statistics.median(end) if end else "",
            "restore_wall_p50_ms": statistics.median(silent),
            "restore_wall_p95_ms": q95(silent),
            "restore_wall_delta_mean_ms": rest_mean,
            "restore_wall_wins": rest_wins,
            "restore_rank_cpu_p50_ms": statistics.median(
                q["native_thread_ms"] for t in idle for q in t["ranks"]
            ),
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("logs", type=Path, nargs="+")
    args = p.parse_args()
    from check_native import validate

    rows = [
        r
        for i, path in enumerate(args.logs)
        for r in aggregate(i, path, "drain", validate)
    ]
    w = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)


if __name__ == "__main__":
    assert __debug__
    main()
