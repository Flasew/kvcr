# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Audit a saved native_ce.py log on CPU. No GPU libraries are imported."""

import argparse
import json
import math
from pathlib import Path

import native_ce as ce


def validate(output, reps, seed):
    def records(prefix):
        return [
            json.loads(line[len(prefix) :])
            for line in output.splitlines()
            if line.startswith(prefix)
        ]

    assert output.splitlines().count("CE_LATENCY_PASS") == 1
    (cfg,) = records("CE_CONFIG ")
    assert cfg["seed"] == seed and cfg["reps"] == reps and cfg["warmup"] == ce.WARMUP
    assert cfg["drain_comparison"] and cfg["segments"] == [list(a) for a in ce.SEGMENTS]
    assert cfg["order"] == "zip4" and cfg["any_order"] and cfg["native"]
    assert cfg["page_bytes"] == ce.PAGE and cfg["window"] == 2
    assert (
        cfg["input_bytes"] == ce.INPUT
        and cfg["restore_bytes_per_gpu"] == ce.PAGE * ce.PAGES
    )
    assert len(cfg["gpu"]) == 4 and cfg["cpus"] == list(ce.CORES)
    trials = records("CE_TRIAL ")
    planned = [t for t in ce.plan(reps, seed) if t[0] >= 0]
    for t, expected in zip(trials, planned, strict=True):
        assert (t["rep"], ce.arm(t), t["probe"], t["target_ms"]) == expected
        assert [r["rank"] for r in t["ranks"]] == list(ce.RANKS)
        for r in t["ranks"]:
            assert r["done_ns"] > r["start_ns"]
            if ce.arm(t):
                assert 0 <= r["native_thread_ms"] <= r["restore_return_ms"] + 1
                assert r["restore_stream_span_ms"] > 0 and r["restore_return_ms"] > 0
            if t["probe"]:
                assert r["cpu_ms"] >= r["enqueue_ms"] > 0 and r["cuda_ms"] >= 0
                assert r["actual_ms"] >= 0 and type(r["active"]) is bool
                if not ce.arm(t):
                    assert not r["active"] and r["cuda_offset_ms"] is None
            assert all(math.isfinite(x) for x in r.values() if isinstance(x, float))
    summaries = records("CE_SUMMARY ")
    assert summaries == list(ce.summarize(trials))
    assert len(summaries) == 1 + 2 * len(ce.SEGMENTS)
    return summaries


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("log", type=Path)
    ap.add_argument("--reps", type=int, default=ce.DEFAULT_REPS)
    ap.add_argument("--seed", type=int, default=ce.DEFAULT_SEED)
    args = ap.parse_args()
    if not __debug__:
        raise RuntimeError("Requires assertions")
    for item in validate(args.log.read_text(), args.reps, args.seed):
        print(
            item["pages_per_launch"],
            item["drain_pages"],
            item["probe"],
            item["reps"],
            item.get("wall_ms"),
            item.get("slowest_cpu_ms"),
            item.get("native_thread_ms"),
        )
