# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Rebuild paired uncertainty and verify the time accounting in the public data."""

import csv
import math
from pathlib import Path
from statistics import mean, median
from paired import compare

HERE = Path(__file__).resolve().parent


def load(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def check(folder):
    rows = load(folder / "endpoints.csv")
    computed = list(compare(rows, "r", "z"))
    saved = load(folder / "uncertainty.csv")
    for a, b in zip(computed, saved, strict=True):
        assert a.keys() == b.keys()
        for k, x in a.items():
            if isinstance(x, str):
                assert x == b[k]
            else:
                assert math.isclose(x, float(b[k]), abs_tol=1e-10, rel_tol=1e-10)
    timing = load(folder / "timing.csv")
    book = {r["case"]: r for r in rows}
    keys = {r["case"] for r in timing}
    assert len(book) == 2 * len(timing) == 2 * len(keys)
    assert {c for c in book if c.endswith("r")} == keys
    for r in timing:
        c = r["case"]
        z = c[:-1] + "z"
        assert z == r["vs"] and int(r["cold_pair_tok_s"]) == 57171
        diff = 1000 * (float(book[c]["wall_s"]) - float(book[z]["wall_s"]))
        parts = sum(
            float(r[k]) for k in ("one_ms", "mixed_ms", "edges_ms", "finish_skew_ms")
        )
        assert math.isclose(diff, parts, abs_tol=1e-5)
        assert math.isclose(
            float(r["one_ms"]),
            float(r["count_ms"]) + float(r["duration_ms"]),
            abs_tol=1e-5,
        )
        assert math.isclose(
            float(r["ingress_to_start_ms"]),
            float(r["ingress_to_add_ms"]) + float(r["add_to_start_ms"]),
            abs_tol=1e-5,
        )
    quiet = load(folder / "quiet.csv")
    assert all(int(r["cold_pair_tok_s"]) == 57171 for r in quiet)
    assert {r["case"] for r in quiet} <= keys
    assert len(quiet) == len({(r["case"], r["worker"], r["seq"]) for r in quiet})
    for r in quiet:
        for k in ["elapsed", "call"]:
            assert math.isclose(
                float(r[k]) - float(r[k + "_control"]),
                float(r[k + "_diff"]),
                abs_tol=1e-7,
            )
    print(folder.name, len(timing), "blocks, 57171 cold prompt positions/s per pair")
    for k in (
        "one_ms",
        "count_ms",
        "duration_ms",
        "mixed_ms",
        "edges_ms",
        "finish_skew_ms",
        "ingress_to_start_ms",
    ):
        print(k, "Guard minus Mooncake", round(mean(float(r[k]) for r in timing), 4))
    for k in ("elapsed_diff", "call_diff"):
        print(
            k,
            "quiet median",
            round(median(float(r[k]) for r in quiet), 4),
            len(quiet),
            "matched rounds",
        )
    overlap = load(folder / "two_jobs.csv")
    assert {r["case"] for r in overlap} <= keys
    for r in overlap:
        assert int(r["cold_pair_tok_s"]) == 57171 and int(r["jobs"]) == 2
        assert r["phase"] in ("before", "during")
        assert (float(r["overlap"]) > 0) == (r["phase"] == "during")
    for k in ["before", "during"]:
        sub = [r for r in overlap if r["phase"] == k]
        print(
            k,
            len(sub),
            "rounds",
            round(mean(float(r["elapsed"]) for r in sub), 3),
            "ms",
        )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    for name in ["refill", "joint_queue", "metadata", "grace", "retest", "meta_retest"]:
        if (HERE / name).is_dir():
            check(HERE / name)
