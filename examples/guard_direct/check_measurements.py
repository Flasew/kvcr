# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Recompute paired aggregate comparisons from the compact run evidence."""

import csv
import itertools
import statistics
from pathlib import Path


def compare(rows, label, order):
    ids = order.split()
    assert len(ids) % 2 == 0 and len(ids) == len(set(ids))
    guard, control, diffs = [], [], []
    print(label)
    for c1, c2 in zip(ids[::2], ids[1::2], strict=True):
        a, b = rows[c1], rows[c2]
        assert c1[:2] == c2[:2]
        assert int(a["index"]) < int(b["index"])
        if c1[-1] in "bz":
            a, b = b, a
        assert a["case"][-1] in "ryq" and b["case"][-1] in "bz"
        g, m = float(a["output_tok_s"]), float(b["output_tok_s"])
        print(f"  {c1} then {c2}   {100 * (g / m - 1):+.2f}%")
        guard.append(a)
        control.append(b)
        diffs.append(g - m)
    print(f"  Wins {sum(d > 0 for d in diffs)}/{len(diffs)}")
    for name, values in (("Guard", guard), ("Mooncake", control)):
        metrics = [
            statistics.mean(float(run[k]) for run in values)
            for k in (
                "output_tok_s",
                "send99_ms",
                "ready99_ms",
                "median_tpot",
                "short_steps",
            )
        ]
        print(
            f"  {name}    {metrics[0]:.2f} tok/s   send p99 {metrics[1]:.1f} ms"
            f"   ready p99 {metrics[2]:.1f} ms   TPOT {metrics[3]:.1f} ms"
            f"   short steps {metrics[4]:.1f}"
        )
    center = statistics.mean(float(r["output_tok_s"]) for r in control)
    print(f"  Relative change {100 * statistics.mean(diffs) / center:+.2f}%")
    left = [statistics.mean(diffs[:i] + diffs[i + 1 :]) for i in range(len(diffs))]
    print(f"  Leave-one-out differences {min(left):+.2f} to {max(left):+.2f} tok/s")
    signs = itertools.product((-1, 1), repeat=len(diffs))
    tail = sum(
        sum(x * y for x, y in zip(diffs, s, strict=True)) >= sum(diffs) - 1e-10
        for s in signs
    )
    print(f"  One-sided sign-flip probability {tail / (2 ** len(diffs)):.4f}")


def main():
    assert __debug__
    runs = {}
    hashes = set()
    with Path(__file__).with_name("glm53_agg.csv").open() as f:
        for i, r in enumerate(csv.DictReader(f)):
            assert r["case"] not in runs and r["ledger_sha256"] not in hashes
            hashes.add(r["ledger_sha256"])
            assert int(r["cold_pair_tok_s"]) == 57171
            assert int(r["requests"]) == 217 and int(r["outputs"]) == 3161
            wall = float(r["wall_s"])
            assert abs(3161 / wall - float(r["output_tok_s"])) < 1e-5
            assert (
                abs(
                    wall
                    - sum(
                        float(r[k])
                        for k in ("short_s", "larger_s", "decode_s", "remaining_s")
                    )
                )
                < 1e-5
            )
            runs[r["case"]] = {**r, "index": i}
    print("Cold reference 57,171 prompt tokens/s per pair of replicas")
    compare(runs, "Shared reads vs stock", "j1b j1r j5r j5b j6r j6b j7b j7r")
    compare(runs, "Bounded wait vs stock", "k3b k3y k4y k4b k5y k5b k6b k6y")
    compare(runs, "Same scheduler", "k7z k7y k8y k8z")
    compare(runs, "Earlier query with same scheduler", "k9q k9z j8z j8q")


if __name__ == "__main__":
    main()
