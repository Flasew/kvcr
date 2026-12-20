# SPDX-License-Identifier: Apache-2.0
"""Recompute before/after and controlled contrasts from per-launch medians."""

import csv
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

D = Path(__file__).resolve().parent
Z, E, L = "01z", "02r", "01r"
ORDER = [Z, E, L]
NAME = {Z: "Mooncake", E: "Guard, eager", L: "Guard, delayed"}
SHAPES = ((8, 4095), (1, 16383), (4, 16383), (8, 16383), (10, 16383), (12, 16383))


def read(name):
    with (D / (name + ".csv")).open() as f:
        rows = list(csv.DictReader(f))
    assert rows and all(r["cold_pair_tok_s"] == "57171" for r in rows)
    return rows


def load(skip=2):
    buckets = defaultdict(list)
    ids = set()
    for r in read("event-median"):
        c = r["case"]
        hook = r["hook"]
        w, s, p, i, m = map(
            int, (r["replica"], r["shape"], r["phase"], r["iteration"], r["copy"])
        )
        assert (
            c in ORDER and hook in ("before", "after") and w in (0, 1) and s in range(6)
        )
        assert p in range(4) and i in range(12) and m == ((s % 2) ^ int(p in (1, 2)))
        key = (c, w, hook, s, p, i)
        assert key not in ids
        ids.add(key)
        v = float(r["median_graph_us"])
        assert 0 < v < 1e6
        if i >= skip:
            buckets[c, w, s, m, hook].append(v)
    assert len(ids) == 3456 and all(
        len(vals) == 2 * (12 - skip) for vals in buckets.values()
    )
    samples = {key: median(v) for key, v in buckets.items()}
    cells = {}
    for w in range(2):
        for s in range(6):
            for m in (0, 1):
                row = {
                    c: tuple(
                        samples[c, w, s, m, phase] for phase in ("before", "after")
                    )
                    for c in ORDER
                }
                shifts = [row[c][1] - row[c][0] for c in ORDER]
                cells[w, s, m] = (
                    *shifts,
                    shifts[-1] - shifts[1],
                    row[E][1] - row[Z][1],
                    row[L][1] - row[Z][1],
                    row[L][0] - row[E][0],
                )
    return cells


def agg(cells, w=None, m=0):
    vals = [
        v
        for (rep, _, mode), v in cells.items()
        if mode == m and (w is None or w == rep)
    ]
    return list(map(median, zip(*vals, strict=True)))


def summary(cells):
    lines = [
        "| Copy | Replica | Cold prefill/s | Mooncake Δ | Eager Δ | Delayed Δ | Net shift | Eager gap after | Delayed gap after | Delayed − eager before |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in (0, 1):
        for w in (0, 1, None):
            title = "Yes" if m else "No"
            group = w if w is not None else "Both"
            lines.append(
                f"| {title} | {group} | 57,171 | "
                + " | ".join(f"{v:+.1f}" for v in agg(cells, w, m))
                + " |"
            )
    return "\n".join(lines)


def startup():
    current = read("startup")
    signatures = read("armed")
    assert len(current) == len(signatures) == 6
    assert {(r["case"], int(r["replica"])) for r in current} == {
        (c, w) for c in ORDER for w in (0, 1)
    }
    for r, t in zip(current, signatures, strict=True):
        assert r["cache"] == t["cache"] and (r["case"], r["replica"]) == (
            t["case"],
            t["replica"],
        )
        assert int(t["matched_signatures"]) == 24
        if r["case"] == Z:
            assert int(r["ranks"]) == 0
        else:
            assert int(r["ranks"]) == 4
            assert 0 < float(r["init_min_ms"]) <= float(r["init_max_ms"])
            assert 0 < float(r["max_client_init_ms"]) < float(r["init_max_ms"])
    history = read("prior")
    assert len(history) == 22
    first128 = [r for r in history + current if int(r["first_positions"]) == 128]
    lines = [
        "| Tuning cache | Stack | Cold prefill/s | Workers starting at 128 | Mean TP4 step range ms |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for state in ("tuned", "warm"):
        for letter, title in (("r", "Guard"), ("z", "Mooncake")):
            vals = [
                float(r["first_ms"])
                for r in first128
                if r["case"].endswith(letter) and r["cache"] == state
            ]
            if not vals:
                continue
            lines.append(
                f"| {state} | {title} | 57,171 | {len(vals)} | {min(vals):.1f}–{max(vals):.1f} |"
            )
    return "\n".join(lines)


def clients():
    rows = read("clients")
    assert [r["case"] for r in rows] == ORDER
    lines = [
        "| Diagnostic | Cold prefill/s | Output tok/s | Weighted TPOT ms | Median TPOT ms | Send p99 s | Ready p99 s | GPU busy % |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        assert (r["requests"], r["outputs"]) == ("217", "3161")
        assert math.isclose(float(r["wall_s"]) * float(r["output_tok_s"]), 3161)
        assert int(r["fresh0"]) + int(r["fresh1"]) == 659200 + int(r["extra_fresh"])
        assert all(
            not int(r[k] or 0)
            for k in (
                "client_errors",
                "failed_rank_keys",
                "failed_receives",
                "initial_credit_mismatches",
            )
        )
        lines.append(
            f"| {NAME[r['case']]} | 57,171 | {float(r['output_tok_s']):.2f} | {float(r['weighted_ms']):.2f} | {float(r['median_ms']):.2f} | {float(r['send99_ms']) / 1000:.3f} | {float(r['ready99_ms']) / 1000:.3f} | {float(r['gpu_busy_pct']):.1f} |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    assert __debug__
    for skip in (0, 2, 4):
        data = load(skip)
        print(
            "discard",
            skip,
            "net",
            round(agg(data)[3], 2),
            "positive",
            sum(v[3] > 0 for k, v in data.items() if k[2] == 0),
        )
    for body in (summary(load()), startup(), clients()):
        print(body)
        if "--preview" not in sys.argv:
            assert body in (D / "README.md").read_text()
