# SPDX-License-Identifier: Apache-2.0
"""Rebuild the fixed-shape timing and service tables from the public data."""

import csv
import hashlib
import math
import re
import struct
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
SHAPES = ((8, 4095), (1, 16383), (4, 16383), (8, 16383), (10, 16383), (12, 16383))
CASES = ("71r", "71z")


def read(name):
    with (ROOT / f"{name}.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert rows and all(x["cold_pair_tok_s"] == "57171" for x in rows)
    return rows


def load(c):
    rows = read(c)
    values = defaultdict(dict)
    copy = 0
    for row in rows:
        assert row["case"] == c
        rep, rank, s, phase, it = [
            int(row[k]) for k in ("replica", "rank", "shape", "phase", "iteration")
        ]
        width, history = SHAPES[s]
        dma = bool((s % 2) ^ int(phase in (1, 2)))
        assert (int(row["width"]), int(row["history"])) == (width, history)
        assert int(row["copy"]) == dma
        assert (
            rep in (0, 1)
            and rank in range(4)
            and s in range(6)
            and phase in range(4)
            and it in range(12)
        )
        t = float(row["graph_us"])
        assert 0 < t < 1e6
        key = rep, s, phase, it
        assert rank not in values[key]
        if dma:
            d = float(row["copy_us"])
            off = float(row["offset_us"])
            assert d > 0 and off >= 0 and math.isfinite(d + off)
            overlap = max(0, min(d, t - off))
            copy += int(overlap > 0)
        else:
            assert not row["offset_us"] and not row["copy_us"]
            overlap = 0
        values[key][rank] = (t, overlap)
    assert len(rows) == 2304 and len(values) == 576
    print(c, copy, "of 1152 concurrent-copy observations overlap graph windows")
    return values


def summarize(raw, skip=2):
    results = {}
    for c, values in raw.items():
        per = defaultdict(list)
        for (rep, s, phase, it), data in values.items():
            assert len(data) == 4
            if it < skip:
                continue
            dma = (s % 2) ^ int(phase in (1, 2))
            per[rep, s, dma].append(median(v[0] for v in data.values()))
        for key, vals in per.items():
            assert len(vals) == 2 * (12 - skip)
            results[(c, *key)] = median(vals)
    return results


def fingerprints():
    data = {}
    for r in read("fingerprints"):
        arm = r["case"]
        w, k, s = map(int, (r["replica"], r["rank"], r["shape"]))
        assert arm in CASES and w in (0, 1) and k in range(4) and s in range(6)
        assert int(r["blocks"]) > 0
        ids = [13 + ((j + 1) * 7907) % 49007 for j in range(SHAPES[s][0])]
        assert (
            hashlib.sha256(struct.pack("<" + "i" * len(ids), *ids)).hexdigest()
            == r["ids"]
        )
        assert all(re.fullmatch("[0-9a-f]{64}", r[t]) for t in ("first", "last"))
        key = arm, w, k, s
        assert key not in data
        data[key] = r
    stable = sum(r["first"] == r["last"] for r in data.values())
    assert len(data) == 96
    equal = 0
    for (c, w, k, s), r in data.items():
        if c == CASES[0]:
            b = data[CASES[1], w, k, s]
            assert b["ids"] == r["ids"] and b["blocks"] == r["blocks"]
            equal += int(r["last"] == b["last"])
    return f"First and last hidden-state digests agreed for {stable} of 96 rank and shape combinations. The final digests agreed across stacks in {equal} of 48 matched comparisons."


def signed(x):
    return f"{x:+.1f}".replace("-", "−")


def table(results):
    lines = [
        "| Replica | Width | History | Cold prefill/s | Guard idle µs | Mooncake idle µs | Idle Δ µs | Guard copy cost µs | Mooncake copy cost µs |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for w in range(2):
        for s, (n, h) in enumerate(SHAPES):
            a, b = [results[c, w, s, 0] for c in CASES]
            x, y = [results[c, w, s, 1] - results[c, w, s, 0] for c in CASES]
            lines.append(
                f"| {w} | {n} | {h:,} | 57,171 | {a:,.1f} | {b:,.1f} | {signed(a - b)} | {signed(x)} | {signed(y)} |"
            )
    return "\n".join(lines)


def endpoints():
    lines = [
        "| Instrumented client | Cold prefill/s | Output tok/s | Weighted TPOT ms | Median TPOT ms | Send TTFT p99 s | Ready TTFT p99 s | GPU busy % |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r, label in zip(read("clients"), ("Guard", "Mooncake"), strict=True):
        lines.append(
            f"| {label} | 57,171 | {float(r['output_tok_s']):.2f} | {float(r['weighted_ms']):.2f} | "
            f"{float(r['median_ms']):.2f} | {float(r['send99_ms']) / 1000:.3f} | "
            f"{float(r['ready99_ms']) / 1000:.3f} | {float(r['gpu_busy_pct']):.1f} |"
        )
    return "\n".join(lines)


def service():
    clients = read("clients")
    assert [r["case"] for r in clients] == list(CASES)
    for r in clients:
        assert (r["requests"], r["outputs"]) == ("217", "3161")
        assert math.isclose(float(r["mean_width"]) * int(r["decode_rounds"]), 2944)
        assert int(r["fresh0"]) + int(r["fresh1"]) == 659200 + int(r["extra_fresh"])
        assert math.isclose(float(r["wall_s"]) * float(r["output_tok_s"]), 3161)
        assert not any(
            int(r[k] or 0)
            for k in (
                "client_errors",
                "failed_rank_keys",
                "failed_receives",
                "initial_credit_mismatches",
            )
        )
    data = read("service")
    lines = [
        "| Matched steps | Cold prefill/s | Count | Graph Δ µs | Outside graph Δ µs | Cycle Δ µs |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for k in ("all", "separated", "quiet"):
        rows = [r for r in data if r["subset"] == k]
        for filt in (False, True):
            vals = [
                r
                for r in rows
                if not filt
                or (float(r["min_lead_us"]) > 1000 and float(r["max_host_us"]) < 100)
            ]
            if not vals:
                continue
            assert all(
                (r["case"], r["reference"]) == CASES
                and int(r["width"]) <= int(r["padded"])
                for r in vals
            )
            keys = ("graph_us", "outside_graph_us", "cycle_us")
            results = []
            for f in keys:
                v = [
                    float(r[f]) - float(r["ref_" + f])
                    for r in vals
                    if r[f] and r["ref_" + f]
                ]
                assert len(v) == len(vals)
                results.append(signed(median(v)))
            name = k.capitalize() + (" with queue filter" if filt else "")
            lines.append(
                f"| {name} | 57,171 | {len(vals)} | " + " | ".join(results) + " |"
            )
    return "\n".join(lines)


def analyze(raw):
    for skip in (0, 2, 4):
        res = summarize(raw, skip)
        for w in (0, 1, None):
            for mode in (0, 1):
                sel = [
                    (rep, s)
                    for rep in range(2)
                    for s in range(6)
                    if w is None or rep == w
                ]
                deltas = [
                    res["71r", r, s, mode] - res["71z", r, s, mode] for r, s in sel
                ]
                costs = [
                    median(res[c, r, s, 1] - res[c, r, s, 0] for r, s in sel)
                    for c in CASES
                ]
                print(
                    skip,
                    w,
                    mode,
                    sum(t > 0 for t in deltas),
                    signed(median(deltas)),
                    *map(signed, costs),
                )


if __name__ == "__main__":
    assert __debug__
    raw = {c: load(c) for c in CASES}
    analyze(raw)
    summary = "\n\n".join(
        (table(summarize(raw)), fingerprints(), endpoints(), service())
    )
    print(summary)
    if "--preview" not in sys.argv:
        md = (ROOT / "README.md").read_text()
        for item in summary.split("\n\n"):
            assert item in md
