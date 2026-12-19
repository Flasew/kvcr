# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Recompute paired estimates and the figure from de-identified TP4 medians."""

import argparse
import csv
import hashlib
import io
from collections import defaultdict
from pathlib import Path
from statistics import median

from plot import LABELS, render

HERE = Path(__file__).resolve().parent
SCOPES = ("all", "separated", "quiet")
COLD = 57171


def read(name):
    with (HERE / name).open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert rows and all(int(r["cold_pair_tok_s"]) == COLD for r in rows)
    return rows


def estimates():
    eligible = {r["case"]: r for r in read("eligible.csv")}
    assert set(eligible) == {c for pair in LABELS for c in pair}
    inputs = read("steps.csv")
    steps = {s["slot"]: s for s in inputs}
    assert len(inputs) == len(steps) == 193
    groups = defaultdict(list)
    for m in read("matches.csv"):
        pair = m["case"], m["reference"]
        a, b = steps[m["left"]], steps[m["right"]]
        assert pair in LABELS and pair == (a["case"], b["case"])
        assert all(a[k] == b[k] for k in ("width", "emit", "pending", "separated"))
        assert 0 < int(a["emit"]) <= int(a["width"])
        subset = m["subset"]
        assert subset in SCOPES
        if subset != "all":
            assert a["separated"] == "1"
        if subset == "quiet":
            assert a["pending"] == "0" and a["overlap"] == "0" and b["overlap"] != "1"
        groups[pair, subset].append((a, b))
    assert {s["slot"] for g in groups.values() for p in g for s in p} == steps.keys()
    for pair in LABELS:
        for subset in SCOPES:
            group = groups[pair, subset]
            sizes = [int(eligible[c][subset]) for c in pair]
            assert len(group) <= min(sizes)
            for i in [0, 1]:
                assert len({p[i]["slot"] for p in group}) == len(group)
            filters = ["none", "host_lt_100us", "lead_gt_1ms", "both"]
            if pair[0] == "33r":
                filters.append("after_restore")
            for f in filters:
                selected = []
                for a, b in group:
                    lead = min(float(s["min_lead_ms"]) for s in (a, b)) > 1
                    brief = max(float(s["max_host_us"]) for s in (a, b)) < 100
                    if f in ("lead_gt_1ms", "both") and not lead:
                        continue
                    if f in ("host_lt_100us", "both") and not brief:
                        continue
                    if f == "after_restore" and a["after_restore"] != "1":
                        continue
                    selected.append((a, b))
                row = {
                    "case": pair[0],
                    "reference": pair[1],
                    "cold_pair_tok_s": COLD,
                    "view": "rank_median",
                    "subset": subset,
                    "filter": f,
                    "eligible": sizes[0],
                    "ref_eligible": sizes[1],
                    "pairs": len(selected),
                    "median_width": median(int(a["width"]) for a, b in selected)
                    if selected
                    else "",
                    "positive_graph": sum(
                        float(a["graph_ms"]) > float(b["graph_ms"]) for a, b in selected
                    ),
                }
                for k in ("graph_ms", "outside_graph_ms", "gap_ms", "cycle_ms"):
                    delta = [float(a[k]) - float(b[k]) for a, b in selected]
                    row["delta_" + k] = median(delta) if delta else None
                yield (*pair, subset, f), row


def overlap():
    links = defaultdict(dict)
    for row in read("matches.csv"):
        if row["subset"] == "all":
            links[row["case"], row["reference"]][row["right"]] = row["left"]
    deferred, usual, direct = (links[k] for k in list(LABELS)[:3])
    common = deferred.keys() & usual.keys()
    assert len(common) == 6
    assert sum(direct.get(usual[k]) == deferred[k] for k in common) == 3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--regenerate", action="store_true", help="rewrite summary.csv and timing.svg"
    )
    args = parser.parse_args()
    for name, digest in [
        (
            "observe.py",
            "9aa4bb8aff374da85a01efa5a33e982f35cac03f228c0860d0635b5d9339a65d",
        ),
        (
            "defer.patch",
            "0557eb4c6cb99541240c15108e09f41628b2fd821bde05f43757994b815ec8ee",
        ),
    ]:
        assert hashlib.sha256((HERE / name).read_bytes()).hexdigest() == digest
    overlap()
    rows = dict(estimates())
    assert len(rows) == 51
    buf = io.StringIO()
    out = csv.DictWriter(
        buf, fieldnames=next(iter(rows.values())).keys(), lineterminator="\n"
    )
    out.writeheader()
    out.writerows(rows.values())
    for name, text in [("summary.csv", buf.getvalue()), ("timing.svg", render(rows))]:
        path = HERE / name
        if args.regenerate:
            path.write_text(text, encoding="utf-8")
        assert path.read_text(encoding="utf-8") == text, name
    for pair in LABELS:
        for scope in SCOPES[:2]:
            full, filtered = [rows[*pair, scope, f] for f in ("none", "both")]

            def fmt(row, names):
                values = [f"{row['positive_graph']}/{row['pairs']}"]
                for name in names:
                    d = 1000 * row[f"delta_{name}_ms"]
                    values.append(
                        (f"{d:+.1f}" if abs(d) >= 0.05 else f"{d:+.2f}").replace(
                            "-", "−"
                        )
                    )
                return values

            fields = [
                " − ".join(pair),
                scope,
                "57,171",
                *fmt(full, ["cycle"]),
                *fmt(filtered, ["graph", "outside_graph", "cycle"]),
            ]
            line = "| " + " | ".join(fields) + " |"
            assert line in (HERE / "README.md").read_text(encoding="utf-8")
    print(
        "Verified 193 step summaries, four comparisons, timing.svg and both source digests."
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main()
