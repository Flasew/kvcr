# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reconstruct client TPOT, bootstrap intervals and the prior-restore comparison.

Requires Python 3.10+ and NumPy. Reads only the published CSVs. The optional
argument is the parent directory holding the original TPOT study ledgers.
"""

import csv
import sys
from collections import Counter, defaultdict
from math import isclose
from pathlib import Path
from statistics import mean, median

import numpy as np

ROOT = Path(__file__).resolve().parent
PARENT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT.parent
sys.path.insert(0, str(PARENT))
from check_tpot import resamples


def read(name):
    with (ROOT / name).open() as f:
        rows = list(csv.DictReader(f))
    assert rows and all(int(r["cold_pair_tok_s"]) == 57171 for r in rows)
    return rows


def equal(a, b):
    assert isclose(float(a), float(b), rel_tol=1e-8, abs_tol=1e-7), (a, b)


def effects():
    pairs = read("prior-exposure.csv")
    assert [r["case"] for r in pairs] == [
        f"{k}{i}{m}" for k, m in ("su", "zg") for i in range(1, 7)
    ]
    ledgers = {
        r["case"]: r
        for study in ("finish", "confirm")
        for r in read(PARENT / f"glm53-{study}-runs.csv")
    }
    subgroups = read("prior-decode.csv")
    for r in pairs:
        a, b = r["case"], r["vs"]
        assert b == a[:2] + "z"
        for arm, c in (("guard", a), ("moon", b)):
            q = ledgers[c]
            assert (int(q["outputs"]), int(q["requests"])) == (3161, 217)
            assert not any(
                int(q[k] or 0)
                for k in [
                    "client_errors",
                    "failed_receives",
                    "failed_rank_keys",
                    "idle_holds",
                ]
            )
            for field in [
                "output_tok_s",
                "weighted_ms",
                "median_ms",
                "p95_ms",
                "wall_s",
                "send99_ms",
                "ready99_ms",
                "gpu_busy_pct",
                "reuse_pct",
            ]:
                equal(r[field + "_" + arm], q[field])
                equal(r[field], float(r[field + "_guard"]) - float(r[field + "_moon"]))
            equal(
                sum(
                    float(r[k + "_" + arm])
                    for k in ("pure", "small", "large", "gap", "edge")
                ),
                q["weighted_ms"],
            )
            equal(
                sum(int(r[k + "_count_" + arm]) for k in ("pure", "small", "large")),
                2944,
            )
        for k in ("pure", "small", "large"):
            n, m = (int(r[k + "_count_" + t]) for t in ("guard", "moon"))
            x, y = (float(r[k + "_time_" + t]) for t in ("guard", "moon"))
            equal((n - m) * (x + y) / 5888, r[k + "_count_effect"])
            equal((x - y) * (n + m) / 5888, r[k + "_duration_effect"])
            equal((n * x - m * y) / 2944, r[k + "_delta"])
        g = [q for q in subgroups if q["case"] == a and q["vs"] == b]
        assert len(g) == len({q["kind"] for q in g}) == 6
        for arm in ("guard", "moon"):
            equal(sum(int(q[arm + "_count"]) for q in g), r["pure_count_" + arm])
            equal(
                sum(int(q[arm + "_count"]) * float(q[arm + "_time"]) for q in g) / 2944,
                r["pure_" + arm],
            )
        equal(sum(float(q["total"]) for q in g), r["pure_delta"])
    # Multiset weights retain each of the 6^12 ordered draws. Resample
    # matched blocks within each of the two studies, never individual tokens.
    c, w = zip(*resamples(6))
    weights = np.outer(w, w).ravel()

    def ci(d, lo, hi):
        x, y = np.asarray(d).reshape(2, 6) @ np.array(c).T
        means = np.add.outer(x, y).ravel() / 12
        order = np.argsort(means)
        cumul = weights[order].cumsum()
        assert cumul[-1] == 6**12
        ids = np.searchsorted(cumul * 40, cumul[-1] * np.array([1, 39]))
        l, h = means[order[ids]]
        equal(l, lo)
        equal(h, hi)

    for row in read("prior-effects.csv"):
        d = [float(r[row["metric"]]) for r in pairs]
        equal(row["mean"], mean(d))
        equal(row["positive"], sum(x > 0 for x in d))
        equal(row["first"], mean(d[:6]))
        equal(row["second"], mean(d[6:]))
        ci(d, row["lo"], row["hi"])
    for row in read("prior-decode-effects.csv"):
        g = [r for r in subgroups if r["kind"] == row["kind"]]
        assert len(g) == len(pairs)
        for k in list(g[0])[4:]:
            equal(row[k], mean(float(q[k]) for q in g))
        ci([float(r["duration"]) for r in g], row["duration_low"], row["duration_high"])
    print("Verified 12 paired client comparisons and within-study bootstrap intervals.")


def match(rows, keys):
    differences = defaultdict(list)
    controls = set()
    for a in rows:
        if a["phase"] != "during":
            continue
        candidates = [
            b
            for b in rows
            if b["phase"] == "before"
            and all(a[k] == b[k] for k in ("case", "width", "jobs", "gated", *keys))
            and (int(a["previous_prefill"]) > 0) == (int(b["previous_prefill"]) > 0)
            and abs(int(a["pages"]) - int(b["pages"])) <= 128
        ]
        if candidates:
            controls.update((r["case"], r["worker"], r["seq"]) for r in candidates)
            differences[a["case"]].append(
                float(a["elapsed"]) - median(float(b["elapsed"]) for b in candidates)
            )
    all_d = [d for values in differences.values() for d in values]
    positive = sum(median(d) > 0 for d in differences.values())
    return (
        len(all_d),
        len(controls),
        round(median(all_d), 3),
        positive,
        len(differences),
    )


def restores():
    rows = read("prior-after.csv")
    assert len({(r["case"], r["worker"], r["seq"]) for r in rows}) == len(rows) == 376
    assert Counter(r["phase"] for r in rows) == {"before": 209, "during": 167}
    assert sum(int(r["prompt_tail"]) for r in rows) == 11
    for r in rows:
        assert float(r["encoded_ms"]) < 0
        assert float(r["first_submit"]) < 0
        assert (
            (r["phase"] == "during")
            == (float(r["cleanup"]) > 0)
            == bool(int(r["pending_jobs"]))
        )
        equal(float(r["cleanup"]) - float(r["elapsed"]), r["overhang"])
        if r["gated"] == "1" and r["phase"] == "during":
            assert (r["latest_gate_state"] == "gate_passed") == (
                float(r["wait_done"]) <= 0
            )
    print("Gate states", Counter(r["latest_gate_state"] for r in rows))
    for keys in ((), ("next_async",), ("next_async", "prompt_tail")):
        result = match(rows, keys)
        print(
            "Additional criteria",
            keys,
            "targets, unique controls, ms, positive blocks, blocks",
            result,
        )
        if not keys:
            assert result == (36, 35, 1.827, 11, 12)
        if len(keys) == 2:
            assert (
                result[0] == 25
                and round(result[2], 2) == 1.39
                and result[3:] == (8, 10)
            )


if __name__ == "__main__":
    assert __debug__
    effects()
    restores()
