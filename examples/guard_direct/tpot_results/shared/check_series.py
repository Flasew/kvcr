# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Verify every paired comparison from the published per-run values."""

import csv
import sys
from functools import lru_cache
from math import isclose
from pathlib import Path
from statistics import mean

import numpy as np
import verify_effects as check

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from check_tpot import METRICS, flips, resamples


def load(name):
    with (ROOT / (name + ".csv")).open() as fp:
        rows = list(csv.DictReader(fp))
    assert rows and all(int(r["cold_pair_tok_s"]) == 57171 for r in rows)
    return rows


def pairwise(d, hosts, left, right, k):
    x, y = (
        [float(d[h + str(i) + arm][k]) for h in hosts for i in range(1, 7)]
        for arm in (left, right)
    )
    return x, y, [u - v for u, v in zip(x, y, strict=True)]


@lru_cache(maxsize=2)
def matrix(n):
    assert n in (6, 12)
    c, w = zip(*resamples(6))
    if n == 6:
        return np.asarray(c), np.asarray(w)
    return np.asarray(c), np.outer(w, w).ravel()


def bounds(v):
    n = len(v)
    counts, weights = matrix(n)
    draws = np.asarray(v).reshape(-1, 6) @ counts.T
    vals = draws[0] / 6 if n == 6 else np.add.outer(*draws).ravel() / 12
    order = vals.argsort()
    cumul = weights[order].cumsum()
    assert cumul[-1] == 6**n
    indices = np.searchsorted(cumul * 40, cumul[-1] * np.array((1, 39)))
    return vals[order[indices]]


def equal(x, y):
    assert isclose(float(x), float(y), rel_tol=1e-8, abs_tol=1e-7), (x, y)


def verify():
    check.main()
    rows = load("endpoints")
    d = {r["case"]: r for r in rows}
    assert list(d) == list(check.CASES)
    assert len(rows) == len({r["ledger_sha256"] for r in rows}) == 36
    effects = {r["case"]: r for r in load("effects")}
    for num, (c, r) in enumerate(d.items()):
        assert int(r["block"]) == num // 3 + 1 and int(r["position"]) == check.CASES[c]
        assert int(r["requests"]) == 217 and int(r["outputs"]) == 3161
        equal(float(r["output_tok_s"]) * float(r["wall_s"]), 3161)
        assert float(r["send99_ms"]) <= float(r["ready99_ms"])
        assert 0 < float(r["median_ms"]) <= float(r["p95_ms"]) <= float(r["p99_ms"])
        assert 0 < float(r["gpu_busy_pct"]) <= 100
        assert not any(
            int(r[k] or 0)
            for k in (
                "client_errors",
                "failed_rank_keys",
                "failed_receives",
                "initial_credit_mismatches",
                "idle_holds",
            )
        )
        for k in ("gpu_tokens", "external_tokens", "preemptions"):
            equal(r[k], effects[c][k])
        equal(int(r["fresh0"]) + int(r["fresh1"]), effects[c]["fresh_tokens"])
        equal(659200 + int(r["extra_fresh"]), effects[c]["fresh_tokens"])
    expected = {
        (lane, a, b, k)
        for lane in ("i", "k", "ik")
        for a, b in ("uz", "ug", "gz")
        for k in (*METRICS, "preemptions")
    }
    for e in load("contrasts"):
        lane, a, b, k = (e[s] for s in ("deployment", "left", "right", "metric"))
        expected.remove((lane, a, b, k))
        x, y, v = pairwise(d, lane, a, b, k)
        earlier = [
            int(d[h + str(i) + a]["position"]) < int(d[h + str(i) + b]["position"])
            for h in lane
            for i in range(1, 7)
        ]
        assert len(v) == int(e["blocks"]) == 2 * sum(earlier)
        low, high = bounds(v)
        for name, val in (
            ("left_mean", mean(x)),
            ("right_mean", mean(y)),
            ("delta", mean(v)),
            ("lo", low),
            ("hi", high),
            ("p_flip", flips(v)),
            ("lower", sum(i < 0 for i in v)),
            ("higher", sum(i > 0 for i in v)),
        ):
            equal(e[name], val)
        equal(e["left_first"], mean(u for u, f in zip(v, earlier) if f))
        equal(e["right_first"], mean(u for u, f in zip(v, earlier) if not f))
        if mean(y):
            equal(e["pct"], 100 * mean(v) / mean(y))
        else:
            assert not e["pct"]
        loo = [(sum(v) - t) / (len(v) - 1) for t in v]
        equal(e["leave_one_min"], min(loo))
        equal(e["leave_one_max"], max(loo))
    assert not expected
    print(
        "Verified all 36 trials and each of the three contrasts overall and on each host pair."
    )
    return d


if __name__ == "__main__":
    assert __debug__
    verify()
