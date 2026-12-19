# SPDX-License-Identifier: Apache-2.0
"""Reconstruct TPOT from the deidentified, paired client retirement intervals."""

from itertools import product
from math import comb, isclose
from statistics import median
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIELDS = ("pure", "small", "large", "gap", "edge")
CASES = ("89r", "86z")


def read(name):
    with (HERE / (name + ".csv")).open() as f:
        rows = list(csv.DictReader(f))
    assert rows and all(r["cold_pair_tok_s"] == "57171" for r in rows)
    return rows


def compare():
    data = read("token-time")
    clients = {r["case"]: r for r in read("clients")}
    pairs = {c: {} for c in CASES}
    for row in data:
        c = row["case"]
        k = int(row["request"])
        assert k not in pairs[c]
        pairs[c][k] = row
        assert sum(int(row[name + "_count"]) for name in FIELDS[:3]) == int(
            row["remaining"]
        )
        assert isclose(
            sum(float(row[name + "_ms"]) for name in FIELDS),
            float(row["tpot_ms"]),
            abs_tol=1e-5,
        )
    result = {}
    for c in CASES:
        assert set(pairs[c]) == set(range(217))
        rows = list(pairs[c].values())
        total = sum(int(r["remaining"]) for r in rows)
        assert total == 2944
        weights = {
            key: sum(int(r["remaining"]) * float(r[key + "_ms"]) for r in rows) / total
            for key in FIELDS
        }
        counts = {key: sum(int(r[key + "_count"]) for r in rows) for key in FIELDS[:-1]}
        assert isclose(
            sum(weights.values()), float(clients[c]["weighted_ms"]), abs_tol=1e-6
        )
        assert isclose(
            median(float(r["tpot_ms"]) for r in rows),
            float(clients[c]["median_ms"]),
            abs_tol=1e-6,
        )
        result[c] = counts, weights
    # For the median, swap the five measured request components in every order.
    # The marginal change averaged over permutations yields a descriptive allocation.
    stats = {}
    for mask in product((0, 1), repeat=len(FIELDS)):
        stats[mask] = median(
            sum(
                float(pairs[CASES[1 - bit]][k][field + "_ms"])
                for bit, field in zip(mask, FIELDS)
            )
            for k in range(217)
        )
    effect = {}
    for j, key in enumerate(FIELDS):
        effect[key] = sum(
            (stats[m[:j] + (1,) + m[j + 1 :]] - stats[m])
            / (len(FIELDS) * comb(len(FIELDS) - 1, sum(m)))
            for m in stats
            if not m[j]
        )
    assert isclose(
        sum(effect.values()),
        float(clients["89r"]["median_ms"]) - float(clients["86z"]["median_ms"]),
        abs_tol=1e-6,
    )
    return result, effect


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    results, effects = compare()
    for key in FIELDS:
        x, y = [results[c][1][key] for c in CASES]
        print(
            key,
            "weighted and median changes (ms)",
            round(x - y, 4),
            round(effects[key], 4),
        )
    for c in CASES:
        counts, weighted = results[c]
        print(
            c,
            counts["large"],
            "tokens in large prefill rounds",
            round(weighted["large"] * 2944 / counts["large"], 3),
            "ms per exposed token",
        )
