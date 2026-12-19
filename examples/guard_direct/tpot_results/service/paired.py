# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Paired client contrasts with separate intact-block resampling per deployment.

Run python3 -B paired.py endpoints.csv r z > intervals.csv in a study directory.
Two equal-sized host strata. Up to eight matched blocks each. All interval
endpoints use the lower inverse empirical CDF. The sign-flip test is two-sided.
"""

import argparse
import bisect
import csv
import sys
from collections import Counter
from itertools import accumulate, combinations_with_replacement, product
from math import factorial, fsum, isclose, prod
from statistics import mean, median

METRICS = (
    "output_tok_s",
    "wall_s",
    "median_ms",
    "median16_ms",
    "weighted_ms",
    "p95_ms",
    "p99_ms",
    "send99_ms",
    "ready99_ms",
    "gpu_busy_pct",
    "reuse_pct",
    "extra_fresh",
    "preemptions",
)


def resample(values):
    """Merge equal sums and weight each multiset by its number of permutations."""
    n = len(values)
    assert 1 <= n <= 8
    draws = Counter()
    for indices in combinations_with_replacement(range(n), n):
        weight = factorial(n) // prod(factorial(k) for k in Counter(indices).values())
        draws[fsum(values[i] for i in indices)] += weight
    assert sum(draws.values()) == n**n
    return sorted(draws.items())


def bounds(a, b):
    assert len(a) == len(b)
    x = resample(a)
    y, weight = zip(*resample(b), strict=True)
    cumulative = list(accumulate(weight, initial=0))
    total = sum(w for _, w in x) * cumulative[-1]

    def quantile(p):
        lo = x[0][0] + y[0]
        hi = x[-1][0] + y[-1]
        for _ in range(64):
            mid = (lo + hi) / 2
            if lo == mid or hi == mid:
                break
            # Invert the CDF of the sum of two independent weighted draws.
            below = sum(w * cumulative[bisect.bisect_right(y, mid - v)] for v, w in x)
            if 40 * below >= p * total:
                hi = mid
            else:
                lo = mid
        return hi / (len(a) + len(b))

    return quantile(1), quantile(39)


def sign_flip(d):
    obs = abs(fsum(d))
    count = 0
    for s in product((-1, 1), repeat=len(d)):
        stat = abs(fsum(x * i for x, i in zip(d, s, strict=True)))
        count += stat >= obs or isclose(stat, obs, abs_tol=1e-12, rel_tol=1e-12)
    return count / (2 ** len(d))


def compare(rows, left, right):
    assert len(left) == len(right) == 1 and left != right
    book = {r["case"]: r for r in rows}
    assert len(book) == len(rows) > 0
    if "ledger_sha256" in rows[0]:
        assert len(book) == len({r["ledger_sha256"] for r in rows})
    for c, row in book.items():
        assert c.isalnum() and c[1:-1].isdigit() and int(row["block"]) >= 1
        assert int(row["requests"]) == 217

    hosts = sorted({c[0] for c in book})
    assert len(hosts) == 2
    blocks = [sorted({c[:-1] for c in book if c[0] == h}) for h in hosts]
    assert len(blocks[0]) == len(blocks[1])
    ordered = blocks[0] + blocks[1]
    for r in rows:
        assert int(r["cold_pair_tok_s"]) == 57171 and int(r["outputs"]) == 3161
        assert isclose(
            float(r["wall_s"]) * float(r["output_tok_s"]), 3161, rel_tol=1e-9
        )
    a, b = ([book[key + t] for key in ordered] for t in (left, right))
    assert all(l["block"] == r["block"] for l, r in zip(a, b, strict=True))
    assert len({(r["case"][0], r["block"]) for r in a}) == len(a)
    assert all(l["position"] != r["position"] for l, r in zip(a, b, strict=True))
    first = [int(l["position"]) < int(r["position"]) for l, r in zip(a, b, strict=True)]
    n = len(blocks[0])
    assert sum(first[:n]) == sum(first[n:]) == n // 2
    for field in METRICS:
        x, y = ([float(row[field]) for row in group] for group in (a, b))
        diff = [v - w for v, w in zip(x, y, strict=True)]
        lo, hi = bounds(diff[:n], diff[n:])
        loo = [mean(diff[:i] + diff[i + 1 :]) for i in range(len(diff))]
        yield {
            "left": left,
            "right": right,
            "cold_pair_tok_s": 57171,
            "metric": field,
            "blocks": 2 * n,
            "left_mean": mean(x),
            "right_mean": mean(y),
            "delta": mean(diff),
            "median": median(diff),
            "higher": sum(d > 0 for d in diff),
            "lower": sum(d < 0 for d in diff),
            "lo": lo,
            "hi": hi,
            "p_flip": sign_flip(diff),
            "host_1": hosts[0],
            "host_1_delta": mean(diff[:n]),
            "host_2": hosts[1],
            "host_2_delta": mean(diff[n:]),
            "left_first": mean(d for d, i in zip(diff, first, strict=True) if i),
            "right_first": mean(d for d, i in zip(diff, first, strict=True) if not i),
            "leave_one_min": min(loo),
            "leave_one_max": max(loo),
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", type=argparse.FileType("r"))
    p.add_argument("left")
    p.add_argument("right")
    ns = p.parse_args()
    result = list(compare(list(csv.DictReader(ns.file)), ns.left, ns.right))
    w = csv.DictWriter(sys.stdout, list(result[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(result)


if __name__ == "__main__":
    assert __debug__
    main()
