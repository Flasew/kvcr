# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Recompute block-level TPOT comparisons from the published per-replay ledgers.

Run with Python 3.10 or later from any folder. No third-party packages required.
Default mode checks each available ledger and its saved contrasts.
"""

import argparse
import csv
import itertools
import math
from functools import cache
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
ORDERS = {
    "nap": (
        "x1g x1u x1z x2g x2z x2u x3z x3u x3g x4u x4z x4g "
        "y1u y1z y1g y2u y2g y2z y3g y3z y3u y4z y4g y4u"
    ),
    "immediate": "q1u q1z q2z q2u q3z q3u q4u q4z q5u q5z q6z q6u",
    "paced": "t1z t1u t2u t2z t3u t3z t4z t4u t5u t5z t6z t6u t7z t7u t8u t8z",
    "tpot": "g1u g1z g1g g2g g2z g2u g3z g3u g3g g4g g4u g4z g5u g5g g5z g6z g6g g6u",
    "finish": (
        "s1u s1z s1g u1g u1z u1u u2z s2g u2u s2u u2g s2z s3z u3g s3u u3u s3g u3z "
        "u4u u4z u4g s4g s4z s4u s5g s5u u5z s5z u5u u5g u6g u6u s6z u6z s6u s6g"
    ),
    "confirm": (
        "z1g z1u z1z z2z z2g z2u z3u z3z z3g z4z z4u z4g z5u z5g z5z z6g z6z z6u"
    ),
}
METRICS = (
    "median_ms",
    "mean_ms",
    "weighted_ms",
    "p95_ms",
    "p99_ms",
    "median16_ms",
    "slow_pct",
    "output_tok_s",
    "wall_s",
    "send99_ms",
    "ready99_ms",
    "gpu_busy_pct",
    "reuse_pct",
    "extra_fresh",
    "fresh_skew",
    "external_tokens",
    "mean_width",
    "decode_rounds",
    "last_prompt_s",
    "short_s",
    "larger_s",
    "decode_s",
    "remaining_s",
    "hold",
    "joined",
)


@cache
def resamples(n):
    # Enumerate multisets of n draws with replacement from n intact blocks.
    draws = []
    for sample in itertools.combinations_with_replacement(range(n), n):
        counts = tuple(sample.count(i) for i in range(n))
        weight = math.factorial(n) // math.prod(math.factorial(k) for k in counts)
        draws.append((counts, weight))
    assert sum(w for c, w in draws) == n**n
    return draws


def interval(d):
    n = len(d)
    draws = sorted(
        (sum(c * x for c, x in zip(counts, d)) / n, w) for counts, w in resamples(n)
    )
    limits = []
    total = 0
    for value, w in draws:
        total += w
        while len(limits) < 2 and total * 40 >= (1, 39)[len(limits)] * n**n:
            limits.append(value)
    return limits


def flips(d):
    n = len(d)
    test = abs(sum(d))
    trials = [
        abs(sum(a * b for a, b in zip(sign, d)))
        for sign in itertools.product((-1, 1), repeat=n)
    ]
    return sum(v + 1e-10 >= test for v in trials) / len(trials)


def arm(case):
    return "n" + case[-1] if case[0] in "xy" else case[::2]


def block(case):
    return int(case[1]) + (4 if case[0] == "y" else 0)


def compute(cohort, rows, partial=False):
    cases = {}
    ledgers = set()
    assert rows
    order = ORDERS[cohort].split()
    assert [r["case"] for r in rows] == (order[: len(rows)] if partial else order)
    for r in rows:
        c = r["case"]
        assert c not in cases and len(c) == 3 and block(c) == int(r["block"])
        assert len(r["ledger_sha256"]) == 64 and r["ledger_sha256"] not in ledgers
        ledgers.add(r["ledger_sha256"])
        assert (int(r["cold_pair_tok_s"]), int(r["requests"]), int(r["outputs"])) == (
            57171,
            217,
            3161,
        )
        assert math.isclose(float(r["output_tok_s"]) * float(r["wall_s"]), 3161)
        assert 0 < float(r["median_ms"]) <= float(r["p95_ms"]) <= float(r["p99_ms"])
        assert float(r["send99_ms"]) <= float(r["ready99_ms"])
        assert (
            int(r["gpu_tokens"])
            + int(r["external_tokens"])
            + int(r["fresh0"])
            + int(r["fresh1"])
            == 2962816
        )
        assert int(r["fresh0"]) + int(r["fresh1"]) == 659200 + int(r["extra_fresh"])
        assert all(
            int(r[k]) == 0
            for k in (
                "client_errors",
                "failed_rank_keys",
                "idle_holds",
                "initial_credit_mismatches",
            )
        )
        assert r["failed_receives"] == ("" if c.endswith("z") else "0")
        cases[c] = r
    key = rows[0]["case"][0]
    if cohort == "finish":
        contrasts = (
            ("su", "sz"),
            ("sg", "sz"),
            ("uu", "uz"),
            ("ug", "uz"),
            ("su", "sg"),
            ("uu", "ug"),
            ("su", "uu"),
            ("sg", "ug"),
            ("sz", "uz"),
        )
    elif cohort == "nap":
        contrasts = (("nu", "nz"), ("nu", "ng"), ("ng", "nz"))
    elif cohort == "confirm":
        contrasts = (("zu", "zz"), ("zu", "zg"), ("zg", "zz"))
    elif cohort == "tpot":
        contrasts = (("gu", "gz"), ("gu", "gg"), ("gg", "gz"))
    else:
        contrasts = ((key + "u", key + "z"),)
    arms = {a for pair in contrasts for a in pair}
    n, leftover = divmod(len(cases), len(arms))
    if not partial:
        assert not leftover and 6 <= n <= 8
        assert n == (8 if cohort in ("nap", "paced") else 6)
    assert 1 <= n <= 8
    data = {}
    for i in range(1, n + 1):
        g = rows[(i - 1) * len(arms) : i * len(arms)]
        assert [int(r["position"]) for r in g] == list(range(1, len(arms) + 1))
        assert {arm(r["case"]) for r in g} == arms
        assert all(block(r["case"]) == i for r in g)
        for r in g:
            data.setdefault(arm(r["case"]), []).append(r)
    if not partial:
        for group in data.values():
            positions = [r["position"] for r in group]
            counts = [positions.count(str(i)) for i in range(1, len(arms) + 1)]
            if cohort == "nap":
                # Both host pairs balance each pairwise order exactly.
                expected = [2, 4, 2] if group[0]["case"][-1] == "z" else [3, 2, 3]
                assert counts == expected
            else:
                assert max(counts) == min(counts)
    output = []
    for left, r in contrasts:
        x, y = data[left], data[r]
        earlier = [int(a["position"]) < int(b["position"]) for a, b in zip(x, y)]
        if cohort == "nap" and not partial:
            assert sum(earlier[:4]) == sum(earlier[4:]) == 2
        for k in METRICS:
            a, b = [float(t[k]) for t in x], [float(t[k]) for t in y]
            d = [v - w for v, w in zip(a, b)]
            low, high = interval(d)

            def subgroup(first, d=d, earlier=earlier):
                sub = [v for v, f in zip(d, earlier) if f == first]
                return mean(sub) if sub else None

            output.append(
                dict(
                    study=cohort,
                    left=left,
                    right=r,
                    blocks=n,
                    cold_pair_tok_s=57171,
                    metric=k,
                    left_mean=mean(a),
                    right_mean=mean(b),
                    delta=mean(d),
                    pct=100 * mean(d) / mean(b) if mean(b) else None,
                    lo=low,
                    hi=high,
                    p_flip=flips(d),
                    lower=sum(v < 0 for v in d),
                    higher=sum(v > 0 for v in d),
                    left_first=subgroup(True),
                    right_first=subgroup(False),
                )
            )
    return [
        {
            k: (
                format(v, ".9g")
                if isinstance(v, float)
                else ("" if v is None else str(v))
            )
            for k, v in row.items()
        }
        for row in output
    ]


def validate_supplements(name, runs, effects):
    by_case = {row["case"]: row for row in runs}

    def read(suffix):
        with (ROOT / f"glm53-{name}-{suffix}.csv").open() as f:
            records = list(csv.DictReader(f))
        assert records and all(r["cold_pair_tok_s"] == "57171" for r in records)
        return records

    timing = read("timing")
    expected = {
        (r["left"], r["right"], str(i))
        for r in effects
        for i in range(1, int(r["blocks"]) + 1)
    }
    for row in timing:
        a, b = row["left"], row["right"]
        expected.remove((arm(a), arm(b), str(block(a))))
        assert block(a) == block(b)
        d = float(by_case[a]["median_ms"]) - float(by_case[b]["median_ms"])
        assert abs(d - float(row["delta_tpot_median"])) < 1e-6
        parts = ("pure", "small", "large", "gap", "edge")
        assert abs(d - sum(float(row[k]) for k in parts)) < 1e-6
    assert not expected
    if name in ("immediate", "paced"):
        return
    checks = read("checks")
    assert sorted(r["case"] for r in checks) == sorted(by_case)
    for r in checks:
        c = r["case"]
        assert int(r["migration_samples"]) <= (
            int(r["migration_samples_01"]) + int(r["migration_samples_23"])
        )
        assert (r["nodes_covered"] == "2") == bool(r["worker_bursts"])
        if c[-1] == "z":
            assert r["rank_receipts"] == "0"
        else:
            assert r["rank_receipts"] == "8" and r["reader_misses"] == "0"
            assert 0 <= int(r["same_output"]) <= int(r["same_first"]) <= 217
            gated = name in ("nap", "confirm") or name == "finish" and c[-1] == "u"
            assert (int(r["input_gated"]) > 0) == gated
            if name in ("confirm", "nap"):
                assert int(r["owner_pages"]) == sum(
                    int(r[k])
                    for k in (
                        "distinct_by_owner",
                        "reoffered_pages",
                        "recomputed_pages",
                    )
                )
        if name != "tpot":
            assert r["scheduled"] == r["finish_holds"]
            assert (int(r["finish_holds"]) > 0) == (c[0] in "szxy")
            admitted = int(r["admitted_on_release"]) + int(r["admitted_later"])
            assert admitted == int(r["deferred_targets"])
    repeats = read("repeats")
    controls = sorted(c for c in by_case if c[-1] == "z")
    assert sorted((r["case"], r["control"]) for r in repeats) == [
        (a, b) for a, b in itertools.combinations(controls, 2) if a[0] == b[0]
    ]
    assert sorted((r["case"], int(r["worker"])) for r in read("cpu")) == [
        (c, w) for c in sorted(by_case) for w in range(2)
    ]
    if name == "confirm":
        signals = read("wakes")
        assert sorted(
            (r["case"], int(r["worker"]), int(r["rank"])) for r in signals
        ) == [
            (c, w, rank)
            for c in sorted(by_case)
            if c[-1] == "u"
            for w in range(2)
            for rank in range(4)
        ]
        assert all(int(r["owner"]) > 0 for r in signals)
    if name == "nap":
        costs = read("wall")
        assert sorted(r["case"] for r in costs) == sorted(by_case)
        for r in costs:
            assert int(r["training_cases"]) == 3
            assert (
                abs(float(r["wall_ms"]) - 1000 * float(by_case[r["case"]]["wall_s"]))
                < 0.001
            )
            assert (
                abs(
                    float(r["wall_ms"])
                    - sum(
                        float(r[c])
                        for c in ("fitted_ms", "migration_ms", "other_ms", "outside_ms")
                    )
                )
                < 0.003
            )
        signals = read("wakes")
        for c in by_case:
            for w, role in itertools.product(("0", "1"), ("direct", "standby")):
                expected = {"g": "0", "u": "1000"}
                matches = [
                    r
                    for r in signals
                    if (r["case"], r["worker"], r["role"]) == (c, w, role)
                ]
                assert len(matches) == (0 if c[-1] == "z" else 4)
                assert all(r["delay_us"] == expected[c[-1]] for r in matches)


def main():
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("names", nargs="*")
    cmd.add_argument("--write", action="store_true")
    cmd.add_argument("--partial", action="store_true")
    args = cmd.parse_args()
    assert not (args.write and args.partial)
    for name in args.names or [
        "immediate",
        "paced",
        "tpot",
        "finish",
        "confirm",
        "nap",
    ]:
        src = ROOT / ("glm53-" + name + "-runs.csv")
        with src.open() as fp:
            rows = list(csv.DictReader(fp))
            data = compute(name, rows, args.partial)
        dest = src.with_name(src.name.replace("-runs", "-contrasts"))
        if args.write:
            with dest.open("w", newline="") as fp:
                w = csv.DictWriter(fp, fieldnames=list(data[0]), lineterminator="\n")
                w.writeheader()
                w.writerows(data)
        if not args.partial:
            with dest.open() as fp:
                assert data == list(csv.DictReader(fp)), dest
            if not args.write:
                validate_supplements(name, rows, data)
        for row in data:
            if row["metric"] in ("median_ms", "output_tok_s"):
                print(
                    *(
                        row[k]
                        for k in (
                            "study",
                            "left",
                            "right",
                            "metric",
                            "delta",
                            "lo",
                            "hi",
                            "p_flip",
                            "lower",
                            "higher",
                        )
                    )
                )
        print("Verified", src.name, len(data), "contrasts")


if __name__ == "__main__":
    assert __debug__
    main()
