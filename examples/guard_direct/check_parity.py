# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Recompute the published comparison with only the Python standard library.

Checks internal ledger consistency. It cannot attest to the underlying logs
or prove output accuracy. Each held-out pair uses one distinct control.
"""

import csv
import itertools
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median, stdev

HERE = Path(__file__).resolve().parent


def check(data):
    # Lock down the confirmation order and held-out sample count.
    orders = {
        "F": "h1z h1g h2g h2z h3g h3z h4z h4g h5z h5g h6g h6z",
        "C2": "d1g d1z d2z d2g d3z d3g d4g d4z d5g d5z d6z d6g",
    }
    assert Counter(r["study"] for r in data) == {"screen": 97, "heldout": 24}
    for host, sequence in orders.items():
        assert [
            r["case"]
            for r in data
            if r["study"] == "heldout" and r["host_pair"] == host
        ] == sequence.split()
    assert len({r["case"] for r in data}) == len(data)
    assert len({r["ledger_sha256"] for r in data}) == len(data)
    for i, r in enumerate(data):
        assert int(r["run_order"]) == i + 1
        for k in ("trace_sha256", "ledger_sha256", "scheduler_sha256"):
            assert re.fullmatch("[a-f0-9]{64}", r[k])
        for k in ("trace_sha256", "scheduler_sha256"):
            assert r[k] == data[0][k]
        config = dict(f.split("=") for f in r["flags"].split())
        assert r["scheduler_sha256"] == (
            "d8711a62ee332b4e2e507e5e81a15266d42cd39f626c8a3eeb16a85c5120b76c"
        )
        assert config["D35_JOIN_WINDOW"] == "3"
        assert config["D35_SCAN_LOADS"] == config["D35_PARTNER"] == "1"
        assert r["requests"] == "217" and r["outputs"] == "3161"
        assert r["cold_pair_tok_s"] == "57171"
        assert math.isclose(float(r["wall_s"]) * float(r["output_tok_s"]), 3161)
        cached = int(r["gpu_tokens"]) + int(r["external_tokens"])
        fresh = int(r["fresh0"]) + int(r["fresh1"])
        assert cached + fresh == 2962816
        assert fresh - 659200 == int(r["extra_fresh"]) >= 0
        assert math.isclose(cached * 100 / 2303616, float(r["reuse_pct"]))
        assert all(
            int(r[k] or 0) == 0
            for k in (
                "failed_receives",
                "failed_rank_keys",
                "initial_credit_mismatches",
                "client_errors",
            )
        )
        if r["case"].endswith("z"):
            assert r["arm"] == "Mooncake" and len(config) == 3
        else:
            assert r["arm"] == "Guard" and r["rc_ranks"] == "8"


def evaluate(study, pairs):
    screen = study.startswith("screen/")
    if not screen:
        assert len({a["flags"] for a, b in pairs}) == 1
        assert len({a["version"] for a, b in pairs}) == 1
        assert len({b["case"] for a, b in pairs}) == len(pairs)
        balance = Counter(
            (a["host_pair"], int(a["run_order"]) < int(b["run_order"]))
            for a, b in pairs
        )
        assert len(balance) == 4 and len(set(balance.values())) == 1

    def values(i, key):
        return [float(p[i][key]) for p in pairs]

    g, m = [values(i, "output_tok_s") for i in range(2)]
    deltas = [a - b for a, b in zip(g, m)]
    n = len(deltas)
    label = f"{study:15}  {sum(x > 0 for x in deltas)}/{n} wins"
    print(
        f"{label}   {mean(g):6.2f} vs {mean(m):6.2f} output tok/s    {100 * (mean(g) / mean(m) - 1):+.2f}%"
    )
    if screen:
        return
    p = (
        sum(
            sum(x * s for x, s in zip(deltas, signs)) >= sum(deltas) - 1e-10
            for signs in itertools.product((-1, 1), repeat=n)
        )
        / 2**n
    )
    changes = [100 * (a / b - 1) for a, b in zip(g, m)]
    # Approximate paired t interval for the absolute per-replay rate delta.
    # Assumes independent pairs. This is a sensitivity check on two hosts
    # per deployment, not a generalization interval across workloads.
    assert n == 12
    half = 2.200985 * stdev(deltas) / math.sqrt(n)
    print(
        f"    Paired mean rate change {mean(deltas):+.3f} output tok/s"
        f"    Approximate 95% interval [{mean(deltas)-half:+.3f}, {mean(deltas)+half:+.3f}]"
    )
    print(
        f"    Median paired difference {median(changes):+.2f}%    One-sided sign-flip probability {p:.4f}"
    )
    for k in ("send99_ms", "ready99_ms", "median_tpot", "extra_fresh", "gpu_busy_pct"):
        print(f"    {k:15}   {mean(values(0, k)):.2f} vs {mean(values(1, k)):.2f}")


def main():
    with (HERE / "glm53-parity.csv").open() as fp:
        data = list(csv.DictReader(fp))
    check(data)
    controls = {r["case"][:2]: r for r in data if r["arm"] == "Mooncake"}
    print(
        f"{len(data)} complete runs. Cold compute reference 57,171 prompt tokens/s across both replicas."
    )
    groups = defaultdict(list)
    for a in data:
        if a["arm"] == "Mooncake":
            continue
        b = controls[a["case"][:2]]
        for k in ("host_pair", "study", "checkpoint_advice"):
            assert a[k] == b[k]
        key = a["study"] if a["study"] != "screen" else "screen/" + a["case"][-1]
        groups[key].append((a, b))
    for key, pairs in sorted(groups.items()):
        evaluate(key, pairs)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable the ledger checks")
    main()
