# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reproduce the separate GLM-5.3 comparisons from anonymous run summaries.

This checks consistency, not provenance, KV contents or numerical accuracy.
Requires just the standard library. Positive changes favor Guard throughput.
"""

import csv
import itertools
import math
import random
import re
from pathlib import Path
from statistics import mean, median, quantiles

HERE = Path(__file__).resolve().parent
ORDERS = {
    "idle": {"a": "uzg gzu zgu ugz guz zug", "b": "gzu uzg ugz zgu zug guz"},
    "steady": {"m": "uz zu zu uz zu uz uz zu"},
    "active": {"r": "zu uz uz"},
    "light": {"w": "zu uz uz zu uz zu zu uz"},
    "published": {"e": "uz zu zu uz zu uz uz zu"},
    "paced": {"t": "zu uz uz zu uz zu zu uz"},
    "immediate": {"q": "uz zu zu uz uz zu"},
}
PLANS = {
    "immediate": "2a09ef068577db8be22f1001950ce5f6e35d5a83d4fe87203eba8220a8c38609",
    "paced": "070e61560b60fa1d4e07ee0ccaeb8d591968611a6d96b16e1b42ee773736fe65",
    "published": "1e048adb7482338b7ee12902aec3768f456d7b3591db216d7641dee8db9e6f40",
    "light": "c95419b19831ed13a07f4b7c3db07699a975852642557cac57dadd973ecb5d4e",
    "active": "e108e6a254ae019d9379b298ba5f6faef415bc71ff5ef7cbdd2f2854fc846eaa",
    "idle": "74fdcbfdfe44b657f506d1d67a0f918f243c94b2f3a802a6b3f7e1768646f0ee",
    "steady": "9b0af9a1672a81dc17117123442111b5660b106a7627b631a7e7ab9f45554962",
}
JOIN = "0df7ac08496e6589d4c5698f00066712f68d0bd06960c3b3baaefb206448dc1b"


def check(study, ledgers, flags):
    with (HERE / f"glm53-{study}.csv").open(newline="") as fp:
        rows = list(csv.DictReader(fp))
    blocks = {
        host + str(i): order
        for host, orders in ORDERS[study].items()
        for i, order in enumerate(orders.split(), 1)
    }
    expected = [k + arm for k, order in blocks.items() for arm in order]
    assert [r["case"] for r in rows] == expected
    for r in rows:
        case = r["case"]
        arm = case[-1]
        ledger = r["ledger_sha256"]
        assert re.fullmatch("[0-9a-f]{64}", ledger) and ledger not in ledgers
        ledgers.add(ledger)
        assert r["plan_sha256"] == PLANS[study] and r["scheduler_sha256"] == JOIN
        cfg = dict(f.split("=", 1) for f in r["flags"].split())
        if (
            study in ("active", "light", "published", "paced", "immediate")
            and arm == "u"
        ):
            expected_flags = dict(
                flags["u"],
                D35_IDLE_POLL="1",
                D35_STORE_WAKE="1",
                D35_HOST_HITS="1",
                D35_PACK_ONCE="1",
                D35_READER_WAKE="1",
                D35_LAZY_TABLES="1",
            )
            if study in ("paced", "immediate"):
                expected_flags.update(D35_DMA_WINDOW_PAGES="16", D35_READER_NATIVE="1")
            if study == "immediate":
                expected_flags["D35_READER_OFFSET_US"] = "0"
            if study == "published":
                expected_flags["D35_PUBLISHED_LOOKUP"] = "1"
                assert int(r["published_users"]) > 0 and r["load_failures"] == "0"
                assert int(r["published_keys"]) > 0 and 0 < float(r["ttl_s"]) <= 5
            assert cfg == expected_flags
            assert int(r["reader_waits"]) > 0
            assert 0 < int(r["linear_calls"]) <= int(r["source_calls"])
            assert 0 < int(r["linear_tokens"]) <= int(r["external_tokens"])
        else:
            assert cfg == flags.setdefault(arm, cfg)
        assert int(r["modeled_reoffers"]) == {
            "a5g": 4,
            "a6g": 7,
            "w5u": 4,
            "e3u": 4,
            "e5u": 233,
            "e7u": 4,
            "t2u": 4,
            "t4u": 4,
        }.get(case, 0)
        assert r["guard_tree"] == (
            "637036f31bc82638b99176fd17bdc0d201f8b10d"
            if study in ("active", "light", "published", "paced", "immediate")
            else "341d24dc0043d1cf873551952bc1fea1dab59c0a"
        )
        assert cfg["D35_JOIN_WINDOW"] == "3" and cfg["D35_FULL_HIT_PARTNER"] == "0"
        assert cfg["D35_SCAN_LOADS"] == cfg["D35_PARTNER"] == "1"
        assert cfg["D35_BOUNDED_DRAIN"] == cfg["D35_IDLE_STORE"] == str(int(arm == "u"))
        assert r["arm"] == ("Mooncake" if arm == "z" else "Guard")
        assert r["concurrency"] == "32" and r["host_gib_per_rank"] == "8"
        assert (r["cold_pair_tok_s"], r["requests"], r["outputs"]) == (
            "57171",
            "217",
            "3161",
        )
        assert math.isclose(float(r["wall_s"]) * float(r["output_tok_s"]), 3161)
        fresh = int(r["fresh0"]) + int(r["fresh1"])
        cached = int(r["gpu_tokens"]) + int(r["external_tokens"])
        assert (
            fresh + cached == 2962816 and fresh - 659200 == int(r["extra_fresh"]) >= 0
        )
        assert math.isclose(cached * 100 / 2303616, float(r["reuse_pct"]))
        assert 0 < float(r["gpu_busy_pct"]) <= 100
        assert 0 < float(r["send99_ms"]) <= float(r["ready99_ms"]) < math.inf
        assert 0 < float(r["median_tpot"]) < math.inf
        for key in (
            "failed_rank_keys",
            "initial_credit_mismatches",
            "client_errors",
            "idle_holds",
        ):
            assert r[key] == "0", (case, key)
        for i in "01":
            assert 0 <= int(r["wait_ticks" + i]) <= int(r["samples" + i])
            assert r["covered" + i] in ("0", "1")
        if arm != "z":
            assert r["failed_receives"] == "0"
            assert r["rank_stops"] == "8"
            assert 0 < int(r["shared_jobs"]) <= int(r["load_jobs"])
            assert 0 < int(r["shared_pages"]) <= int(r["load_pages"])
            assert 0 < int(r["metadata_queries"]) <= int(r["metadata_query_keys"])
            assert (r["native_ranks"], r["window_pages"]) == (
                ("8", "16") if study in ("paced", "immediate") else ("0", "0")
            )
            assert cfg["D35_READER_OFFSET_US"] == (
                "0" if study == "immediate" else "5000"
            )
            assert cfg["D35_LOW_OWNER"] == cfg["D35_SKIP_STORES"] == "1"
            steps, n = int(r["skipped_steps"]), int(r["skipped_rows"])
            assert (0 < steps <= n) if arm == "u" else (steps == n == 0)
    return {r["case"]: r for r in rows}, blocks


def contrast(data, blocks, other):
    test, ref = "u", other

    def rate(b, arm):
        return float(data[b + arm]["output_tok_s"])

    def gain(bids):
        return 100 * (
            sum(rate(b, test) for b in bids) / sum(rate(b, ref) for b in bids) - 1
        )

    diff = [rate(b, test) - rate(b, ref) for b in blocks]
    p = sum(
        sum(s * d for s, d in zip(signs, diff)) >= sum(diff) - 1e-10
        for signs in itertools.product((-1, 1), repeat=len(diff))
    ) / 2 ** len(diff)
    if len(blocks) == 3:
        print(
            f"Interrupted after 3 pairs  {gain(blocks):+.3f}%  {sum(d > 0 for d in diff)}/3 wins, descriptive only"
        )
        return
    strata = [
        [b for b in blocks if b.startswith(h)] for h in sorted({b[0] for b in blocks})
    ]
    rng = random.Random(53)
    draws = [
        gain([b for group in strata for b in rng.choices(group, k=len(group))])
        for _ in range(20000)
    ]
    q = quantiles(draws, n=40, method="inclusive")
    print(
        f"u vs {other}  {gain(blocks):+.3f}%  95% block bootstrap [{q[0]:+.3f}, {q[-1]:+.3f}]%"
        f"  wins {sum(d > 0 for d in diff)}/{len(diff)}  one-sided sign-flip p={p:.5f}"
    )
    for group in strata:
        print(f"  {group[0][0]}  {gain(group):+.3f}%")
    for first in (True, False):
        ids = [
            b
            for b, order in blocks.items()
            if (order.index(test) < order.index(ref)) == first
        ]
        print(f"  u {'before' if first else 'after'} {ref}  {gain(ids):+.3f}%")


def boundaries():
    """Decode-only intervals with no new async admission in either arm."""
    with (HERE / "glm53-boundaries.csv").open(newline="") as fp:
        rows = list(csv.DictReader(fp))
    expected = {
        host + str(i) + "u": name
        for name in ("steady", "light", "published", "paced", "immediate")
        for host, seq in ORDERS[name].items()
        for i in range(1, len(seq.split()) + 1)
    }
    assert len(rows) == len(expected) == 38
    assert {r["case"]: r["study"] for r in rows} == expected
    for r in rows:
        assert r["cold_pair_tok_s"] == "57171"
        for category in ("cross3", "clear"):
            assert 0 < int(r[category + "_matched"]) <= int(r[category + "_eligible"])
            assert math.isfinite(float(r[category + "_median_ms"]))
    print("Decode intervals without new loads   cold reference 57,171 prompt tok/s")
    for name in dict.fromkeys(expected.values()):
        sample = [r for r in rows if r["study"] == name]
        for category in ("cross3", "clear"):
            matched = sum(int(r[category + "_matched"]) for r in sample)
            eligible = sum(int(r[category + "_eligible"]) for r in sample)
            excess = median(float(r[category + "_median_ms"]) for r in sample)
            print(name, category, f"{matched}/{eligible}", f"{excess:+.2f} ms")
    higher = sum(
        float(r["cross3_median_ms"]) > float(r["clear_median_ms"]) for r in rows
    )
    print(f"Spanning penalty larger in {higher}/{len(rows)} pairs")


def main():
    assert __debug__, "Run with assertions enabled"
    ledgers, flags = set(), {}
    for study in ORDERS:
        data, blocks = check(study, ledgers, flags)
        print(study, "cold prefill reference 57,171 prompt tok/s")
        for arm in sorted(flags):
            group = [r for c, r in data.items() if c.endswith(arm)]
            if not group:
                continue
            print(
                arm,
                *(
                    f"{k}={mean(float(r[k]) for r in group):.3f}"
                    for k in (
                        "output_tok_s",
                        "send99_ms",
                        "ready99_ms",
                        "median_tpot",
                        "gpu_busy_pct",
                        "reuse_pct",
                        "extra_fresh",
                    )
                ),
            )
        contrast(data, blocks, "z")
        if study == "idle":
            contrast(data, blocks, "g")
    boundaries()
    assert len(ledgers) == 118
    assert flags["u"] == dict(flags["g"], D35_BOUNDED_DRAIN="1", D35_IDLE_STORE="1")


if __name__ == "__main__":
    main()
