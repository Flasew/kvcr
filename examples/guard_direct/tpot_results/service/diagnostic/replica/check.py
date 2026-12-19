# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Verify all released summaries. Optionally supply the original audited CSV directory."""

import argparse
import csv
from math import isclose
from pathlib import Path
from statistics import mean

from plot import HERE, PAIRS, render

ORDER = ["87r", "87z", "97r", "98r", "88z", "88r"]
TREATED = {"87r", "88r"}
GUARD = TREATED | {"97r", "98r"}
LABELS = {
    "first_restore": "One restore",
    "Guard": "Usual Guard",
    "Mooncake": "Mooncake",
}


def rows(name, *keys):
    def read(folder):
        with (folder / (name + ".csv")).open(encoding="utf-8") as stream:
            return list(csv.DictReader(stream))

    data = read(HERE)
    assert all(row["cold_pair_tok_s"] == "57171" for row in data)
    indexed = {tuple(r[k] for k in keys): r for r in data}
    assert len(indexed) == len(data)
    if source:
        for row, original in zip(data, read(source), strict=True):
            assert row == {k: original[k] for k in row}
    return indexed


def check_client(c, r, report):
    assert r["arm"] == (
        "first_restore" if c in TREATED else "Guard" if c in GUARD else "Mooncake"
    )
    assert (r["requests"], r["outputs"], r["instrumented"]) == ("217", "3161", "0")
    assert all(
        r[k] == "0"
        for k in ("client_errors", "failed_rank_keys", "initial_credit_mismatches")
    )
    assert r["failed_receives"] == ("0" if c in GUARD else "")
    assert isclose(3161 / float(r["wall_s"]), float(r["output_tok_s"]))
    assert isclose(100 * (1 - int(r["extra_fresh"]) / 2303616), float(r["reuse_pct"]))
    assert int(r["fresh0"]) + int(r["fresh1"]) == 659200 + int(r["extra_fresh"])
    assert float(r["ready99_ms"]) >= float(r["send99_ms"]) > 0
    fields = [
        "A" if c in ORDER[:3] else "B",
        c,
        LABELS[r["arm"]],
        "57,171",
        *(f"{float(r[k]):.2f}" for k in ["output_tok_s", "median_ms", "weighted_ms"]),
        *(f"{float(r[k]) / 1000:.3f}" for k in ["send99_ms", "ready99_ms"]),
        f"{float(r['gpu_busy_pct']):.1f}%",
        str(int(r["waits0"]) + int(r["waits1"])),
    ]
    assert "| " + " | ".join(fields) + " |" in report


def check_workers(clients):
    owners = rows("owners", "case", "replica")
    restores = rows("restores", "case", "worker")
    assert set(owners) == {(c, i) for c in GUARD for i in "01"}
    assert set(restores) == {(c, i) for c in ORDER for i in "01"}
    for (c, i), r in restores.items():
        if c not in GUARD:
            assert not r["activated"] and not r["loads"]
            continue
        o = owners[c, i]
        assert r["activated"] == str(int(c in TREATED))
        assert int(r["pages"]) >= 32 and r["loads"] == o["load_jobs"]
        if c in TREATED:
            assert 0 < float(r["post_forward_tail_ms"]) <= float(r["all_rank_ms"])
        assert int(o["max_assigned"]) <= int(o["capacity_per_rank"]) == 2488
        assert int(o["offers"]) == int(o["submitted"]) + int(o["suppressed"])
        for kind, total in [("stored", "submitted"), ("load", "load_pages")]:
            assert sum(int(o[f"{kind}_pages_r{j}"]) for j in range(4)) == int(o[total])
    for c in GUARD:
        assert (
            sum(int(owners[c, i]["submitted"]) for i in "01")
            == int(clients[c]["deposits"])
            == 10300
        )
        assert sum(int(owners[c, i]["load_pages"]) for i in "01") == int(
            clients[c]["loads"]
        )
    selected = [r for r in restores.values() if r["activated"] == "1"]
    assert [int(r["step"]) for r in selected] == [25, 27, 26, 24]
    assert [round(float(r["all_rank_ms"]), 2) for r in selected] == [
        27.74,
        32.33,
        21.64,
        21.98,
    ]


def check_agreement():
    outputs = rows("output-check", "case", "control", "subset")
    pairs = {(c, z) for c in GUARD for z in ("87z", "88z")} | {("87z", "88z")}
    subsets = {"all", "external", "non_external", "control_external", "both_external"}
    assert set(outputs) == {(a, b, s) for a, b in pairs for s in subsets}
    for r in outputs.values():
        n, f, w = (int(r[k]) for k in ("requests", "same_first", "same_output"))
        assert 0 <= w <= f <= n <= 217
        assert isclose(100 * f / n, float(r["first_pct"])) and isclose(
            100 * w / n, float(r["whole_pct"])
        )
    for a, b in pairs:
        assert outputs[a, b, "all"]["requests"] == "217"
        for k in ("requests", "same_first", "same_output"):
            assert int(outputs[a, b, "all"][k]) == sum(
                int(outputs[a, b, s][k]) for s in ("external", "non_external")
            )
    for pair, expected in [
        (PAIRS[0], (176, 19)),
        (PAIRS[1], (170, 22)),
        (("87z", "88z"), (175, 18)),
    ]:
        assert (
            tuple(
                int(outputs[pair + ("all",)][k]) for k in ("same_first", "same_output")
            )
            == expected
        )


def main():
    report = (HERE / "README.md").read_text(encoding="utf-8")
    clients = {c: r for (c,), r in rows("verified-clients", "case").items()}
    assert list(clients) == ORDER
    for c, r in clients.items():
        check_client(c, r, report)
    check_workers(clients)
    check_agreement()
    contrasts = rows("verified-contrasts", "case", "control")
    assert set(contrasts) == set(PAIRS) | {("97r", "87z"), ("98r", "88z")}
    for (a, b), r in contrasts.items():
        for key in (
            "gain_pct",
            "output_tok_s",
            "median_ms",
            "weighted_ms",
            "send99_ms",
            "ready99_ms",
            "one_position_ms",
            "large_tokens",
        ):
            metric = "output_tok_s" if key == "gain_pct" else key
            x, y = float(clients[a][metric]), float(clients[b][metric])
            assert isclose(
                float(r[key]),
                100 * (x / y - 1) if key == "gain_pct" else x - y,
                abs_tol=1e-9,
            )
    assert [round(float(contrasts[p]["gain_pct"]), 2) for p in PAIRS] == [
        -3.09,
        0.65,
        0.26,
        0.66,
    ]
    assert [
        round(mean(float(contrasts[p][k]) for p in PAIRS[:2]) / 1000, 3)
        for k in ("send99_ms", "ready99_ms")
    ] == [-0.384, 0.424]
    assert [int(float(contrasts[p]["large_tokens"])) for p in PAIRS[2:]] == [31, 33]

    def large(c):
        return int(clients[c]["large_tokens"]) * float(clients[c]["large_ms"]) / 2944

    assert round(mean(large(a) - large(b) for a, b in PAIRS[2:]), 2) == 6.13
    assert round(mean(float(contrasts[p]["weighted_ms"]) for p in PAIRS[2:]), 2) == 5.92
    assert render(contrasts) == (HERE / "paired.svg").read_text(encoding="utf-8")
    print(
        "Verified 6 clients, 6 comparisons, 12 replicas, 45 agreement rows, table and SVG."
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    source = parser.parse_args().source
    main()
