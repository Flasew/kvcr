# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Recompute the published comparisons using only the adjacent CSV files."""

import csv
from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import mean, median

from plot import CASES, PAIRS, render

D = Path(__file__).resolve().parent


def rows(name):
    with (D / (name + ".csv")).open(encoding="utf-8") as f:
        data = list(csv.DictReader(f))
    assert data and all(r["cold_pair_tok_s"] == "57171" for r in data)
    return data


def index(name, key):
    data = rows(name)
    result = {(r["case"], r[key]): r for r in data}
    assert len(result) == len(data)
    return result


def check_hosts():
    host = index("host", "replica")
    assert list(host) == [(c, w) for c in CASES for w in "01"]
    for h in host.values():
        assert 0.95 <= float(h["coverage"]) <= 1 and float(h["throttled_ms"]) == 0
        assert (
            0
            <= int(h["migration_waits"])
            <= int(h["slow_samples"])
            <= 4 * int(h["samples"])
        )
        off = float(h["elapsed_ms"]) - float(h["main_run_ms"]) - float(h["queue_ms"])
        assert isclose(off, float(h["off_ms"]))
    assert [int(host["38r", i]["migration_waits"]) for i in "01"] == [61, 0]
    assert [round(float(host["38r", i]["off_ms"])) for i in "01"] == [676, 226]
    return host


def check_activation(clients):
    proof = index("activation", "replica")
    owners = index("owners", "replica")
    assert (
        set(proof)
        == set(owners)
        == {(c, w) for c in CASES if c.endswith("r") for w in "01"}
    )
    timed = []
    for (c, w), r in proof.items():
        times = [int(r[f"rank{j}_ns"]) for j in range(4)]
        assert min(times) > 0
        if c in clients:
            enabled = c != "39r"
            assert r["action"] == ("warm" if enabled else "control")
            assert int(r["payload_pages"]) == (256 if enabled else 0)
            assert r["allocated_delta_bytes"] == r["reserved_delta_bytes"] == "0"
            assert int(r["last_ready_to_first_start_ns"]) > 0
            if enabled:
                timed.extend(times)
        else:
            assert c in ("34r", "36r") and r["action"] == "defer_init"
        o = owners[c, w]
        assert int(o["offers"]) == int(o["submitted"]) + int(o["suppressed"])
        assert int(o["max_assigned"]) <= int(o["capacity_per_rank"]) == 2488
        for prefix, k in [("stored", "submitted"), ("load", "load_pages")]:
            assert sum(int(o[f"{prefix}_pages_r{i}"]) for i in range(4)) == int(o[k])
    assert len(timed) == 16 and [round(f(timed) / 1e6, 2) for f in [min, max]] == [
        6.51,
        16.64,
    ]
    for c in ["37r", "38r", "39r"]:
        for key, k in [("deposits", "submitted"), ("loads", "load_pages")]:
            assert int(clients[c][key]) == sum(int(owners[c, w][k]) for w in "01")


def warmup(host):
    clients = {r["case"]: r for r in rows("warm")}
    assert list(clients) == CASES[4:]
    report = (D / "README.md").read_text(encoding="utf-8")
    for c, r in clients.items():
        assert (r["requests"], r["outputs"], r["instrumented"]) == ("217", "3161", "0")
        assert all(
            r[k] == "0"
            for k in ("client_errors", "failed_rank_keys", "initial_credit_mismatches")
        )
        assert r["failed_receives"] == ("0" if c.endswith("r") else "")
        assert isclose(3161 / float(r["wall_s"]), float(r["output_tok_s"]))
        assert isclose(
            float(r["reuse_pct"]), 100 * (1 - int(r["extra_fresh"]) / 2303616)
        )
        assert all(host[c, w]["migration_waits"] == r["waits" + w] for w in "01")
        arm = {"full_warm": "Warm", "Guard": "Flag off", "Mooncake": "Mooncake"}[
            r["arm"]
        ]
        fields = [
            c,
            arm,
            "57,171",
            *(
                f"{float(r[k]):.2f}"
                for k in ("output_tok_s", "median_ms", "weighted_ms")
            ),
            *(f"{float(r[k]) / 1000:.3f}" for k in ("send99_ms", "ready99_ms")),
            f"{float(r['gpu_busy_pct']):.1f}%",
        ]
        assert "| " + " | ".join(fields) + " |" in report
    check_activation(clients)
    pairs = index("pairs", "control")
    assert set(pairs) == set(PAIRS)
    gaps = defaultdict(list)
    for r in rows("retirement"):
        for scope in ("matched", "quiet") if int(r["quiet"]) else ("matched",):
            gaps[r["case"], r["control"], scope].append(
                (float(r["interval_us"]) - float(r["ref_us"])) / 1000
            )
    for (a, b), row in pairs.items():
        for k in (
            "output_tok_s",
            "weighted_ms",
            "median_ms",
            "send99_ms",
            "ready99_ms",
            "one_position_ms",
            "large_tokens",
        ):
            x, y = float(clients[a][k]), float(clients[b][k])
            assert isclose(float(row[k]), x - y)
            if k == "output_tok_s":
                assert isclose(float(row["gain_pct"]), 100 * (x / y - 1))
        for scope in ("matched", "quiet"):
            vals = gaps[a, b, scope]
            assert len(vals) == int(row[scope + "_n"])
            assert (
                isclose(median(vals), float(row[scope + "_ms"]))
                if vals
                else not row[scope + "_ms"]
            )
    for k in ("gain_pct", "output_tok_s", "weighted_ms", "ready99_ms"):
        print(
            "Warm minus Mooncake",
            k,
            round(mean(float(pairs[p][k]) for p in PAIRS[:2]), 4),
        )
    return pairs


def measured():
    by = defaultdict(list)
    for r in rows("matches"):
        assert (r["case"], r["reference"]) in [("34r", "34z"), ("36r", "36z")]
        by[r["case"], r["subset"]].append(r)
    expected = {
        ("34r", "all"): (15, 6),
        ("34r", "separated"): (12, 5),
        ("34r", "quiet"): (1, 0),
        ("36r", "all"): (37, 0),
        ("36r", "separated"): (22, 0),
        ("36r", "quiet"): (10, 0),
    }
    assert set(expected) == set(by)
    for (c, s), group in by.items():
        filtered = [
            r for r in group if float(r["lead_ms"]) > 1 and float(r["host_us"]) < 100
        ]
        assert (len(group), len(filtered)) == expected[c, s]
        for label, selected in [("full", group), ("queued", filtered)]:
            if not selected:
                continue

            def deltas(k, sample=selected):
                return [float(r[k]) - float(r["ref_" + k]) for r in sample]

            values = [
                round(median(deltas(k)) * 1000, 1)
                for k in ("graph_ms", "outside_graph_ms", "cycle_ms")
            ]
            if c == "34r" and s == "all":
                assert values[:2] == (
                    [397.6, 10.5] if label == "full" else [397.7, 8.7]
                )
            print(
                c,
                s,
                label,
                sum(d > 0 for d in deltas("graph_ms")),
                "of",
                len(selected),
                "positive, graph/outside/cycle µs",
                *values,
            )
    launches = index("launch", "rank")
    assert len(launches) == 36
    assert all(
        int(r["cupti"]) == int(c.startswith("36") and k == "0")
        for (c, k), r in launches.items()
    )
    assert [round(float(launches[c, "0"]["host_us"]), 1) for c in CASES[:4]] == [
        38.7,
        36.6,
        1690.2,
        1712.0,
    ]
    kernels = rows("kernels")
    assert len(kernels) == 37
    for r in kernels:
        d = float(r["graph_ms"]) - float(r["ref_graph_ms"])
        union = float(r["delta_kernel_union_ms"])
        assert isclose(d, float(r["delta_graph_ms"]))
        assert isclose(
            union,
            float(r["delta_kernel_sum_ms"]) - float(r["delta_overlap_ms"]),
            abs_tol=1e-8,
        )
        assert isclose(
            d,
            union + float(r["delta_internal_gap_ms"]) + float(r["delta_edge_ms"]),
            abs_tol=1e-8,
        )
    for metric in ("graph", "kernel_union", "edge"):
        vals = [float(r["delta_" + metric + "_ms"]) * 1000 for r in kernels]
        print(
            "CUPTI rank zero",
            metric,
            "mean and median µs",
            round(mean(vals), 2),
            round(median(vals), 2),
        )


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    host = check_hosts()
    pairs = warmup(host)
    measured()
    for r in rows("agreement"):
        assert (
            int(r["same_output"]) <= int(r["same_first"]) <= int(r["requests"]) == 217
        )
        for k, v in [("first_pct", "same_first"), ("whole_pct", "same_output")]:
            assert isclose(float(r[k]), int(r[v]) * 100 / 217)
    assert render(pairs, host) == (D / "warm.svg").read_text(encoding="utf-8")
    print(
        "Verified nine clients, 18 replicas, startup receipts, paired data and the figure."
    )


if __name__ == "__main__":
    main()
