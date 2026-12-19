# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Verify each pair and rebuild both studies separately from the released counts."""

import argparse
import csv
from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import mean, median

from plot import ORDER, render

HERE = Path(__file__).resolve().parent
START = "<!-- BEGIN RESULTS -->"
END = "<!-- END RESULTS -->"
STUDIES = [("One stream", ["41", "42"]), ("First restore", ["43", "44", "45", "46"])]


def read(folder, name):
    with (folder / (name + ".csv")).open(encoding="utf-8") as fp:
        rows = list(csv.DictReader(fp))
    assert all(row["cold_pair_tok_s"] == "57171" for row in rows)
    return rows


def index(folder, name, key):
    data = read(folder, name)
    out = {(r["case"], r[key]): r for r in data}
    assert len(out) == len(data)
    return out


def checks(folder, partial):
    obs = read(folder, "clients")
    clients = {r["case"]: r for r in obs}
    diffs = read(folder, "pairs")
    pairs = {r["case"][:2]: r for r in diffs}
    assert len(pairs) == len(diffs) > 0 and list(pairs) == list(ORDER)[: len(pairs)]
    assert partial or len(pairs) == len(ORDER), (
        "Missing pairs, use --partial during collection"
    )
    assert [r["case"] for r in obs] == [p + x for p in pairs for x in ORDER[p]]
    hosts = index(folder, "host", "replica")
    owners = index(folder, "owners", "replica")
    activation = index(folder, "activation", "replica")
    assert set(hosts) == {(c, w) for c in clients for w in "01"}
    assert set(activation) == set(owners) == {(p + "r", w) for p in pairs for w in "01"}
    for c, row in clients.items():
        guard = c.endswith("r")
        stream = c[:2] in STUDIES[0][1]
        assert row["arm"] == (
            ("one_stream" if stream else "first_restore") if guard else "Mooncake"
        )
        assert (row["requests"], row["outputs"], row["instrumented"]) == (
            "217",
            "3161",
            "0",
        )
        assert all(
            row[k] == "0"
            for k in ("client_errors", "failed_rank_keys", "initial_credit_mismatches")
        )
        assert row["failed_receives"] == ("0" if guard else "")
        assert isclose(float(row["output_tok_s"]), 3161 / float(row["wall_s"]))
        assert 0 < float(row["median_ms"]) <= float(row["p95_ms"])
        assert 0 < float(row["weighted_ms"]) and isclose(
            float(row["weighted_ms"]), float(row["post_first_ms"]) / 2944
        )
        assert 0 < float(row["send99_ms"]) <= float(row["ready99_ms"])
        f0, f1 = int(row["fresh0"]), int(row["fresh1"])
        assert f0 + f1 == 659200 + int(row["extra_fresh"])
        assert abs(f0 - f1) == int(row["fresh_skew"])
        assert isclose(
            float(row["reuse_pct"]), 100 * (1 - int(row["extra_fresh"]) / 2303616)
        )
        assert 0 < float(row["gpu_busy_pct"]) <= 100
        for w in "01":
            h = hosts[c, w]
            assert 0.95 <= float(h["coverage"]) <= 1
            assert 0 <= int(h["migration_waits"]) <= int(h["slow_samples"])
            assert row["waits" + w] == h["migration_waits"]
            if not guard:
                continue
            a, o = activation[c, w], owners[c, w]
            assert a["ranks_checked"] == "4"
            assert 0 < int(a["reader_jobs"]) <= int(o["load_jobs"])
            assert 0 < int(a["reader_pages"]) <= int(o["load_pages"])
            if stream:
                assert a["shared_delivery_ranks"] == "4" and not a["selected_step"]
            else:
                assert not a["shared_delivery_ranks"]
                assert (
                    0 < int(a["selected_width"]) <= 32 and int(a["selected_step"]) > 0
                )
                assert (
                    32
                    <= int(a["selected_pages"])
                    <= int(o["load_pages"]) - int(a["reader_pages"])
                )
                assert a["peer"] in ("0", "1")
                assert 0 <= float(a["post_forward_tail_ms"]) <= float(a["all_rank_ms"])
            assert int(o["offers"]) == int(o["suppressed"]) + int(o["submitted"])
            assert int(o["max_assigned"]) <= int(o["capacity_per_rank"]) == 2488
            for what, key in [("stored", "submitted"), ("load", "load_pages")]:
                assert sum(int(o[f"{what}_pages_r{i}"]) for i in range(4)) == int(
                    o[key]
                )
        if guard:
            for k, key in [("deposits", "submitted"), ("loads", "load_pages")]:
                assert int(row[k]) == sum(int(owners[c, w][key]) for w in "01")

    gaps = defaultdict(list)
    for r in read(folder, "retirement"):
        p = r["case"][:2]
        assert p in pairs and r["case"] == p + "r" and r["control"] == p + "z"
        d = (float(r["interval_us"]) - float(r["ref_us"])) / 1000
        gaps[p, "matched"].append(d)
        assert r["quiet"] in ("0", "1")
        if int(r["quiet"]):
            gaps[p, "quiet"].append(d)
    for p, r in pairs.items():
        assert r["case"] == p + "r" and r["control"] == p + "z"
        a, b = clients[p + "r"], clients[p + "z"]
        for k in (
            "output_tok_s",
            "median_ms",
            "weighted_ms",
            "send99_ms",
            "ready99_ms",
            "one_position_ms",
            "large_tokens",
        ):
            x, y = float(a[k]), float(b[k])
            assert isclose(float(r[k]), x - y, abs_tol=1e-9)
            if k == "output_tok_s":
                assert isclose(float(r["gain_pct"]), 100 * (x / y - 1), abs_tol=1e-9)
        for scope in ("matched", "quiet"):
            values = gaps[p, scope]
            assert len(values) == int(r[scope + "_n"])
            val = r[scope + "_ms"]
            assert (
                isclose(float(val), median(values), abs_tol=1e-9) if values else not val
            )

    agreement = index(folder, "agreement", "control")
    want = set()
    for _, prefixes in STUDIES:
        active = [p for p in prefixes if p in pairs]
        want.update((a + "r", b + "z") for a in active for b in active)
        want.update((a + "z", b + "z") for a in active for b in active if a < b)
    assert set(agreement) == want
    for r in agreement.values():
        assert (
            0
            <= int(r["same_output"])
            <= int(r["same_first"])
            <= int(r["requests"])
            == 217
        )
        for k, count in [("first_pct", "same_first"), ("whole_pct", "same_output")]:
            assert isclose(float(r[k]), int(r[count]) * 100 / 217)
    return clients, pairs, agreement


def signed(x, places=2):
    return f"{x:+.{places}f}".replace("-", "−")


def table(rows):
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in rows)


def section(clients, pairs, agreement):
    means = [
        [
            "Variant",
            "Wins",
            "Cold prefill/s",
            "Guard tok/s",
            "Mooncake tok/s",
            "Δ tok/s",
            "Δ median ms",
            "Δ weighted ms",
            "Δ send p99 s",
            "Δ ready p99 s",
        ],
        ["---", *(["---:"] * 9)],
    ]
    notes = []
    if len(pairs) < len(ORDER):
        notes.append(
            f"**Interim results.** {len(pairs)} of six planned pairs passed the paired audit. Run the checker with `--partial` until both studies finish."
        )
    for label, prefixes in STUDIES:
        ids = [p for p in prefixes if p in pairs]
        if not ids:
            continue
        rates = [float(pairs[p]["output_tok_s"]) for p in ids]
        means.append(
            [
                label,
                f"{sum(x > 0 for x in rates)}/{len(ids)}",
                "57,171",
                *(
                    f"{mean(float(clients[p + arm]['output_tok_s']) for p in ids):.2f}"
                    for arm in "rz"
                ),
                signed(mean(rates)),
                *(
                    signed(mean(float(pairs[p][k]) for p in ids) / div, places)
                    for k, div, places in [
                        ("median_ms", 1, 2),
                        ("weighted_ms", 1, 2),
                        ("send99_ms", 1000, 3),
                        ("ready99_ms", 1000, 3),
                    ]
                ),
            ]
        )
    notes.extend(
        [
            table(means),
            "![Guard minus Mooncake for every completed pair, ordered by replay](paired.svg)",
        ]
    )
    if "43" in pairs:
        runs = [p for p in STUDIES[1][1] if p in pairs]
        a = [float(pairs[p]["output_tok_s"]) for p in runs]
        if len(runs) == 4:
            loo = [mean(a[:i] + a[i + 1 :]) for i in range(4)]
            rz, zr = [
                mean(float(pairs[p]["output_tok_s"]) for p in runs if ORDER[p] == x)
                for x in ("rz", "zr")
            ]
            notes.append(
                f"**First restore by order.** Guard minus Mooncake averaged {signed(rz)} tok/s with Guard first and {signed(zr)} tok/s with Mooncake first. Omitting one pair at a time gave means from {signed(min(loo))} to {signed(max(loo))} tok/s. These four pairs share one deployment."
            )
    notes.append(
        "Cold prefill is the measured reference in fresh prompt positions/s across both replicas. The next table shows each client in order. The last two columns count preemptions and slow rank samples in Linux page migration waits. Multiple ranks can wait together, so these counts cannot be converted to wall time."
    )
    raw = [
        [
            "Run",
            "Cold prefill/s",
            "Output tok/s",
            "Median TPOT ms",
            "Weighted ms",
            "Send p99 s",
            "Ready p99 s",
            "GPU busy",
            "Preemptions",
            "Wait samples",
        ],
        ["---", *(["---:"] * 9)],
    ]
    for c, r in clients.items():
        raw.append(
            [
                c,
                "57,171",
                *(
                    f"{float(r[k]):.2f}"
                    for k in ("output_tok_s", "median_ms", "weighted_ms")
                ),
                *(f"{float(r[k]) / 1000:.3f}" for k in ("send99_ms", "ready99_ms")),
                f"{float(r['gpu_busy_pct']):.1f}%",
                r["preemptions"],
                int(r["waits0"]) + int(r["waits1"]),
            ]
        )
    notes.append(table(raw))

    def frac(matches, k):
        return f"{100 * sum(int(x[k]) for x in matches) / (217 * len(matches)):.1f}%"

    for label, prefixes in STUDIES:
        active = [p for p in prefixes if p in pairs]
        if not active:
            continue
        matched = [agreement[p + "r", p + "z"] for p in active]
        repeat = [agreement[p + "z", q + "z"] for p in active for q in active if p < q]
        detail = f"**{label} output agreement.** Guard and Mooncake matched on {frac(matched, 'same_first')} of first tokens and {frac(matched, 'same_output')} of full outputs within pairs."
        if repeat:
            detail += f" Mooncake repeats matched on {frac(repeat, 'same_first')} of first tokens and {frac(repeat, 'same_output')} of full outputs."
        notes.append(detail)
    notes.append(
        "The agreement checks share prompts and controls and cannot establish numerical equivalence."
    )
    return "\n\n".join(notes)


def build(folder, template, partial):
    clients, pairs, agreement = checks(folder, partial)
    assert template.count(START) == template.count(END) == 1
    left, right = template.split(START)[0], template.split(END)[1]
    content = section(clients, pairs, agreement)
    (folder / "README.md").write_text(
        f"{left}{START}\n{content}\n{END}{right}", encoding="utf-8"
    )
    (folder / "paired.svg").write_text(render(pairs), encoding="utf-8")


def verify(folder, partial):
    clients, pairs, agreement = checks(folder, partial)
    report = (folder / "README.md").read_text(encoding="utf-8")
    assert report.split(START)[1].split(END)[0].strip() == section(
        clients, pairs, agreement
    )
    assert (folder / "paired.svg").read_text(encoding="utf-8") == render(pairs)
    print(
        f"Verified {len(clients)} clients, {len(pairs)} pairs, {len(agreement)} output comparisons, table and figure."
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true")
    verify(HERE, parser.parse_args().partial)
