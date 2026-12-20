# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check the placement decisions, timing, matched differences and two SVG figures."""

import argparse
import csv
from math import isclose
from pathlib import Path
from statistics import mean

import plot

HERE = Path(__file__).resolve().parent
START = "<!-- BEGIN RESULTS -->"
END = "<!-- END RESULTS -->"
BLOCKS = [["47r", "47z"], ["48z", "48r"], ["49r", "49z", "90r"], ["91r", "50z", "50r"]]
ORDER = [c for b in BLOCKS for c in b]
HISTORY = [str(i) + "r" for i in range(41, 47)]
ADAPTIVE = ["47r", "48r", "49r", "50r"]
LOCAL = ["90r", "91r"]
COMPARISONS = [
    ("47r", "47z"),
    ("48r", "48z"),
    ("49r", "49z"),
    ("49r", "90r"),
    ("90r", "49z"),
    ("50r", "50z"),
    ("50r", "91r"),
    ("91r", "50z"),
]


def arm(c):
    assert c in HISTORY + ORDER
    if c in HISTORY:
        return "one_stream" if c in HISTORY[:2] else "first_restore"
    return "adaptive" if c in ADAPTIVE else "local" if c in LOCAL else "Mooncake"


def indexed(folder, name, *keys):
    with (folder / (name + ".csv")).open() as fp:
        rows = list(csv.DictReader(fp))
    assert all(r["cold_pair_tok_s"] == "57171" for r in rows)
    out = {tuple(r[k] for k in keys) if len(keys) > 1 else r[keys[0]]: r for r in rows}
    assert len(out) == len(rows)
    return out


def placement(c, r):
    assert r["arm"] == arm(c)
    if c in HISTORY:
        assert r["moved"] == "0" and all(
            r[k] == "" for k in ("free0_pages", "free1_pages", "blocks0", "blocks1")
        )
    else:
        free = [int(r["free" + i + "_pages"]) for i in "01"]
        large = [8192 * int(r["blocks" + i]) for i in "01"]
        assert all(0 <= l <= f and f > 0 for l, f in zip(large, free, strict=True))
        eligible = (
            free[0] * 65536 > 100 * 2**30
            and 100 * large[0] > 18 * free[0]
            and 100 * large[1] < 8 * free[1]
        )
        assert r["moved"] == str(int(c in ADAPTIVE and eligible))
    assert r["counters"] in ("compact", "buddy", "unavailable")
    for p in ("startup_", "service_"):
        assert float(r[p + "s"]) > 0 and int(r[p + "sample_bins"]) > 0
        assert 0 <= int(r[p + "wait_bins"]) <= int(r[p + "sample_bins"])
        assert float(r[p + "offcpu_ms"]) >= 0
        if not int(r[p + "wait_bins"]):
            assert float(r[p + "offcpu_ms"]) == 0
        for k in ("success", "fail", "overlap_s"):
            if r["counters"] == "unavailable":
                assert r[p + k] == ""
            else:
                assert float(r[p + k]) >= 0
        if r[p + "overlap_s"]:
            assert float(r[p + "overlap_s"]) <= float(r[p + "s"]) + 0.0001
    assert 0 <= int(r["gated_n"]) + int(r["ungated_n"]) <= int(r["shared_jobs"])
    for n, k in [
        ("gated_n", "gated_us_page"),
        ("ungated_n", "ungated_us_page"),
        ("matched_fills", "fill_ratio_23_over_01"),
        ("matched_fills", "fill_api_us_page_01"),
        ("matched_fills", "fill_api_us_page_23"),
    ]:
        assert int(r[n]) >= 0
        assert float(r[k]) > 0 if int(r[n]) else not r[k]


def checks(folder, partial):
    clients = indexed(folder, "clients", "case")
    pairs = indexed(folder, "contrasts", "case", "control")
    obs = indexed(folder, "placement", "case", "replica")
    owners = indexed(folder, "owners", "case", "replica")
    agreement = indexed(folder, "agreement", "case", "control")
    assert list(clients) == ORDER[: len(clients)] and (
        partial or len(clients) == len(ORDER)
    )
    assert list(pairs) == [
        (a, b) for a, b in COMPARISONS if a in clients and b in clients
    ]
    guard = [c for c in clients if c.endswith("r")]
    assert set(owners) == {(c, w) for c in guard for w in "01"}
    assert list(obs) == [(c, w) for c in HISTORY + guard for w in "01"]
    for (c, w), r in obs.items():
        placement(c, r)
        if c in HISTORY:
            continue
        o = owners[c, w]
        assert int(o["offers"]) == int(o["submitted"]) + int(o["suppressed"])
        assert int(o["max_assigned"]) <= int(o["capacity_per_rank"]) == 2488
        assert 0 < int(r["shared_jobs"]) <= int(o["load_jobs"])
        for col, key in [("stored", "submitted"), ("load", "load_pages")]:
            assert int(o[key]) == sum(int(o[f"{col}_pages_r{i}"]) for i in range(4))
        pages = (
            (float(r["shared_h2d_gib_per_gpu"]) + float(r["owner_h2d_gib_total"]))
            * 2**30
            / 3452528
        )
        assert abs(pages - int(o["load_pages"])) < 0.04
    for c, r in clients.items():
        assert r["arm"] == arm(c)
        assert (r["requests"], r["outputs"], r["instrumented"]) == ("217", "3161", "0")
        assert all(
            r[k] == "0"
            for k in ("client_errors", "initial_credit_mismatches", "failed_rank_keys")
        )
        assert r["failed_receives"] == ("0" if c in guard else "")
        assert isclose(float(r["output_tok_s"]), 3161 / float(r["wall_s"]))
        assert isclose(float(r["weighted_ms"]), float(r["post_first_ms"]) / 2944)
        assert 0 < float(r["median_ms"]) <= float(r["p95_ms"])
        assert 0 < float(r["send99_ms"]) <= float(r["ready99_ms"])
        assert 0 < float(r["gpu_busy_pct"]) <= 100
        f0, f1 = int(r["fresh0"]), int(r["fresh1"])
        assert abs(f0 - f1) == int(r["fresh_skew"]) and f0 + f1 == 659200 + int(
            r["extra_fresh"]
        )
        assert isclose(
            float(r["reuse_pct"]), 100 * (1 - int(r["extra_fresh"]) / 2303616)
        )
        if c in guard:
            for k, key in [("deposits", "submitted"), ("loads", "load_pages")]:
                assert int(r[k]) == sum(int(owners[c, w][key]) for w in "01")
    for (a, b), row in pairs.items():
        for k in (
            "output_tok_s",
            "median_ms",
            "weighted_ms",
            "send99_ms",
            "ready99_ms",
        ):
            x, y = float(clients[a][k]), float(clients[b][k])
            assert isclose(float(row[k]), x - y, abs_tol=1e-9)
            if k == "output_tok_s":
                assert isclose(float(row["gain_pct"]), 100 * (x / y - 1), abs_tol=1e-9)
    expected = set()
    for group in (ORDER[:4], ORDER[4:]):
        active = [c for c in group if c in clients]
        for b in active:
            if b.endswith("z"):
                expected.update((a, b) for a in active if a.endswith("r") or a < b)
    assert set(agreement) == expected
    for row in agreement.values():
        assert (
            0
            <= int(row["same_output"])
            <= int(row["same_first"])
            <= int(row["requests"])
            == 217
        )
        assert isclose(float(row["first_pct"]), int(row["same_first"]) * 100 / 217)
        assert isclose(float(row["whole_pct"]), int(row["same_output"]) * 100 / 217)
    return clients, pairs, obs, agreement


def signed(x, d=2):
    return f"{x:+.{d}f}".replace("-", "−")


def table(headers, rows):
    def line(row):
        return "| " + " | ".join(map(str, row)) + " |"

    return "\n".join(
        [
            line(headers),
            line(["---"] + ["---:"] * (len(headers) - 1)),
            *(line(row) for row in rows),
        ]
    )


def rates(rows):
    return f"{mean(float(r['first_pct']) for r in rows):.1f}% of first tokens and {mean(float(r['whole_pct']) for r in rows):.1f}% of full outputs"


def section(clients, pairs, obs, agreement):
    notes = []
    if len(clients) < len(ORDER):
        notes.append(
            f"**Interim results.** {len(clients)} of 10 clients have passed the audit. Use `--partial` during collection. Empty comparisons are pending."
        )
    summary = []
    if pairs:
        for group, label in [
            (COMPARISONS[:2], "Pairs, adaptive − Mooncake"),
            (
                [COMPARISONS[2], COMPARISONS[5]],
                "Triplets, adaptive − Mooncake",
            ),
            (
                [COMPARISONS[3], COMPARISONS[6]],
                "Triplets, adaptive − local",
            ),
            (
                [COMPARISONS[4], COMPARISONS[7]],
                "Triplets, local − Mooncake",
            ),
        ]:
            if not all(p in pairs for p in group):
                continue
            rows = [pairs[p] for p in group]
            wins = sum(float(r["output_tok_s"]) > 0 for r in rows)
            change = mean(float(r["output_tok_s"]) for r in rows)
            strict = sum(
                float(r["output_tok_s"]) > 0
                and all(
                    float(r[k]) <= 0
                    for k in ("median_ms", "weighted_ms", "send99_ms", "ready99_ms")
                )
                for r in rows
            )
            summary.append(
                [
                    label,
                    "57,171",
                    f"{wins}/2",
                    f"{strict}/2",
                    signed(change),
                    *(
                        signed(mean(float(r[k]) for r in rows) / scale, digits)
                        for k, scale, digits in (
                            ("median_ms", 1, 2),
                            ("weighted_ms", 1, 2),
                            ("send99_ms", 1000, 3),
                            ("ready99_ms", 1000, 3),
                        )
                    ),
                ]
            )
    if summary:
        notes.append(
            "Each row averages two within-block differences. Wins count higher output throughput. Wins preserving latency also require both TPOT measures and both TTFT p99s to hold steady or improve."
        )
        notes.append(
            table(
                [
                    "Contrast",
                    "Cold prefill/s",
                    "Wins",
                    "Wins preserving latency",
                    "Δ tok/s",
                    "Δ median ms",
                    "Δ weighted ms",
                    "Δ send p99 s",
                    "Δ ready p99 s",
                ],
                summary,
            )
        )
    if len(clients) == 10:
        changed = sum(int(obs[c, w]["moved"]) for c in ("49r", "50r") for w in "01")
        msg = (
            "Both adaptive runs kept all pools local, so the triplets cannot measure a placement effect."
            if not changed
            else f"The adaptive rule changed {changed} of four replica allocations in the triplets. Variation in workload timing and background migration can dominate two comparisons."
        )
        notes.append(
            msg
            + " Each triplet has one shared Mooncake reference. The evidence is too limited to establish a reliable winner."
        )
    notes.append(
        "![Throughput and latency differences for each comparison](outcomes.svg)"
    )
    if clients:
        rows = []
        for c, r in clients.items():
            move = (
                "—"
                if c.endswith("z")
                else ", ".join("R" + w for w in "01" if obs[c, w]["moved"] == "1")
                or "none"
            )
            rows.append(
                [
                    c,
                    r["arm"],
                    move,
                    "57,171",
                    *(
                        f"{float(r[k]):.2f}"
                        for k in ("output_tok_s", "median_ms", "weighted_ms")
                    ),
                    *(f"{float(r[k]) / 1000:.3f}" for k in ("send99_ms", "ready99_ms")),
                    f"{float(r['gpu_busy_pct']):.1f}%",
                    r["preemptions"],
                ]
            )
        notes.append(
            table(
                [
                    "Run",
                    "Mode",
                    "Moved replica",
                    "Cold prefill/s",
                    "Out tok/s",
                    "Median ms",
                    "Weighted ms",
                    "Send p99 s",
                    "Ready p99 s",
                    "GPU busy",
                    "Preemptions",
                ],
                rows,
            )
        )
    for group, label in [(ORDER[:4], "Pairs"), (ORDER[4:], "Triplets")]:
        repeat = [
            r for (a, b), r in agreement.items() if a in group and a.endswith("z")
        ]
        details = []
        for mode in ("adaptive", "local"):
            matched = [
                agreement[a, b]
                for a, b in pairs
                if a in group and b.endswith("z") and arm(a) == mode
            ]
            if matched:
                details.append(
                    f"{mode.capitalize()} Guard matched Mooncake on {rates(matched)}."
                )
        if details:
            notes.append(
                f"**Output agreement in the {label.lower()}.** "
                + " ".join(details)
                + (f" The Mooncake repeat matched {rates(repeat)}." if repeat else "")
            )
    if len(agreement) > 1:
        notes.append(
            "The agreement checks share prompts and controls and cannot establish numerical equivalence."
        )
    notes.append("## Host waits and transfer cost by placement")
    for w in "01":
        matched = [
            (obs[c, w], obs[l, w])
            for c, l in [("49r", "90r"), ("50r", "91r")]
            if (c, w) in obs and (l, w) in obs
        ]
        if len(matched) == 2:
            diff = []
            changes = {}
            for key, unit in [
                ("service_wait_bins", "wait bins"),
                ("gated_us_page", "µs/page on gated restores"),
                ("fill_ratio_23_over_01", "in the fill ratio"),
            ]:
                if all(x[key] and y[key] for x, y in matched):
                    d = mean(float(x[key]) - float(y[key]) for x, y in matched)
                    changes[key] = d
                    diff.append(f"{signed(d)} {unit}")
            msg = (
                f"**Replica {w}.** Across both triplets the mean differences (adaptive minus local) were "
                + ", ".join(diff)
                + "."
            )
            if not any(int(a["moved"]) for a, _ in matched):
                msg += " Both modes allocated locally here, so differences reflect run variation."
            elif (
                changes["service_wait_bins"] < 0 and changes.get("gated_us_page", 0) > 0
            ):
                msg += " Fewer sampled waits came with slower gated restores. These measures overlap other work, so their net contribution to throughput remains unknown."
            elif changes["service_wait_bins"] >= 0:
                msg += " The runs do not show a reduction in sampled migration waits during service."
            notes.append(msg)
    notes.append(
        "![Placement, migration and transfer diagnostics by replica](tradeoff.svg)"
    )
    return "\n\n".join(notes)


def render(clients, pairs, obs, agreement):
    return (
        section(clients, pairs, obs, agreement),
        plot.outcomes(pairs, COMPARISONS),
        plot.tradeoff(obs, HISTORY + [c for c in ORDER if c.endswith("r")]),
    )


def build(folder, template, partial):
    assert template.count(START) == template.count(END) == 1
    text, outcomes, trade = render(*checks(folder, partial))
    left, right = template.split(START)[0], template.split(END)[1]
    (folder / "README.md").write_text(f"{left}{START}\n{text}\n{END}{right}")
    (folder / "outcomes.svg").write_text(outcomes)
    (folder / "tradeoff.svg").write_text(trade)


def verify(folder, partial=False):
    checked = checks(folder, partial)
    text, outcomes, trade = render(*checked)
    assert (
        text == (folder / "README.md").read_text().split(START)[1].split(END)[0].strip()
    )
    assert outcomes == (folder / "outcomes.svg").read_text()
    assert trade == (folder / "tradeoff.svg").read_text()
    print(
        f"Verified clients={len(checked[0])}, contrasts={len(checked[1])}, replica observations={len(checked[2])}, output comparisons={len(checked[3])} and both figures."
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true")
    verify(HERE, parser.parse_args().partial)
