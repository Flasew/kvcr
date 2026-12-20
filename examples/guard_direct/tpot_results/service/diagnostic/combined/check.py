# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Verify de-identified controls, order, exact phase, paired inference, text and SVG."""

import argparse
import csv
from collections import defaultdict
from math import atan, isclose, isfinite, pi, sin, sqrt
from pathlib import Path
from statistics import mean, stdev

from plot import draw

HERE = Path(__file__).resolve().parent
START = "<!-- BEGIN RESULTS -->"
END = "<!-- END RESULTS -->"
ORDER = ["80z", "80r", "81r", "81z", "68r", "68z", "69z", "69r"]
ENABLED = [c for c in ORDER if c.endswith("r")]
CONTRASTS = [(c, c[:2] + "z") for c in ENABLED]
METRICS = [
    ("output_tok_s", "Output tok/s", 1),
    ("gain_pct", "Output %", 1),
    ("median_ms", "Median TPOT ms", 1),
    ("weighted_ms", "Weighted TPOT ms", 1),
    ("send99_ms", "Send p99 s", 1000),
    ("ready99_ms", "Ready p99 s", 1000),
]


def arm(c):
    assert c in ORDER
    return "Mooncake" if c.endswith("z") else "Combined"


def read(folder, name):
    with (folder / (name + ".csv")).open() as f:
        rows = list(csv.DictReader(f))
    assert all(r["cold_pair_tok_s"] == "57171" for r in rows)
    return rows


def index(folder, name, *keys):
    rows = read(folder, name)
    result = {
        tuple(r[k] for k in keys) if len(keys) > 1 else r[keys[0]]: r for r in rows
    }
    assert len(rows) == len(result)
    return result


def dispatch(folder, clients):
    batches = index(folder, "dispatch", "case", "replica", "batch")
    jobs = index(folder, "jobs", "case", "replica", "batch", "slot")
    selected = defaultdict(list)
    for (c, w, i, slot), job in jobs.items():
        assert (c, w, i) in batches and job["ranks"] == "4" and int(job["pages"]) > 0
        assert isfinite(float(job["cleanup_us"]))
        selected[c, w, i].append(job)
    guard = [c for c in clients if c.endswith("r")]
    assert {(c, w) for c, w, _ in batches} == {(c, w) for c in guard for w in "01"}
    for key, r in batches.items():
        c, w, i = key
        assert r["multi"] in ("0", "1") and int(r["total"]) > 0
        short = r["multi"] == "1" and int(r["total"]) <= 2048
        assert r["eligible"] == str(int(short))
        assert r["phase"] == ("short_prefill" if short and c in ENABLED else "sample")
        assert int(r["pages"]) >= int(r["jobs"]) > 0 and int(
            r["ranks_checked"]
        ) == 4 * int(r["jobs"])
        lag = float(r["cleanup_after_retirement_us"])
        assert (
            isfinite(lag)
            and r["late"] == str(int(lag > 0))
            and float(r["retirement_us"]) >= 0
        )
        group = selected[key]
        if short:
            assert [int(j["slot"]) for j in group] == list(range(int(r["jobs"])))
            assert all(j["phase"] == r["phase"] for j in group)
            assert sum(int(j["pages"]) for j in group) == int(r["pages"])
            assert max(float(j["cleanup_us"]) for j in group) == lag
        else:
            assert not group
    result = {}
    first = index(folder, "restores", "case", "replica")
    owners = index(folder, "owners", "case", "replica")
    assert set(first) == set(owners) == {(c, w) for c in guard for w in "01"}
    for (c, w), r in first.items():
        local = [row for (a, b, _), row in batches.items() if (a, b) == (c, w)]
        assert r["activated"] == "1" and r["ranks_checked"] == "4"
        assert (
            0 < int(r["width"]) <= 32 and int(r["step"]) > 0 and int(r["pages"]) >= 32
        )
        assert r["peer"] in ("0", "1")
        assert 0 <= float(r["post_forward_tail_ms"]) <= float(r["all_rank_ms"])
        assert (
            sum(int(x["eligible"]) for x in local)
            == int(r["short_eligible"])
            == int(r["advanced"])
        )
        assert 0 <= int(r["natural_fallbacks"]) <= int(r["fallback_pages"])
        o = owners[c, w]
        assert int(o["offers"]) == int(o["suppressed"]) + int(o["submitted"])
        assert 0 <= int(o["max_assigned"]) <= int(o["capacity_per_rank"]) == 2488
        assert (
            sum(int(x["jobs"]) for x in local) + 1 + int(r["natural_fallbacks"])
            == int(r["loads"])
            == int(o["load_jobs"])
        )
        assert sum(int(x["pages"]) for x in local) + int(r["pages"]) + int(
            r["fallback_pages"]
        ) == int(o["load_pages"])
        for col, key in [("stored", "submitted"), ("load", "load_pages")]:
            assert sum(int(o[f"{col}_pages_r{i}"]) for i in range(4)) == int(o[key])
    for c in guard:
        for col, key in [("deposits", "submitted"), ("loads", "load_pages")]:
            assert int(clients[c][col]) == sum(int(owners[c, w][key]) for w in "01")
        all_rows = [r for r in batches.values() if r["case"] == c]
        assert sum(int(r["pages"]) for r in all_rows) <= int(clients[c]["loads"])
        eligible = [r for r in all_rows if r["eligible"] == "1"]
        active = [r for r in jobs.values() if r["case"] == c]
        result[c] = {
            "certified": sum(int(r["jobs"]) for r in all_rows),
            "eligible": len(active),
            "early": sum(r["phase"] == "short_prefill" for r in active),
            "late": sum(float(r["cleanup_us"]) > 0 for r in active),
            "batches": len(eligible),
            "late_batches": sum(int(r["late"]) for r in eligible),
            "overhang": sum(
                max(0, float(r["cleanup_after_retirement_us"])) for r in eligible
            )
            / 2000,
        }
    return result, first


def checks(folder, partial):
    clients = index(folder, "clients", "case")
    pairs = index(folder, "contrasts", "case", "control")
    agreement = index(folder, "agreement", "case", "control")
    assert list(clients) == ORDER[: len(clients)] and (
        partial or list(clients) == ORDER
    )
    assert list(pairs) == [
        (a, b) for a, b in CONTRASTS if a in clients and b in clients
    ]
    decisions = index(folder, "decisions", "case", "replica")
    assert set(decisions) == {(c, w) for c in clients for w in "01"}
    for d in decisions.values():
        assert d["enabled"] == "1" and 0 <= int(d["chain_max"]) <= 3
        assert (
            int(d["finish_holds"])
            == int(d["scheduled"])
            == sum(int(d["within_" + i]) for i in "123")
        )
        assert int(d["deferred_targets"]) == int(d["admitted_on_release"]) + int(
            d["admitted_later"]
        )
    for c, r in clients.items():
        assert r["idle_holds"] == "0" and int(r["hold"]) == sum(
            int(decisions[c, w]["all_holds"]) for w in "01"
        )
        f0, f1 = int(r["fresh0"]), int(r["fresh1"])
        assert abs(f0 - f1) == int(r["fresh_skew"]) and f0 + f1 == 659200 + int(
            r["extra_fresh"]
        )
        assert isclose(
            float(r["reuse_pct"]), 100 * (1 - int(r["extra_fresh"]) / 2303616)
        )
        assert r["arm"] == arm(c)
        assert (r["requests"], r["outputs"], r["instrumented"]) == ("217", "3161", "0")
        assert all(
            r[k] == "0"
            for k in ("client_errors", "initial_credit_mismatches", "failed_rank_keys")
        )
        assert r["failed_receives"] == ("0" if c.endswith("r") else "")
        assert isclose(float(r["output_tok_s"]), 3161 / float(r["wall_s"]))
        assert isclose(float(r["weighted_ms"]), float(r["post_first_ms"]) / 2944)
        assert isclose(float(r["mean_width"]), 2944 / int(r["decode_rounds"]))
        assert 0 < float(r["median_ms"]) <= float(r["p95_ms"])
        assert 0 < float(r["send99_ms"]) <= float(r["ready99_ms"])
        assert 0 < float(r["gpu_busy_pct"]) <= 100
    for (a, b), r in pairs.items():
        for field, _, _ in METRICS:
            x, y = clients[a], clients[b]
            val = (
                100 * (float(x["output_tok_s"]) / float(y["output_tok_s"]) - 1)
                if field == "gain_pct"
                else float(x[field]) - float(y[field])
            )
            assert isclose(val, float(r[field]), abs_tol=1e-9)
    controls = [c for c in clients if c.endswith("z")]
    guards = [c for c in clients if c in ENABLED]
    expected = {(c, z) for c in guards for z in controls}
    assert {(c, z) for c, z in agreement if c in guards} == expected
    repeat = {
        frozenset([a, b]) for i, a in enumerate(controls) for b in controls[i + 1 :]
    }
    assert {frozenset([a, b]) for a, b in agreement if a not in guards} == repeat
    assert len(agreement) == len(expected) + len(repeat)
    for r in agreement.values():
        assert (
            0
            <= int(r["same_output"])
            <= int(r["same_first"])
            <= int(r["requests"])
            == 217
        )
    return clients, pairs, *dispatch(folder, clients), agreement, decisions


def stats(values):
    assert len(values) == 4
    # Check the 97.5th percentile of Student t with 3 degrees of freedom.
    critical = 3.182446305284263
    theta = atan(critical / sqrt(3))
    assert isclose(
        0.5 + (theta / 2 + sin(2 * theta) / 4) / (pi / 2), 0.975, abs_tol=1e-10
    )
    avg = mean(values)
    radius = critical * stdev(values) / 2
    omit = [mean(values[:i] + values[i + 1 :]) for i in range(4)]
    return avg, avg - radius, avg + radius, omit


def table(head, rows):
    def line(row):
        return "| " + " | ".join(map(str, row)) + " |"

    return "\n".join(
        [
            line(head),
            line(["---"] + ["---:"] * (len(head) - 1)),
            *(line(row) for row in rows),
        ]
    )


def signed(x, scale=1):
    return (f"{x:+.3f}" if scale == 1000 else f"{x:+.2f}").replace("-", "−")


def aggregate(pairs, group, field, scale):
    return [float(pairs[p][field]) / scale for p in group]


def section(clients, pairs, dispatches, first, agreement, decisions):
    notes = []
    if len(clients) < len(ORDER):
        notes.append(
            f"**Interim report.** {len(clients)} of eight planned runs have passed the audit. The interval and leave-one-out calculations require all four pairs. Use `--partial` during collection."
        )
    else:
        d = aggregate(pairs, CONTRASTS, "output_tok_s", 1)
        avg, lo, hi, loo = stats(d)
        sign = "includes" if lo <= 0 <= hi else "excludes"
        notes.append(
            f"**Combined Guard versus Mooncake.** Guard had higher throughput in {sum(x > 0 for x in d)} of four pairs. The mean difference was {signed(avg)} output tok/s. The descriptive 95% interval {sign} zero. Removing pairs 80, 81, 68 and 69 in turn gave means of "
            + ", ".join(signed(v) for v in loo)
            + " tok/s."
        )
    notes.append(
        "![Paired throughput, latency and receipt timing on both replicas](combined.svg)"
    )
    if pairs:
        rows = [
            [
                a + " − " + b,
                "57,171",
                *(
                    signed(float(pairs[a, b][k]) / scale, scale)
                    for k, _, scale in METRICS
                ),
            ]
            for a, b in pairs
        ]
        if len(rows) == 4:
            rows.append(
                [
                    "**Mean**",
                    "57,171",
                    *(
                        signed(mean(aggregate(pairs, CONTRASTS, k, scale)), scale)
                        for k, _, scale in METRICS
                    ),
                ]
            )
        notes.append(
            table(
                [
                    "Guard − Mooncake",
                    "Cold prefill/s",
                    "Δ tok/s",
                    "Δ output %",
                    "Δ median ms",
                    "Δ weighted ms",
                    "Δ send p99 s",
                    "Δ ready p99 s",
                ],
                rows,
            )
        )
    if len(pairs) == 4:
        rows = []
        for key, label, scale in METRICS:
            avg, lo, hi, loo = stats(aggregate(pairs, CONTRASTS, key, scale))
            rows.append(
                [
                    label,
                    "57,171",
                    signed(avg, scale),
                    f"{signed(lo, scale)} to {signed(hi, scale)}",
                    f"{signed(min(loo), scale)} to {signed(max(loo), scale)}",
                ]
            )
        notes.append(
            table(
                [
                    "Difference",
                    "Cold prefill/s",
                    "Mean",
                    "Descriptive 95% CI",
                    "Leave-one-out range",
                ],
                rows,
            )
        )
        notes.append(
            "Each interval is the mean of four within-pair differences ± 3.18245 times their sample standard deviation divided by two. This is a two-sided paired Student t interval with three degrees of freedom. The percentage row averages the four pairwise percentage changes. The deployment and workload are shared, execution is sequential and four observations provide little evidence for normality or independence. These intervals describe this sample and make no adjustment for multiple endpoints or earlier tuning."
        )
    if dispatches:
        notes.append("## Which restores changed?")
        total = sum(r["eligible"] for r in dispatches.values())
        late = sum(r["late"] for r in dispatches.values())
        count = sum(r["late_batches"] for r in dispatches.values())
        notes.append(
            f"The owner route fired once in each of {len(first)} audited replica runs. Guard submitted {total} eligible shared jobs before the forward pass. Of these, {late} jobs finished late across {count} batches. Each row below combines two replicas."
        )
        rows = []
        for c, r in dispatches.items():
            rows.append(
                [
                    c,
                    "57,171",
                    r["certified"],
                    r["eligible"],
                    r["early"],
                    r["late"],
                    f"{r['late_batches']} / {r['batches']}",
                    f"{r['overhang']:.3f}",
                ]
            )
        notes.append(
            table(
                [
                    "Run",
                    "Cold prefill/s",
                    "Shared jobs",
                    "Eligible jobs",
                    "Early jobs",
                    "Late eligible jobs",
                    "Late / eligible batches",
                    "Overhang ms/replica",
                ],
                rows,
            )
        )
        notes.append(
            "The [first owner transfer](restores.csv) runs through a forward gate. The tail in the chart runs from the latest rank's forward-ready event through the final cleanup. The shared-reader timing uses the first scheduler entry observing retirement of the admitting step. A job is late if its last rank finishes cleanup after that entry. A batch counts once if any of its jobs is late. Overhang sums the positive batch offsets and divides by two replicas, including a replica with no eligible jobs. These times can overlap other work."
        )
    if clients:
        notes.append("## Client measurements in execution order")
        rows = [
            [
                c,
                arm(c),
                "57,171",
                *(
                    f"{float(r[k]):.2f}"
                    for k in ("output_tok_s", "median_ms", "weighted_ms")
                ),
                *(f"{float(r[k]) / 1000:.3f}" for k in ("send99_ms", "ready99_ms")),
                r["decode_rounds"],
                f"{float(r['gpu_busy_pct']):.1f}%",
                r["preemptions"],
            ]
            for c, r in clients.items()
        ]
        notes.append(
            table(
                [
                    "Run",
                    "Stack",
                    "Cold prefill/s",
                    "Output tok/s",
                    "Median TPOT ms",
                    "Weighted ms",
                    "Send p99 s",
                    "Ready p99 s",
                    "Decode rounds",
                    "GPU busy",
                    "Preemptions",
                ],
                rows,
            )
        )
        total = sum(int(r["deferred_targets"]) for r in decisions.values())
        later = sum(int(r["admitted_later"]) for r in decisions.values())
        notes.append(
            f"All clients completed 217 requests with zero initial credit mismatches, failed rank keys or client errors. Of {total} deferred targets across both stacks, {total - later} entered on release and {later} entered later."
        )
    for label, rows in [
        ("Within each pair, Guard and Mooncake", [agreement[p] for p in pairs]),
        ("Mooncake repeats", [r for (a, b), r in agreement.items() if a.endswith("z")]),
    ]:
        if rows:
            first_pct, whole_pct = [
                100 * sum(int(r[k]) for r in rows) / (217 * len(rows))
                for k in ("same_first", "same_output")
            ]
            notes.append(
                f"{label} agreed on {first_pct:.1f}% of first tokens and {whole_pct:.1f}% of full outputs."
            )
    return "\n\n".join(notes)


def results(folder, partial):
    data = checks(folder, partial)
    return section(*data), draw(data[1], data[2], data[3], CONTRASTS)


def build(folder, template, partial):
    text, svg = results(folder, partial)
    assert template.count(START) == template.count(END) == 1
    left, right = template.split(START)[0], template.split(END)[1]
    (folder / "README.md").write_text(f"{left}{START}\n{text}\n{END}{right}")
    (folder / "combined.svg").write_text(svg)


def verify(folder, partial=False):
    text, svg = results(folder, partial)
    assert (
        text == (folder / "README.md").read_text().split(START)[1].split(END)[0].strip()
    )
    assert svg == (folder / "combined.svg").read_text()
    print(
        f"Verified {len(read(folder, 'clients'))} clients, {len(read(folder, 'contrasts'))} contrasts, {len(read(folder, 'jobs'))} eligible jobs, tables and figure."
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true")
    verify(HERE, parser.parse_args().partial)
