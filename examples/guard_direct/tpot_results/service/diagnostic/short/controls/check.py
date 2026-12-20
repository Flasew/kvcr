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
CAMPAIGNS = [
    ["74r", "74z", "75z", "75r", "76z", "76r", "77r", "77z"],
    ["78r", "78z", "94r", "95r", "79z", "79r"],
]
ORDER = CAMPAIGNS[0] + CAMPAIGNS[1]
ENABLED = [str(i) + "r" for i in range(74, 80)]
EARLY = [(c, c[:2] + "z") for c in ENABLED]
SAME = [("78r", "94r"), ("79r", "95r")]
OFF = [("94r", "78z"), ("95r", "79z")]
TRIPLES = [p for block in zip(EARLY[-2:], SAME, OFF, strict=True) for p in block]
CONTRASTS = EARLY[:4] + TRIPLES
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
    return "Mooncake" if c.endswith("z") else "Early" if c in ENABLED else "Disabled"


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
    for c in guard:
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
    return result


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
    for c, r in clients.items():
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
    expected = set()
    for campaign in CAMPAIGNS:
        active = [c for c in campaign if c in clients]
        expected.update(
            (a, b)
            for a in active
            for b in active
            if b.endswith("z") and (a.endswith("r") or a < b)
        )
    assert set(agreement) == expected
    for r in agreement.values():
        assert (
            0
            <= int(r["same_output"])
            <= int(r["same_first"])
            <= int(r["requests"])
            == 217
        )
    return clients, pairs, dispatch(folder, clients), agreement


def stats(values):
    assert len(values) == 6
    # Student t, 5 df. Validate its 97.5th percentile by integrating cos(theta)^4.
    critical = 2.570581835636305
    t = atan(critical / sqrt(5))
    assert isclose(
        0.5 + (3 * t / 8 + sin(2 * t) / 4 + sin(4 * t) / 32) / (3 * pi / 8),
        0.975,
        abs_tol=1e-12,
    )
    avg = mean(values)
    radius = critical * stdev(values) / sqrt(6)
    omit = [mean(values[:i] + values[i + 1 :]) for i in range(6)]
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


def section(clients, pairs, dispatches, agreement):
    notes = []
    if len(clients) < len(ORDER):
        notes.append(
            f"**Interim report.** {len(clients)} of 14 runs have passed the audit. Use `--partial` during collection. The six-pair estimate requires both complete triplets."
        )
    if all(p in pairs for p in SAME):
        direct = aggregate(pairs, SAME, "output_tok_s", 1)
        notes.append(
            f"**Effect of enabling early dispatch.** The two same-build throughput differences were {signed(direct[0])} and {signed(direct[1])} tok/s, averaging {signed(mean(direct))} tok/s. Two blocks give limited evidence about repeatability."
        )
    notes.append(
        "![All paired effects in planned order, including the same-build comparisons](controls.svg)"
    )
    for label, group in [
        ("Original four pairs", EARLY[:4]),
        ("Two control triplets", TRIPLES),
    ]:
        active = [p for p in group if p in pairs]
        if not active:
            continue
        notes.append("### " + label)
        rows = []
        for a, b in active:
            rows.append(
                [
                    a + " − " + b,
                    arm(a) + " − " + arm(b),
                    "57,171",
                    *(
                        signed(float(pairs[a, b][field]) / scale, scale)
                        for field, _, scale in METRICS
                    ),
                ]
            )
        for comparison in [EARLY[:4]] if group == EARLY[:4] else [EARLY[4:], SAME, OFF]:
            if not all(p in pairs for p in comparison):
                continue
            a, b = comparison[0]
            out = aggregate(pairs, comparison, "output_tok_s", 1)
            rows.append(
                [
                    f"**Mean** ({sum(x > 0 for x in out)}/{len(out)} faster)",
                    arm(a) + " − " + arm(b),
                    "57,171",
                    *(
                        signed(mean(aggregate(pairs, comparison, field, scale)), scale)
                        for field, _, scale in METRICS
                    ),
                ]
            )
        notes.append(
            table(
                [
                    "Runs",
                    "Comparison",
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
    if len(clients) == len(ORDER):
        notes.append("### Supplementary six-pair estimate")
        rows = []
        for field, label, scale in METRICS:
            v = aggregate(pairs, EARLY, field, scale)
            avg, low, high, loo = stats(v)
            rows.append(
                [
                    label,
                    "57,171",
                    signed(avg, scale),
                    f"{signed(low, scale)} to {signed(high, scale)}",
                    f"{signed(min(loo), scale)} to {signed(max(loo), scale)}",
                ]
            )
        notes.append(
            table(
                [
                    "Early minus Mooncake",
                    "Cold prefill/s",
                    "Mean",
                    "Descriptive 95% CI",
                    "Leave-one-out means",
                ],
                rows,
            )
        )
        avg, low, high, loo = stats(aggregate(pairs, EARLY, "output_tok_s", 1))
        sign = "includes zero" if low <= 0 <= high else "excludes zero"
        notes.append(
            f"Throughput was higher in {sum(float(pairs[p]['output_tok_s']) > 0 for p in EARLY)} of six pairs. The throughput interval {sign}. Omitting one pair at a time in order 74 through 79 gave "
            + ", ".join(signed(x) for x in loo)
            + " tok/s."
        )
        notes.append(
            "Each of the six early Guard versus Mooncake differences contributes once. The disabled controls are excluded from this calculation to keep one Mooncake reference per block. The percentage row averages within-pair percentage changes. Each two-sided paired Student t interval is the mean difference ± 2.57058 times the sample standard deviation of the differences divided by √6, with five degrees of freedom. The pairs share a deployment and workload, and run conditions can drift. Independence and normality are uncertain. Treat these intervals as descriptive. They do not account for selecting this change after earlier experiments or for multiple endpoints."
        )
    if dispatches:
        notes.append("### Did eligible jobs actually move earlier?")
        rows = []
        for c, r in dispatches.items():
            rows.append(
                [
                    c,
                    arm(c),
                    "57,171",
                    r["certified"],
                    r["eligible"],
                    r["early"],
                    r["late"],
                    f"{r['late_batches']} / {r['batches']}",
                    f"{r['overhang']:.2f}",
                ]
            )
        notes.append(
            table(
                [
                    "Run",
                    "Mode",
                    "Cold prefill/s",
                    "Certified jobs",
                    "Eligible jobs",
                    "Early jobs",
                    "Late eligible jobs",
                    "Late / eligible batches",
                    "Overhang ms/replica",
                ],
                rows,
            )
        )
    if clients:
        notes.append("### Client measurements in execution order")
        rows = []
        for c, r in clients.items():
            rows.append(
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
            )
        notes.append(
            table(
                [
                    "Run",
                    "Mode",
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
    if len(clients) >= 8:
        notes.append("### Output agreement against the matched Mooncake runs")
    for name, group in [
        ("Original pairs", EARLY[:4]),
        ("Early in triplets", EARLY[4:]),
        ("Disabled in triplets", OFF),
        ("Mooncake repeats in triplets", [("78z", "79z")]),
    ]:
        matched = [agreement[p] for p in group if p in agreement]
        if len(matched) == len(group):
            first, whole = [
                100 * sum(int(r[k]) for r in matched) / (217 * len(matched))
                for k in ("same_first", "same_output")
            ]
            notes.append(
                f"**{name}.** First tokens agreed on {first:.1f}% of requests and full outputs on {whole:.1f}%."
            )
    return "\n\n".join(notes)


def results(folder, partial):
    data = checks(folder, partial)
    return section(*data), draw(data[1], CONTRASTS, arm)


def build(folder, template, partial):
    text, svg = results(folder, partial)
    assert template.count(START) == template.count(END) == 1
    left, right = template.split(START)[0], template.split(END)[1]
    (folder / "README.md").write_text(f"{left}{START}\n{text}\n{END}{right}")
    (folder / "controls.svg").write_text(svg)


def verify(folder, partial=False):
    text, svg = results(folder, partial)
    assert (
        text == (folder / "README.md").read_text().split(START)[1].split(END)[0].strip()
    )
    assert svg == (folder / "controls.svg").read_text()
    print(
        f"Verified {len(read(folder, 'clients'))} clients, {len(read(folder, 'contrasts'))} contrasts, {len(read(folder, 'jobs'))} eligible jobs, tables and figure."
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true")
    verify(HERE, parser.parse_args().partial)
