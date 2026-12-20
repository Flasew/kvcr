# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Verify the released schedule decisions, timing endpoints, four contrasts and chart."""

import argparse
import csv
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, median

from plot import render

HERE = Path(__file__).resolve().parent
START = "<!-- BEGIN RESULTS -->"
END = "<!-- END RESULTS -->"
ORDER = ["74r", "74z", "75z", "75r", "76z", "76r", "77r", "77z"]
GUARD = [c for c in ORDER if c.endswith("r")]
ARCHIVE = [f"H{i:02d}" for i in range(1, 25)]


def read(folder, name):
    with (folder / (name + ".csv")).open() as fp:
        rows = list(csv.DictReader(fp))
    assert all(r["cold_pair_tok_s"] == "57171" for r in rows)
    return rows


def index(folder, name, *keys):
    rows = read(folder, name)
    data = {tuple(r[k] for k in keys) if len(keys) > 1 else r[keys[0]]: r for r in rows}
    assert len(rows) == len(data)
    return data


def eligible(r):
    assert r["multi"] in ("0", "1") and int(r["total"]) > 0
    assert int(r["jobs"]) > 0 and int(r["ranks_checked"]) == 4 * int(r["jobs"])
    assert int(r["pages"]) >= int(r["jobs"])
    short = r["multi"] == "1" and int(r["total"]) <= 2048
    assert r["eligible"] == str(int(short))
    assert r["phase"] == ("short_prefill" if short and r["case"] in GUARD else "sample")
    submit, cleanup, retire = (
        float(r[k])
        for k in (
            "submit_after_prior_us",
            "cleanup_after_retirement_us",
            "retirement_us",
        )
    )
    assert all(isfinite(x) for x in (submit, cleanup, retire))
    assert retire >= 0 and submit <= retire + cleanup + 0.001
    assert r["late"] == str(int(cleanup > 0))
    return short


def exposure(rows):
    return sum(max(0, float(r["cleanup_after_retirement_us"])) for r in rows) / 1000


def summary(rows, n):
    def middle(k):
        return median(float(r[k]) for r in rows) / 1000 if rows else None

    return {
        "replicas": n,
        "batches": len(rows),
        "jobs": sum(int(r["jobs"]) for r in rows),
        "late": sum(int(r["late"]) for r in rows),
        "positive": exposure(rows) / n,
        "submit": middle("submit_after_prior_us"),
        "cleanup": middle("cleanup_after_retirement_us"),
        "retirement": middle("retirement_us"),
    }


def timing(folder, clients):
    history = read(folder, "archive")
    fresh = read(folder, "dispatch")
    replicas = index(folder, "replicas", "case", "replica")
    guard = [c for c in clients if c in GUARD]
    assert list(replicas) == [(c, w) for c in ARCHIVE + guard for w in "01"]
    assert all(r["case"] in ARCHIVE and eligible(r) for r in history)
    assert all(r["case"] in guard for r in fresh)
    assert all((r["case"], r["replica"]) in replicas for r in history + fresh)
    short = [r for r in fresh if eligible(r)]
    for (case, w), s in replicas.items():
        raw = [r for r in history + fresh if (r["case"], r["replica"]) == (case, w)]
        selected = [r for r in raw if r["eligible"] == "1"]
        assert len(selected) == int(s["eligible"]) <= int(s["certified"])
        assert int(s["pages"]) >= int(s["jobs"]) >= int(s["certified"]) > 0
        assert sum(int(r["late"]) for r in selected) == int(s["late"])
        assert isclose(exposure(selected), float(s["overhang_ms"]), abs_tol=1e-9)
        for k in ("jobs", "pages"):
            measured = sum(int(r[k]) for r in raw)
            assert measured <= int(s[k])
            if case in guard:
                assert measured == int(s[k]) and len(raw) == int(s["certified"])
    assert (
        sum(int(s["certified"]) for (c, _), s in replicas.items() if c in ARCHIVE)
        == 1516
    )
    baseline = summary(history, 48)
    assert (
        len(history),
        baseline["jobs"],
        baseline["late"],
        round(baseline["positive"], 3),
    ) == (218, 337, 143, 37.551)
    out = {"R′ archive": baseline}
    for c in guard:
        assert sum(int(replicas[c, w]["pages"]) for w in "01") <= int(
            clients[c]["loads"]
        )
        out[c] = summary([r for r in short if r["case"] == c], 2)
    if guard:
        out["Early dispatch"] = summary(short, 2 * len(guard))
    return out


def checks(folder, partial):
    clients = index(folder, "clients", "case")
    assert list(clients) == ORDER[: len(clients)] and (
        partial or list(clients) == ORDER
    )
    pairs = index(folder, "contrasts", "case")
    assert list(pairs) == GUARD[: len(clients) // 2]
    for c, row in clients.items():
        assert row["arm"] == ("short_prefill" if c in GUARD else "Mooncake")
        assert (row["requests"], row["outputs"], row["instrumented"]) == (
            "217",
            "3161",
            "0",
        )
        assert all(
            row[k] == "0"
            for k in ("client_errors", "failed_rank_keys", "initial_credit_mismatches")
        )
        assert row["failed_receives"] == ("0" if c in GUARD else "")
        assert isclose(float(row["output_tok_s"]), 3161 / float(row["wall_s"]))
        assert isclose(float(row["weighted_ms"]), float(row["post_first_ms"]) / 2944)
        assert isclose(float(row["mean_width"]), 2944 / int(row["decode_rounds"]))
        assert 0 < float(row["median_ms"]) <= float(row["p95_ms"])
        assert 0 < float(row["send99_ms"]) <= float(row["ready99_ms"])
        assert 0 < float(row["gpu_busy_pct"]) <= 100
    for c, row in pairs.items():
        z = row["control"]
        assert z == c[:2] + "z"
        for k in (
            "output_tok_s",
            "median_ms",
            "weighted_ms",
            "send99_ms",
            "ready99_ms",
        ):
            a, b = float(clients[c][k]), float(clients[z][k])
            assert isclose(a - b, float(row[k]), abs_tol=1e-9)
            if k == "output_tok_s":
                assert isclose(100 * (a / b - 1), float(row["gain_pct"]), abs_tol=1e-9)
    agreement = index(folder, "agreement", "case", "control")
    assert set(agreement) == {
        (a, b)
        for a in clients
        for b in clients
        if b.endswith("z") and (a in GUARD or a < b)
    }
    for r in agreement.values():
        assert (
            0
            <= int(r["same_output"])
            <= int(r["same_first"])
            <= int(r["requests"])
            == 217
        )
    return clients, pairs, timing(folder, clients), agreement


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


def signed(value, precision=2):
    return f"{value:+.{precision}f}".replace("-", "−")


def section(clients, pairs, stats, agreement):
    notes = []
    if len(clients) < 8:
        notes.append(
            f"**Interim report.** Audited clients cover {len(clients)} of eight planned runs. Use `--partial` until all four pairs finish."
        )
    if pairs:
        wins = sum(float(r["gain_pct"]) > 0 for r in pairs.values())

        def change(k):
            return mean(float(r[k]) for r in pairs.values())

        notes.append(
            f"**Against Mooncake.** Guard had higher throughput in {wins}/{len(pairs)} completed pairs. The mean difference was {signed(change('output_tok_s'))} output tok/s. Median and weighted TPOT changed by {signed(change('median_ms'))} and {signed(change('weighted_ms'))} ms. Send and ready TTFT p99 changed by {signed(change('send99_ms') / 1000, 3)} and {signed(change('ready99_ms') / 1000, 3)} s."
        )
    if "Early dispatch" in stats:
        a, b = stats["Early dispatch"], stats["R′ archive"]
        if a["batches"]:
            notes.append(
                f"**Against the historical Guard runs.** The late fraction changed by {signed(100 * (a['late'] / a['batches'] - b['late'] / b['batches']), 1)} percentage points and the sum of positive offsets by {signed(a['positive'] - b['positive'])} ms per replica. The median retirement interval changed by {signed(a['retirement'] - b['retirement'])} ms. A longer interval can hide a slow restore."
            )
        else:
            notes.append(
                "No eligible batches have triggered early dispatch in the audited clients."
            )
    notes.append(
        "![Paired client outcomes and historical versus live restore timing](short.svg)"
    )
    if clients:
        notes.append("### Client results in execution order")
        rows = []
        for c, r in clients.items():
            rows.append(
                [
                    c,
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
    for label, rows in [
        (
            "Guard and Mooncake within pairs",
            [agreement[c, r["control"]] for c, r in pairs.items()],
        ),
        ("Mooncake repeats", [r for (a, b), r in agreement.items() if a.endswith("z")]),
    ]:
        if rows:
            first, whole = [
                100 * sum(int(r[k]) for r in rows) / (217 * len(rows))
                for k in ("same_first", "same_output")
            ]
            notes.append(
                f"{label} matched on {first:.1f}% of first tokens and {whole:.1f}% of full outputs."
            )
    notes.append("### Eligible restore batches")
    rows = []
    for name, r in stats.items():
        rows.append(
            [
                name,
                "57,171",
                r["replicas"],
                r["batches"],
                r["jobs"],
                r["late"],
                *(
                    f"{r[k]:.2f}" if r[k] is not None else "—"
                    for k in ("submit", "retirement", "cleanup", "positive")
                ),
            ]
        )
    notes.append(
        table(
            [
                "Run",
                "Cold prefill/s",
                "Replicas",
                "Batches",
                "Jobs",
                "Late",
                "Submit ms",
                "Retire ms",
                "Cleanup ms",
                "Overhang ms/replica",
            ],
            rows,
        )
    )
    return "\n\n".join(notes)


def results(folder, partial):
    clients, pairs, stats, agreement = checks(folder, partial)
    return section(clients, pairs, stats, agreement), render(pairs, stats, GUARD)


def build(folder, template, partial):
    text, figure = results(folder, partial)
    assert template.count(START) == template.count(END) == 1
    left, right = template.split(START)[0], template.split(END)[1]
    (folder / "README.md").write_text(f"{left}{START}\n{text}\n{END}{right}")
    (folder / "short.svg").write_text(figure)


def verify(folder, partial=False):
    text, figure = results(folder, partial)
    assert (
        text == (folder / "README.md").read_text().split(START)[1].split(END)[0].strip()
    )
    assert figure == (folder / "short.svg").read_text()
    print(
        f"Verified reports and chart for clients={len(read(folder, 'clients'))}, pairs={len(read(folder, 'contrasts'))}, historical short batches=218, live certified batches={len(read(folder, 'dispatch'))}."
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true")
    verify(HERE, parser.parse_args().partial)
