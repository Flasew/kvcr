# SPDX-License-Identifier: Apache-2.0
"""Audit the exported paired summaries and local CPU measurements."""

from __future__ import annotations
from collections import Counter
from statistics import median
from pathlib import Path
from hashlib import sha256
import csv
import json

HERE = Path(__file__).resolve().parent
GROUPS = [
    "all",
    "restore",
    "prefill_adjacent",
    "separated",
    "no_visible_io",
    "empty_both",
]
SERIES = ["joint_queue", "retest"]


def read(file):
    with (HERE / file).open() as f:
        rows = list(csv.DictReader(f))
    assert rows and all(r["cold_pair_tok_s"] == "57171" for r in rows)
    return rows


def select(records, mode, group):
    return [
        r
        for r in records
        if r["mode"] == mode and r["subset"] == group and r["study"] in SERIES
    ]


def analysis():
    records = read("paired.csv")
    assert len(records) == len({(r["case"], r["mode"], r["subset"]) for r in records})
    expected = {
        (study, r["case"], r["reference"])
        for study in SERIES
        for r in read("../../" + study + "/contrasts.csv")
    }
    assert len(expected) == 24
    for mode in ["primary", "strict", "strict_no_fallback"]:
        assert {
            (r["study"], r["case"], r["reference"])
            for r in select(records, mode, "all")
        } == expected
        for study, case, ref in expected:
            count = Counter()
            for r in records:
                if (r["study"], r["case"], r["reference"], r["mode"]) != (
                    study,
                    case,
                    ref,
                    mode,
                ):
                    continue
                assert int(r["tokens"]) >= int(r["count"]) > 0
                assert float(r["abs_context"]) <= (4096 if mode == "primary" else 2048)
                if mode != "primary":
                    assert float(r["abs_pages"]) <= 128
                count[r["subset"]] = int(r["count"])
            assert (
                count["separated"] + count["restore"] + count["prefill_adjacent"]
                == count["all"]
            )
            assert count["empty_both"] <= count["no_visible_io"] <= count["separated"]
    return records


def cpu(filename):
    rows = read(filename)
    m = {(r["mode"], int(r["round"])): r for r in rows}
    n = 16 if filename == "fixed.csv" else 12
    assert len(m) == len(rows) == 2 * n
    a, b = ([m[arm, i] for i in range(n)] for arm in ("bounded", "shared"))
    for r in rows:
        if n == 12:
            assert (
                int(r["polls"]) <= int(r["steps"]) == 64
                and float(r["interval_ms"]) == 10.0
            )
        else:
            assert int(r["steps"]) == 3000
    diff = [
        float(x["mean_cpu_us"]) - float(y["mean_cpu_us"])
        for x, y in zip(a, b, strict=True)
    ]
    print(
        filename,
        n,
        round(median(diff), 3),
        sum(d > 0 for d in diff),
        [sum(int(r.get("polls", r["steps"])) for r in v) for v in (a, b)],
    )


def check():
    for name, value in json.loads((HERE / "identity.json").read_bytes()).items():
        assert (
            sha256((HERE / (name + ".patch")).read_bytes()).hexdigest()
            == value["patch"]
        )
    data = analysis()
    for mode in ["primary", "strict", "strict_no_fallback"]:
        for group in GROUPS:
            r = select(data, mode, group)
            x = [float(p["median_us"]) for p in r]
            print(
                mode,
                group,
                len(r),
                sum(int(p["count"]) for p in r),
                sum(d > 0 for d in x),
                round(median(x), 2),
            )
    for f in ["fixed.csv", "bench-6.csv", "bench-9.csv"]:
        cpu(f)


def render(pdf=None, preview=None):
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt

    mpl.rcParams.update(
        {
            "svg.fonttype": "none",
            "svg.hashsalt": "glm53-matched",
            "pdf.fonttype": 42,
            "font.family": "DejaVu Sans",
        }
    )
    data = analysis()
    ink, mute = "#102c40", "#4e6675"
    fig = plt.figure(figsize=(12.8, 7.2))

    def label(x, y, t, size=11, color=ink, bold=False):
        fig.text(
            x,
            y,
            t,
            fontsize=size,
            color=color,
            va="center",
            fontweight="bold" if bold else "normal",
        )

    label(0.05, 0.92, "Does Guard still trail between restores?", 20, ink, True)
    label(
        0.05,
        0.854,
        "GLM-5.3   /   Two TP4 replicas   /   Cold prefill 57,171 fresh positions/s   /   Each point is the median for one pair of replays",
        10.6,
        mute,
    )
    ax = fig.add_axes([0.282, 0.287, 0.515, 0.45])
    ax.axvline(0, color=ink, lw=1)
    ax.set(xlim=(-1.125, 1.125), ylim=(-0.56, 4.56), yticks=[])
    ax.grid(axis="x", color="#dce6ec", lw=0.8)
    ax.tick_params(length=0, pad=6, labelcolor=mute, labelsize=10)
    ax.set_xlabel(
        "Guard minus Mooncake per matched decode interval (ms)", color=mute, labelpad=8
    )
    for sp in ax.spines.values():
        sp.set_visible(False)
    for i, (name, mode, g) in enumerate(
        [
            ("Near a restore", "primary", "restore"),
            ("Next to a prefill only", "primary", "prefill_adjacent"),
            ("Away from both", "primary", "separated"),
            ("No observed transfer", "strict", "no_visible_io"),
            ("Also empty queues", "strict", "empty_both"),
        ]
    ):
        y = 4 - i
        h = 0.287 + 0.45 * (y + 0.56) / 5.12
        r = select(data, mode, g)
        vals = [float(p["median_us"]) / 1000 for p in r]
        assert min(vals) > -1.125 and max(vals) < 1.125
        label(0.05, h + 0.013, name, 11, ink, True)
        label(
            0.05,
            h - 0.016,
            f"{sum(int(p['count']) for p in r):,} intervals in {len(r)} pairs",
            9.5,
            mute,
        )
        if i == 3:
            ax.axhline(1.5, color="#a8b8c2", ls="--", lw=0.8)
        for j, p in enumerate(r):
            color = ["#1b5780", "#087b70"][SERIES.index(p["study"])]
            ax.scatter(
                vals[j],
                y + 0.12 * (1 if p["study"] == SERIES[0] else -1),
                s=26,
                color=color,
                alpha=0.68,
                edgecolors="white",
                lw=0.4,
                zorder=3,
            )
        ax.scatter(
            [median(vals)],
            y,
            s=62,
            marker="D",
            color=ink,
            edgecolors="white",
            lw=0.6,
            zorder=4,
        )
        label(0.832, h + 0.013, f"{median(vals):+.3f} ms", 11, ink, True)
        label(
            0.832,
            h - 0.016,
            f"{sum(t > 0 for t in vals)}/{len(vals)} slower",
            9.5,
            mute,
        )
    label(0.05, 0.147, "●  Original", 10, "#1b5780", True)
    label(0.18, 0.147, "●  Reversed", 10, "#087b70", True)
    label(0.32, 0.147, "◆  Median across pairs", 10, ink, True)
    label(
        0.05,
        0.093,
        "The last two rows use tighter matching and exclude pending KV work and recorded Guard transfers. Mooncake lacks equivalent transfer logs.",
        9.8,
        mute,
    )
    label(
        0.05,
        0.05,
        "Intervals measure progress between scheduler observations. Scheduling can overlap GPU work, so these differences do not identify a particular kernel.",
        9.8,
        mute,
    )
    if pdf is not None:
        pdf.savefig(fig)
    if preview:
        fig.savefig(preview, dpi=90)
    path = HERE / "matched.svg"
    fig.savefig(path, metadata={"Date": None})
    path.write_text("\n".join(r.rstrip() for r in path.read_text().splitlines()) + "\n")
    plt.close(fig)


if __name__ == "__main__":
    import sys

    if not __debug__:
        raise SystemExit("Assertions required")
    check()
    if "--plot" in sys.argv:
        render()
