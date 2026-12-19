# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Plot the original and reversed comparisons of the same Guard build."""

import csv
import math
from pathlib import Path
from statistics import mean

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
INK = "#102c40"
MUTE = "#4e6675"
GRID = "#dfe6ea"
SERIES = [
    ("joint_queue", "Original", "np", "#366695"),
    ("retest", "Reversed", "56", "#b55123"),
]
LABELS = [
    ("count_ms", "Number of rounds"),
    ("duration_ms", "Time per round"),
    ("mixed_ms", "Mixed rounds"),
    ("edges_ms", "Before and after rounds"),
    ("finish_skew_ms", "Half the finish gap"),
    ("total_ms", "Total client time"),
]


def read(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def parts(folder, lane):
    times = read(HERE / folder / "timing.csv")
    rates = {r["case"]: r for r in read(HERE / folder / "endpoints.csv")}
    rows = []
    for t in times:
        if lane and not t["case"].startswith(lane):
            continue
        assert int(t["cold_pair_tok_s"]) == 57171
        a, z = rates[t["case"]], rates[t["vs"]]
        r = {k: float(t[k]) for k, label in LABELS[:-1]}
        total = 1000 * (float(a["wall_s"]) - float(z["wall_s"]))
        assert math.isclose(sum(r.values()), total, abs_tol=1e-5)
        r["total_ms"] = total
        rows.append(r)
    assert len(rows) == (6 if lane else 12)
    return [mean(r[k] for r in rows) for k, label in LABELS]


def render(pdf=None, preview=None):
    mpl.rcParams.update(
        {
            "svg.fonttype": "none",
            "svg.hashsalt": "glm53-wall",
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
        }
    )
    fig = plt.figure(figsize=(12.8, 9.5))

    def label(x, y, s, size=10.3, c=INK, bold=False, **kw):
        fig.text(
            x, y, s, fontsize=size, color=c, weight="bold" if bold else "normal", **kw
        )

    label(
        0.05,
        0.946,
        "GLM-5.3   /   AGGREGATED SERVING     •     2 × TP4 GB200",
        10,
        MUTE,
        True,
    )
    label(
        0.95,
        0.946,
        "57,171 FRESH PROMPT POSITIONS/S PER PAIR",
        10,
        MUTE,
        True,
        ha="right",
    )
    label(0.05, 0.887, "Where did the time go in the repeat?", 23, bold=True)
    label(
        0.05,
        0.845,
        "Identical Guard settings on the same hosts. Bars show the mean client time difference from the paired Mooncake run.",
        10.6,
        MUTE,
    )
    for i, (_, title, _, color) in enumerate(SERIES):
        x = 0.05 + i * 0.205
        fig.add_artist(
            Line2D(
                [x, x + 0.024], [0.801] * 2, color=color, lw=6, solid_capstyle="butt"
            )
        )
        label(x + 0.032, 0.795, title + " order", 10.4, color, True)
    label(
        0.95,
        0.795,
        "Milliseconds    /    Guard faster  ←  0  →  Mooncake faster",
        10,
        MUTE,
        ha="right",
    )
    data = [
        [
            parts(folder, "" if i == 0 else lanes[i - 1])
            for folder, _, lanes, _ in SERIES
        ]
        for i in range(3)
    ]
    limit = max(abs(v) for pair in data for s in pair for v in s)
    lim = math.ceil(limit * 1.47 / 25) * 25
    step = 25 * max(1, math.ceil(lim / 50))
    y = [0, 1, 2.35, 3.35, 4.35, 5.7]
    top, bot = 0.699, 0.204
    for i, title in enumerate(
        ("All 12 pairs", "First deployment   ·   6", "Second deployment   ·   6")
    ):
        a = fig.add_axes([0.264 + 0.24 * i, bot, 0.202, top - bot])
        a.set_xlim(-lim, lim)
        a.set_ylim(6.28, -0.58)
        a.set_title(title, weight="bold", fontsize=11, color=INK, pad=13)
        a.tick_params(colors=MUTE, labelsize=8.8, length=0, pad=5)
        a.set_yticks([])
        a.set_xticks([-step, 0, step])
        for s in a.spines.values():
            s.set_visible(False)
        a.axvspan(-lim, 0, color="#f2f7f9")
        a.axvline(0, color="#68818d", lw=0.9)
        for h in (1.67, 5.02):
            a.axhline(h, color=GRID, lw=1)
        for j, vals in enumerate(data[i]):
            c = SERIES[j][3]
            ys = [pos + (2 * j - 1) * 0.185 for pos in y]
            a.barh(ys, vals, color=c, height=0.28)
            for pos, v in zip(ys, vals):
                a.text(
                    v + math.copysign(lim * 0.04, v),
                    pos,
                    f"{v:+.0f}" if abs(v) >= 1 else f"{v:+.1f}",
                    ha="left" if v >= 0 else "right",
                    va="center",
                    fontsize=9,
                    color=c,
                    weight="bold",
                )
    for j, (_, title) in enumerate(LABELS):
        cy = top - (top - bot) * (y[j] + 0.58) / 6.86
        label(0.05, cy, title, 11, bold=True, va="center")
        if j in (0, 1):
            label(0.05, cy - 0.022, "One position per sequence", 9, MUTE, va="center")
    label(
        0.05,
        0.118,
        "The first five rows add to the total before rounding.",
        11,
        bold=True,
    )
    label(
        0.05,
        0.081,
        "For one-position rounds, count and time per round split the change in their product. Mixed rounds include multi-position work.",
        10,
        MUTE,
    )
    label(
        0.05,
        0.05,
        "We average the two replicas and add half the gap between their final responses to recover the time of the last response.",
        10,
        MUTE,
    )
    if pdf is not None:
        pdf.savefig(fig)
    if preview is not None:
        fig.savefig(preview, dpi=110)
    p = HERE / "time.svg"
    fig.savefig(p, metadata={"Date": None})
    p.write_text("\n".join(line.rstrip() for line in p.read_text().splitlines()) + "\n")
    plt.close(fig)


if __name__ == "__main__":
    render()
