# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Paired charts of live GLM-5.3 serving. Requires matplotlib and the CSV ledgers."""

import argparse
import csv
from pathlib import Path
from statistics import mean

from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parent
INK = "#182f48"
DIM = "#425a6d"
GRID = "#d9e3e8"
GREEN = "#067865"
BLUE = "#1e6195"
PURPLE = "#6840a4"
ORANGE = "#ad4f19"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "text.color": INK,
        "axes.labelcolor": DIM,
        "xtick.color": DIM,
        "ytick.color": INK,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "glm53-guard",
        "font.size": 10,
        "axes.linewidth": 0,
    }
)
SPEC = [
    ("immediate", "qu", "qz", "Original timing · prior", DIM),
    ("paced", "tu", "tz", "5 ms timer · prior", DIM),
    ("tpot", "gg", "gz", "Original timing", BLUE),
    ("tpot", "gu", "gz", "Earlier dispatch", BLUE),
    ("finish", "ug", "uz", "Partner rule · original", PURPLE),
    ("finish", "uu", "uz", "Partner rule · input gate", PURPLE),
    ("finish", "sg", "sz", "Finish rule · original", GREEN),
    ("finish", "su", "sz", "Finish rule · input gate", GREEN),
    ("confirm", "zg", "zz", "Fresh repeat · input gate", ORANGE),
    ("confirm", "zu", "zz", "Gate + progress port", ORANGE),
    ("nap", "ng", "nz", "NIXL · busy poll", BLUE),
    ("nap", "nu", "nz", "NIXL · event wait", GREEN),
]


def read(name, kind):
    with (ROOT / f"glm53-{name}-{kind}.csv").open() as f:
        return list(csv.DictReader(f))


def design(rows):
    entries = []
    for study, left, right, label, color in rows:
        a = read(study, "runs")
        values = {r["case"]: r for r in a}

        def arm(c, study=study):
            return "n" + c[-1] if study == "nap" else c[::2]

        idx = [(k, k[0:2] + right[1]) for k in values if arm(k) == left]
        assert all(arm(v) == right and v in values for k, v in idx)
        effects = {
            r["metric"]: r
            for r in read(study, "contrasts")
            if r["left"] == left and r["right"] == right
        }
        assert len(idx) == int(effects["median_ms"]["blocks"])
        terms = [r for r in read(study, "timing") if (r["left"], r["right"]) in idx]
        assert len(terms) == len(idx)
        entries.append(
            (label, color, [(values[k], values[v]) for k, v in idx], effects, terms)
        )
    return entries


def page(title, sub, n):
    f = plt.figure(figsize=(12.15, max(5.6, 3.25 + 0.60 * n)), facecolor="white")
    f.text(
        0.043,
        0.932,
        "AGGREGATE SERVING     /     GLM-5.3 NVFP4     /     2 × TP4 GB200",
        size=9,
        weight="bold",
        color=GREEN,
    )
    f.text(
        0.96,
        0.932,
        "Cold prefill reference    57,171 prompt tokens/s",
        size=9,
        ha="right",
        color=DIM,
    )
    f.text(0.043, 0.852, title, size=21, weight="bold")
    f.text(0.043, 0.799, sub, color=DIM, size=10)
    return f


def clean(ax, n, labels):
    ax.set_ylim(n - 0.4, -0.6)
    ax.set_yticks(range(n), labels)
    ax.tick_params(length=0, pad=7)
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.grid(axis="x", color=GRID, linewidth=0.65)
    ax.set_axisbelow(True)
    ax.axvline(0, color=INK, lw=1, alpha=0.68, zorder=1)
    for i in range(1, n):
        ax.axhline(i - 0.5, color="#edf1f4", lw=0.7, zorder=0)


def forest(items, title, sub, cols, legend):
    n = len(items)
    f = page(title, sub, n)
    for j, (metric, header, scale) in enumerate(cols):
        ax = f.add_axes([0.252 + j * 0.368, 0.229, 0.288, 0.47])
        clean(ax, n, [r[0] if j == 0 else "" for r in items])
        ax.set_title(header, fontsize=11, loc="left", weight="bold", pad=11)
        for i, (_, color, pairs, effects, _) in enumerate(items):
            deltas = [scale * (float(a[metric]) - float(b[metric])) for a, b in pairs]
            avg, lo, hi = [
                float(effects[metric][k]) * scale for k in ("delta", "lo", "hi")
            ]
            ax.scatter(
                deltas,
                [i + 0.155] * len(pairs),
                s=16,
                marker="o",
                facecolors="white",
                edgecolors=color,
                lw=0.9,
                zorder=3,
            )
            ax.plot(
                [lo, hi], [i - 0.09] * 2, color=color, lw=2.1, solid_capstyle="round"
            )
            ax.scatter([avg], [i - 0.09], color=color, marker="D", s=31, zorder=4)
            ax.text(
                1.022,
                i,
                f"{avg:+.2f}" if abs(avg) >= 0.005 else "≈0",
                ha="left",
                va="center",
                color=color,
                transform=ax.get_yaxis_transform(),
                weight="bold",
                fontsize=9,
            )
        ax.margins(x=0.09)
    f.legend(
        handles=[
            Line2D(
                [0],
                [0],
                color=DIM,
                lw=2,
                marker="D",
                markersize=5,
                label="Mean and 95% paired bootstrap interval",
            ),
            Line2D(
                [0],
                [0],
                marker="o",
                markerfacecolor="white",
                markeredgecolor=DIM,
                color="none",
                markersize=5,
                label="One matched block",
            ),
        ],
        frameon=False,
        ncol=2,
        bbox_to_anchor=(0.037, 0.14),
        loc="upper left",
        fontsize=9,
    )
    f.text(0.043, 0.045, legend, fontsize=9, color=DIM)
    return f


def components(items):
    n = len(items)
    f = page(
        "Where the median TPOT gap accumulated",
        "Difference from matched Mooncake in milliseconds per output token. "
        "Each row sums to the measured gap.",
        n,
    )
    ax = f.add_axes([0.251, 0.246, 0.652, 0.462])
    clean(ax, n, [r[0] for r in items])
    colors = [BLUE, GREEN, ORANGE, "#8b92a1"]
    fields = ("pure", "small", "large", "other")
    for i, (_, color, _, effects, terms) in enumerate(items):
        avg = float(effects["median_ms"]["delta"])
        pos = neg = 0.0
        for k, h in zip(fields, colors):
            value = mean(
                float(r[k]) if k != "other" else float(r["gap"]) + float(r["edge"])
                for r in terms
            )
            ax.barh(
                i,
                value,
                left=pos if value >= 0 else neg,
                height=0.49,
                color=h,
                alpha=1 if value >= 0 else 0.65,
                hatch=None if value >= 0 else "///",
                edgecolor="white",
                linewidth=0.7,
            )
            if value >= 0:
                pos += value
            else:
                neg += value
        assert abs(pos + neg - avg) < 1e-5
        ax.plot([avg, avg], [i - 0.31, i + 0.31], lw=1.6, color=INK, zorder=5)
        ax.text(
            1.018,
            i,
            f"{avg:+.2f}",
            transform=ax.get_yaxis_transform(),
            color=color,
            va="center",
            weight="bold",
            fontsize=9,
        )
    labels = [
        "One position per request",
        "Mixed, <4,096 prefill positions",
        "Mixed, ≥4,096",
        "Gaps and client residual",
    ]
    f.legend(
        handles=[
            Line2D([0], [0], color=c, lw=6, label=label)
            for c, label in zip(colors, labels)
        ],
        loc="upper left",
        bbox_to_anchor=(0.037, 0.153),
        frameon=False,
        ncol=4,
        fontsize=9,
    )
    f.text(
        0.043,
        0.058,
        "Signed Shapley contributions from matched request timelines. Hatching "
        "marks subtraction. The black tick is the net effect.",
        fontsize=9,
        color=DIM,
    )
    f.text(
        0.043,
        0.026,
        "These are observed timing components. They do not predict what would "
        "happen if an interruption were removed.",
        fontsize=9,
        color=DIM,
    )
    return f


def host_cost():
    f = page(
        "CPU demand and wall time on the two deployments",
        "Each row on the right is one three-way block. Positive values "
        "mean Guard took longer than the matched Mooncake replay.",
        6,
    )
    cpu = read("nap", "cpu")
    runs = {r["case"]: float(r["wall_s"]) for r in read("nap", "runs")}
    waits = {r["case"]: int(r["migration_samples"]) for r in read("nap", "checks")}
    stacks = [
        ("g", "Busy poll", BLUE),
        ("u", "Event wait", GREEN),
        ("z", "Mooncake", DIM),
    ]
    ax = f.add_axes([0.154, 0.245, 0.277, 0.435])
    clean(ax, 6, [label for _, label, _ in stacks] * 2)
    ax.set_title(
        "Mean CPU cores per TP4 worker", loc="left", pad=12, fontsize=11, weight="bold"
    )
    for i, (code, label, color) in enumerate(stacks):
        group = [r for r in cpu if r["case"].endswith(code)]
        for offset, key in [(0, "pre_other"), (3, "active_cores")]:
            v = mean(float(r[key]) for r in group if r[key])
            ax.barh(i + offset, v, color=color, height=0.46)
            ax.text(v + 0.25, i + offset, f"{v:.2f}", va="center", fontsize=9)
    for i, title in [(0, "Before"), (3, "Active")]:
        ax.text(
            -0.37,
            i + 1,
            title,
            ha="center",
            va="center",
            rotation=90,
            transform=ax.get_yaxis_transform(),
            weight="bold",
            color=DIM,
        )
    ax.axhline(2.5, color=DIM, lw=0.7)
    ax.set_xlim(0, 18)
    bx = f.add_axes([0.562, 0.245, 0.385, 0.435])
    blocks = [k[:2] for k in runs if k.endswith("z")]
    clean(bx, 8, [k.upper() for k in blocks])
    bx.set_title(
        "Wall time vs Mooncake (ms)", loc="left", pad=12, fontsize=11, weight="bold"
    )
    for i, block in enumerate(blocks):
        for j, (code, label, color) in enumerate(stacks[:2]):
            c = block + code
            v = 1000 * (runs[c] - runs[block + "z"])
            y = i + (j - 0.5) * 0.32
            bx.plot([0, v], [y, y], color=color, lw=1.8)
            bx.scatter(
                [v], [y], color=color, marker="D" if waits[c] else "o", s=35, zorder=3
            )
    bx.axhline(3.5, color=DIM, lw=0.7)
    bx.margins(x=0.065)
    f.text(
        0.043,
        0.116,
        "Before subtracts the four rank main threads. Active covers "
        "the whole cgroup. A diamond marks a Guard replay with a "
        "sampled page migration wait.",
        color=DIM,
        fontsize=9,
    )
    f.text(
        0.043,
        0.072,
        "X and Y each ran four blocks on their own pair of hosts. "
        "All runs count, including waits on either stack.",
        color=DIM,
        fontsize=9,
    )
    return f


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path.cwd())
    p.add_argument("--early", action="store_true")
    args = p.parse_args()
    items = design(
        SPEC[:4]
        if args.early
        else SPEC
        if (ROOT / "glm53-nap-contrasts.csv").exists()
        else SPEC[:10]
        if (ROOT / "glm53-confirm-contrasts.csv").exists()
        else SPEC[:8]
    )
    figs = [
        forest(
            items,
            "Decode latency and throughput against Mooncake",
            "Guard minus Mooncake in each matched block. Lower latency and higher "
            "throughput favor Guard.",
            [
                ("median_ms", "Median request TPOT (ms)", 1),
                ("output_tok_s", "Output tokens per second", 1),
            ],
            "Each row compares matched schedulers and hosts. The timer and NIXL "
            "studies use eight blocks each. Other comparisons use six.",
        ),
        forest(
            items,
            "Token-weighted and tail decode latency",
            "Each dot compares two complete replays of the same 217 requests. "
            "Negative values favor Guard.",
            [
                ("weighted_ms", "Token-weighted TPOT (ms)", 1),
                ("p95_ms", "Request TPOT p95 (ms)", 1),
            ],
            "Token weighting pools all 2,944 post-first token intervals in a "
            "replay. The p95 ranks requests by their TPOT.",
        ),
        forest(
            items,
            "Time to first token from two starting points",
            "Guard minus Mooncake. Ready includes time waiting for a client slot "
            "after dependencies complete. Negative values favor Guard.",
            [
                ("send99_ms", "Send TTFT p99 (s)", 0.001),
                ("ready99_ms", "Ready TTFT p99 (s)", 0.001),
            ],
            "The two p99s can refer to different requests. Their difference does "
            "not measure a single request’s queue time.",
        ),
        components(items),
    ]
    if len(items) == len(SPEC):
        figs.append(host_cost())
    with PdfPages(args.out / "GLM53-TPOT.pdf") as pdf:
        for i, f in enumerate(figs, 1):
            pdf.savefig(f)
            f.savefig(args.out / f"GLM53-TPOT-{i}.png", dpi=160)
            if i in (1, 4, 5):
                name = {1: "paired.svg", 4: "timing.svg", 5: "host.svg"}[i]
                dest = args.out / name
                f.savefig(dest, metadata={"Date": None})
                lines = dest.read_text().splitlines()
                dest.write_text("\n".join(line.rstrip() for line in lines) + "\n")
            plt.close(f)


if __name__ == "__main__":
    main()
