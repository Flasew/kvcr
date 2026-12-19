# SPDX-License-Identifier: Apache-2.0
"""Plot paired quiet decode timings and the alternative transition checks."""

import csv
from pathlib import Path
from statistics import median

import matplotlib as mpl
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.bottom": False,
        "axes.spines.left": False,
        "svg.fonttype": "none",
        "svg.hashsalt": "guard-fallback-1",
    }
)


def read(name):
    with (HERE / ("original-" + name)).open() as f:
        return list(csv.DictReader(f))


data = [
    r for r in read("within-worker.csv") if r["width"] == "one" and r["method"] == "raw"
]
assert len(data) == 43
before = [float(r["before_ms"]) for r in data]
after = [float(r["after_ms"]) for r in data]
check = {
    r["split"]: r
    for r in read("controls.csv")
    if r["width"] == "all" and r["match"] == "near"
}
labels = [
    ("guard_fallback", "Guard fallback"),
    ("guard_empty", "Guard empty step"),
    ("moon_empty_restore", "Mooncake restore"),
    ("guard_90pct", "Guard at 90%"),
    ("moon_90pct", "Mooncake at 90%"),
]
navy = "#153244"
slate = "#526779"
accent = "#067969"
pale = "#dde8ed"
fig = plt.figure(figsize=(12, 5.45))
left = fig.add_axes([0.086, 0.23, 0.256, 0.495])
right = fig.add_axes([0.575, 0.23, 0.247, 0.495])
fig.text(
    0.046,
    0.913,
    "Quiet decode accelerated after Guard’s first fallback restore",
    fontsize=18,
    weight="bold",
    color=navy,
)
fig.text(
    0.046,
    0.851,
    "GLM-5.3 on two TP4 GB200 replicas   /   57,171 cold prompt positions/s per pair   /   Retrospective observations",
    color=slate,
    fontsize=10.5,
)
fig.text(0.046, 0.775, "One active decoder", fontsize=12, weight="bold", color=navy)
fig.text(
    0.419,
    0.775,
    "Changes at five possible transition points",
    fontsize=12,
    weight="bold",
    color=navy,
)
fig.text(0.875, 0.775, "Faster", ha="left", fontsize=11, weight="bold", color=navy)
for i, (a, b) in enumerate(zip(before, after)):
    left.plot(
        [0, 1],
        [a, b],
        color=accent,
        alpha=0.27,
        linewidth=0.95,
        marker="o",
        markersize=2.9,
    )
left.plot(
    [0, 1],
    [median(before), median(after)],
    color=navy,
    linewidth=2.35,
    marker="o",
    markersize=6,
)
left.text(
    -0.06,
    median(before),
    f"{median(before):.3f}",
    color=navy,
    ha="right",
    va="center",
    weight="bold",
)
left.text(
    1.06,
    median(after),
    f"{median(after):.3f}",
    color=navy,
    ha="left",
    va="center",
    weight="bold",
)
left.set_xlim(-0.32, 1.32)
left.set_xticks([0, 1], ["Before", "After"])
left.set_ylim(7.64, 8.32)
left.set_yticks([7.7, 7.8, 7.9, 8, 8.1, 8.2, 8.3])
left.set_ylabel("Median interval (ms)", color=slate)
left.grid(axis="y", color=pale)
left.set_axisbelow(True)
left.tick_params(length=0, pad=7, colors=slate)
left.text(
    0.5,
    -0.265,
    "43 of 43 worker traces improved",
    color=navy,
    weight="bold",
    ha="center",
    transform=left.transAxes,
)
right.set_xlim(-0.052, 0.434)
right.set_yticks(range(5), [t[1] for t in labels])
right.set_xticks([0, 0.1, 0.2, 0.3, 0.4])
right.set_ylim(4.52, -0.52)
right.grid(axis="x", color=pale)
right.axvline(0, color=slate, linewidth=1)
right.set_axisbelow(True)
right.tick_params(length=0, pad=10, colors=slate)
for i, (which, _) in enumerate(labels):
    r = check[which]
    v = float(r["median_saving_ms"])
    color = accent if i == 0 else slate
    right.plot([0, v], [i, i], color=color, linewidth=4)
    right.scatter(v, i, s=47, color=color, zorder=3)
    right.text(
        max(v, 0) + 0.018,
        i,
        f"{v:+.3f}",
        ha="left",
        va="center",
        color=color,
        weight="bold",
    )
    right.text(
        0.54,
        i,
        f"{r['faster_after']} of {r['workers_both']}",
        ha="left",
        va="center",
        color=color,
        weight="bold",
        clip_on=False,
    )
right.text(
    0.5,
    -0.265,
    "Median time saved per interval (ms)",
    color=navy,
    weight="bold",
    ha="center",
    transform=right.transAxes,
)
fig.text(
    0.046,
    0.032,
    "Each line follows one worker. The right panel matches rounds within a worker by decoder count, context and progress. Timing alone cannot identify the cause.",
    fontsize=9,
    color=slate,
)


def render(pdf=None, preview=None):
    if pdf is not None:
        pdf.savefig(fig)
    if preview is not None:
        fig.savefig(preview, dpi=88)
    out = HERE / "fallback.svg"
    fig.savefig(out, metadata={"Date": None})
    out.write_text(
        "\n".join(line.rstrip() for line in out.read_text().splitlines()) + "\n"
    )


if __name__ == "__main__":
    render()
