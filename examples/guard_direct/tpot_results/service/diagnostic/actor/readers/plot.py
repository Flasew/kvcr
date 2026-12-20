# SPDX-License-Identifier: Apache-2.0
"""Render all paired outcomes and cross-pair variation."""

import matplotlib as mpl

from check import STEMS, D, average, load, order

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

data = load()
mpl.rcParams.update(
    {
        "svg.fonttype": "none",
        "svg.hashsalt": "readers",
        "font.size": 10,
        "text.color": "#142d3e",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.bottom": False,
        "axes.spines.left": False,
    }
)
colors = ["#126e72", "#b74e24"]
fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.1))
fig.subplots_adjust(
    left=0.14, right=0.964, top=0.78, bottom=0.117, hspace=0.58, wspace=0.43
)
fig.text(0.033, 0.921, "GLM-5.3 on two TP4 replicas", weight="bold", fontsize=18.5)
fig.text(
    0.033,
    0.862,
    "Paired replays after warmup. Pairs 11 and 18 use fresh nodes and new tuning. Each replay has 217 requests.",
    fontsize=11,
)
metrics = [
    ("output_tok_s", "Output tokens/s", 1),
    ("weighted_ms", "Weighted TPOT · ms", 1),
    ("send99_ms", "Send TTFT p99 · s", 1000),
    ("ready99_ms", "Ready TTFT p99 · s", 1000),
]
for ax, (k, title, scale) in zip(axes.flat, metrics, strict=True):
    ax.set_title(title, loc="left", weight="bold", fontsize=12, pad=10)
    ax.text(
        1,
        1.086,
        "higher is better" if k == "output_tok_s" else "lower is better",
        ha="right",
        fontsize=9,
        color="#536778",
        transform=ax.transAxes,
    )
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#dfe5e8", lw=0.7)
    ax.tick_params(length=0, pad=5)
    ax.set_yticks(
        range(len(STEMS) + 1), [f"{s}   {order(s)[0]} first" for s in STEMS] + ["Mean"]
    )
    ax.set_ylim(len(STEMS) + 0.48, -0.42)
    if len(STEMS) > 4:
        ax.axhline(3.5, c="#acbbc5", ls=":", lw=0.9)
    ax.axhline(len(STEMS) - 0.5, c="#d3dce1", lw=0.85)
    for j, s in enumerate(STEMS + ["Mean"]):
        a, b = [
            (data[s + t][k] if j < len(STEMS) else average(data, k, t)) / scale
            for t in "rz"
        ]
        ax.plot([a, b], [j, j], lw=2.8 if j == len(STEMS) else 1.4, c="#83959f")
        for t, v in enumerate((a, b)):
            ax.plot(
                v,
                j,
                marker=("o", "s")[t],
                ms=7.8 if j == len(STEMS) else 6,
                mec="white",
                mew=0.5,
                color=colors[t],
            )
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.margins(x=0.07)
    ax.get_yticklabels()[-1].set_fontweight("bold")
handles = [
    Line2D([], [], marker=m, ms=7, lw=0, c=c)
    for m, c in zip(("o", "s"), colors, strict=True)
]
fig.legend(
    handles,
    ["G   Guard shared readers", "M   Mooncake"],
    ncol=2,
    frameon=False,
    loc="upper right",
    bbox_to_anchor=(0.98, 0.974),
)
fig.text(
    0.033,
    0.031,
    "Rows indicate launch order. Send starts at dispatch. Ready also includes queueing. The mean averages each replay’s metric.",
    fontsize=9,
    color="#465969",
)
out = D / "paired.svg"
fig.savefig(out, metadata={"Date": None})
out.write_text("\n".join(line.rstrip() for line in out.read_text().splitlines()) + "\n")
