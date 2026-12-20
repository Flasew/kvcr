# SPDX-License-Identifier: Apache-2.0
"""Visualize how startup changes the latency of existing graphs."""

from check import D, NAMES, load
from statistics import median
from itertools import accumulate
import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

mpl.rcParams.update(
    {
        "svg.fonttype": "none",
        "svg.hashsalt": "stages",
        "font.size": 10,
        "text.color": "#12283f",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.bottom": False,
        "axes.spines.left": False,
    }
)
colors = ["#15577e", "#af461b"]
cells = load()
fig, ax = plt.subplots(figsize=(10.4, 5.1))
fig.subplots_adjust(left=0.105, right=0.958, top=0.73, bottom=0.18)
fig.text(0.04, 0.90, "Decode time as Guard starts up", weight="bold", fontsize=17)
fig.text(
    0.04,
    0.83,
    "Change from each graph’s first replay measurement in µs. Positive values mean slower decode.",
    fontsize=11,
)
ax.set_axisbelow(True)
ax.grid(axis="y", color="#dae0e3", lw=0.7)
ax.axhline(0, lw=1.1, color="#657782")
ax.set_xticks(range(7), NAMES)
ax.tick_params(length=0, pad=6)
ax.set_xlim(-0.22, 6.22)
for rep in (0, 1):
    color = colors[rep]
    x = [j + 0.06 * (rep * 2 - 1) for j in range(7)]
    lines = []
    for j in range(6):
        delta = list(accumulate(cells[rep, 0, j][1:7], initial=0))
        lines.append(delta)
        ax.plot(x, delta, c=color, lw=0.9, alpha=0.25)
    med = list(map(median, zip(*lines, strict=True)))
    ax.plot(x, med, c=color, marker="o", ms=5, lw=2.5)
handles = [Line2D([], [], c=c, lw=2.5, marker="o") for c in colors]
fig.legend(
    handles,
    ["Replica 0", "Replica 1"],
    loc="upper right",
    bbox_to_anchor=(0.962, 0.967),
    frameon=False,
    ncol=2,
)
fig.text(
    0.04,
    0.035,
    "Thin lines show six fixed shapes per replica. Bold lines show medians. There were no added host copies in this comparison.",
    fontsize=9,
    color="#415469",
)
svg = D / "stages.svg"
fig.savefig(svg, metadata={"Date": None})
svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
