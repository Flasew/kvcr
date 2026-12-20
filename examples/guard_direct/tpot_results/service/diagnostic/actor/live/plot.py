# SPDX-License-Identifier: Apache-2.0
"""Plot per-replica graph times relative to the corresponding Mooncake measurement."""

import matplotlib as mpl
from check import SHAPES, D, load

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

mpl.rcParams.update(
    {
        "svg.fonttype": "none",
        "svg.hashsalt": "hooks",
        "text.color": "#182d43",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
    }
)
cells = load()
fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.95), sharex=True, sharey=True)
fig.subplots_adjust(left=0.16, right=0.98, top=0.73, bottom=0.19, wspace=0.08)
fig.text(
    0.035, 0.912, "Time inside a fixed GLM decode graph", weight="bold", fontsize=17
)
fig.text(
    0.035,
    0.84,
    "Guard minus Mooncake, µs per replay. Positive values mean slower decode. No extra copies.",
    fontsize=11,
)
colors = ["#21658c", "#be4f20"]
for rep, ax in enumerate(axes):
    ax.set_title(f"Replica {rep}", fontsize=11, loc="left", fontweight="bold")
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#dae0e3", lw=0.65)
    ax.axvline(0, lw=1.25, color="#657782")
    ax.tick_params(length=0, pad=6)
    ax.set_yticks(range(6), [f"{w} × {n:,}" for w, n in SHAPES])
    ax.set_ylim(5.65, -0.65)
    for j in range(6):
        dz, de, dl, net, gape, gapl, _ = cells[rep, j, 0]
        for k, (gap, diff) in enumerate(((gape, de - dz), (gapl, dl - dz))):
            x = gap - diff
            y = j + (0.195 if k else -0.195)
            ax.plot([x, gap], [y, y], lw=1.6, c=colors[k])
            ax.plot(x, y, "o", markerfacecolor="white", ms=8.3, mew=1.45, c=colors[k])
            ax.plot(gap, y, "o", ms=4.6, c=colors[k])
    ax.margins(x=0.065)
handles = [Line2D([], [], c=c, lw=3) for c in colors] + [
    Line2D([], [], marker="o", color="#213f57", mfc=c, lw=0)
    for c in ("white", "#213f57")
]
fig.legend(
    handles,
    ["Eager Guard", "Delayed Guard", "Before cache-ready callback", "After callback"],
    loc="lower center",
    bbox_to_anchor=(0.5, 0.045),
    ncol=4,
    frameon=False,
)
fig.text(
    0.035,
    0.025,
    "Rows show batch size × prior tokens per sequence. Each point summarizes 20 timed replays on four ranks.",
    fontsize=9,
    color="#415469",
)
fig.savefig(D / "hooks.svg", metadata={"Date": None})
svg = D / "hooks.svg"
svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
