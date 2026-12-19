# SPDX-License-Identifier: Apache-2.0
"""Plot worker-local cold dispatch intervals, one row per actual replica."""

from pathlib import Path
import csv
from statistics import mean

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
INK = "#102c40"
MUTE = "#4e6675"
GUARD = "#087b70"
MOON = "#4b6bab"
GRID = "#dfe6ea"


def read(name):
    with (HERE / (name + ".csv")).open() as f:
        data = list(csv.DictReader(f))
    assert len(data) == 8 and all(r["cold_pair_tok_s"] == "57171" for r in data)
    d = {(r["case"], r["worker"]): r for r in data}
    assert len(d) == 8
    return d


def render(pdf=None, preview=None):
    mpl.rcParams.update(
        {
            "svg.fonttype": "none",
            "svg.hashsalt": "glm53-entry",
            "pdf.fonttype": 42,
            "font.family": "DejaVu Sans",
        }
    )
    h, d = read("handler"), read("dispatch")
    fig = plt.figure(figsize=(12.8, 7.2))

    def label(x, y, s, size=10, color=INK, bold=False, **kw):
        fig.text(
            x,
            y,
            s,
            fontsize=size,
            color=color,
            fontweight="bold" if bold else "normal",
            **kw,
        )

    label(0.055, 0.917, "Where does the first request wait?", 21, bold=True)
    label(
        0.055,
        0.867,
        "Two cold pairs with Python tracing  •  GLM-5.3  •  Two TP4 GB200 replicas  •  Cold prefill 57,171 fresh positions/s",
        11,
        MUTE,
    )
    axes = [fig.add_axes([x, 0.262, 0.35, 0.475]) for x in [0.153, 0.6]]
    cols = [
        ("First ingress to first schedule", "total", d),
        ("First Python handler to token mode", "first_handler_to_tokens_ms", h),
    ]
    order = ["72r", "72z", "73z", "73r"]
    for i, (ax, (title, key, table)) in enumerate(zip(axes, cols)):
        ax.set_xlim(0, 79)
        ax.set_ylim(-0.52, 7.68)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.xaxis.grid(True, color=GRID)
        ax.set_xticks(range(0, 71, 10))
        ax.tick_params(axis="x", length=0, pad=5, colors=MUTE, labelsize=9)
        ax.set_yticks([])
        ax.set_title(
            title + "  (ms)",
            loc="left",
            fontsize=12.2,
            color=INK,
            fontweight="bold",
            pad=12,
        )
        ax.axhline(3.56, color="#c3d1da", lw=1)
        for j, c in enumerate(order):
            guard = c[-1] == "r"
            color = GUARD if guard else MOON
            y0 = 7 - j * 1.75 - (0.58 if j >= 2 else 0)
            if not i:
                ax.text(
                    -6.1,
                    y0 - 0.31,
                    ("Guard" if guard else "Mooncake") + "  " + c,
                    ha="right",
                    va="center",
                    color=color,
                    fontsize=10.3,
                    fontweight="bold",
                )
            for w in ["0", "1"]:
                y = y0 - 0.66 * int(w)
                v = float(table[c, w][key])
                ax.text(
                    -1.3,
                    y,
                    "AB"[int(w)],
                    ha="right",
                    va="center",
                    fontsize=9,
                    color=MUTE,
                )
                ax.barh(y, v, height=0.36, color=color)
                if i:
                    ax.barh(
                        y,
                        float(h[c, w]["first_handler_cpu_ms"]),
                        height=0.36,
                        color=INK,
                    )
                ax.text(v + 1.2, y, f"{v:.1f}", color=INK, va="center", fontsize=9.6)
    diffs = []
    for group in ("72", "73"):
        diffs.append(
            tuple(
                mean(
                    float(t[group + "r", w][k]) - float(t[group + "z", w][k])
                    for w in "01"
                )
                for _, k, t in cols
            )
        )
    a, b = diffs
    label(
        0.055,
        0.162,
        f"Guard’s mean first-step gap was {a[0]:.1f} and {b[0]:.1f} ms. The handler gap was {a[1]:.1f} and {b[1]:.1f} ms.",
        12,
        bold=True,
    )
    label(
        0.055,
        0.105,
        "A and B are replicas within each run. Dark segments show thread CPU time. The same handler interval fell below",
        10.3,
        MUTE,
    )
    longest = max(float(r["later_max_ms"]) for r in h.values())
    assert longest < 0.067 and sum(int(r["later_entries"]) for r in h.values()) == 120
    label(
        0.055,
        0.067,
        "0.067 ms on all 120 later entries. The two panels use different start events and their durations overlap.",
        10.3,
        MUTE,
    )
    if pdf is not None:
        pdf.savefig(fig)
    if preview is not None:
        fig.savefig(preview, dpi=90)
    out = HERE / "dispatch.svg"
    fig.savefig(out, metadata={"Date": None})
    out.write_text(
        "\n".join(line.rstrip() for line in out.read_text().splitlines()) + "\n"
    )
    plt.close(fig)


if __name__ == "__main__":
    render()
