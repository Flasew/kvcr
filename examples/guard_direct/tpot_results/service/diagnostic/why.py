# SPDX-License-Identifier: Apache-2.0
"""Separate the wall time of the replay from the TPOT experienced by clients."""

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from math import isclose
from pathlib import Path
import exposure

HERE = Path(__file__).resolve().parent
INK = "#102c40"
MUTE = "#4e6675"
GOOD = "#087b70"
BAD = "#ac571f"
GRID = "#dfe6ea"


def render(pdf=None, preview=None):
    mpl.rcParams.update(
        {
            "svg.fonttype": "none",
            "svg.hashsalt": "glm53-timing",
            "pdf.fonttype": 42,
            "font.family": "DejaVu Sans",
        }
    )
    a, b = exposure.CASES
    clients = {t["case"]: t for t in exposure.read("clients")}
    times = {t["case"]: t for t in exposure.read("timing")}

    def gap(table, k):
        return float(table[a][k]) - float(table[b][k])

    x, y = [int(times[c]["one_rounds"]) for c in (a, b)]
    p, q = [float(times[c]["one_mean_ms"]) for c in (a, b)]
    left = [
        (x - y) * (p + q) / 4,
        (x + y) * (p - q) / 4,
        gap(times, "mixed_ms"),
        gap(times, "edges_ms"),
        gap(times, "half_skew_ms"),
    ]
    assert isclose(sum(left), 1000 * gap(clients, "wall_s"), abs_tol=1e-5)
    obs, _ = exposure.compare()
    right = [obs[a][1][k] - obs[b][1][k] for k in exposure.FIELDS]
    assert isclose(sum(right), gap(clients, "weighted_ms"), abs_tol=1e-5)
    fig = plt.figure(figsize=(12.8, 7.2))

    def label(x, y, t, n=10, color=INK, bold=False, ha="left"):
        fig.text(
            x,
            y,
            t,
            fontsize=n,
            color=color,
            ha=ha,
            va="center",
            fontweight="bold" if bold else "normal",
        )

    label(
        0.05,
        0.917,
        "Why did throughput rise while token latency got worse?",
        20,
        bold=True,
    )
    label(
        0.05,
        0.854,
        "First real restore 89r minus Mooncake 86z   /   Two TP4 replicas   /   Cold prefill 57,171 fresh positions/s   /   One shared control",
        10.6,
        MUTE,
    )
    label(0.05, 0.739, f"Client wall time   {sum(left):+.1f} ms", 14, GOOD, True)
    label(0.534, 0.739, f"Weighted TPOT   {sum(right):+.2f} ms", 14, BAD, True)
    panels = [
        (
            left,
            [
                "Round count",
                "Round duration",
                "Mixed work",
                "Outside trace",
                "Half finish gap",
            ],
            0.19,
            -295,
            175,
            1,
        ),
        (
            right,
            [
                "One position",
                "Smaller prefill",
                "Larger prefill",
                "No token",
                "Client residual",
            ],
            0.66,
            -2.5,
            13.1,
            2,
        ),
    ]
    for vals, names, xmin, lo, hi, precision in panels:
        ax = fig.add_axes([xmin, 0.314, 0.288, 0.36])
        ax.set_xlim(lo, hi)
        ax.set_ylim(-0.5, 4.5)
        ax.set_yticks([])
        ax.set_xticks([])
        ax.axvline(0, color=MUTE, lw=1)
        for edge in ax.spines.values():
            edge.set_visible(False)
        for idx, v in enumerate(vals):
            y = 4 - idx
            ax.text(
                -0.04,
                y,
                names[idx],
                transform=ax.get_yaxis_transform(),
                va="center",
                ha="right",
                color=INK,
                fontsize=10.5,
            )
            color = GOOD if v < 0 else BAD
            ax.barh(y, v, color=color, height=0.48)
            val = f"{v:+.{precision}f}" if abs(v) > 1e-6 else "0"
            outside = v < -0.18 * (hi - lo)
            pos = v - 0.024 * (hi - lo) if outside else max(v, 0) + 0.024 * (hi - lo)
            ax.text(
                pos,
                y,
                val,
                ha="right" if outside else "left",
                va="center",
                fontsize=9.4,
                color=color,
                fontweight="bold",
            )
    ca, cb = [obs[c][0]["large"] for c in (a, b)]
    label(
        0.05,
        0.23,
        f"Guard ran {int(times[b]['one_rounds']) - int(times[a]['one_rounds'])} fewer one-position rounds. Mixed work took {abs(left[2]):.0f} ms less across the replica mean.",
        11.4,
        bold=True,
    )
    label(
        0.05,
        0.166,
        f"{ca} of 2,944 subsequent Guard tokens shared a round with at least 4,096 prefill positions, compared with {cb} for Mooncake.",
        10.6,
        MUTE,
    )
    label(
        0.05,
        0.109,
        "A mixed round counts once per worker on the left. On the right, every decoder sharing that round experiences its latency.",
        10.6,
        MUTE,
    )
    label(
        0.05,
        0.054,
        "Lower values favor Guard in both panels. This decomposition describes the observed schedule and cannot isolate the effect of the transfer.",
        9.6,
        MUTE,
    )
    if pdf is not None:
        pdf.savefig(fig)
    if preview is not None:
        fig.savefig(preview, dpi=90)
    out = HERE / "exposure.svg"
    fig.savefig(out, metadata={"Date": None})
    out.write_text("\n".join(t.rstrip() for t in out.read_text().splitlines()) + "\n")
    plt.close(fig)


if __name__ == "__main__":
    render()
