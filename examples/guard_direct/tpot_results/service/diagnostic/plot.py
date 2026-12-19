# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Plot every matched comparison in clients.csv, with or without the late probe."""

import csv
import math
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
INK = "#102c40"
MUTE = "#4e6675"
GRID = "#dfe6ea"
BETTER = "#087b70"
WORSE = "#ac571f"
ARMS = {"Guard": "Unchanged", "Early": "Early header", "Late": "Late header"}
METRICS = [
    ("output_tok_s", "Output tokens/s", 1, 2),
    ("median_ms", "Median TPOT (ms)", -1, 2),
    ("send99_ms", "Send TTFT p99 (ms)", -1, 1),
]


def comparisons():
    with (HERE / "clients.csv").open() as f:
        rows = list(csv.DictReader(f))
    by_case = {r["case"]: r for r in rows}
    assert len(rows) == len(by_case)
    runs = {"Guard": ["92r", "93r"], "Early": ["82r", "83r", "84r", "85r"]}
    if "86r" in by_case:
        runs["Late"] = ["86r"]
    if "89r" in by_case:
        runs["Real"] = ["89r"]
        ARMS["Real"] = "Real restore"
    used = set()
    pairs = []
    for arm, cases in runs.items():
        for c in cases:
            ref = "86z" if c == "89r" else "8" + c[1] + "z"
            a, b = by_case[c], by_case[ref]
            assert (a["arm"], b["arm"]) == (arm, "Mooncake")
            assert a["block"] == c[1] and b["block"] == ref[1]
            if c != "89r":
                assert a["block"] == b["block"]
            assert all(int(r["cold_pair_tok_s"]) == 57171 for r in (a, b))
            diffs = {key: float(a[key]) - float(b[key]) for key, *_ in METRICS}
            pairs.append((arm, f"{c} − {ref}", diffs))
            used.update([c, ref])
    assert used == set(by_case)
    return pairs


def render(pdf=None, preview=None):
    mpl.rcParams.update(
        {
            "svg.fonttype": "none",
            "svg.hashsalt": "glm53-pilot",
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
        }
    )
    pairs = comparisons()
    fig = plt.figure(figsize=(12.8, 7.2))

    def label(x, y, text, size=10.3, color=INK, bold=False, **kw):
        fig.text(
            x,
            y,
            text,
            fontsize=size,
            color=color,
            weight="bold" if bold else "normal",
            **kw,
        )

    label(
        0.046,
        0.932,
        "GLM-5.3   /   AGGREGATED SERVING     •     2 × TP4 GB200",
        10,
        MUTE,
        True,
    )
    label(
        0.953,
        0.932,
        "COLD PREFILL    57,171 FRESH PROMPT POSITIONS/S PER PAIR",
        10,
        MUTE,
        True,
        ha="right",
    )
    label(0.046, 0.852, "Do one-time transfers help Guard?", 22, bold=True)
    label(
        0.046, 0.796, "Each row shows Guard minus Mooncake on the same hosts.", 11, MUTE
    )
    label(
        0.953,
        0.796,
        "Higher throughput and lower latency favor Guard.",
        11,
        MUTE,
        ha="right",
    )
    bottom, top = 0.207, 0.683
    step = (top - bottom) / len(pairs)
    label(0.046, top + 0.025, "Guard", 11, bold=True)
    label(0.19, top + 0.025, "Run IDs", 11, bold=True, ha="center")
    for i, (arm, cases, _) in enumerate(pairs):
        y = top - step * (i + 0.5)
        if not i or pairs[i - 1][0] != arm:
            label(0.046, y, ARMS[arm], 10.7, bold=True, va="center")
            if i:
                fig.add_artist(
                    plt.Line2D([0.046, 0.953], [y + step / 2] * 2, color=GRID, lw=1)
                )
        label(0.19, y, cases, 10, MUTE, ha="center", va="center")

    for j, (key, title, sign, precision) in enumerate(METRICS):
        left = 0.263 + 0.244 * j
        label(left, top + 0.025, title, 11, bold=True)
        ax = fig.add_axes([left, bottom, 0.134, top - bottom])
        values = [d[key] for _, _, d in pairs]
        peak = max(abs(v) for v in values)
        unit = 10 ** math.floor(math.log10(peak)) if peak else 1
        limit = max(1, math.ceil(peak / unit)) * unit
        ax.set_xlim(-1.08 * limit, 1.08 * limit)
        ax.set_ylim(len(pairs) - 0.5, -0.5)
        ax.set_xticks([-limit, 0, limit])
        ax.set_yticks([])
        ax.tick_params(length=0, pad=5, colors=MUTE, labelsize=9)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.axvspan(0, sign * 1.08 * limit, color="#f0f7f6")
        ax.axvline(0, color="#68818d", lw=1)
        for i, v in enumerate(values):
            color = BETTER if sign * v > 0 else WORSE if v else MUTE
            ax.plot([0, v], [i, i], lw=2, color=color)
            ax.scatter(v, i, s=54, color=color, ec="white", lw=0.85, zorder=3)
            label(
                left + 0.202,
                top - step * (i + 0.5),
                f"{v:+.{precision}f}".replace("-", "−"),
                10.6,
                color,
                True,
                ha="right",
                va="center",
            )
    label(
        0.046,
        0.102,
        "Each rank sends a 48-byte header before CUDA graph capture in the early test"
        + (" and after capture in the late test." if pairs[-1][0] == "Late" else "."),
        10.5,
        bold=True,
    )
    label(
        0.046,
        0.054,
        "Runs 82z and 83z are shared controls. The real restore and late header also share 86z."
        if any(k[0] == "Real" for k in pairs)
        else "The unchanged and early runs share controls 82z and 83z. All runs use the same deployment.",
        10,
        MUTE,
    )
    if pdf is not None:
        pdf.savefig(fig)
    if preview is not None:
        fig.savefig(preview, dpi=110)
    output = HERE / "pilot.svg"
    fig.savefig(output, metadata={"Date": None})
    output.write_text(
        "\n".join(line.rstrip() for line in output.read_text().splitlines()) + "\n"
    )
    plt.close(fig)


if __name__ == "__main__":
    render()
