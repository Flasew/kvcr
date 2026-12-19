# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Two pages of evidence from the 12 matched Guard and Mooncake blocks."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

ROOT = Path(__file__).resolve().parent
ink = "#102d40"
grey = "#455f70"
accent = "#007c78"
warm = "#bc491a"
blue = "#2662a1"
grid = "#d9e1e5"
plt.rcParams.update(
    {
        "font.size": 10,
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "guard-agg-tp4",
        "axes.labelcolor": grey,
        "xtick.color": grey,
        "ytick.color": grey,
        "text.color": ink,
        "axes.titlecolor": ink,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
    }
)


def read(name):
    return list(csv.DictReader((ROOT / name).open()))


def page(n, title, sub):
    f = plt.figure(figsize=(9, 10.4), facecolor="white")
    f.text(
        0.076,
        0.95,
        "GLM-5.3     /     AGGREGATE SERVING                                      DECEMBER 2026     •     "
        + str(n)
        + " / 2",
        fontsize=10,
        color=accent,
        weight="bold",
    )
    f.text(0.075, 0.897, title, fontsize=20, color=ink, weight="bold")
    f.text(0.076, 0.862, sub, fontsize=10, color=grey)
    f.text(
        0.076,
        0.035,
        "2 × TP4 GB200     •     Cold prefill reference 57,171 fresh positions/s per pair     •     217 requests per replay",
        size=9,
        color=grey,
    )
    return f


def ax(f, rect):
    a = f.add_axes(rect)
    a.grid(axis="x", color=grid, lw=0.7)
    a.set_axisbelow(True)
    a.tick_params(length=0, pad=6)
    return a


def finish(f, n, pdf):
    pdf.savefig(f)
    f.savefig(ROOT / f"decode-{n}.svg", metadata={"Date": None})
    f.savefig(ROOT / f"decode-{n}.png", dpi=165)
    svg = ROOT / f"decode-{n}.svg"
    svg.write_text("".join(line.rstrip() + "\n" for line in svg.read_text().splitlines()))
    plt.close(f)


def differences(pdf):
    data = read("prior-exposure.csv")
    effects = {r["metric"]: r for r in read("prior-effects.csv")}
    assert len(data) == 12 and int(effects["pure_delta"]["positive"]) == 12
    f = page(
        1,
        "Where Guard loses time during decode",
        "Measured on the original trace with identical bounded waits. Each dot pairs two fresh replays.",
    )
    f.text(0.075, 0.805, "214.47 vs 215.51", fontsize=19, weight="bold")
    f.text(0.075, 0.778, "Output tokens/s  ·  Guard won 4/12", fontsize=10, color=grey)
    f.text(0.544, 0.805, "80.34 vs 79.48 ms", fontsize=19, weight="bold")
    f.text(0.544, 0.778, "Weighted TPOT  ·  lower is faster", fontsize=10, color=grey)
    f.text(
        0.075,
        0.721,
        "Guard minus Mooncake, ms per output interval",
        size=12,
        weight="bold",
    )
    a = ax(f, [0.284, 0.475, 0.63, 0.22])
    fields = ["weighted_ms", "pure_delta", "small_delta", "large_delta"]
    titles = [
        "All intervals",
        "One position¹",
        "Prefill <4,096 tokens",
        "Prefill ≥4,096 tokens",
    ]
    a.axvline(0, c=ink, lw=1)
    for i, k in enumerate(fields):
        e = effects[k]
        d = [float(v[k]) for v in data]
        y = np.arange(12) * 0.033 + i - 0.18
        a.scatter(d, y, s=22, color=[accent] * 6 + [blue] * 6, alpha=0.8)
        a.plot([float(e["lo"]), float(e["hi"])], [i] * 2, c=ink, lw=2)
        a.scatter(
            [float(e["mean"])],
            [i],
            marker="D",
            s=38,
            color=ink,
            edgecolor="white",
            lw=0.7,
            zorder=5,
        )
        a.text(
            1.013,
            i,
            f"{float(e['mean']):+.2f}",
            transform=a.get_yaxis_transform(),
            va="center",
            weight="bold",
        )
    a.set_yticks(range(4), titles)
    a.set_ylim(3.6, -0.55)
    a.set_xlim(-12, 12)
    a.set_xticks([-10, -5, 0, 5, 10])
    f.text(
        0.075,
        0.426,
        "Teal and blue mark two studies on the same host pair. Diamonds show means. Lines show 95% intervals",
        color=grey,
        fontsize=9,
    )
    f.text(
        0.075,
        0.408,
        "from paired blocks resampled within each study. Timing residuals and skipped steps add −0.006 ms.",
        color=grey,
        fontsize=9,
    )
    f.text(
        0.075,
        0.36,
        "The most consistent gap came from longer one-position rounds",
        size=12,
        weight="bold",
    )
    a = ax(f, [0.285, 0.18, 0.625, 0.15])
    cats = ["pure", "small", "large"]
    for offset, kind, label, col in [
        (-0.15, "count", "Frequency", blue),
        (0.15, "duration", "Duration", warm),
    ]:
        vals = [float(effects[k + "_" + kind + "_effect"]["mean"]) for k in cats]
        y = np.arange(3) + offset
        a.barh(y, vals, 0.26, color=col, label=label)
        for z, v in zip(y, vals):
            a.text(
                v + 0.01 if v >= 0 else v - 0.01,
                z,
                f"{v:+.3f}",
                va="center",
                ha="left" if v >= 0 else "right",
                size=9,
            )
    a.set_xlim(-0.14, 0.56)
    a.axvline(0, c=ink, lw=0.8)
    a.set_yticks(range(3), titles[1:])
    a.invert_yaxis()
    a.legend(
        loc="center right",
        bbox_to_anchor=(1.02, 0.49),
        ncol=1,
        frameon=False,
        fontsize=9,
    )
    f.text(
        0.075,
        0.12,
        "Guard and Mooncake averaged 2,230 and 2,231 one-position intervals per run. They lasted 11.95 and",
        size=10,
    )
    f.text(
        0.075,
        0.099,
        "11.34 ms on average. The duration term added 0.463 ms to weighted TPOT, positive in every block.",
        size=10,
    )
    f.text(
        0.075,
        0.078,
        "¹ One position per sequence. This includes some final prompt positions. Batch sizes and contexts differ.",
        size=9,
        color=grey,
    )
    finish(f, 1, pdf)


def restore(pdf):
    rows = read("prior-after.csv")
    effects = read("prior-decode-effects.csv")
    f = page(
        2,
        "Why the interval after a restore matters",
        "Measured retirement intervals include CPU work, GPU work and synchronization that may overlap.",
    )
    f.text(
        0.075,
        0.801,
        "Mean one-position interval by neighboring work",
        weight="bold",
        size=12,
    )
    a = ax(f, [0.336, 0.57, 0.575, 0.203])
    for i, r in enumerate(effects):
        x, y = float(r["guard_time"]), float(r["moon_time"])
        a.plot([x, y], [i, i], c=grid, lw=4)
        a.scatter([x, y], [i, i], s=46, color=[warm, accent], zorder=3)
        a.text(
            1.01,
            i,
            f"{x - y:+.2f}",
            transform=a.get_yaxis_transform(),
            va="center",
            weight="bold",
            size=9,
        )
    a.set_xlim(11, 13)
    a.set_xticks([11, 11.5, 12, 12.5, 13], ["11", "11.5", "12", "12.5", "13 ms"])
    a.set_yticks(
        range(6),
        [
            "Restore admitted now",
            "Previous step admitted it",
            "Next step admits it",
            "After prefill",
            "Before prefill",
            "Other decode",
        ],
    )
    a.set_ylim(5.5, -0.5)
    f.text(0.075, 0.513, "●  Guard", color=warm, size=10, weight="bold")
    f.text(0.227, 0.513, "●  Mooncake", color=accent, size=10, weight="bold")
    f.text(
        0.425,
        0.513,
        "Intervals weighted by the outputs they delayed.",
        color=grey,
        size=9,
    )
    f.text(
        0.075,
        0.486,
        "Each interval enters the first applicable category above. Both stacks used the same trace and router settings.",
        size=9,
        color=grey,
    )
    f.text(
        0.075,
        0.428,
        "Was cleanup pending at the previous batch’s retirement?",
        weight="bold",
        size=12,
    )
    a = ax(f, [0.15, 0.225, 0.76, 0.177])
    for phase, c, name in [
        ("before", accent, "Completed earlier"),
        ("during", warm, "Cleanup pending"),
    ]:
        t = np.sort([float(v["elapsed"]) for v in rows if v["phase"] == phase])
        assert max(t) < 40 and len(t) in (167, 209)
        a.step(
            t,
            np.arange(1, len(t) + 1) / len(t),
            where="post",
            c=c,
            lw=2,
            label=f"{name}  ·  {len(t)} rounds  ·  median {np.median(t):.2f} ms",
        )
    a.legend(loc="lower right", frameon=False, fontsize=9)
    a.set_yticks([0, 0.5, 1], ["0%", "50%", "100%"])
    a.set_ylabel("Cumulative share")
    a.set_xlabel("Retirement interval, ms")
    f.text(
        0.075,
        0.146,
        "Matching within each Guard run by width, job count, input gate, prior prefill and ±128 pages left",
        size=10,
    )
    f.text(
        0.075,
        0.124,
        "36 comparable intervals. The median gap was +1.83 ms. Eleven of twelve blocks had a positive median.",
        size=10,
    )
    f.text(
        0.075,
        0.094,
        "Pending spans rank submission through cleanup. The next batch was already scheduled at this boundary.",
        size=9,
        color=grey,
    )
    f.text(
        0.075,
        0.076,
        "The observed association cannot isolate DMA, host scheduling or synchronization costs.",
        size=9,
        color=grey,
    )
    finish(f, 2, pdf)


with PdfPages(ROOT / "GLM53-decode.pdf") as pdf:
    differences(pdf)
    restore(pdf)
