# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Render the observed within-pair differences. One row per planned pair."""

from math import ceil
from xml.etree.ElementTree import Element, SubElement, tostring

ORDER = {
    "41": "zr",
    "42": "rz",
    "43": "rz",
    "44": "zr",
    "45": "zr",
    "46": "rz",
}
INK, MUTE, GRID = "#102c40", "#4e6675", "#cbd9e0"
BETTER, WORSE = "#087b70", "#ac571f"
MEASURES = [
    ("gain_pct", "Output (%)", 1),
    ("median_ms", "Median TPOT", 1),
    ("weighted_ms", "Weighted TPOT", 1),
    ("send99_ms", "Send p99", 1000),
    ("ready99_ms", "Ready p99", 1000),
]


def fmt(v):
    return (f"{v:+.2f}" if abs(v) >= 0.005 else f"{v:+.3f}").replace("-", "−")


def render(pairs):
    root = Element(
        "svg",
        xmlns="http://www.w3.org/2000/svg",
        width="1230",
        height="479",
        viewBox="0 0 1230 479",
        role="img",
    )
    SubElement(
        root, "title"
    ).text = "Unprofiled Guard minus Mooncake by pair and execution order"
    SubElement(root, "rect", width="1230", height="479", fill="white")

    def label(x, y, value, size=16, color=INK, bold=False, anchor="start"):
        attrs = {
            "font-family": "DejaVu Sans,sans-serif",
            "font-size": str(size),
            "font-weight": "bold" if bold else "normal",
            "text-anchor": anchor,
        }
        SubElement(root, "text", x=str(x), y=str(y), fill=color, **attrs).text = value

    def line(x, y, end, stop, width=1, color=GRID):
        SubElement(
            root,
            "line",
            x1=str(x),
            y1=str(y),
            x2=str(end),
            y2=str(stop),
            **{"stroke-width": str(width)},
            stroke=color,
        )

    label(24, 29, "GLM-5.3  /  AGGREGATED SERVING   •   2 × TP4 GB200", 14, MUTE, True)
    label(
        1205,
        29,
        "COLD PREFILL    57,171 FRESH POSITIONS/S PER PAIR",
        14,
        MUTE,
        True,
        "end",
    )
    label(24, 72, "Guard minus Mooncake", 28, INK, True)
    label(
        1205,
        70,
        "Green favors Guard. Higher output and lower latency are better.",
        17,
        MUTE,
        anchor="end",
    )
    label(24, 116, "Variant", bold=True)
    label(165, 116, "Run order", bold=True)
    line(24, 132, 1205, 132)
    line(24, 224, 1205, 224)
    for i, (prefix, order) in enumerate(ORDER.items()):
        y = 155 + 46 * i
        label(24, y + 6, "One stream" if i < 2 else "First restore")
        label(165, y + 6, " → ".join(prefix + arm for arm in order))
        if prefix not in pairs:
            label(
                742, y + 6, "Awaiting both client audits", color=MUTE, anchor="middle"
            )
    for j, (key, title, scale) in enumerate(MEASURES):
        zero = 348 + 184 * j
        label(zero + 34, 116, title, 16, INK, True, "middle")
        vals = [float(r[key]) / scale for r in pairs.values()]
        radius = max(0.1, ceil(10 * max(map(abs, vals))) / 10)
        line(zero, 133, zero, 132 + 46 * len(pairs), 1.5, MUTE)
        for i, v in enumerate(vals):
            y = 155 + 46 * i
            color = MUTE if v == 0 else BETTER if (v > 0) == (j == 0) else WORSE
            x = round(zero + 51 * v / radius, 2)
            line(zero, y, x, y, 9, color)
            label(zero + 119, y + 6, fmt(v), 16, color, True, "end")
    line(24, 408, 1205, 408)
    label(
        24,
        436,
        "r = Guard    •    z = Mooncake    •    TPOT in ms per token    •    TTFT p99 in seconds",
        16,
        MUTE,
    )
    label(
        24,
        462,
        "Each column has its own scale centered on zero. Each row compares two cold client runs.",
        15,
        MUTE,
    )
    return tostring(root, encoding="unicode").replace("><", ">\n<") + "\n"
