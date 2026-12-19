# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Render the four first-restore comparisons with a zero line in each column."""

from pathlib import Path
from xml.etree.ElementTree import Element, SubElement, tostring

HERE = Path(__file__).resolve().parent
INK, MUTE, GRID = "#102c40", "#4e6675", "#cad7de"
BETTER, WORSE = "#087b70", "#ac571f"
PAIRS = [("87r", "87z"), ("88r", "88z"), ("87r", "97r"), ("88r", "98r")]
METRICS = [
    ("gain_pct", "Output rate (%)", 1, 3.2),
    ("weighted_ms", "Weighted TPOT (ms)", 1, 8),
    ("send99_ms", "Send TTFT p99 (s)", 1000, 1.15),
    ("ready99_ms", "Ready TTFT p99 (s)", 1000, 1.15),
]


def render(contrasts):
    root = Element(
        "svg",
        xmlns="http://www.w3.org/2000/svg",
        width="1190",
        height="343",
        viewBox="0 0 1190 343",
        role="img",
    )
    SubElement(
        root, "title"
    ).text = "First restore versus both controls in two live blocks"
    SubElement(root, "rect", width="1190", height="343", fill="white")

    def label(x, y, value, size=16, color=INK, weight="normal", anchor="start"):
        attrs = {
            "font-family": "DejaVu Sans,sans-serif",
            "font-size": str(size),
            "font-weight": weight,
            "text-anchor": anchor,
        }
        SubElement(root, "text", x=str(x), y=str(y), fill=color, **attrs).text = value

    def line(x1, y1, x2, y2, color=GRID, width=1):
        SubElement(
            root,
            "line",
            x1=str(x1),
            y1=str(y1),
            x2=str(x2),
            y2=str(y2),
            stroke=color,
            **{"stroke-width": str(width)},
        )

    label(
        24, 30, "GLM-5.3   /   AGGREGATED SERVING   •   2 × TP4 GB200", 14, MUTE, "bold"
    )
    label(
        1166,
        30,
        "COLD PREFILL   57,171 FRESH POSITIONS/S PER PAIR",
        14,
        MUTE,
        "bold",
        "end",
    )
    label(24, 73, "One-time restore minus control", 27, INK, "bold")
    label(
        1166,
        70,
        "Higher output rate and lower latency favor the change.",
        16,
        MUTE,
        anchor="end",
    )
    label(24, 119, "Control", weight="bold")
    label(180, 119, "Run IDs", weight="bold")
    line(24, 134, 1166, 134)
    line(24, 223, 1166, 223)
    for i, (a, b) in enumerate(PAIRS):
        y = 158 + 42 * i + 4 * (i // 2)
        label(24, y + 6, "Mooncake" if b.endswith("z") else "Usual Guard")
        label(180, y + 6, f"{a} − {b}")
        for j, (key, title, divisor, limit) in enumerate(METRICS):
            left = 300 + j * 220
            zero = left + 68
            if not i:
                label(left + 102, 119, title, weight="bold", anchor="middle")
                line(zero, 135, zero, 310, MUTE)
            delta = float(contrasts[a, b][key]) / divisor
            assert 0 < abs(delta) < limit
            color = BETTER if (delta > 0) == (j == 0) else WORSE
            line(zero, y, round(zero + 64 * delta / limit, 2), y, color, 10)
            label(
                left + 200,
                y + 6,
                f"{delta:+.2f}".replace("-", "−"),
                16,
                color,
                "bold",
                "end",
            )
    label(
        24,
        332,
        "Each vertical line marks zero. The two contrasts in a block share a single first-restore run.",
        15,
        MUTE,
    )
    return tostring(root, encoding="unicode").replace("><", ">\n<") + "\n"
