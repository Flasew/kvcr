# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Plot median differences in FULL graph duration and time outside the graph."""

from xml.etree.ElementTree import Element, SubElement, tostring

INK, MUTE, GRID = "#102c40", "#4e6675", "#cbd9e0"
INSIDE, OUTSIDE = "#045f78", "#b24c1c"
LABELS = {
    ("31r", "31z"): "Deferred − Mooncake",
    ("32r", "31z"): "Usual − Mooncake",
    ("31r", "32r"): "Deferred − usual",
    ("33r", "33z"): "First restore − Mooncake",
}


def render(rows):
    root = Element(
        "svg",
        xmlns="http://www.w3.org/2000/svg",
        width="1190",
        height="368",
        viewBox="0 0 1190 368",
        role="img",
    )
    SubElement(
        root, "title"
    ).text = "Median paired device time inside and outside the graph"
    SubElement(root, "rect", width="1190", height="368", fill="white")

    def text(x, y, value, size=16, color=INK, weight="normal", anchor="start"):
        attrs = {
            "font-family": "DejaVu Sans,sans-serif",
            "font-size": str(size),
            "font-weight": weight,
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

    text(
        26,
        30,
        "GLM-5.3   /   INSTRUMENTED DECODE    •    2 × TP4 GB200",
        14,
        MUTE,
        "bold",
    )
    text(
        1163,
        30,
        "COLD PREFILL   57,171 FRESH POSITIONS/S PER PAIR",
        14,
        MUTE,
        "bold",
        "end",
    )
    text(26, 70, "Where does the extra time fall?", 26, INK, "bold")
    text(
        1163,
        69,
        "Median paired difference (µs)    •    Positive means the first run took longer.",
        16,
        MUTE,
        anchor="end",
    )
    text(26, 140, "Comparison", 17, INK, "bold")
    for j, (subset, title) in enumerate(
        [("all", "All matches"), ("separated", "Separated from prefill and restores")]
    ):
        left = 300 + 443 * j
        text(left + 195, 107, title, 17, INK, "bold", "middle")
        for x, label, color in [
            (17, "n", MUTE),
            (310, "Inside", INSIDE),
            (393, "Outside", OUTSIDE),
        ]:
            text(left + x, 140, label, 15, color, "bold", "end")
        zero = left + 106
        for delta in (-100, 0, 100, 200):
            x = zero + delta * 0.55
            text(x, 140, str(delta).replace("-", "−"), 14, MUTE, anchor="middle")
            line(x, 153, x, 323, 1.5 if delta == 0 else 1, MUTE if delta == 0 else GRID)
        for i, pair in enumerate(LABELS):
            y = 177 + i * 42
            row = rows[*pair, subset, "none"]
            if j == 0:
                text(26, y + 5, LABELS[pair])
            text(left + 17, y + 5, str(row["pairs"]), 16, MUTE, anchor="end")
            for key, offset, x, color in [
                ("graph", -6, 310, INSIDE),
                ("outside_graph", 6, 393, OUTSIDE),
            ]:
                value = 1000 * row[f"delta_{key}_ms"]
                assert -125 < value < 260
                end = round(zero + 0.55 * value, 2)
                line(zero, y + offset, end, y + offset, 3, color)
                SubElement(
                    root, "circle", cx=str(end), cy=str(y + offset), r="4", fill=color
                )
                number = f"{value:+.0f}" if abs(value) >= 0.5 else f"{value:+.1f}"
                text(
                    left + x, y + 5, number.replace("-", "−"), 16, color, "bold", "end"
                )
    line(24, 152, 1163, 152)
    line(24, 282, 1163, 282)
    text(
        26,
        352,
        "Both panels use the same scale. Each comparison selects its own matched steps. The final row uses a separate Mooncake run.",
        15,
        MUTE,
    )
    return tostring(root, encoding="unicode").replace("><", ">\n<") + "\n"
