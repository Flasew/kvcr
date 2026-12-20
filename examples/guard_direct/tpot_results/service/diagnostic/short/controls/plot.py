# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reproducible SVG plots drawn from the released observations."""

from xml.etree.ElementTree import Element, SubElement, tostring

INK, MUTE, GRID = "#102c40", "#4e6675", "#cbd9e0"
BETTER, WORSE = "#087b70", "#ac571f"


class Canvas:
    def __init__(self, title, height, note):
        self.root = Element(
            "svg",
            xmlns="http://www.w3.org/2000/svg",
            viewBox=f"0 0 1230 {height}",
            width="1230",
            height=str(height),
            role="img",
        )
        SubElement(self.root, "title").text = title
        SubElement(self.root, "rect", width="1230", height=str(height), fill="white")
        self.label(
            24,
            29,
            "GLM-5.3  /  AGGREGATED SERVING    •    2 × TP4 GB200",
            14,
            MUTE,
            True,
        )
        self.label(
            1205,
            29,
            "COLD PREFILL    57,171 FRESH POSITIONS/S PER PAIR",
            14,
            MUTE,
            True,
            "end",
        )
        self.label(24, 70, title, 26, INK, True)
        self.label(24, 100, note, 16, MUTE)
        self.line(24, 151, 1205, 151)

    def label(self, x, y, text, size=16, color=INK, bold=False, anchor="start"):
        attrs = {
            "font-family": "DejaVu Sans,sans-serif",
            "font-size": str(size),
            "font-weight": "bold" if bold else "normal",
            "text-anchor": anchor,
        }
        SubElement(
            self.root, "text", x=str(x), y=str(y), fill=color, **attrs
        ).text = text

    def line(self, x, y, end, stop, width=1, color=GRID):
        SubElement(
            self.root,
            "line",
            x1=str(x),
            x2=str(end),
            y1=str(y),
            y2=str(stop),
            stroke=color,
            **{"stroke-width": str(width)},
        )

    def svg(self):
        return tostring(self.root, encoding="unicode").replace("><", ">\n<") + "\n"


def draw(pairs, order, arm):
    cv = Canvas(
        "Early dispatch, disabled Guard and Mooncake",
        736,
        "Differences are left minus right. Green favors the left run. Higher throughput and lower latency are better.",
    )
    metrics = [
        ("gain_pct", "Output (%)", 1),
        ("median_ms", "Median TPOT", 1),
        ("weighted_ms", "Weighted TPOT", 1),
        ("send99_ms", "Send p99", 1000),
        ("ready99_ms", "Ready p99", 1000),
    ]
    cv.label(24, 136, "Runs", bold=True)
    cv.label(158, 136, "Modes", bold=True)

    def mode(c):
        return {"Early": "E", "Disabled": "D", "Mooncake": "M"}[arm(c)]

    for i, (a, b) in enumerate(order):
        y = 209 + 41 * i + 34 * (i >= 4) + 34 * (i >= 7)
        if i in (0, 4, 7):
            if i:
                cv.line(24, y - 54, 1205, y - 54)
            title = {
                0: "ORIGINAL PAIRS    •    74r → 74z,   75z → 75r,   76z → 76r,   77r → 77z",
                4: "TRIPLET 1    •    78r Early   →   78z Mooncake   →   94r Disabled",
                7: "TRIPLET 2    •    95r Disabled   →   79z Mooncake   →   79r Early",
            }[i]
            cv.label(24, y - 31, title, 14, MUTE, True)
        same = mode(a) == "E" and mode(b) == "D"
        if same:
            SubElement(
                cv.root,
                "rect",
                x="20",
                y=str(y - 19),
                width="1190",
                height="39",
                fill="#eaf3fa",
            )
        cv.label(24, y + 5, a + " − " + b, bold=same)
        cv.label(158, y + 5, mode(a) + " − " + mode(b), bold=same)
        if (a, b) not in pairs:
            cv.label(
                717, y + 5, "Awaiting both client audits", color=MUTE, anchor="middle"
            )
    for j, (key, title, scale) in enumerate(metrics):
        zero = 314 + 190 * j
        cv.label(zero + 34, 136, title, 16, INK, True, "middle")
        peak = max([0.1] + [abs(float(p[key]) / scale) for p in pairs.values()])
        for i, p in enumerate(order):
            if p not in pairs:
                continue
            y = 209 + 41 * i + 34 * (i >= 4) + 34 * (i >= 7)
            value = float(pairs[p][key]) / scale
            color = MUTE if value == 0 else BETTER if (value > 0) == (j == 0) else WORSE
            cv.line(zero, y - 20, zero, y + 20, 1.5, MUTE)
            cv.line(zero, y, zero + round(50 * value / peak, 2), y, 9, color)
            text = f"{value:+.2f}" if abs(value) >= 0.005 else f"{value:+.3f}"
            cv.label(zero + 123, y + 5, text.replace("-", "−"), 16, color, True, "end")
    cv.line(24, 667, 1205, 667)
    cv.label(
        24,
        694,
        "E = early dispatch    •    D = same Guard build, early dispatch disabled    •    M = native Mooncake    •    Blue rows compare E with D.",
        15,
        MUTE,
    )
    cv.label(
        24,
        718,
        "TPOT is in ms per token. TTFT p99 is in seconds. Each column has a separate scale centered on zero.",
        15,
        MUTE,
    )
    return cv.svg()
