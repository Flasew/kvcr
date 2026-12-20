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


def draw(pairs, dispatches, first, order):
    cv = Canvas(
        "Combined Guard minus Mooncake",
        718,
        "Green favors Guard. Higher output and lower latency are better. TPOT is in ms per token and TTFT p99 in seconds.",
    )
    cv.label(24, 136, "Matched runs", bold=True)
    metrics = [
        ("gain_pct", "Output (%)", 1),
        ("median_ms", "Median TPOT", 1),
        ("weighted_ms", "Weighted TPOT", 1),
        ("send99_ms", "Send p99", 1000),
        ("ready99_ms", "Ready p99", 1000),
    ]
    for i, (a, b) in enumerate(order):
        y = 174 + i * 42
        cv.label(24, y + 5, a + " − " + b)
        if (a, b) not in pairs:
            cv.label(681, y + 5, "Pair pending", color=MUTE, anchor="middle")
    for j, (k, title, scale) in enumerate(metrics):
        x = 249 + 202 * j
        cv.label(x + 32, 136, title, 16, INK, True, "middle")
        peak = max([0.1] + [abs(float(p[k]) / scale) for p in pairs.values()])
        for i, r in enumerate(pairs.values()):
            y = 174 + 42 * i
            v = float(r[k]) / scale
            cv.line(x, y - 20, x, y + 20, 1.5, MUTE)
            color = MUTE if v == 0 else BETTER if (v > 0) == (j == 0) else WORSE
            cv.line(x, y, x + round(55 * v / peak, 2), y, 10, color)
            number = f"{v:+.2f}" if abs(v) >= 0.005 else f"{v:+.3f}"
            cv.label(x + 127, y + 6, number.replace("-", "−"), 16, color, True, "end")
    cv.line(24, 322, 1205, 322)
    cv.label(24, 357, "Owner transfer tails and short-prefill cleanups", 24, INK, True)
    cv.label(
        24,
        385,
        "Each Guard replica uses the owner route once. The two right columns count jobs across both replicas.",
        16,
        MUTE,
    )
    for x, title in [
        (24, "Run"),
        (152, "Replica 0 tail (ms)"),
        (440, "Replica 1 tail (ms)"),
        (737, "Early / eligible"),
        (989, "Late / eligible"),
    ]:
        cv.label(x, 422, title, bold=True)
    cv.line(24, 435, 1205, 435)
    peak = max([1.0] + [float(r["post_forward_tail_ms"]) for r in first.values()])
    for i, (key, _) in enumerate(order):
        y = 459 + i * 47
        cv.label(24, y + 6, key, 16, INK, True)
        if key not in dispatches:
            cv.label(681, y + 6, "Timing pending", color=MUTE, anchor="middle")
            continue
        r = dispatches[key]
        for x, w in [(152, "0"), (440, "1")]:
            v = float(first[key, w]["post_forward_tail_ms"])
            color = "#116da8"
            cv.line(x, y, x + 135, y, 8, "#e5ecf0")
            cv.line(x, y, x + round(135 * v / peak, 2), y, 8, color)
            cv.label(x + 217, y + 6, f"{v:.2f}", 16, color, True, "end")
        for x, k in [(737, "early"), (989, "late")]:
            den = r["eligible"]
            color = "#116da8" if k == "early" else WORSE if r["late"] else BETTER
            if den:
                cv.line(x, y, x + 95, y, 8, "#e5ecf0")
                cv.line(x, y, x + round(95 * r[k] / den, 2), y, 8, color)
            cv.label(
                x + 185,
                y + 6,
                f"{r[k]} / {den}",
                16,
                color if den else MUTE,
                True,
                "end",
            )
    cv.line(24, 629, 1205, 629)
    cv.label(
        24,
        657,
        "Tail starts when all ranks are forward-ready and ends at final cleanup. Late jobs finish after the scheduler observes retirement.",
        15,
        MUTE,
    )
    cv.label(
        24,
        685,
        "Both replica tails use one scale. The upper columns have separate scales centered on zero.",
        15,
        MUTE,
    )
    return cv.svg()
