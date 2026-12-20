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


def render(pairs, stats, order):
    cv = Canvas(
        "Early dispatch Guard minus Mooncake",
        734,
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
    for i, c in enumerate(order):
        y = 174 + i * 42
        cv.label(24, y + 5, c + " − " + c[:2] + "z")
        if c not in pairs:
            cv.label(681, y + 5, "Pair pending", color=MUTE, anchor="middle")
    for j, (k, title, scale) in enumerate(metrics):
        x = 249 + 202 * j
        cv.label(x + 32, 136, title, 16, INK, True, "middle")
        peak = max([0.1] + [abs(float(p[k]) / scale) for p in pairs.values()])
        for i, (c, r) in enumerate(pairs.items()):
            y = 174 + 42 * i
            v = float(r[k]) / scale
            cv.line(x, y - 20, x, y + 20, 1.5, MUTE)
            color = MUTE if v == 0 else BETTER if (v > 0) == (j == 0) else WORSE
            cv.line(x, y, x + round(55 * v / peak, 2), y, 10, color)
            number = f"{v:+.2f}" if abs(v) >= 0.005 else f"{v:+.3f}"
            cv.label(x + 127, y + 6, number.replace("-", "−"), 16, color, True, "end")
    cv.line(24, 322, 1205, 322)
    cv.label(24, 357, "Eligible restore timing on Guard", 24, INK, True)
    cv.label(
        24,
        385,
        "Earlier R′ runs provide historical context. Overhang sums positive cleanup offsets and divides by all replica runs.",
        16,
        MUTE,
    )
    for x, title in [
        (24, "Run"),
        (214, "Late / all"),
        (367, "Late fraction"),
        (680, "Overhang ms/replica"),
        (969, "Median retirement ms"),
    ]:
        cv.label(x, 422, title, bold=True)
    cv.line(24, 435, 1205, 435)
    peak = max([1.0] + [r["positive"] for r in stats.values()])
    for i, key in enumerate(["R′ archive", *order, "Early dispatch"]):
        y = 455 + i * 38
        color = MUTE if i == 0 else "#116da8"
        if i in (1, 5):
            cv.line(24, y - 19, 1205, y - 19)
        cv.label(24, y + 6, key, 16, INK, i in (0, 5))
        if key not in stats:
            cv.label(681, y + 6, "Timing pending", color=MUTE, anchor="middle")
            continue
        r = stats[key]
        cv.label(297, y + 6, f"{r['late']} / {r['batches']}", 16, color, True, "end")
        frac = r["late"] / r["batches"] if r["batches"] else None
        for x, v, ratio in [(367, frac, 1), (680, r["positive"], peak)]:
            if v is not None:
                cv.line(x, y, x + 150, y, 9, "#e5ecf0")
                cv.line(x, y, x + round(150 * v / ratio, 2), y, 9, color)
            text = "—" if v is None else (f"{100 * v:.1f}%" if x == 367 else f"{v:.2f}")
            cv.label(x + 230, y + 6, text, 16, color, True, "end")
        duration = "—" if r["retirement"] is None else f"{r['retirement']:.2f}"
        cv.label(1158, y + 6, duration, 16, color, True, "end")
    cv.line(24, 665, 1205, 665)
    cv.label(
        24,
        693,
        "Each column uses its own scale. The early dispatch row combines the completed Guard runs above.",
        15,
        MUTE,
    )
    cv.label(
        24,
        716,
        "A batch is late when its last rank finishes cleanup after the scheduler observes retirement. Overhang can overlap other work.",
        15,
        MUTE,
    )
    return cv.svg()
