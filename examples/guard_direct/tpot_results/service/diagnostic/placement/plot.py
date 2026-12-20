# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reproducible SVG plots drawn from the released observations."""

from xml.etree.ElementTree import Element, SubElement, tostring

INK, MUTE, GRID = "#102c40", "#4e6675", "#cbd9e0"
BETTER, WORSE = "#087b70", "#ac571f"
REPLICAS = ["#116da8", "#b55018"]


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


def outcomes(pairs, order):
    cv = Canvas(
        "Guard placement versus matched controls",
        545,
        "Differences are left minus right. Green favors the left run. Higher output and lower latency are better.",
    )
    metrics = [
        ("gain_pct", "Output (%)", 1),
        ("median_ms", "Median TPOT", 1),
        ("weighted_ms", "Weighted TPOT", 1),
        ("send99_ms", "Send p99", 1000),
        ("ready99_ms", "Ready p99", 1000),
    ]
    cv.label(24, 136, "Left − right", bold=True)
    cv.label(161, 136, "Modes", bold=True)
    for i, (a, b) in enumerate(order):
        y = 171 + 40 * i
        mode = lambda c: "M" if c.endswith("z") else "L" if c in ["90r", "91r"] else "A"
        cv.label(24, y + 6, f"{a} − {b}")
        cv.label(161, y + 6, f"{mode(a)} − {mode(b)}")
        if i in (2, 5):
            cv.line(24, y - 20, 1205, y - 20)
        if (a, b) not in pairs:
            cv.label(731, y + 6, "Awaiting client audits", color=MUTE, anchor="middle")
    for j, (key, title, scale) in enumerate(metrics):
        zero = 330 + 188 * j
        cv.label(zero + 34, 136, title, 16, INK, True, "middle")
        peak = max([0.1] + [abs(float(r[key]) / scale) for r in pairs.values()])
        for i, pair in enumerate(order):
            if pair not in pairs:
                continue
            y = 171 + 40 * i
            cv.line(zero, y - 19, zero, y + 19, 1.5, MUTE)
            value = float(pairs[pair][key]) / scale
            color = MUTE if value == 0 else BETTER if (value > 0) == (j == 0) else WORSE
            cv.line(zero, y, zero + round(value / peak * 49, 2), y, 9, color)
            text = f"{value:+.2f}" if abs(value) >= 0.005 else f"{value:+.3f}"
            cv.label(zero + 121, y + 6, text.replace("-", "−"), 16, color, True, "end")
    cv.line(24, 471, 1205, 471)
    cv.label(
        24,
        500,
        "A = adaptive Guard    •    L = explicit local Guard    •    M = Mooncake    •    TPOT in ms per token    •    TTFT p99 in seconds",
        15,
        MUTE,
    )
    cv.label(
        24,
        525,
        "Each column has its own scale centered on zero. Each triplet uses one shared Mooncake control.",
        15,
        MUTE,
    )
    return cv.svg()


def tradeoff(obs, order):
    cv = Canvas(
        "Host waits and transfer costs by replica",
        710,
        "A moved replica allocates all four host pools on NUMA node 0. Earlier runs 41–46 used different delivery code.",
    )
    cv.label(957, 68, "Replica 0", 17, REPLICAS[0], True)
    cv.label(1087, 68, "Replica 1", 17, REPLICAS[1], True)
    cv.label(24, 136, "Run", bold=True)
    cv.label(79, 136, "Mode", bold=True)
    cv.label(216, 136, "Moved", bold=True)
    metrics = [
        ("service_wait_bins", "Wait bins", 0),
        ("service_fail", "Failed moves", 0),
        ("gated_us_page", "H2D µs/page", 1),
        ("fill_ratio_23_over_01", "D2H ratio", 2),
    ]
    names = {
        "one_stream": "One stream",
        "first_restore": "First restore",
        "adaptive": "Adaptive",
        "local": "Fixed local",
    }
    for i, c in enumerate(order):
        y = 171 + 40 * i
        if i in (2, 6, 8):
            cv.line(24, y - 20, 1205, y - 20)
        cv.label(24, y + 6, c)
        if (c, "0") not in obs:
            cv.label(
                634, y + 6, "Awaiting placement audit", color=MUTE, anchor="middle"
            )
            continue
        cv.label(79, y + 6, names[obs[c, "0"]["arm"]])
        moved = ", ".join("R" + w for w in "01" if obs[c, w]["moved"] == "1")
        cv.label(216, y + 6, moved or "none", 16, INK, bool(moved))
    for j, (key, title, digits) in enumerate(metrics):
        x = 304 + 230 * j
        cv.label(x + 102, 136, title, 16, INK, True, "middle")
        peak = max([1.0] + [float(r[key]) for r in obs.values() if r[key]])
        for i, c in enumerate(order):
            if (c, "0") not in obs:
                continue
            y = 171 + 40 * i
            for w, color in enumerate(REPLICAS):
                raw = obs[c, str(w)][key]
                point = y - 8 if w == 0 else y + 8
                cv.line(x, point, x + 104, point, 2, GRID)
                if raw:
                    v = float(raw)
                    at = x + round(104 * v / peak, 2)
                    cv.line(x, point, at, point, 4, color)
                    SubElement(
                        cv.root, "circle", cx=str(at), cy=str(point), r="4", fill=color
                    )
                value = f"{float(raw):,.{digits}f}" if raw else "—"
                cv.label(x + 202, point + 5, value, 14, color, True, "end")
    cv.line(24, 631, 1205, 631)
    cv.label(
        24,
        660,
        "Upper line = replica 0. Lower line = replica 1. Scales start at zero and vary by column. A dash means unavailable.",
        15,
        MUTE,
    )
    cv.label(
        24,
        686,
        "Waits and node-wide failed moves cover service only. H2D uses gated restores. D2H compares ranks 2–3 with ranks 0–1.",
        15,
        MUTE,
    )
    return cv.svg()
