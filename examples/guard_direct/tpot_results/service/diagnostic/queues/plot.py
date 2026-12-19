# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Show warmup outcomes and host observations for all completed replays."""

from xml.etree.ElementTree import Element, SubElement, tostring

INK, MUTE, GRID = "#102c40", "#4e6675", "#cbd9e0"
BETTER, WORSE = "#087b70", "#ac571f"
LEFT, RIGHT = "#045f78", "#9b4783"
CASES = ["34z", "34r", "36r", "36z", "37r", "37z", "39r", "38z", "38r"]
PAIRS = [("37r", "37z"), ("38r", "38z"), ("37r", "39r"), ("39r", "37z")]


def render(pairs, host):
    root = Element(
        "svg",
        xmlns="http://www.w3.org/2000/svg",
        width="1140",
        height="661",
        viewBox="0 0 1140 661",
        role="img",
    )
    SubElement(root, "title").text = "Warmup results and CPU waits per replica"
    SubElement(root, "rect", width="1140", height="661", fill="white")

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

    label(
        24, 28, "GLM-5.3   /   AGGREGATED SERVING    •    2 × TP4 GB200", 14, MUTE, True
    )
    label(
        1115,
        28,
        "COLD PREFILL   57,171 FRESH POSITIONS/S PER PAIR",
        14,
        MUTE,
        True,
        "end",
    )
    label(24, 69, "Warmup won one of two throughput comparisons", 25, INK, True)
    label(1115, 68, "Green favors the first run.", 16, BETTER, True, "end")
    label(24, 108, "Guard minus control", bold=True)
    label(256, 108, "Run IDs", bold=True)
    line(24, 119, 1115, 119)
    for j, (metric, title, limit) in enumerate(
        [
            ("gain_pct", "Output rate (%)", 2),
            ("median_ms", "Median TPOT (ms)", 4),
            ("weighted_ms", "Weighted TPOT (ms)", 10),
        ]
    ):
        zero = 465 + 250 * j
        label(zero + 38, 108, title, bold=True, anchor="middle")
        line(zero, 120, zero, 279, 1.5, MUTE)
        for i, pair in enumerate(PAIRS):
            y = 139 + 40 * i
            if j == 0:
                label(
                    24,
                    y + 5,
                    [
                        "Warm − Mooncake",
                        "Warm − Mooncake",
                        "Warm − flag off",
                        "Flag off − Mooncake",
                    ][i],
                )
                label(256, y + 5, " − ".join(pair))
            delta = float(pairs[pair][metric])
            assert abs(delta) < limit
            color = BETTER if (delta > 0) == (j == 0) else WORSE
            line(zero, y, round(zero + 76 * delta / limit, 2), y, 10, color)
            label(
                zero + 148,
                y + 5,
                f"{delta:+.2f}".replace("-", "−"),
                color=color,
                bold=True,
                anchor="end",
            )
    line(24, 199, 1115, 199)
    label(24, 318, "Time off CPU on each replica", 24, INK, True)
    label(
        1115,
        316,
        "All nine runs, including four with timing probes",
        16,
        MUTE,
        False,
        "end",
    )
    label(24, 356, "Study", bold=True)
    label(182, 356, "Run", bold=True)
    label(275, 356, "Stack", bold=True)
    label(559, 356, "Mean per rank (ms)", bold=True, anchor="middle")
    label(848, 356, "Replica 0", 16, LEFT, True, "end")
    label(971, 356, "Replica 1", 16, RIGHT, True, "end")
    label(1113, 356, "Wait samples", 16, INK, True, "end")
    line(24, 368, 1115, 368)
    for i, c in enumerate(CASES):
        y = 385 + i * 28
        if i in (2, 4, 7):
            line(24, y - 14, 1115, y - 14)
        if i in (0, 2, 4, 7):
            label(
                24,
                y + 5,
                {0: "32 queues", 2: "CUPTI", 4: "Warm A", 7: "Warm B"}[i],
                16,
                MUTE,
            )
        label(182, y + 5, c)
        label(
            275,
            y + 5,
            "Mooncake"
            if c.endswith("z")
            else "Guard"
            if i < 4
            else "Flag off"
            if c == "39r"
            else "Warm",
        )
        waits = 0
        for w, color in enumerate((LEFT, RIGHT)):
            row = host[c, str(w)]
            value = float(row["off_ms"])
            assert 0 <= value < 700
            waits += int(row["migration_waits"])
            h = y - 4 + 8 * w
            line(399, h, round(399 + value * 0.48, 2), h, 5, color)
            label(848 + w * 123, y + 5, f"{value:.1f}", 16, color, False, "end")
        label(1113, y + 5, str(waits), 16, INK, waits > 0, "end")
    label(
        24,
        647,
        "Wait samples count slow ranks in Linux page migration across both replicas. Time off CPU excludes runnable delay.",
        15,
        MUTE,
    )
    return tostring(root, encoding="unicode").replace("><", ">\n<") + "\n"
