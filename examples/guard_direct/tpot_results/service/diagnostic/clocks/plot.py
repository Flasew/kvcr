# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Draw paired medians with and without the uninterrupted-clock filter."""

import csv
from pathlib import Path
from xml.etree.ElementTree import Element, SubElement, tostring

ROOT = Path(__file__).resolve().parent
INK, GRAY, BLUE, ORANGE = "#0b3042", "#486474", "#116aa4", "#aa4e14"


def render(rows):
    svg = Element(
        "svg",
        xmlns="http://www.w3.org/2000/svg",
        width="1220",
        height="838",
        viewBox="0 0 1220 838",
        role="img",
    )
    SubElement(
        svg, "title"
    ).text = "Isolated decode gap on the twenty Mooncake pairs with GPU clock telemetry"
    SubElement(svg, "rect", width="1220", height="838", fill="white")

    def label(x, y, s, size=15, color=INK, bold=False, end=False):
        kw = {
            "font-family": "DejaVu Sans,sans-serif",
            "font-size": str(size),
            "font-weight": "bold" if bold else "normal",
            "text-anchor": "end" if end else "start",
        }
        SubElement(svg, "text", x=str(x), y=str(y), fill=color, **kw).text = s

    def line(x, y, u, v, c):
        SubElement(svg, "line", x1=str(x), y1=str(y), x2=str(u), y2=str(v), stroke=c)

    def point(x, y, c):
        SubElement(svg, "circle", cx=str(x), cy=str(y), r="5", fill=c)

    def xcoord(x):
        return round(437 + 0.18 * x, 1)

    label(
        24,
        29,
        "GLM-5.3    •    AGGREGATED SERVING    •    2 × TP4 GB200",
        15,
        GRAY,
        True,
    )
    label(
        1194,
        29,
        "COLD PREFILL    57,171 FRESH POSITIONS/S PER PAIR",
        15,
        GRAY,
        True,
        True,
    )
    label(24, 68, "Isolated decode time, Guard minus Mooncake (µs)", 27, INK, True)
    label(
        24,
        96,
        "Positive values mean Guard is slower. Each row is a median within one matched replay pair.",
        16,
        GRAY,
    )
    point(30, 124, BLUE)
    label(48, 129, "All matched intervals", 15, BLUE, True)
    point(305, 124, ORANGE)
    label(
        323,
        129,
        "Subset with no sampled clock dip in either worker during service",
        15,
        ORANGE,
        True,
    )
    label(24, 165, "Guard setting", bold=True)
    label(213, 165, "Run", bold=True)
    for t in [-500, 0, 500, 1000, 1500]:
        x = xcoord(t)
        line(x, 176, x, 777, GRAY if t == 0 else "#d8e2e7")
        label(x + 8, 165, str(t).replace("-", "−"), 14, GRAY, end=True)
    for x, h in [
        (855, "All"),
        (939, "Subset"),
        (1061, "n all / subset"),
        (1193, "Model µs"),
    ]:
        label(x, 165, h, 15, INK, True, True)
    group = None
    for i, r in enumerate(rows):
        y = 191 + 30 * i
        if group != r["study"]:
            group = r["study"]
            line(24, y - 15, 1195, y - 15, "#b8cbd4")
            label(24, y + 5, group, 15, INK, True)
        label(213, y + 5, r["case"] + " / " + r["control"])
        raw = float(r["gap_us"])
        fixed = float(r["whole_service_fixed_us"])
        line(xcoord(raw), y - 3, xcoord(fixed), y + 3, GRAY)
        point(xcoord(raw), y - 3, BLUE)
        point(xcoord(fixed), y + 3, ORANGE)
        for x, v, c in [(855, raw, BLUE), (939, fixed, ORANGE)]:
            label(x, y + 5, f"{v:+.0f}".replace("-", "−"), 15, c, True, True)
        label(
            1061, y + 5, r["matches"] + " / " + r["stable_matches"], 15, GRAY, end=True
        )
        label(
            1193,
            y + 5,
            f"{float(r['clock_model_us']):.1f}".replace("-", "−"),
            15,
            GRAY,
            end=True,
        )
    line(24, 777, 1195, 777, "#b8cbd4")
    label(
        24,
        802,
        "The model scales time inversely with the worker's mean sampled SM clock. It assumes identical work across both runs.",
        15,
        GRAY,
    )
    label(
        24,
        825,
        "Samples are about 250 ms apart. Short drops can go unseen. Filtering changes the interval mix.",
        15,
        GRAY,
    )
    return tostring(svg, encoding="unicode").replace("><", ">\n<") + "\n"


if __name__ == "__main__":
    with (ROOT / "pairs.csv").open(encoding="utf-8") as fp:
        rows = [
            r
            for r in csv.DictReader(fp)
            if r["control"].endswith("z") and r["clock_model_us"]
        ]
    assert len(rows) == 20 and sum(int(r["stable_matches"]) for r in rows) == 292
    (ROOT / "clocks.svg").write_text(render(rows), encoding="utf-8")
