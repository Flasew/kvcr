# SPDX-License-Identifier: Apache-2.0
"""Compare the same captured decode shapes without and with private DMA."""

import math
import sys
from pathlib import Path

from check import CASES, SHAPES, load, summarize


def chart(data):
    drawing = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 595" width="1080" height="595">',
        '<rect width="1080" height="595" fill="#ffffff"/>',
        '<g font-family="Arial, DejaVu Sans, sans-serif">',
    ]
    ink = "#182f46"
    blue = "#0d64aa"
    teal = "#04745f"
    rust = "#a94919"

    def text(x, y, s, size=16, anchor="start", color=ink, weight=400):
        drawing.append(
            f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" font-size="{size}" font-weight="{weight}" fill="{color}">{s}</text>'
        )

    def line(x, y, x1, y1, color="#d1dce7", weight=1):
        drawing.append(
            f'<path d="M{x:.1f} {y:.1f}L{x1:.1f} {y1:.1f}" stroke="{color}" stroke-width="{weight}"/>'
        )

    text(24, 34, "Decode graph timing at fixed inputs and batch shapes", 25, weight=700)
    text(
        24,
        61,
        "GLM-5.3   /   Two TP4 replicas   /   Synthetic histories   /   Cold prefill reference 57,171 positions/s",
        16,
    )
    text(22, 116, "Rows", 15, weight=700)
    text(92, 116, "History", 15, weight=700)
    for i, (n, h) in enumerate(SHAPES):
        y = 166 + i * 52
        if i % 2 == 0:
            drawing.append(
                f'<rect x="12" y="{y - 24}" width="1056" height="49" fill="#eff5f9"/>'
            )
        text(46, y + 5, n, 16, "middle", weight=700)
        text(153, y + 5, f"{h:,}", 16, "end")
    for col, (title, color, subtitle) in enumerate(
        [
            ("Guard − Mooncake", blue, "No extra copy"),
            ("Guard", teal, "With copy − no copy"),
            ("Mooncake", rust, "With copy − no copy"),
        ]
    ):
        x = 315 + 294 * col
        text(x, 100, title, 17, "middle", color, 700)
        text(x, 122, subtitle, 15, "middle")

        def cost(rep, s, col=col):
            if col == 0:
                return data["71r", rep, s, 0] - data["71z", rep, s, 0]
            arm = CASES[col - 1]
            return data[arm, rep, s, 1] - data[arm, rep, s, 0]

        peak = max(50, max(abs(cost(r, i)) for i in range(6) for r in range(2)))
        bound = math.ceil(peak / 50) * 50
        for t in (-1, 0, 1):
            xx = x + t * 114
            line(
                xx,
                140,
                xx,
                451,
                "#9db1c4" if t == 0 else "#d2e0ea",
                1.6 if t == 0 else 1,
            )
            text(xx, 474, ("0" if t == 0 else f"{t * bound:+d}"), 14, "middle")
        for i in range(6):
            y = 166 + 52 * i
            one, two = [x + 114 * cost(j, i) / bound for j in (0, 1)]
            line(one, y - 6, two, y + 6, "#94aec1", 2)
            drawing.append(
                f'<circle cx="{one:.1f}" cy="{y - 6}" r="5" fill="{color}"/>'
            )
            drawing.append(
                f'<rect x="{two - 5:.1f}" y="{y + 1}" width="10" height="10" fill="white" stroke="{color}" stroke-width="2"/>'
            )
        text(x, 496, "Difference in µs", 14, "middle")
    drawing.extend(
        [
            f'<circle cx="28" cy="526" r="5" fill="{ink}"/>',
            f'<rect x="141" y="521" width="10" height="10" fill="white" stroke="{ink}" stroke-width="2"/>',
        ]
    )
    text(42, 532, "Replica 0", 16)
    text(161, 532, "Replica 1", 16)
    text(303, 532, "Positive values mean a longer graph. Panel scales can differ.", 16)
    text(
        22,
        562,
        "Each point uses median TP4 timing across 20 repeats. The extra copy writes private scratch memory.",
        15,
    )
    text(
        22,
        583,
        "Each replica runs Guard first. Timing differences include execution order and model initialization.",
        15,
    )
    drawing.append("</g></svg>")
    return "\n".join(drawing) + "\n"


if __name__ == "__main__":
    out = Path(__file__).resolve().with_name("shape.svg")
    content = chart(summarize({c: load(c) for c in CASES}))
    if "--write" in sys.argv:
        out.write_text(content)
    else:
        assert out.read_text() == content
