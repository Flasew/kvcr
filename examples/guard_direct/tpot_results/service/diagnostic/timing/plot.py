# SPDX-License-Identifier: Apache-2.0
"""Render the instrumented pairs. The components in each row add up to wall time."""

import sys

from check import METRICS, PAIRS, D, load


def figure(s):
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1070" height="505" viewBox="0 0 1070 505" role="img" aria-label="Clock decomposition for six instrumented same-scheduler pairs.">',
        '<rect width="1070" height="505" fill="#fff"/><g font-family="DejaVu Sans,sans-serif" fill="#17314b">',
    ]

    def text(x, y, what, size=16, weight=400, anchor="start"):
        out.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{what}</text>'
        )

    text(22, 32, "Which part of the run changed?", 24, 700)
    text(
        22,
        59,
        "Guard minus Mooncake in milliseconds   /   Two TP4 replicas   /   57,171 fresh positions/s cold reference",
    )
    text(22, 101, "Pair", 16, 700)
    for j, label in enumerate(
        ("FULL graph", "Rest of FULL", "Other steps", "Between", "Residual", "Wall Δ")
    ):
        x = 210 + 150 * j
        text(x, 101, label, 16, 700, "middle")
    colors = ["#127b73", "#ae4a25"]
    for i, (a, b) in enumerate(PAIRS):
        y = 142 + 51 * i
        if i == len(PAIRS) - 1:
            out.append(
                f'<rect x="8" y="{y - 23}" width="1054" height="48" fill="#eff5fb"/>'
            )
        text(22, y + 5, a + " − " + b, 15, 700)
        for j, k in enumerate((*METRICS, "elapsed")):
            x = 210 + 150 * j
            value = s[a][k] - s[b][k]
            assert abs(value) < 450
            left = x + min(0, value) * 0.155
            color = colors[int(value > 0)]
            out.append(
                f'<rect x="{left:.2f}" y="{y + 6}" width="{abs(value) * 0.155:.2f}" height="9" rx="2" fill="{color}"/>'
            )
            out.append(
                f'<path d="M{x},{y + 3}v15" stroke="#54677c" stroke-width="1.2"/>'
            )
            text(x, y - 2, f"{value:+.1f}", 16, 700 if j == 5 else 400, "middle")
    for j, msg in enumerate(("Guard faster", "Guard slower")):
        x = 22 + 193 * j
        out.append(f'<rect x="{x}" y="442" width="14" height="12" fill="{colors[j]}"/>')
        text(x + 23, 453, msg, 16)
    text(412, 453, "Each bar uses the same scale. Residual closes the wall clock.", 16)
    text(
        22,
        486,
        "Instrumented runs only. The first two comparisons use the same Mooncake client. The 36 pair used CUPTI.",
        15,
    )
    return "\n".join(out + ["</g></svg>", ""])


if __name__ == "__main__":
    assert __debug__
    s, _ = load()
    chart = figure(s)
    p = D / "parts.svg"
    if "--write" in sys.argv:
        p.write_text(chart)
    else:
        assert chart == p.read_text()
