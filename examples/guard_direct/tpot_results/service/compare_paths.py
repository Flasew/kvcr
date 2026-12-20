# SPDX-License-Identifier: Apache-2.0
"""Rebuild the headline table and plot from the individual paired client results."""

import csv
import statistics as st
import sys
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parent
SOURCES = (
    "joint_queue/endpoints",
    "retest/endpoints",
    "diagnostic/replay/clients",
    "diagnostic/placement/clients",
    "diagnostic/short/controls/clients",
    "diagnostic/combined/clients",
    "diagnostic/actor/readers/endpoints",
    "diagnostic/actor/readers/fresh-endpoints",
)
GROUPS = (
    ("Shared readers", "diagnostic/actor/readers/README.md", 6, 7),
    ("Original Guard R′", "README.md#live-serving-results", 0, 1),
    ("One copy stream", "diagnostic/replay/README.md", 2, "41 42"),
    ("First owner transfer", "diagnostic/replay/README.md", 2, "43 44 45 46"),
    ("Adaptive placement", "diagnostic/placement/README.md", 3, "47 48 49 50"),
    (
        "Early short prefill",
        "diagnostic/short/controls/README.md",
        4,
        "74 75 76 77 78 79",
    ),
    ("Both restore changes", "diagnostic/combined/README.md", 5, "80 81 68 69"),
)
FIELDS = ("output_tok_s", "median_ms", "weighted_ms", "send99_ms", "ready99_ms")


def read(key):
    with (ROOT / (SOURCES[key] + ".csv")).open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len({r["case"] for r in rows})
    for r in rows:
        assert (r["cold_pair_tok_s"], r["outputs"], r["requests"]) == (
            "57171",
            "3161",
            "217",
        )
        assert abs(float(r["output_tok_s"]) * float(r["wall_s"]) - 3161) < 1e-4
    return {r["case"]: r for r in rows}


def summarize(partial):
    groups = []
    for label, link, file, selected in GROUPS:
        rows = read(file)
        if isinstance(selected, int):
            more = read(selected)
            assert rows.keys().isdisjoint(more)
            rows.update(more)
            ids = [k[:-1] for k in rows if k.endswith("r")]
            assert len(ids) == (24 if file == 0 else 6)
        else:
            ids = selected.split()
        pairs = []
        for p in ids:
            if partial and (p + "r" not in rows or p + "z" not in rows):
                continue
            pairs.append((rows[p + "r"], rows[p + "z"]))
        assert pairs
        a, b = zip(*pairs)
        rates = [st.mean(float(r["output_tok_s"]) for r in arm) for arm in (a, b)]
        delta = {
            k: [
                (float(g[k]) - float(m[k])) / (1000 if "99" in k else 1)
                for g, m in pairs
            ]
            for k in FIELDS
        }
        groups.append((label, link, rates, delta))
    return groups


def table(groups):
    out = [
        "| Guard path | Cold prefill/s | Wins | Guard tok/s | Mooncake tok/s | Δ tok/s | Δ median ms | Δ weighted ms | Δ send p99 s | Δ ready p99 s |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, link, rates, d in groups:
        v = d["output_tok_s"]
        cols = [
            f"[{label}]({link})",
            "57,171",
            f"{sum(t > 0 for t in v)}/{len(v)}",
            *(f"{t:.2f}" for t in rates),
        ]
        cols.extend(
            (f"{st.mean(d[k]):+.3f}" if "99" in k else f"{st.mean(d[k]):+.2f}").replace(
                "-", "−"
            )
            for k in FIELDS
        )
        out.append("| " + " | ".join(cols) + " |")
    return "\n".join(out)


def chart(groups):
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1220" height="637" viewBox="0 0 1220 637" role="img">',
        "<title>Paired effects of changes to the Guard restore path</title>",
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="Arial, Helvetica, sans-serif" fill="#132e43">',
    ]

    def text(x, y, s, size=15, weight=400, anchor="start", color="#132e43"):
        out.append(
            f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" fill="{color}">{escape(s)}</text>'
        )

    def line(x, y, x2, y2, c, width=1):
        out.append(
            f'<path d="M{x:.2f} {y:.2f}L{x2:.2f} {y2:.2f}" stroke="{c}" stroke-width="{width}"/>'
        )

    text(22, 35, "Guard minus Mooncake in matched live replays", 25, 700)
    text(
        22,
        64,
        "GLM-5.3  /  Two TP4 GB200 replicas  /  Same scheduler and router  /  Cold reference 57,171 fresh positions/s",
        16,
    )
    for i, (label, _, rates, d) in enumerate(groups):
        y = 164 + i * 57
        if i % 2 == 0:
            out.append(
                f'<rect x="10" y="{y - 25}" width="1200" height="51" fill="#f2f6fa"/>'
            )
        text(22, y - 1, label, 16, 600)
        text(22, y + 18, f"{len(d['output_tok_s'])} pairs", 13, 400, color="#536f84")
    for j, (k, title, limit) in enumerate(
        (
            ("output_tok_s", "Output tokens/s", 10),
            ("weighted_ms", "Weighted TPOT (ms)", 16),
            ("send99_ms", "Send TTFT p99 (s)", 3),
            ("ready99_ms", "Ready TTFT p99 (s)", 1.5),
        )
    ):
        center = 345 + j * 244
        limit = max(limit, max(abs(t) for *_, d in groups for t in d[k]))
        text(center, 103, title, 17, 700, "middle")
        text(
            center,
            124,
            "Higher is better →" if not j else "← Lower is better",
            14,
            400,
            "middle",
            "#47637d",
        )
        for t in (-limit, 0, limit):
            x = center + 100 * t / limit
            line(
                x,
                139,
                x,
                531,
                "#869cae" if not t else "#d1dce4",
                1.25 if not t else 0.8,
            )
            text(x, 554, f"{t:+.1f}" if t else "0", 14, 400, "middle")
        for i, (_, __, ___, d) in enumerate(groups):
            y = 164 + i * 57
            vals = sorted(d[k])
            for m, v in enumerate(vals):
                x = center + 100 * v / limit
                h = y + ((m * 3 % 7) - 3) * 4
                out.append(
                    f'<circle cx="{x:.2f}" cy="{h:.2f}" r="4.1" fill="#6482a0" opacity="0.72"/>'
                )
            x = center + 100 * st.mean(vals) / limit
            out.append(
                f'<path d="M{x:.2f} {y - 9}l9 9 -9 9 -9 -9Z" fill="#046862" stroke="white" stroke-width="1.6"/>'
            )
    out.append('<circle cx="29" cy="593" r="5" fill="#6482a0"/>')
    text(43, 598, "Individual pair", 16)
    out.append('<path d="M187 584l9 9 -9 9 -9 -9Z" fill="#046862"/>')
    text(205, 598, "Mean within each row", 16)
    text(
        22,
        624,
        "Compare each stack with its own control. Different rounds can assign different requests to each replica.",
        14,
        400,
        color="#47637d",
    )
    out.append("</g></svg>")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    assert __debug__
    partial = "--partial" in sys.argv
    results = summarize(partial)
    summary = table(results)
    figure = chart(results)
    print(summary)
    if "--write" in sys.argv:
        assert not partial
        (ROOT / "paths.svg").write_text(figure)
    elif not partial:
        assert (ROOT / "paths.svg").read_text() == figure
        assert summary in (ROOT / "README.md").read_text()
