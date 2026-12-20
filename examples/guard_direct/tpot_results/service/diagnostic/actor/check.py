# SPDX-License-Identifier: Apache-2.0
"""Recalculate order effects, validate receipts and render the dot plot."""

import csv
import math
import sys
from pathlib import Path
from statistics import mean, median

D = Path(__file__).resolve().parent
R = D.parents[1]
ORIGINAL = "Original Guard R′"


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def load():
    pairs = {
        (r["case"], r["control"]): r
        for r in read(D.parent / "clocks" / "pairs.csv")
        if r["control"].endswith("z")
    }
    t = {r["case"]: 3161000 / float(r["wall_ms"]) for r in read(R / "account.csv")}
    data = read(D / "ordering.csv")
    assert len(pairs) == len(data) == 44
    seen = set()
    for row in data:
        key = row["case"], row["control"]
        source = pairs[key]
        assert key not in seen
        seen.add(key)
        assert source["study"] == row["study"]
        assert source["cold_pair_tok_s"] == row["cold_pair_tok_s"] == "57171"
        assert int(row["steps"]) == int(source["matches"]) > 0
        assert row["order"] in ("RZ", "ZR")
        assert row["guard_cache"] == row["moon_cache"] == "warm+warm"
        assert row["guard_minus_moon_us"] == source["gap_us"]
        assert math.isclose(
            float(row["rate_delta"]), t[key[0]] - t[key[1]], abs_tol=1e-6
        )
    return data


def groups(data):
    for name in ("Original Guard", "All variants including original"):
        for k, label in (("RZ", "Guard"), ("ZR", "Mooncake")):
            s = [
                r
                for r in data
                if r["order"] == k
                and (name.startswith("All") or r["study"] == ORIGINAL)
            ]
            assert len(s) == (12 if name == "Original Guard" else 22)
            yield name, label, s


def table(data):
    lines = [
        "| Comparison | First stack | Cold prefill/s | Pairs | Longer Guard steps | Median gap µs | Mean output Δ tok/s |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, label, s in groups(data):
        vals = [float(r["guard_minus_moon_us"]) for r in s]
        rate = mean(float(r["rate_delta"]) for r in s)
        lines.append(
            f"| {name} | {label} | 57,171 | {len(s)} | {sum(x > 0 for x in vals)} | {median(vals):+.1f} | {rate:+.2f} |"
        )
    return "\n".join(lines)


def chart(data):
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="990" height="324" viewBox="0 0 990 324" role="img" aria-label="Guard took longer regardless of stack order in 24 original baseline pairs.">',
        '<rect width="990" height="324" fill="white"/><g font-family="DejaVu Sans, sans-serif" fill="#17314b">',
    ]

    def label(x, y, s, size=16, anchor="start", bold=400):
        out.append(
            f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" font-weight="{bold}">{s}</text>'
        )

    label(
        24,
        36,
        "Isolated decode steps took longer on Guard in both orders",
        25,
        bold=700,
    )
    label(
        24,
        64,
        "Original Guard on two TP4 replicas   /   24 pairs   /   Cold prefill reference 57,171 fresh positions/s",
        16,
    )
    first = list(groups(data))[:2]
    bound = 100 * math.ceil(
        max(float(r["guard_minus_moon_us"]) for _, _, s in first for r in s) / 100
    )

    def x(v):
        return 225 + 706 * v / bound

    for i in range(0, bound + 1, 100):
        z = x(i)
        out.append(f'<path d="M{z} 91V226" stroke="#bccbd7"/>')
        label(z, 246, i, 15, "middle")
    for j, (_, who, rows) in enumerate(first):
        y = 121 + j * 73
        label(24, y + 6, who + " first", 17, bold=700)
        slots = []
        for v in sorted(float(r["guard_minus_moon_us"]) for r in rows):
            u = x(v)
            for d in (0, -13, 13, -26, 26):
                if all(
                    (old_x - u) ** 2 + (old_d - d) ** 2 >= 156 for old_x, old_d in slots
                ):
                    break
            else:
                raise ValueError("overlap")
            slots.append((u, d))
            color = ("#2367ab", "#008676")[j]
            out.append(f'<circle cx="{u}" cy="{y + d}" r="5.8" fill="{color}"/>')
    label(578, 273, "Guard minus Mooncake per step (µs)", 16, "middle", 700)
    label(
        24,
        307,
        "Each dot is one pair’s median difference between matched scheduler intervals. Both stacks loaded cached settings.",
        15,
    )
    return "\n".join(out + ["</g></svg>", ""])


if __name__ == "__main__":
    assert __debug__
    data = load()
    md = table(data)
    print(md)
    fig = chart(data)
    if "--write" in sys.argv:
        (D / "order.svg").write_text(fig)
    else:
        assert (D / "order.svg").read_text() == fig and md in (
            D / "README.md"
        ).read_text()
