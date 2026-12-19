# SPDX-License-Identifier: Apache-2.0
"""Contrast exposure and duration using paired, anonymized token retirements."""

import csv
from math import isclose
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
N = 2944
KINDS = ("pure", "small", "large")
SERIES = ("joint_queue", "retest")


def read(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    assert rows and all(r["cold_pair_tok_s"] == "57171" for r in rows)
    return rows


def score():
    by_id = {}
    arms = {}
    comparisons = []
    for study in SERIES:
        folder = HERE.parent / study
        for r in read(folder / "endpoints.csv"):
            arms[r["case"]] = r
        pairs = read(folder / "contrasts.csv")
        assert len(pairs) == 12
        comparisons.extend((r["case"], r["reference"]) for r in pairs)
    for r in read(HERE / "clients.csv"):
        arms[r["case"]] = r
    comparisons.extend([("92r", "82z"), ("93r", "83z"), ("89r", "86z")])
    rows = read(HERE / "rounds.csv")
    assert len(rows) == 54
    for r in rows:
        case = r["case"]
        assert case not in by_id
        counts = {k: int(r[k + "_count"]) for k in KINDS}
        assert sum(counts.values()) == N and min(counts.values()) > 0
        times = {k: float(r[k + "_total_ms"]) for k in (*KINDS, "gap", "edge")}
        assert isclose(
            sum(times.values()) / N, float(arms[case]["weighted_ms"]), abs_tol=1e-6
        )
        by_id[case] = counts, times
    assert set(by_id) == {c for pair in comparisons for c in pair}
    data = []
    for a, b in comparisons:
        n, t = by_id[a]
        m, u = by_id[b]
        row = {"case": a, "reference": b}
        for k in KINDS:
            x, y = t[k] / n[k], u[k] / m[k]
            row[k + "_count"] = n[k] - m[k]
            row[k + "_interval"] = x - y
            row[k + "_frequency"] = (n[k] - m[k]) * (x + y) / (2 * N)
            row[k + "_duration"] = (x - y) * (n[k] + m[k]) / (2 * N)
            row[k] = (t[k] - u[k]) / N
            assert isclose(
                row[k], row[k + "_frequency"] + row[k + "_duration"], abs_tol=1e-8
            )
        row["weighted"] = (sum(t.values()) - sum(u.values())) / N
        data.append(row)
    return data


def render(pdf=None, preview=None):
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt

    mpl.rcParams.update(
        {
            "svg.fonttype": "none",
            "svg.hashsalt": "retire-53",
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
        }
    )
    rows = score()
    a, b, test = rows[:12], rows[12:24], rows[-1]
    assert min(r["pure_interval"] for r in a + b) > 0
    ink, mute, grid = "#102c40", "#4e6675", "#dfe6ea"
    tones = ["#1b5780", "#087b70", "#b0521c"]
    fig = plt.figure(figsize=(12.8, 7.2))

    def text(x, y, s, size=11, color=ink, strong=False):
        fig.text(
            x,
            y,
            s,
            fontsize=size,
            va="center",
            color=color,
            fontweight="bold" if strong else "normal",
        )

    text(0.05, 0.917, "Which part of the token delay repeats?", 20, ink, True)
    text(
        0.05,
        0.854,
        "Guard minus Mooncake   /   GLM-5.3   /   Two TP4 replicas   /   Cold prefill 57,171 fresh positions/s   /   One point per matched pair",
        10.6,
        mute,
    )
    for i, (key, title, sub, low, high) in enumerate(
        [
            (
                "pure_interval",
                "One-position rounds",
                "Mean interval per token in these rounds (ms)",
                -0.19,
                1.49,
            ),
            (
                "large",
                "Large prefills",
                "Contribution to weighted TPOT across all tokens (ms)",
                -10,
                12,
            ),
        ]
    ):
        x = 0.05 + i * 0.48
        text(x, 0.747, title, 15, ink, True)
        text(x, 0.696, sub, 10.5, mute)
        ax = fig.add_axes([x + 0.037, 0.298, 0.382, 0.345])
        ax.axhline(0, color=mute, lw=1.2, zorder=1)
        ax.grid(axis="y", color=grid, lw=0.8)
        ax.set_axisbelow(True)
        for j, (seq, offset) in enumerate([(a, 1), (b, 14), ([test], 28)]):
            yy = [r[key] for r in seq]
            assert all(low < v < high for v in yy)
            ax.scatter(
                range(offset, offset + len(yy)),
                yy,
                c=tones[j],
                s=45 if j < 2 else 90,
                marker="o" if j < 2 else "D",
                edgecolor="white",
                lw=0.8,
                zorder=3,
            )
            if j < 2:
                ax.hlines(
                    mean(yy),
                    offset - 0.5,
                    offset + len(yy) - 0.5,
                    colors=tones[j],
                    lw=1.7,
                    zorder=2,
                )
        ax.axvline(26.5, color=grid, ls="--")
        ax.set(xlim=(0, 30), ylim=(low, high))
        ax.set_xticks([6.5, 19.5, 28], ["Original (12)", "Reversed (12)", "Pilot"])
        ax.tick_params(length=0, pad=7, labelcolor=mute, labelsize=10)
        for sp in ax.spines.values():
            sp.set_visible(False)
        text(
            x,
            0.2,
            "   /   ".join(
                f"{mean(r[key] for r in seq):+.3f} ms" for seq in [a, b, [test]]
            ),
            12,
            ink,
            True,
        )
    text(
        0.05,
        0.117,
        "All 24 pairs had longer one-position intervals for Guard. Large prefills raised TPOT in 12 pairs and lowered it in 12.",
        11.3,
        ink,
        True,
    )
    text(
        0.05,
        0.061,
        "Lines show series means. The diamond marks the single first-restore pilot. Large prefills contain at least 4,096 fresh prompt positions.",
        10,
        mute,
    )
    if pdf is not None:
        pdf.savefig(fig)
    if preview is not None:
        fig.savefig(preview, dpi=90)
    out = HERE / "repeat.svg"
    fig.savefig(out, metadata={"Date": None})
    out.write_text("\n".join(t.rstrip() for t in out.read_text().splitlines()) + "\n")
    plt.close(fig)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    rows = score()
    for key in (
        "pure_interval",
        "pure",
        "small",
        "large",
        "weighted",
        "large_count",
        "large_frequency",
        "large_duration",
    ):
        print(
            key,
            *(
                round(mean(r[key] for r in seq), 4)
                for seq in [rows[:12], rows[12:24], rows[:24], rows[24:26], rows[26:]]
            ),
        )
    render()
