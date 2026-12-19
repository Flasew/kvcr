# SPDX-License-Identifier: Apache-2.0
"""Recompute migration and throughput contrasts. Use --plot to redraw the figure."""

import csv
import sys
from pathlib import Path
from statistics import correlation, mean, median

D = Path(__file__).resolve().parent
ORIGINAL = ("joint_queue", "retest")


def read(name):
    with (D / (name + ".csv")).open() as f:
        rows = list(csv.DictReader(f))
    assert rows and all(r["cold_pair_tok_s"] == "57171" for r in rows)
    return rows


def matched(pairs, windows):
    diffs, waits, off, rates = [], [], [], {}
    for p in pairs:
        for label, suffix in (("guard", "r"), ("moon", "z")):
            arm = [v for v in windows if v["case"] == p["case_pair"] + suffix]
            assert sorted(v["worker"] for v in arm) == ["0", "1"]
            assert sum(int(v["wait_ticks"]) for v in arm) == int(
                p[label + "_wait_ticks"]
            )
            rates[label] = float(p[label + "_output_tok_s"])
            rates[label + "_ms"] = sum(float(v["off_cpu_wait_ms"]) for v in arm)
        waits.append(int(p["guard_wait_ticks"]) - int(p["moon_wait_ticks"]))
        off.append(rates["guard_ms"] - rates["moon_ms"])
        diffs.append(rates["guard"] - rates["moon"])
        assert (
            abs(diffs[-1] * 100 / rates["moon"] - float(p["guard_change_pct"])) < 1e-5
        )
    for quiet in (False, True):
        sample = [
            p
            for p in pairs
            if not quiet or p["guard_wait_ticks"] == p["moon_wait_ticks"] == "0"
        ]
        print(
            len(sample),
            "pairs, Guard and Mooncake",
            *(
                round(mean(float(p[a + "_output_tok_s"]) for p in sample), 3)
                for a in ("guard", "moon")
            ),
        )
    print(
        "Pearson r, sampled waits and off-CPU proxy",
        correlation(waits, diffs),
        correlation(off, diffs),
    )
    return waits, diffs


def plot(waves, waits, diffs):
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    mpl.rcParams.update(
        {
            "svg.fonttype": "none",
            "svg.hashsalt": "migration-1",
            "font.size": 10,
            "text.color": "#1c334d",
            "xtick.color": "#45596d",
            "ytick.color": "#45596d",
            "axes.labelcolor": "#243647",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#a9b8c7",
        }
    )
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.35))
    fig.subplots_adjust(left=0.075, right=0.975, bottom=0.22, top=0.78, wspace=0.32)
    fig.text(
        0.015, 0.94, "Page migration lasted longer on Guard", fontsize=16, weight="bold"
    )
    fig.text(
        0.015,
        0.885,
        "24 pairs of live replays  /  GLM-5.3 on two TP4 replicas  /  cold prefill reference 57,171 positions/s",
        fontsize=10,
    )
    ax.set_title(
        "Median episode duration by start time", loc="left", weight="bold", fontsize=11
    )
    bx.set_title(
        "Wait samples and throughput by pair", loc="left", weight="bold", fontsize=11
    )
    for axis in ax, bx:
        axis.grid(axis="y", color="#e1e6eb")
        axis.set_axisbelow(True)
    for j, (arm, color) in enumerate((("Guard", "#15736e"), ("Mooncake", "#7446a1"))):
        heights = [
            median(
                float(w["duration_s"])
                for w in waves
                if w["arm"] == arm and w["phase"] == stage
            )
            for stage in ("pre", "startup", "service")
        ]
        bars = ax.bar(
            [x + (j - 0.5) * 0.34 for x in range(3)],
            heights,
            width=0.32,
            label=arm,
            color=color,
        )
        ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=9)
    ax.set_ylim(0, 4.3)
    ax.set_xticks(range(3), ["Before pool", "Startup", "Serving"])
    ax.set_ylabel("Seconds")
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    bx.axhline(0, color="#9fb2bb")
    bx.axvline(0, color="#9fb2bb")
    bx.scatter(
        waits,
        diffs,
        color="#19578a",
        s=42,
        edgecolor="white",
        linewidth=0.5,
        alpha=0.82,
    )
    bx.set_xlabel("Guard minus Mooncake, 20 ms samples")
    bx.set_ylabel("Guard minus Mooncake, output tokens/s")
    bx.text(
        0.98,
        0.93,
        f"Pearson r = {correlation(waits, diffs):.02f}",
        transform=bx.transAxes,
        ha="right",
    )
    fig.text(
        0.015,
        0.028,
        "A sample counts once per replica if any main rank waited for page migration. Multiple points overlap at zero.",
        fontsize=9,
    )
    fig.savefig(D / "migration.svg", metadata={"Date": None})
    figure = D / "migration.svg"
    figure.write_text(
        "\n".join(line.rstrip() for line in figure.read_text().splitlines()) + "\n"
    )


def main():
    assert __debug__
    windows, waves, pairs = (
        read("migration-" + k) for k in ("windows", "waves", "pairs")
    )
    assert len(pairs) == len({p["case_pair"] for p in pairs}) == 24
    assert (
        len(windows)
        == len({(r["study"], r["case"], r["worker"]) for r in windows})
        == 162
    )
    for s in read("migration-summary"):

        def included(r, s=s):
            return r["arm"] == s["arm"] and (
                s["panel"] == "All"
                or (s["panel"] == "24 pairs") == (r["study"] in ORIGINAL)
            )

        chosen = list(filter(included, windows))
        covered = [r for r in chosen if int(r["covered"])]
        assert len(chosen) == int(s["replicas"]) and len(covered) == int(s["monitored"])
        assert (
            abs(sum(float(r["overlap_s"]) for r in covered) - float(s["overlap_s"]))
            < 0.01
        )
        assert (
            abs(
                sum(float(r["inside_offcpu_ms"]) for r in covered)
                - float(s["off_cpu_ms"])
            )
            < 0.15
        )
        assert (
            sum(int(r["wait_ticks"]) for r in covered)
            == sum(int(r["inside_ticks"]) for r in covered)
            == int(s["inside_ticks"])
        )
        for phase in ("pre", "startup", "service"):
            group = [r for r in waves if included(r) and r["phase"] == phase]
            assert len(group) == int(s[phase + "_waves"])
            assert (
                abs(
                    median(float(r["duration_s"]) for r in group)
                    - float(s[phase + "_median_s"])
                )
                < 0.0011
            )
            assert (
                abs(
                    100 * median(float(r["fail_fraction"]) for r in group)
                    - float(s[phase + "_fail_pct"])
                )
                < 0.06
            )
    backing = read("backing")
    assert len(backing) == 14
    for r in backing:
        assert (r["page_bytes"], r["pmd_bytes"]) == ("65536", "536870912")
        private = r["backing"] == "anon_private"
        assert int(r["visible"]) == int(r["eligible"]) == int(private)
        assert int(r["collapse_errno"]) == (0 if private else 22)
    waits, diffs = matched(pairs, [v for v in windows if v["study"] in ORIGINAL])
    if "--plot" in sys.argv:
        plot([w for w in waves if w["study"] in ORIGINAL], waits, diffs)


if __name__ == "__main__":
    main()
