# SPDX-License-Identifier: Apache-2.0
"""Plot migration samples with one GPU rank per column and one program per row."""

from pathlib import Path
import csv
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
INK = "#102c40"
MUTE = "#4e6675"
ACCENT = "#0c7068"
GRID = "#dfe6ea"
PILOT = "#96522f"


def counts():
    with (HERE / "rank-migration.csv").open() as f:
        records = list(csv.DictReader(f))
    assert all(
        int(r["cold_pair_tok_s"]) == 57171
        and sum(int(r[f"rank{rank}"]) for rank in range(4))
        == int(r["migration_samples"])
        for r in records
    )
    for pilot in (False, True):
        for arm in ("Guard", "Mooncake"):
            rows = [
                r
                for r in records
                if r["arm"] == arm and (r["study"] == "Pilot") == pilot
            ]
            clients = {(r["study"], r["case"]) for r in rows}
            assert len(rows) == 2 * len(clients)
            affected = {
                (r["study"], r["case"]) for r in rows if int(r["migration_samples"])
            }
            yield (
                pilot,
                arm,
                len(clients),
                len(affected),
                [sum(int(r[f"rank{i}"]) for r in rows) for i in range(4)],
            )


def render(pdf=None, preview=None):
    mpl.rcParams.update(
        {
            "svg.fonttype": "none",
            "svg.hashsalt": "glm53-ranks",
            "pdf.fonttype": 42,
            "font.family": "DejaVu Sans",
        }
    )
    fig = plt.figure(figsize=(12.8, 7.2))

    def label(x, y, t, size=10, color=INK, bold=False, **kw):
        fig.text(
            x,
            y,
            t,
            color=color,
            fontsize=size,
            fontweight="bold" if bold else "normal",
            **kw,
        )

    label(0.05, 0.91, "Migration waits moved to different ranks", 22, bold=True)
    label(
        0.05,
        0.85,
        "GLM-5.3   /   Two TP4 GB200 replicas   /   Cold prefill 57,171 fresh positions/s   /   Independent host sampling",
        11,
        MUTE,
    )
    label(0.05, 0.709, "Stack", 11, bold=True)
    label(0.178, 0.709, "Affected runs", 11, bold=True, ha="center")
    label(0.91, 0.709, "Samples", 11, bold=True, ha="center")
    for i in range(4):
        label(0.338 + i * 0.145, 0.709, f"Rank {i}", 11, bold=True, ha="center")
    for i in (0, 1):
        label(0.4105 + i * 0.29, 0.77, f"NUMA node {i}", 11, MUTE, True, ha="center")
    for i, (pilot, arm, n, hits, values) in enumerate(counts()):
        y = 0.589 - i * 0.091 - (0.075 if pilot else 0)
        color = PILOT if pilot else ACCENT
        if i % 2 == 0:
            label(
                0.05,
                y + 0.058,
                "New deployment" if pilot else "Four main studies",
                10,
                color,
                True,
            )
        label(0.05, y, arm, 10.5, bold=True, va="center")
        label(0.178, y, f"{hits} / {n}", 11, ha="center", va="center")
        for j, v in enumerate(values):
            x = 0.338 + 0.145 * j
            share = v / max(1, sum(values))
            fig.add_artist(
                plt.Rectangle(
                    (x - 0.068, y - 0.036),
                    0.136,
                    0.072,
                    transform=fig.transFigure,
                    ec="none",
                    fc=color if share > 0.05 else GRID,
                )
            )
            label(
                x,
                y,
                f"{v}",
                13,
                "white" if share > 0.05 else MUTE,
                True,
                va="center",
                ha="center",
            )
        label(0.91, y, str(sum(values)), 12, color, True, va="center", ha="center")
    label(
        0.05,
        0.148,
        "Each cell counts slow samples in the Linux page migration wait path. Color highlights ranks with over 5% of that row’s total.",
        10.2,
        MUTE,
    )
    label(
        0.05,
        0.099,
        "Several ranks can wait simultaneously. Counts measure exposure and cannot be summed as lost client time.",
        10.2,
        MUTE,
    )
    label(
        0.05,
        0.052,
        "The earlier and new deployments have different replay counts. An affected run has at least one sample on either replica.",
        10.2,
        MUTE,
    )
    if pdf:
        pdf.savefig(fig)
    if preview:
        fig.savefig(preview, dpi=90)
    out = HERE / "migration.svg"
    fig.savefig(out, metadata={"Date": None})
    out.write_text("\n".join(t.rstrip() for t in out.read_text().splitlines()) + "\n")
    plt.close(fig)


if __name__ == "__main__":
    render()
