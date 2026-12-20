# SPDX-License-Identifier: Apache-2.0
"""Validate first-use identities and paired latency summaries in visibility.md."""

import csv
import math
import statistics as st
import sys

from account import groups
from compare_paths import ROOT


def read_csv(name):
    with (ROOT / name).open() as f:
        return [
            {
                k: (v if k in ("case", "control") or not v else float(v))
                for k, v in r.items()
            }
            for r in csv.DictReader(f)
        ]


def same(a, b):
    assert math.isclose(a, b, abs_tol=1e-6)


def bucket(rows):
    total = sum(r["jobs"] for r in rows)
    out = {
        k: int(sum(r[k] for r in rows))
        for k in ("on_ready", "ready_throttle", "ready_stall", "jobs")
    }
    for k in ("visible_ms", "to_use_ms", "admit_to_use_ms"):
        out[k] = sum(r["jobs"] * r[k] for r in rows) / total
    return out


def signed(x):
    return f"{x:+.1f}".replace("-", "−")


def render(partial):
    records = read_csv("visibility.csv")
    clients = {r["case"]: r for r in records}
    assert len(clients) == len(records) and (partial or len(clients) == 92)
    with (ROOT / "account.csv").open() as f:
        assert set(clients) == {r["case"] for r in csv.DictReader(f)}
    for c, r in clients.items():
        assert r["cold_pair_tok_s"] == 57171 and r["jobs"] >= r["first"] > 0
        assert 0 <= r["on_ready"] <= r["jobs"] - r["ready_throttle"] <= r["jobs"]
        same(r["visible_ms"] + r["to_use_ms"], r["admit_to_use_ms"])
        if c.endswith("r"):
            same(
                r["cleanup_ms"] + r["cleanup_to_entry_ms"] + r["extra_pass_ms"],
                r["visible_ms"],
            )
            assert 0 <= r["extra_pass"] <= r["jobs"]
        else:
            assert not any(
                r[k]
                for k in (
                    "cleanup_ms",
                    "cleanup_to_entry_ms",
                    "extra_pass_ms",
                    "extra_pass",
                )
            )

    raw = read_csv("matched_loads.csv")
    matched = {(r["case"], r["control"], r["same_replica"]): r for r in raw}
    assert len(raw) == len(matched)
    lines = [
        "| Comparison | Cold prefill/s | Matches | Before load | To ready | Ready to use | Load to use | Faster pairs | Same replica n | Same replica Δ | Faster pairs |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    first = []
    for label, pairs in groups(clients, partial):
        picked = []
        subset = []
        for a, b in pairs:
            any_replica = matched.pop((a, b, 0))
            same_replica = matched.pop((a, b, 1))
            assert (
                0
                < same_replica["matched"]
                <= any_replica["matched"]
                <= min(clients[a]["first"], clients[b]["first"])
            )
            for r in [any_replica, same_replica]:
                assert r["cold_pair_tok_s"] == 57171
                same(r["visible_ms"] + r["to_use_ms"], r["admit_to_use_ms"])
                same(r["admit_ms"] + r["admit_to_use_ms"], r["queue_ms"])
                same(r["rest_ms"] + r["queue_ms"], r["send_ms"])
            picked.append(any_replica)
            subset.append(same_replica)
        cols = [label, "57,171", str(int(sum(r["matched"] for r in picked)))]
        cols.extend(
            signed(st.mean(r[k] for r in picked))
            for k in ("admit_ms", "visible_ms", "to_use_ms")
        )
        for seq in (picked, subset):
            if seq is subset:
                cols.append(str(int(sum(r["matched"] for r in seq))))
            cols.extend(
                [
                    signed(st.mean(r["admit_to_use_ms"] for r in seq)),
                    f"{sum(r['admit_to_use_ms'] < 0 for r in seq)}/{len(seq)}",
                ]
            )
        lines.append("| " + " | ".join(cols) + " |")
        if label == "Early short prefill":
            first = pairs
    assert not matched
    details = [
        "| Stack | Cold prefill/s | Jobs | To ready ms | Ready to use ms | Load to use ms | Scheduled immediately | Delayed with throttle |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, arms in zip(("Early Guard", "Mooncake"), zip(*first), strict=True):
        rows = [clients[c] for c in arms]
        b = bucket(rows)
        details.append(
            f"| {name} | 57,171 | {b['jobs']} | {b['visible_ms']:.2f} | {b['to_use_ms']:.2f} | {b['admit_to_use_ms']:.2f} | {b['on_ready']} | {b['ready_throttle']} |"
        )
        if name == "Early Guard":
            stages = [
                round(sum(r["jobs"] * r[k] for r in rows) / b["jobs"], 2)
                for k in ("cleanup_ms", "cleanup_to_entry_ms", "extra_pass_ms")
            ]
            assert stages == [79.89, 40.39, 17.47]
            assert sum(r["extra_pass"] for r in rows) == 121
    return "\n".join(lines), "\n".join(details)


if __name__ == "__main__":
    assert __debug__
    partial = "--partial" in sys.argv
    for t in render(partial):
        print(t + "\n")
        if not partial:
            assert t in (ROOT / "visibility.md").read_text()
