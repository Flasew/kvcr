# SPDX-License-Identifier: Apache-2.0
"""Check startup differentials and isolated control graph measurements."""

import csv
import math
import sys
from pathlib import Path
from statistics import median

D = Path(__file__).resolve().parent
ROOF = 57171
SHAPES = [(8, 4095), (1, 16383), (4, 16383), (8, 16383), (10, 16383), (12, 16383)]
PHASES = ["before", "before_client", "context", "client", "fanout", "readers", "after"]
NAMES = [
    "Captured",
    "Thread",
    "CUDA flag",
    "KVCR client",
    "Fanout",
    "Peer readers",
    "Ready",
]


def read(name):
    with (D / (name + ".csv")).open() as f:
        rows = list(csv.DictReader(f))
    assert rows and all(int(r["cold_pair_tok_s"]) == ROOF for r in rows)
    return rows


def micro():
    fields = [
        "initial",
        "control",
        "context",
        "agent",
        "registration",
        "host",
        "private",
        "deregistered",
    ]
    vals = {}
    for row in read("micro"):
        t, r, stage, k = row["study"], int(row["rank"]), row["stage"], row["graph"]
        assert r in range(4) and t in ("a", "b") and stage in fields
        assert int(row["kv_sync"]) == 0
        assert int(row["flags"]) == (
            24
            if stage in fields[:2]
            else 152
            if r < 2 or t == "b"
            else 24
            if stage == "context"
            else 136
        )
        events = [float(row[f"us_{i}"]) for i in range(30)]
        assert all(math.isfinite(a) and a > 0 for a in events)
        key = t, r, stage, k
        assert key not in vals
        vals[key] = median(events)
    assert len(vals) == 152
    lines = [
        "| Control graph | Cold prefill/s | Baseline µs | Flag | Agent | Register | Pin | NCCL | Release VRAM registration |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for t, k, title in [
        ("a", "small", "Pointwise"),
        ("a", "read", "4 GiB reads"),
        ("b", "ar", "TP4 reductions"),
        ("b", "read", "32 GiB reads"),
        ("b", "mixed", "TP4 with matrix multiplies"),
    ]:
        width = 2 if t == "a" else 4
        deltas = []
        base = median(vals[t, r, "control", k] for r in range(width))
        for stage in fields[2:]:
            if stage == "private" and t == "a":
                deltas.append("—")
                continue
            deltas.append(
                f"{median(vals[t, r, stage, k] - vals[t, r, 'control', k] for r in range(width)):+.1f}"
            )
        lines.append(f"| {title} | 57,171 | {base:,.1f} | " + " | ".join(deltas) + " |")
    return "\n".join(lines)


def verify():
    from collections import defaultdict

    contexts = read("contexts")
    ranks = {(w, r) for w in range(2) for r in range(4)}
    assert (
        len(contexts) == 8
        and {(int(x["replica"]), int(x["rank"])) for x in contexts} == ranks
    )
    assert all(
        x["observations"] == "83" and x["distinct_compute_pids"] == "1"
        for x in contexts
    )
    flags = read("flags")
    assert [(int(x["replica"]), int(x["rank"]), x["stage"]) for x in flags] == [
        (w, r, p) for w, r in sorted(ranks) for p in PHASES
    ]
    for x in flags:
        assert x["attr_status"] == x["kv_sync"] == "0"
        assert int(x["flags"]) == (24 if x["stage"] in PHASES[:2] else 152)
    offsets = read("offsets")
    assert len(offsets) == 14 and {
        (int(x["replica"]), x["stage"]) for x in offsets
    } == {(w, p) for w in range(2) for p in PHASES}
    for x in offsets:
        assert int(x["copies"]) == 576
        if x["stage"] == "client":
            assert (
                int(x["serialized"]) == 576
                and 0 < float(x["min_us"]) < float(x["max_us"]) < 10
            )
        else:
            assert int(x["serialized"]) == 0 and float(x["max_us"]) < 0
    events = defaultdict(dict)
    for row in read("events"):
        w, j, p, i = map(
            int, (row["replica"], row["shape"], row["phase"], row["iteration"])
        )
        stage = row["stage"]
        assert (
            stage in PHASES
            and w in range(2)
            and j in range(6)
            and p in range(4)
            and i in range(12)
        )
        assert ((j % 2) ^ int(p in (1, 2))) == 0
        group = events[w, j, stage]
        assert (p, i) not in group and 0 < float(row["us"]) < 1e6
        group[p, i] = float(row["us"])
    for trim in (0, 2, 4):
        deltas = []
        for row in read("graph"):
            w = int(row["replica"])
            j = SHAPES.index((int(row["width"]), int(row["context"])))
            times = {}
            for stage in PHASES:
                values = events[w, j, stage]
                assert len(values) == 24
                times[stage] = median(t for (_, i), t in values.items() if i >= trim)
                if trim == 2:
                    assert math.isclose(
                        times[stage], float(row["03r_" + stage + "_us"]), abs_tol=1.0e-5
                    )
            deltas.append(times["fanout"] - times["client"])
        assert len(deltas) == 12
        print(
            "discard",
            trim,
            "fanout (µs)",
            [round(f(deltas), 1) for f in (min, median, max)],
        )


def load():
    cells = {}
    for row in read("graph"):
        key = w, m, j = (
            int(row["replica"]),
            int(row["dma"]),
            SHAPES.index((int(row["width"]), int(row["context"]))),
        )
        assert w in (0, 1) and m == 0 and key not in cells
        steps = []
        for c, phases in [("03z", ["before", "after"]), ("03r", PHASES)]:
            v = [float(row[c + "_" + p + "_us"]) for p in phases]
            assert all(0 < x < 1e6 for x in v)
            for i, name in enumerate(phases[1:]):
                shift = v[i + 1] - v[i]
                assert math.isclose(
                    shift, float(row[c + "_" + name + "_step_us"]), abs_tol=1e-7
                )
                steps.append(shift)
            if c == "03z":
                z = v
        assert math.isclose(v[-1] - z[-1], float(row["after_gap_us"]), abs_tol=1e-7)
        cells[key] = steps + [v[-1] - v[0], v[0] - z[0], v[-1] - z[-1]]
    assert len(cells) == 12
    return cells


def summary():
    cells = load()
    lines = [
        "| Extra H2D | Replica | Cold prefill/s | Mooncake drift | Thread | CUDA flag | KVCR client | Fanout | Peer readers | Ready | Guard total |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mode in (0,):
        for w in (0, 1, None):
            vals = [
                v
                for (rep, m, j), v in cells.items()
                if m == mode and (w is None or rep == w)
            ]
            columns = list(map(median, zip(*vals, strict=True)))
            lines.append(
                f"| {('No', 'Yes')[mode]} | {w if w is not None else 'Both'} | 57,171 | "
                + " | ".join(f"{x:+.1f}" for x in columns[:8])
                + " |"
            )
    return "\n".join(lines)


def clients():
    rows = read("clients")
    assert [r["case"] for r in rows] == ["03z", "03r"]
    lines = [
        "| Diagnostic | Cold prefill/s | Output tok/s | Weighted TPOT ms | Median TPOT ms | Send p99 s | Ready p99 s | GPU busy % |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row, title in zip(rows, ["Mooncake", "Guard"], strict=True):
        assert int(row["outputs"]) == 3161 and int(row["requests"]) == 217
        for k in (
            "initial_credit_mismatches",
            "failed_rank_keys",
            "client_errors",
            "failed_receives",
        ):
            assert int(row[k] or 0) == 0
        assert math.isclose(float(row["wall_s"]) * float(row["output_tok_s"]), 3161)
        lines.append(
            f"| {title} | 57,171 | {float(row['output_tok_s']):.2f} | {float(row['weighted_ms']):.2f} | {float(row['median_ms']):.2f} | {float(row['send99_ms']) / 1000:.3f} | {float(row['ready99_ms']) / 1000:.3f} | {float(row['gpu_busy_pct']):.1f} |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    assert __debug__
    if "--micro" not in sys.argv:
        verify()
    for table in [micro] if "--micro" in sys.argv else [summary, clients, micro]:
        text = table()
        print(text)
        if "--preview" not in sys.argv:
            assert text in (D / "README.md").read_text()
