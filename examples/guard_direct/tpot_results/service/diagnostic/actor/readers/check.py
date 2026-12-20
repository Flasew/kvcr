# SPDX-License-Identifier: Apache-2.0
"""Reproduce the initial four and two confirmation pairs from the exported measurements."""

import csv
import hashlib
import itertools
import math
import sys
from pathlib import Path
from statistics import mean, median, stdev

D = Path(__file__).resolve().parent
ORDER = ["05r", "05z", "06z", "06r", "07z", "07r", "08r", "08z"]
COHORTS = [["05", "06", "07", "08"]]
WITH_FRESH = "--primary" not in sys.argv
if WITH_FRESH:
    COHORTS.append(["11", "18"])
    ORDER += ["11r", "11z", "18z", "18r"]
STEMS = list(itertools.chain.from_iterable(COHORTS))
METRICS = [
    "output_tok_s",
    "weighted_ms",
    "median_ms",
    "send99_ms",
    "ready99_ms",
    "gpu_busy_pct",
]


def read(name):
    with (D / (name + ".csv")).open() as f:
        rows = list(csv.DictReader(f))
    if WITH_FRESH:
        with (D / ("fresh-" + name + ".csv")).open() as f:
            rows.extend(csv.DictReader(f))
    assert rows and all(r["cold_pair_tok_s"] == "57171" for r in rows)
    return rows


def load():
    rows = read("endpoints")
    assert [r["case"] for r in rows] == ORDER
    data = {}
    for pos, row in enumerate(rows):
        c = row["case"]
        assert int(row["position"]) == 1 + pos % 2
        v = {k: float(value) for k, value in row.items() if k != "case" and value}
        assert all(map(math.isfinite, v.values()))
        assert (v["requests"], v["outputs"]) == (217, 3161)
        assert v["fresh0"] + v["fresh1"] == 659200 + v["extra_fresh"]
        assert 0 <= v["gpu_busy_pct"] <= 100 and 0 <= v["reuse_pct"] <= 100
        assert math.isclose(v["wall_s"] * v["output_tok_s"], 3161, abs_tol=1.0e-5)
        assert all(
            v.get(k, 0) == 0
            for k in [
                "client_errors",
                "failed_receives",
                "initial_credit_mismatches",
                "failed_rank_keys",
            ]
        )
        assert (row["failed_receives"] == "") == c.endswith("z")
        data[c] = v
    return data


def delta(data, k):
    return [data[i + "r"][k] - data[i + "z"][k] for i in STEMS]


def average(data, k, t):
    return mean(data[i + t][k] for i in STEMS)


def order(i):
    return "Guard" if ORDER.index(i + "r") < ORDER.index(i + "z") else "Mooncake"


def table(data):
    lines = [
        "| Pair | Stack | Cold prefill/s | Output tok/s | Weighted TPOT ms | Median TPOT ms | Send p99 s | Ready p99 s | GPU busy % | Excess fresh |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for c in [*ORDER, "Mean r", "Mean z"]:
        t = c[-1]
        label = c[:-1].strip()
        r = (
            {k: average(data, k, t) for k in METRICS + ["extra_fresh"]}
            if label == "Mean"
            else data[c]
        )
        stack = "Guard" if t == "r" else "Mooncake"
        lines.append(
            f"| {label} | {stack} | 57,171 | {r['output_tok_s']:.2f} | {r['weighted_ms']:.2f} | {r['median_ms']:.2f} | {r['send99_ms'] / 1000:.3f} | {r['ready99_ms'] / 1000:.3f} | {r['gpu_busy_pct']:.1f} | {r['extra_fresh']:,.0f} |"
        )
    return "\n".join(lines)


def matching():
    samples = {s: [] for s in STEMS}
    unique = set()
    for row in read("timings"):
        assert (
            row["group"] == "separated"
            and row["overlap"] == "False"
            and row["no_pending"] == "True"
        )
        s = row["pair"]
        for k in ("seq", "seq_ref"):
            key = (s, row["worker"], k, row[k])
            assert key not in unique
            unique.add(key)
        d = float(row["gap_us"])
        assert math.isclose(
            float(row["interval_us"]) - float(row["ref_us"]), d, abs_tol=1.0e-6
        )
        samples[s].append(d)
    return samples


def comparison(data):
    matched = matching()
    lines = [
        "| Pair | First | Cold prefill/s | Output Δ % | Wall Δ ms | Weighted Δ ms | Send p99 Δ ms | Ready p99 Δ ms | Decode matches | Median interval Δ µs |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for j, i in enumerate(STEMS):
        g, m = data[i + "r"], data[i + "z"]
        q = matched[i]
        t = f"{median(q):+.1f}" if q else "—"
        lines.append(
            f"| {i} | {order(i)} | 57,171 | {(g['output_tok_s'] / m['output_tok_s'] - 1) * 100:+.2f} | {1000 * delta(data, 'wall_s')[j]:+.0f} | {delta(data, 'weighted_ms')[j]:+.2f} | {delta(data, 'send99_ms')[j]:+.0f} | {delta(data, 'ready99_ms')[j]:+.0f} | {len(q)} | {t} |"
        )
    return "\n".join(lines)


def agreement():
    rows = read("agreement")
    combos = {(x["a"], x["b"]) for x in rows}
    sets = [[(i + "r", i + "z") for i in STEMS]] + [
        [
            pair
            for group in COHORTS
            for pair in itertools.combinations([i + t for i in group], 2)
        ]
        for t in "rz"
    ]
    assert len(rows) == len(combos) == (20 if WITH_FRESH else 16) and combos == set(
        itertools.chain.from_iterable(sets)
    )
    lines = [
        "| Comparison | Cold prefill/s | Pairs | Same first token out of 217 | Same whole output out of 217 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for title, pairs in zip(
        ("Guard vs Mooncake", "Guard repeats", "Mooncake repeats"), sets, strict=True
    ):
        group = [r for r in rows if (r["a"], r["b"]) in pairs]
        assert all(
            int(x["requests"]) == 217
            and 0 <= int(x["same_whole"]) <= int(x["same_first"]) <= 217
            for x in group
        )
        line = f"| {title} | 57,171 | {len(group)} |"
        for k in ("same_first", "same_whole"):
            vals = [int(x[k]) for x in group]
            line += f" {min(vals)}–{max(vals)} |"
        lines.append(line)
    return "\n".join(lines)


def exposure():
    docs = read("receipts")
    assert [(x["case"], x["replica"]) for x in docs] == [
        (s, w)
        for s in (["09z", *ORDER[:8]] + (["19z", *ORDER[8:]] if WITH_FRESH else []))
        for w in ("0", "1")
    ]
    vals = []
    for r in docs:
        assert int(r["cached_ranks"]) == (0 if r["case"] == "19z" else 4)
        if r["case"].endswith("r"):
            assert int(r["loads"]) == int(r["shared"]) >= int(r["event"]) >= 0
            vals.append(r)
        else:
            assert not any(r[k] for k in ("loads", "shared", "event", "pages"))
    return [sum(int(r[k]) for r in vals) for k in ("loads", "event", "pages")]


def components(data):
    book = {
        row["case"]: {k: float(v) for k, v in row.items() if k != "case"}
        for row in read("account")
    }
    assert list(book) == ORDER
    kinds = ("pure", "small", "large")
    for c, r in book.items():

        def same(x, y):
            assert math.isclose(x, y, abs_tol=1.0e-5)

        same(r["wall_ms"], data[c]["wall_s"] * 1000)
        same(r["weighted_ms"], data[c]["weighted_ms"])
        for field in ("send", "ready"):
            same(r[field + "_p99_ms"], data[c][field + "99_ms"])
        same(r["ready_mean_ms"], r["queue_mean_ms"] + r["send_mean_ms"])
        same(r["post_mean_ms"], r["weighted_ms"] * 2944 / 217)
        same(r["finish_mean_ms"], r["ready_mean_ms"] + r["post_mean_ms"])
        same(2944, sum(r[k + "_tokens"] for k in kinds))
        same(
            r["wall_ms"],
            sum(r[k + "_ms"] for k in kinds) + r["half_skew_ms"] + r["edges_ms"],
        )
        same(
            r["weighted_ms"],
            sum(r[k + "_contribution_ms"] for k in kinds) + r["gap_ms"] + r["clock_ms"],
        )
    windows = ["Original", "Fresh"][: len(COHORTS)]
    groups = list(COHORTS)
    if WITH_FRESH:
        windows.extend(["All", "Pair 11", "Pair 18"])
        groups.extend([STEMS, ["11"], ["18"]])
    out = [
        "| Workers | Cold prefill/s | One position Δ ms | Short prompt Δ ms | Long prompt Δ ms | Imbalance Δ ms | Other Δ ms | Client wall Δ ms |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, group in zip(windows, groups, strict=True):

        def diff(metric, group=group):
            return mean(book[s + "r"][metric] - book[s + "z"][metric] for s in group)

        out.append(
            "| "
            + label
            + " | 57,171 | "
            + " | ".join(
                f"{diff(k):+.1f}"
                for k in (
                    "pure_ms",
                    "small_ms",
                    "large_ms",
                    "half_skew_ms",
                    "edges_ms",
                    "wall_ms",
                )
            )
            + " |"
        )
    return "\n".join(out)


def cohorts(data):
    out = [
        "| Workers | Cold prefill/s | Guard wins | Guard tok/s | Mooncake tok/s | Rate Δ | Weighted Δ ms | Median Δ ms | Send p99 Δ ms | Ready p99 Δ ms |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for group, name in zip(
        COHORTS + ([STEMS] if WITH_FRESH else []), ("Original", "Fresh", "All")
    ):

        def m(key, t, group=group):
            return mean(data[s + t][key] for s in group)

        k = "output_tok_s"
        a, b = m(k, "r"), m(k, "z")
        wins = sum(data[s + "r"][k] > data[s + "z"][k] for s in group)
        line = f"| {name} | 57,171 | {wins}/{len(group)} | {a:.2f} | {b:.2f} | {(a / b - 1) * 100:+.2f}% |"
        for key in METRICS[1:5]:
            v = m(key, "r") - m(key, "z")
            line += " " + (f"{v:+.0f}" if key.endswith("99_ms") else f"{v:+.2f}") + " |"
        out.append(line)
    return "\n".join(out)


def sources(root=None):
    with (D / "sources.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len({r["path"] for r in rows}) == 71
    for r in rows:
        path = Path(r["path"])
        assert not path.is_absolute() and ".." not in path.parts
        assert r["cold_pair_tok_s"] == "57171" and len(r["sha256"]) == 64
        if root is not None:
            assert (
                hashlib.sha256((root / path).read_bytes()).hexdigest() == r["sha256"]
            ), path
    return next(
        r["sha256"] for r in rows if r["path"] == "examples/guard_direct/gd35/worker.py"
    )


def controls(data):
    with (D / "controls.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["case"] in ORDER]
    assert [(x["case"], x["replica"]) for x in rows] == [
        (c, w) for c in ORDER for w in ("0", "1")
    ]
    for k in ["entry_sha256", "join_sha256", "pressure_sha256", "guard_worker_sha256"]:
        hashes = {r[k] for r in rows if r[k]}
        assert len(hashes) == 1 and len(next(iter(hashes))) == 64
    for r in rows:
        assert [
            int(r[k])
            for k in (
                "cold_pair_tok_s",
                "window",
                "finish",
                "schedule_poll",
                "partner",
                "scan_loads",
                "full_hit_partner",
                "ucx_rc",
            )
        ] == [57171, 3, 1, 0, 1, 1, 0, 1]
        assert (
            int(r["readers_only"])
            == int(bool(r["guard_worker_sha256"]))
            == int(r["case"].endswith("r"))
        )
    worker = sources()
    assert {r["guard_worker_sha256"] for r in rows} == {"", worker}
    warnings = {r["case"][:-1] for r in rows if int(r["dmabuf_warning"])}
    clean = [s for s in STEMS if s not in warnings]
    print(
        "DMA-BUF warning pairs",
        sorted(warnings),
        "unflagged pairs",
        clean,
        mean(
            data[s + "r"]["output_tok_s"] - data[s + "z"]["output_tok_s"] for s in clean
        ),
    )


LATENCY = ["slot_ms", "wait_ms", "service_ms", "other_ms", "send_ms", "ready_ms"]


def roots(data):
    samples = {c: {} for c in ORDER}
    for row in read("roots"):
        item = int(row["item"])
        case = row["case"]
        assert item not in samples[case] and 1 <= item <= 217
        r = {k: float(v) for k, v in row.items() if k != "case"}
        assert r["prompt"] >= 4096 and r["initial"] == 1 and not r["hit"]
        assert math.isclose(r["slot_ms"] + r["send_ms"], r["ready_ms"], abs_tol=1e-5)
        assert math.isclose(
            r["wait_ms"] + r["service_ms"] + r["other_ms"], r["send_ms"], abs_tol=1e-5
        )
        assert min(r[k] for k in LATENCY if k != "other_ms") >= 0
        samples[case][item] = r
    for c, a in samples.items():
        assert len(a) == 30 and a.keys() == samples[ORDER[0]].keys()
        assert all(r["prompt"] == samples[ORDER[0]][k]["prompt"] for k, r in a.items())
        for k in ("send", "ready"):
            values = sorted(a.values(), key=lambda r: -r[k + "_ms"])
            assert [r[k + "_rank"] for r in values[:3]] == [1, 2, 3]
            assert math.isclose(values[2][k + "_ms"], data[c][k + "99_ms"])
    for c in ["07r", "07z"]:
        x = samples[c][56]
        assert x["prompt"] == 16320 and x["send_rank"] == 3 and x["worker"] == 0
    return samples


def breakdown(data):
    samples = roots(data)
    for title, test in (
        ("30 cold prompts", lambda c, i, q: True),
        ("Send p99", lambda c, i, q: q["send_rank"] == 3),
        ("Pair 07, request 56", lambda c, i, q: c.startswith("07") and i == 56),
    ):
        arms = []
        for t in ("r", "z"):
            selected = [
                q
                for c, a in samples.items()
                if c.endswith(t)
                for i, q in a.items()
                if test(c, i, q)
            ]
            arms.append({k: mean(q[k] for q in selected) for k in LATENCY})
        yield title, arms


def delays(data):
    out = [
        "| Requests | Stack | Cold prefill/s | Client slot ms | Worker wait ms | Admission to first retirement ms | Other ms | Send ms | Ready ms |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for title, arms in breakdown(data):
        for label, a in zip(("Guard", "Mooncake"), arms, strict=True):
            out.append(
                f"| {title} | {label} | 57,171 | "
                + " | ".join(f"{a[k]:,.1f}" for k in LATENCY)
                + " |"
            )
    return "\n".join(out)


def stats(data):
    d = delta(data, "output_tok_s")
    m = mean(d)
    radius = (
        (2.5705818356 if WITH_FRESH else 3.182446305284263)
        * stdev(d)
        / math.sqrt(len(d))
    )
    loo = [mean(d[:i] + d[i + 1 :]) for i in range(len(d))]
    print(
        "wins",
        sum(x > 0 for x in d),
        "rate difference",
        m,
        "percent",
        100 * m / average(data, "output_tok_s", "z"),
    )
    print("paired 95% t", m - radius, m + radius, "leave one out", min(loo), max(loo))
    print(
        "first versus second",
        *[
            mean(x for x, s in zip(d, STEMS, strict=True) if order(s) == first)
            for first in ("Guard", "Mooncake")
        ],
    )
    for k in [
        *METRICS[1:],
        "wall_s",
        "decode_rounds",
        "mean_width",
        "extra_fresh",
        "fresh_skew",
        "preemptions",
    ]:
        print(
            k,
            *[
                round(x, 4)
                for x in (
                    average(data, k, "r"),
                    average(data, k, "z"),
                    mean(delta(data, k)),
                )
            ],
        )
    print("loads ordinary pages", exposure())
    print("matched intervals", sum(map(len, matching().values())))


if __name__ == "__main__":
    assert __debug__
    if "--verify-source" in sys.argv:
        sources(Path(sys.argv[sys.argv.index("--verify-source") + 1]))
        print("Verified the measured source files")
        sys.exit()
    data = load()
    stats(data)
    controls(data)
    for text in (
        cohorts(data),
        table(data),
        comparison(data),
        components(data),
        agreement(),
        delays(data),
    ):
        if "--preview" in sys.argv:
            print(text)
        else:
            assert text in (D / "README.md").read_text()
