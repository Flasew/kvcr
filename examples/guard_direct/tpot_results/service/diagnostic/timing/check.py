# SPDX-License-Identifier: Apache-2.0
"""Rebuild time partitions and first-use checks from mean TP4 durations."""

import csv
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

D = Path(__file__).resolve().parent
PAIRS = (
    ("31r", "31z"),
    ("32r", "31z"),
    ("33r", "33z"),
    ("34r", "34z"),
    ("36r", "36z"),
    ("71r", "71z"),
)
METRICS = ("graph", "rest", "prefill", "between", "residual")


def read(name):
    with (D / (name + ".csv")).open() as f:
        rows = list(csv.DictReader(f))
    assert rows and all(r["cold_pair_tok_s"] == "57171" for r in rows)
    return rows


def load():
    clients = {r["case"]: r for r in read("clients")}
    assert set(clients) == {c for p in PAIRS for c in p}
    groups = defaultdict(list)
    for r in read("guard") + read("moon"):
        c, w = r["case"], int(r["replica"])
        assert c in clients and w in (0, 1)
        v = {
            k: float(x) if k.endswith("ms") else int(x)
            for k, x in r.items()
            if k != "case"
        }
        b = groups[c, w]
        assert v["seq"] == len(b) + 1 and v["full"] in (0, 1)
        assert (v["graph_ms"] > 0) == bool(v["full"]) and v["step_ms"] >= v[
            "graph_ms"
        ] - 0.02
        assert v["between_steps_ms"] >= 0 and v["step_ms"] > 0
        assert (
            v["total"] == v["prefill"] + v["decode"] and v["total"] >= v["requests"] > 0
        )
        assert v["prefill"] or v["full"]
        b.append(v)
    assert len(groups) == 2 * len(clients)
    summary = {}
    for c, r in clients.items():
        assert int(r["requests"]) == 217 and int(r["outputs"]) == 3161
        elapsed = float(r["wall_s"]) * 1000
        assert math.isclose(elapsed * float(r["output_tok_s"]), 3161000)
        rows = groups[c, 0] + groups[c, 1]
        full = [s for s in rows if s["full"]]
        pre = [s for s in rows if not s["full"]]
        assert len(rows) == len(full) + len(pre)
        out = {
            "graph": sum(s["graph_ms"] for s in full) / 2,
            "rest": sum(s["step_ms"] - s["graph_ms"] for s in full) / 2,
            "prefill": sum(s["step_ms"] for s in pre) / 2,
            "between": sum(s["between_steps_ms"] for s in rows) / 2,
        }
        out["residual"] = elapsed - sum(out.values())
        out.update(
            elapsed=elapsed,
            n=len(full),
            m=len(pre),
            mixed=sum(s["decode"] > 0 for s in pre),
        )
        summary[c] = out
    return summary, groups


def clocks(summary):
    lines = [
        "| Pair | Cold prefill/s | Inside FULL | Rest of FULL step | Other steps | Between steps | Residual | Wall Δ |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for a, b in PAIRS:
        times = [summary[a][k] - summary[b][k] for k in (*METRICS, "elapsed")]
        assert math.isclose(sum(times[:-1]), times[-1], abs_tol=0.0001)
        lines.append(
            f"| {a} − {b} | 57,171 | " + " | ".join(f"{v:+.1f}" for v in times) + " |"
        )
    return "\n".join(lines)


def service(summary):
    lines = [
        "| Client | Cold prefill/s | FULL calls | Mean graph ms | Other steps | Mixed | Output tok/s | Weighted TPOT ms | Send p99 s | Ready p99 s |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in read("clients"):
        c = r["case"]
        t = summary[c]
        lines.append(
            f"| {c} | 57,171 | {t['n']} | {2 * t['graph'] / t['n']:.2f} | {t['m']} | {t['mixed']} | {float(r['output_tok_s']):.2f} | {float(r['weighted_ms']):.2f} | {float(r['send99_ms']) / 1e3:.3f} | {float(r['ready99_ms']) / 1e3:.3f} |"
        )
    return "\n".join(lines)


def caps(groups):
    lines = [
        "| Run | Cold prefill/s | Drops per replica | Capped steps | Mean ms | Median ms |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for c in PAIRS[-1]:
        for drop in (0, 1):
            values = []
            for w in (0, 1):
                subset = [
                    r["step_ms"]
                    for r in groups[c, w]
                    if r["total"] == 16384 and not r["full"]
                ]
                assert len(subset) > 1
                values.extend(subset[drop:])
            lines.append(
                f"| {c} | 57,171 | {drop} | {len(values)} | {mean(values):.2f} | {median(values):.2f} |"
            )
    return "\n".join(lines)


def sensitivity(s, g):
    a, b = PAIRS[-1]
    x, y = s[a], s[b]

    def attrs(c):
        return {
            (w, *(r[k] for k in ("total", "requests", "prefill", "decode", "context")))
            for w in (0, 1)
            for r in g[c, w]
            if not r["full"]
        }

    assert not (attrs(a) & attrs(b))
    # Arithmetic check on a frozen mix, no causal rescheduling assumed.
    by_count = (x["n"] - y["n"]) * y["graph"] / y["n"]
    by_mean = x["graph"] - y["graph"] - by_count
    saved = x["n"] * 0.2995 / 2
    print(
        "count, mean (ms)",
        by_count,
        by_mean,
        "fixed sensitivity (ms)",
        saved,
        "tok/s",
        3161000 / (x["elapsed"] - saved),
    )
    for c in s:
        first = sum(g[c, w][0]["step_ms"] for w in (0, 1)) / 2
        print(
            c,
            "mean first ms",
            round(first, 3),
            "remaining other ms",
            round(s[c]["prefill"] - first, 3),
        )


if __name__ == "__main__":
    assert __debug__
    s, g = load()
    sensitivity(s, g)
    for section in (clocks(s), caps(g), service(s)):
        print(section)
        if "--preview" not in sys.argv:
            assert section in (D / "README.md").read_text()
