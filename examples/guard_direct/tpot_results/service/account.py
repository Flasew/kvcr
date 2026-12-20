# SPDX-License-Identifier: Apache-2.0
"""Check per-run accounting and rebuild the tables in account.md."""

import csv
import math
import statistics as st
import sys

from compare_paths import GROUPS, ROOT, SOURCES, read


def check(book, partial):
    clients = {}
    for i in range(len(SOURCES)):
        data = read(i)
        assert not clients.keys() & data.keys()
        clients.update(data)
    assert len(clients) == len(book) and (partial or len(book) == 92)
    for case, r in book.items():
        c = clients[case]

        def same(x, y, case=case):
            assert math.isclose(x, y, abs_tol=0.00001), (case, x, y)

        same(r["cold_pair_tok_s"], 57171)
        for v in ("weighted_ms", "gpu_busy_pct", "fresh_skew", "extra_fresh"):
            if v in c:
                same(r[v], float(c[v]))
        same(r["wall_ms"], float(c["wall_s"]) * 1000)
        for v in ("ready", "send"):
            same(r[v + "_p99_ms"], float(c[v + "99_ms"]))
        same(r["ready_mean_ms"], r["queue_mean_ms"] + r["send_mean_ms"])
        same(r["post_mean_ms"], r["weighted_ms"] * 2944 / 217)
        same(r["finish_mean_ms"], r["ready_mean_ms"] + r["post_mean_ms"])
        same(r["sent_finish_mean_ms"], r["send_mean_ms"] + r["post_mean_ms"])
        kinds = ("pure", "small", "large")
        same(2944, sum(r[k + "_tokens"] for k in kinds))
        same(
            r["wall_ms"],
            sum(r[k + "_ms"] for k in kinds) + r["half_skew_ms"] + r["edges_ms"],
        )
        same(
            r["weighted_ms"],
            sum(r[k + "_contribution_ms"] for k in kinds) + r["gap_ms"] + r["clock_ms"],
        )


def pair(a, b):
    d = {k: a[k] - b[k] for k in a}
    count = d["pure_rounds"] * st.mean(x["pure_ms"] / x["pure_rounds"] for x in (a, b))
    duration = st.mean(x["pure_rounds"] for x in (a, b)) * (
        a["pure_ms"] / a["pure_rounds"] - b["pure_ms"] / b["pure_rounds"]
    )
    assert math.isclose(count + duration, d["pure_ms"], abs_tol=0.00001)
    return d | {
        "count": count,
        "duration": duration,
        "mixed": d["small_ms"] + d["large_ms"],
        "rest": d["gap_ms"] + d["clock_ms"],
        "duration_us": 2000 * duration / st.mean(x["pure_rounds"] for x in (a, b)),
    }


def groups(book, partial):
    for label, _, file, selection in GROUPS:
        if file == 0:
            cases = [k[:-1] for i in (0, 1) for k in read(i) if k.endswith("r")]
        else:
            cases = selection.split()
        pairs = [
            (k + "r", k + "z")
            for k in cases
            if not partial or k + "z" in book and k + "r" in book
        ]
        assert pairs and all(a in book and b in book for a, b in pairs)
        yield label, pairs
    yield "Early − disabled Guard", [("78r", "94r"), ("79r", "95r")]
    yield "Placement − local Guard", [("49r", "90r"), ("50r", "91r")]


def table(groups, columns, keys, digits):
    lines = [
        "| Comparison | Pairs | Cold prefill/s | "
        + " | ".join(columns.split("/"))
        + " |",
        "| --- | ---: | ---: | " + " ---: |" * len(keys.split()),
    ]
    assert len(columns.split("/")) == len(keys.split())
    for label, rows in groups.items():
        values = [
            f"{st.mean(r[k] for r in rows):+.{digits}f}".replace("-", "−")
            for k in keys.split()
        ]
        lines.append(f"| {label} | {len(rows)} | 57,171 | " + " | ".join(values) + " |")
    return "\n".join(lines)


def retire_table(book, partial):
    with (ROOT / "retire.csv").open() as f:
        rows = list(csv.DictReader(f))
    data = {(r["case"], r["control"], r["group"]): r for r in rows}
    assert len(data) == len(rows)
    out = [
        "| Comparison | Cold prefill/s | All matches | Median Δ µs | Isolated matches | Median Δ µs | Slower pairs |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    def median(values):
        return f"{st.median(float(v['median_gap_us']) for v in values if int(v['count'])):+.0f}".replace(
            "-", "−"
        )

    for label, pairs in groups(book, partial):
        full = []
        isolated = []
        for a, b in pairs:
            v = {
                k: data.pop((a, b, k)) for k in ("all", "restore", "quiet", "isolated")
            }
            n = {k: int(r["count"]) for k, r in v.items()}
            assert 0 <= n["quiet"] <= n["isolated"] <= n["all"] - n["restore"]
            for k, r in v.items():
                assert r["cold_pair_tok_s"] == "57171" and n[k] >= 0
                for key in ("median_gap_us", "median_sched_us"):
                    assert math.isfinite(float(r[key])) if n[k] else not r[key]
            full.append(v["all"])
            if n["isolated"]:
                isolated.append(v["isolated"])
        nf = sum(int(x["count"]) for x in full)
        ni = sum(int(x["count"]) for x in isolated)
        slower = sum(float(x["median_gap_us"]) > 0 for x in isolated)
        out.append(
            f"| {label} | 57,171 | {nf} | {median(full)} | {ni} | {median(isolated)} | {slower}/{len(isolated)} |"
        )
    assert not data
    return "\n".join(out)


def transfers():
    with (ROOT / "diagnostic/short/controls/dispatch.csv").open() as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["case"] in {f"{n}r" for n in range(74, 80)}
        ]
    assert len(rows) == 402 and sum(int(r["jobs"]) for r in rows) == 587
    for group, expected in [
        ("early", (51, 81, 0, 0)),
        ("one", (302, 431, 153, 128.70)),
        ("long", (49, 75, 6, 5.87)),
    ]:
        kept = [
            r
            for r in rows
            if (
                "early"
                if int(r["eligible"])
                else "one"
                if not int(r["multi"])
                else "long"
            )
            == group
        ]
        offsets = [float(r["cleanup_after_retirement_us"]) for r in kept]
        assert (
            len(kept),
            sum(int(r["jobs"]) for r in kept),
            sum(x > 0 for x in offsets),
            round(sum(max(0, x) for x in offsets) / 12000, 2),
        ) == expected


def main():
    assert __debug__
    partial = "--partial" in sys.argv
    with (ROOT / "account.csv").open() as f:
        items = list(csv.DictReader(f))
    book = {
        r["case"]: {k: float(v) for k, v in r.items() if k != "case"} for r in items
    }
    assert len(book) == len(items)
    check(book, partial)
    data = {
        label: [pair(book[a], book[b]) for a, b in pairs]
        for label, pairs in groups(book, partial)
    }
    transfers()
    tables = [
        table(
            data,
            "Queue/Send TTFT/Ready TTFT/After first/Ready to end/Ready to end p99",
            "queue_mean_ms send_mean_ms ready_mean_ms post_mean_ms finish_mean_ms finish_p99_ms",
            2,
        ),
        table(
            data,
            "One position/Small mixed/Large mixed/Other/Weighted TPOT",
            "pure_contribution_ms small_contribution_ms large_contribution_ms rest weighted_ms",
            2,
        ),
        table(
            data,
            "Round count/Round duration/Mixed rounds/Edges/Half finish gap/Client time",
            "count duration mixed edges_ms half_skew_ms wall_ms",
            1,
        ),
    ]
    tables.append(retire_table(book, partial))
    for body in tables:
        print(body)
        print()
        if not partial:
            assert body in (ROOT / "account.md").read_text()
    for label, values in data.items():
        print(
            label,
            "duration term positive",
            sum(v["duration"] > 0 for v in values),
            "of",
            len(values),
            "mean per-round gap (us)",
            round(st.mean(v["duration_us"] for v in values), 1),
        )


if __name__ == "__main__":
    main()
