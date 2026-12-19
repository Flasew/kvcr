# SPDX-License-Identifier: Apache-2.0
"""Reconcile the public GLM-5.3 aggregate tables. Python 3.10+ standard library."""

import csv
from collections import Counter
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent


def read(file):
    with (HERE / (file + ".csv")).open() as f:
        data = list(csv.DictReader(f))
    assert data and all(r["cold_pair_tok_s"] == "57171" and None not in r for r in data)
    return data


def keyed(table, fields):
    rows = read(table)
    mapped = {tuple(r[k] for k in fields.split()): r for r in rows}
    assert len(mapped) == len(rows)
    return mapped


def history():
    for name in ["original", "retest"]:
        population = read(name + "-cases")
        fallbacks = read(name + "-fallbacks")
        total = Counter((r["study"], r["case"], r["worker"]) for r in fallbacks)
        assert all(r["token_count"] == "0" for r in fallbacks)
        seen = set()
        for r in population:
            key = r["study"], r["case"], r["worker"]
            assert key not in seen
            seen.add(key)
            assert int(r["fallbacks"] or 0) == total[key]
        assert set(total) <= seen
        if name == "original":
            first = [int(r["step"]) for r in fallbacks if r["ordinal"] == "1"]
            assert len(fallbacks) == 146 and len(first) == 116
            assert (min(first), median(first), max(first)) == (163, 192.5, 280)
            coverage = read("first_restore/coverage")
            assert len(coverage) == 48
            for study, step, later in [
                ("joint_queue", 26.5, 122.5),
                ("retest", 27.5, 121),
            ]:
                records = [r for r in coverage if r["study"] == study]
                assert len(records) == 24
                assert median(int(r["step"]) for r in records) == step
                assert (
                    median(int(r["later_decode_only_rounds"]) for r in records) == later
                )
        cases = read(name + "-control-workers")
        for r in read(name + "-controls"):
            diffs = [
                float(t["saving_ms"])
                for t in cases
                if all(t[k] == r[k] for k in ["split", "width", "match"])
            ]
            assert len(diffs) == int(r["workers_both"])
            assert sum(x > 0 for x in diffs) == int(r["faster_after"])
            if diffs:
                assert isclose(
                    median(diffs), float(r["median_saving_ms"]), abs_tol=1e-9
                )
        workers = [
            t
            for t in read(name + "-within-worker")
            if t["width"] == "one" and t["method"] == "raw"
        ]
        (total,) = [
            r
            for r in read(name + "-comparison")
            if r["study"] == "all" and r["width"] == "one" and r["method"] == "raw"
        ]
        assert len(workers) == int(total["workers_both"])
        assert sum(
            float(r["before_ms"]) > float(r["after_ms"]) for r in workers
        ) == int(total["workers_faster"])
        for key, metric in [
            ("before_ms", "workers_before_ms"),
            ("after_ms", "workers_after_ms"),
            ("before_minus_after_ms", "worker_saving_ms"),
        ]:
            assert isclose(
                median(float(r[key]) for r in workers),
                float(total[metric]),
                abs_tol=1e-9,
            )
        print(
            name,
            len(workers),
            "eligible replicas, median saving (ms)",
            round(float(total["worker_saving_ms"]), 3),
        )


def dispatch():
    timelines = keyed("dispatch", "case worker")
    bursts = keyed("burst", "case worker")
    handlers = keyed("handler", "case worker")
    assert timelines.keys() == bursts.keys() == handlers.keys()
    order = ["72r", "72z", "73z", "73r"]
    assert list(timelines) == [(c, w) for c in order for w in "01"]
    for c in order:
        assert sum(int(bursts[c, w]["complete"]) for w in "01") == 32
        for w in "01":
            t, b, h = timelines[c, w], bursts[c, w], handlers[c, w]
            assert b["complete"] == b["initial_requests"] and not b["missing"]
            assert isclose(float(b["first_admitted_total"]), float(t["total"]))
            fields = list(t)
            path = fields[fields.index("arrival_order") : fields.index("handler_count")]
            assert all(float(t[k]) >= 0 for k in path)
            assert isclose(
                sum(float(t[k]) for k in path), float(t["total"]), abs_tol=1e-6
            )
            assert isclose(
                float(t["tokens_first"]) - float(t["handler_first"]),
                float(h["first_handler_to_tokens_ms"]),
                abs_tol=1e-6,
            )
            assert int(b["task_tp_n"]) == 1 and int(b["task_tp_out_n"]) == 1
            assert int(h["later_entries"]) >= 1
        print(
            c,
            "mean first step, handler wall and thread CPU (ms)",
            *(
                round(mean(float(tab[c, w][k]) for w in "01"), 3)
                for tab, k in [
                    (timelines, "total"),
                    (handlers, "first_handler_to_tokens_ms"),
                    (handlers, "first_handler_cpu_ms"),
                ]
            ),
        )
    print(
        "Subsequent entries",
        sum(int(r["later_entries"]) for r in handlers.values()),
        "max ms",
        max(float(r["later_max_ms"]) for r in handlers.values()),
    )


def pilot():
    for folder, filename in [("fanout_probe", "header"), ("late_probe", "late")]:
        root = HERE / folder
        identity = json.loads((root / "identity.json").read_bytes())
        assert (
            sha256((root / (filename + ".patch")).read_bytes()).hexdigest()
            == identity["sha256"]
        )
        if filename == "header":
            early_sha = identity["sha256"]
        else:
            assert identity["parent"] == early_sha
    data = read("clients")
    timing = keyed("timing", "case")
    clients = {r["case"]: r for r in data}
    batches = [
        ["82r", "82z", "92r"],
        ["93r", "83z", "83r"],
        ["84z", "84r"],
        ["85r", "85z"],
    ]
    if "86r" in clients:
        batches.append(["86r", "86z"])
    if "89r" in clients:
        import exposure

        exposure.compare()
        assert batches[-1] == ["86r", "86z"]
        batches.append(["89r"])
        seen = keyed("deliveries", "case worker")
        assert set(seen) == {("89r", "0"), ("89r", "1")}
        for r in seen.values():
            assert (
                int(r["activated"]) == 1
                and int(r["pages"]) >= 32
                and int(r["width"]) > 0
            )
            assert 0 <= float(r["post_forward_tail_ms"]) <= float(r["all_rank_ms"])
        id_record = json.loads((HERE / "first_restore/identity.json").read_bytes())
        assert (
            sha256((HERE / "first_restore/first.patch").read_bytes()).hexdigest()
            == id_record["sha256"]
        )
    order = [c for b in batches for c in b]
    assert list(clients) == order and len(order) == len(data)
    status = keyed("activation", "case worker")
    assert set(status) == {(c, w) for c in order for w in "01"}
    totals = Counter((r["case"], r["worker"]) for r in read("intervals"))
    studies = ["hdr_trial"] + (["late_trial"] if "86r" in clients else [])
    if "89r" in clients:
        studies.append("real_trial")
    owners = {}
    for study in studies:
        owners.update(keyed(study + "-owners", "case replica"))
        for row in read(study + "-agreement"):
            assert row["control"].endswith("z")
            assert (
                0
                <= int(row["same_output"])
                <= int(row["same_first"])
                <= int(row["requests"])
                <= 217
            )
    assert set(owners) == {(c, w) for c in clients if c.endswith("r") for w in "01"}
    assert set(timing) == {(c,) for c in clients}
    for b in batches:
        for pos, c in enumerate(b, 1):
            t = clients[c]
            clock = timing[c,]
            assert isclose(float(clock["wall_ms"]), 1000 * float(t["wall_s"]))
            assert isclose(
                sum(
                    float(clock[k])
                    for k in ("one_ms", "mixed_ms", "half_skew_ms", "edges_ms")
                ),
                float(clock["wall_ms"]),
            )
            assert isclose(
                float(clock["one_ms"]),
                int(clock["one_rounds"]) * float(clock["one_mean_ms"]) / 2,
            )

            assert int(t["preemptions"]) == sum(
                len(status[c, w]["preempted_steps"].split()) for w in "01"
            )
            assert (
                int(t["position"]) == (2 if c == "89r" else pos) and t["block"] == c[1]
            )
            assert t["requests"] == "217" and t["outputs"] == "3161"
            assert isclose(3161 / float(t["wall_s"]), float(t["output_tok_s"]))
            assert int(t["fresh0"]) + int(t["fresh1"]) == 659200 + int(t["extra_fresh"])
            assert isclose(
                float(t["reuse_pct"]), 100 * (1 - int(t["extra_fresh"]) / 2303616)
            )
            assert all(
                (
                    t[k] == "0"
                    or (
                        t["arm"] == "Mooncake"
                        and t[k] == ""
                        and k
                        in (
                            "failed_rank_keys",
                            "failed_receives",
                            "initial_credit_mismatches",
                        )
                    )
                )
                for k in [
                    "client_errors",
                    "idle_holds",
                    "failed_rank_keys",
                    "failed_receives",
                    "initial_credit_mismatches",
                ]
            )
            for w in "01":
                a = status[c, w]
                assert a["arm"] == t["arm"]
                assert int(a["quiet_intervals"]) == totals[c, w]
                assert int(a["early_headers"]) == 4 * int(t["arm"] == "Early")
                assert int(a["late_headers"]) == 4 * int(t["arm"] == "Late")
                if c.endswith("z"):
                    continue
                r = owners[c, w]
                assert int(a["loads"]) == int(r["load_jobs"])
                assert int(r["max_assigned"]) <= int(r["capacity_per_rank"])
                assert int(r["offers"]) == int(r["submitted"]) + int(r["suppressed"])
                for k, v in [
                    ("stored_pages", "submitted"),
                    ("load_pages", "load_pages"),
                ]:
                    assert sum(int(r[k + "_r" + i]) for i in "0123") == int(r[v])
    metrics = ["output_tok_s", "median_ms", "weighted_ms", "send99_ms", "ready99_ms"]
    print("Guard minus Mooncake:", *metrics)
    for arm in ["Guard", "Early", "Late", "Real"]:
        pairs = [
            (t, clients["86z" if c == "89r" else "8" + c[1] + "z"])
            for c, t in clients.items()
            if t["arm"] == arm
        ]
        if pairs:
            print(
                arm,
                len(pairs),
                *(
                    round(mean(float(t[k]) - float(u[k]) for t, u in pairs), 3)
                    for k in metrics
                ),
            )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable assertions")
    history()
    dispatch()
    pilot()
