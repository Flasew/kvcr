"""Verify public Guard event and agreement totals. Run python3 -B verify_effects.py."""

import csv
from itertools import combinations, product
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
COLD = 57171
ORDERS = {
    "i": ["guz", "gzu", "zug", "ugz", "uzg", "zgu"],
    "k": ["uzg", "zug", "ugz", "gzu", "zgu", "guz"],
}
CASES = {
    f"{h}{b}{a}": i
    for h, orders in ORDERS.items()
    for b, s in enumerate(orders, 1)
    for i, a in enumerate(s, 1)
}
RANK = [
    "rank_stores",
    "empty_stores",
    "grouped_stores",
    "groups",
    "events",
    "events_saved",
    "waited_jobs",
    "grouped_waited_jobs",
    "grouped_waiters",
    "waiters",
    "distinct_fresh",
    "reoffers",
    "recomputed",
    "stored_pages",
    "owner_load_pages",
    "rank_loads",
    "shared_reads",
    "reader_pages",
    "reader_misses",
    "failed_keys",
    "exchange_failures",
]
GUARD = [
    "store_jobs",
    "load_jobs",
    "offers",
    "suppressed",
    "resumed_tokens",
    "shared_load_jobs",
    "shared_load_pages",
    "certified_load_jobs",
    "input_gate_jobs",
    "failed_receives",
]
SUBSETS = ("", "both_ext_")


def read(name):
    with (HERE / f"{name}.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert rows and all(int(r["cold_pair_tok_s"]) == COLD for r in rows)
    return rows


def total(rows, k):
    return sum(int(r[k]) for r in rows)


def matches(cases):
    """Same-host pairs. For each Mooncake repeat pair count only one orientation."""
    for h in sorted({c[0] for c in cases}):
        z = sorted(c for c in cases if c[0] == h and c[-1] == "z")
        for a, b in product((c for c in cases if c[0] == h and c[-1] != "z"), z):
            yield a, b, "paired" if a[:-1] == b[:-1] else "other"
        for a, b in combinations(z, 2):
            yield a, b, "repeat"


def rank_check(r):
    x = {k: int(r[k]) for k in RANK}
    assert min(x.values()) >= 0
    assert (r["case"][-1] == "u") == (x["groups"] > 0)
    assert (
        x["events_saved"]
        == x["grouped_stores"] - x["groups"]
        == x["rank_stores"] - x["events"]
    )
    assert 2 * x["groups"] <= x["grouped_stores"] <= x["rank_stores"]
    assert not x["grouped_stores"] or x["groups"]
    assert x["grouped_waiters"] <= x["groups"]
    assert x["grouped_waiters"] <= x["grouped_waited_jobs"] <= x["grouped_stores"]
    assert bool(x["grouped_waiters"]) == bool(x["grouped_waited_jobs"])
    assert (
        x["waiters"]
        == x["waited_jobs"] - x["grouped_waited_jobs"] + x["grouped_waiters"]
    )
    assert x["waiters"] <= x["events"]
    assert (
        x["waited_jobs"] - x["grouped_waited_jobs"]
        <= x["rank_stores"] - x["grouped_stores"]
    )
    assert x["waited_jobs"] <= x["rank_stores"] - x["empty_stores"] <= x["stored_pages"]
    assert x["stored_pages"] == x["distinct_fresh"] + x["reoffers"] + x["recomputed"]
    assert x["reader_misses"] == x["failed_keys"] == x["exchange_failures"] == 0


def verify(effects, ranks, agreement):
    assert __debug__
    assert len(effects) == len(CASES) and {r["case"] for r in effects} == CASES.keys()
    assert len(ranks) == 192
    assert len(agreement) == 174 and {
        (r["case"], r["control"], r["match"]) for r in agreement
    } == set(matches(CASES))
    for r in agreement:
        assert int(r["requests"]) == 217
        for p in SUBSETS:
            assert (
                0
                <= int(r[p + "whole"])
                <= int(r[p + "first"])
                <= int(r[p + "requests"])
                <= 217
            )
        assert all(int(r["both_ext_" + k]) <= int(r[k]) for k in ("first", "whole"))
    for e in effects:
        c = e["case"]
        assert (
            int(e["position"]) == CASES[c]
            and int(e["requests"]) == 217
            and int(e["outputs"]) == 3161
        )
        assert (
            int(e["client_errors"])
            == int(e["credit_mismatches"])
            == int(e["idle_holds"])
            == 0
        )
        assert 0 <= float(e["active_min_coverage"]) <= 1
        assert (float(e["active_min_coverage"]) >= 0.95) == (
            e["active_cores_per_worker"] != ""
        )
        assert (
            int(e["fresh_tokens"]) + int(e["external_tokens"]) + int(e["gpu_tokens"])
            == 2962816
        )
        # Each Z trial has 5 distinct Z controls. Count their unordered pairs once in summaries.
        comp = [
            r
            for r in agreement
            if r["match"] != "other"
            and (r["case"] == c or (r["match"] == "repeat" and r["control"] == c))
        ]
        for k in ("requests", "first", "whole"):
            assert int(e["vs_z_" + k]) == total(comp, k)
        if c.endswith("z"):
            assert all(e[k] == "" for k in GUARD + RANK)
            continue
        rr = [r for r in ranks if r["case"] == c]
        assert {(int(r["worker"]), int(r["rank"])) for r in rr} == set(
            product(range(2), range(4))
        )
        for r in rr:
            rank_check(r)
        for i in range(2):
            worker = [r for r in rr if int(r["worker"]) == i]
            for k in ("rank_stores", "rank_loads", "shared_reads", "reader_pages"):
                assert len({int(r[k]) for r in worker}) == 1
            assert int(worker[0]["shared_reads"]) <= int(worker[0]["rank_loads"])
            assert int(worker[0]["reader_pages"]) <= total(worker, "owner_load_pages")
        for k in RANK:
            assert total(rr, k) == int(e[k]), (c, k)
        v = {k: int(e[k]) for k in RANK + GUARD}
        assert min(v.values()) >= 0 and v["failed_receives"] == 0
        assert v["offers"] - v["suppressed"] == v["stored_pages"]
        assert (
            v["rank_stores"] == 4 * v["store_jobs"]
            and v["rank_loads"] == 4 * v["load_jobs"]
        )
        assert (
            v["shared_reads"] == 4 * v["shared_load_jobs"]
            and v["reader_pages"] == 4 * v["shared_load_pages"]
        )
        assert (
            v["input_gate_jobs"]
            <= v["certified_load_jobs"]
            <= v["shared_load_jobs"]
            <= v["load_jobs"]
        )
        assert v["shared_load_pages"] <= v["owner_load_pages"]
        assert (
            64 * v["owner_load_pages"]
            == int(e["external_tokens"]) + v["resumed_tokens"]
        )


def summary(effects, agreement):
    for lane, arm in product(("i", "k", "ik"), "guz"):
        trials = [r for r in effects if r["case"][0] in lane and r["case"][-1] == arm]
        pairs = [
            r
            for r in agreement
            if r["case"][0] in lane and r["case"][-1] == arm and r["match"] != "other"
        ]
        repeats = [
            r for r in agreement if r["case"][0] in lane and r["match"] == "repeat"
        ]
        out = {
            "host_pair": lane,
            "arm": arm,
            "cold_pair_tok_s": COLD,
            "trials": len(trials),
            "comparisons": len(pairs),
        }
        for p in SUBSETS:
            n = total(pairs, p + "requests")
            out[p + "requests"] = n
            for k in ("first", "whole"):
                t = out[p + k] = total(pairs, p + k)
                out[p + k + "_pct"] = f"{100 * t / n:.5f}" if n else ""
                m = total(repeats, p + "requests")
                out[p + k + "_minus_repeat_pp"] = (
                    f"{100 * (t / n - total(repeats, p + k) / m):.5f}"
                    if arm != "z" and n and m
                    else ""
                )
        for k in ("client_errors", "credit_mismatches", "preemptions", "idle_holds"):
            out[k] = total(trials, k)
        cores = [
            float(r["active_cores_per_worker"])
            for r in trials
            if r["active_cores_per_worker"] != ""
        ]
        out["cpu_trials"] = len(cores)
        out["mean_cores_per_worker"] = f"{mean(cores):.5f}" if cores else ""
        for k in GUARD + RANK:
            out[k] = total(trials, k) if arm != "z" else ""
        for k in ("events", "waiters", "waited_jobs"):
            out[k + "_per_100_stores"] = (
                f"{100 * out[k] / out['rank_stores']:.5f}" if arm != "z" else ""
            )
        yield {k: str(v) for k, v in out.items()}


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    trials, ranks, pairs = map(read, ("effects", "ranks", "agreement"))
    verify(trials, ranks, pairs)
    assert list(summary(trials, pairs)) == read("summary")
    print(
        "PASS 36 replays, 192 Guard rank rows, 174 comparisons, 9 summary rows. Cold pair 57,171 tok/s."
    )
    for r in read("summary"):
        print(
            r["host_pair"],
            r["arm"],
            "first %",
            r["first_pct"],
            "whole %",
            r["whole_pct"],
            "events",
            r["events"] or "n/a",
            "waiters",
            r["waiters"] or "n/a",
        )


if __name__ == "__main__":
    main()
