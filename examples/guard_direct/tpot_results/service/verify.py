# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Verify the GLM-5.3 service aggregates and reproduce the paired comparisons.

Run with Python 3.10+ and the standard library. Use --preview only for incomplete
two-arm data. All reported differences are the left replay minus its reference.
"""

import argparse
import csv
import math
from collections import Counter, defaultdict
from itertools import accumulate, combinations
from pathlib import Path
from statistics import mean, median

if not __debug__:
    raise RuntimeError("Enable Python assertions to run the checks")

HERE = Path(__file__).resolve().parent
COLD = 57171
V = ["rz", "zr", "zr", "rz", "zr", "rz", "rz", "zr"]
N = ["rz", "zr", "zr", "rz", "rz", "zr"]
BASE = ("phase", "refill")
JOINT = (*BASE, "joint_queue")
SHARED = ("joint_queue", "metadata")
ORDERS = {
    "phase": {"h7": "pgz", "h8": "zgp", "d7": "zgp", "d8": "pgz"},
    "refill": {
        host + str(i): order if host == "v" else order[::-1]
        for host in "vo"
        for i, order in enumerate(V, 1)
    },
    **{
        study: {
            host + str(i): order if host == hosts[0] else order[::-1]
            for host in hosts
            for i, order in enumerate(N, 2)
        }
        for study, hosts in (("joint_queue", "np"), ("metadata", "12"))
    },
}
PAIRS = {study: ("pg", "pz", "gz") if study == "phase" else ("rz",) for study in ORDERS}
# CSV column lists are kept compact for comparison with the headers.
# ruff: noqa: SIM905
STATES = (
    "not_submitted submitted queued gathering preparing pre_gate input_wait "
    "pre_native native barrier cleanup done"
).split()
CPU_METRICS = (
    "pre_other active_cores active_main active_other active_system "
    "active_throttled_ms active_queue_ms active_off_ms"
).split()
METRICS = (
    "output_tok_s median_ms weighted_ms p95_ms p99_ms send99_ms ready99_ms "
    "gpu_busy_pct reuse_pct mean_ms median16_ms slow_pct mean_width extra_fresh "
    "fresh_skew gpu_tokens external_tokens preemptions wall_s"
).split() + CPU_METRICS
ENDPOINTS = (
    "case block position cold_pair_tok_s requests outputs median_ms mean_ms "
    "weighted_ms p95_ms p99_ms median16_ms slow_pct output_tok_s wall_s send99_ms "
    "ready99_ms gpu_busy_pct reuse_pct extra_fresh fresh0 fresh1 gpu_tokens "
    "external_tokens mean_width decode_rounds short_s larger_s decode_s "
    "remaining_s preemptions hold joined idle_holds client_errors failed_rank_keys "
    "failed_receives initial_credit_mismatches fresh_skew resumed_tokens"
).split()
WORKER = "case worker cold_pair_tok_s".split()
OWNER = (
    "store_jobs load_jobs offers suppressed submitted reconstructed_reoffers "
    "recomputed_pages recomputed_suppressed recomputed_submitted "
    "distinct_fresh_pages load_pages max_assigned capacity_per_rank"
).split() + [
    f"{kind}_pages_r{i}" for kind in ("stored", "load", "distinct") for i in range(4)
]
CPU = WORKER + [
    f"{period}_{k}"
    for period in ("pre", "active")
    for k in "samples coverage cores main other system throttled_ms queue_ms off_ms".split()
]
SIZES = WORKER + "pages shared_jobs fallback_jobs gated_jobs".split()
STORE_COUNTS = (
    "rank_jobs shared_jobs groups event_count wait_count events_saved".split()
)
METADATA_COUNTS = (
    "active_ranks idle_steps skipped_polls sent_polls compact_queries "
    "compact_rank_replies compact_keys"
).split()
READERS = (
    "ranks native_submission striped blocking gathered_pages dma_window_pages "
    "reader_drain shared_store_event phase_timing gated_jobs "
    "dma_drain_pages native_event_spin compact_lru misses shared_jobs shared_pages "
    "h2d_bytes expected_dma_windows jobs_crossing_drain expected_periodic_drains"
).split()
OUTPUT = "case control cold_pair_tok_s subset requests same_first same_output first_pct whole_pct".split()
INTERVALS = (
    WORKER
    + (
        "step jobs pages gated_jobs earliest_unfinished at_next "
        "cleanup_minus_retirement_ms elapsed_ms native_at_retirement native_overlap_ms"
    ).split()
    + [f"{p}_{s}" for p in ("ranks", "next") for s in STATES]
)
# Only the metadata study can require an immediate restart with mixed visibility.
# Both event tables use local step numbers, never request or worker job IDs.
RESTART_FIELDS = (
    WORKER
    + "store_step preempt_step restart_step stored_pages gpu_pages recomputed_suppressed".split()
)
EVENTS = {
    "immediate-restarts": RESTART_FIELDS
    + ["recomputed_pages", "recomputed_submitted", "reconstructed_reoffers"]
    + [f"{k}_r{i}" for k in ("stored", "gpu", "late") for i in range(4)]
    + [f"delta_r{i}_ms" for i in range(4)],
    "restored-restarts": RESTART_FIELDS
    + [
        "restore_step",
        "restored_pages",
        "owner",
        "elapsed_ms",
        "cleanup_before_restore_ms",
    ],
}
SCHEMA = {
    **EVENTS,
    "endpoints": ENDPOINTS,
    "workers": WORKER + OWNER + READERS,
    "cpu": CPU,
    "sizes": SIZES,
    "store-events": WORKER + ["enabled"] + STORE_COUNTS,
    "metadata-counts": WORKER + METADATA_COUNTS,
    "agreement": OUTPUT,
    "intervals": INTERVALS,
}
TEXT = {"case", "control", "subset", "earliest_unfinished", "at_next"}
FLOAT = (
    {
        k
        for k in ENDPOINTS + INTERVALS + OUTPUT
        if k.endswith(("_ms", "_pct", "_s")) and k != "cold_pair_tok_s"
    }
    | {"mean_width"}
    | {k for fields in EVENTS.values() for k in fields if k.endswith("_ms")}
    | set(CPU[len(WORKER) :]) - {"pre_samples", "active_samples"}
)


def project(row, fields):
    """Normalize the allowlisted source fields before writing any output."""
    result = {}
    for k in fields:
        v = row[k]
        if k in TEXT:
            result[k] = v
        elif v == "" and (k in ("failed_receives", "resumed_tokens") or k in CPU[3:]):
            result[k] = ""
        elif k in FLOAT:
            result[k] = float(v)
            assert math.isfinite(result[k])
        else:
            result[k] = int(v)
            assert result[k] >= 0
    assert result["cold_pair_tok_s"] == COLD
    return result


def close(a, b):
    assert math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-8), (a, b)


def indexed(rows, *fields):
    table = {tuple(row[k] for k in fields): row for row in rows}
    assert len(table) == len(rows), fields
    return table


def blocks(study, seen, preview):
    plan = ORDERS[study]
    if preview and study != "phase":
        plan = {
            b: order for b, order in plan.items() if all(b + a in seen for a in order)
        }
        for host in {b[0] for b in ORDERS[study]}:
            expected = [b for b in ORDERS[study] if b[0] == host]
            covered = [b for b in plan if b[0] == host]
            assert covered == expected[: len(covered)]
    assert plan
    return plan


def check_replays(plan, tables):
    ep = {r["case"]: r for r in tables["endpoints"]}
    assert len(ep) == len(tables["endpoints"])
    assert set(ep) == {b + a for b, order in plan.items() for a in order}
    cpu = indexed(tables["cpu"], "case", "worker")
    assert set(cpu) == {(c, w) for c in ep for w in range(2)}
    for c, r in ep.items():
        assert (r["block"], r["position"]) == (int(c[1]), plan[c[:2]].index(c[-1]) + 1)
        assert r["requests"] == 217 and r["outputs"] == 3161
        assert not any(
            r[k]
            for k in (
                "idle_holds",
                "client_errors",
                "failed_rank_keys",
                "initial_credit_mismatches",
            )
        )
        assert r["failed_receives"] == ("" if c.endswith("z") else 0)
        assert (r["resumed_tokens"] == "") == c.endswith("z")
        fresh = r["fresh0"] + r["fresh1"]
        assert fresh == 659200 + r["extra_fresh"]
        assert fresh + r["gpu_tokens"] + r["external_tokens"] == 2962816
        assert r["fresh_skew"] == abs(r["fresh0"] - r["fresh1"])
        close(r["reuse_pct"], 100 * (1 - r["extra_fresh"] / 2303616))
        close(r["output_tok_s"], 3161 / r["wall_s"])
        close(r["mean_width"], 2944 / r["decode_rounds"])
        close(
            r["wall_s"],
            sum(r[k] for k in ("short_s", "larger_s", "decode_s", "remaining_s")),
        )
        assert 0 < r["median_ms"] <= r["p95_ms"] <= r["p99_ms"]
        assert 0 < r["send99_ms"] <= r["ready99_ms"]
        assert all(0 <= v <= 100 for k, v in r.items() if k.endswith("_pct"))
        for w in range(2):
            u = cpu[c, w]
            for p in ("pre_", "active_"):
                assert 0 <= u[p + "coverage"] <= 1
                covered = u[p + "coverage"] >= 0.95
                for k in (
                    "cores",
                    "main",
                    "other",
                    "system",
                    "throttled_ms",
                    "queue_ms",
                    "off_ms",
                ):
                    assert (u[p + k] != "") == covered
                if covered:
                    assert u[p + "samples"] > 1
                    close(u[p + "cores"], u[p + "main"] + u[p + "other"])
    return ep


def check_owner(u, fresh_tokens):
    """Separate computational repeats from repeats stored by the owner."""
    assert (
        u["offers"] - u["suppressed"]
        == u["submitted"]
        == sum(u[f"stored_pages_r{i}"] for i in range(4))
    )
    assert u["load_pages"] == sum(u[f"load_pages_r{i}"] for i in range(4))
    distinct = u["distinct_fresh_pages"]
    assert distinct == sum(u[f"distinct_pages_r{i}"] for i in range(4))
    assert all(u[f"distinct_pages_r{i}"] <= u[f"stored_pages_r{i}"] for i in range(4))
    # A published owner can suppress a page recomputed after preemption.
    assert 0 <= u["recomputed_suppressed"] <= u["suppressed"]
    assert 0 <= u["recomputed_submitted"] <= u["submitted"]
    assert (
        u["recomputed_suppressed"] + u["recomputed_submitted"] == u["recomputed_pages"]
    )
    assert (
        u["submitted"]
        == distinct + u["reconstructed_reoffers"] + u["recomputed_submitted"]
    )
    # Different requests can be credited independently for the same suffix.
    # A restart can compute the suffix twice for one credited request.
    assert fresh_tokens % 64 == 0
    assert 64 * distinct <= fresh_tokens <= 64 * (distinct + u["recomputed_pages"])


def check_immediate(row):
    """Predict repeated owner submissions from the first store alone."""
    assert 0 < row["store_step"] < row["preempt_step"] == row["restart_step"] - 1
    assert 0 < row["gpu_pages"] < row["stored_pages"]
    stored = gpu = suppressed = submitted = reoffers = 0
    repeats = []
    for i in range(4):
        n, cut = row[f"stored_r{i}"], row[f"gpu_r{i}"]
        late = row[f"late_r{i}"]
        assert n > 0 and 0 <= cut <= n
        assert late == int(row[f"delta_r{i}_ms"] > 0)
        stored += n
        gpu += cut
        submitted += (n - cut) * late
        suppressed += (n - cut) * (1 - late)
        reoffers += cut * late
        repeats.append(n * late)
    assert stored == row["stored_pages"] and gpu == row["gpu_pages"]
    assert stored - gpu == row["recomputed_pages"] == submitted + suppressed
    assert suppressed == row["recomputed_suppressed"] > 0
    assert submitted == row["recomputed_submitted"]
    assert reoffers == row["reconstructed_reoffers"] and sum(repeats) > 0
    return repeats


def check_restarts(ep, workers, tables):
    """One preemption may suppress multiple pages. Reconcile every suppressed page."""
    seen = set()
    events = Counter()
    hidden = Counter()
    for name in EVENTS:
        for row in tables[name]:
            c, w = row["case"], row["worker"]
            u = workers[c, w]
            key = c, w, row["preempt_step"]
            assert key not in seen
            seen.add(key)
            events[c] += 1
            hidden[c, w] += row["recomputed_suppressed"]
            if name == "immediate-restarts":
                repeated = check_immediate(row)
                # The narrow immediate rule covers one recomputed suffix.
                assert row["recomputed_pages"] == u["recomputed_pages"]
                assert row["recomputed_submitted"] == u["recomputed_submitted"]
                assert row["reconstructed_reoffers"] <= u["reconstructed_reoffers"]
                assert row["stored_pages"] <= u["distinct_fresh_pages"]
                assert ep[c][f"fresh{w}"] == 64 * u["distinct_fresh_pages"]
                for rank, extra in enumerate(repeated):
                    distinct = u[f"distinct_pages_r{rank}"]
                    assert row[f"stored_r{rank}"] <= distinct
                    assert distinct + extra <= u[f"stored_pages_r{rank}"]
            else:
                assert (
                    0
                    < row["store_step"]
                    < row["preempt_step"]
                    < row["restore_step"]
                    < row["restart_step"] - 1
                )
                assert row["stored_pages"] == row["recomputed_suppressed"] == 1
                assert 0 < row["cleanup_before_restore_ms"] < row["elapsed_ms"]
                assert 0 < row["restored_pages"] <= u["load_pages"]
                assert (
                    0 <= row["owner"] < 4 and u[f"distinct_pages_r{row['owner']}"] > 0
                )
    for (c, w), u in workers.items():
        assert events[c] <= ep[c]["preemptions"]
        assert hidden[c, w] == u["recomputed_suppressed"]


def check_workers(study, ep, tables):
    workers = indexed(tables["workers"], "case", "worker")
    assert set(workers) == {(c, w) for c in ep if not c.endswith("z") for w in range(2)}
    if study == "metadata":
        check_restarts(ep, workers, tables)
    sizes = defaultdict(list)
    gated = defaultdict(int)
    for (c, w, n), r in indexed(tables["sizes"], "case", "worker", "pages").items():
        assert n > 0 and r["shared_jobs"] + r["fallback_jobs"] > 0
        assert r["gated_jobs"] <= r["shared_jobs"]
        sizes[c, w].append((n, r["shared_jobs"], r["fallback_jobs"]))
        gated[c, w] += r["gated_jobs"]
    assert set(sizes) == set(workers)
    for (c, w), u in workers.items():
        ref = c.endswith("r")
        assert u["ranks"] == 4 and u["compact_lru"] == int(ref)
        assert (
            u["native_submission"]
            == u["striped"]
            == u["blocking"]
            == u["reader_drain"]
            == 1
        )
        assert u["phase_timing"] == int(c.endswith("p"))
        assert u["shared_store_event"] == int(study in SHARED)
        assert u["gated_jobs"] == gated[c, w]
        assert u["native_event_spin"] == u["gathered_pages"] == u["misses"] == 0
        window, drain = u["dma_window_pages"], u["dma_drain_pages"]
        assert (window, drain) == ((32, 32) if ref else (16, 0))
        counts = sizes[c, w]
        assert u["load_jobs"] == sum(s + f for n, s, f in counts)
        assert u["load_pages"] == sum(n * (s + f) for n, s, f in counts)
        assert u["shared_jobs"] == sum(s for n, s, f in counts)
        assert u["shared_pages"] == sum(n * s for n, s, f in counts)
        assert u["h2d_bytes"] == 4 * 3452528 * u["shared_pages"]
        assert u["expected_dma_windows"] == sum(
            ((n + window - 1) // window) * s for n, s, f in counts
        )
        assert u["jobs_crossing_drain"] == sum(
            s for n, s, f in counts if drain and n > drain
        )
        assert u["expected_periodic_drains"] == sum(
            ((n - 1) // drain) * s for n, s, f in counts if drain
        )
        assert u["max_assigned"] <= u["capacity_per_rank"] == 2488
        check_owner(u, ep[c][f"fresh{w}"])
        if w == 1:
            if study != "metadata":
                # Prior studies only allowed the one-terminal-page case.
                assert (
                    sum(workers[c, i]["recomputed_suppressed"] for i in range(2))
                    <= ep[c]["preemptions"]
                )
            assert (
                64 * (workers[c, 0]["load_pages"] + u["load_pages"])
                == ep[c]["external_tokens"] + ep[c]["resumed_tokens"]
            )


def store_summary(tables):
    """Reconcile store events at worker granularity before pooling counts."""
    workers = indexed(tables["workers"], "case", "worker")
    events = indexed(tables["store-events"], "case", "worker")
    assert events.keys() == workers.keys()
    groups = defaultdict(list)
    for (c, w), e in events.items():
        u = workers[c, w]
        assert e["enabled"] == u["shared_store_event"]
        assert e["rank_jobs"] == 4 * u["store_jobs"] > 0
        assert e["wait_count"] <= e["event_count"] <= e["rank_jobs"]
        assert 2 * e["groups"] <= e["shared_jobs"] <= e["rank_jobs"]
        assert (
            e["events_saved"]
            == e["rank_jobs"] - e["event_count"]
            == e["shared_jobs"] - e["groups"]
        )
        if e["enabled"]:
            assert e["groups"] >= 4 and e["events_saved"] > 0
        else:
            assert e["groups"] == e["shared_jobs"] == 0
        for group in ("all", c[0]):
            groups[c[-1], group].append(e)
    for (arm, group), rs in sorted(groups.items()):
        totals = {k: sum(r[k] for r in rs) for k in STORE_COUNTS}
        yield {
            "arm": arm,
            "group": group,
            "cold_pair_tok_s": COLD,
            "worker_replays": len(rs),
            **totals,
            "saved_pct": 100 * totals["events_saved"] / totals["rank_jobs"],
        }


def metadata_summary(tables):
    """Retain zero counters and rank-level packing of partially compact queries."""
    workers = indexed(tables["workers"], "case", "worker")
    counts = indexed(tables["metadata-counts"], "case", "worker")
    assert counts.keys() == workers.keys()
    groups = defaultdict(list)
    for (c, w), row in counts.items():
        assert c.endswith("r") and row["active_ranks"] == workers[c, w]["ranks"] == 4
        assert row["sent_polls"] > 0 and row["skipped_polls"] <= row["idle_steps"]
        assert (
            row["compact_queries"] <= row["compact_rank_replies"] <= row["compact_keys"]
        )
        assert bool(row["compact_rank_replies"]) == bool(row["compact_keys"])
        for group in ("all", c[0]):
            groups[group].append(row)
    for group, rs in sorted(groups.items()):
        totals = {k: sum(r[k] for r in rs) for k in METADATA_COUNTS}
        attempted = totals["skipped_polls"] + totals["sent_polls"]
        yield {
            "group": group,
            "cold_pair_tok_s": COLD,
            "worker_replays": len(rs),
            **totals,
            "poll_skip_pct": 100 * totals["skipped_polls"] / attempted,
            "workers_skipping": sum(r["skipped_polls"] > 0 for r in rs),
            "workers_packing": sum(r["compact_rank_replies"] > 0 for r in rs),
        }


def agreement(ep, rows):
    """Use every same-host unordered control pair once."""
    expected = {(c, c[:2] + "z") for c in ep if not c.endswith("z")}
    expected.update(
        (a, b)
        for a, b in combinations(sorted(c for c in ep if c.endswith("z")), 2)
        if a[0] == b[0]
    )
    by_pair = indexed(rows, "case", "control", "subset")
    assert set(by_pair) == {
        (a, b, s) for a, b in expected for s in ("all", "both_external")
    }
    groups = defaultdict(list)
    for (a, b, s), r in by_pair.items():
        assert 0 <= r["same_output"] <= r["same_first"] <= r["requests"] <= 217
        assert r["requests"] == 217 if s == "all" else r["requests"] > 0
        close(r["first_pct"], 100 * r["same_first"] / r["requests"])
        close(r["whole_pct"], 100 * r["same_output"] / r["requests"])
        for group in ("all", a[0]):
            groups[a[-1] + "z", group, s].append(r)
    for (pair, group, subset), rs in sorted(groups.items()):
        n = sum(r["requests"] for r in rs)
        yield {
            "pair": pair,
            "group": group,
            "subset": subset,
            "cold_pair_tok_s": COLD,
            "pairs": len(rs),
            "requests": n,
            "first_pct": 100 * sum(r["same_first"] for r in rs) / n,
            "whole_pct": 100 * sum(r["same_output"] for r in rs) / n,
        }


def phases(tables):
    rows = indexed(tables["intervals"], "case", "worker", "step")
    assert len(rows) == 128 and sum(r["jobs"] for r in rows.values()) == 200
    assert {c for c, w, s in rows} == {b + "p" for b in ORDERS["phase"]}
    groups = defaultdict(list)
    workers = indexed(tables["workers"], "case", "worker")
    for key, u in workers.items():
        if not key[0].endswith("p"):
            continue
        follow = [r for (c, w, s), r in rows.items() if (c, w) == key]
        assert follow
        for k in ("jobs", "pages", "gated_jobs"):
            assert (
                sum(r[k] for r in follow)
                <= u[k if k == "gated_jobs" else "shared_" + k]
            )
    for (c, w, s), r in rows.items():
        assert w in (0, 1) and s > 0 and 0 <= r["gated_jobs"] <= r["jobs"] <= r["pages"]
        for prefix, label in (("ranks_", "earliest_unfinished"), ("next_", "at_next")):
            assert sum(r[prefix + k] for k in STATES) == 4 * r["jobs"]
            assert next(k for k in STATES if r[prefix + k]) == r[label]
        assert 0 <= r["native_overlap_ms"] <= r["elapsed_ms"] and r["elapsed_ms"] > 0
        assert r["native_at_retirement"] == int(r["ranks_native"] > 0)
        if r["native_at_retirement"]:
            assert r["native_overlap_ms"] > 0
        # No rank can move backwards between the two observations.
        left = accumulate(r["ranks_" + k] for k in STATES)
        right = accumulate(r["next_" + k] for k in STATES)
        assert all(a >= b for a, b in zip(left, right, strict=True))
        assert (r["earliest_unfinished"] == "done") == (
            r["cleanup_minus_retirement_ms"] <= 0
        )
        assert (r["at_next"] == "done") == (
            r["cleanup_minus_retirement_ms"] <= r["elapsed_ms"]
        )
        native = "any_native" if r["native_at_retirement"] else "none_native"
        for label in (
            native,
            f"jobs_{r['jobs']}_{native}",
            f"{c}_{native}",
            "least_" + r["earliest_unfinished"],
            "multiple" if r["jobs"] > 1 else "single",
            "gated" if r["gated_jobs"] else "ungated",
        ):
            groups[label].append(r)
    for label, rs in sorted(groups.items()):
        yield {
            "group": label,
            "cold_pair_tok_s": COLD,
            "intervals": len(rs),
            "jobs": sum(r["jobs"] for r in rs),
            "elapsed_ms": mean(r["elapsed_ms"] for r in rs),
            "median_elapsed_ms": median(r["elapsed_ms"] for r in rs),
            "median_pages": median(r["pages"] for r in rs),
            "mean_pages": mean(r["pages"] for r in rs),
            "native_overlap_ms": mean(r["native_overlap_ms"] for r in rs),
            "unfinished_next": sum(r["at_next"] != "done" for r in rs),
        }


def derive(study, tables, preview=False):
    plan = blocks(study, {r["case"] for r in tables["endpoints"]}, preview)
    ep = check_replays(plan, tables)
    check_workers(study, ep, tables)
    result = {
        "agreement-summary": list(agreement(ep, tables["agreement"])),
        "store-summary": list(store_summary(tables)),
    }
    if study == "phase":
        result["interval-summary"] = list(phases(tables))
    if study == "metadata":
        result["metadata-summary"] = list(metadata_summary(tables))
    values = {c: r.copy() for c, r in ep.items()}
    cpu = indexed(tables["cpu"], "case", "worker")
    for k in CPU_METRICS:
        for c in ep:
            v = [cpu[c, w][k] for w in range(2)]
            values[c][k] = mean(v) if "" not in v else ""
    groups = defaultdict(list)
    contrasts = []
    for b, order in plan.items():
        for pair in PAIRS[study]:
            a, ref = b + pair[0], b + pair[1]
            row = {
                "case": a,
                "reference": ref,
                "host": b[0],
                "order": order,
                "cold_pair_tok_s": COLD,
            }
            for k in METRICS:
                left, right = values[a][k], values[ref][k]
                row[k] = ""
                if "" in (left, right):
                    continue
                row[k] = left - right
                for group in ("all", b[0], order):
                    groups[pair, group, k].append((left, right, left - right))
            contrasts.append(row)
    summary = []
    for (pair, group, metric), rs in groups.items():
        a, b, d = zip(*rs)
        summary.append(
            {
                "pair": pair,
                "group": group,
                "metric": metric,
                "cold_pair_tok_s": COLD,
                "blocks": len(rs),
                "left_mean": mean(a),
                "right_mean": mean(b),
                "mean_delta": mean(d),
                "median_delta": median(d),
                "left_higher": sum(v > 0 for v in d),
                "right_higher": sum(v < 0 for v in d),
            }
        )
    if study == "metadata" and len(contrasts) > 1:
        result["leave-one-out"] = [
            {
                "omitted_case": r["case"],
                "omitted_reference": r["reference"],
                "cold_pair_tok_s": COLD,
                "blocks": len(contrasts) - 1,
                "mean_delta_tok_s": mean(
                    t["output_tok_s"] for t in contrasts if t != r
                ),
            }
            for r in contrasts
        ]
    return dict(contrasts=contrasts, summary=summary, **result)


def read(path, fields, allow_empty=False):
    with path.open(newline="", encoding="utf-8") as f:
        rows = csv.DictReader(f)
        assert rows.fieldnames == list(fields), path.name
        data = list(rows)
    assert (allow_empty or data) and all(
        None not in r and None not in r.values() for r in data
    )
    return data


def verify(folder, study, preview=False):
    tables = {
        name: [
            project(r, fields)
            for r in read(folder / (name + ".csv"), fields, name in EVENTS)
        ]
        for name, fields in SCHEMA.items()
        if {"intervals": "phase", "metadata-counts": "metadata"}.get(name, study)
        == study
        and (name not in EVENTS or study == "metadata")
    }
    for name, wanted in derive(study, tables, preview).items():
        saved = read(folder / (name + ".csv"), wanted[0])
        for r, s in zip(wanted, saved, strict=True):
            for k, v in r.items():
                if isinstance(v, float):
                    close(v, float(s[k]))
                else:
                    assert str(v) == s[k], (name, k)
        if name == "summary":
            for r in wanted:
                if r["group"] == "all" and r["metric"] in (
                    "output_tok_s",
                    "median_ms",
                    "weighted_ms",
                ):
                    print(
                        study,
                        r["pair"],
                        r["blocks"],
                        "blocks",
                        r["metric"],
                        f"{r['mean_delta']:+.4f}",
                    )
    print(study, len(tables["endpoints"]), "replays verified")


def selection(parser, *, export=False):
    parser.add_argument("--study", choices=ORDERS, help="Select one study.")
    parser.add_argument(
        "--include-joint",
        action="store_true",
        help="Require phase, refill and joint_queue.",
    )
    parser.add_argument(
        "--include-metadata", action="store_true", help="Require all four studies."
    )
    options = parser.parse_args()
    if options.study:
        if options.include_joint or options.include_metadata:
            parser.error(
                "--study selects a single study and cannot be combined with --include options"
            )
        names = (options.study,)
    elif options.include_metadata:
        names = tuple(ORDERS)
    elif options.include_joint:
        names = JOINT
    elif export:
        names = BASE
    else:
        names = (*BASE, *(name for name in SHARED if (HERE / name).exists()))
    return options.preview, names


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true")
    preview, studies = selection(parser)
    if preview:
        print("PREVIEW only. Missing blocks allowed in two-arm studies.")
    for study in studies:
        verify(HERE / study, study, preview)
