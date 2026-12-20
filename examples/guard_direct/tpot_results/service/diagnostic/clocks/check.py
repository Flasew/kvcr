# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Rebuild the sensor sensitivity tables using only the de-identified CSVs."""

import argparse
import csv
from collections import defaultdict
from io import StringIO
from math import isfinite
from pathlib import Path
from statistics import mean, median

from plot import render

D = Path(__file__).resolve().parent


def read(name):
    with (D / name).open(encoding="utf-8") as f:
        return [
            {
                k: (
                    None
                    if v == ""
                    else v
                    if k in ("case", "control", "pstate")
                    else float(v)
                )
                for k, v in x.items()
            }
            for x in csv.DictReader(f)
        ]


def encode(rows):
    buf = StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(
        {k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}
        for r in rows
    )
    return buf.getvalue()


def mid(data):
    obs = [v for v in data if v is not None]
    return median(obs) if obs else None


def clustered(rows):
    grouped = defaultdict(list)
    for x in rows:
        grouped[x["case"], x["control"]].append(x)
    return grouped


def no_queue(x):
    return max(x[k + "_max_queue_us"] for k in ("guard", "ref")) <= 100


def balanced(x):
    return (
        abs(x["power_delta_w"]) <= 20
        and no_queue(x)
        and (x["fixed"] is None or (x["fixed"] and abs(x["peak_delta_c"]) <= 1))
    )


def summarize(name, setting, rows):
    groups = clustered(rows)

    def stat(k):
        return mid(mid(x[k] for x in group) for group in groups.values())

    medians = [median(x["gap_us"] for x in group) for group in groups.values()]
    return {
        "study": name,
        "slice": setting,
        "cold_pair_tok_s": 57171,
        "matches": len(rows),
        "pairs": len(medians),
        "slower": sum(v > 0 for v in medians),
        "gap_us": mid(medians),
        "ref_us": stat("ref_time_us"),
        "prior_power_delta_w": stat("power_delta_w"),
        "service_power_delta_w": stat("service_power_delta_w"),
        "prior_temp_delta_c": stat("peak_delta_c"),
        "clock_only_need_mhz": stat("need_mhz"),
        "clock_model_us": stat("clock_model_us"),
        "inside_both": sum(
            r["guard_inside_ranks"] == r["ref_inside_ranks"] == 4 for r in rows
        ),
        "interior_both": sum(
            r["guard_interior_ranks"] == r["ref_interior_ranks"] == 4 for r in rows
        ),
    }


def panels(rows):
    yield "all", rows
    subsets = [
        ("queue_100us", no_queue),
        ("prior_power_20W", lambda r: abs(r["power_delta_w"]) <= 20),
        ("service_power_20W", lambda r: abs(r["service_power_delta_w"]) <= 20),
        ("each_rank_power_20W", lambda r: r["prior_max_abs_rank_power_delta_w"] <= 20),
        ("balanced", balanced),
        ("first_half", lambda r: max(r["guard_progress"], r["ref_progress"]) <= 0.5),
        ("second_half", lambda r: min(r["guard_progress"], r["ref_progress"]) > 0.5),
    ]
    if rows[0]["fixed"] is not None:
        subsets.extend(
            [
                ("bracket_fixed", lambda r: r["fixed"]),
                ("whole_service_fixed", lambda r: r["all_service_fixed"]),
                ("peak_no_hotter", lambda r: r["peak_delta_c"] <= 0),
                (
                    "each_rank_no_hotter",
                    lambda r: r["prior_max_rank_temp_delta_c"] <= 0,
                ),
                (
                    "all_ranks_within_1C",
                    lambda r: (
                        max(
                            r["prior_max_abs_rank_temp_delta_c"],
                            r["after_max_abs_rank_temp_delta_c"],
                        )
                        <= 1
                    ),
                ),
            ]
        )
    for label, include in subsets:
        yield label, [r for r in rows if include(r)]


def comparisons():
    labels = {
        "Original Guard R′": [a + b for a in "np56" for b in "234567"],
        "One copy stream": ["41", "42"],
        "First owner transfer": ["43", "44", "45", "46"],
        "Adaptive placement": ["47", "48", "49", "50"],
        "Early short prefill": ["74", "75", "76", "77", "78", "79"],
        "Both restore changes": ["80", "81", "68", "69"],
    }
    out = {(p + "r", p + "z"): name for name, cases in labels.items() for p in cases}
    for a, b in [("78r", "94r"), ("79r", "95r")]:
        out[a, b] = "Early − disabled Guard"
    for a, b in [("49r", "90r"), ("50r", "91r")]:
        out[a, b] = "Placement − local Guard"
    return out


def enrich(ranks, intervals):
    studies = comparisons()
    devices = {(d["case"], d["replica"], d["rank"]): d for d in ranks}
    cases = {c for names in studies for c in names}
    assert len(devices) == len(ranks) == 736 and len(cases) == 92
    assert set(devices) == {
        (c, w, k) for c in cases for w in range(2) for k in range(4)
    }
    assert list(clustered(intervals)) == list(studies) and len(intervals) == 1059
    for r in ranks + intervals:
        assert r["cold_pair_tok_s"] == 57171
        assert all(isfinite(v) for v in r.values() if isinstance(v, float))
    for d in ranks:
        assert d["samples"] >= 40 and d["power_w"] > 0
        observed = d["sm_mhz"] is not None
        assert all(
            (d[key] is not None) == observed
            for key in (
                "min_c",
                "max_c",
                "mem_mhz",
                "pstate",
                "temp_drift_c",
                "off_mode",
                "off_after_500ms",
            )
        )
        if observed:
            assert d["mem_mhz"] == 3996 and d["pstate"] == "P0"
            assert 0 <= d["off_after_500ms"] <= d["off_mode"] <= d["samples"]
            assert 0 < d["sm_mhz"] <= 2062 and (d["sm_mhz"] == 2062) == (
                d["off_mode"] == 0
            )
    for r in intervals:
        c, z, w = r["case"], r["control"], r["replica"]
        r["study"] = studies[c, z]
        clocked = r["study"] != "Original Guard R′"
        service = {}
        for side, client in [("guard", c), ("ref", z)]:
            ds = [devices[client, w, i] for i in range(4)]
            assert all((d["sm_mhz"] is not None) == clocked for d in ds)
            assert r[side + "_time_us"] > 0 and r[side + "_max_queue_us"] >= 0
            assert 0 < r[side + "_progress"] <= 1
            assert 0 <= r[side + "_interior_ranks"] <= r[side + "_inside_ranks"] <= 4
            assert r[side + "_power_w"] > 0
            service[side] = ds
        for key in (
            "peak_delta_c",
            "prior_max_rank_temp_delta_c",
            "prior_max_abs_rank_temp_delta_c",
            "after_max_abs_rank_temp_delta_c",
            "guard_min_mhz",
            "guard_max_mhz",
            "ref_min_mhz",
            "ref_max_mhz",
        ):
            assert (r[key] is not None) == clocked
        g, b = r["guard_time_us"], r["ref_time_us"]
        r["gap_us"] = round(g - b, 3)
        r["power_delta_w"] = round(r["guard_power_w"] - r["ref_power_w"], 6)
        assert abs(r["power_delta_w"]) <= r["prior_max_abs_rank_power_delta_w"] + 1e-5

        def average(side, field, service=service):
            return mean(d[field] for d in service[side])

        r["service_power_delta_w"] = round(
            average("guard", "power_w") - average("ref", "power_w"), 6
        )
        r.update(fixed=None, all_service_fixed=None, clock_model_us=None, need_mhz=None)
        if clocked:
            assert abs(r["peak_delta_c"]) <= r["prior_max_abs_rank_temp_delta_c"]
            assert (
                abs(r["prior_max_rank_temp_delta_c"])
                <= r["prior_max_abs_rank_temp_delta_c"]
            )
            assert all(
                0 < r[k + "_min_mhz"] <= r[k + "_max_mhz"] <= 2062 for k in service
            )
            r["fixed"] = all(
                r[k + "_min_mhz"] == r[k + "_max_mhz"] == 2062 for k in service
            )
            r["all_service_fixed"] = all(
                d["off_mode"] == 0 for ds in service.values() for d in ds
            )
            r["clock_model_us"] = round(
                b * (average("ref", "sm_mhz") / average("guard", "sm_mhz") - 1), 6
            )
            r["need_mhz"] = round(2062 * (1 - b / g), 6)
    assert sum(r["fixed"] is not None for r in intervals) == 553


def aggregate(ranks, intervals):
    enrich(ranks, intervals)
    groups = defaultdict(list)
    for r in intervals:
        groups[r["study"]].append(r)
        if r["fixed"] is not None and r["control"].endswith("z"):
            groups["Clock coverage vs Mooncake"].append(r)
    results = [
        summarize(name, k, v) for name, rows in groups.items() for k, v in panels(rows)
    ]
    pairs = []
    for (c, z), rows in clustered(intervals).items():
        summary = summarize(rows[0]["study"], "all", rows)
        summary.update(case=c, control=z)
        summary["whole_service_fixed_us"] = None
        summary["stable_matches"] = (
            sum(int(r["all_service_fixed"]) for r in rows)
            if rows[0]["fixed"] is not None
            else None
        )
        for key, subset in panels(rows):
            if key in ("first_half", "second_half", "balanced", "whole_service_fixed"):
                summary[key + "_us"] = mid(r["gap_us"] for r in subset)
        pairs.append(summary)
    return results, pairs


def verify_parent(pairs):
    source = D.parents[1] / "retire.csv"
    if not source.is_file():
        return
    with source.open(encoding="utf-8") as f:
        base = {
            (r["case"], r["control"]): r
            for r in csv.DictReader(f)
            if r["group"] == "isolated"
        }
    assert len(base) == len(pairs)
    for p in pairs:
        r = base[p["case"], p["control"]]
        assert (
            p["matches"] == int(r["count"])
            and abs(p["gap_us"] - float(r["median_gap_us"])) < 1e-6
        )


def report(results, ranks):
    rows = {(r["study"], r["slice"]): r for r in results}
    full = "Clock coverage vs Mooncake"
    standard = "Original Guard R′"
    selected = [
        (standard, "all", "Original R′, power available"),
        (standard, "balanced", "Original R′, power and queue limits"),
        (full, "all", "Later trials with clock telemetry"),
        (full, "whole_service_fixed", "No sampled dip throughout service"),
        (full, "peak_no_hotter", "Guard’s hottest GPU no hotter"),
        (full, "each_rank_no_hotter", "Every Guard GPU no hotter"),
        (full, "prior_power_20W", "Mean power within 20 W"),
        (full, "queue_100us", "Queue delay at most 100 µs"),
        ("Early short prefill", "all", "Early short prefill"),
        (
            "Early short prefill",
            "whole_service_fixed",
            "Early short prefill, no sampled dip",
        ),
        ("Both restore changes", "all", "Combined changes"),
        (
            "Both restore changes",
            "whole_service_fixed",
            "Combined changes, no sampled dip",
        ),
    ]
    lines = [
        "| Comparison or filter | Cold prefill/s | Matches | Guard slower | Median gap (µs) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name, k, label in selected:
        r = rows[name, k]
        lines.append(
            f"| {label} | 57,171 | {r['matches']} | {r['slower']}/{r['pairs']} | {r['gap_us']:+.0f} |"
        )
    hosts = [d for d in ranks if d["sm_mhz"] is not None]
    samples, off, after = [
        int(sum(d[k] for d in hosts))
        for k in ("samples", "off_mode", "off_after_500ms")
    ]
    r = rows[full, "all"]
    assert len(hosts) == 352 and r["matches"] == rows[full, "bracket_fixed"]["matches"]
    lines.extend(
        [
            "",
            f"Of {samples:,} GPU readings with clock data, {samples - off:,} showed 2,062 MHz on the streaming multiprocessors (SMs). Of the {off} lower readings, {off - after} fell in the first 500 ms. All reported 3,996 MHz memory and P0. Temperatures ranged from {min(d['min_c'] for d in hosts):.0f} to {max(d['max_c'] for d in hosts):.0f} °C. The median increase between the first and last ten readings per GPU was {median(d['temp_drift_c'] for d in hosts):.1f} °C.",
            "",
            f"Median sampling periods were {median(d['gpu_period_ms'] for d in ranks):.0f} ms for GPU readings and {median(d['host_period_ms'] for d in ranks):.1f} ms for rank scheduling. The largest within-worker spread of the wall-to-monotonic clock offset was {max(d['wall_offset_spread_us'] for d in ranks):.2f} µs.",
            "",
            f"All {r['matches']} matched intervals in the later Mooncake comparisons had identical sampled clocks on all ranks on both sides, including the bracketing readings. Only {r['inside_both']} had timestamps from all ranks inside both intervals. Requiring a 2 ms margin at both edges leaves {r['interior_both']}.",
        ]
    )
    return "\n".join(lines)


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Regenerate derived files after input checks",
    )
    args = parser.parse_args()
    ranks, intervals = read("ranks.csv"), read("intervals.csv")
    results, pairs = aggregate(ranks, intervals)
    verify_parent(pairs)
    pair_csv = encode(pairs)
    plotted = [
        r
        for r in csv.DictReader(StringIO(pair_csv))
        if r["control"].endswith("z") and r["clock_model_us"]
    ]
    assert len(plotted) == 20
    left, rest = (D / "README.md").read_text(encoding="utf-8").split("<!-- RESULTS -->")
    _, right = rest.split("<!-- END -->")
    files = {
        "pairs.csv": pair_csv,
        "sensitivity.csv": encode(results),
        "clocks.svg": render(plotted),
        "README.md": left
        + "<!-- RESULTS -->\n"
        + report(results, ranks)
        + "\n<!-- END -->"
        + right,
    }
    for name, contents in files.items():
        if args.rebuild:
            (D / name).write_text(contents, encoding="utf-8")
        assert contents == (D / name).read_text(encoding="utf-8"), name
    print(
        "Verified 92 clients, 736 GPU runs, 1,059 interval matches, 48 paired contrasts, sensitivity tables and chart."
    )


if __name__ == "__main__":
    main()
