# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Verify the host-wait sensitivity analysis against all paired trial endpoints."""

import csv
import math
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent


def read(path):
    with (HERE / path).open() as f:
        return list(csv.DictReader(f))


def main():
    reference = {}
    for name in ("refill", "joint_queue", "metadata", "retest"):
        for row in read(name + "/endpoints.csv"):
            key = (name, row["case"])
            assert int(row["cold_pair_tok_s"]) == 57171 and key not in reference
            reference[key] = row
    samples = read("host-samples.csv")
    seen = {}
    for s in samples:
        key = (s["study"], s["case"])
        assert key not in seen
        assert int(s["cold_pair_tok_s"]) == 57171
        assert s["preemptions"] == reference[key]["preemptions"]
        assert math.isclose(
            float(s["throughput"]), float(reference[key]["output_tok_s"])
        )
        assert int(s["process_samples"]) > 0
        assert 0 <= int(s["uninterruptible"]) <= int(s["process_samples"])
        assert 0 <= int(s["migration_flags"]) <= int(s["long_rank_intervals"])
        seen[key] = s
    assert seen.keys() == reference.keys()
    rows = read("host-pairs.csv")
    for r in rows:
        assert int(r["cold_pair_tok_s"]) == 57171
        a, z = (seen.pop((r["study"], r["block"] + arm)) for arm in "rz")
        delta = float(a["throughput"]) - float(z["throughput"])
        assert math.isclose(float(r["delta_rate"]), delta, abs_tol=1e-10)
        assert (
            r["guard_flags"] == a["migration_flags"]
            and r["control_flags"] == z["migration_flags"]
        )
        flags = (bool(int(a["migration_flags"])), bool(int(z["migration_flags"])))
        assert (
            r["group"]
            == {
                (True, True): "both",
                (True, False): "guard",
                (False, True): "control",
                (False, False): "neither",
            }[flags]
        )
    assert not seen
    for study in dict.fromkeys(r["study"] for r in rows):
        for g in ("all", "neither", "guard", "control", "both"):
            d = [
                float(r["delta_rate"])
                for r in rows
                if study == r["study"] and g in ("all", r["group"])
            ]
            if d:
                print(
                    study,
                    g,
                    len(d),
                    round(mean(d), 3),
                    sum(x > 0 for x in d),
                    "positive, cold reference 57171",
                )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main()
