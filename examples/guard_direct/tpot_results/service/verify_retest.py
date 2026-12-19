# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Validate the fresh reversed-order comparison with the common service checks."""

from pathlib import Path

ORDERS = {
    host + str(i): order if host == "5" else order[::-1]
    for host in "56"
    for i, order in enumerate(("zr", "rz", "rz", "zr", "zr", "rz"), 2)
}


def configure(v):
    assert __debug__
    baseline = v.ORDERS["joint_queue"]
    assert all(
        order == baseline[{"5": "n", "6": "p"}[k[0]] + k[1:]][::-1]
        for k, order in ORDERS.items()
    )
    v.ORDERS["retest"] = ORDERS.copy()
    v.PAIRS["retest"] = ("rz",)
    if "retest" not in v.SHARED:
        v.SHARED = (*v.SHARED, "retest")


if __name__ == "__main__":
    import verify

    configure(verify)
    verify.verify(Path(__file__).resolve().parent / "retest", "retest")
