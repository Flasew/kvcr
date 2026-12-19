# SPDX-License-Identifier: Apache-2.0
"""Check one lazy-import receipt against independent dispatcher clocks."""

import argparse
import csv
import json
from pathlib import Path

PREFIX = "D35_LAZY_IMPORT "


def verify(payload, rows, mode):
    if mode not in ("observe", "early-observe") or payload["mode"] != mode:
        raise ValueError("unexpected mode")
    init, ready, before, after = (
        payload[x] for x in ("init", "ready", "before", "after")
    )
    ordered = sorted(
        (x for x in rows if x.get("tag") in ("handler", "tokens")),
        key=lambda x: int(x["ns"]),
    )
    if [x["tag"] for x in ordered[:2]] != ["handler", "tokens"]:
        raise ValueError("first handler did not enter token mode synchronously")
    first, second = ordered[:2]
    entry, tokens = int(first["ns"]), int(second["ns"])
    if not init[0] <= ready[0] < entry <= before[0] <= after[0] <= tokens:
        raise ValueError("unrelated import or invalid clock ordering")
    if not (int(first["tid"]) == before[2] == after[2] == int(second["tid"])):
        raise ValueError("mixed dispatch threads")
    if init[2] != ready[2] or init[1] > ready[1] or before[1] > after[1]:
        raise ValueError("thread clocks disagree")
    if not after[3] or (mode == "early-observe" and not (ready[3] and before[3])):
        raise ValueError("translator failed to load as requested")
    duration = after[0] - before[0]
    return {
        "mode": mode,
        "cached_before_init": init[3],
        "cached_before_request_import": before[3],
        "constructor_import_region_ms": (ready[0] - init[0]) / 1e6,
        "first_handler_to_token_mode_ms": (tokens - entry) / 1e6,
        "request_import_ms": duration / 1e6,
        "request_import_thread_cpu_ms": (after[1] - before[1]) / 1e6,
        "remaining_handler_ms": (tokens - entry - duration) / 1e6,
    }


def audit(folder, mode):
    lines = (folder / "worker.log").read_text(errors="replace").splitlines()
    (record,) = [json.loads(s[len(PREFIX) :]) for s in lines if s.startswith(PREFIX)]
    rows = []
    for p in folder.glob("dispatch-*.csv"):
        lines = p.read_text().splitlines()
        if any(s.startswith("# error") for s in lines):
            raise ValueError("dispatch hook error")
        rows.extend(csv.DictReader(s for s in lines if not s.startswith("#")))
    return verify(record, rows, mode)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["observe", "early-observe"])
    parser.add_argument("workers", nargs="+", type=Path)
    args = parser.parse_args()
    for folder in args.workers:
        print(json.dumps(audit(folder, args.mode)))
