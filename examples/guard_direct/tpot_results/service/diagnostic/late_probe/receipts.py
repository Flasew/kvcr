# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check per-rank activation without exporting local thread IDs."""

import argparse
import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOKEN = "DIRECT_LATE_HEADER"
PATTERN = re.compile(TOKEN + r" (\d+) (\d+) (\d+) (\d+) (\d+) (\d+) (\d+) (\d+)(?!\d)")


def check(log, enabled, *, page_bytes=3452528, chunk=8):
    if not __debug__:
        raise RuntimeError("Enable assertions")
    assert log.count(TOKEN) == (4 if enabled else 0)
    assert "DIRECT_FANOUT_HEADER" not in log
    rows = sorted(tuple(map(int, r)) for r in PATTERN.findall(log))
    assert [r[0] for r in rows] == (list(range(4)) if enabled else [])
    assert all(r[1:4] == (page_bytes, chunk, 48) for r in rows)
    assert all(min(r[4:]) > 0 and len(set(r[4:7])) == 3 for r in rows)
    return [r[7] for r in rows]


def audit(folder, enabled):
    folder = Path(folder)
    cfg = json.loads((folder / "config.json").read_bytes())
    env = cfg["env"]
    assert env.get("D35_LATE_HEADER", "0") == str(int(enabled))
    assert env.get("D35_FANOUT_HEADER", "0") == "0"
    if enabled:
        assert env["D35_ROLE"] == "agg" and env["D35_READERS"] == "1"
        identity = json.loads((HERE / "identity.json").read_bytes())
        early = json.loads((HERE.parent / "fanout_probe/identity.json").read_bytes())
        assert early["sha256"] == identity["parent"]
        for path, sha in (early["files"] | identity["files"]).items():
            assert (
                hashlib.sha256((folder / "src" / path).read_bytes()).hexdigest() == sha
            )
    chunk = 32 if env.get("D35_TP_BATCH") == "1" else 8
    log = (folder / "worker.log").read_text(errors="replace")
    times = check(log, enabled, chunk=chunk)
    if enabled:
        log = re.sub(r"\x1b\[[0-9;]+m", "", log)
        first = log.index(TOKEN)
        assert log[:first].count("Graph capturing finished") >= 4
        assert log.rindex(TOKEN) < log.index('endpoint="generate"')
    return times


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--enabled", action="store_true")
    p.add_argument("folders", type=Path, nargs="+")
    args = p.parse_args()
    for i, folder in enumerate(args.folders):
        times = audit(folder, args.enabled)
        print(i, len(times), "verified late probes", max(times, default=0), "ns max")
