# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check startup evidence without exporting local thread IDs."""

import argparse
import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOKEN = "DIRECT_FANOUT_HEADER"
PATTERN = re.compile(r"DIRECT_FANOUT_HEADER (\d+) (\d+) (\d+) (\d+) (\d+) (\d+)(?!\d)")


def check(log, enabled, *, page_bytes=3452528, chunk=8):
    if not __debug__:
        raise RuntimeError("Enable assertions")
    assert log.count(TOKEN) == (4 if enabled else 0)
    rows = sorted(tuple(map(int, r)) for r in PATTERN.findall(log))
    assert [r[0] for r in rows] == (list(range(4)) if enabled else [])
    assert all(r[1:4] == (page_bytes, chunk, 48) for r in rows)
    assert all(min(r[4:]) > 0 and r[4] != r[5] for r in rows)
    return len(rows)


def audit(folder, enabled):
    folder = Path(folder)
    cfg = json.loads((folder / "config.json").read_bytes())
    env = cfg["env"]
    assert env.get("D35_FANOUT_HEADER", "0") == str(int(enabled))
    if enabled:
        assert env["D35_ROLE"] == "agg" and env["D35_READERS"] == "1"
        identity = json.loads((HERE / "identity.json").read_bytes())
        for path, sha in identity["files"].items():
            assert (
                hashlib.sha256((folder / "src" / path).read_bytes()).hexdigest() == sha
            )
    chunk = 32 if env.get("D35_TP_BATCH") == "1" else 8
    return check(
        (folder / "worker.log").read_text(errors="replace"), enabled, chunk=chunk
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--enabled", action="store_true")
    parser.add_argument("folders", type=Path, nargs="+")
    args = parser.parse_args()
    for i, folder in enumerate(args.folders):
        print(i, audit(folder, args.enabled), "verified probe receipts")
