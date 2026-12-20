# SPDX-License-Identifier: Apache-2.0
"""Replay the live NUMA decisions. Optionally check the actual patch on a source tree."""

import csv
import hashlib
import json
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
PATCH = HERE / "pool.patch"
IDENTITY = json.loads((HERE / "identity.json").read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_source(root):
    """Do not alter the original checkout."""
    with tempfile.TemporaryDirectory() as tmp:
        (name,) = IDENTITY["inputs"]
        src = root / name
        target = Path(tmp) / name
        assert digest(src) == IDENTITY["inputs"][name]
        target.parent.mkdir(parents=True)
        target.write_bytes(src.read_bytes())
        subprocess.run(["git", "apply", "--check", str(PATCH)], check=True, cwd=tmp)
        subprocess.run(["git", "apply", str(PATCH)], check=True, cwd=tmp)
        assert digest(target) == IDENTITY["files"][name]
        print("Matched live place.py after applying the patch")


def verify(row):
    assert int(row["cold_pair_tok_s"]) == 57171
    assert row["adaptive"] == ("0" if row["case"] in ("90r", "91r") else "1")
    fractions = []
    free = []
    for key in ("node0", "node1"):
        counts = list(map(int, row[key].split()))
        assert len(counts) == 14 and min(counts) >= 0
        pages = sum(n << order for order, n in enumerate(counts))
        fractions.append(Fraction(counts[-1] * 8192, pages))
        free.append(pages * 65536)
    move = (
        row["adaptive"] == "1"
        and free[0] > 100 * 2**30
        and fractions[0] > Fraction(18, 100)
        and fractions[1] < Fraction(8, 100)
    )
    assert row["selected"] == ("0 0" if move else "0 1")
    assert row["observed"] == ("0 0 0 0" if move else "0 0 1 1")
    samples = list(map(int, row["samples"].split()))
    assert len(samples) == 4 and min(samples) >= 64
    return move


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    assert digest(PATCH) == IDENTITY["sha256"]
    with (HERE / "allocation.csv").open() as fp:
        entries = list(csv.DictReader(fp))
    expected = [
        (c, str(i)) for c in ("47r", "48r", "49r", "90r", "91r", "50r") for i in (0, 1)
    ]
    if "--partial" in sys.argv:
        assert entries and len(entries) % 2 == 0
        expected = expected[: len(entries)]
    assert [(e["case"], e["replica"]) for e in entries] == expected
    print("Validated", len(entries), "placements, moved", sum(map(verify, entries)))
    if "--source" in sys.argv:
        check_source(Path(sys.argv[sys.argv.index("--source") + 1]))
