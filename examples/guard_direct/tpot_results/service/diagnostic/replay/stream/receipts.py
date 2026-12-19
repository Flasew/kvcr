# SPDX-License-Identifier: Apache-2.0
"""Verify the TP4 delivery stream handles and native copy shutdown."""

import argparse
import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOKEN = "DIRECT_DELIVERY_STREAM"
RECEIPT = re.compile(TOKEN + r" ((?:[0-9]+ ){7})END_DELIVERY_STREAM")
WORKER = r"\(Worker_TP([0-9]+) pid=([0-9]+)\) [^\n\r]*?"
GRAPH = re.compile(WORKER + r"Graph capturing finished in \d+ secs, took [0-9.]+ GiB")
WARMUP = re.compile(WORKER + r"JIT kernel warmup starting\.")
R_PRIME = "254b27b5983a497ba7c56cc146c9e0cfc23feec306dea990f0d3bb412579dcd5"


def decode(log, enabled):
    """Return rows by TP rank. Validate both measured modes, including disabled."""
    if not __debug__:
        raise RuntimeError("Enable assertions")
    assert type(enabled) is bool
    log = re.sub(r"\x1b\[[0-9;]+m", "", log)
    assert log.count(TOKEN) == log.count("END_DELIVERY_STREAM") == 4
    assert all(
        tag not in log
        for tag in (
            "DIRECT_LATE_HEADER",
            "DIRECT_FANOUT_HEADER",
            "DIRECT_FIRST_RESTORE",
            "DIRECT_FANOUT_INIT",
            "DIRECT_WARM_FANOUT",
        )
    )
    receipts = list(RECEIPT.finditer(log))
    rows = sorted(tuple(map(int, m[1].split())) for m in receipts)
    assert [r[0] for r in rows] == list(range(4))
    assert len({r[2] for r in rows}) == 4
    for rank, mode, pid, device, fill, deliver, reader in rows:
        assert mode == int(enabled) and rank == device
        assert min(pid, fill, deliver, reader) > 0 and fill not in (reader, deliver)
        assert (deliver == reader) == enabled
    captures, warmups = list(GRAPH.finditer(log)), list(WARMUP.finditer(log))
    assert log.count("Graph capturing finished") == len(captures) == 4
    expected = [(r[0], r[2]) for r in rows]
    for matches in (captures, warmups):
        assert sorted((int(m[1]), int(m[2])) for m in matches) == expected
    assert receipts[-1].end() < warmups[0].start() < captures[0].start()
    assert captures[-1].end() < log.find('endpoint="generate"')
    # The old report labels can interleave on stdout. The JSON objects do not.
    readers = [
        json.loads(m)
        for m in re.findall(r'\{"stage": "stop", "reader_rank": \d, [^{}\n]+\}', log)
    ]
    local = [
        json.loads(m)
        for m in re.findall(
            r'\{"stage": "stop", "rank": \d, "op": "swap_blocks_batch", [^{}\n]+\}', log
        )
    ]
    assert sorted(r["reader_rank"] for r in readers) == list(range(4))
    assert sorted(r["rank"] for r in local) == list(range(4))
    assert len({(r["jobs"], r["pages"], r["misses"]) for r in readers}) == 1
    for r in readers:
        assert r["blocking"] and r["native_submission"] and not r["native_event_spin"]
        assert r["dma_window_pages"] == r["dma_drain_pages"] == 32
        assert r["jobs"] > 0 and 0 < r["h2d_bytes"] == r["pages"] * 3452528
    for r in local:
        assert not r["pinned"] and r["pending"] == r.get("errors", 0) == 0
    return rows


def check(log, enabled):
    """Actual reader CUDA stream handles in TP-rank order."""
    return [r[6] for r in decode(log, enabled)]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(folder, enabled):
    """Check the environment, patch, actual source tree and stream receipts."""
    if not __debug__:
        raise RuntimeError("Enable assertions")
    folder = Path(folder)
    env = json.loads((folder / "config.json").read_bytes())["env"]
    assert env["D35_SHARE_DELIVERY_STREAM"] == str(int(enabled))
    assert env["D35_ROLE"] == "agg" and env["D35_FAMILY"] == "glm53"
    assert env["D35_LOW_OWNER"] == env["D35_READERS"] == env["DIRECT_MLA_SINGLE"] == "1"
    assert env["D35_SHARED_STORE_EVENT"] == env["D35_LOCAL_BATCH"] == "1"
    assert env["D35_READER_BLOCKING"] == env["D35_READER_NATIVE"] == "1"
    assert env["D35_DMA_DRAIN_PAGES"] == env["D35_DMA_WINDOW_PAGES"] == "32"
    for k in (
        "D35_FIRST_RESTORE",
        "D35_DEFER_FANOUT",
        "D35_WARM_FANOUT",
        "D35_FANOUT_HEADER",
        "D35_LATE_HEADER",
        "D35_TP_BATCH",
    ):
        assert env.get(k, "0") == "0"
    identity = json.loads((HERE / "identity.json").read_bytes())
    assert digest(HERE / "stream.patch") == identity["sha256"]
    assert identity["plan"] == digest(HERE.parent / "retest/plan.json")
    src = folder / "src"
    build = json.loads((src / "build.json").read_bytes())
    assert build["revision"] == "7727d10ac67a62fba53fbdd41c5421d1d8cc5043"
    assert build["tree"] == "cf0b535ff405c2cb6bb3ebfe1bde655666c26d18"
    assert (
        build["scheduler"]
        == "43da3e322f0b2c23118ea67d2d0922f0de09964d8220bdfe9af6ada5145785a3"
    )
    assert (
        identity["inputs"].keys()
        == identity["files"].keys()
        == {
            "examples/guard_direct/gd35/readers.py",
        }
    )
    actual = {
        str(p.relative_to(src)): digest(p)
        for subtree in ("examples/guard_direct", "src/kvcr")
        for p in (src / subtree).rglob("*")
        if p.is_file()
    }
    assert actual == build["sources"] and actual == actual | identity["files"]
    base = actual | identity["inputs"]
    assert (
        hashlib.sha256(json.dumps(base, sort_keys=True).encode()).hexdigest() == R_PRIME
    )
    return check((folder / "worker.log").read_text(errors="replace"), enabled)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--enabled", action="store_true")
    parser.add_argument("folders", nargs="+", type=Path)
    args = parser.parse_args()
    for folder in args.folders:
        print(folder, "reader_handles", audit(folder, args.enabled))
