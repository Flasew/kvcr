# SPDX-License-Identifier: Apache-2.0
"""Verify the patched TP4 constructor, its device and its position relative to capture."""

import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOKEN = "DIRECT_ACTOR_INIT"
RECEIPT = re.compile(TOKEN + r" ((?:[0-9]+ ){15})END_ACTOR")
WORKER = r"\(Worker_TP([0-9]+) pid=([0-9]+)\) [^\n\r]*?"
GRAPH = re.compile(WORKER + r"Graph capturing finished in \d+ secs, took [0-9.]+ GiB")
WARMUP = re.compile(WORKER + r"JIT kernel warmup starting\.")
R_PRIME = "254b27b5983a497ba7c56cc146c9e0cfc23feec306dea990f0d3bb412579dcd5"


def decode(log, enabled):
    """Return rows by TP rank. Validate both measured modes, including eager."""
    if not __debug__:
        raise RuntimeError("Enable assertions")
    assert type(enabled) is bool
    log = re.sub(r"\x1b\[[0-9;]+m", "", log)
    assert log.count(TOKEN) == log.count("END_ACTOR") == 4
    assert all(
        tag not in log
        for tag in (
            "DIRECT_LATE_HEADER",
            "DIRECT_FANOUT_HEADER",
            "DIRECT_FIRST_RESTORE",
        )
    )
    receipts = list(RECEIPT.finditer(log))
    rows = sorted(tuple(map(int, m[1].split())) for m in receipts)
    assert [r[0] for r in rows] == list(range(4))
    assert len({r[2] for r in rows}) == 4
    for r in rows:
        rank, mode, pid, device, stream, size, chunk, actor, addresses = r[:9]
        reset, ready, start, end, client_start, client_end = r[9:]
        assert mode == int(enabled) and rank == device == stream
        assert size == 3452528 and chunk == 8
        assert min(pid, actor) > 0 and pid != actor and addresses == 4
        assert 0 < start < client_start < client_end < end
        if enabled:
            assert 0 < reset < ready < start
        else:
            assert reset == ready == 0
    if enabled:
        # All ranks are on one host and use CLOCK_MONOTONIC. The rendezvous
        # happens after the last rank's on_kv_cache_ready, before any native registration.
        assert max(r[10] for r in rows) < min(r[11] for r in rows)
    captures, warmups = list(GRAPH.finditer(log)), list(WARMUP.finditer(log))
    assert log.count("Graph capturing finished") == len(captures) == 4
    expected = [(r[0], r[2]) for r in rows]
    for matches in (captures, warmups):
        assert sorted((int(m[1]), int(m[2])) for m in matches) == expected
    first_request = log.find('endpoint="generate"')
    assert warmups[-1].end() < captures[0].start()
    assert max(captures[-1].end(), receipts[-1].end()) < first_request
    if enabled:
        assert captures[-1].end() < receipts[0].start()
    else:
        assert receipts[-1].end() < warmups[0].start()
    return rows


def check(log, enabled):
    """Nanoseconds from actor start to healthy readiness, by TP rank."""
    return [r[12] - r[11] for r in decode(log, enabled)]
