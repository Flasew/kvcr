"""Verify and compare 4 × 1,562-block TP4 restores, including peer delivery.

Accepts the four-Guard kit, the single-rail one-Guard control and the striped
one-Guard test. Each row counts the logical Guard data once. The elapsed
interval spans the first submission through the last rank's completion.
"""

import csv
import hashlib
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

RANKS = range(4)
PAGE = 3_503_040
N = 1562
BLOCKS = 4 * N
SIZE = BLOCKS * PAGE
TRIALS = 11  # Including the unscored warmup restore
DEVICES = [f"mlx5_{r}:1" for r in RANKS]


def read(path):
    def check(condition, what):
        if not condition:
            raise ValueError(f"{path.name}: {what}")

    records = defaultdict(list)
    for line in path.read_text().splitlines():
        tag, _, body = line.partition(" ")
        if tag.startswith(("DIRECT_", "PEER_", "RAIL_")):
            records[tag].append(body)

    def one(tag):
        check(len(records[tag]) == 1, f"expected one {tag}, saw {len(records[tag])}")
        return records[tag][0]

    def keyed(tag, key):
        result = {}
        for line in records[tag]:
            obj = json.loads(line)
            k = key(obj)
            check(k not in result, f"duplicate {tag} {k}")
            result[k] = obj
        return result

    def per_rank(tag):
        entries = [body.split() for body in records[tag]]
        result = {int(r): fields for r, *fields in entries}
        check(len(entries) == 4 and result.keys() == set(RANKS), f"{tag} ranks")
        return result

    check(one("DIRECT_SMOKE_PASS") == "", "smoke failure")
    check(one("DIRECT_SKIP_VERIFIED") == str(BLOCKS), "duplicate store check")
    check(one("DIRECT_QUORUM") == f"{BLOCKS} confirmed owners", "quorum check")
    version = json.loads(one("DIRECT_VERSIONS"))
    check(version["vllm"] == "0.35.0" and version["nixl"] == "1.5.2", "versions")
    cfg = json.loads(one("DIRECT_CONFIG"))["kv_connector_extra_config"]
    guards = 1 if cfg.get("direct_one_guard") else 4
    striped = bool(
        records["RAIL_TOTALS"]
        or records["DIRECT_SOURCE_ROWS"]
        or path.name.startswith("striped")
    )
    check(not striped or guards == 1, "striping requires exactly one Guard")
    check(
        cfg["direct_mla_single"]
        and cfg["direct_rank_nics"]
        and cfg["direct_skip_ready"]
        and cfg["cpu_bytes_to_use"] == 0,
        "config",
    )
    check(guards * cfg["guard_pool_bytes"] == 32 * (1 << 30), "Guard budget")
    ports = cfg["control_ports"]
    single = "direct_private_base" in cfg
    check(single == path.name.startswith("single-"), "endpoint mode")
    check(len(ports) == len(set(ports)) == (1 if single else guards), "control ports")
    check(cfg["control_advertise_host"] != "127.0.0.1" if single else True, "public IP")
    # Reconstruct placement independently for both layouts.
    RAILS = [
        hashlib.sha256(i.to_bytes(4, "big")).digest()[-1 if single else 0] & 3
        for i in range(BLOCKS)
    ]
    SPLIT = Counter(RAILS)
    PARTS = [Counter(RAILS[q * N : (q + 1) * N]) for q in RANKS]
    ready = keyed("DIRECT_READY", lambda x: x["rank"])
    check(ready.keys() == set(range(guards)), "Guard ranks")
    for r, x in ready.items():
        check(
            x["direct_mla_single"]
            and x["page_bytes"] == PAGE
            and x["nixl_initialized"]
            and x["primary_host_data_bytes"] == 0
            and x["guard_pool_bytes"] == cfg["guard_pool_bytes"],
            f"TP{r} Guard",
        )
        for env in ("python", "libc"):
            transport = x["transport"][env]
            check(
                transport["UCX_NET_DEVICES"] == DEVICES[r]
                and transport["UCX_TLS"] == "rc,cuda_copy",
                f"TP{r} Guard UCX {env}",
            )

    logical = SPLIT if guards == 4 else Counter({0: BLOCKS})
    physical = SPLIT if striped else logical
    if striped:
        starts = per_rank("DIRECT_SOURCE_ROWS")
        for r in RANKS:
            check(
                list(map(int, starts[r])) == [1 + (-r * N) % BLOCKS, BLOCKS],
                f"TP{r} source page rotation",
            )
        totals = json.loads(one("RAIL_TOTALS"))
        check(totals["devices"] == DEVICES, "rail devices")
        for kind, repetitions in (("store", 1), ("load", TRIALS)):
            expected = [repetitions * physical[r] * PAGE for r in RANKS]
            check(
                totals[f"{kind}_bytes"] == expected,
                f"{kind} rail bytes, want {expected}",
            )
            calls = totals[f"{kind}_calls"]
            check(
                len(calls) == 4 and all(type(n) is int and n > 0 for n in calls),
                f"{kind} rail calls",
            )

    peers = per_rank("PEER_READY")
    done = per_rank("PEER_DONE")
    verified = per_rank("DIRECT_BYTES_VERIFIED")
    for r in RANKS:
        check(
            peers[r] == "UCX tcp/lo,cuda_copy,cuda_ipc WRITE SGL 1".split(),
            f"TP{r} peer path",
        )
        calls, nbytes = map(int, done[r])
        check(
            nbytes == 3 * TRIALS * physical[r] * PAGE
            and (calls > 0 if nbytes else calls == 0),
            f"TP{r} peer transfers",
        )
        check(verified[r] == [str(SIZE)], f"TP{r} destination verification")

    jobs = keyed("DIRECT_JOB", lambda x: (x["rank"], x["job_id"]))
    # Only the original unstriped one-Guard control bypassed stores on TP1–3.
    writers = RANKS if striped or guards == 4 else (0,)
    expected_jobs = {(r, 1) for r in writers}
    expected_jobs.update((r, j) for r in RANKS for j in range(2, 2 + 4 * TRIALS))
    check(
        jobs.keys() == expected_jobs,
        f"unexpected or missing jobs {jobs.keys() ^ expected_jobs}",
    )
    for (r, j), x in jobs.items():
        kind = "store" if j == 1 else "load"
        blocks = (
            logical[r]
            if j == 1
            else (PARTS[(j - 2) % 4][r] if guards == 4 else (N if r == 0 else 0))
        )
        check(
            x["kind"] == kind
            and x["successful"] == x["requested"] == blocks
            and x["failed"] == 0
            and not x["exchange_failed"]
            and x["bytes"] == blocks * PAGE,
            f"TP{r} job {j}, expected {kind} of {blocks} blocks",
        )

    samples = keyed("DIRECT_SAMPLE", lambda x: (x["kind"], x["iteration"], x["rank"]))
    trials = [("store", 0)] + [("burst", i) for i in range(TRIALS)]
    check(
        samples.keys() == {(kind, i, r) for kind, i in trials for r in RANKS},
        "missing or extra samples",
    )
    rows = []
    for kind, i in trials:
        batch = [samples[kind, i, r] for r in RANKS]
        for r, x in enumerate(batch):
            check(
                x["blocks"] == logical[r]
                and x["bytes"] == logical[r] * PAGE
                and 0 < x["start_ns"] < x["end_ns"],
                f"TP{r} {kind} {i} sample",
            )
        elapsed = (
            max(x["end_ns"] for x in batch) - min(x["start_ns"] for x in batch)
        ) / 1e6
        rows.append((path.name, guards, kind, i, SIZE, elapsed, SIZE / elapsed / 1e6))

    times = [row[5] for row in rows[2:]]
    median = statistics.median(times)
    print(
        path.name,
        "stores ms",
        round(rows[0][5], 2),
        "burst median/min/max ms",
        *(round(x, 2) for x in (median, min(times), max(times))),
        "logical GB/s",
        round(SIZE / median / 1e6, 2),
    )
    return rows


if __name__ == "__main__":
    if len(sys.argv) == 1:
        raise SystemExit("usage: python parse_burst.py LOG [LOG ...]")
    results = [row for filename in sys.argv[1:] for row in read(Path(filename))]
    with Path(__file__).with_name("burst.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow("log guards action iteration guard_bytes ms GB_per_s".split())
        writer.writerows(results)
