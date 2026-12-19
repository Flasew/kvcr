# SPDX-License-Identifier: Apache-2.0
"""Match one real, certified delivery to the job completed on all four ranks."""

from collections import defaultdict
import json, re
from pathlib import Path

JOB = re.compile(rb'\{"rank": \d+, "kind": "load", "job_id": ')
SIGNAL = re.compile(rb"DIRECT_FIRST_RESTORE (\d+) (\d+) (\d+) ([01])")


def audit(folder, enabled):
    raw = (folder / "worker.log").read_bytes()
    steps = list(
        map(json.loads, (folder / "pressure-steps.jsonl").read_bytes().splitlines())
    )
    signals = SIGNAL.findall(raw)
    assert len(signals) == raw.count(b"DIRECT_FIRST_RESTORE") == int(enabled)
    eligible = None
    queued = []
    for step in steps:
        items = [a for a in step["admitted"] if a["async"]]
        if (
            not eligible
            and len(items) == 1
            and not step["sync_load"]
            and step["total"] == step["decode"] > 0
            and all(r["n"] == 1 and not r["new"] for r in step["rows"])
            and items[0]["external"] >= 32 * 64
        ):
            assert step["block_size"] == 64 and step["decode"] == len(step["rows"])
            eligible = step
        queued.extend((step, a) for a in items)
    assert eligible and queued
    jobs = defaultdict(list)
    for match in JOB.finditer(raw):
        text = raw[match.start() : match.start() + 65536].split(b"\n", 1)[0]
        rank = json.JSONDecoder().raw_decode(text.decode(errors="replace"))[0]
        jobs[rank["job_id"]].append(rank)
    selected = None
    for (step, req), (job, acks) in zip(queued, sorted(jobs.items()), strict=True):
        assert sorted(r["rank"] for r in acks) == [0, 1, 2, 3]
        assert all(
            not r["failed"]
            and not r["exchange_failed"]
            and r["requested"] == r["successful"]
            for r in acks
        )
        shared = "shared_claims" in acks[0]
        assert all(("shared_claims" in r) == shared for r in acks)
        n = sum(r["requested"] for r in acks)
        assert n * 64 == req["external"] > 0
        if step is eligible:
            assert selected is None and shared != enabled
            peer = None
            tail = None
            if enabled:
                jid, pages, width, peer = map(int, signals[0])
                assert (jid, pages, width) == (job, n, step["decode"])
                # A nonshared zero-token job has no forward gate. Require positive
                # evidence that every rank followed the gated native schedule.
                for rank in acks:
                    assert (
                        "post_forward_record_ns" in rank
                        and "post_forward_ready_ns" in rank
                    )
                    assert (
                        rank["submit_ns"]
                        <= rank["post_forward_record_ns"]
                        <= rank["post_forward_ready_ns"]
                        <= rank["cleanup_complete_ns"]
                    )
                    assert "reader_seq" not in rank and "early_claims" not in rank
                tail = (
                    max(r["cleanup_complete_ns"] for r in acks)
                    - max(r["post_forward_ready_ns"] for r in acks)
                ) / 1e6
            else:
                assert all(
                    "post_forward_record_ns" not in r
                    and r["shared_claims"] == r["requested"]
                    for r in acks
                )
            started = min(r["submit_ns"] for r in acks)
            end = max(r["cleanup_complete_ns"] for r in acks)
            assert end > started >= req["ns"]
            selected = dict(
                cold_pair_tok_s=57171,
                activated=int(enabled),
                job=job,
                step=step["step"],
                pages=n,
                width=step["decode"],
                peer=peer,
                post_forward_tail_ms=tail,
                all_rank_ms=(end - started) / 1e6,
            )
        elif step["total"]:
            assert shared
    assert selected
    return selected
