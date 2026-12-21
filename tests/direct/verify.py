"""Reference helpers for validating log records."""

import json


def check_log(lines, digest, live=False):
    versions = []
    rows = []
    for line in lines:
        for tag, dest in (
            ("DIRECT_VERSIONS ", versions),
            ("DIRECT_LOOKUP_DRAIN ", rows),
        ):
            if tag in line:
                dest.append(
                    json.JSONDecoder().raw_decode(line.split(tag, 1)[1].lstrip())[0]
                )
    if len(versions) != 1 or versions[0]["source_sha256"] != digest:
        raise ValueError("Run did not use this kit or was restarted")
    if not rows or rows[0] != dict(
        phase="start", passes=0, query_replies=0, first_hits=0
    ):
        raise ValueError("No valid DIRECT_LOOKUP_DRAIN start record")
    fields = ("passes", "query_replies", "first_hits")
    for prev, curr in zip(rows, rows[1:]):
        if curr["phase"] not in ("sample", "stop") or prev["phase"] == "stop":
            raise ValueError("Multiple manager lifetimes")
        if any(type(curr[k]) is not int or curr[k] < prev[k] for k in fields):
            raise ValueError("Counters invalid or reset")
        if curr["first_hits"] > min(curr["passes"], curr["query_replies"]):
            raise ValueError("Impossible first-hit count")
    last = rows[-1]
    if not live and last["phase"] != "stop":
        raise ValueError("No final counters. Use --live to inspect samples.")
    if not live and not last["passes"]:
        raise ValueError("Manager never attempted an early drain")
    return last


def check_batch(lines, live=False):
    tag = "DIRECT_BATCH_LOOKUP "
    fields = (
        "calls",
        "fast_keys",
        "hit_walks",
        "pending_walks",
        "expired",
        "native_suffixes",
    )
    rows = [
        json.JSONDecoder().raw_decode(line.split(tag, 1)[1].lstrip())[0]
        for line in lines
        if tag in line
    ]
    if not rows or rows[0] != dict.fromkeys(fields, 0) | dict(phase="start"):
        raise ValueError("Missing batch prefix start")
    for prev, curr in zip(rows, rows[1:]):
        if curr["phase"] not in ("sample", "stop") or prev["phase"] == "stop":
            raise ValueError("Multiple batch prefix lifetimes")
        if any(type(curr[k]) is not int or curr[k] < prev[k] for k in fields):
            raise ValueError("Invalid batch prefix counters")
        if curr["hit_walks"] + curr["pending_walks"] + curr["expired"] > curr["calls"]:
            raise ValueError("Impossible count of walks")
    if not live and (rows[-1]["phase"] != "stop" or not rows[-1]["fast_keys"]):
        raise ValueError("No batch prefix work observed or missing shutdown")
    return rows[-1]
