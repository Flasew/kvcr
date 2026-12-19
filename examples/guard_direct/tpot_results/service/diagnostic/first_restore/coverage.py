# SPDX-License-Identifier: Apache-2.0
"""Check first-restore trigger coverage offline on the prior R′ studies."""

import csv
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def summarize(study):
    records = []
    for ledger in sorted((ROOT / study / "audited").glob("*r.json")):
        measures = json.loads(ledger.read_bytes())["measurements"]
        for worker in (0, 1):
            directory = Path(measures[f"worker{worker}"])
            pressure = directory / "pressure-steps.jsonl"
            steps = [json.loads(line) for line in pressure.read_bytes().splitlines()]
            for s in steps:
                jobs = [a for a in s["admitted"] if a["async"]]
                if (
                    len(jobs) != 1
                    or s["sync_load"]
                    or s["total"] != s["decode"]
                    or not s["total"]
                    or not all(r["n"] == 1 and not r["new"] for r in s["rows"])
                    or jobs[0]["external"] < 32 * 64
                ):
                    continue
                assert s["block_size"] == 64 and not jobs[0]["external"] % 64
                assert s["decode"] == len(s["rows"])
                records.append(
                    {
                        "study": study,
                        "case": ledger.stem,
                        "worker": worker,
                        "cold_pair_tok_s": 57171,
                        "step": s["step"],
                        "pages": jobs[0]["external"] // 64,
                        "width": s["decode"],
                        "later_decode_only_rounds": sum(
                            t["step"] > s["step"] and t["total"] == t["decode"] > 0
                            for t in steps
                        ),
                    }
                )
                break
            else:
                raise RuntimeError(f"No match for {study} {ledger.stem} {worker}")
    assert len(records) == 24
    for key in ("step", "pages", "width", "later_decode_only_rounds"):
        values = [r[key] for r in records]
        print(
            study,
            key,
            min(values),
            statistics.median(values),
            max(values),
            file=sys.stderr,
        )
    return records


if __name__ == "__main__":
    rows = summarize("retest") + summarize("joint_queue")
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
