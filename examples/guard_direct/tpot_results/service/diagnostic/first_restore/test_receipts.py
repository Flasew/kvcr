# SPDX-License-Identifier: Apache-2.0
"""Exercise first-restore validation on CPU with a synthetic rank ledger."""

import json
from pathlib import Path
import tempfile
import unittest
from receipts import audit


class Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        step = dict(
            step=8,
            sync_load=False,
            decode=2,
            total=2,
            block_size=64,
            rows=[dict(n=1, new=False)] * 2,
            admitted=[{"async": True, "ns": 100, "external": 64 * 64}],
        )
        (self.folder / "pressure-steps.jsonl").write_text(json.dumps(step) + "\n")
        self.rows = [
            dict(
                rank=i,
                kind="load",
                job_id=5,
                submit_ns=200 + i,
                post_forward_record_ns=255 + i,
                post_forward_ready_ns=320 + i,
                cleanup_complete_ns=420 + i,
                requested=16,
                successful=16,
                failed=0,
                exchange_failed=False,
            )
            for i in range(4)
        ]
        self.prefix = "DIRECT_FIRST_RESTORE 5 64 2 0\n"

    def run_audit(self):
        (self.folder / "worker.log").write_text(
            self.prefix + "\n".join(map(json.dumps, self.rows)) + "\n"
        )
        return audit(self.folder, True)

    def test_success(self):
        result = self.run_audit()
        self.assertEqual(result["all_rank_ms"], 223 / 1e6)
        self.assertEqual(result["post_forward_tail_ms"], 100 / 1e6)

    def test_missing(self):
        self.rows[3].pop("post_forward_record_ns")
        with self.assertRaises(AssertionError):
            self.run_audit()

    def test_out_of_order(self):
        self.rows[1]["post_forward_ready_ns"] = 250
        with self.assertRaises(AssertionError):
            self.run_audit()

    def test_bad_path(self):
        self.rows[2]["early_claims"] = True
        with self.assertRaises(AssertionError):
            self.run_audit()

    def test_duplicate(self):
        self.prefix *= 2
        with self.assertRaises(AssertionError):
            self.run_audit()

    def test_incomplete(self):
        self.rows.pop()
        with self.assertRaises(AssertionError):
            self.run_audit()


if __name__ == "__main__":
    unittest.main()
