# SPDX-License-Identifier: Apache-2.0
"""Synthetic receipts in an archived offline fixture. These are not measurements."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path

from make import HERE, SRC
from receipts import GRAPH, WARMUP, audit, check


class Receipts(unittest.TestCase):
    def example(self, enabled, *, edit=None):
        log = (SRC.parent / "worker.log").read_text(errors="replace")
        ranks = sorted((int(r), int(pid)) for r, pid in GRAPH.findall(log))
        rows = []
        for rank, pid in ranks:
            rows.append(
                [rank, int(enabled), pid, rank, 101, 202, 202 if enabled else 303]
            )
        if edit:
            edit(rows)
        receipts = "".join(
            "DIRECT_DELIVERY_STREAM " + " ".join(map(str, row)) + " END_DELIVERY_STREAM"
            for row in rows
        )
        pos = WARMUP.search(log).start()
        return log[:pos] + receipts + "\n" + log[pos:]

    def test_parser(self):
        for enabled in (True, False):
            log = self.example(enabled)
            self.assertEqual(check(log, enabled), [202 if enabled else 303] * 4)
            with self.assertRaises(AssertionError):
                check(log, not enabled)
            for other in (
                log.replace("DIRECT_DELIVERY_STREAM", "MISSING", 1),
                log.replace("END_DELIVERY_STREAM", "", 1),
                log.replace("Graph capturing finished", "missing", 1),
                log.replace("JIT kernel warmup starting", "missing", 1),
                log + "DIRECT_DELIVERY_STREAM",
                log + "DIRECT_FIRST_RESTORE",
                log.replace('"pending": 0', '"pending": 1'),
                log.replace('"native_submission": true', '"native_submission": false'),
                log.replace('"pinned": false', '"pinned": true'),
                'endpoint="generate"' + log,
            ):
                with self.assertRaises(AssertionError):
                    check(other, enabled)
        for index, value in enumerate([1, 0, 1234, 2, 202, 0, 303]):
            with self.subTest(index=index), self.assertRaises(AssertionError):
                check(
                    self.example(
                        True,
                        edit=lambda rows, i=index, v=value: rows[0].__setitem__(i, v),
                    ),
                    True,
                )

    def test_misplaced(self):
        for enabled in (True, False):
            log = self.example(enabled)
            begin = log.index("DIRECT_DELIVERY_STREAM")
            end = log.rindex("END_DELIVERY_STREAM") + len("END_DELIVERY_STREAM")
            receipts = log[begin:end]
            plain = log[:begin] + log[end:]
            pos = GRAPH.search(plain).start()
            with self.assertRaises(AssertionError):
                check(plain[:pos] + receipts + plain[pos:], enabled)

    def test_exact_sources(self):
        identity = json.loads((HERE / "identity.json").read_bytes())
        with tempfile.TemporaryDirectory(dir=HERE / "scratch") as tmp:
            folder = Path(tmp)
            dst = folder / "src"
            shutil.copytree(SRC, dst)
            for path in identity["files"]:
                shutil.copyfile(HERE / "src" / path, dst / path)
            meta = json.loads((dst / "build.json").read_bytes())
            meta["sources"].update(identity["files"])
            (dst / "build.json").write_text(json.dumps(meta))
            cfg = json.loads((SRC.parent / "config.json").read_bytes())
            for enabled in (False, True):
                cfg["env"]["D35_SHARE_DELIVERY_STREAM"] = str(int(enabled))
                (folder / "config.json").write_text(json.dumps(cfg))
                (folder / "worker.log").write_text(self.example(enabled))
                self.assertEqual(audit(folder, enabled), [202 if enabled else 303] * 4)
                with self.assertRaises(AssertionError):
                    audit(folder, not enabled)
            original = dst / "examples/guard_direct/gd35/fanout.py"
            original.write_text("different constructor")
            with self.assertRaises(AssertionError):
                audit(folder, True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
