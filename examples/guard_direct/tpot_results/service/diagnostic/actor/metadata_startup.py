# SPDX-License-Identifier: Apache-2.0
"""Exercise the branch's optional metadata on the same four startup threads."""

import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import test_actor
from gd35 import protocol, worker


class Metadata(unittest.TestCase):
    def exercise(self, mode):
        for module in (worker, protocol):
            self.assertTrue(
                Path(module.__file__).resolve().is_relative_to(Path(os.environ["ROOT"]))
            )
        endpoint = protocol.metadata_endpoint
        fixture = test_actor.Startup(methodName="test_deferred")
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        os.environ.update(
            D35_COMPACT_READY="1",
            D35_QUIET_POLL="1",
            KVCR_DIRECT_META_DIR=str(
                Path("/proc/self/cwd") / "scratch" / fixture.directory.name
            ),
        )
        fixture.enterContext(patch.object(protocol, "metadata_endpoint", endpoint))

        def namespace(**kwargs):
            obj = SimpleNamespace(**kwargs)
            if "parallel" in kwargs:
                obj.engine_id = "cpu"
                obj.parallel.world_size = obj.parallel.tp_size = 4
                obj.parallel.data_parallel_index = 0
            return obj

        fixture.enterContext(patch.object(test_actor, "NS", namespace))
        seen = set()
        close = fixture.close

        def validated_close(c):
            a = c.connector_worker.worker.actor
            if a.is_alive():
                self.assertIsNotNone(a._compact_hit)
                self.assertIsNotNone(a._notice.fd)
                seen.add(a.config.parallel.rank)
            close(c)
            self.assertIsNone(a._notice)

        fixture.close = validated_close
        fixture.exercise(mode)
        self.assertEqual(seen, set(range(4)))
        self.assertEqual(len(list(fixture.directory.glob("*.notice"))), 4)

    def test_deferred_metadata(self):
        self.exercise("1")

    def test_eager_metadata(self):
        self.exercise("0")
