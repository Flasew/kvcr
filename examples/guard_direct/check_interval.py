# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check that the dedicated worker restores its previous CPython interval."""

import os
import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import check_transport_stub as stub
from gd35.worker_interval import ShortIntervalWorker


class Interval(unittest.TestCase):
    def setUp(self):
        self.addCleanup(sys.setswitchinterval, sys.getswitchinterval())
        self.enterContext(patch.dict(os.environ, D35_ROLE="agg"))
        self.cfg = NS(
            extra_config=dict(direct_mla_single=True, d35_family="glm53"),
            parallel=NS(rank=2, tp_size=4, world_size=4),
        )
        cls = stub.worker.DirectGuardWorker
        self.enterContext(patch.object(cls, "__init__", return_value=None))
        self.stop = self.enterContext(patch.object(cls, "shutdown"))

    def test_cleanup_after_failure(self):
        sys.setswitchinterval(0.005)
        worker = ShortIntervalWorker(self.cfg, None)
        self.assertAlmostEqual(sys.getswitchinterval(), 0.00025)
        self.stop.side_effect = RuntimeError("failed stop")
        with self.assertRaisesRegex(RuntimeError, "failed stop"):
            worker.shutdown()
        self.assertAlmostEqual(sys.getswitchinterval(), 0.005)

    def test_leave_other_owner_alone(self):
        sys.setswitchinterval(0.0001)
        worker = ShortIntervalWorker(self.cfg, None)
        self.assertAlmostEqual(sys.getswitchinterval(), 0.0001)
        sys.setswitchinterval(0.002)
        worker.shutdown()
        self.assertAlmostEqual(sys.getswitchinterval(), 0.002)

    def test_profile(self):
        self.cfg.parallel.world_size = 8
        with self.assertRaisesRegex(ValueError, "dedicated"):
            ShortIntervalWorker(self.cfg, None)
