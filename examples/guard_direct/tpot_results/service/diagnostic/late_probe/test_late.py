# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU model with the installed worker-side vLLM v0.35 lifecycle methods."""

import ast
import os
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import check_single_fence as fixture
from gd35.worker import DirectGuardWorker

from receipts import check

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fanout_probe"))
import test_probe as old

ROOT = fixture.stub.VLLM_ROOT / "vllm"


def method(path, cls, name, scope):
    file = ROOT / path
    tree = ast.parse(file.read_bytes())
    (body,) = [
        s.body for s in tree.body if isinstance(s, ast.ClassDef) and s.name == cls
    ]
    (m,) = [s for s in body if isinstance(s, ast.FunctionDef) and s.name == name]
    tree.body = [m]
    exec(compile(tree, str(file), "exec"), scope)  # noqa: S102 - pinned vLLM fixture
    return scope[name]


base = fixture.upstream(
    "base.py",
    "KVConnectorBase_V1",
    "reset_capture_state",
    "on_kv_cache_ready",
    "has_connector_metadata",
)
reset = method(
    "v1/worker/gpu/kv_connector.py", "ActiveKVConnector", "reset_capture_state", {}
)
v = fixture.KVCRDirectGuardConnector


class Late(unittest.TestCase):
    def setUp(self):
        self._early = old.HeaderTest()
        self.addCleanup(self._early.doCleanups)
        self._early.setUp()
        os.environ.update(D35_LATE_HEADER="1", D35_FANOUT_HEADER="0")
        for key in (
            "reset_capture_state",
            "on_kv_cache_ready",
            "has_connector_metadata",
        ):
            self.enterContext(
                patch.object(fixture.Base, key, getattr(base, key), create=True)
            )

        def init(c, cfg, role, cache):
            c.connector_worker = NS(worker=cfg.worker)
            c.connector_scheduler = None
            c._kv_transfer_config = NS(
                kv_connector_extra_config=cfg.worker.actor.config.extra_config
            )
            c._vllm_config = NS(
                speculative_config=None, cache_config=NS(cache_dtype="fp8_ds_mla")
            )
            c._connector_metadata = None

        self.enterContext(patch.object(fixture.Base, "__init__", init))
        self.synchronized = set()

    def actors(self, modes=("1",) * 4):
        channels = []
        for i, flag in enumerate(modes):
            with patch.dict(os.environ, D35_LATE_HEADER=flag):
                a = self._early.actor(i)
                a.stop_requested.clear()
                a._wait = lambda a=a: a.stop_requested.wait(0.10)
                for k in ("_metadata", "_ingest", "_poll", "_launch"):
                    setattr(a, k, Mock())
                w = object.__new__(DirectGuardWorker)
                w.actor, w.layout, w._active, w._finished = a, a.layout, set(), {}
                c = v(NS(worker=w), None, None)
                channels.append(c)
                a.start()
                self.addCleanup(self.stop, a)
        for c in channels:
            self.assertTrue(c.connector_worker.worker.actor.ready.wait(6))
        return channels

    def stop(self, a):
        a.stop_requested.set()
        a.join(6)
        self.assertFalse(a.is_alive())

    def notify(self, c):
        hook = method(
            "v1/worker/worker_base.py",
            "WorkerBase",
            "notify_kv_cache_ready",
            {"has_kv_transfer_group": lambda: True, "get_kv_transfer_group": lambda: c},
        )
        a = c.connector_worker.worker.actor
        hook(
            NS(synchronize_device=lambda: self.synchronized.add(a.config.parallel.rank))
        )
        return c._late_header_state

    def batch(self, fault=None):
        channels = self.actors()
        self.assertEqual(self._early.tags, {r: b"pinned+late" for r in range(4)})
        self.assertFalse(self._early.headers)
        self.assertFalse(self._early.log.called)
        self._early.fault = fault
        for c in channels:
            reset(NS(kv_connector=c))
            self.assertEqual(c._late_header_state, "pending")
        self.assertFalse(self._early.headers)

        def verify(c):
            if fault:
                with self.assertRaises(RuntimeError):
                    self.notify(c)
                return c._late_header_state
            return self.notify(c)

        with ThreadPoolExecutor(4, thread_name_prefix="model") as p:
            self.assertEqual(
                list(p.map(verify, channels)), ["failed" if fault else "verified"] * 4
            )
        self.assertEqual(self.synchronized, set(range(4)))
        self.assertEqual(
            self._early.tags, {r: b"post-capture-header" for r in range(4)}
        )
        self.assertEqual(self._early.synced, self._early.threads)
        self.assertEqual(len(self._early.threads), 4)
        log = "".join(c.args[0] for c in self._early.log.call_args_list)
        if fault:
            self.assertEqual(log, "")
            for c in channels:
                with self.assertRaisesRegex(RuntimeError, "verification missing"):
                    c.handle_preemptions(None)
        else:
            self.assertEqual(len(check(log, True)), 4)
            for c in channels:
                with self.assertRaisesRegex(RuntimeError, "Repeated"):
                    self.notify(c)

    def test_late(self):
        self.batch()

    def test_rank_mismatch(self):
        self.batch("order")

    def test_geometry_mismatch(self):
        self.batch("width")

    def test_wait_failure(self):
        self.batch("wait")

    def test_missing_capture(self):
        c = self.actors()[0]
        with self.assertRaisesRegex(RuntimeError, "completed capture"):
            self.notify(c)
        with self.assertRaisesRegex(RuntimeError, "verification missing"):
            c.handle_preemptions(None)

    def test_busy(self):
        c = self.actors()[0]
        reset(NS(kv_connector=c))
        c.connector_worker.worker._active.add(1)
        with self.assertRaisesRegex(RuntimeError, "idle startup"):
            self.notify(c)
        self.assertFalse(self._early.headers)

    def test_metadata(self):
        c = self.actors()[0]
        reset(NS(kv_connector=c))
        c._connector_metadata = object()
        with self.assertRaisesRegex(RuntimeError, "completed capture"):
            self.notify(c)

    def test_skipped(self):
        c = self.actors()[0]
        with self.assertRaisesRegex(RuntimeError, "verification missing"):
            c.handle_preemptions(None)

    def test_mixed(self):
        for c in self.actors(("1", "1", "0", "1")):
            self.assertIn(
                "Mismatched TP4 reader phase", c.connector_worker.worker.actor.error
            )
        self.assertFalse(self._early.headers)

    def test_disabled(self):
        for c in self.actors(("0",) * 4):
            self.assertIsNone(self.notify(c))
        self.assertFalse(self._early.headers)

    def test_modes(self):
        for k, v in [
            ("D35_FANOUT_HEADER", "1"),
            ("D35_LATE_HEADER", "2"),
            ("D35_READERS", "0"),
            ("D35_ROLE", "decode"),
        ]:
            with patch.dict(os.environ, {k: v}), self.assertRaises(ValueError):
                self._early.actor(0)
        with self.assertRaises(ValueError):
            self._early.actor(0, "muse")


if __name__ == "__main__":
    unittest.main(verbosity=2)
