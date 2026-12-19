# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run the real actor startup, reader mode agreement and header verification on CPU."""

import os
import sys
import threading
import unittest
from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import check_transport_stub
from gd35 import readers, worker
from gd35.fanout import Fanout
from gd35.ownership import owner

RANKS = range(4)
PAGE = 3452528


class HeaderTest(unittest.TestCase):
    def setUp(self):
        self.assertIs(worker, check_transport_stub.worker)
        self.enterContext(
            patch.dict(os.environ, {"D35_READERS": "1", "D35_ROLE": "agg"}, clear=True)
        )
        self.enterContext(patch.object(worker, "_RETAINED_NONQUIESCENT_WORKERS", []))
        self.enterContext(patch.object(worker.zmq, "Context"))
        self.enterContext(patch.object(readers, "_Cuda"))
        self.enterContext(patch.object(readers, "_connect", return_value={}))
        self.enterContext(patch.object(readers.SharedReaders, "_map"))
        self.enterContext(patch.object(readers.SharedReaders, "_report"))
        self.enterContext(patch.object(worker, "Fanout", self.create_fanout))
        self.log = self.enterContext(patch("builtins.print"))
        self.pin = threading.Barrier(4, timeout=4)
        self.gather = threading.Barrier(4, timeout=4)
        self.tags = {}
        self.headers = {}
        self.threads = {}
        self.synced = {}
        self.fault = None
        self.enterContext(
            patch.object(
                readers.SharedReaders, "_gather", lambda r, b: self.pin_modes(r.rank, b)
            )
        )
        cuda = NS(device=lambda dev: nullcontext(), stream=lambda stream: nullcontext())
        self.torch = NS(
            cuda=cuda, int64=object(), inference_mode=nullcontext, tensor=self.tensor
        )
        self.enterContext(patch.dict(sys.modules, torch=self.torch))

    def pin_modes(self, rank, tag):
        self.tags[rank] = tag
        self.pin.wait()
        return self.tags

    def tensor(self, fields, *, dtype, device):
        self.assertIs(dtype, self.torch.int64)
        self.assertEqual(device, fields[0])
        self.assertEqual(len(fields), 6)

        def allocate(shape):
            self.assertEqual(shape, (4, 6))
            return NS()

        return NS(new_empty=allocate, fields=fields)

    def create_fanout(self, rank, layout):
        f = object.__new__(Fanout)
        f.device = f.rank = rank
        f.CHUNK = 8
        f.send = NS(shape=(8, PAGE // 8))
        f.scratch = NS(shape=(32, PAGE // 8))

        # rows and all storage APIs are intentionally absent.
        def gather(dst, src):
            assert threading.current_thread().name.startswith("mla")
            assert rank not in self.headers
            self.threads[rank] = threading.get_native_id()
            self.headers[rank] = src.fields

            def wait():
                self.gather.wait()
                rows = [self.headers[i][:] for i in RANKS]
                if self.fault == "wait":
                    raise RuntimeError("collective error")
                if self.fault == "order":
                    rows.reverse()
                if self.fault == "width":
                    rows[3][3] += 1
                dst.tolist = lambda: rows

            return NS(wait=wait)

        def sync():
            self.synced[rank] = threading.get_native_id()

        f.group = NS(_allgather_base=gather, shutdown=lambda: None)
        f.stream = NS(synchronize=sync)
        return f

    def actor(self, rank, family="glm53", single=True):
        config = NS(
            parallel=NS(rank=rank),
            extra_config={"direct_mla_single": single, "d35_family": family},
        )
        layout = NS(
            device_index=rank,
            owner=owner,
            regions=[{"addr": 1}],
            labels=("kv",),
            count=10,
            page_bytes=PAGE,
        )
        gpu = NS(device_Id=rank, addr=1, count=10, stride=PAGE, label="kv")
        local = Mock(
            spec=readers._Batch,
            pinned=True,
            rank=rank,
            gpu=gpu,
            size=PAGE,
            host=NS(count=24),
            addr=2,
        )
        a = worker.DirectIOActor(
            config,
            layout,
            client_factory=lambda _: Mock(_pool_hold=local),
            visibility=Mock(),
            device_setup=lambda: None,
            endpoint="inproc://test",
        )
        a.stop_requested.set()
        a._stats = Mock()
        return a

    def exercise(self, modes, *, failure=None):
        actors = []
        for rank, flag in enumerate(modes):
            if flag is None:
                os.environ.pop("D35_FANOUT_HEADER", None)
            else:
                os.environ["D35_FANOUT_HEADER"] = flag
            actors.append(self.actor(rank))
        for a in actors:
            a.start()
        for a in actors:
            a.join(8)
            self.assertFalse(a.is_alive())
            self.assertTrue(a.ready.is_set())
            if failure:
                self.assertIn(failure, a.error or "")
                # Mode agreement fails before readers exist. A later failure retains them.
                self.assertEqual(a.quiescent, failure == "Mismatched TP4 reader phase")
                guard = object.__new__(worker.DirectGuardWorker)
                guard.actor = a
                with self.assertRaisesRegex(RuntimeError, "actor failed"):
                    guard._check()
            else:
                self.assertIsNone(a.error)
                self.assertTrue(a.quiescent)
        self.assertEqual(self.synced, self.threads)
        return [a.native_id for a in actors]

    def test_enabled(self):
        actor_ids = self.exercise(["1"] * 4)
        self.assertEqual(
            self.headers, {i: [i, 8, 8, PAGE // 8, 32, PAGE // 8] for i in RANKS}
        )
        self.assertEqual(set(self.tags.values()), {b"pinned+header"})
        self.assertTrue(set(actor_ids).isdisjoint(self.threads.values()))
        self.assertCountEqual(
            [c.args[0] for c in self.log.call_args_list],
            [
                f"DIRECT_FANOUT_HEADER {i} {PAGE} 8 48 {actor_ids[i]} {self.threads[i]}"
                for i in RANKS
            ],
        )

    def test_default_and_explicit_zero(self):
        self.exercise([None, "0"] * 2)
        self.assertEqual(set(self.tags.values()), {b"pinned"})
        self.assertEqual(self.headers, {})
        self.log.assert_not_called()

    def test_mixed_reader_mode(self):
        self.exercise(["1", "0", "1", "1"], failure="Mismatched TP4 reader phase")
        self.assertEqual(self.headers, {})
        self.log.assert_not_called()

    def failure(self, mode):
        self.fault = mode
        self.exercise(
            ["1"] * 4,
            failure="collective error" if mode == "wait" else "Inconsistent TP4",
        )
        self.assertEqual(len(self.synced), 4)
        self.log.assert_not_called()

    def test_bad_rank(self):
        self.failure("order")

    def test_bad_width(self):
        self.failure("width")

    def test_wait_fails(self):
        self.failure("wait")

    def test_config(self):
        os.environ["D35_FANOUT_HEADER"] = "1"
        for key, value in (
            ("D35_READERS", "0"),
            ("D35_ROLE", "decode"),
            ("D35_FANOUT_HEADER", "2"),
        ):
            with patch.dict(os.environ, {key: value}), self.assertRaises(ValueError):
                self.actor(0)
        with self.assertRaises(ValueError):
            self.actor(0, "muse")
        with self.assertRaises(ValueError):
            self.actor(0, single=False)


if __name__ == "__main__":
    unittest.main(verbosity=2)
