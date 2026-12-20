# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise TP4 startup and model-stream fences with CPU device doubles.

Use VLLM_SOURCE_ROOT pointing at vLLM 0.35 and run as a separate unittest
process. The startup fixture uses real directory and local socket handoffs.
"""

import json
import os
import sys
import tempfile
import unittest
from collections import OrderedDict
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

# Install the existing CPU-only vLLM, PyTorch and transport stubs first.
ACTOR = Path(__file__).resolve().parent / "tpot_results/service/diagnostic/actor"
with patch.object(sys, "path", [str(ACTOR), *sys.path]):
    import test_actor as old
    from gd35 import protocol, reader_submit, worker
    from gd35.ownership import LOW, low_owner


class Startup(unittest.TestCase):
    setUpFixture = old.Startup.setUp
    start = old.Startup.start
    client = old.Startup.client
    stream = old.Startup.stream
    select = old.Startup.select
    new_group = old.Startup.new_group
    close = old.Startup.close

    def setUp(self):
        # test_actor uses relative sockets beneath ./scratch. Keep the path
        # short enough for AF_UNIX regardless of the source checkout depth.
        root = self.enterContext(tempfile.TemporaryDirectory())
        original = Path.cwd()
        os.chdir(root)
        self.addCleanup(os.chdir, original)
        Path("scratch").mkdir()
        self.endpoint = protocol.metadata_endpoint
        self.setUpFixture()
        del os.environ["D35_DEFER_ACTOR"]
        os.environ.update(
            D35_READERS_ONLY="1",
            D35_FAMILY="glm53",
            D35_LOW_OWNER="1",
            D35_SKIP_STORES="1",
            DIRECT_MLA_SINGLE="1",
            D35_DMA_WINDOW_PAGES="32",
            D35_DMA_DRAIN_PAGES="32",
            D35_SUBMIT_AFTER="sample",
            D35_EARLY_READERS="1",
            D35_PEER_READERS="1",
            D35_READER_BLOCKING="1",
            D35_READER_NATIVE="1",
        )
        self.enterContext(
            patch.object(reader_submit, "Submitter", return_value=NS(drain_pages=32))
        )

    def start_rank(self, rank):
        self.local.rank = rank
        cfg = NS(
            engine_id="cpu",
            parallel=NS(rank=rank, tp_size=4, world_size=4, data_parallel_index=0),
            cache=NS(tokens_per_hash=64, blocks_per_chunk=1),
            groups=[NS(tokens_per_block=64, group_id=0)],
            extra_config={
                "direct_mla_single": True,
                "d35_family": "glm53",
                "direct_skip_ready": True,
                "direct_mla_owner": LOW,
            },
        )
        layout = object.__new__(old.PackedLayout)
        layout.owner, layout.device_index, layout.page_bytes = low_owner, rank, old.PAGE
        layout.caches = NS(
            tensors=[NS(tensor=old.FakeTensor(rank, (10, old.PAGE // 8), live=True))]
        )
        layout.regions, layout.labels, layout.count = [{"addr": 1}], ("kv",), 10
        layout.pool_layouts = [("kv", old.PAGE)]
        w = worker.DirectGuardWorker(cfg, layout)
        return NS(connector_worker=NS(worker=w))

    def test_metadata(self):
        # Use the real compact status and IPC notice setup through shutdown.
        os.environ.update(
            D35_COMPACT_READY="1",
            D35_QUIET_POLL="1",
            KVCR_DIRECT_META_DIR=str(
                Path("/proc/self/cwd") / "scratch" / self.directory.name
            ),
        )
        self.enterContext(patch.object(protocol, "metadata_endpoint", self.endpoint))
        channels = self.start()
        notices = []
        for c in channels:
            actor = c.connector_worker.worker.actor
            self.assertIsNone(actor.fanout)
            self.assertIsNotNone(actor._compact_hit)
            notices.append(actor._notice)
            self.assertIsNotNone(actor._notice.fd)
        self.assertEqual(len(list(self.directory.glob("*.notice"))), 4)
        for c in channels:
            self.close(c)
            self.assertIsNone(c.connector_worker.worker.actor._notice)
        self.assertTrue(all(n.fd is None for n in notices))

    def test_omit(self):
        with patch.object(worker, "Fanout", side_effect=AssertionError("forbidden")):
            channels = self.start()
        self.assertEqual(len(self.registrations), 4)
        self.assertFalse(self.group_enter)
        for c in channels:
            a = c.connector_worker.worker.actor
            self.assertIsNone(a.fanout)
            self.assertEqual(len(a.readers.addresses), 4)
            self.assertIsNotNone(a.readers.submitter)
        self.assertEqual(
            sum(
                x.args[0].startswith("DIRECT_READERS_ONLY 1")
                for x in self.log.call_args_list
            ),
            4,
        )

    def test_explicit_control(self):
        os.environ["D35_READERS_ONLY"] = "0"
        self.start()
        self.assertEqual(len(self.group_enter), 4)
        self.assertCountEqual(self.gathers, range(4))

    def test_unset(self):
        del os.environ["D35_READERS_ONLY"]
        self.start()
        self.assertCountEqual(self.gathers, range(4))
        self.assertFalse(list(self.directory.glob("reader-mode-*")))
        self.assertNotIn("DIRECT_READERS_ONLY", str(self.log.call_args_list))
        self.assertEqual(len(self.group_enter), 4)

    def test_mixed(self):
        self.mismatch("0")

    def test_absent(self):
        self.mismatch(None)

    def test_invalid(self):
        self.mismatch("invalid")

    def mismatch(self, other):
        def getenv(k, d=None):
            if k == "D35_READERS_ONLY":
                return "1" if self.local.rank else other
            return os.getenv(k, d)

        proxy = NS(**vars(os))
        proxy.getenv = getenv
        with patch.object(worker, "os", proxy):
            self.start(error="TP4 reader modes")
        self.assertFalse(self.group_enter or self.registrations)

    def test_unsupported(self):
        os.environ["D35_PEER_READERS"] = "0"
        self.start(error="unsupported")
        self.assertFalse(self.group_enter or self.registrations)


class Claims(unittest.TestCase):
    def setUp(self):
        self.enterContext(
            patch.dict(
                os.environ,
                {"D35_N196": "prefetch", "D35_PEER_READERS": "1"},
                clear=True,
            )
        )
        self.cuda = Mock()
        self.enterContext(patch.dict(sys.modules, {"torch": NS(cuda=self.cuda)}))
        self.event = self.cuda.Event.return_value
        self.event.query.return_value = False
        self.log = self.enterContext(patch("builtins.print"))
        self.key = b"\x00abcd"
        self.rows = {self.key: 42, b"\x01abcd": 43}
        cfg = NS(parallel=NS(rank=0), extra_config={"direct_mla_single": True})
        layout = NS(
            labels=["kv"],
            device_index=0,
            page_bytes=64,
            map_indices=lambda keys, spec: self.rows,
        )
        a = self.actor = worker.DirectIOActor(cfg, layout, visibility=Mock())
        a.client, a.readers, a.executor = Mock(), Mock(), Mock()
        a._reader_mode = "1"
        a.client.poll_completed.return_value = []
        a.client.fetch.return_value = 10
        a.client.release.return_value = [(0, True)]
        a.is_alive = lambda: True
        self.done = a.executor.submit.return_value = Future()
        w = self.w = object.__new__(worker.DirectGuardWorker)
        w.layout, w.config, w.actor = layout, cfg, a
        w._active, w._finished = set(), OrderedDict()

    def bind(self, peer=False):
        a = self.actor
        hint = {"peer": True} if peer else None
        self.w.submit_load(7, NS(keys=list(self.rows), request_id="r", hint=hint), NS())
        a._ingest()
        job = a.jobs[7]
        self.assertEqual(job.owner_slots, {})
        self.assertIsNone(job.reader_seq)
        self.assertIs(job.ready_event, self.event)
        self.event.record.assert_called_once_with(self.cuda.current_stream.return_value)
        self.assertTrue(job.early_claims)
        order = []
        a._submit_hint = lambda h, r: order.append("bind")
        a.client.fetch.side_effect = lambda *args, **kwargs: order.append("claim") or 10
        with patch.object(worker, "rank_hint", return_value=None):
            a._launch()
        self.assertEqual(order, ["bind", "claim"] if peer else ["claim"])
        a.client.deliver.assert_not_called()
        ref = NS(label="kv", element_index=0, end_point_name=a.agent)
        value = NS(success=True, descriptors=[ref], release_handle=0)
        a.client.poll_completed.return_value = [(10, {self.key: value})]
        a._poll()
        a.client.poll_completed.return_value = []
        a.executor.submit.assert_not_called()
        a.client.release.assert_not_called()
        self.event.query.return_value = True
        a._poll()
        a.executor.submit.assert_called_once_with(
            a.readers.exchange, 7, self.rows, {self.key: 0}, False
        )
        a.client.release.assert_not_called()
        self.assertTrue(a.completed.empty())

    def test_event_and_release(self):
        self.bind()
        self.done.set_result(True)
        self.actor._poll()
        self.actor.client.release.assert_called_once_with([0])
        self.assertTrue(self.actor.completed.get_nowait().success)
        receipt = json.loads(self.log.call_args.args[1])
        self.assertTrue(receipt["event_reader"])
        self.assertNotIn("reader_seq", receipt)
        self.assertGreater(receipt["cuda_ready_ns"], receipt["submit_ns"])

    def test_peer_and_miss(self):
        self.bind(True)
        self.actor.client.fetch.assert_called_once_with(
            [self.key], request_id="r", expected_layout=["kv"]
        )
        self.done.set_result(False)
        self.actor._poll()
        self.actor.client.release.assert_called_once_with([0])
        self.assertEqual(self.actor.completed.get_nowait().failed_block_ids, (42, 43))

    def test_poison(self):
        self.bind()
        self.done.set_exception(RuntimeError("fail"))
        with self.assertRaisesRegex(RuntimeError, "fail"):
            self.actor._poll()
        self.actor.client.release.assert_not_called()
        self.assertEqual(self.actor.jobs[7].claims, {0})
        self.assertTrue(self.actor.completed.empty())

    def test_unset_load(self):
        del self.actor._reader_mode
        self.w.submit_load(7, NS(keys=list(self.rows), request_id="r"), NS())
        self.actor._ingest()
        job = self.actor.jobs[7]
        self.assertFalse(job.early_claims)
        self.assertIsNone(job.owner_slots)
        self.assertTrue(job.stripes)
        self.assertIs(job.ready_event, self.event)

    def test_stale_metadata(self):
        self.w.reader_meta = NS(_gd35_reader_seq=(2, 1))
        with self.assertRaisesRegex(RuntimeError, "Unexpected certificate"):
            self.w.submit_load(7, NS(keys=list(self.rows), request_id="r"), NS())
        self.assertTrue(self.actor.incoming.empty())

    def test_certified(self):
        self.w.use_readers = True
        blocks = NS(tolist=lambda: list(self.rows.values()))
        self.w.reader_meta = NS(
            _gd35_reader_seq=(3, 1), load_jobs={7: NS(dst_spec=NS(block_ids=blocks))}
        )
        self.w.submit_load(7, NS(keys=list(self.rows), request_id="r"), NS())
        self.actor._ingest()
        job = self.actor.jobs[7]
        self.assertTrue(job.early_claims)
        self.assertEqual(job.reader_seq, (3, 1))
        self.assertEqual(job.owner_slots, {})
        self.assertIsNone(job.ready_event)
        self.cuda.Event.assert_not_called()

    def test_control(self):
        self.actor._reader_mode = "0"
        self.w.submit_load(7, NS(keys=list(self.rows), request_id="r"), NS())
        self.actor._ingest()
        self.assertIsNone(self.actor.jobs[7].owner_slots)
        self.assertTrue(self.actor.jobs[7].stripes)

    def test_bad_forward_gate(self):
        self.w.forward_gate = object()
        with self.assertRaisesRegex(RuntimeError, "Invalid shared"):
            self.w.submit_load(7, NS(keys=list(self.rows), request_id="r"), NS())


if __name__ == "__main__":
    unittest.main(verbosity=2)
