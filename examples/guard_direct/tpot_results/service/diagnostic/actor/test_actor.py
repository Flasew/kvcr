# SPDX-License-Identifier: Apache-2.0
"""Run the pinned vLLM startup hooks, four actors and real socket barriers on CPU."""

import ast
import os
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import check_single_fence as fixture
from gd35 import readers, worker
from gd35.fanout import Fanout
from gd35.layout import PackedLayout
from gd35.ownership import owner
from receipts import RECEIPT


def method(path, cls, name, scope):
    file = fixture.stub.VLLM_ROOT / "vllm" / path
    tree = ast.parse(file.read_bytes())
    (body,) = [
        s.body for s in tree.body if isinstance(s, ast.ClassDef) and s.name == cls
    ]
    (m,) = [s for s in body if isinstance(s, ast.FunctionDef) and s.name == name]
    tree.body = [m]
    exec(compile(tree, str(file), "exec"), scope)  # noqa: S102 - pinned vLLM fixture
    return scope[name]


HOOKS = ("reset_capture_state", "on_kv_cache_ready", "has_connector_metadata")
BASE = fixture.upstream("base.py", "KVConnectorBase_V1", *HOOKS)
RESET = method(
    "v1/worker/gpu/kv_connector.py", "ActiveKVConnector", "reset_capture_state", {}
)
PAGE, RANKS = 3452528, range(4)


class FakeTensor:
    """Only the view of live pages is allowed. Indexing is private scratch only."""

    def __init__(self, rank, shape, *, live=False):
        self.device = NS(type="cuda", index=rank)
        self.shape, self.live = shape, live

    def __getitem__(self, _):
        assert not self.live
        return self

    def view(self, dtype):
        assert self.live
        return self

    def new_empty(self, shape):
        return FakeTensor(self.device.index, shape)

    new_zeros = new_empty

    def index_copy_(self, dim, index, source):
        assert dim == 0 and not self.live and not source.live


def fixture_init(connector, cfg, role, cache):
    connector.connector_worker = NS(worker=cfg.worker)
    connector.connector_scheduler = None
    connector._kv_transfer_config = NS(
        kv_connector_extra_config=cfg.worker.actor.config.extra_config
    )
    connector._vllm_config = NS(
        speculative_config=None, cache_config=NS(cache_dtype="fp8_ds_mla")
    )
    connector._connector_metadata = None


class Startup(unittest.TestCase):
    def setUp(self):
        self.directory = Path(
            self.enterContext(tempfile.TemporaryDirectory(dir="scratch"))
        )
        env = {
            "DIRECT_RUN_DIR": os.path.relpath(self.directory),
            "D35_ROLE": "agg",
            "D35_READERS": "1",
            "D35_N196": "prefetch",
            "D35_LOCAL_BATCH": "1",
            "D35_DEFER_ACTOR": "1",
        }
        self.enterContext(patch.dict(os.environ, env, clear=True))
        self.local = threading.local()
        self.synchronize, self.synced, self.closed = set(), set(), []
        self.fault = None
        self.group_enter, self.gathers = {}, []
        self.gather = threading.Barrier(4, timeout=4)
        self.enterContext(patch.object(fixture.Base, "__init__", fixture_init))
        for name in HOOKS:
            self.enterContext(
                patch.object(fixture.Base, name, getattr(BASE, name), create=True)
            )

        @contextmanager
        def device_scope(device):
            old = getattr(self.local, "device", None)
            self.local.device = device
            try:
                yield
            finally:
                self.local.device = old

        cuda = NS(
            current_device=lambda: self.local.device,
            device=device_scope,
            Stream=self.stream,
            stream=lambda stream: nullcontext(),
            mem_get_info=lambda: (8 << 30, 16 << 30),
        )
        dist = NS(FileStore=Mock(), ProcessGroupNCCL=self.new_group)
        torch = NS(
            cuda=cuda,
            distributed=dist,
            int64=object(),
            inference_mode=nullcontext,
            index_select=self.select,
            accelerator=NS(set_device_index=lambda d: setattr(self.local, "device", d)),
        )
        self.assertIs(worker.Fanout, Fanout)
        self.enterContext(
            patch.dict(sys.modules, {"torch": torch, "torch.distributed": dist})
        )
        self.enterContext(
            patch.object(worker, "PackedLayout", lambda cfg, layout: layout)
        )
        self.enterContext(patch.object(worker.GPUVisibility, "for_device"))
        self.enterContext(patch.object(worker.zmq, "Context"))
        self.enterContext(
            patch("gd35.protocol.metadata_endpoint", return_value="inproc://fanout")
        )
        self.enterContext(
            patch.object(
                worker.DirectIOActor, "_create_client", lambda a: self.client(a)
            )
        )
        for name in ("_proof", "_metadata", "_ingest", "_poll", "_launch", "_stats"):
            self.enterContext(patch.object(worker.DirectIOActor, name))
        self.enterContext(
            patch.object(
                worker.DirectIOActor, "_wait", lambda a: a.stop_requested.wait(0.2)
            )
        )
        self.enterContext(patch.object(readers, "_TIMEOUT", 3))
        self.enterContext(patch.object(readers, "_Cuda"))
        self.enterContext(patch.object(readers.SharedReaders, "_report"))
        self.enterContext(
            patch.object(
                readers.SharedReaders,
                "_map",
                lambda r, local: r.addresses.update({i: i + 1 for i in RANKS}),
            )
        )
        self.registrations = {}
        self.enterContext(patch.object(worker, "_RETAINED_NONQUIESCENT_WORKERS", []))
        self.log = self.enterContext(patch("builtins.print"))

    def client(self, actor):
        rank = actor.config.parallel.rank
        self.registrations[rank] = (threading.get_native_id(), self.synchronize.copy())
        gpu = NS(addr=1, device_Id=rank, count=10, stride=PAGE, label="kv")
        local = Mock(
            spec=readers._Batch,
            pinned=True,
            rank=rank,
            gpu=gpu,
            size=PAGE,
            host=NS(count=24),
            addr=2,
        )
        return Mock(_pool_hold=local)

    def stream(self, device):
        self.assertEqual(self.local.device, device)
        index = device if self.fault != "device" else device + 1
        return NS(device=NS(index=index), synchronize=lambda: self.synced.add(device))

    def select(self, source, dim, index, out):
        self.assertEqual(dim, 0)
        self.assertFalse(source.live or out.live)

    def new_group(self, store, rank, world, timeout):
        self.assertNotIn(rank, self.group_enter)
        self.assertEqual((rank, world), (self.local.device, 4))
        self.group_enter[rank] = (threading.get_native_id(), self.synchronize.copy())

        def exchange(recv, send):
            self.assertEqual(recv.shape, (32, PAGE // 8))
            self.assertEqual(send.shape, (8, PAGE // 8))
            self.assertFalse(recv.live or send.live)
            self.gathers.append(rank)

            def wait():
                self.gather.wait()
                if self.fault == "collective":
                    raise RuntimeError("collective failed")
                if self.fault == "allocation":
                    recv.shape = (31, PAGE // 8)

            return NS(wait=wait)

        return NS(_allgather_base=exchange, shutdown=lambda: self.closed.append(rank))

    def start_rank(self, rank):
        self.local.rank = rank
        config = NS(
            parallel=NS(rank=rank),
            extra_config={
                "direct_mla_single": True,
                "d35_family": "glm53",
            },
        )
        layout = object.__new__(PackedLayout)
        layout.owner, layout.device_index, layout.page_bytes = owner, rank, PAGE
        layout.caches = NS(
            tensors=[NS(tensor=FakeTensor(rank, (10, PAGE // 8), live=True))]
        )
        layout.regions, layout.labels, layout.count = [{"addr": 1}], ("kv",), 10
        layout.pool_layouts = [("kv", PAGE)]
        w = worker.DirectGuardWorker(config, layout)
        return fixture.KVCRDirectGuardConnector(NS(worker=w), None, None)

    def start(self, modes=None, error=None):
        if modes is not None:
            # Same process, four rank-local environment views for the mode read.
            def getenv(k, default=None):
                if k == "D35_DEFER_ACTOR":
                    return modes[self.local.rank]
                return os.getenv(k, default)

            proxy = NS(**vars(os))
            proxy.getenv = getenv
            self.enterContext(patch.object(worker, "os", proxy))
        channels = []
        with ThreadPoolExecutor(4) as pool:
            futures = [pool.submit(self.start_rank, i) for i in RANKS]
            deadline = time.monotonic() + 3
            # Same layout handoff and release condition as run.py.
            try:
                while len(list(self.directory.glob("regions-*.json"))) != 4:
                    for f in futures:
                        if f.done():
                            f.result()
                    if time.monotonic() > deadline:
                        self.fail("layout handoff timed out")
                    time.sleep(0.002)
            finally:
                (self.directory / "guard-ready").touch()
            for f in futures:
                if error:
                    with self.assertRaisesRegex((RuntimeError, ValueError), error):
                        f.result()
                    continue
                c = f.result(timeout=8)
                self.addCleanup(self.close, c)
                channels.append(c)
        return channels

    def close(self, c):
        w = c.connector_worker.worker
        if w.actor.ident is None:
            w.shutdown()
            self.assertTrue(w.actor.quiescent)
            return
        if w.actor.error:
            w.actor.join(3)
            self.assertFalse(w.actor.is_alive())
            self.assertTrue(w.actor.quiescent)
            return
        if not w.actor.is_alive():
            return
        w.shutdown()
        self.assertTrue(w.actor.quiescent and w.actor.readers.closed)
        self.assertFalse(w.actor.is_alive())
        w.actor.client.close.assert_called_once()

    def notify(self, c):
        rank = c.connector_worker.worker.actor.config.parallel.rank
        hook = method(
            "v1/worker/worker_base.py",
            "WorkerBase",
            "notify_kv_cache_ready",
            {
                "has_kv_transfer_group": lambda: True,
                "get_kv_transfer_group": lambda: c,
            },
        )
        hook(NS(synchronize_device=lambda: self.synchronize.add(rank)))
        return c._actor_state

    def exercise(self, mode, fault=None):
        if mode is None:
            del os.environ["D35_DEFER_ACTOR"]
        else:
            os.environ["D35_DEFER_ACTOR"] = mode
        deferred = mode == "1"
        channels = self.start()
        for c in channels:
            self.assertEqual(c.connector_worker.worker.actor.fanout is None, deferred)
            RESET(NS(kv_connector=c))
        self.assertEqual(len(self.group_enter), 0 if deferred else 4)
        self.assertEqual(len(self.registrations), 0 if deferred else 4)
        self.fault = fault
        with ThreadPoolExecutor(4, thread_name_prefix="model") as p:
            futures = [p.submit(self.notify, c) for c in channels]
            for f in futures:
                if fault:
                    with self.assertRaisesRegex(
                        RuntimeError, "collective failed|device or allocation"
                    ):
                        f.result(timeout=8)
                else:
                    self.assertEqual(f.result(timeout=8), "ready" if deferred else None)
        self.assertCountEqual(self.gathers, RANKS)
        self.assertEqual(self.synchronize, set(RANKS))
        self.assertEqual(self.synced, set() if fault == "collective" else set(RANKS))
        logs = "".join(a.args[0] for a in self.log.call_args_list)
        self.assertEqual(len(RECEIPT.findall(logs)), 0 if mode is None or fault else 4)
        if mode is None:
            self.assertFalse(list(self.directory.glob("actor-mode-*")))
        for i, c in enumerate(channels):
            a = c.connector_worker.worker.actor
            tid, synchronized = self.group_enter[i]
            self.assertEqual(synchronized, set(RANKS) if deferred else set())
            self.assertEqual(tid, a.native_id)
            self.assertEqual(self.registrations[i], (tid, synchronized))
            if deferred:
                with self.assertRaisesRegex(RuntimeError, "Repeated"):
                    self.notify(c)
            if fault:
                self.assertEqual(c._actor_state, "failed")
                with self.assertRaisesRegex(RuntimeError, "not ready"):
                    c.handle_preemptions(None)
            self.close(c)
        self.assertCountEqual(self.closed, [] if fault == "collective" else RANKS)

    def test_deferred(self):
        self.exercise("1")

    def test_eager(self):
        self.exercise("0")

    def test_unset(self):
        self.exercise(None)

    def test_mixed(self):
        self.start(("1", "0", "1", "1"), "Mismatched TP4")
        self.assertFalse(self.group_enter)

    def test_missing_rank_flag(self):
        self.start(("1", None, "1", "1"), "Mismatched TP4")
        self.assertFalse(self.group_enter)

    def test_invalid_flag(self):
        self.start(("2",) * 4, "unmodified GLM")
        self.assertFalse(self.group_enter)

    def test_conflicting_flag(self):
        os.environ["D35_FIRST_RESTORE"] = "1"
        self.start(error="unmodified GLM")
        self.assertFalse(self.group_enter)

    def test_collective_fails(self):
        self.exercise("1", "collective")

    def test_wrong_device(self):
        self.exercise("1", "device")

    def test_bad_scratch(self):
        self.exercise("1", "allocation")

    def test_aborted_warmup(self):
        c = self.start()[0]
        w = c.connector_worker.worker
        with self.assertRaisesRegex(RuntimeError, "not ready"):
            w.get_finished()
        w.shutdown()
        self.assertTrue(w.actor.quiescent)
        RESET(NS(kv_connector=c))
        with self.assertRaisesRegex(RuntimeError, "idle startup"):
            self.notify(c)
        self.assertFalse(self.registrations)

    def test_missing_notification(self):
        c = self.start()[0]
        RESET(NS(kv_connector=c))
        fake_time = NS()
        fake_time.monotonic = Mock(side_effect=(0, 91))
        fake_time.monotonic_ns = time.monotonic_ns
        with (
            patch.object(worker, "time", fake_time),
            self.assertRaisesRegex(TimeoutError, "Missing TP4"),
        ):
            self.notify(c)
        self.assertFalse(self.registrations)

    def test_missing_capture(self):
        c = self.start()[0]
        with self.assertRaisesRegex(RuntimeError, "post-capture"):
            self.notify(c)
        with self.assertRaisesRegex(RuntimeError, "not ready"):
            c.handle_preemptions(None)
        self.assertFalse(self.group_enter)

    def test_notified_with_metadata(self):
        c = self.start()[0]
        RESET(NS(kv_connector=c))
        c._connector_metadata = object()
        with self.assertRaisesRegex(RuntimeError, "post-capture"):
            self.notify(c)
        self.assertFalse(self.group_enter)

    def test_no_dispatch_before_ready(self):
        c = self.start()[0]
        with self.assertRaisesRegex(RuntimeError, "not ready"):
            c.handle_preemptions(None)
        self.assertFalse(self.group_enter)

    def test_pending_work_aborts(self):
        c = self.start()[0]
        RESET(NS(kv_connector=c))
        c.connector_worker.worker._active.add(9)
        with self.assertRaisesRegex(RuntimeError, "idle startup"):
            self.notify(c)
        self.assertFalse(self.group_enter)


if __name__ == "__main__":
    unittest.main(verbosity=2)
