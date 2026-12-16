# SPDX-License-Identifier: Apache-2.0
"""CPU exercise of the real progress loop with fake CUDA events and NIXL."""

import ctypes
import os
import sys
import threading
import time
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "tests/unit")]

# ruff: noqa: E402
import _kvcr_test_utils as u
from gd35 import local_batch as batch

from kvcr.runtime.progress import _ProgressOp, _TransferRef
from kvcr.types import BlockKey, RegionDescriptor


class FakeCuda:
    def __init__(self):
        self.rt = Mock()
        self.rt.cudaHostRegister.return_value = (
            self.rt.cudaHostUnregister.return_value
        ) = 0
        self.fence = threading.Event()
        self.mode = "ok"
        self.calls = []

    def prepare(self, direction, src, dst, size):
        return batch._Pending(
            direction,
            NS(query=self.fence.is_set),
            NS(query=self.fence.is_set),
            (src, dst, [size] * len(src)),
        )

    def launch(self, pending):
        self.calls.append((pending, threading.get_ident()))
        if self.mode == "submit_error":
            pending.event.query = lambda: True  # unrecorded CUDA event
            raise RuntimeError("after partial enqueue")
        if self.mode == "poll_error":
            pending.event.query = Mock(side_effect=RuntimeError("CUDA fault"))
        for src, dst, size in zip(*pending.descriptors, strict=True):
            ctypes.memmove(dst, src, size)


class LocalBatch(unittest.TestCase):
    def setUp(self):
        self.agent = u.FakeNixlAgent()
        self.cuda = FakeCuda()
        self.hold = Mock()
        self.gpu = ctypes.create_string_buffer(32 * 6)
        self.host = ctypes.create_string_buffer(16 * 8)
        self.gpu.raw = b"".join(bytes([i]) * 32 for i in range(6))
        self.inventory, self.errors = [], []
        self.client = u._new_kvcr(
            self.agent,
            u.FakePrimaryPinning(),
            None,
            u.KVCRConfig(
                nixl_agent_name="target",
                pool_layouts=[("p0", 16)],
                enable_telemetry=True,
                operation_timeout_ms=30000,
                abandon_timeout_ms=60000,
            ),
            local_dram=u.LocalDramOptions(
                [("p0", ctypes.addressof(self.host), len(self.host))]
            ),
            framework_regions=[
                RegionDescriptor(
                    addr=ctypes.addressof(self.gpu),
                    size=16,
                    count=6,
                    stride=32,
                    mem_type="VRAM",
                    device_Id=2,
                    label="p0",
                )
            ],
            on_resilience_event=self.errors.append,
            inventory_sink=self.inventory.append,
        )
        self.addCleanup(self.cleanup)
        self.client._pool_hold = self.hold
        self.core = self.client._core
        self.now = 1.0
        self.core._clock = lambda: self.now
        self.progress = self.core._progress
        self.k0, self.k1 = BlockKey(b"k0"), BlockKey(b"k1")
        self.blocks = {
            self.k0: [u._mem_descriptor(1, "p0")],
            self.k1: [u._mem_descriptor(2, "p0")],
        }

    def cleanup(self):
        self.cuda.fence.set()
        self.cuda.rt.cudaHostUnregister.return_value = 0
        self.client.close()

    def attach(self):
        return batch._Batch(self.client, 2, self.cuda, 2, len(self.host))

    def test_round_trip_uses_real_kvcr_claims_and_telemetry(self):
        local = self.attach()
        dep = self.client.deposit(self.blocks, expected_layout=["p0"])
        u._wait_until(lambda: len(self.cuda.calls) == 1)
        self.assertEqual(self.cuda.calls[0][1], self.progress._thread.ident)
        self.assertFalse(list(self.client.poll_completed()))
        self.assertFalse(self.inventory or self.agent.transfers)
        self.cuda.fence.set()
        done = dict(u._poll_until(self.client, bool))[dep]
        self.assertTrue(all(entry.success for entry in done.values()))
        self.assertEqual(set(self.inventory[-1].keys), set(self.blocks))
        self.cuda.fence.clear()
        delivery = self.client.deliver(
            {
                self.k0: [u._mem_descriptor(4, "p0")],
                self.k1: [u._mem_descriptor(5, "p0")],
            }
        )
        u._wait_until(lambda: len(self.cuda.calls) == 2)
        self.assertFalse(list(self.client.poll_completed()))
        self.assertTrue(self.core._block_record_map[self.k0].local_dram.claim_count)
        self.cuda.fence.set()
        done = dict(u._poll_until(self.client, bool))[delivery]
        self.assertTrue(all(entry.success for entry in done.values()))
        self.assertEqual(
            self.gpu.raw[128:], b"\1" * 16 + b"\4" * 16 + b"\2" * 16 + b"\5" * 16
        )
        self.assertEqual(self.core._block_record_map[self.k0].local_dram.claim_count, 0)
        self.assertEqual(local.stats["fill_bytes"], 32)
        self.assertEqual(local.stats["deliver_bytes"], 32)
        for name in ("local_fill", "local_deliver"):
            self.assertTrue(
                any(
                    v == 32 and labels == (name,)
                    for _, _, v, labels in self.core._stats.records
                )
            )
        self.assertFalse(self.agent.transfers or self.errors)
        self.assertFalse(local.active)
        self.client.close()
        self.hold.release.assert_called_once_with()
        self.cuda.rt.cudaHostRegister.assert_called_once_with(
            ctypes.addressof(self.host), 128
        )
        self.cuda.rt.cudaHostUnregister.assert_called_once_with(
            ctypes.addressof(self.host)
        )
        self.assertNotIn("submit", vars(self.progress))

    def test_nonlocal_operation_keeps_original_progress_and_nixl(self):
        native = self.progress.submit_transfer
        called = threading.Event()

        class Peer(_ProgressOp):
            def progress(_, progress, event):
                self.assertIs(progress, self.progress)
                self.assertEqual(progress.submit_transfer, native)
                called.set()
                return True, True

        self.attach()
        peer = Peer(("peer", 3), frozenset())
        self.progress.submit(peer)
        self.assertTrue(called.wait(1))
        self.assertNotIn("progress", vars(peer))
        self.assertFalse(self.cuda.calls)

    def test_rejects_remote_invalid_index_and_aliased_writes(self):
        local = self.attach()
        src = _TransferRef("target", 1, "p0")
        dst = _TransferRef("target", 2, "p0", False)
        for agent, sources, dests in (
            ("other", [src], [dst]),
            ("target", [_TransferRef("other", 1, "p0")], [dst]),
            ("target", [_TransferRef("target", 6, "p0")], [dst]),
            ("target", [_TransferRef("target", 0, "p0")], [dst]),
            ("target", [src, src], [dst, dst]),
            ("target", [src], [src]),
            ("target", [src], []),
        ):
            with self.assertRaises(ValueError):
                local.submit_transfer(
                    "WRITE", sources, dests, remote_side_agent=agent, backend="UCX"
                )
        self.assertFalse(self.cuda.calls)

    def test_submit_error_does_not_trust_unrecorded_event(self):
        local = self.attach()
        self.cuda.mode = "submit_error"
        op = self.client.deposit(self.blocks)
        u._wait_until(lambda: self.cuda.calls)
        self.assertFalse(list(self.client.poll_completed()))
        self.assertTrue(local.active)
        self.now = 65.0
        failed = dict(u._poll_until(self.client, bool))[op]
        self.assertTrue(all(not result.success for result in failed.values()))
        self.assertEqual([e.state for e in self.errors], ["uncertain"])
        self.assertTrue(local.active)
        self.assertFalse(self.inventory)
        self.cuda.fence.set()
        u._poll_until(self.client, lambda _: len(self.errors) == 2)
        self.assertEqual(self.errors[-1].state, "quiesced")
        self.assertEqual(local.stats["errors"], 1)
        self.assertFalse(local.active)

    def test_poll_error_keeps_claim_until_stream_stops(self):
        local = self.attach()
        self.cuda.mode = "poll_error"
        op = self.client.deposit(self.blocks)
        u._wait_until(lambda: local.active and next(iter(local.active.values())).failed)
        self.assertFalse(list(self.client.poll_completed()))
        self.cuda.fence.set()
        failed = dict(u._poll_until(self.client, bool))[op]
        self.assertTrue(all(not result.success for result in failed.values()))
        self.assertFalse(self.inventory or local.active)

    def test_unregister_blocks_until_progress_drains(self):
        local = self.attach()
        self.client.deposit(self.blocks)
        u._wait_until(lambda: self.cuda.calls)
        with self.assertRaises(RuntimeError):
            local.release()
        thread = threading.Thread(target=self.client.close)
        thread.start()
        try:
            u._wait_until(lambda: self.progress._close_requested)
            time.sleep(0.015)
            self.assertTrue(thread.is_alive())
            self.hold.release.assert_not_called()
            self.cuda.rt.cudaHostUnregister.assert_not_called()
        finally:
            self.cuda.fence.set()
            thread.join(1)
        self.assertFalse(thread.is_alive())
        self.assertTrue(self.progress.is_quiescent())
        self.hold.release.assert_called_once_with()

    def test_failed_pin_preserves_other_owners(self):
        self.cuda.rt.cudaHostRegister.return_value = 712
        with self.assertRaises(RuntimeError):
            self.attach()
        self.client.close()
        self.hold.release.assert_called_once_with()
        self.cuda.rt.cudaHostUnregister.assert_not_called()

    def test_failed_unpin_does_not_release_pool(self):
        self.attach()
        self.cuda.rt.cudaHostUnregister.return_value = 3
        with self.assertRaises(RuntimeError):
            self.client.close()
        self.hold.release.assert_not_called()
        self.assertIsNotNone(self.client._pool_hold)

    def test_disabled_unchanged_and_wrong_deployment_rejected(self):
        with patch.dict(os.environ, {}, clear=True):
            batch.install(None, self.client)
            self.assertNotIn("submit", vars(self.progress))
            os.environ["D35_LOCAL_BATCH"] = "1"
            actor = NS(config=NS(parallel=NS(rank=0)))
            with self.assertRaises(ValueError):
                batch.install(actor, self.client)
        self.assertIs(self.client._pool_hold, self.hold)

    def test_cuda_wrapper_sets_device_stream_and_descriptor_types(self):
        driver = object.__new__(batch._Cuda)
        driver.device = 2
        order = []

        @contextmanager
        def scope(value):
            order.append(("enter", value))
            yield
            order.append(("exit", value))

        def tensor(values, **kwargs):
            self.assertEqual(kwargs, {"device": "cpu", "dtype": "int64"})
            return tuple(values)

        driver.torch = NS(
            int64="int64",
            tensor=tensor,
            cuda=NS(
                Event=lambda: NS(record=lambda s: order.append(("fence", s))),
                device=scope,
                stream=scope,
            ),
        )
        driver.streams = {"fill": "d2h", "deliver": "h2d"}
        driver.copy = lambda *args, **kw: order.append(("copy", args, kw))
        for direction, stream in driver.streams.items():
            order.clear()
            pending = driver.prepare(direction, [5, 7], [9, 11], 16)
            driver.launch(pending)
            self.assertEqual(
                order,
                [
                    ("enter", 2),
                    ("enter", stream),
                    (
                        "copy",
                        ((5, 7), (9, 11), (16, 16)),
                        {"is_src_access_order_any": False},
                    ),
                    ("fence", stream),
                    ("exit", stream),
                    ("exit", 2),
                ],
            )

    def test_delivery_deadline_holds_gpu_until_quiesced(self):
        local = self.attach()
        self.cuda.fence.set()
        self.client.deposit(self.blocks)
        u._poll_until(self.client, bool)
        self.cuda.fence.clear()
        operation = self.client.deliver(self.blocks)
        u._wait_until(lambda: len(self.cuda.calls) == 2)
        self.now = 65.0
        failed = dict(u._poll_until(self.client, bool))[operation]
        self.assertTrue(all(not result.success for result in failed.values()))
        self.assertTrue(local.active)
        self.assertEqual(self.errors[-1].destination_owner, "framework")
        self.assertEqual(self.errors[-1].state, "uncertain")
        self.assertTrue(self.core._block_record_map[self.k0].local_dram.claim_count)
        self.cuda.fence.set()
        u._poll_until(self.client, lambda _: len(self.errors) == 2)
        self.assertEqual(self.errors[-1].state, "quiesced")
        self.assertEqual(self.core._block_record_map[self.k0].local_dram.claim_count, 0)
        self.assertFalse(local.active)


if __name__ == "__main__":
    unittest.main()
