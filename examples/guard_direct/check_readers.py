# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TP4 Unix IPC and native fetch claims with file-backed pools and fake CUDA."""

import ctypes
import json
import os
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "src"), str(REPO / "tests/unit")]

# ruff: noqa: E402
import _kvcr_test_utils as u
from gd35 import readers
from gd35.local_batch import _Batch, _Pending
from gd35.ownership import low_owner, owner

from kvcr.service.memory import KVCRPoolAttachment, _KVCRPoolOwner, memmap

PAGE = 4096
RANKS = range(4)


class FakeCuda:
    def __init__(self, device):
        self.device = device
        self.torch = Mock()
        self.rt = Mock()
        self.rt.cudaHostRegister.return_value = 0
        self.rt.cudaHostUnregister.return_value = 0
        self.issued = threading.Event()
        self.release = threading.Event()
        self.release.set()
        self.fail = False

    def prepare(self, direction, src, dst, size):
        gate = NS(query=self.release.is_set, synchronize=self.synchronize)
        return _Pending(direction, gate, gate, (src, dst, [size] * len(src)))

    def launch(self, pending):
        for src, dst, size in zip(*pending.descriptors, strict=True):
            ctypes.memmove(dst, src, size)
            if self.fail:
                raise RuntimeError("Partial enqueue")

    def synchronize(self):
        self.issued.set()
        if not self.release.wait(5):
            raise TimeoutError("Fake CUDA reader timed out")


class Readers(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, DIRECT_RUN_DIR=directory))
        self.enterContext(patch.object(memmap, "hugetlb_enabled", False))
        self.enterContext(patch.object(readers, "_Cuda", FakeCuda))
        self.enterContext(patch.object(readers, "_TIMEOUT", 5))
        self.enterContext(patch.object(readers, "_RETAINED", []))
        self.buffers = [ctypes.create_string_buffer(PAGE * 10) for _ in RANKS]
        self.clients = []
        self.layouts = []
        for rank in RANKS:
            pool = _KVCRPoolOwner.allocate(
                pool_id=str(rank),
                pool_size_bytes=4 * PAGE,
                journal_bytes=2 * PAGE,
                pool_dir=Path(directory),
            )
            self.addCleanup(pool.close)
            attachment = KVCRPoolAttachment.attach(pool.spec)
            self.addCleanup(attachment.close)
            addr = ctypes.addressof(self.buffers[rank])
            region = u.RegionDescriptor(
                mem_type="VRAM",
                device_Id=rank,
                addr=addr,
                count=10,
                stride=PAGE,
                size=PAGE,
                label="p0",
            )
            client = u._new_kvcr(
                u.FakeNixlAgent(),
                u.FakePrimaryPinning(),
                None,
                u.KVCRConfig(nixl_agent_name="target", pool_layouts=[("p0", PAGE)]),
                local_dram=u.LocalDramOptions(
                    [("p0", attachment.data_address, 2 * PAGE)]
                ),
                framework_regions=[region],
            )
            self.addCleanup(client.close)
            client._pool_hold = NS(_attachment=attachment, release=attachment.close)
            _Batch(client, rank, FakeCuda(rank), rank, 2 * PAGE)
            self.clients.append(client)
            self.layouts.append(
                NS(
                    device_index=rank,
                    owner=owner,
                    regions=[{"addr": addr}],
                    labels=("p0",),
                    count=10,
                    page_bytes=PAGE,
                )
            )

        self.pool = self.enterContext(ThreadPoolExecutor(4))
        self.readers = list(
            self.pool.map(
                lambda i: readers.SharedReaders(i, self.layouts[i], self.clients[i]),
                RANKS,
            )
        )
        self.addCleanup(self.cleanup)
        self.set_rows([bytes([i, 0, 0, 0, 0]) for i in (0, 1, 2, 4)], owner)

    def set_rows(self, keys, select):
        self.keys = keys
        self.rows = [
            {key: 1 + (i + rank) % 4 for i, key in enumerate(self.keys)}
            for rank in RANKS
        ]
        self.local = [
            {key: i for i, key in enumerate(k for k in self.keys if select(k) == rank)}
            for rank in RANKS
        ]
        self.failed = [False] * 4

    def cleanup(self):
        for reader in self.readers:
            reader.cuda.release.set()
        self.pool.shutdown()
        for reader in self.readers:
            if reader.poisoned:
                # The test's fake DMA has stopped. In production these mappings
                # must survive until the entire failed TP group terminates.
                for mapping in reader.attachments:
                    mapping.close()
            else:
                reader.close()

    def exchange(self):
        return [
            self.pool.submit(
                reader.exchange, 17, self.rows[i], self.local[i], self.failed[i]
            )
            for i, reader in enumerate(self.readers)
        ]

    def test_real_claims_and_rank_local_rows(self):
        self.check_claims()

    def test_low_owner_claims_and_rank_local_rows(self):
        for reader in self.readers:
            reader.owner = low_owner
        keys = [bytes([i + 1, i, 0, 0, 0, 0]) for i in (0, 1, 2, 4)]
        self.set_rows(keys, low_owner)
        self.check_claims()

    def check_claims(self):
        claims = [[] for _ in RANKS]
        for rank, client in enumerate(self.clients):
            keys = list(self.local[rank])
            if not keys:
                continue
            src = {}
            for i, key in enumerate(keys):
                slot = 6 + i
                ctypes.memset(
                    ctypes.addressof(self.buffers[rank]) + slot * PAGE,
                    0x41 + key[0],
                    PAGE,
                )
                src[key] = [u._mem_descriptor(slot, "p0")]
            deposit = client.deposit(src, expected_layout=["p0"])
            entries = dict(u._poll_until(client, bool))[deposit]
            self.assertTrue(all(r.success for r in entries.values()))
            fetch = client.fetch(keys, expected_layout=["p0"])
            loaded = dict(u._poll_until(client, bool))[fetch]
            # Deliberately shuffle the owner reply order.
            self.local[rank] = {
                key: loaded[key].descriptors[0].element_index for key in reversed(keys)
            }
            claims[rank] = [r.release_handle for r in loaded.values()]

        # Rank 3 owns no pages. It must participate in both barriers.
        self.readers[3].cuda.release.clear()
        tasks = self.exchange()
        for reader in self.readers:
            self.assertTrue(reader.cuda.issued.wait(3))
            self.assertEqual(reader.cuda.rt.cudaHostRegister.call_count, 3)
        self.assertTrue(all(not task.done() for task in tasks))
        with self.assertRaises(RuntimeError):
            self.readers[0].close()
        self.readers[3].cuda.release.set()
        for i, task in enumerate(tasks):
            self.assertTrue(task.result(timeout=5))
            for key, dst in self.rows[i].items():
                self.assertEqual(
                    self.buffers[i][dst * PAGE : (dst + 1) * PAGE],
                    bytes([0x41 + key[0]]) * PAGE,
                )
            self.assertEqual(self.readers[i].pages, len(self.keys))
            self.readers[i].cuda.torch.cuda.set_device.assert_called_once_with(i)
            self.assertEqual(
                self.clients[i].release(claims[i]), [(h, True) for h in claims[i]]
            )
            self.readers[i].close()
            self.assertEqual(self.readers[i].cuda.rt.cudaHostUnregister.call_count, 3)

    def test_missing_owner_consensus_no_dma_next_job_works(self):
        self.failed[2] = True
        self.assertEqual(
            [task.result(timeout=5) for task in self.exchange()], [False] * 4
        )
        self.assertFalse(any(r.cuda.issued.is_set() for r in self.readers))
        self.failed[2] = False
        self.assertEqual(
            [task.result(timeout=5) for task in self.exchange()], [True] * 4
        )

    def assert_fatal(self):
        for task in self.exchange():
            with self.assertRaises((OSError, ValueError, RuntimeError)):
                task.result(timeout=8)
        for reader in self.readers:
            self.assertTrue(reader.poisoned)
            with self.assertRaises(RuntimeError):
                reader.close()
            self.assertFalse(reader.cuda.rt.cudaHostUnregister.called)

    def gated_exchange(self, gate, native_failure=False):
        tasks = []
        for i, reader in enumerate(self.readers):
            reader.submitter = Mock()
            if native_failure and i == 3:
                reader.submitter.submit.side_effect = RuntimeError(
                    "native submit failed"
                )
            tasks.append(
                self.pool.submit(
                    reader.exchange,
                    17,
                    self.rows[i],
                    self.local[i],
                    self.failed[i],
                    input_gate=gate if i == 3 else Mock(),
                )
            )
        return tasks

    def test_input_gate_precedes_native_submit_and_ack(self):
        entered, release = threading.Event(), threading.Event()

        def wait():
            entered.set()
            if not release.wait(5):
                raise TimeoutError("Test marker timed out")

        tasks = self.gated_exchange(NS(wait=wait))
        try:
            self.assertTrue(entered.wait(3))
            self.readers[3].submitter.submit.assert_not_called()
            self.assertTrue(all(not t.done() for t in tasks))
        finally:
            release.set()
        for reader, task in zip(self.readers, tasks, strict=True):
            self.assertTrue(task.result(timeout=5))
            reader.submitter.submit.assert_called_once()

    def test_input_gate_skips_miss(self):
        gate = Mock()
        self.failed[2] = True
        tasks = self.gated_exchange(gate)
        for reader, task in zip(self.readers, tasks, strict=True):
            self.assertFalse(task.result(timeout=5))
            reader.submitter.submit.assert_not_called()
        gate.wait.assert_not_called()

    def test_bad_native_submission_after_input_gate(self):
        gate = Mock()
        tasks = self.gated_exchange(gate, native_failure=True)
        for reader, task in zip(self.readers, tasks, strict=True):
            with self.assertRaises((OSError, RuntimeError)):
                task.result(timeout=8)
            self.assertTrue(reader.poisoned)
            reader.cuda.rt.cudaHostUnregister.assert_not_called()
        gate.wait.assert_called_once()
        self.readers[3].submitter.submit.assert_called_once()
        self.assertIsNotNone(self.readers[3].pending)

    def test_bad_input_event_poison_keeps_mappings(self):
        gate = Mock()
        gate.wait.side_effect = RuntimeError("event failed")
        tasks = self.gated_exchange(gate)
        for reader, task in zip(self.readers, tasks, strict=True):
            with self.assertRaises((OSError, RuntimeError)):
                task.result(timeout=8)
            self.assertTrue(reader.poisoned)
            with self.assertRaises(RuntimeError):
                reader.close()
            reader.cuda.rt.cudaHostUnregister.assert_not_called()
        self.readers[3].submitter.submit.assert_not_called()

    def test_wrong_key_order_is_fatal(self):
        self.rows[0] = dict(reversed(self.rows[0].items()))
        self.assert_fatal()
        self.assertFalse(any(r.cuda.issued.is_set() for r in self.readers))

    def test_slot_bounds(self):
        self.local[0][self.keys[0]] = 2
        self.assert_fatal()
        self.assertFalse(any(r.cuda.issued.is_set() for r in self.readers))

    def test_no_partial_success_on_failed_launch(self):
        self.readers[2].cuda.fail = True
        self.assert_fatal()
        self.assertIsNotNone(self.readers[2].pending)

    def test_striped_segments(self):
        for counts in [(0, 1, 9, 5), (62, 74, 60, 65), (4, 4, 1, 0)]:
            groups = {i: list(range(n)) for i, n in enumerate(counts)}
            starts = []
            for r in RANKS:
                segs = list(readers._segments(r, groups))
                starts.append(segs[0][0])
                for i in RANKS:
                    self.assertEqual(
                        [
                            slot
                            for j, lo, hi in segs
                            if j == i
                            for slot in groups[i][lo:hi]
                        ],
                        groups[i],
                    )
            if min(counts):
                self.assertEqual(starts, list(RANKS))

    def test_peer_disconnect(self):
        self.readers[0].connections.close()
        self.assert_fatal()


class NarrowNativeWindow(unittest.TestCase):
    def test_four_page_exchange(self):
        # Use the normal IPC fixture, including a held final reader, actual
        # host-slot claims and a rank which contributes no source pages.
        self.enterContext(
            patch.dict(
                os.environ,
                D35_DMA_WINDOW_PAGES="4",
                D35_READER_NATIVE="1",
                D35_READER_BLOCKING="1",
                D35_READER_TRITON="0",
            )
        )
        self.enterContext(patch("gd35.reader_submit.Submitter", side_effect=Mock))
        fixture = Readers("test_real_claims_and_rank_local_rows")
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()

        def emulate(cuda):
            def copy(pending, burst):
                self.assertEqual(burst, 4)
                cuda.launch(pending)
                cuda.synchronize()

            return copy

        for reader in fixture.readers:
            reader.submitter.submit.side_effect = emulate(reader.cuda)
        fixture.check_claims()
        for reader in fixture.readers:
            reader.submitter.submit.assert_called_once()

    def test_drain_receipts(self):
        self.enterContext(
            patch.dict(
                os.environ,
                D35_DMA_WINDOW_PAGES="16",
                D35_DMA_DRAIN_PAGES="48",
                D35_READER_NATIVE="1",
                D35_READER_BLOCKING="1",
                D35_READER_TRITON="0",
            )
        )
        self.enterContext(
            patch("gd35.reader_submit.Submitter", return_value=Mock(drain_pages=48))
        )
        fixture = Readers("test_real_claims_and_rank_local_rows")
        self.addCleanup(fixture.doCleanups)
        with patch("builtins.print") as output:
            fixture.setUp()
            fixture.doCleanups()
        observed = [
            json.loads(call.args[1])
            for call in output.call_args_list
            if call.args[0] == "DIRECT_SHARED_READERS"
        ]
        for stage in ("start", "stop"):
            rs = [r for r in observed if r["stage"] == stage]
            self.assertEqual(sorted(r["reader_rank"] for r in rs), list(RANKS))
            self.assertTrue(all(r["dma_window_pages"] == 16 for r in rs))
            self.assertTrue(all(r["dma_drain_pages"] == 48 for r in rs))
            self.assertFalse(any(r["native_event_spin"] for r in rs))

    def test_invalid_drain_alignment(self):
        self.enterContext(
            patch.dict(
                os.environ,
                D35_DMA_WINDOW_PAGES="32",
                D35_DMA_DRAIN_PAGES="48",
                D35_READER_NATIVE="1",
                D35_READER_BLOCKING="1",
                D35_READER_TRITON="0",
            )
        )
        fixture = Readers("test_real_claims_and_rank_local_rows")
        self.addCleanup(fixture.doCleanups)
        with self.assertRaisesRegex(ValueError, "whole number"):
            fixture.setUp()

    def test_incompatible_modes(self):
        with patch.dict(os.environ, D35_DMA_WINDOW_PAGES="4"):
            for native, blocking in [("0", "1"), ("1", "0")]:
                with (
                    self.subTest(native=native, blocking=blocking),
                    patch.dict(
                        os.environ,
                        D35_READER_NATIVE=native,
                        D35_READER_BLOCKING=blocking,
                        D35_READER_TRITON="0",
                    ),
                    patch.object(readers, "_connect") as connect,
                ):
                    fixture = Readers("test_real_claims_and_rank_local_rows")
                    self.addCleanup(fixture.doCleanups)
                    with self.assertRaisesRegex(ValueError, "Four-page|Windowed H2D"):
                        fixture.setUp()
                    fixture.doCleanups()
                    connect.assert_not_called()


if __name__ == "__main__":
    unittest.main()
