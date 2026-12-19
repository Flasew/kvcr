# SPDX-License-Identifier: Apache-2.0
"""Four CPU workers, real sockets and mapped pools, simulated CUDA fences."""

import ctypes
import os
import threading
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import check_readers as fixture
from gd35 import reader_submit, readers
from gd35.local_batch import _Pending
from gd35.ownership import low_owner
from kvcr.runtime.progress import _TransferRef


class Cuda(fixture.FakeCuda):
    def __init__(self, device):
        super().__init__(device)
        self.owner_done = threading.Event()
        self.streams = {
            d: NS(
                device=NS(index=device),
                cuda_stream=id(self) + i,
                query=lambda: self.owner_done.is_set() and self.release.is_set(),
                cuda=self,
            )
            for i, d in enumerate(("fill", "deliver"))
        }

    def prepare(self, direction, src, dst, size):
        return _Pending(
            direction,
            self.streams[direction],
            NS(query=self.owner_done.is_set),
            (src, dst, [size] * len(src)),
        )


class Native:
    drain_pages = 32
    native_event_spin = False
    fail = False

    def submit(self, pending, burst):
        cuda = pending.stream.cuda
        assert burst == 32 and pending.stream is cuda.streams["deliver"]
        assert pending.direction == "deliver"
        if self.fail:
            raise RuntimeError("Native enqueue failed")
        cuda.launch(pending)
        cuda.synchronize()


class Stream(unittest.TestCase):
    def start(self, flag="1", **extra):
        env = {
            "D35_ROLE": "agg",
            "D35_FAMILY": "glm53",
            "D35_READER_NATIVE": "1",
            "D35_READER_BLOCKING": "1",
            "D35_DMA_WINDOW_PAGES": "32",
            "D35_DMA_DRAIN_PAGES": "32",
        }
        if flag is not None:
            env["D35_SHARE_DELIVERY_STREAM"] = flag
        self.enterContext(patch.dict(os.environ, {**env, **extra}))
        self.enterContext(patch.object(fixture, "FakeCuda", Cuda))
        self.enterContext(patch.object(fixture, "owner", low_owner))
        self.enterContext(patch.object(reader_submit, "Submitter", Native))
        t = fixture.Readers("test_real_claims_and_rank_local_rows")
        self.addCleanup(t.doCleanups)
        t.setUp()
        for reader, client in zip(t.readers, t.clients, strict=True):
            local = client._pool_hold
            self.assertEqual(reader.cuda is local.cuda, flag == "1")
            self.assertIsNot(reader.cuda.streams["deliver"], local.cuda.streams["fill"])
        return t

    def test_disabled(self):
        self.start("0")

    def test_unset(self):
        self.start(None)

    def test_bad_mode(self):
        with self.assertRaisesRegex(ValueError, "native blocking"):
            self.start("invalid")

    def test_wrong_family(self):
        with self.assertRaisesRegex(ValueError, "native blocking"):
            self.start(D35_FAMILY="muse")

    def test_non_native(self):
        with self.assertRaisesRegex(ValueError, "native blocking"):
            self.start(D35_READER_NATIVE="0", D35_DMA_DRAIN_PAGES="0")

    def test_disagreement_in_existing_barrier(self):
        barrier = readers.SharedReaders._barrier

        def mixed(reader, tag):
            self.assertEqual(tag, b"pinned1")
            return barrier(reader, b"pinned0" if reader.rank == 0 else tag)

        self.enterContext(patch.object(readers.SharedReaders, "_barrier", mixed))
        with self.assertRaisesRegex(RuntimeError, "Mismatched TP4 reader phase"):
            self.start()

    def test_public_owner_delivery_with_reader_active(self):
        t = self.start()
        u = fixture.u
        client = t.clients[3]
        cuda = client._pool_hold.cuda
        # Rank 3 owns no keys in the reader fixture. Its unrelated owner
        # delivery writes physical row 9, disjoint from reader rows 1..4.
        key = bytes([3]) + bytes(4)
        cuda.owner_done.set()
        dep = client.deposit(
            {key: [u._mem_descriptor(8, "p0")]}, expected_layout=["p0"]
        )
        self.assertTrue(dict(u._poll_until(client, bool))[dep][key].success)
        cuda.owner_done.clear()
        cuda.release.clear()
        try:
            delivery = client.deliver({key: [u._mem_descriptor(9, "p0")]})
            u._wait_until(lambda: bool(client._pool_hold.active))
            tasks = t.exchange()
            self.assertTrue(cuda.issued.wait(3))
            self.assertFalse(list(client.poll_completed()))
            cuda.owner_done.set()
            self.assertTrue(dict(u._poll_until(client, bool))[delivery][key].success)
            self.assertFalse(any(f.done() for f in tasks))
        finally:
            cuda.owner_done.set()
            cuda.release.set()
        self.assertEqual([f.result(8) for f in tasks], [True] * 4)

    def test_real_claims_and_copy_contents(self):
        t = self.start()
        u, page = fixture.u, fixture.PAGE
        t.set_rows([bytes([i]) + bytes(4) for i in range(4)], low_owner)
        claims = []
        for i, reader in enumerate(t.readers):
            # One local registration and three peer registrations.
            registered = reader.cuda.rt.cudaHostRegister.call_args_list
            self.assertEqual(len(registered), 4)
            self.assertEqual(
                {a.args[0] for a in registered}, set(reader.addresses.values())
            )
            reader.cuda.owner_done.set()
            key, client = t.keys[i], t.clients[i]
            ctypes.memset(ctypes.addressof(t.buffers[i]) + 8 * page, 65 + i, page)
            dep = client.deposit(
                {key: [u._mem_descriptor(8, "p0")]}, expected_layout=["p0"]
            )
            self.assertTrue(dict(u._poll_until(client, bool))[dep][key].success)
            fetch = client.fetch([key], expected_layout=["p0"])
            hit = dict(u._poll_until(client, bool))[fetch][key]
            t.local[i] = {key: hit.descriptors[0].element_index}
            claims.append(hit.release_handle)
        self.assertEqual([f.result(8) for f in t.exchange()], [True] * 4)
        for i, claim in enumerate(claims):
            for key, dst in t.rows[i].items():
                self.assertEqual(
                    t.buffers[i][dst * page : (dst + 1) * page],
                    bytes([65 + key[0]]) * page,
                )
            self.assertEqual(t.clients[i].release([claim]), [(claim, True)])

    def test_failed_reader_retains_claims(self):
        t = self.start()
        t.readers[0].submitter.fail = True
        for f in t.exchange():
            with self.assertRaises((RuntimeError, OSError)):
                f.result(8)
        reader = t.readers[0]
        self.assertTrue(reader.poisoned and reader.pending and reader.attachments)
        with self.assertRaisesRegex(RuntimeError, "Cannot unpin"):
            reader.close()
        self.assertTrue(t.clients[0]._pool_hold.pinned)

    def overlap(self, failed):
        t = self.start()
        local = t.clients[0]._pool_hold
        reader = t.readers[0]
        cuda = local.cuda
        cuda.release.clear()
        cuda.fail = failed
        token, ok = local.submit_transfer(
            "WRITE",
            [_TransferRef("target", 0, "p0", False)],
            [_TransferRef("target", 9, "p0")],
            remote_side_agent="target",
            backend="UCX",
        )
        self.assertEqual(ok, not failed)
        cuda.fail = False
        tasks = t.exchange()
        try:
            self.assertTrue(cuda.issued.wait(3))
            p = local.active[token]
            self.assertIs(p.stream, reader.pending.stream)
            self.assertIsNot(p.event, reader.pending.event)
            self.assertIsNone(local.poll_transfer(token, require_completion=True))
            cuda.owner_done.set()
            result = local.poll_transfer(token, require_completion=True)
            if failed:
                self.assertIsNone(result)
                self.assertIn(token, local.active)
            else:
                self.assertEqual(result, (True, None))
            self.assertFalse(any(f.done() for f in tasks))
            with self.assertRaisesRegex(RuntimeError, "Cannot unpin"):
                reader.close()
        finally:
            cuda.release.set()
        self.assertEqual([f.result(8) for f in tasks], [True] * 4)
        if failed:
            self.assertEqual(
                local.poll_transfer(token, require_completion=True), (False, None)
            )
        self.assertFalse(local.active)
        reader.close()
        self.assertTrue(local.pinned)
        self.assertEqual(cuda.rt.cudaHostUnregister.call_count, 3)

    def test_owner_event_does_not_ack_readers(self):
        self.overlap(False)

    def test_failed_owner_waits_until_shared_queue_drains(self):
        self.overlap(True)
