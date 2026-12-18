# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU validation of packed low-byte TP ownership and descriptor checks."""

import unittest
from types import SimpleNamespace as NS

import check_readers
import numpy as np
from gd35.layout import PackedLayout
from gd35.ownership import low_owner


def layout():
    packed = object.__new__(PackedLayout)
    packed.count = 10
    packed.owner = low_owner
    packed.regions = [1]
    packed.group_ids = (0,)
    packed.addresses = np.array([0x12340000], dtype=np.uint64)
    packed.sizes = packed.strides = np.array([4096], dtype=np.uint64)
    return packed


def pointers(packed, rows):
    return NS(
        group_block_counts=(len(rows),),
        group_data_ref_counts=(1,),
        sizes=np.full(len(rows), packed.sizes[0], dtype=np.uint64),
        ptrs=packed.addresses[0]
        + packed.strides[0] * np.asarray(rows, dtype=np.uint64),
    )


class PackedChecks(unittest.TestCase):
    def test_alias_and_key_guards(self):
        packed = layout()
        keys = tuple(bytes([i]) + bytes(4) for i in (1, 3))
        for ids, ks in [
            ([1, 1], keys),
            ([0, 1], keys),
            ([1, 10], keys),
            ([1], keys),
            ([1, 2], [keys[1]] * 2),
            ([1, 2], [b"bad", keys[1]]),
            ([1, 2], [keys[0], b"bad-0"]),
        ]:
            with self.assertRaises(ValueError):
                packed.map_low(ks, pointers(packed, ids), 0, load=True)
        for attr in ("sizes", "ptrs"):
            spec = pointers(packed, [1, 2])
            getattr(spec, attr)[0] += 1
            with self.assertRaises(ValueError):
                packed.map_low(keys, spec, 1, load=True)
        for rank in range(4):
            spec = pointers(packed, [1, 2])
            own, rows = packed.map_low(keys, spec, rank, load=False)
            self.assertIsNone(rows)
            self.assertEqual(
                own,
                {
                    k: v
                    for k, v in packed.map_indices(keys, spec).items()
                    if low_owner(k) == rank
                },
            )

    def test_real_claims_on_all_four_ranks(self):
        r = check_readers.Readers("test_low_owner_claims_and_rank_local_rows")
        self.addCleanup(r.doCleanups)
        r.setUp()
        keys = [bytes([i + 1, i, 0, 0, 0, 0]) for i in (0, 1, 2, 4)]
        r.set_rows(keys, low_owner)
        packed = layout()
        for i, reader in enumerate(r.readers):
            reader.owner = low_owner
            spec = pointers(packed, list(r.rows[i].values()))
            mine, rows = packed.map_low(keys, spec, i, load=True)
            self.assertEqual(tuple(mine), tuple(r.local[i]))
            self.assertEqual(dict(rows), r.rows[i])
            self.assertEqual(list(rows.values()), list(r.rows[i].values()))
            with self.assertRaises(TypeError):
                rows[keys[0]] = 4
            r.rows[i] = rows
        r.check_claims()

    def test_submit_preserves_job_and_event(self):
        import queue
        import threading
        from unittest.mock import Mock

        from gd35.worker import DirectGuardWorker

        worker = object.__new__(DirectGuardWorker)
        a = worker.actor = NS(
            error=None,
            is_alive=lambda: True,
            single=True,
            owner=low_owner,
            store_waiter=None,
            readers=NS(),
            incoming=queue.Queue(),
            wakeup=threading.Event(),
        )
        packed = worker.layout = layout()
        packed.page_bytes = 4096
        worker._active = set()
        worker._finished = {}
        worker._pack_once = True
        worker._packed_loads = worker._packed_stores = 0
        worker.config = NS(parallel=NS(rank=0))
        worker.use_readers = True
        worker.reader_meta = NS(
            _gd35_reader_seq=(6, 4),
            load_jobs={31: NS(dst_spec=NS(block_ids=np.array([7, 1, 3])))},
        )
        keys = tuple(bytes([k]) + bytes(4) for k in (5, 4, 1))
        worker.submit_load(
            31, NS(request_id="reader", keys=keys), pointers(packed, [7, 1, 3])
        )
        self.assertTrue(a.wakeup.is_set())
        job = a.incoming.get_nowait()
        self.assertEqual(job.mapping, {keys[1]: 1})
        self.assertEqual(tuple(job.full_mapping), keys)
        self.assertIsNone(job.ready_event)
        self.assertEqual(worker._packed_loads, 1)
        worker.store_ready = Mock()
        worker.submit_store(
            32, pointers(packed, [7, 1, 3]), NS(request_id="writer", keys=keys)
        )
        job = a.incoming.get_nowait()
        self.assertEqual(job.mapping, {keys[1]: 1})
        self.assertIsNone(job.full_mapping)
        self.assertIs(job.ready_event, worker.store_ready)
        self.assertEqual(worker._packed_stores, 1)
