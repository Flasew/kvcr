# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for the TP4 READY filter using vLLM 0.35's offloading interfaces."""

import os
import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

# Load vLLM interfaces with CPU stand-ins for CUDA and NIXL first.
import check_transport_stub

# isort: split
from gd35.manager import DirectGuardManager
from gd35.metrics import STORE_OFFERED, STORE_SKIPPED, STORE_UNSETTLED
from gd35.protocol import Response
from gd35.tp import RankQuorum
from gd35.worker import DIRECT_TRANSPORT, prepare_direct_transport
from run import config_for
from vllm.v1.kv_offload.base import ReqContext, StoreTrigger


class Inbox:
    def __init__(self):
        self.number = 0
        self.events = []
        self.quorum = RankQuorum.__new__(RankQuorum)
        self.quorum.owners = {}
        self.quorum.full_mask = 15

    def request(self, kind, request_id="", keys=(), hint=None):
        self.number += 1
        return self.number

    def flush(self):
        pass

    def drain(self):
        replies, self.events = self.events, []
        return [self.quorum._merge(batch) for batch in replies]

    def reply(self, keys=(), *, removed=False, ranks=range(4), number=None):
        if number is None:
            number = self.request("poll")
        change = dict(tier="LOCAL_G2", keys=list(keys), removed=removed)
        self.events.append(
            [
                Response(id=number, events=[change] if r in ranks else [])
                for r in range(4)
            ]
        )


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.io = Inbox()
        cfg = NS(
            extra_config=dict(
                metadata_inventory_gate=True,
                direct_skip_ready=True,
                enable_telemetry=True,
            ),
            enable_kv_cache_events=False,
        )
        self.manager = DirectGuardManager(cfg, client=self.io)
        self.ctx = ReqContext("r")
        self.manager.on_new_request(self.ctx)

    def store(self, keys, expected):
        out = self.manager.prepare_store(
            keys, self.ctx, trigger=StoreTrigger.ON_COMPUTE
        )
        self.assertEqual(out.keys_to_store, expected)
        self.assertEqual(out.store_spec.keys, tuple(expected))
        self.assertEqual(out.store_spec.request_id, "r")
        self.assertFalse(out.keys_to_retry)

    def finish(self, keys, success=True):
        self.manager.complete_store(
            keys, self.ctx, trigger=StoreTrigger.ON_COMPUTE, success=success
        )

    def test_full_quorum_and_interleaved_new_sources(self):
        self.io.reply([b"a", b"c"])
        self.store([b"a", b"c"], [])
        self.store([b"a", b"b", b"c", b"d"], [b"b", b"d"])
        stats = self.manager.get_stats()._values
        self.assertEqual(stats[STORE_OFFERED][()], 6)
        self.assertEqual(stats[STORE_SKIPPED][()], 4)
        self.assertEqual(self.manager._active_stores, 1)

    def test_vllm_fences_only_retained_source_rows(self):
        # Load vLLM's real job builder. The fixture supplies an already
        # selected one-group offer with deliberately non-consecutive GPU IDs.
        name = check_transport_stub.v1 + ".offloading"
        trigger = name + ".store_triggers"
        keys = [b"a", b"b", b"c", b"d"]
        offer = NS(keys=keys, num_offloadable_tokens=256, group_ranges=[(0, 4)])
        dependencies = {
            "typing_extensions": NS(override=lambda method: method),
            "vllm.v1.core.sched.output": NS(SchedulerOutput=object),
            name + ".common": NS(ReqId=str),
            name + ".events": NS(OffloadingEventsTracker=object),
            name + ".state": NS(
                RequestOffloadState=object, SchedulerOffloadConfig=object
            ),
            trigger + ".candidates": NS(
                final_swa_tail_start_chunk=lambda *_: None,
                select_store_candidates=lambda *_: offer,
            ),
        }
        with patch.dict(sys.modules, dependencies):
            check_transport_stub.real_module(trigger + ".base")
            check_transport_stub.real_module(trigger + ".on_compute")
            handler = sys.modules[trigger + ".on_compute"].OnComputeStoreHandler
            cfg = NS(
                blocks_per_chunk=1,
                kv_group_configs=[NS(sliding_window_size_in_chunks=None)],
            )
            state = NS(
                req=NS(request_id="r"),
                req_context=self.ctx,
                group_states=[NS(offload_keys=keys, block_ids=[81, 44, 16, 3])],
            )
            step = NS(num_scheduled_tokens={"r": 1}, finished_req_ids=set())
            jobs = []
            sink = NS(
                prepare_store=lambda k, ctx: self.manager.prepare_store(
                    k, ctx, trigger=StoreTrigger.ON_COMPUTE
                ),
                add_job=lambda *a, **kw: jobs.append((a, kw)),
            )
            evt = NS(record_store=lambda *_: None)
            self.io.reply(keys)
            first = handler(cfg, evt)
            first.build_store_jobs(step, {"r": state}, sink)
            self.assertEqual(first._next_idxs(state), [4])
            self.assertEqual(jobs, [])
            self.io.reply([b"b", b"d"], ranks=(1,), removed=True)
            handler(cfg, evt).build_store_jobs(step, {"r": state}, sink)
            [((_, sent, gpu, spec), fences)] = jobs
            self.assertEqual(sent, (b"b", b"d"))
            self.assertEqual(spec.keys, sent)
            self.assertEqual(gpu.block_ids.tolist(), [44, 3])
            self.assertIsNone(fences["fenced_block_ids"])
            self.assertEqual(fences["deferred_fence_block_ids"], [44, 3])

    def test_missing_rank_eviction_and_republication(self):
        self.io.reply([b"a"], ranks=(0, 1, 2))
        self.manager._drain()
        self.assertNotIn(b"a", self.manager._local_ready)
        self.io.reply([b"a"], ranks=(3,))
        self.store([b"a"], [])
        self.io.reply([b"a"], removed=True, ranks=(1,))
        self.store([b"a"], [b"a"])
        self.assertNotIn(b"a", self.manager._local_ready)
        self.finish([b"a"])
        self.manager.on_schedule_end(None)
        self.io.reply([b"a"], ranks=(1,), number=self.io.number)
        self.store([b"a"], [])

    def test_delayed_withdrawal_after_failed_store_and_old_poll(self):
        self.io.reply([b"a"])
        self.store([b"a", b"b"], [b"b"])
        self.manager.on_schedule_end(None)
        old = self.io.number
        self.finish([b"b"], success=False)
        self.io.reply(number=old)
        self.manager.on_schedule_end(None)
        barrier = self.io.number
        self.assertGreater(barrier, old)
        self.store([b"a"], [b"a"])  # Still waiting for a post-completion poll.
        self.io.reply([b"a"], ranks=(1,), removed=True, number=barrier)
        self.finish([b"a"])
        self.manager.on_schedule_end(None)
        self.io.reply(number=self.io.number)
        self.store([b"a"], [b"a"])
        stats = self.manager.get_stats()._values
        self.assertEqual(stats[STORE_UNSETTLED][()], 1)

    def test_pending_store_and_failed_load(self):
        self.io.reply([b"a"])
        self.store([b"b"], [b"b"])
        self.store([b"a"], [b"a"])
        self.finish([b"a"])
        self.finish([b"b"])
        self.manager.on_schedule_end(None)
        self.io.reply(number=self.io.number)
        self.manager.mark_load_failure("r")
        self.store([b"a"], [b"a"])

    def test_misses_and_unconfirmed_keys_are_forwarded(self):
        self.io.reply([b"a", b"b", b"c", b"d", b"e"])
        state = self.manager._requests["r"]
        state.misses.add(b"a")
        state.statuses[b"b"] = ("FETCHING", "LOCAL_G2")
        state.inflight.add(b"c")
        state.queued[b"d"] = None
        state.statuses[b"f"] = ("HIT", "LOCAL_G2")  # no inventory
        self.store([b"a", b"b", b"c", b"d", b"e", b"f"], [b"a", b"b", b"c", b"d", b"f"])

    def test_disable_filter(self):
        self.manager._skip_ready = False
        self.io.reply([b"a"])
        self.manager._drain()
        self.store([b"a"], [b"a"])
        self.finish([b"a"])
        self.assertEqual(self.manager.get_stats()._values[STORE_SKIPPED][()], 0)

    def test_toggles_and_native_transport(self):
        for skip in (0, 1):
            for split in (0, 1):
                with patch.dict(
                    os.environ,
                    DIRECT_TRANSPORT,
                    DIRECT_SKIP_READY=str(skip),
                    DIRECT_RANK_NICS=str(split),
                ):
                    extra = config_for("s", "h", 100 * 2**30)[
                        "kv_connector_extra_config"
                    ]
                    self.assertEqual(extra["cpu_bytes_to_use"], 0)
                    self.assertIs(extra["direct_skip_ready"], bool(skip))
                    self.assertIs(extra["direct_rank_nics"], bool(split))
                    for rank in range(4):
                        p = prepare_direct_transport(
                            rank, "agent", rank_nics=bool(split)
                        )
                        self.assertEqual(
                            p["effective"]["python"], p["effective"]["libc"]
                        )
                        self.assertEqual(
                            p["effective"]["libc"]["UCX_NET_DEVICES"],
                            f"mlx5_{rank * split}:1",
                        )


if __name__ == "__main__":
    unittest.main()
