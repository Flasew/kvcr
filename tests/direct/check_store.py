# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for the TP4 READY filter using vLLM 0.35's offloading interfaces."""

import os
import sys
import unittest
from concurrent.futures import Future
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

# Load vLLM interfaces with CPU stand-ins for CUDA and NIXL first.
import check_transport_stub
import msgspec

# isort: split
from _kvcr_test_utils import FakeBytesControl
from guard_direct.hint_scope import HintScope
from guard_direct.jobs import IOJob
from guard_direct.layout import PackedLayout
from guard_direct.manager import DirectGuardManager
from guard_direct.metadata import RankQuorum, Response
from guard_direct.metrics import STORE_OFFERED, STORE_SKIPPED, STORE_UNSETTLED
from guard_direct.placement import owner
from guard_direct.run import GIB, config_for, pool_budget
from guard_direct.spec import KVCRDirectGuardSpec
from guard_direct.worker import (
    DIRECT_TRANSPORT,
    DirectIOActor,
    Keys,
    prepare_direct_transport,
)
from vllm.v1.kv_hints import KvHintAction, KvHintsEnvelope
from vllm.v1.kv_offload.base import ReqContext, StoreTrigger, make_offload_key

from kvcr import KVCR, KVCRBindings
from kvcr.config import KVCRBackendConfigs, KVCRConfig, RemoteFWDramOptions
from kvcr.types import CacheTier, QueryStatus


class HintTests(unittest.TestCase):
    def test_malformed_frame_cannot_drain_inventory(self):
        from collections import deque

        import zmq

        actor = DirectIOActor.__new__(DirectIOActor)
        actor._replies = deque()
        actor.inventory = [{"keys": [b"resident"]}]
        actor.pending_stats = None
        actor._stats = Mock()
        sock = Mock()
        sock.recv_multipart.side_effect = [
            [b"wrong-size"],
            [b"id", b"\xc1"],
            [b"id", b"\x81\xa2id"],
            [b"id", msgspec.msgpack.encode({"kind": "poll"})],
            [b"id", msgspec.msgpack.encode({"id": 3, "kind": "unknown"})],
            [b"id", msgspec.msgpack.encode({"id": 4, "kind": "poll"})],
            zmq.Again(),
        ]
        actor._metadata(sock)
        bad, good = [
            msgspec.msgpack.decode(call.args[0][1], type=Response)
            for call in sock.send_multipart.call_args_list
        ]
        self.assertEqual((bad.id, bad.events), (3, []))
        self.assertTrue(bad.error)
        self.assertEqual((good.id, good.events), (4, [{"keys": [b"resident"]}]))
        self.assertIsNone(good.error)

    def test_fetch_advice_round_trip(self):
        client = KVCR(
            KVCRConfig(
                nixl_agent_name="target", pool_layouts=[("", 16)], nixl_listen_port=0
            ),
            KVCRBindings(framework_control=FakeBytesControl(), key_adapter=Keys()),
            KVCRBackendConfigs(
                remote_fw_dram=RemoteFWDramOptions(
                    opportunistic_query=False, eager_ctrl_connect=False
                )
            ),
        )
        self.addCleanup(client.close)
        cfg = NS(
            extra_config=dict(router_hint_block_size=64),
            groups=[NS(group_id=7, tokens_per_block=64)],
            cache=NS(blocks_per_chunk=1, tokens_per_hash=64),
        )
        key = make_offload_key(bytes.fromhex("deadbeeffedcba9876543210"), 7)
        block_hash = 0xFEDCBA9876543210
        self.assertEqual(Keys.encode_to_router(key), block_hash)
        for action in ("kv.fetch", "kv.evict_on_fetch"):
            with self.subTest(action=action):
                payload = dict(
                    source_control_endpoint="tcp://source:1", block_hashes=[block_hash]
                )
                hint = KvHintsEnvelope(
                    "0.1", "m", [KvHintAction("a", action, "1.0", payload)]
                )
                scope = HintScope.create(cfg, msgspec.to_builtins(hint), 16)
                scope.observe(key, 64)
                normalized, *_ = scope.flush()
                self.assertTrue(scope.allows(key))
                DirectIOActor._submit_hint(NS(client=client), normalized, "r")
                self.assertEqual(
                    client.query([key], "r"),
                    [(QueryStatus.FETCHABLE, CacheTier.REMOTE_G2)],
                )
                client.discard_hint("r")
                self.assertEqual(client.query([key], "r"), [(QueryStatus.MISS, None)])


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


class SingleCopyTests(unittest.TestCase):
    def setUp(self):
        with patch.dict(os.environ, DIRECT_MLA_SINGLE="1", DIRECT_SKIP_READY="1"):
            extra = config_for("s", "h", 160 * GIB)["kv_connector_extra_config"]
        self.cfg = NS(
            extra_config=extra,
            enable_kv_cache_events=False,
            replicated_layout=True,
            canonical_layout=False,
            worker_kv_bytes_per_block=64,
            parallel=NS(
                world_size=4,
                local_world_size=4,
                tp_size=4,
                rank=1,
                pp_size=1,
                pcp_size=1,
                dcp_size=1,
                data_parallel_size=1,
            ),
            cache=NS(tokens_per_hash=32, blocks_per_chunk=1),
            groups=(NS(group_id=0, tokens_per_block=64),),
        )
        # Delay different ranks independently without network or worker threads.
        with patch("guard_direct.metadata.MetadataClient") as factory:
            factory.side_effect = [Mock() for _ in range(4)]
            self.q = RankQuorum(self.cfg, max_pending=8)
        for client in self.q.clients:
            client.request.side_effect = iter(range(8))
            client.drain.return_value = []
        self.keys = [make_offload_key(bytes([i]) * 8, 0) for i in (2, 0, 6, 3, 1)]

    def test_launch_options(self):
        with patch.dict(
            os.environ, clear=True, DIRECT_TP_SIZE="4", DIRECT_POOL_GIB="400"
        ):
            self.assertEqual(pool_budget(smoke=False), 100 * GIB)
            self.assertFalse(
                config_for("s", "h", GIB)["kv_connector_extra_config"][
                    "direct_mla_single"
                ]
            )
            os.environ["DIRECT_POOL_GIB"] = "640"
            self.assertEqual(pool_budget(smoke=False), 160 * GIB)
            self.assertEqual(pool_budget(smoke=True), GIB)
            for bad in ("-1", "0", "1.5", "641"):
                os.environ["DIRECT_POOL_GIB"] = bad
                with self.assertRaises(ValueError):
                    pool_budget(smoke=False)
            os.environ["DIRECT_MLA_SINGLE"] = "false"
            with self.assertRaises(ValueError):
                config_for("s", "h", GIB)

    def test_spec_keeps_all_ranks_writing(self):
        self.assertIs(KVCRDirectGuardSpec(self.cfg).replicated_layout, False)
        for target, attr, value in [
            (self.cfg, "replicated_layout", False),
            (self.cfg.parallel, "local_world_size", 2),
            (self.cfg.parallel, "rank", 4),
            (self.cfg, "groups", self.cfg.groups * 2),
            (self.cfg, "canonical_layout", True),
            (self.cfg.cache, "tokens_per_hash", 48),
        ]:
            with (
                self.subTest(attr=attr),
                patch.object(target, attr, value),
                self.assertRaises(ValueError),
            ):
                KVCRDirectGuardSpec(self.cfg)
        with (
            patch.dict(self.cfg.extra_config, direct_mla_single=1),
            self.assertRaises(ValueError),
        ):
            KVCRDirectGuardSpec(self.cfg)

    def test_packed_pages_only(self):
        tensor = check_transport_stub.Tensor((8, 64), "cuda:1", "int8")
        ref = NS(tensor_idx=0, page_size_bytes=64, mapping=None)
        caches = NS(tensors=[NS(tensor=tensor)], group_data_refs=[[ref]])
        self.assertEqual(PackedLayout(self.cfg, caches).page_bytes, 64)
        with patch.object(ref, "page_size_bytes", 32), self.assertRaises(ValueError):
            PackedLayout(self.cfg, caches)
        caches.group_data_refs[0].append(ref)
        with self.assertRaises(ValueError):
            PackedLayout(self.cfg, caches)

    def test_exchange_order_and_release(self):
        # Two rank-2 keys span separate native batches. The later batch
        # finishes first. The first also has a hazard on a peer-owned row.
        cfg = NS(
            extra_config={"direct_mla_single": True, "direct_keys_per_operation": 1},
            parallel=NS(rank=2),
        )
        actor = DirectIOActor(cfg, NS(labels=("p0",), tp_size=4), visibility=Mock())
        actor.fanout = Mock(nbytes=0, calls=0)
        actor.client = Mock()
        actor.client.poll_completed.return_value = []
        futures = [Future(), Future(), Future()]
        actor.executor = Mock()
        actor.executor.submit.side_effect = futures
        ready = Mock()
        ready.query.return_value = False
        a, b, c, d, _ = self.keys
        job = IOJob(
            1,
            "load",
            "r",
            {a: 1, c: 3},
            ready,
            None,
            64,
            full_mapping={a: 1, b: 2, c: 3},
        )
        for handle, key in enumerate((a, c)):
            job.add_operation(handle, [key])
        actor.incoming.put(job)
        actor.incoming.put(
            IOJob(2, "load", "s", {}, ready, None, 64, full_mapping={d: 4})
        )
        actor._ingest()
        actor.hazards.active[7] = {2}
        job.complete(1, {c: NS(success=True)})
        actor._poll()
        ready.query.return_value = True
        actor._poll()
        job.complete(0, {a: NS(success=True)})
        actor._poll()
        actor.executor.submit.assert_not_called()
        actor.hazards.active.clear()
        actor._poll()
        self.assertEqual(
            [(c.args[1], c.args[2]) for c in actor.executor.submit.call_args_list],
            [(1, {b: 2, a: 1}), (1, {c: 3}), (2, {d: 4})],
        )
        self.assertTrue(actor.completed.empty())
        futures[0].set_result(True)
        actor._poll()
        self.assertTrue(actor.completed.empty())
        futures[1].set_result(False)
        futures[2].set_result(True)
        with patch("builtins.print"):
            actor._poll()
        failed = actor.completed.get_nowait()
        self.assertFalse(failed.success)
        self.assertEqual(failed.failed_block_ids, (1, 2, 3))
        self.assertEqual(failed.transfer_size, 128)
        empty = actor.completed.get_nowait()
        self.assertTrue(empty.success)
        self.assertEqual(empty.transfer_size, 0)
        self.assertFalse(actor.jobs)

    def test_query_and_touch_order(self):
        keys = self.keys
        self.assertEqual([owner(k) for k in keys], [2, 0, 2, 3, 1])
        self.q.request("query", "q", keys)
        self.q.request("touch", "q", keys[:3])
        expected = [
            ["HIT", "LOCAL_G2"],
            ["MISS", None],
            ["FETCHING", "LOCAL_G2"],
            ["MISS", None],
            ["HIT", "LOCAL_G2"],
        ]
        for rank, idx in enumerate(([1], [4], [0, 2], [3])):
            client = self.q.clients[rank]
            calls = client.request.call_args_list
            self.assertEqual(calls[0].args, ("query", "q", [keys[i] for i in idx]))
            part = [keys[i] for i in idx if i < 3]
            self.assertEqual(calls[1].args, ("touch", "q", part) if part else ("poll",))
            response = Response(
                id=0,
                statuses=[expected[i] for i in idx],
                observations=[None] * len(idx),
            )
            client.drain.side_effect = (
                [[], [response], [Response(id=1)]]
                if rank == 2
                else [[response, Response(id=1)], [], []]
            )
        self.assertEqual(self.q.drain(), [])
        self.assertEqual(self.q.drain()[0].statuses, expected)
        self.assertEqual(list(self.q.pending), [1])
        self.assertEqual(self.q.drain()[0].statuses, [])
        self.assertFalse(self.q.pending)
        self.q.request("query", "one", keys[:1])
        for rank, client in enumerate(self.q.clients):
            call = client.request.call_args.args
            self.assertEqual(
                call, ("query", "one", keys[:1]) if rank == 2 else ("poll",)
            )
            client.drain.side_effect = [
                [Response(id=2, statuses=expected[:1] if rank == 2 else [])]
            ]
        self.assertEqual(self.q.drain()[0].statuses, expected[:1])

    def test_owner_ready_and_withdrawal(self):
        manager = DirectGuardManager(self.cfg, client=self.q)
        ctx = ReqContext("r")
        manager.on_new_request(ctx)
        key = self.keys[0]
        for removed in (False, True):
            rid = self.q.request("poll")
            for rank, client in enumerate(self.q.clients):
                event = dict(tier="LOCAL_G2", keys=[key], removed=removed)
                client.drain.side_effect = [
                    [Response(id=rid, events=[event] if rank == 2 else [])],
                    [],
                ]
            manager._drain()
            self.assertEqual(key in manager._local_ready, not removed)
            out = manager.prepare_store([key], ctx, trigger=StoreTrigger.ON_COMPUTE)
            self.assertEqual(out.keys_to_store, [key] if removed else [])

    def test_reject_wrong_owner_and_bad_replies(self):
        key = self.keys[0]
        for bad in (b"", b"abcd", make_offload_key(b"K", 1)):
            with self.assertRaises(ValueError):
                self.q.request("query", "q", [bad])
        for client in self.q.clients:
            client.request.assert_not_called()
        replies = [Response(id=0) for _ in range(4)]
        for event in (
            dict(tier="LOCAL_G2", keys=[key], removed=False),
            dict(tier="REMOTE_G2", keys=[self.keys[1]], removed=False),
            dict(tier="LOCAL_G2", keys=[self.keys[1]], removed=1),
        ):
            replies[0].events = [event]
            with self.assertRaisesRegex(ValueError, "inventory"):
                self.q._merge(replies)
        replies[0].events = []
        for pair in ([], [["HIT", "REMOTE_G2"]], [["HIT"]], [["MISS", "LOCAL_G2"]]):
            replies[2].statuses = pair
            with self.assertRaisesRegex(ValueError, "status"):
                self.q._merge(replies, bytes([2]))


if __name__ == "__main__":
    unittest.main()
