# SPDX-License-Identifier: Apache-2.0
"""TP4 cache evidence and best-effort fanout with no GPU or network."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import check_transport_stub  # noqa: F401
import msgspec
import zmq

# isort: split
from gd35.distributed import merge, rank_hint
from gd35.early_local import SCHEDULER
from gd35.manager import CacheHitSource, DirectGuardManager, LookupResult
from gd35.ownership import LOW
from gd35.protocol import Response
from gd35.sender import Sender
from vllm.v1.kv_offload.base import ReqContext, StoreTrigger, make_offload_key


class Endpoint:
    def __init__(self, config, max_pending, rank):
        self.replies = []
        self.counter = 0

    def request(self, *args):
        self.counter += 1
        return self.counter

    def drain(self):
        rows, self.replies = self.replies, []
        return rows

    def flush(self):
        pass

    def close(self):
        pass


class LocalFixture(unittest.TestCase):
    family = "glm53"

    def setUp(self):
        self.now = 1.0
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.log = Path(directory.name)
        self.cfg = NS(
            extra_config=dict(
                metadata_inventory_gate=True,
                d35_family=self.family,
                d35_group_id=0,
                guard_pool_bytes=100 * 1024**3,
                cpu_bytes_to_use=0,
                opportunistic_query=False,
                router_hint_block_size=64,
            ),
            enable_kv_cache_events=True,
            parallel=NS(world_size=4, tp_size=4),
            groups=[NS(group_id=0, tokens_per_block=64)],
            cache=NS(tokens_per_hash=64, blocks_per_chunk=1),
        )
        for mock in [
            patch.dict(
                os.environ,
                dict(
                    D35_ROLE="agg",
                    D35_FAST="1",
                    D35_FAMILY=self.family,
                    D35_N196="prefetch",
                    VLLM_KV_CACHE_LAYOUT="BLHNC",
                    D35_RECEIPTS=str(self.log),
                ),
                clear=True,
            ),
            patch("gd35.tp.MetadataClient", Endpoint),
            patch("gd35.tp.monotonic", lambda: self.now),
            patch("gd35.sender.Sender"),
        ]:
            mock.start()
            self.addCleanup(mock.stop)
        self.ctx = ReqContext("R")

    def manager(self):
        m = DirectGuardManager(self.cfg, clock=lambda: self.now)
        self.addCleanup(m.shutdown)
        return m

    def event(self, m, key=b"k", ranks=range(4), removed=False, delay=0):
        q = m._client
        num = q.request("poll")
        e = dict(keys=[key], tier="LOCAL_G2", removed=removed)
        for r, c in enumerate(q.clients):
            c.replies.append(Response(id=num, events=[e] if r in ranks else []))
        self.now += delay
        m._drain()


class FastTests(LocalFixture):
    def test_positive_local_only(self):
        m = self.manager()
        self.event(m, ranks=(0, 1, 2))
        self.assertEqual(m.lookup(b"k", self.ctx), LookupResult.MISS)
        self.event(m, ranks=(3,))
        self.assertEqual(m.lookup(b"k", self.ctx), LookupResult.HIT)
        self.assertEqual(m.get_load_source(b"k", self.ctx), CacheHitSource.HOST)
        self.assertEqual(m.prepare_load([b"k"], self.ctx).keys, (b"k",))
        self.assertFalse(m._requests["R"].queued)
        self.assertEqual(m.lookup(b"k", self.ctx), LookupResult.HIT)
        m.on_request_finished(self.ctx)
        self.assertNotIn("R", m._requests)
        start, done = map(
            json.loads, (self.log / "fast-local.jsonl").read_text().splitlines()
        )
        self.assertEqual(start["kind"], "start")
        self.assertEqual(start["family"], self.family)
        self.assertEqual(done["fast_keys"], 1)
        self.assertFalse(done["hinted"] or done["load_failed"])

    def test_age_is_at_dispatch(self):
        m = self.manager()
        self.event(m, delay=5.1)
        self.assertEqual(m.lookup(b"k", self.ctx), LookupResult.RETRY)
        self.assertIn(b"k", m._requests["R"].queued)
        self.assertEqual(m._requests["R"].fast_expired, 1)

    def test_no_lifetime_extension(self):
        m = self.manager()
        self.event(m, delay=1)
        self.assertEqual(m.lookup(b"k", self.ctx), LookupResult.HIT)
        self.now = 4.5
        self.event(m, key=b"k2")
        self.assertEqual(m.lookup(b"k2", self.ctx), LookupResult.HIT)
        self.assertEqual(m._requests["R"].observations_expire_at, 6.0)
        self.now = 6.0
        self.assertEqual(m.lookup(b"k", self.ctx), LookupResult.RETRY)
        self.assertNotIn(b"k", m._requests["R"].statuses)

    def test_withdraw_any_shard(self):
        m = self.manager()
        self.event(m)
        self.assertEqual(m.lookup(b"k", self.ctx), LookupResult.HIT)
        self.event(m, ranks=(2,), removed=True)
        self.assertEqual(m.lookup(b"k", self.ctx), LookupResult.MISS)
        self.assertFalse(m._fast_local.enabled)
        self.event(m, ranks=(2,))
        self.assertEqual(m.lookup(b"k", self.ctx), LookupResult.RETRY)

    def test_failure(self):
        m = self.manager()
        self.event(m)
        self.assertEqual(m.lookup(b"k", self.ctx), LookupResult.HIT)
        m.mark_load_failure("R")
        self.assertEqual(m.lookup(b"k", self.ctx), LookupResult.MISS)
        self.assertEqual(m.lookup(b"k", ReqContext("other")), LookupResult.RETRY)
        self.assertRaises(ValueError, m.prepare_load, [b"k"], self.ctx)

    def test_pressure(self):
        m = self.manager()
        with patch("gd35.fast_local.MAX_LOCAL_BLOCKS", 1):
            self.event(m)
            self.event(m, key=b"k2")
        self.assertFalse(m._fast_local.enabled)
        self.assertEqual(m.lookup(b"k", self.ctx), LookupResult.RETRY)

    def test_no_hint_or_query_override(self):
        m = self.manager()
        self.event(m)
        for field in [
            "queued",
            "inflight",
            "deferred_requery",
            "misses",
            "hint",
            "statuses",
        ]:
            with self.subTest(field=field):
                ctx = ReqContext(field)
                s = m._state(field)
                if field == "hint":
                    s.hint = {"actions": []}
                elif field == "queued":
                    s.queued[b"k"] = None
                elif field == "statuses":
                    s.statuses[b"k"] = ("FETCHING", "LOCAL_G2")
                    s.observations_expire_at = 6.0
                else:
                    getattr(s, field).add(b"k")
                self.assertEqual(
                    m.lookup(b"k", ctx),
                    LookupResult.MISS if field == "misses" else LookupResult.RETRY,
                )
                self.assertEqual(s.fast_keys, 0)

    def test_control(self):
        del os.environ["D35_FAST"]
        m = self.manager()
        self.event(m)
        self.assertEqual(m.lookup(b"k", self.ctx), LookupResult.RETRY)
        self.assertFalse((self.log / "fast-local.jsonl").exists())

    def test_scope(self):
        for key, value in [
            ("D35_N196", "fetch"),
            ("D35_MOVES", "1"),
            ("D35_ROLE", "pd"),
            ("D35_FAMILY", "muse" if self.family == "glm53" else "glm53"),
        ]:
            with self.subTest(key=key), patch.dict(os.environ, {key: value}):
                self.assertRaises(ValueError, self.manager)
        with (
            patch.dict(os.environ, {"D35_FAMILY": "ds41"}),
            patch.dict(self.cfg.extra_config, {"d35_family": "ds41"}),
        ):
            self.assertRaises(ValueError, self.manager)
        with patch.dict(self.cfg.extra_config, {"d35_group_id": 5}):
            self.assertRaises(ValueError, self.manager)
        self.cfg.parallel.tp_size = 2
        self.assertRaises(ValueError, self.manager)


class StoreBudgetTests(LocalFixture):
    def setUp(self):
        super().setUp()
        os.environ.update(D35_FAST="0", D35_SKIP_STORES="1")
        self.cfg.extra_config.update(
            direct_skip_ready=True, direct_mla_single=True, guard_pool_bytes=8 * 1024**3
        )
        self.cfg.worker_kv_bytes_per_block = 3452528
        self.k, self.a, self.b = [make_offload_key(bytes([i]) * 8, 0) for i in range(3)]

    def active(self):
        m = self.manager()
        m.on_new_request(self.ctx)
        self.store(m, [self.a], [self.a])
        self.event(m, self.k, (0,))
        return m

    def store(self, m, keys, expected):
        output = m.prepare_store(keys, self.ctx, trigger=StoreTrigger.ON_COMPUTE)
        self.assertEqual(output.keys_to_store, expected)
        self.assertEqual(output.store_spec.keys, tuple(expected))
        self.assertFalse(output.keys_to_retry)

    def test_skip_only_published_owners_and_preserve_fence(self):
        m = self.active()
        self.assertEqual(m._store_limit, 2488)
        self.store(m, [self.k], [])
        self.assertEqual(m._active_stores, 1)
        self.store(m, [self.b, self.k, self.a], [self.b, self.a])
        self.assertEqual(m._active_stores, 2)
        self.assertEqual(m._local_ready, {self.k})
        self.assertEqual(len(list(m.take_events())), 1)
        self.assertEqual(m.lookup(self.k, self.ctx), LookupResult.RETRY)
        self.store(m, [self.k], [self.k])  # pending lookup
        for keys in ([self.a], [self.b, self.a], [self.k]):
            m.complete_store(keys, self.ctx, trigger=StoreTrigger.ON_COMPUTE)
        self.assertTrue(m._post_store_poll)
        self.assertEqual(m._active_stores, 0)

    def test_disable_on_withdrawal(self):
        m = self.active()
        self.event(m, self.k, (0,), removed=True)
        self.event(m, self.k, (0,))
        self.store(m, [self.k], [self.k])
        self.assertIsNone(m._store_candidates)

    def test_disable_on_failure(self):
        m = self.active()
        m.complete_store(
            [self.a], self.ctx, trigger=StoreTrigger.ON_COMPUTE, success=False
        )
        self.store(m, [self.k], [self.k])

    def test_owner_limit_counts_unpublished_and_preserves_new_batch(self):
        self.cfg.worker_kv_bytes_per_block = 2 * 1024**3
        m = self.active()
        self.store(m, [self.k], [])
        # Owner zero reaches its limit while the other three have space.
        more = [make_offload_key(bytes([i]) * 8, 0) for i in (4, 8, 12)]
        self.store(m, more + [self.k], more + [self.k])
        self.assertIsNone(m._store_candidates)

    def test_charge_peer_before_sending(self):
        self.cfg.worker_kv_bytes_per_block = 2 * 1024**3
        m = self.active()
        ctx = ReqContext("peer")
        ctx.kv_hints = dict(
            actions=[
                dict(
                    action_type="kv.fetch",
                    payload=dict(
                        source_control_endpoint="tcp://peer:1", block_hashes=[1, 2, 3]
                    ),
                )
            ]
        )
        m._sender.on_hint.side_effect = lambda *_: self.assertIsNone(
            m._store_candidates
        )
        m.on_new_request(ctx)
        m._sender.on_hint.assert_called_once()
        self.store(m, [self.k], [self.k])

    def low_active(self):
        os.environ.update(DIRECT_MLA_SINGLE="1", D35_LOW_OWNER="1")
        self.cfg.extra_config["direct_mla_owner"] = LOW
        self.cfg.worker_kv_bytes_per_block = 2 * 1024**3  # Four slots per owner.
        self.k = make_offload_key(b"\x03" + bytes(8), 0)
        self.a = make_offload_key(b"\x03" + bytes(7) + b"\x01", 0)
        return self.active()

    def test_charge_skew_before_send_without_spending_other_owners(self):
        m = self.low_active()
        self.assertEqual([len(c) for c in m._store_candidates], [1, 1, 0, 0])

        def peer(rid, hashes):
            ctx = ReqContext(
                rid,
                kv_hints=dict(
                    actions=[
                        dict(
                            action_type="kv.fetch",
                            payload=dict(
                                source_control_endpoint="tcp://peer:1",
                                block_hashes=hashes,
                            ),
                        )
                    ]
                ),
            )
            m.on_new_request(ctx)

        peer("balanced", [0, 1, 2, 3])
        self.assertEqual(m._peer_slots, [1] * 4)
        self.store(m, [self.k], [])
        # Two further charges on rank one exhaust its budget including the
        # unpublished offer. Even duplicate hashes are charged before send.
        m._sender.on_hint.side_effect = lambda *_: self.assertIsNone(
            m._store_candidates
        )
        peer("skew", [5, 5])
        self.assertEqual(m._peer_slots, [1, 3, 1, 1])
        self.assertEqual(m._store_limit, 4)
        self.store(m, [self.k], [self.k])

    def test_low_owner_distinct_keys_with_identical_router_hash(self):
        m = self.low_active()
        for i in (0, 1):
            self.event(m, make_offload_key(bytes([i]) + bytes(8), 0), (0,))
        self.assertEqual(len(m._store_candidates[0]), 3)
        self.store(m, [self.k], [])
        self.event(m, make_offload_key(b"\x02" + bytes(8), 0), (0,))
        self.assertIsNone(m._store_candidates)
        self.store(m, [self.k], [self.k])

    def test_low_owner_withdrawal_and_misplaced_publication(self):
        m = self.low_active()
        self.event(m, self.k, (0,), removed=True)
        self.event(m, self.k, (0,))
        self.assertIsNone(m._store_candidates)
        self.store(m, [self.k], [self.k])
        with self.assertRaisesRegex(ValueError, "inventory"):
            self.event(m, self.k, (3,))

    def test_default_and_unsupported_profiles(self):
        with patch.dict(os.environ, D35_SKIP_STORES="0"):
            m = self.active()
            self.store(m, [self.k], [self.k])
        with patch.dict(os.environ, D35_RETENTION="move"):
            self.assertRaises(ValueError, self.manager)
        with patch.dict(self.cfg.extra_config, direct_mla_single=False):
            self.assertRaises(ValueError, self.manager)


class ProbeFixture(LocalFixture):
    def setUp(self):
        super().setUp()
        os.environ.update(D35_FAST="0", D35_PROBE="1")
        self.cfg.extra_config.update(
            direct_mla_single=True, guard_pool_bytes=8 * 1024**3
        )
        with patch("gd35.early_local.version", return_value="0.35.0"):
            m = self.m = self.manager()
        self.ctx = ctx = type(
            "_VllmReqContext", (ReqContext,), {"__module__": SCHEDULER}
        )("R")
        req = NS(
            request_id="R",
            num_tokens=128,
            num_prompt_tokens=128,
            block_hashes=[bytes(8), bytes([1]) * 8],
            skip_reading_external_kv=False,
            resumable=False,
            num_computed_tokens=0,
            kv_hints=None,
        )
        group = NS(
            group_idx=0,
            tokens_per_chunk=64,
            tokens_per_block=64,
            hashes_per_chunk=1,
            sliding_window_size_in_chunks=None,
        )
        cfg = NS(tokens_per_hash=64, kv_group_configs=[group])
        status = NS(
            config=cfg,
            req_context=ctx,
            req=req,
            transfer_jobs=[],
            max_load_tokens=None,
            load_failed=False,
        )
        ctx._scheduler = NS(
            _req_status={"R": status},
            manager=m,
            access_mode=NS(can_read=True),
            _offloading_enabled=True,
            config=cfg,
        )
        self.key = make_offload_key(req.block_hashes[0], 0)
        ctx.set_offload_key_position(self.key, 64)
        self.event(m, key=self.key, ranks=(0,))

    def reply(self, pair=None, withdrawn=False):
        q = self.m._client
        (rid,) = q.pending
        event = dict(keys=[self.key], tier="LOCAL_G2", removed=True)
        for rank, client in enumerate(q.clients):
            client.replies.append(
                Response(
                    id=rid,
                    statuses=[] if rank else [pair or ["HIT", "LOCAL_G2"]],
                    events=[event] if not rank and withdrawn else [],
                )
            )


class ProbeTests(ProbeFixture):
    def test_collect_before_demand(self):
        m, ctx = self.m, self.ctx
        m.on_new_request(ctx)
        self.reply()
        self.assertEqual(m.lookup(self.key, ctx), LookupResult.HIT)
        self.assertEqual(m._requests["R"].early.used, {self.key})
        self.assertEqual(m.prepare_load([self.key], ctx).keys, (self.key,))
        self.event(m, key=self.key, ranks=(0,), removed=True)
        self.assertNotIn(self.key, m._requests["R"].statuses)
        self.event(m, key=self.key, ranks=(0,))
        self.assertEqual(m.lookup(self.key, ctx), LookupResult.RETRY)

    def test_expired_reply(self):
        self.m.on_new_request(self.ctx)
        self.reply()
        self.now += 5
        self.assertEqual(self.m.lookup(self.key, self.ctx), LookupResult.RETRY)

    def test_rearm_once_per_prefix_walk(self):
        m, q = self.m, self.m._client
        self.assertEqual(m.lookup(b"absent", ReqContext("other")), LookupResult.MISS)
        m.on_schedule_end(None)
        (poll_id,) = q.pending
        for client in q.clients:
            client.replies.append(Response(id=poll_id))
        m._drain()
        m.on_new_request(self.ctx)
        self.reply()
        with patch.object(q, "drain", wraps=q.drain) as drain:
            self.assertEqual(m.lookup(self.key, self.ctx), LookupResult.HIT)
            self.assertEqual(m.lookup(b"missing", self.ctx), LookupResult.MISS)
            drain.assert_called_once()

    def test_removed_in_same_reply(self):
        self.m.on_new_request(self.ctx)
        self.reply(withdrawn=True)
        self.assertEqual(self.m.lookup(self.key, self.ctx), LookupResult.MISS)
        self.assertTrue(self.m._requests["R"].early.dropped)

    def test_negative_is_not_a_demand_miss(self):
        self.m.on_new_request(self.ctx)
        self.reply(["MISS", None])
        self.assertEqual(self.m.lookup(self.key, self.ctx), LookupResult.RETRY)

    def test_late_reply_after_finish(self):
        self.m.on_new_request(self.ctx)
        probe = self.m._requests["R"].early
        self.m.on_request_finished(self.ctx)
        self.m.on_new_request(self.ctx)
        self.reply()
        self.assertEqual(self.m.lookup(self.key, self.ctx), LookupResult.RETRY)
        self.assertTrue(probe.dropped)
        self.assertIsNone(self.m._requests["R"].early)

    def test_changed_position(self):
        self.m.on_new_request(self.ctx)
        self.reply()
        self.ctx.set_offload_key_position(self.key, 128)
        self.assertEqual(self.m.lookup(self.key, self.ctx), LookupResult.RETRY)

    def test_bounded_probe_window(self):
        with patch("gd35.early_local.MAX_PENDING", 0):
            self.m.on_new_request(self.ctx)
        self.assertFalse(self.m._client.pending)
        self.assertEqual(self.m.lookup(self.key, self.ctx), LookupResult.RETRY)

    def test_hint_arrives_before_reply(self):
        self.m.on_new_request(self.ctx)
        self.ctx.kv_hints = object()
        self.reply()
        self.m._drain()
        self.assertTrue(self.m._requests["R"].early.dropped)


class PeerTests(unittest.TestCase):
    def setUp(self):
        self.hint = {
            "actions": [
                dict(
                    action_type="kv.fetch",
                    payload=dict(
                        block_hashes=[17, 19],
                        source_control_endpoint="tcp://192.0.2.2:17771",
                    ),
                )
            ]
        }

    def test_mixed_quorum_and_missing_proof(self):
        local = Response(id=1, statuses=[["HIT", "LOCAL_G2"]])
        remote = Response(
            id=1, statuses=[["FETCHABLE", "REMOTE_G2"]], observations=[{"proof": 1}]
        )
        replies = [local, local, remote, local]
        result = merge(Response(id=1), replies)
        self.assertEqual(result.observations, [{"remote": {"2": {"proof": 1}}}])
        remote.observations.clear()
        self.assertEqual(merge(Response(id=1), replies).statuses, [["MISS", None]])
        self.assertRaises(ValueError, merge, Response(id=1), replies[:3])

    def test_send_pressure_preserves_fetch(self):
        before = msgspec.msgpack.encode(self.hint)
        with (
            tempfile.TemporaryDirectory() as out,
            patch.dict(
                os.environ,
                dict(
                    D35_RECEIPTS=out,
                    D35_N196="prefetch",
                    D35_HOST="192.0.2.1",
                    D35_N196_PEER="192.0.2.2",
                ),
                clear=True,
            ),
            patch("gd35.sender.zmq.Context") as context,
        ):
            sockets = [Mock() for _ in range(4)]
            context.instance.return_value.socket.side_effect = sockets
            sockets[2].send.side_effect = zmq.Again
            sender = Sender()
            try:
                sender.on_hint("r", self.hint)
                self.assertEqual(msgspec.msgpack.encode(self.hint), before)
                for rank, socket in enumerate(sockets):
                    dest = f"tcp://192.0.2.1:{17771 + rank}"
                    args = socket.send.call_args.args
                    self.assertEqual(args[1], zmq.NOBLOCK)
                    (action,) = msgspec.msgpack.decode(args[0])["actions"]
                    self.assertEqual(action["action_type"], "kv.prefetch")
                    self.assertEqual(
                        action["payload"],
                        dict(
                            destination_control_endpoint=dest,
                            block_hashes=[17, 19],
                        ),
                    )
                    source = rank_hint(self.hint, rank)["actions"][0]["payload"]
                    self.assertEqual(
                        source["source_control_endpoint"],
                        f"tcp://192.0.2.2:{17771 + rank}",
                    )
                payload = self.hint["actions"][0]["payload"]
                payload["no_retain"] = True
                self.assertRaises(ValueError, sender.on_hint, "r", self.hint)
                del payload["no_retain"]
                payload["source_control_endpoint"] = "tcp://192.0.2.3:17771"
                self.assertRaises(ValueError, sender.on_hint, "r", self.hint)
            finally:
                sender.close()
            row = json.loads((Path(out) / "observer.jsonl").read_text())
            self.assertEqual(row["queued_ranks"], [0, 1, 3])


if __name__ == "__main__":
    unittest.main()
