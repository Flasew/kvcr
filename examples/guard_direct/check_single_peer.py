# SPDX-License-Identifier: Apache-2.0
"""Offline checks of single-copy TP4 peer hints. No devices or live sockets."""

import os
import tempfile
import unittest
from contextlib import ExitStack
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import check_transport_stub  # noqa: F401
import msgspec
import zmq
from run import config_for

# isort: split
from gd35.distributed import SNAPSHOTS, compatibility, configure, endpoint, merge_single
from gd35.hint_scope import external_hash
from gd35.manager import CacheHitSource, DirectGuardManager, LookupResult
from gd35.ownership import LOW, low_owner, owner, placement, stripes
from gd35.protocol import Response
from gd35.tp import RankQuorum
from vllm.v1.kv_offload.base import ReqContext

PEER = "tcp://192.0.2.2:17771"
LOCAL = "tcp://192.0.2.1:17771"


def key(rank, h):
    return bytes([rank]) + bytes(23) + h.to_bytes(8, "big") + bytes(4)


def observation(rank):
    return dict(
        source_endpoint=endpoint(PEER, rank),
        source_incarnation=f"inc-{rank}",
        request_generation="request",
        source_progress_epoch=1,
        residency_generation=1,
        status="FETCHABLE",
        observed_at_monotonic=1.0,
        valid_until_monotonic=3.0,
    )


class Rank:
    def __init__(self, config, max_pending, rank):
        self.rank = rank
        self.owner = placement(config)
        self.requests = []
        self.replies = []
        self.override = None

    def request(self, kind, request_id="", keys=(), hint=None):
        self.requests.append((kind, tuple(keys), hint))
        reply = Response(id=len(self.requests))
        if kind == "query":
            for k in keys:
                assert self.owner(k) == self.rank
                if k == key(0, 7):
                    reply.statuses.append(["HIT", "LOCAL_G2"])
                    reply.observations.append(None)
                else:
                    reply.statuses.append(["FETCHABLE", "REMOTE_G2"])
                    reply.observations.append(self.override or observation(self.rank))
        self.replies.append(reply)
        return reply.id

    def drain(self):
        replies, self.replies = self.replies, []
        return replies

    def flush(self):
        pass

    def close(self):
        pass


class SinglePeerTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        log = self.stack.enter_context(tempfile.TemporaryDirectory())
        env = dict(
            DIRECT_MLA_SINGLE="1",
            D35_ROLE="agg",
            D35_FAMILY="glm53",
            D35_N196="prefetch",
            D35_HOST="192.0.2.1",
            D35_N196_PEER="192.0.2.2",
            D35_RECEIPTS=log,
            VLLM_KV_CACHE_LAYOUT="BLHNC",
        )
        self.stack.enter_context(patch.dict(os.environ, env, clear=True))
        self.stack.enter_context(patch("gd35.tp.MetadataClient", Rank))
        ctx = self.stack.enter_context(patch("gd35.sender.zmq.Context"))
        self.sockets = [Mock() for _ in range(4)]
        ctx.instance.return_value.socket.side_effect = self.sockets
        self.cfg = NS(
            extra_config=dict(
                d35_family="glm53",
                d35_group_id=0,
                direct_mla_single=True,
                guard_pool_bytes=100 * 1024**3,
                cpu_bytes_to_use=0,
                opportunistic_query=False,
                metadata_inventory_gate=True,
                router_hint_block_size=64,
            ),
            enable_kv_cache_events=True,
            parallel=NS(world_size=4, tp_size=4),
            groups=[NS(group_id=0, tokens_per_block=64)],
            cache=NS(tokens_per_hash=64, blocks_per_chunk=1),
        )
        # Owner rank 2 receives two keys, rank 0 one and the others no keys.
        # All three have low bits 3 so a hash-only owner guess would be wrong.
        self.keys = [key(2, 3), key(0, 7), key(2, 11)]
        self.hashes = [external_hash(k[:-4]) for k in self.keys]
        self.hint = dict(
            actions=[
                dict(
                    action_type="kv.fetch",
                    payload=dict(
                        block_hashes=self.hashes, source_control_endpoint=PEER
                    ),
                )
            ]
        )
        self.request = ReqContext("R", kv_hints=self.hint)
        for i, k in enumerate(self.keys):
            self.request.set_offload_key_position(k, (i + 1) * 64)

    def manager(self):
        self.now = 1.5
        self.stack.enter_context(patch("gd35.tp.monotonic", lambda: self.now))
        m = DirectGuardManager(self.cfg, clock=lambda: self.now)
        self.addCleanup(m.shutdown)
        return m

    def test_prefetch_pressure_does_not_drop_request_fetch(self):
        self.check_prefetch(owner)

    def test_low_owner_keeps_broadcast_and_charges_hinted_demand(self):
        os.environ.update(D35_LOW_OWNER="1", D35_SKIP_STORES="1")
        self.cfg.extra_config.update(
            direct_mla_owner=LOW, direct_skip_ready=True, guard_pool_bytes=6 << 30
        )
        self.cfg.worker_kv_bytes_per_block = 1 << 30
        self.assertEqual([low_owner(k) for k in self.keys], [3, 3, 3])
        m = self.check_prefetch(low_owner)
        self.assertEqual(m._peer_slots, [0, 0, 0, 3])
        # Three hash reservations plus three exact demand keys.
        self.assertIsNone(m._store_candidates)

    def check_prefetch(self, select):
        # A missed best-effort prefetch to the actual owner must preserve
        # the request-scoped query and the later load's hint.
        self.sockets[select(self.keys[0])].send.side_effect = zmq.Again
        m = self.manager()
        m.on_new_request(self.request)
        for k in self.keys:
            self.assertEqual(m.lookup(k, self.request), LookupResult.RETRY)
        m.on_schedule_end(None)
        for rank, client in enumerate(m._client.clients):
            socket = self.sockets[rank]
            socket.connect.assert_called_once_with(endpoint(PEER, rank))
            raw, flags = socket.send.call_args.args
            self.assertEqual(flags, zmq.NOBLOCK)
            (action,) = msgspec.msgpack.decode(raw)["actions"]
            self.assertEqual(action["action_type"], "kv.prefetch")
            self.assertEqual(action["payload"]["block_hashes"], self.hashes)
            self.assertEqual(
                action["payload"]["destination_control_endpoint"], endpoint(LOCAL, rank)
            )
            (sent,) = [hint for kind, _, hint in client.requests if kind == "hint"]
            payload = sent["actions"][0]["payload"]
            self.assertEqual(payload["source_control_endpoint"], endpoint(PEER, rank))
            queried = [
                k for kind, keys, _ in client.requests if kind == "query" for k in keys
            ]
            self.assertEqual(queried, [k for k in self.keys if select(k) == rank])
        for k in self.keys:
            self.assertEqual(m.lookup(k, self.request), LookupResult.HIT)
        self.assertEqual(
            [m.get_load_source(k, self.request) for k in self.keys],
            [CacheHitSource.P2P, CacheHitSource.HOST, CacheHitSource.P2P],
        )
        spec = m.prepare_load(self.keys, self.request)
        self.assertEqual(spec.keys, tuple(self.keys))
        self.assertEqual(
            spec.hint["actions"][0]["payload"]["source_control_endpoint"], PEER
        )
        self.now = 3.0
        self.assertEqual(m.lookup(self.keys[0], self.request), LookupResult.RETRY)
        return m

    def test_wrong_owner_endpoint(self):
        m = self.manager()
        m._client.clients[2].override = observation(1)
        self.assertEqual(m.lookup(self.keys[0], self.request), LookupResult.RETRY)
        with self.assertRaisesRegex(ValueError, "wrong rank"):
            m.on_schedule_end(None)

    def test_prefetch_ready_on_owner_before_lookup(self):
        os.environ.update(D35_FAST="1", D35_READY="1")
        m = self.manager()
        m.on_new_request(self.request)
        q = m._client
        q.request("poll")
        for k in self.keys:
            q.clients[owner(k)].replies[-1].events.append(
                dict(keys=[k], removed=False, tier="LOCAL_G2")
            )
        m._drain()
        for k in self.keys:
            self.assertEqual(m.lookup(k, self.request), LookupResult.HIT)
            self.assertEqual(m.get_load_source(k, self.request), CacheHitSource.HOST)
        self.assertIsNone(m.prepare_load(self.keys, self.request).hint)
        m.on_schedule_end(None)
        for client in q.clients:
            self.assertTrue(all(kind == "poll" for kind, _, _ in client.requests))

    def test_owner_inventory(self):
        os.environ["D35_FAST"] = "1"
        m = self.manager()
        k = self.keys[0]
        for removed in (False, True):
            q = m._client
            q.request("poll")
            q.clients[2].replies[-1].events.append(
                dict(keys=[k], removed=removed, tier="LOCAL_G2")
            )
            m._drain()
            self.assertEqual(k in q.owners, not removed)
            self.assertEqual(k in m._local_ready, not removed)
            self.assertEqual(
                m.lookup(k, ReqContext(str(removed))),
                LookupResult.MISS if removed else LookupResult.HIT,
            )

    def test_nonowner_and_missing_proofs(self):
        q = RankQuorum(self.cfg, max_pending=4)
        replies = [Response(id=1) for _ in range(4)]
        replies[2].statuses.append(["FETCHABLE", "REMOTE_G2"])
        out = merge_single(Response(id=1), replies, bytes([2]))
        self.assertEqual(out.statuses, [["MISS", None]])
        self.assertEqual(out.observations, [None])
        with self.assertRaises(ValueError):
            merge_single(Response(id=1), replies, bytes([1]))
        replies[0].events.append(
            dict(keys=[self.keys[0]], tier="LOCAL_G2", removed=False)
        )
        with self.assertRaisesRegex(ValueError, "inventory"):
            q._merge(replies, bytes([2]))
        self.assertFalse(q.owners)

    def test_compatibility(self):
        command = ["--model", "/model/" + SNAPSHOTS["glm53"]]
        old = compatibility(command, {})
        self.assertEqual(
            old, compatibility(command, {"DIRECT_MLA_SINGLE": "0"}, pool_bytes=8 << 30)
        )
        a = compatibility(command, os.environ, pool_bytes=8 << 30)
        b = compatibility(command, os.environ, pool_bytes=16 << 30)
        self.assertEqual(len({a, b, old}), 3)
        low = dict(os.environ, D35_LOW_OWNER="1", D35_SKIP_STORES="1")
        changed = compatibility(command, low, pool_bytes=8 << 30)
        self.assertNotIn(changed, {a, b, old})
        for flag, value in (
            ("D35_SKIP_STORES", "0"),
            ("DIRECT_MLA_SINGLE", "0"),
            ("D35_ROLE", "decode"),
            ("D35_N196", "fetch"),
            ("D35_MOVES", "move"),
            ("D35_FAMILY", "muse"),
        ):
            with self.subTest(flag=flag), self.assertRaises(ValueError):
                compatibility(command, {**low, flag: value}, pool_bytes=8 << 30)
        with patch.dict(os.environ, low), self.assertRaisesRegex(ValueError, "storage"):
            placement(self.cfg)
        with self.assertRaises(ValueError):
            compatibility(command, os.environ)

    def test_launch_and_isolated_reader_smoke(self):
        os.environ.update(D35_LOW_OWNER="1", D35_SKIP_STORES="1", D35_READERS="1")
        raw = config_for("socket", "digest", 8 << 30)
        service = configure(raw, os.environ)["kv_connector_extra_config"]
        self.cfg.extra_config = service
        self.assertIs(placement(self.cfg), low_owner)
        self.assertEqual(service["guard_pool_bytes"], 8 << 30)
        keys = [key(3, h) for h in (0, 1, 2, 3, (1 << 64) - 1)]
        self.assertEqual([low_owner(k) for k in keys], [0, 1, 2, 3, 3])
        batches = list(stripes(dict.fromkeys(keys, 0), 1, low_owner))
        self.assertEqual(list(map(list, batches)), [keys[:4], keys[4:]])
        with self.assertRaises(ValueError):
            low_owner(keys[0][:-1] + b"\x01")
        # A synthetic smoke has no peer endpoint or scheduler store budget.
        del os.environ["D35_SKIP_STORES"]
        os.environ["DIRECT_SMOKE"] = "1"
        self.cfg.extra_config = raw["kv_connector_extra_config"]
        self.assertIs(placement(self.cfg), low_owner)
        self.cfg.extra_config["direct_mla_single"] = False
        with self.assertRaisesRegex(ValueError, "geometry"):
            placement(self.cfg)


if __name__ == "__main__":
    unittest.main()
