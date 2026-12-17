# SPDX-License-Identifier: Apache-2.0
"""Drive the pinned scheduler state through early TP4 metadata with fake sockets."""

import os
import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import check_transport_stub as stub
from check_aggregate import LocalFixture
from check_single_peer import PEER, Rank, key, observation

# isort: split
from gd35.early_local import SCHEDULER
from gd35.manager import CacheHitSource, LookupResult
from vllm.v1.kv_offload.base import ReqContext


def scheduler_state():
    name = stub.v1 + ".offloading.state"
    modules = {
        stub.v1.removesuffix(".v1") + ".utils": NS(
            get_max_offload_tokens=lambda _: None
        ),
        stub.v1 + ".offloading.events": NS(
            OffloadingEventGroupSpec=object, get_offloading_event_group_spec=None
        ),
        "vllm.v1.core.kv_cache_utils": NS(is_mamba_prefix_caching_group=None),
        "vllm.v1.core.single_type_kv_cache_manager": NS(
            SingleTypeKVCacheManager=object, SlidingWindowManager=object
        ),
        "vllm.v1.kv_cache_interface": NS(KVCacheConfig=object, ManagerConfig=object),
        "vllm.v1.request": NS(Request=object),
    }
    with patch.dict(sys.modules, modules):
        stub.real_module(name)
        return sys.modules[name].RequestOffloadState


class AheadTests(LocalFixture):
    def setUp(self):
        super().setUp()
        os.environ.update(D35_FAST="0", D35_PROBE="1", D35_QUERY_AHEAD="1")
        self.cfg.extra_config.update(direct_mla_single=True, guard_pool_bytes=8 << 30)
        self.enterContext(patch("gd35.early_local.version", return_value="0.35.0"))
        self.enterContext(patch("gd35.tp.MetadataClient", Rank))
        self.hint = dict(
            actions=[
                dict(
                    action_type="kv.fetch",
                    payload=dict(block_hashes=[3], source_control_endpoint=PEER),
                )
            ]
        )
        self.ctx = ctx = type(
            "_VllmReqContext", (ReqContext,), {"__module__": SCHEDULER}
        )("R", kv_hints=self.hint)
        self.remote, self.local, self.suffix = key(2, 3), key(0, 7), key(1, 19)
        self.keys = [self.remote, self.local, self.suffix]
        self.req = req = NS(
            request_id="R",
            num_tokens=192,
            num_prompt_tokens=192,
            block_hashes=[k[:-4] for k in self.keys],
            skip_reading_external_kv=False,
            resumable=False,
            num_computed_tokens=0,
            kv_hints=self.hint,
            kv_transfer_params=None,
        )
        group = NS(
            group_idx=0,
            tokens_per_block=64,
            tokens_per_chunk=64,
            hashes_per_chunk=1,
            sliding_window_size_in_chunks=None,
        )
        cfg = NS(tokens_per_hash=64, kv_group_configs=[group])
        self.status = scheduler_state()(cfg, req, ctx, None)
        ctx._scheduler = NS(
            _req_status={"R": self.status},
            access_mode=NS(can_read=True),
            _offloading_enabled=True,
            config=cfg,
        )

    def start(self):
        m = self.ctx._scheduler.manager = self.manager()
        m.on_new_request(self.ctx)
        return m

    def test_first_walk_with_confirmed_remote_and_local_prefix(self):
        m = self.start()
        m._client.clients[1].replies[-1].statuses = [["MISS", None]]
        self.status.update_offload_keys()  # normal demand invocation
        self.assertEqual(self.status.group_states[0].offload_keys, self.keys)
        self.assertEqual(
            [m.lookup(k, self.ctx) for k in self.keys],
            [LookupResult.HIT, LookupResult.HIT, LookupResult.MISS],
        )
        self.assertEqual(m.get_load_source(self.remote, self.ctx), CacheHitSource.P2P)
        self.assertEqual(m.get_load_source(self.local, self.ctx), CacheHitSource.HOST)
        self.assertEqual(m.prepare_load(self.keys[:2], self.ctx).hint, self.hint)
        m.on_schedule_end(None)
        m._sender.on_hint.assert_called_once_with("R", self.hint)
        for rank, c in enumerate(m._client.clients):
            self.assertEqual(
                [kind for kind, _, _ in c.requests],
                ["hint", "query" if rank < 3 else "poll", "poll"],
            )
        self.now = 3.0
        self.assertEqual(m.lookup(self.remote, self.ctx), LookupResult.RETRY)

    def test_missing_proof_retries_no_expanded_scope(self):
        m = self.start()
        m._client.clients[2].replies[-1].observations = []
        for k in [self.remote, self.suffix]:
            self.assertEqual(m.lookup(k, self.ctx), LookupResult.RETRY)
        self.assertRaises(ValueError, m.prepare_load, [self.suffix], self.ctx)
        self.assertFalse(m._requests["R"].misses)
        m.on_schedule_end(None)
        self.assertEqual(m.lookup(self.remote, self.ctx), LookupResult.HIT)
        self.assertEqual(m.lookup(self.suffix, self.ctx), LookupResult.MISS)

    def test_pending_query_and_late_publication(self):
        m = self.start()
        m._client.clients[2].replies[-1].statuses = [["FETCHING", "REMOTE_G2"]]
        m._client.clients[1].replies[-1].statuses = [["MISS", None]]
        self.assertEqual(m.lookup(self.remote, self.ctx), LookupResult.RETRY)
        self.assertEqual(m.lookup(self.suffix, self.ctx), LookupResult.MISS)
        m._client.request("poll")
        m._client.clients[1].replies[-1].events = [
            dict(tier="LOCAL_G2", removed=False, keys=[self.suffix])
        ]
        m._drain()
        self.assertEqual(m.lookup(self.suffix, self.ctx), LookupResult.RETRY)

    def test_source_endpoint_checked(self):
        m = self.start()
        m._client.clients[2].replies[-1].observations = [observation(1)]
        with self.assertRaisesRegex(ValueError, "wrong rank"):
            m.lookup(self.remote, self.ctx)

    def test_publication_withdrawn_in_same_reply(self):
        m = self.start()
        m._client.clients[0].replies[-1].events = [
            dict(tier="LOCAL_G2", removed=True, keys=[self.local])
        ]
        self.assertEqual(m.lookup(self.local, self.ctx), LookupResult.RETRY)

    def test_finished_generation_cannot_satisfy_reused_id(self):
        m = self.start()
        m.on_request_finished(self.ctx)
        m.on_new_request(self.ctx)
        self.assertEqual(m.lookup(self.remote, self.ctx), LookupResult.RETRY)
        self.assertFalse(m._queries)

    def test_one_recheck_before_demand(self):
        m = self.start()
        c = m._client.clients[2]
        c.replies[-1].statuses = [["FETCHING", "REMOTE_G2"]]
        m.on_schedule_end(None)
        self.assertEqual(m.lookup(self.remote, self.ctx), LookupResult.HIT)
        self.assertEqual(
            [kind for kind, _, _ in c.requests], ["hint", "query", "query", "poll"]
        )

    def test_unresolved_recheck_stops_until_demand(self):
        m = self.start()
        c = m._client.clients[2]
        drain = c.drain

        def still_pending():
            for reply in c.replies:
                if reply.statuses:
                    reply.statuses = [["FETCHING", "REMOTE_G2"]]
            return drain()

        with patch.object(c, "drain", still_pending):
            m.on_schedule_end(None)
            m.on_schedule_end(None)
        self.assertFalse(m._queries)
        self.assertFalse(m._requests["R"].queued)
        self.assertEqual(m.lookup(self.remote, self.ctx), LookupResult.RETRY)

    def test_failure_before_query_drain(self):
        m = self.start()
        m.mark_load_failure("R")
        self.assertEqual(m.lookup(self.remote, self.ctx), LookupResult.MISS)
        self.assertFalse(m._requests["R"].statuses)
        self.assertFalse(m._requests["R"].known)

    def test_withdrawal_before_query_response(self):
        m = self.start()
        m._client.clients[0].replies[0].events = [
            dict(tier="LOCAL_G2", removed=True, keys=[self.local])
        ]
        for k in self.keys:
            self.assertEqual(m.lookup(k, self.ctx), LookupResult.RETRY)

    def test_changed_position_cannot_authorize_load(self):
        m = self.start()
        self.ctx.set_offload_key_position(self.remote, 128)
        self.assertEqual(m.lookup(self.remote, self.ctx), LookupResult.MISS)
        self.assertRaises(ValueError, m.prepare_load, [self.remote], self.ctx)

    def test_pressure_falls_back_before_prefilling_keys(self):
        with patch("gd35.query_ahead.MAX_PENDING", 0):
            m = self.start()
        self.assertFalse(m._queries)
        self.assertFalse(self.status.group_states[0].offload_keys)
        self.status.update_offload_keys()
        self.assertEqual(m.lookup(self.remote, self.ctx), LookupResult.RETRY)
        m.on_schedule_end(None)
        self.assertEqual(m.lookup(self.remote, self.ctx), LookupResult.HIT)

    def test_default_off(self):
        os.environ.pop("D35_QUERY_AHEAD")
        m = self.start()
        self.assertFalse(m._queries)
        self.assertFalse(m._client.pending)
        self.assertFalse(self.status.group_states[0].offload_keys)


if __name__ == "__main__":
    unittest.main()
