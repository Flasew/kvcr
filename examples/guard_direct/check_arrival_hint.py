# SPDX-License-Identifier: Apache-2.0
"""Exercise opt-in arrival metadata with vLLM's real CPU offload state."""

import os
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

from check_aggregate import LocalFixture
from check_query_ahead import scheduler_state
from check_single_peer import PEER, Rank, key, observation

# isort: split
from gd35.early_local import SCHEDULER
from gd35.manager import CacheHitSource, LookupResult
from vllm.v1.kv_offload.base import ReqContext


class ArrivalTests(LocalFixture):
    def setUp(self):
        super().setUp()
        os.environ.update(
            D35_FAST="0", D35_PROBE="1", D35_PUBLISHED_LOOKUP="1", D35_ARRIVAL_HINT="1"
        )
        self.cfg.extra_config.update(direct_mla_single=True, guard_pool_bytes=8 << 30)
        self.cfg.worker_kv_bytes_per_block = 3452528
        self.enterContext(patch("gd35.early_local.version", return_value="0.35.0"))
        self.enterContext(patch("gd35.tp.MetadataClient", Rank))
        self.payload = dict(block_hashes=[3], source_control_endpoint=PEER)
        self.hint = dict(actions=[dict(action_type="kv.fetch", payload=self.payload)])
        self.ctx = ctx = type(
            "_VllmReqContext", (ReqContext,), {"__module__": SCHEDULER}
        )("R", kv_hints=self.hint)
        self.remote, self.local, self.tail = key(2, 3), key(0, 7), key(1, 19)
        self.req = req = NS(
            request_id="R",
            num_tokens=192,
            num_prompt_tokens=192,
            block_hashes=[k[:-4] for k in (self.remote, self.local, self.tail)],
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

    def start(self, *, publish=False, age=0.0):
        self.m = self.ctx._scheduler.manager = self.manager()
        if publish:
            q = self.m._client
            q.request("poll")
            q.clients[0].replies[0].events = [self.event_for(self.local)]
            self.m._drain()
            self.now += age
        self.m.on_new_request(self.ctx)
        self.c = self.m._client.clients[2]
        return self.m

    @staticmethod
    def event_for(k, removed=False):
        return dict(tier="LOCAL_G2", keys=[k], removed=removed)

    def test_only_unresolved_advertised_keys_and_one_original_envelope(self):
        self.payload["block_hashes"] = [3, 7]
        m = self.start(publish=True)
        self.status.update_offload_keys()
        self.assertEqual(
            [m.lookup(k, self.ctx) for k in (self.remote, self.local, self.tail)],
            [LookupResult.HIT, LookupResult.HIT, LookupResult.MISS],
        )
        self.assertEqual(m.get_load_source(self.remote, self.ctx), CacheHitSource.P2P)
        self.assertEqual(m.get_load_source(self.local, self.ctx), CacheHitSource.HOST)
        self.assertEqual(
            m.prepare_load([self.remote, self.local], self.ctx).hint, self.hint
        )
        m.on_schedule_end(None)
        m._sender.on_hint.assert_called_once_with("R", self.hint)
        for rank, client in enumerate(m._client.clients):
            queries = [keys for kind, keys, _ in client.requests if kind == "query"]
            self.assertEqual(queries, [(self.remote,)] if rank == 2 else [])
            hints = [hint for kind, _, hint in client.requests if kind == "hint"]
            self.assertEqual(len(hints), 1)
            self.assertEqual(hints[0]["actions"][0]["payload"]["block_hashes"], [3, 7])
        self.now = 3.0
        self.assertEqual(m.lookup(self.remote, self.ctx), LookupResult.RETRY)

    def test_remote_unconfirmed_then_demand(self):
        m = self.start()
        self.c.replies[-1].observations = []
        self.assertEqual(m.lookup(self.remote, self.ctx), LookupResult.RETRY)
        self.assertFalse(m._requests["R"].misses)
        self.assertEqual(m.lookup(self.tail, self.ctx), LookupResult.MISS)
        self.assertRaises(ValueError, m.prepare_load, [self.tail], self.ctx)
        m.on_schedule_end(None)
        self.assertEqual(m.lookup(self.remote, self.ctx), LookupResult.HIT)
        self.assertEqual(
            [k for k, _, _ in self.c.requests], ["hint", "query", "query", "poll"]
        )

    def test_speculation_never_renews_shared_publication(self):
        self.payload["block_hashes"] = [7]
        m = self.start(publish=True, age=5)
        deadline = m._fast_local.until[self.local]
        self.assertEqual(self.now, deadline)
        self.assertEqual(m.lookup(self.local, self.ctx), LookupResult.HIT)
        self.assertEqual(m._fast_local.until[self.local], deadline)
        self.assertEqual(m.lookup(self.local, ReqContext("other")), LookupResult.RETRY)

    def test_wrong_endpoint_fails_closed(self):
        m = self.start()
        self.c.replies[-1].observations = [observation(1)]
        with self.assertRaisesRegex(ValueError, "wrong rank"):
            m.lookup(self.remote, self.ctx)

    def test_expired_remote_proof_cannot_book(self):
        m = self.start()
        self.now = 3.1
        self.assertEqual(m.lookup(self.remote, self.ctx), LookupResult.RETRY)

    def test_one_cold_recheck_and_no_negative_left_over(self):
        m = self.start()
        for i in (1, 2):
            self.c.replies[-1].statuses = [["FETCHING", "REMOTE_G2"]]
            m._drain()
            self.assertEqual(len(m._queries), 2 - i)
        self.assertFalse(m._requests["R"].known)
        self.assertEqual(m.lookup(self.remote, self.ctx), LookupResult.RETRY)
        self.assertEqual([k for k, _, _ in self.c.requests], ["hint", "query", "query"])

    def test_publication_racing_fetching_wins_without_second_probe(self):
        m = self.start()
        self.c.replies[-1].statuses = [["FETCHING", "LOCAL_G2"]]
        self.c.replies[-1].events = [self.event_for(self.remote)]
        self.assertEqual(m.lookup(self.remote, self.ctx), LookupResult.HIT)
        self.assertEqual(m.get_load_source(self.remote, self.ctx), CacheHitSource.HOST)
        self.assertFalse(m._queries)
        self.assertEqual([k for k, _, _ in self.c.requests], ["hint", "query"])

    def test_withdrawal_before_reply_invalidates_observation(self):
        m = self.start()
        self.c.replies[0].events = [self.event_for(self.remote, removed=True)]
        self.assertEqual(m.lookup(self.remote, self.ctx), LookupResult.RETRY)
        self.assertFalse(m._fast_local.active)

    def test_original_positions_cannot_be_reassigned(self):
        m = self.start()
        self.ctx.set_offload_key_position(self.remote, 128)
        self.assertNotEqual(m.lookup(self.remote, self.ctx), LookupResult.HIT)
        self.assertRaises(ValueError, m.prepare_load, [self.remote], self.ctx)

    def test_failed_load_quarantines_late_recheck(self):
        m = self.start()
        self.c.replies[-1].statuses = [["FETCHING", "REMOTE_G2"]]
        m._drain()
        m.mark_load_failure("R")
        self.assertEqual(m.lookup(self.remote, self.ctx), LookupResult.MISS)
        self.assertFalse(m._requests["R"].known)

    def test_finished_generation_cannot_satisfy_reused_id(self):
        m = self.start()
        self.c.replies[-1].statuses = [["FETCHING", "REMOTE_G2"]]
        m._drain()
        old = m._requests["R"]
        m.on_request_finished(self.ctx)
        m.on_new_request(self.ctx)
        self.assertEqual(m.lookup(self.remote, self.ctx), LookupResult.RETRY)
        self.assertFalse(old.known)
        self.assertFalse(m._queries)
        m.on_schedule_end(None)
        self.assertEqual(
            [k for k, _, _ in self.c.requests][-4:], ["finish", "hint", "query", "poll"]
        )

    def test_ambiguous_short_hash_falls_back(self):
        self.req.block_hashes[-1] = key(1, 3)[:-4]
        self.assertFalse(self.start()._queries)

    def test_unmatched_hash_falls_back(self):
        self.payload["block_hashes"] = [3, 77]
        self.assertFalse(self.start()._queries)

    def test_window_pressure_leaves_ordinary_path(self):
        with patch("gd35.query_ahead.MAX_PENDING", 0):
            m = self.start()
        self.assertFalse(self.status.group_states[0].offload_keys)
        self.assertFalse(m._queries)
        self.status.update_offload_keys()
        self.assertEqual(m.lookup(self.remote, self.ctx), LookupResult.RETRY)
        m.on_schedule_end(None)
        self.assertEqual(m.lookup(self.remote, self.ctx), LookupResult.HIT)

    def test_flag_is_opt_in_and_requires_published(self):
        for opt in ({"D35_QUERY_AHEAD": "1"}, {"D35_PUBLISHED_LOOKUP": "0"}):
            with patch.dict(os.environ, opt):
                self.assertRaises(ValueError, self.manager)
        os.environ.pop("D35_ARRIVAL_HINT")
        self.assertFalse(self.start()._queries)
        self.assertFalse(self.status.group_states[0].offload_keys)


if __name__ == "__main__":
    unittest.main()
