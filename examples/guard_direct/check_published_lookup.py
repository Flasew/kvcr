# SPDX-License-Identifier: Apache-2.0
"""Check the TP4 publication shortcut against the real request and rank state."""

import os
import unittest
from unittest.mock import patch

import check_aggregate
from check_single_peer import PEER, key

# isort: split
from gd35.manager import CacheHitSource, LookupResult
from vllm.v1.kv_offload.base import ReqContext, StoreTrigger


class ProbeTests(check_aggregate.ProbeFixture):
    def manager(self):
        os.environ.update(D35_PUBLISHED_LOOKUP="1")
        self.cfg.worker_kv_bytes_per_block = 3452528
        return super().manager()

    def test_recent_and_expired_publications(self):
        m = self.m
        self.assertFalse(m._fast_local.enabled)
        self.assertTrue(m._fast_local.active)
        m.on_new_request(self.ctx)
        self.assertIsNone(m._requests["R"].early)
        self.assertFalse(m._client.pending)
        self.assertEqual(m.lookup(self.key, self.ctx), LookupResult.HIT)
        self.assertEqual(m.get_load_source(self.key, self.ctx), CacheHitSource.HOST)
        self.now += 5
        self.assertEqual(m.lookup(self.key, self.ctx), LookupResult.RETRY)

    def test_probe_expired_keys_only(self):
        self.now += 5
        fresh = bytes([1]) * 8 + bytes(4)
        self.event(self.m, key=fresh, ranks=(1,))
        self.ctx.set_offload_key_position(fresh, 128)
        self.m.on_new_request(self.ctx)
        self.assertEqual(self.m._requests["R"].early.positions, {self.key: 64})
        self.reply()
        for k in (self.key, fresh):
            self.assertEqual(self.m.lookup(k, self.ctx), LookupResult.HIT)

    def test_revoke_then_resume_ordinary_probe(self):
        m = self.m
        self.assertEqual(m.lookup(self.key, ReqContext("old")), LookupResult.HIT)
        self.event(m, self.key, ranks=(0,), removed=True)
        self.assertNotIn(self.key, m._requests["old"].statuses)
        self.assertFalse(m._fast_local.active)
        self.event(m, self.key, ranks=(0,))
        m.on_new_request(self.ctx)
        self.assertIsNotNone(m._requests["R"].early)
        self.reply()
        m._drain()
        self.assertEqual(m.lookup(self.key, self.ctx), LookupResult.HIT)


class HintTests(check_aggregate.LocalFixture):
    def setUp(self):
        super().setUp()
        os.environ.update(D35_PUBLISHED_LOOKUP="1", D35_PROBE="1", D35_FAST="0")
        self.enterContext(patch("gd35.early_local.version", return_value="0.35.0"))
        self.cfg.extra_config.update(direct_mla_single=True, guard_pool_bytes=8 << 30)
        self.cfg.worker_kv_bytes_per_block = 3452528
        self.hint = {
            "actions": [
                {
                    "action_type": "kv.fetch",
                    "payload": {"block_hashes": [3], "source_control_endpoint": PEER},
                }
            ]
        }
        self.ctx = ReqContext("R", kv_hints=self.hint)
        self.first, self.tail = key(2, 3), key(0, 7)
        self.ctx.set_offload_key_position(self.first, 64)
        self.ctx.set_offload_key_position(self.tail, 128)

    def test_publication_keeps_transmitted_and_demand_hint(self):
        m = self.manager()
        m.on_new_request(self.ctx)
        self.event(m, self.first, ranks=(2,))
        self.assertEqual(m.lookup(self.first, self.ctx), LookupResult.HIT)
        self.assertEqual(m.lookup(self.tail, self.ctx), LookupResult.MISS)
        self.assertEqual(m.prepare_load([self.first], self.ctx).hint, self.hint)
        self.assertFalse(m._requests["R"].queued)
        m.on_schedule_end(None)
        self.assertTrue(m._requests["R"].ready_sent)
        m._sender.on_hint.assert_called_once_with("R", self.hint)
        self.assertEqual(m.prepare_load([self.first], self.ctx).hint, self.hint)

    def test_query_missing_owner_and_previously_offered_tail(self):
        m = self.manager()
        m.on_new_request(self.ctx)
        m.prepare_store(
            [self.tail], ReqContext("other"), trigger=StoreTrigger.ON_COMPUTE
        )
        for k in (self.first, self.tail):
            self.assertEqual(m.lookup(k, self.ctx), LookupResult.RETRY)
        self.assertRaises(ValueError, m.prepare_load, [self.first], self.ctx)

    def test_partial_mask_or_old_publication_needs_query(self):
        m = self.manager()
        self.event(m, self.first, ranks=(2,))
        m._client.owners[self.first] = 7
        self.assertEqual(m.lookup(self.first, self.ctx), LookupResult.RETRY)
        m._client.owners[self.first] = 15
        self.now += 5
        self.assertEqual(m.lookup(self.first, ReqContext("other")), LookupResult.RETRY)

    def test_per_owner_capacity_and_duplicate_publication(self):
        self.cfg.worker_kv_bytes_per_block = 4 << 30
        m = self.manager()
        for _ in range(2):
            self.event(m, self.first, ranks=(2,))
        self.assertEqual(m.lookup(self.first, self.ctx), LookupResult.HIT)
        self.event(m, self.tail, ranks=(0,))
        self.assertTrue(m._fast_local.active)
        self.event(m, key(2, 9), ranks=(2,))
        self.assertFalse(m._fast_local.active)
        self.assertEqual(m.lookup(self.first, self.ctx), LookupResult.RETRY)

    def test_unsupported_profile(self):
        for opt in ({"D35_FAST": "1"}, {"D35_PROBE": "0"}, {"D35_READY": "1"}):
            with patch.dict(os.environ, opt):
                self.assertRaises(ValueError, self.manager)
        self.cfg.extra_config["direct_mla_single"] = False
        self.assertRaises(ValueError, self.manager)


if __name__ == "__main__":
    unittest.main()
