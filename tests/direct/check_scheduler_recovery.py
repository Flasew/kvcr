# SPDX-License-Identifier: Apache-2.0
"""A recovering scheduler waits for all shards and still confirms hits."""

import os
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

from check_lookup import DirectGuardManager, L, Mailbox, ReqContext
from guard_direct.placement import owner


class SchedulerRecovery(unittest.TestCase):
    def test_recovery(self):
        conf = NS(
            extra_config=dict(
                metadata_inventory_gate=True,
                direct_skip_ready=True,
                direct_mla_single=True,
                direct_persistent=True,
            ),
            parallel=NS(world_size=4),
            groups=[NS(group_id=0)],
            enable_kv_cache_events=True,
        )
        with (
            patch("guard_direct.metadata.MetadataClient", Mailbox),
            patch.dict(os.environ, DIRECT_DRAIN_BEFORE_LOOKUP="1"),
        ):
            m = DirectGuardManager(conf)
        self.addCleanup(m.shutdown)
        ranks = m._client.clients
        ctx = ReqContext("replacement")
        m.on_new_request(ctx)
        key = b"\x00" + (3).to_bytes(8, "big") + bytes(4)
        missing = bytes(13)
        self.assertEqual(owner(key, 4), 3)
        self.assertEqual(m.lookup(key, ctx), L.RETRY)
        m.on_schedule_end(None)
        for rank in ranks[:3]:
            rank.deliver()
        self.assertEqual(m.lookup(key, ctx), L.RETRY)
        self.assertFalse(m._local_ready)
        ranks[3].pending[0].events.append(
            dict(keys=[key], removed=False, tier="LOCAL_G2", recovered=True)
        )
        ranks[3].deliver()
        m.on_schedule_end(None)
        self.assertEqual(m._local_ready, {key})
        self.assertFalse(m.take_events())
        self.assertEqual(m.lookup(missing, ctx), L.MISS)
        self.assertEqual(m.lookup(key, ctx), L.RETRY)
        m.on_schedule_end(None)
        for rank in ranks:
            rank.deliver()
        self.assertEqual(m.lookup(key, ctx), L.HIT)
