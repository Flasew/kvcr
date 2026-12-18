# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Direct Guard differential tests against the pinned vLLM 0.35 source."""

import io
import os
import random
import unittest
from collections import Counter
from contextlib import contextmanager, redirect_stdout
from types import SimpleNamespace as NS
from unittest.mock import patch

from check_single_fence import Base, KVCRDirectGuardConnector, upstream
from gd35.manager import DirectGuardManager, _RequestState
from vllm.v1.metrics.cache_hit_source import CacheHitSource

METHOD = "get_external_cache_hit_sources"
Scheduler = upstream("offloading/scheduler.py", "OffloadingConnectorScheduler", METHOD)
getattr(Scheduler, METHOD).__globals__.update(
    CacheHitSource=CacheHitSource, Counter=Counter
)
native = getattr(
    upstream("offloading_connector.py", "OffloadingConnector", METHOD), METHOD
)
HOST = CacheHitSource.HOST
UNKNOWN = CacheHitSource.EXTERNAL_UNSPECIFIED
LOCAL = ("HIT", "LOCAL_G2")
REMOTE = ("FETCHABLE", "REMOTE_G2")
DISK = ("HIT", "G3")


def scheduler():
    s = Scheduler()
    s.manager = object.__new__(DirectGuardManager)
    s.manager._requests = {}
    s._req_status = {}
    group = NS(sliding_window_size_in_chunks=None, tokens_per_chunk=64)
    s.config = NS(kv_group_configs=(group,), blocks_per_chunk=1)
    return s


def request(s, rid, ranges, statuses, start=64):
    ctx = NS(req_id=rid, kv_hints=None)
    s._req_status[rid] = NS(
        req_context=ctx,
        num_locally_computed_tokens=start,
        load_key_ranges=ranges,
    )
    state = _RequestState(
        statuses=dict(statuses),
        known=set(statuses),
        fast_granted=set(statuses),
        observations_expire_at=10.0,
    )
    s.manager._requests[rid] = state
    return NS(request_id=rid), state, ctx


@contextmanager
def bridge(s, *, enabled=True, version="0.35.0", role="agg"):
    def init(self, config, role, kv_config):
        self.connector_scheduler = s
        self._kv_transfer_config = NS(
            kv_connector_extra_config={
                "direct_mla_single": True,
                "d35_family": "glm53",
            }
        )
        self._vllm_config = NS(
            speculative_config=None, cache_config=NS(cache_dtype="fp8_ds_mla")
        )

    env = dict(
        D35_HOST_HITS=str(int(enabled)),
        D35_ROLE=role,
        D35_IDLE_STORE="0",
    )
    with (
        patch.dict(os.environ, env),
        patch("importlib.metadata.version", return_value=version),
        patch.object(Base, "__init__", init),
        patch.object(Base, "shutdown", lambda self: None, create=True),
        patch.object(Base, METHOD, native, create=True),
    ):
        with redirect_stdout(io.StringIO()):
            c = KVCRDirectGuardConnector(None, None, None)
        yield c


class HitSources(unittest.TestCase):
    def setUp(self):
        self.s = scheduler()
        self.c = self.enterContext(bridge(self.s))
        self.assertTrue(self.c._host_hits)
        self.ranges = [(64, 128, b"a"), (128, 192, b"b"), (192, 230, b"c")]
        self.statuses = dict.fromkeys((b"a", b"b", b"c"), LOCAL)

    def compare(self, *, n=166, clocks=(1.0,), alter=None, linear=True):
        def run(fn):
            req, st, ctx = request(self.s, "r", self.ranges, self.statuses)
            if alter:
                alter(st, ctx)
            calls = []

            def now():
                t = clocks[min(len(calls), len(clocks) - 1)]
                calls.append(t)
                return t

            self.s.manager._clock = now
            sources = fn(self.c, req, n)
            self.assertEqual(sum(sources.values()), n)
            return (
                sources,
                calls,
                st.statuses,
                st.known,
                st.fast_granted,
                st.observations_expire_at,
            )

        ref = run(native)
        counts = self.c._linear_calls, self.c._linear_tokens
        got = run(KVCRDirectGuardConnector.get_external_cache_hit_sources)
        self.assertEqual(got, ref)
        self.assertEqual(self.c._linear_calls - counts[0], int(linear))
        self.assertEqual(self.c._linear_tokens - counts[1], n if linear else 0)
        return got[0]

    def test_local_and_shutdown_counters(self):
        self.assertEqual(self.compare(), {HOST: 166})
        self.compare(n=0, linear=False)
        self.compare(n=128, linear=False)
        out = io.StringIO()
        with redirect_stdout(out):
            self.c.shutdown()
        self.assertEqual(out.getvalue(), "DIRECT_HOST_HITS counts 2 1 166\n")

    def test_ttl_before_at_and_after_deadline(self):
        self.assertEqual(self.compare(clocks=(9.999,)), {HOST: 166})
        for at in (10.0, 10.001):
            self.assertEqual(self.compare(clocks=(at,)), {UNKNOWN: 166})
            got = self.compare(clocks=(9.999, at))
            self.assertEqual(got, {HOST: 64, UNKNOWN: 102})

    def test_mixed_sources_and_missing(self):
        self.statuses[b"b"] = DISK
        self.statuses.pop(b"c")
        self.assertEqual(
            self.compare(), {HOST: 64, CacheHitSource.DISK: 64, UNKNOWN: 38}
        )

    def test_hints_and_failure_delegate(self):
        self.statuses[b"b"] = REMOTE
        for alter in (
            lambda s, ctx: setattr(ctx, "kv_hints", {}),
            lambda s, ctx: setattr(s, "hint", {}),
            lambda s, ctx: setattr(s, "hint_pending", True),
        ):
            self.assertEqual(
                self.compare(alter=alter, linear=False),
                {HOST: 102, CacheHitSource.P2P: 64},
            )

        def deny(s, ctx):
            s.hint_scope = NS(allows=lambda key: False)

        self.assertEqual(
            self.compare(alter=deny, linear=False), {HOST: 102, UNKNOWN: 64}
        )
        for alter in (
            lambda s, ctx: setattr(s, "load_failed", True),
            lambda s, ctx: self.s.manager._requests.clear(),
        ):
            self.assertEqual(self.compare(alter=alter, linear=False), {UNKNOWN: 166})

    def test_invalid_intervals_delegate_before_any_lookup(self):
        self.statuses[b"b"] = DISK
        for middle in [(128, 128), (130, 192), (120, 192), (125, 110), (128, 250)]:
            self.ranges[1] = (*middle, b"b")
            self.compare(clocks=(9, 10), linear=False)
        self.ranges = []
        self.compare(linear=False)

    def test_disabled_or_unsupported(self):
        for enabled, version in [(False, "0.35.0"), (True, "0.34.0")]:
            with bridge(self.s, enabled=enabled, version=version) as self.c:
                self.assertFalse(self.c._host_hits)
                self.c._linear_calls = self.c._linear_tokens = 0
                self.compare(linear=False)
        self.s.config.blocks_per_chunk = 2
        with bridge(self.s) as c:
            self.assertFalse(c._host_hits)
        with bridge(None) as worker:
            self.assertFalse(worker._host_hits)
        with (
            self.assertRaisesRegex(ValueError, "D35_HOST_HITS"),
            bridge(self.s, role="decode"),
        ):
            pass

    def test_random_ranges_and_time(self):
        rng = random.Random(73319)
        for _ in range(1000):
            count = rng.randint(1, 16)
            self.ranges = [
                (64 * (i + 1), 64 * (i + 2), bytes([i])) for i in range(count)
            ]
            self.statuses = {
                key: rng.choice([LOCAL, DISK, REMOTE, ("MISS", None)])
                for _, _, key in self.ranges
            }
            if rng.choice([True, False]):
                rng.shuffle(self.ranges)
            linear = self.ranges == sorted(self.ranges)
            clocks = [9.99] * rng.randint(0, count) + [10.0]
            self.compare(n=count * 64, clocks=clocks, linear=linear)


if __name__ == "__main__":
    unittest.main()
