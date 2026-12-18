# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Policy decisions with a stand-in for the vLLM scheduling pass."""

import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch


class Base:
    def _handle_blocked_waiting_request(self, request):
        return True

    def __init__(self, **kwargs):
        pass

    def schedule(self, throttle_prefills=False):
        return throttle_prefills, self.prefill_capacity_bound

    def _needs_no_more_steps(self, req):
        return req.done


class AsyncBase(Base):
    pass


with patch.dict(
    sys.modules,
    {
        "vllm.v1.core.sched.scheduler": NS(
            Scheduler=Base,
            PauseState=NS(UNPAUSED="run"),
            RequestStatus=NS(WAITING_FOR_REMOTE_KVS="pending", WAITING="waiting"),
        ),
        "vllm.v1.core.sched.async_scheduler": NS(AsyncScheduler=AsyncBase),
    },
):
    from gd35 import join as join35


class JoinTest(unittest.TestCase):
    def setUp(self):
        s = self.s = join35._AsyncJoin()
        s.prefill_capacity_bound = True
        s._pause_state = "run"
        s.current_step, s.max_num_scheduled_tokens = 10, 64
        s.failed_recving_kv_req_ids = set()
        s.ec_connector = s.pp_microbatch_cap = None
        s.scheduler_config = NS(max_num_batched_tokens=64)
        s.vllm_config = NS(speculative_config=None)
        s.running = [
            NS(
                done=False,
                is_prefill_chunk=False,
                num_tokens_with_spec=15,
                num_output_placeholders=0,
                num_computed_tokens=14,
                next_decode_eligible_step=11,
            )
        ]
        s.kv_holding_waiting = [
            NS(
                request_id=i,
                status="pending",
                num_preemptions=0,
                num_tokens=14000,
                num_computed_tokens=13568,
            )
            for i in range(2)
        ]
        s.deferred_loads, s._aborted_kv_loads = {}, set()
        s.finished_recving_kv_req_ids = {0}
        s.waiting = []

    @patch.dict("os.environ", D35_JOIN_WINDOW="2")
    def test_window(self):
        s = self.s
        self.assertFalse(s.schedule()[0])
        s.running *= 5
        self.assertEqual(s.schedule(), (True, False))
        s.finished_recving_kv_req_ids.clear()
        s.kv_holding_waiting[0].status = "waiting"
        self.assertTrue(s.schedule()[0])
        self.assertEqual(s.schedule(), (False, True))
        s.kv_holding_waiting[0].status = "pending"
        self.assertFalse(s.schedule()[0])
        s.waiting = [object()]
        self.assertTrue(s.schedule()[0])
        s.running.pop()
        self.assertFalse(s.schedule()[0])
        self.assertEqual(s._held_steps, 0)

    def test_window_checks(self):
        s = self.s
        s.running *= 5
        with self.assertRaises(ValueError):
            s._window(5)
        self.assertTrue(s._window(1))
        s.failed_recving_kv_req_ids.add(0)
        self.assertFalse(s._window(1))
        s.failed_recving_kv_req_ids.clear()
        s.running[0].is_prefill_chunk = True
        self.assertFalse(s._window(1))

    @patch.dict("os.environ", D35_JOIN_WINDOW="3", D35_PARTNER="1")
    def test_partner_release(self):
        s = self.s
        s.running *= 5
        self.assertTrue(s.schedule()[0])
        s.finished_recving_kv_req_ids.add(1)
        self.assertFalse(s.schedule()[0])
        s.finished_recving_kv_req_ids.remove(1)
        self.assertEqual([s.schedule()[0] for _ in range(4)], [True, True, True, False])
        s.kv_holding_waiting[1].num_computed_tokens = 0
        self.assertFalse(s.schedule()[0])

    @patch.dict("os.environ", D35_JOIN_WINDOW="3", D35_PARTNER="1")
    def test_partner_ordinary(self):
        s = self.s
        s.running *= 5
        s.kv_holding_waiting.pop()
        head = NS(status="waiting", num_preemptions=0, num_prompt_tokens=11520)
        s.waiting = NS(peek_request=lambda: head)
        s.block_size = 64
        s.kv_cache_manager = NS(
            block_pool=NS(get_num_free_blocks=lambda: 192),
            get_num_cached_tokens=lambda req: 10880,
        )
        self.assertTrue(s.schedule()[0])
        self.assertFalse(s.schedule()[0])
        s.kv_holding_waiting.clear()
        s.finished_req_ids = set()
        self.assertFalse(s.schedule()[0])
        s.finished_req_ids.add("r")
        self.assertTrue(s.schedule()[0])
        head.num_prompt_tokens = 16384
        self.assertFalse(s.schedule()[0])
        head.num_prompt_tokens = 11520
        s.kv_cache_manager.get_num_cached_tokens = lambda req: 0
        self.assertFalse(s.schedule()[0])

    @patch.dict("os.environ", D35_JOIN_WINDOW="2", D35_SCAN_LOADS="1")
    def test_scan_keeps_ready_short_load_only_during_hold(self):
        s = self.s
        s.running *= 5
        req = s.kv_holding_waiting[0]

        def schedule(throttle_prefills):
            self.assertTrue(throttle_prefills)
            self.assertFalse(s._handle_blocked_waiting_request(req))
            self.assertIn(0, s.finished_recving_kv_req_ids)
            for excluded in (
                s.failed_recving_kv_req_ids,
                s._aborted_kv_loads,
            ):
                excluded.add(0)
                self.assertTrue(s._handle_blocked_waiting_request(req))
                excluded.clear()
            req.num_computed_tokens = 0
            self.assertTrue(s._handle_blocked_waiting_request(req))
            raise RuntimeError

        with patch.object(Base, "schedule", side_effect=schedule):
            with self.assertRaises(RuntimeError):
                s.schedule()
        self.assertFalse(s._allow_loads)

    def _full_case(self):
        env = patch.dict(
            "os.environ",
            D35_JOIN_WINDOW="3",
            D35_SCAN_LOADS="1",
            D35_PARTNER="1",
            D35_FULL_HIT_PARTNER="1",
        )
        env.start()
        self.addCleanup(env.stop)
        s = self.s
        s.running *= 5
        s.max_num_scheduled_tokens = s.scheduler_config.max_num_batched_tokens = 16384
        s.num_waiting_for_streaming_input = s.prefix_replay_tokens = 0
        s.max_num_active_reqs = 32
        s.block_size = 64
        s.kv_cache_manager = NS(block_pool=NS(get_num_free_blocks=lambda: 64))
        for req in s.kv_holding_waiting:
            req.num_prompt_tokens = req.num_tokens
        full = NS(**{**vars(s.kv_holding_waiting[0]), "request_id": 2})
        full.num_computed_tokens = full.num_tokens
        s.kv_holding_waiting.append(full)
        return s

    def test_full_hit_native_service(self):
        s = self._full_case()
        ready, pending, full = s.kv_holding_waiting
        s.finished_recving_kv_req_ids.add(full.request_id)

        def schedule(throttle_prefills):
            self.assertTrue(throttle_prefills)
            self.assertFalse(s._handle_blocked_waiting_request(ready))
            self.assertTrue(s._handle_blocked_waiting_request(full))
            self.assertEqual(s.finished_recving_kv_req_ids, {0, 2})
            self.assertEqual(full.num_computed_tokens, full.num_tokens)

        with patch.object(Base, "schedule", side_effect=schedule):
            s.schedule()
        self.assertFalse(s._allow_loads)
        # Native service removed the full hit. Release when a second
        # short is ready, even though more short transfers are pending.
        s.kv_holding_waiting.pop()
        s.kv_holding_waiting.append(NS(**{**vars(pending), "request_id": 3}))
        s.finished_recving_kv_req_ids.add(pending.request_id)
        self.assertFalse(s.schedule()[0])
        self.assertIsNone(s._full_hit_wait)

    def test_full_hit_shared_budget(self):
        s = self._full_case()
        ready, pending, full = s.kv_holding_waiting
        for limit in range(1, 5):
            for used in range(limit + 1):
                with patch.dict("os.environ", D35_JOIN_WINDOW=str(limit)):
                    s.kv_holding_waiting = [ready, pending, full]
                    s._held_steps = used
                    for expected in range(used + 1, limit + 1):
                        self.assertTrue(s.schedule()[0])
                        self.assertEqual(s._held_steps, expected)
                        s.kv_holding_waiting = [ready, pending]
                    self.assertFalse(s.schedule()[0])
                    self.assertIsNone(s._full_hit_wait)
                    self.assertEqual(s._held_steps, 0)

    def test_full_hit_no_new_targets(self):
        s = self._full_case()
        ready, pending, full = s.kv_holding_waiting
        replacement = NS(**{**vars(pending), "request_id": 3})
        self.assertTrue(s.schedule()[0])
        s.kv_holding_waiting = [ready, replacement]
        self.assertFalse(s.schedule()[0])
        s.kv_holding_waiting = [ready, pending, full]
        self.assertTrue(s.schedule()[0])
        s.kv_holding_waiting = [replacement, pending]
        s.finished_recving_kv_req_ids = {replacement.request_id}
        self.assertFalse(s.schedule()[0])

    def test_full_hit_end_on_lost_eligibility(self):
        s = self._full_case()
        self.assertTrue(s.schedule()[0])
        s.running.pop()
        self.assertFalse(s.schedule()[0])
        self.assertIsNone(s._full_hit_wait)
        self.assertEqual(s._held_steps, 0)

    def test_full_hit_no_solo_or_ordinary_probe(self):
        s = self._full_case()
        ready, pending, full = s.kv_holding_waiting
        head = NS(status="waiting", num_preemptions=0, num_prompt_tokens=1024)
        s.waiting = NS(peek_request=lambda: head)
        self.assertFalse(s.schedule()[0])  # Ordinary batch may already fit.
        s.kv_holding_waiting = [ready, full]
        self.assertFalse(s.schedule()[0])
        s.kv_holding_waiting = [pending, full]
        s.finished_recving_kv_req_ids = {full.request_id}
        self.assertFalse(s.schedule()[0])
        s.kv_holding_waiting = [ready, pending, full]
        s.finished_recving_kv_req_ids.add(ready.request_id)
        head.num_prompt_tokens = 8192
        self.assertTrue(s.schedule()[0])

    def test_full_hit_capacity_and_exclusions(self):
        s = self._full_case()
        ready, pending, full = s.kv_holding_waiting
        for flag in ("D35_FULL_HIT_PARTNER", "D35_SCAN_LOADS"):
            with patch.dict("os.environ", {flag: "0"}):
                self.assertFalse(s.schedule()[0])
        for obj, attr, value in (
            (s, "prefix_replay_tokens", 64),
            (s, "deferred_loads", {2: True}),
            (s, "failed_recving_kv_req_ids", {1}),
            (s, "_aborted_kv_loads", {0}),
            (s, "max_num_active_reqs", 7),
            (s, "max_num_scheduled_tokens", 869),
            (s.scheduler_config, "max_num_batched_tokens", 869),
            (s.kv_cache_manager.block_pool, "get_num_free_blocks", lambda: 13),
            (s, "running", s.running[:4]),
            (full, "num_preemptions", 1),
            (full, "num_prompt_tokens", full.num_tokens - 1),
            (full, "num_computed_tokens", full.num_tokens - 1),
            (full, "num_computed_tokens", full.num_tokens + 1),
            (pending, "num_computed_tokens", pending.num_tokens - 4096),
            (pending, "status", "waiting"),
        ):
            with self.subTest(attr=attr), patch.object(obj, attr, value):
                self.assertFalse(s.schedule()[0])
                self.assertIsNone(s._full_hit_wait)
        # The existing short width cutoff applies to the proposed pair.
        pending.num_computed_tokens = pending.num_tokens - (4096 - 432)
        self.assertFalse(s.schedule()[0])
        pending.num_computed_tokens += 1
        self.assertTrue(s.schedule()[0])

    def test_full_hit_release_on_error(self):
        s = self._full_case()
        with patch.object(Base, "schedule", side_effect=RuntimeError):
            with self.assertRaises(RuntimeError):
                s.schedule()
        self.assertIsNone(s._full_hit_wait)
        self.assertFalse(s._allow_loads)
        self.assertTrue(s.prefill_capacity_bound)

    def _finish_case(self):
        s = self._full_case()
        env = patch.dict("os.environ", D35_FINISH_JOIN="1", D35_FULL_HIT_PARTNER="0")
        env.start()
        self.addCleanup(env.stop)
        s.num_sampled_tokens_per_step = 1
        s.async_kv_waiting = []
        s.cache_aware_window = 0
        s.kv_holding_waiting = s.kv_holding_waiting[:1]
        s.running = [
            NS(**vars(req), request_id=i + 10, num_prompt_tokens=11, max_tokens=16)
            for i, req in enumerate(s.running)
        ]
        s.running[0].max_tokens = 7  # 11 + 7 - 1 - 14 = 3 more positions
        return s

    def test_finish_frontier(self):
        s = self._finish_case()
        req = s.running[0]
        for remaining in (3, 2, 1):
            self.assertEqual(s.schedule(), (True, False))
            self.assertEqual(s._finish_targets, (0,))
            self.assertEqual(s._finish_decode, (req.request_id, remaining))
            req.num_computed_tokens += 1
            req.num_output_placeholders += 1
        self.assertEqual(s.schedule(), (False, True))
        self.assertIsNone(s._finish_decode)
        self.assertFalse(s._finish_targets)
        self.assertFalse(s._allow_loads)
        self.assertEqual(s._held_steps, 0)

    def test_finish_requires_live_eligible_decoder(self):
        s = self._finish_case()
        req = s.running[0]
        # Five other eligible decodes keep the existing window open.
        s.running.append(NS(**{**vars(s.running[1]), "request_id": 15}))
        for attr, value in (
            ("done", True),
            ("next_decode_eligible_step", 12),
            ("num_tokens_with_spec", 14),
            ("num_tokens_with_spec", 16),
            ("max_tokens", 4),
            ("max_tokens", 8),
        ):
            with self.subTest(attr=attr), patch.object(req, attr, value):
                self.assertTrue(s._window(3))
                self.assertFalse(s.schedule()[0])
        s._held_steps = 1
        self.assertFalse(s.schedule()[0])  # Only two passes left.
        self.assertTrue(s.schedule()[0])

    def test_finish_exclusions(self):
        s = self._finish_case()
        ready = s.kv_holding_waiting[0]
        for flag, setting in (
            ("D35_FINISH_JOIN", "0"),
            ("D35_JOIN_WINDOW", "4"),
            ("D35_SCAN_LOADS", "0"),
        ):
            with patch.dict("os.environ", {flag: setting}):
                self.assertFalse(s.schedule()[0])
        with patch.dict(
            "os.environ",
            clear=True,
            D35_JOIN_WINDOW="3",
            D35_PARTNER="1",
            D35_SCAN_LOADS="1",
        ):
            self.assertFalse(s.schedule()[0])
        for obj, attr, value in (
            (s, "prefix_replay_tokens", 64),
            (s, "num_sampled_tokens_per_step", 0),
            (s, "async_kv_waiting", [object()]),
            (s, "cache_aware_window", 8),
            (s, "max_num_active_reqs", 5),
            (s, "max_num_scheduled_tokens", 436),
            (s.scheduler_config, "max_num_batched_tokens", 436),
            (s, "running", s.running[:4]),
            (s, "deferred_loads", {0: True}),
            (s, "failed_recving_kv_req_ids", {0}),
            (s, "_aborted_kv_loads", {0}),
            (s, "finished_recving_kv_req_ids", set()),
            (s.vllm_config, "speculative_config", object()),
            (s.running[2], "is_prefill_chunk", True),
            (ready, "num_preemptions", 1),
            (ready, "status", "waiting"),
            (ready, "num_prompt_tokens", ready.num_tokens - 1),
            (ready, "num_computed_tokens", ready.num_tokens - 4096),
            (ready, "num_computed_tokens", ready.num_tokens - 1),
            (ready, "num_computed_tokens", ready.num_tokens),
            (ready, "num_computed_tokens", ready.num_tokens + 1),
        ):
            with self.subTest(attr=attr), patch.object(obj, attr, value):
                self.assertFalse(s.schedule()[0])
        self.assertTrue(s.schedule(throttle_prefills=True)[0])
        self.assertFalse(s._previous_hold)
        self.assertFalse(s._finish_targets)
        self.assertTrue(s.schedule()[0])

    def test_finish_scan(self):
        s = self._finish_case()
        ready = s.kv_holding_waiting[0]
        long, full, one, short = [
            NS(**{**vars(ready), "request_id": i, "num_computed_tokens": n})
            for i, n in enumerate((1024, 14000, 13999, 13998), 1)
        ]
        s.kv_holding_waiting.extend([long, full, one, short])
        s.finished_recving_kv_req_ids.update([1, 2, 3, 4])
        self.assertFalse(s.schedule()[0])  # Ready long restore.
        s.finished_recving_kv_req_ids.remove(1)

        def schedule(throttle_prefills):
            self.assertTrue(throttle_prefills)
            self.assertEqual(s._finish_targets, (0, 4))
            for req in (ready, short):
                self.assertFalse(s._handle_blocked_waiting_request(req))
            for req in (long, full, one):
                self.assertTrue(s._handle_blocked_waiting_request(req))
            self.assertEqual(s.finished_recving_kv_req_ids, {0, 2, 3, 4})

        with patch.object(Base, "schedule", side_effect=schedule):
            s.schedule()
        self.assertFalse(s._allow_loads)

    def test_finish_and_partner_share_budget(self):
        s = self._finish_case()
        ready = s.kv_holding_waiting[0]
        pending = NS(**{**vars(ready), "request_id": 1})
        s.running[0].max_tokens = 5
        for first in (True, False):
            for finish in (first, not first, first):
                s.kv_holding_waiting = [ready] if finish else [ready, pending]
                self.assertTrue(s.schedule()[0])
                self.assertEqual(bool(s._finish_targets), finish)
            self.assertFalse(s.schedule()[0])
            self.assertFalse(s._finish_targets)
            s.kv_holding_waiting = []
            self.assertFalse(s.schedule()[0])
            self.assertFalse(s._finish_pending)

    def test_finish_missing_progress_blocks_both_reasons(self):
        s = self._finish_case()
        ready = s.kv_holding_waiting[0]
        other, pending = [NS(**{**vars(ready), "request_id": i}) for i in (1, 2)]
        s.kv_holding_waiting.append(other)
        s.finished_recving_kv_req_ids.add(1)
        self.assertTrue(s.schedule()[0])
        self.assertEqual(s._finish_targets, (0, 1))
        self.assertFalse(s.schedule()[0])  # Three tokens no longer fit.
        s.kv_holding_waiting = [other]
        self.assertFalse(s.schedule()[0])
        s.kv_holding_waiting.append(pending)
        self.assertFalse(s.schedule()[0])
        self.assertEqual(s._finish_pending, {1})
        s.kv_holding_waiting = [ready, pending]
        self.assertTrue(s.schedule()[0])
        self.assertFalse(s._finish_pending)
        self.assertFalse(s._finish_targets)

    def test_finish_does_not_extend_full_wait(self):
        s = self._finish_case()
        ready = s.kv_holding_waiting[0]
        s.running[0].max_tokens = 5
        s._full_hit_wait = ((0, ready.num_tokens - ready.num_computed_tokens), {1})
        self.assertFalse(s.schedule()[0])
        self.assertIsNone(s._full_hit_wait)
        self.assertTrue(s.schedule()[0])

    def test_finish_partner_sibling_must_progress(self):
        s = self._finish_case()
        ready = s.kv_holding_waiting[0]
        self.assertTrue(s.schedule()[0])
        sibling, pending = [NS(**{**vars(ready), "request_id": i}) for i in (1, 2)]
        s.kv_holding_waiting.extend([sibling, pending])
        s.finished_recving_kv_req_ids.add(1)

        def scan(throttle_prefills):
            self.assertTrue(throttle_prefills)
            self.assertFalse(s._finish_targets)
            self.assertFalse(s._handle_blocked_waiting_request(sibling))

        with patch.object(Base, "schedule", side_effect=scan):
            s.schedule()
        self.assertEqual(s._finish_pending, {0, 1})
        self.assertTrue(s.schedule()[0])
        self.assertFalse(s.schedule()[0])
        s.kv_holding_waiting.remove(ready)
        self.assertTrue(s._partner())
        self.assertFalse(s.schedule()[0])
        self.assertEqual(s._finish_pending, {1})

    def test_finish_exception(self):
        s = self._finish_case()
        with patch.object(Base, "schedule", side_effect=RuntimeError):
            with self.assertRaises(RuntimeError):
                s.schedule()
        self.assertTrue(s.prefill_capacity_bound)
        self.assertFalse(s._allow_loads)
        self.assertFalse(s._finish_targets)
        self.assertFalse(s.schedule()[0])

    def test_single_decoding_pass(self):
        self.assertEqual(self.s.schedule(), (True, False))
        self.assertTrue(self.s.prefill_capacity_bound)
        self.assertEqual(self.s.schedule(), (False, True))

    def test_no_other_work(self):
        self.s.running[0].done = True
        self.assertFalse(self.s._can_join())
        self.s.running.clear()
        self.assertFalse(self.s._can_join())

    def test_unavailable_pass(self):
        for attr, value in [
            ("_pause_state", "paused"),
            ("max_num_scheduled_tokens", 0),
            ("ec_connector", True),
            ("pp_microbatch_cap", 64),
            ("failed_recving_kv_req_ids", {0}),
        ]:
            with self.subTest(attr=attr), patch.object(self.s, attr, value):
                self.assertFalse(self.s._can_join())
        self.s.vllm_config.speculative_config = NS()
        self.assertFalse(self.s._can_join())

    def test_no_eligible_decode(self):
        r = self.s.running[0]
        r.next_decode_eligible_step = 12
        self.assertFalse(self.s._can_join())
        r.next_decode_eligible_step = 11
        r.num_computed_tokens = 15
        self.assertFalse(self.s._can_join())

    def test_running_chunk(self):
        self.s.running[0].is_prefill_chunk = True
        self.assertFalse(self.s._can_join())

    def test_no_partner(self):
        for ready in (set(), {0, 1}):
            self.s.finished_recving_kv_req_ids = ready
            self.assertFalse(self.s._can_join())

    def test_multiple_ready(self):
        s = self.s
        s.kv_holding_waiting.append(
            NS(**{**vars(s.kv_holding_waiting[0]), "request_id": 2})
        )
        s.finished_recving_kv_req_ids.add(2)
        with patch.dict("os.environ", D35_MULTI_JOIN="0"):
            self.assertFalse(s._can_join())
        with patch.dict("os.environ", D35_MULTI_JOIN="1"):
            self.assertTrue(s._can_join())
            s.kv_holding_waiting[2].num_tokens = 13568 + 4096 - 432
            self.assertFalse(s._can_join())
            s.kv_holding_waiting[2].num_tokens -= 1
            self.assertEqual(s.schedule(), (True, False))
            self.assertEqual(s.schedule(), (False, True))
            s.finished_recving_kv_req_ids.add(1)
            self.assertFalse(s._can_join())

    def test_long_or_full_hit(self):
        for item in self.s.kv_holding_waiting:
            for n in (0, 13999):
                item.num_computed_tokens = n
                self.assertFalse(self.s._can_join())
            item.num_computed_tokens = 13568

    def test_not_actually_pending(self):
        self.s.deferred_loads[1] = True
        self.assertFalse(self.s._can_join())
        self.s.deferred_loads.clear()
        self.s._aborted_kv_loads.add(1)
        self.assertFalse(self.s._can_join())

    def test_factory(self):
        config = NS(
            parallel_config=NS(data_parallel_size=1, pipeline_parallel_size=1),
            scheduler_config=NS(async_scheduling=True),
        )
        self.assertIsInstance(
            join35.JoinScheduler(vllm_config=config), join35._AsyncJoin
        )
        config.scheduler_config.async_scheduling = False
        self.assertIsInstance(
            join35.JoinScheduler(vllm_config=config), join35._SyncJoin
        )
        config.parallel_config.data_parallel_size = 2
        with self.assertRaises(ValueError):
            join35.JoinScheduler(vllm_config=config)

    def test_preempted_or_parked(self):
        r = self.s.kv_holding_waiting[1]
        r.num_preemptions = 1
        self.assertFalse(self.s._can_join())
        r.num_preemptions = 0
        r.status = "parked"
        self.assertFalse(self.s._can_join())

    def test_exception_restores_scheduler_state(self):
        with patch.object(Base, "schedule", side_effect=RuntimeError):
            with self.assertRaises(RuntimeError):
                self.s.schedule()
        self.assertTrue(self.s.prefill_capacity_bound)


if __name__ == "__main__":
    unittest.main()
