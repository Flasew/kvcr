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
