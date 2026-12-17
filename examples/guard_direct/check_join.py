# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Policy decisions with a stand-in for the vLLM scheduling pass."""

import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch


class Base:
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
            RequestStatus=NS(WAITING_FOR_REMOTE_KVS="pending"),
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
