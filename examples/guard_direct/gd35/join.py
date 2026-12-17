# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One productive decode step to join short reserved suffixes on vLLM 0.35."""

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import PauseState, RequestStatus, Scheduler


class _Join:
    _previous_hold = False

    def _has_decode(self):
        # The native pass advances current_step before checking cadence.
        return any(
            self.current_step + 1 >= r.next_decode_eligible_step
            and not self._needs_no_more_steps(r)
            and r.num_tokens_with_spec + r.num_output_placeholders
            > r.num_computed_tokens
            for r in self.running
        )

    def _can_join(self):
        if (
            len(self.kv_holding_waiting) < 2
            or self._previous_hold
            or any(r.is_prefill_chunk for r in self.running)
            or self._pause_state != PauseState.UNPAUSED
            or self.ec_connector is not None
            or self.pp_microbatch_cap is not None
            or self.max_num_scheduled_tokens < 1
            or self.scheduler_config.max_num_batched_tokens < 1
            or self.vllm_config.speculative_config is not None
            or not self._has_decode()
        ):
            return False
        ready = 0
        pending = False
        for req in self.kv_holding_waiting:
            rid = req.request_id
            if (
                req.num_preemptions
                or rid in self.deferred_loads
                or rid in self._aborted_kv_loads
                or rid in self.failed_recving_kv_req_ids
                or req.status != RequestStatus.WAITING_FOR_REMOTE_KVS
            ):
                return False
            # This is a prediction only. vLLM still validates successful
            # completion and keeps every reservation and queue position.
            left = req.num_tokens - req.num_computed_tokens
            if rid in self.finished_recving_kv_req_ids:
                if not 1 < left < 4096 or ready:
                    return False
                ready += 1
            elif 1 < left < 4096:
                pending = True
        return ready == 1 and pending

    def schedule(self, throttle_prefills=False):
        hold = not throttle_prefills and self._can_join()
        self._previous_hold = hold
        if not hold:
            return super().schedule(throttle_prefills=throttle_prefills)
        # DP1 only. The vLLM native flag is inert if the prior pass saw
        # saturation. Restore that observation, even on an exception.
        old = self.prefill_capacity_bound
        self.prefill_capacity_bound = False
        try:
            return super().schedule(throttle_prefills=True)
        finally:
            self.prefill_capacity_bound = old


class _SyncJoin(_Join, Scheduler):
    pass


class _AsyncJoin(_Join, AsyncScheduler):
    pass


class JoinScheduler(Scheduler):
    """Opt in with --scheduler-cls gd35.join.JoinScheduler on the DP1 worker."""

    def __new__(cls, **kwargs):
        cfg = kwargs["vllm_config"]
        if (
            cfg.parallel_config.data_parallel_size != 1
            or cfg.parallel_config.pipeline_parallel_size != 1
        ):
            raise ValueError("One-step coalescing is limited to DP1, PP1")
        return (_AsyncJoin if cfg.scheduler_config.async_scheduling else _SyncJoin)(
            **kwargs
        )
