# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bounded decode passes before starting short reserved suffixes on vLLM 0.35."""

import os

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import PauseState, RequestStatus, Scheduler


class _Join:
    _previous_hold = False
    _held_steps = 0
    _allow_loads = False
    _full_hit_wait = None
    _finish_targets = ()
    _finish_decode = None
    _finish_pending = frozenset()

    def _build_kv_connector_meta(self, connector, scheduler_output):
        meta = super()._build_kv_connector_meta(connector, scheduler_output)
        if os.getenv("D35_EARLY_READERS") == "1":
            from .early_readers import certify

            certify(self, connector, scheduler_output, meta)
        return meta

    def _handle_blocked_waiting_request(self, request):
        # The native throttle stops at the first local multi-token prefill.
        # Leave a healthy short restore at the head of kv_holding_waiting
        # via the scheduler's skip_request instead of promoting it just to
        # stop there. Later async loads can then start during this pass.
        if (
            self._allow_loads
            and request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
            and not request.num_preemptions
            and request.request_id in self.finished_recving_kv_req_ids
            and request.request_id not in self.failed_recving_kv_req_ids
            and request.request_id not in self.deferred_loads
            and request.request_id not in self._aborted_kv_loads
            and 1 < request.num_tokens - request.num_computed_tokens < 4096
        ):
            # A subsequent partner hold can skip a newly ready sibling.
            # Include it in the same progress check as the original targets.
            if self._finish_pending and request.request_id not in self._finish_pending:
                self._finish_pending |= {request.request_id}
            return False
        return super()._handle_blocked_waiting_request(request)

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
        multi = os.getenv("D35_MULTI_JOIN") == "1"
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
                if not 1 < left < 4096 or (ready and not multi):
                    return False
                ready += left
                if ready >= 4096:
                    return False
            elif 1 < left < 4096:
                pending = True
        return bool(ready) and pending

    def _window(self, limit):
        """Defer new multi-token compute, never an existing prefill chunk."""
        if limit not in (1, 2, 3, 4):
            raise ValueError("D35_JOIN_WINDOW must be 1 to 4, or unset")
        if (
            self._held_steps >= limit
            or not (self.waiting or self.kv_holding_waiting)
            or self._pause_state != PauseState.UNPAUSED
            or self.ec_connector is not None
            or self.pp_microbatch_cap is not None
            or self.vllm_config.speculative_config is not None
            or self.max_num_scheduled_tokens < 5
            or self.scheduler_config.max_num_batched_tokens < 5
            or self._aborted_kv_loads
            or self.failed_recving_kv_req_ids
            or self.deferred_loads
            or any(r.is_prefill_chunk for r in self.running)
        ):
            return False
        # _handle_blocked_waiting_request may already have promoted a
        # load to WAITING on an earlier pass without allocating compute.
        work = bool(self.waiting)
        for req in self.kv_holding_waiting:
            if req.num_preemptions:
                return False
            if req.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
                work |= req.request_id in self.finished_recving_kv_req_ids
            elif req.status == RequestStatus.WAITING:
                work = True
            else:
                return False
        return (
            work
            and sum(
                self.current_step + 1 >= r.next_decode_eligible_step
                and not self._needs_no_more_steps(r)
                and r.num_tokens_with_spec + r.num_output_placeholders
                > r.num_computed_tokens
                for r in self.running
            )
            >= 5
        )

    def _full_hit_partner(self):
        """Allow a bounded join alongside an exact, unreplayed prompt hit.

        Called after _window() checks decode work, failures and the shared
        hold budget. Never park a full hit: vLLM promotes a successful one
        and rewinds its last token for sampling even on a throttled step.
        """
        prior, self._full_hit_wait = self._full_hit_wait, None
        if (
            os.getenv("D35_FULL_HIT_PARTNER") != "1"
            or os.getenv("D35_SCAN_LOADS") != "1"
            or getattr(self, "prefix_replay_tokens", None) != 0
        ):
            return False
        # Predict room for the holders. Actual allocation and any recovery
        # are still vLLM's responsibility. Each running decode costs a slot.
        running = len(self.running)
        occupied = running + self.num_waiting_for_streaming_input
        if occupied + len(self.kv_holding_waiting) > self.max_num_active_reqs:
            return False
        ready = None
        pending = {}
        full = 0
        for req in self.kv_holding_waiting:
            if (
                req.status != RequestStatus.WAITING_FOR_REMOTE_KVS
                or req.num_tokens != req.num_prompt_tokens
            ):
                return False
            left = req.num_tokens - req.num_computed_tokens
            if left == 0 and req.num_tokens > 1:
                full += 1
            elif not 1 < left < 4096:
                return False
            elif req.request_id in self.finished_recving_kv_req_ids:
                if ready is not None:  # A second short is ready. Run now.
                    return False
                ready = (req.request_id, left)
            else:
                pending[req.request_id] = left
        if ready is None or not pending:
            return False

        free = self.kv_cache_manager.block_pool.get_num_free_blocks() * self.block_size
        if self.waiting:
            # Preserve a possible ordinary-queue batch on this very pass.
            head = self.waiting.peek_request()
            if (
                head.status != RequestStatus.WAITING
                or head.num_preemptions
                or ready[1] + head.num_prompt_tokens <= free
            ):
                return False
        cap = min(
            self.max_num_scheduled_tokens, self.scheduler_config.max_num_batched_tokens
        )
        room = min(4095, free, cap - running - full) - ready[1]
        targets = {rid for rid, left in pending.items() if left <= room}
        # The full hit may disappear during the first hold. Keep waiting
        # only for the original opportunity, never for a replacement.
        if prior is not None:
            anchor, previous = prior
            if ready != anchor:
                return False
            targets &= previous
        if not targets:
            return False
        self._full_hit_wait = (ready, targets)
        return True

    def _partner(self):
        """Wait for short work only when there is a signal it could join."""
        if self._full_hit_wait is not None:
            return self._full_hit_partner()
        ready = 0
        pending = False
        for req in self.kv_holding_waiting:
            if req.status != RequestStatus.WAITING_FOR_REMOTE_KVS:
                return False
            left = req.num_tokens - req.num_computed_tokens
            if left == 0:
                return self._full_hit_partner()
            if not 1 < left < 4096:
                return False
            if req.request_id in self.finished_recving_kv_req_ids:
                ready += left
            else:
                pending = True
        if ready >= 4096:
            return False
        if ready and pending:
            return True
        if not self.waiting:
            return False
        head = self.waiting.peek_request()
        if head.status != RequestStatus.WAITING or head.num_preemptions:
            return False
        free = self.kv_cache_manager.block_pool.get_num_free_blocks()
        if ready + head.num_prompt_tokens > free * self.block_size:
            return False
        if ready:
            # Allow one look at the ordinary queue. Extend only if a new
            # short restore was actually admitted and remains outstanding.
            return not self._held_steps
        if not (
            pending
            or self.finished_req_ids
            or any(self._needs_no_more_steps(r) for r in self.running)
        ):
            return False
        # Probe only. This function never pins or allocates GPU pages.
        cached = self.kv_cache_manager.get_num_cached_tokens(head)
        return 1 < head.num_prompt_tokens - cached < 4096

    def _finish_join(self, limit):
        """After _window and a partner miss, protect an imminent last decode.

        Only defer ready short restores that the load scan can skip. Full
        hits still use native sampling, and new loads can still start.
        """
        if (
            limit > 3
            or not self.kv_holding_waiting
            or os.getenv("D35_SCAN_LOADS") != "1"
            or self.prefix_replay_tokens
            or self.num_sampled_tokens_per_step != 1
            or self.async_kv_waiting
            or self.cache_aware_window
            or len(self.running)
            + self.num_waiting_for_streaming_input
            + len(self.kv_holding_waiting)
            > self.max_num_active_reqs
        ):
            return False
        if self.waiting:
            head = self.waiting.peek_request()
            if head.status != RequestStatus.WAITING or head.num_preemptions:
                return False
        targets = []
        cost = len(self.running)
        for req in self.kv_holding_waiting:
            if (
                req.status != RequestStatus.WAITING_FOR_REMOTE_KVS
                or req.num_tokens != req.num_prompt_tokens
            ):
                return False
            if req.request_id not in self.finished_recving_kv_req_ids:
                continue
            left = req.num_tokens - req.num_computed_tokens
            if not 0 <= left < 4096:
                return False
            cost += max(1, left)
            if left > 1:
                targets.append(req.request_id)
        if not targets or cost > min(
            self.max_num_scheduled_tokens, self.scheduler_config.max_num_batched_tokens
        ):
            return False

        for req in self.running:
            # Prefill samples the first token. The vLLM frontier already
            # includes issued async steps. Use only the declared output cap.
            remaining = (
                req.num_prompt_tokens + req.max_tokens - 1 - req.num_computed_tokens
            )
            if (
                1 <= remaining <= limit - self._held_steps
                and self.current_step + 1 >= req.next_decode_eligible_step
                and not self._needs_no_more_steps(req)
                and req.num_tokens_with_spec + req.num_output_placeholders
                == req.num_computed_tokens + 1
            ):
                self._finish_decode = (req.request_id, remaining)
                self._finish_targets = tuple(targets)
                self._finish_pending = self._finish_pending.union(targets)
                return True
        return False

    def schedule(self, throttle_prefills=False):
        self._finish_targets = ()
        self._finish_decode = None
        # A release can stall, e.g. on memory. After at least one native
        # pass, suppress both hold reasons until every target has advanced
        # or left the holding queue. Never change a reservation ourselves.
        blocked = False
        if self._finish_pending and not self._held_steps:
            self._finish_pending = self._finish_pending.intersection(
                req.request_id for req in self.kv_holding_waiting
            )
            blocked = bool(self._finish_pending)
        window = os.getenv("D35_JOIN_WINDOW")
        hold = (
            not throttle_prefills
            and not blocked
            and (self._window(int(window)) if window else self._can_join())
        )
        if hold and window and os.getenv("D35_PARTNER") == "1":
            full_wait = self._full_hit_wait is not None
            hold = self._partner() or (
                not full_wait
                and os.getenv("D35_FINISH_JOIN") == "1"
                and self._finish_join(int(window))
            )
        elif self._full_hit_wait is not None:
            self._full_hit_wait = None
        self._held_steps = self._held_steps + 1 if hold else 0
        self._previous_hold = hold
        if not hold:
            return super().schedule(throttle_prefills=throttle_prefills)
        # DP1 only. The vLLM native flag is inert if the prior pass saw
        # saturation. Restore that observation, even on an exception.
        old = self.prefill_capacity_bound
        self.prefill_capacity_bound = False
        self._allow_loads = bool(window) and os.getenv("D35_SCAN_LOADS") == "1"
        try:
            return super().schedule(throttle_prefills=True)
        except BaseException:
            self._full_hit_wait = None
            if self._finish_pending:
                self._held_steps = 0
                self._previous_hold = False
                self._finish_targets = ()
                self._finish_decode = None
            raise
        finally:
            self._allow_loads = False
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
