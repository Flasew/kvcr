# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Skip an empty ON_COMPUTE candidate scan in the pinned GLM TP4 connector."""

import os
from importlib.metadata import version

from vllm.distributed.kv_transfer.kv_connector.v1.offloading.store_triggers.on_compute import (  # noqa: E501
    OnComputeStoreHandler,
)
from vllm.v1.kv_offload.base import StoreTrigger


class IdleStoreHandler(OnComputeStoreHandler):
    """Keep vLLM's state, retry logic, store fences and completion handling."""

    skipped_steps = 0
    skipped_rows = 0

    def _empty_decode(self, output, states):
        if (
            not output.num_scheduled_tokens
            or output.finished_req_ids
            or output.preempted_req_ids
            or output.scheduled_new_reqs
        ):
            return False
        # _update_req_states has already appended all new hashes and block IDs.
        # In the sole full-attention group, storable_chunks <= len(offload_keys).
        # Once the cursor covers them, candidate selection produces no keys and
        # _advance_stored_idx's max(old, storable_chunks) leaves it unchanged.
        for rid, n in output.num_scheduled_tokens.items():
            cursor = self._next_stored_chunk_idxs.get(rid)
            state = states.get(rid)
            if (
                n != 1
                or state is None
                or not cursor
                or state.req.num_computed_tokens < state.req.num_prompt_tokens
                or state.req.is_finished()
                or cursor[0] < len(state.group_states[0].offload_keys)
            ):
                return False
        return True

    def build_store_jobs(self, scheduler_output, req_states, sink):
        if self._empty_decode(scheduler_output, req_states):
            self.skipped_steps += 1
            self.skipped_rows += len(scheduler_output.num_scheduled_tokens)
            return
        return super().build_store_jobs(scheduler_output, req_states, sink)


def install(scheduler):
    """Replace only this fresh connector's stock handler, before its first request."""
    if os.getenv("D35_IDLE_STORE") != "1" or version("vllm") != "0.35.0":
        return False
    cfg = scheduler.config
    handlers = scheduler._store_handlers
    current = handlers.get(StoreTrigger.ON_COMPUTE)
    if (
        type(current) is not OnComputeStoreHandler
        or current._next_stored_chunk_idxs
        or scheduler._req_status
        or len(handlers) != 1
        or len(cfg.kv_group_configs) != 1
        or cfg.blocks_per_chunk != 1
        or cfg.tokens_per_hash != 64
        or cfg.num_workers != 4
        # vLLM 0.35 defaults to zero. Only sliding-window and Mamba groups
        # use semantic checkpoints, and both are excluded below.
        or cfg.retention_interval not in (None, 0)
        or cfg.num_hash_lookahead_tokens
        or scheduler._mamba_align_size is not None
    ):
        return False
    (group,) = cfg.kv_group_configs
    if (
        group.group_idx != 0
        or group.tokens_per_chunk != 64
        or group.sliding_window_size_in_chunks is not None
        or group.requires_cow_source
    ):
        return False
    handlers[StoreTrigger.ON_COMPUTE] = IdleStoreHandler(cfg, scheduler._events_tracker)
    return True
