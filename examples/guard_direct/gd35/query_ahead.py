# SPDX-License-Identifier: Apache-2.0
"""Start the existing TP4 fetch metadata handshake on hinted request arrival."""

from .early_local import MAX_KEYS, MAX_PENDING, SCHEDULER


def admission_keys(manager, state, ctx):
    """Only the pinned scheduler can supply positions for the active generation."""
    from vllm.v1.kv_offload.base import TierFilter

    q = manager._client
    if (
        type(ctx).__module__ != SCHEDULER
        or type(ctx).__name__ != "_VllmReqContext"
        or not ctx.req_id
        or ctx.req_id in manager._finishes
        or state.known
        or state.load_failed
        or not state.hint_pending
        or state.hint_scope is None
        or state.hint_scope.spans != {0: 64}
        or len(state.hint_scope.parents)
        != len(state.hint["actions"][0]["payload"]["block_hashes"])
        or len(manager._queries) >= MAX_PENDING
        or len(q.pending) + 2 > q.max_pending // 2
    ):
        return ()
    scheduler = ctx._scheduler
    status = scheduler._req_status.get(ctx.req_id)
    if status is None or status.req_context is not ctx:
        return ()  # finish-only callback or a reused request ID
    req = status.req
    (group,) = status.config.kv_group_configs
    if not (
        scheduler.manager is manager
        and scheduler.access_mode.can_read
        and scheduler._offloading_enabled
        and status.config is scheduler.config
        and status.config.tokens_per_hash == 64
        and group.group_idx == 0
        and group.tokens_per_chunk == group.tokens_per_block == 64
        and group.hashes_per_chunk == 1
        and group.sliding_window_size_in_chunks is None
        and status.max_load_tokens is None
        and not status.load_failed
        and not status.transfer_jobs
        and req.request_id == ctx.req_id
        and ctx.load_tier_filter is TierFilter.ALL
        and not req.skip_reading_external_kv
        and not req.resumable
        and not req.num_computed_tokens
        and req.kv_hints is ctx.kv_hints
        and req.num_tokens == req.num_prompt_tokens
        and 0
        < len(req.block_hashes)
        <= min(
            req.num_prompt_tokens // 64,
            MAX_KEYS,
            manager._max_keys,
            manager._query_batch_keys,
        )
    ):
        return ()
    # vLLM's incremental method populates its own canonical keys and positions.
    # Calling it again at demand appends only newly hashed blocks.
    status.update_offload_keys()
    keys = tuple(status.group_states[0].offload_keys)
    if len(keys) != len(req.block_hashes) or any(
        ctx.get_offload_key_position(key) != i * 64 for i, key in enumerate(keys, 1)
    ):
        return ()
    return keys
