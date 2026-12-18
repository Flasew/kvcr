# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prove that a TP4 reader may write without waiting on the model stream."""


def certify(scheduler, connector, output, meta):
    """Called on every vLLM 0.35 schedule, before sched_step_seq advances.

    _mark_overlap already validates async-only, disjoint, unhashed destinations
    outside this step's model block tables. Retain *all* pages of every
    scheduled request, plus the model runner's zeroing and copy-on-write
    touches. A zero-token step shares the next nonempty step's retirement
    fence, including when the engine suppresses an idle dispatch.
    """
    if (
        not scheduler.defer_block_free
        or scheduler.defer_async_loads
        or scheduler.kv_cache_config.hisparse_host_num_blocks is not None
        or len(scheduler.kv_cache_config.kv_cache_groups) != 1
        or scheduler.kv_cache_manager is not connector._kv_cache_manager
    ):
        return
    before = scheduler.sched_step_seq
    done = scheduler.processed_step_seq
    step = scheduler.current_step
    # If this hook was not installed from step one, or observes a gap, it
    # cannot account for all previous work. Require stream events thereafter.
    last, issued, retired, active = getattr(scheduler, "_gd35_history", (0, 0, 0, {}))
    if last + 1 != step or issued != before or not retired <= done <= before:
        return
    for seq in tuple(active):
        if seq <= done:
            del active[seq]
    touched, tables = active.setdefault(before + 1, (set(), []))
    touched.update(output.new_block_ids_to_zero or ())
    for copy in output.kv_cache_block_copies or ():
        touched.add(copy.src_block_id)
        touched.add(copy.dst_block_id)
    lazy = getattr(connector, "_lazy_tables", False) is True
    for req in output.num_scheduled_tokens:
        # vLLM 0.35 builds a fresh list of integer IDs for this group.
        (blocks,) = scheduler.kv_cache_manager.get_block_ids(req)
        if lazy:
            tables.append(blocks)
        else:
            touched.update(blocks)
    nonempty = output.total_num_scheduled_tokens > 0
    scheduler._gd35_history = step, before + int(nonempty), done, active
    if getattr(connector, "_input_gate", False) is True:
        # An input marker queued after a long prefill would also delay a
        # disjoint restore until that work retires. Preserve such overlap.
        if any(n > 1 for n in output.num_scheduled_tokens.values()):
            scheduler._gd35_last_prefill = before + 1
        if (
            getattr(meta, "_gd35_gate_inputs", False)
            and getattr(scheduler, "_gd35_last_prefill", 0) > done
        ):
            meta._gd35_gate_inputs = False
    if not (
        nonempty
        and done > 0  # At least one completed step also fences startup.
        and getattr(meta, "_gd35_readers", False)
        and getattr(meta, "_gd35_async", None) == tuple(meta.load_jobs)
    ):
        return
    dest = {
        block
        for job in meta.load_jobs.values()
        for block in job.dst_spec.block_ids.tolist()
    }
    if dest and all(
        dest.isdisjoint(pages) and all(dest.isdisjoint(ids) for ids in snapshots)
        for pages, snapshots in active.values()
    ):
        meta._gd35_reader_seq = (before + 1, done)
