# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Attach live vLLM request context to Guard promotions for Dynamo.

A peer promotion can reach READY before a primary lookup has recorded its
payload. vLLM otherwise emits a hash-only store with block_size=0. The state
agent rejects the entire cache owner on an incompatible KVCR block size.
"""

from dataclasses import replace


def _with_context(scheduler, events):
    """Reuse the scheduler's full OffloadKey mapping for this drain only."""
    pending = scheduler._events_tracker._pending_event_metadata
    for event in events:
        if event.removed or event.ownership != "kvcr" or event.req_context:
            yield event
            continue
        # Preserve event order, including a removal followed by another store.
        # Group adjacent keys with the same context. A single transfer can carry
        # keys for more than one request.
        keys = []
        ctx = None
        for key in event.keys:
            origin = None
            if key not in pending:
                for status in scheduler._req_status.values():
                    candidate = status.req_context
                    if candidate.get_offload_key_position(key) is not None:
                        origin = candidate
                        break
            if keys and origin is not ctx:
                yield replace(event, keys=keys, req_context=ctx)
                keys = []
            ctx = origin
            keys.append(key)
        if keys:
            yield replace(event, keys=keys, req_context=ctx)


def take_events(scheduler):
    """Follow vLLM 0.35's scheduler drain and native metadata lifecycle.

    The tracker copies token metadata only on a real store, associates it with
    the observed residency and releases it on removal or reset. No references
    to requests are held beyond this drain.
    """
    with scheduler._manager_locked():
        batch = list(scheduler.manager.take_events())
    if not batch:
        return
    tracked = scheduler._events_tracker
    repaired = missing = 0

    def events():
        nonlocal repaired
        for event in _with_context(scheduler, batch):
            if event.req_context is not None and not event.removed:
                repaired += len(event.keys)
            yield event

    for event in tracked.take_events(events()):
        if (
            getattr(event, "ownership", None) == "kvcr"
            and getattr(event, "block_size", None) == 0
        ):
            # A late notification may outlive the last matching request.
            # Never advertise an unidentified prefix. Keep removals intact.
            missing += len(event.block_hashes)
            continue
        yield event
    if repaired or missing:
        print(
            "DIRECT_EVENT_METADATA",
            "context",
            repaired,
            "unresolved",
            missing,
            flush=True,
        )


def worker_projection(events):
    """Expose one ephemeral Guard residency to two different event readers.

    The paired benchmark creates a private service per run, with no other
    CPU tier and no reattachment. The plugin uses KVCR ownership to track
    its pool, while the legacy Dynamo worker index accepts only framework
    events. Project after the tracker so this cannot create a second active
    residency, retain an extra snapshot, or publish an early hit.
    """
    from msgspec.structs import replace as clone
    from vllm.distributed.kv_events import MEDIUM_CPU, BlockRemoved, BlockStored

    for event in events:
        yield event
        if (
            isinstance(event, (BlockStored, BlockRemoved))
            and event.ownership == "kvcr"
            and event.medium == MEDIUM_CPU
            and event.group_idx == 0
            and event.locality is None
            and getattr(event, "block_size", 64) == 64
        ):
            yield clone(event, ownership=None)
