# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Validate whole actions before routing them to Guard shards."""

from __future__ import annotations

from collections.abc import Iterator

import msgspec

from . import dispatcher
from .hint_types import KvHintsEnvelope
from .parser import parse_hints


def _validate_guard_count(guard_count: int) -> None:
    if type(guard_count) is not int or not 1 <= guard_count <= 256:
        raise ValueError("Invalid Guard count")


def shard_for_hash(block_hash: int, guard_count: int) -> int:
    """Map an unsigned 64-bit router hash to its Guard on every peer."""
    _validate_guard_count(guard_count)
    if type(block_hash) is not int or not 0 <= block_hash < 1 << 64:
        raise ValueError("Invalid block hash")
    return block_hash % guard_count


def _actions(envelope: KvHintsEnvelope, *, request: bool) -> Iterator[str | None]:
    if len(envelope.actions) > dispatcher._MAX_ISOLATED_ACTIONS:
        raise ValueError("Too many hint actions")
    types = {
        t.action_type: t
        for t in dispatcher._HINT_TYPES
        if t.route in ("independent", "inline") or (request and t.route == "fetch")
    }
    for action in envelope.actions:
        singleton = msgspec.structs.replace(envelope, actions=[action])
        valid, _ = parse_hints(singleton, types)
        yield types[action.action_type].route if valid else None


def _owners(hashes, width):
    parts = {}
    for block in hashes:
        parts.setdefault(shard_for_hash(block, width), []).append(block)
    return parts.items()


def independent_actions(envelope: KvHintsEnvelope):
    """An unsolicited control message never establishes a request fetch scope."""
    for action, kind in zip(
        envelope.actions, _actions(envelope, request=False), strict=True
    ):
        if kind is not None:
            yield action


def independent_hints(envelope: KvHintsEnvelope, width: int):
    """Partition independent actions across owners of whole blocks."""
    _validate_guard_count(width)
    if width == 1:
        actions = list(independent_actions(envelope))
        if actions:
            yield 0, msgspec.structs.replace(envelope, actions=actions)
        return
    targets = {}
    for action in independent_actions(envelope):
        for rank, hashes in _owners(action.payload["block_hashes"], width):
            payload = dict(action.payload, block_hashes=hashes)
            targets.setdefault(rank, []).append(
                msgspec.structs.replace(action, payload=payload)
            )
    for rank, actions in targets.items():
        yield rank, msgspec.structs.replace(envelope, actions=actions)


def _request_envelope(hint: dict) -> KvHintsEnvelope:
    # An oversize envelope is advisory. Ignore it as a whole before copying
    # actions to workers or granting a fetch scope on the scheduler.
    if len(hint["actions"]) > dispatcher._MAX_ISOLATED_ACTIONS:
        hint = dict(hint, actions=[])
    return dispatcher.decode_hint_envelope(msgspec.msgpack.encode(hint))


def last_fetch_index(hint: dict) -> int | None:
    """Select the last valid scope. The native handler enforces source conflicts."""
    envelope = _request_envelope(hint)
    latest = None
    for index, kind in enumerate(_actions(envelope, request=True)):
        if kind == "fetch":
            latest = index
    return latest


def request_hints(hint: dict, width: int, *, rank_local: bool = False) -> list[dict]:
    """Keep fetch generations ordered and apply other effects once per owner."""
    _validate_guard_count(width)
    if type(rank_local) is not bool:
        raise ValueError("Expected a boolean rank_local setting")
    envelope = _request_envelope(hint)
    parts = [[] for _ in range(width)]
    for index, kind in enumerate(_actions(envelope, request=True)):
        action = hint["actions"][index]
        if kind == "fetch" or (rank_local and kind is not None):
            # All ranks share the fetch generation. In rank-local mode
            # every rank also owns a distinct slice of each named block.
            for part in parts:
                part.append(action)
        elif kind is None:
            # A registered handler without a route could execute on rank zero.
            if isinstance(action, dict) and any(
                t.action_type == action.get("action_type") and t.route is None
                for t in dispatcher._HINT_TYPES
            ):
                continue
            # Preserve a single rejection without splitting a malformed move.
            parts[0].append(action)
        else:
            for rank, hashes in _owners(action["payload"]["block_hashes"], width):
                payload = dict(action["payload"], block_hashes=hashes)
                parts[rank].append(dict(action, payload=payload))
    return [dict(hint, actions=actions) for actions in parts]
