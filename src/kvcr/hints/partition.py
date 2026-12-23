# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Validate whole actions before routing them to Guard shards."""

from __future__ import annotations

from collections.abc import Iterator

import msgspec

from .dispatcher import (
    _MAX_ISOLATED_ACTIONS,
    KV_EVICT_ON_FETCH,
    KV_FETCH,
    KV_INVALIDATE,
    KV_MOVE,
    KV_NO_RETAIN,
    KV_PREFETCH,
    decode_hint_envelope,
)
from .hint_types import KvHintsEnvelope
from .parser import parse_hints

_INDEPENDENT = {
    t.action_type: t for t in (KV_INVALIDATE, KV_MOVE, KV_NO_RETAIN, KV_PREFETCH)
}
_FETCH = {t.action_type: t for t in (KV_FETCH, KV_EVICT_ON_FETCH)}
_REQUEST = _INDEPENDENT | _FETCH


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
    if len(envelope.actions) > _MAX_ISOLATED_ACTIONS:
        raise ValueError("Too many hint actions")
    types = _REQUEST if request else _INDEPENDENT
    for action in envelope.actions:
        singleton = msgspec.structs.replace(envelope, actions=[action])
        valid, _ = parse_hints(singleton, types)
        yield valid[0].ACTION_TYPE if valid else None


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
    targets = {}
    for action in independent_actions(envelope):
        for rank, hashes in _owners(action.payload["block_hashes"], width):
            payload = dict(action.payload, block_hashes=hashes)
            targets.setdefault(rank, []).append(
                msgspec.structs.replace(action, payload=payload)
            )
    for rank, actions in targets.items():
        yield rank, msgspec.structs.replace(envelope, actions=actions)


def last_fetch_index(hint: dict) -> int | None:
    """Select the last valid scope. The native handler enforces source conflicts."""
    envelope = decode_hint_envelope(msgspec.msgpack.encode(hint))
    latest = None
    for index, kind in enumerate(_actions(envelope, request=True)):
        if kind in _FETCH:
            latest = index
    return latest


def request_hints(hint: dict, width: int, *, rank_local: bool = False) -> list[dict]:
    """Keep fetch generations ordered and apply other effects once per owner."""
    _validate_guard_count(width)
    if type(rank_local) is not bool:
        raise ValueError("Expected a boolean rank_local setting")
    envelope = decode_hint_envelope(msgspec.msgpack.encode(hint))
    parts = [[] for _ in range(width)]
    for index, kind in enumerate(_actions(envelope, request=True)):
        action = hint["actions"][index]
        if kind in _FETCH or (rank_local and kind is not None):
            # All ranks share the fetch generation. In rank-local mode
            # every rank also owns a distinct slice of each named block.
            for part in parts:
                part.append(action)
        elif kind is None:
            # Preserve a single rejection without splitting a malformed move.
            parts[0].append(action)
        else:
            for rank, hashes in _owners(action["payload"]["block_hashes"], width):
                payload = dict(action["payload"], block_hashes=hashes)
                parts[rank].append(dict(action, payload=payload))
    return [dict(hint, actions=actions) for actions in parts]
