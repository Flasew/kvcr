# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Validate each action before routing it to the owners of its blocks."""

from collections import defaultdict

import msgspec

from . import dispatcher
from . import hint_types as ht
from .parser import parse_hints

_TYPES = {t.action_type: t for t in dispatcher._HINT_TYPES}
_STANDALONE = {t.action_type for t in dispatcher._STANDALONE}


def _validate_layout(width, rank_local=False):
    if type(width) is not int or not 1 <= width <= 256:
        raise ValueError("Invalid Guard count")
    if type(rank_local) is not bool:
        raise ValueError("Expected a boolean rank_local setting")


def shard_for_hash(block_hash: int, guard_count: int) -> int:
    _validate_layout(guard_count)
    if type(block_hash) is not int or not 0 <= block_hash < 1 << 64:
        raise ValueError("Invalid block hash")
    return block_hash % guard_count


def _actions(hint):
    if isinstance(hint, dict):
        if len(hint["actions"]) > dispatcher._MAX_ISOLATED_ACTIONS:
            return
        hint = dispatcher.decode_hint_envelope(msgspec.msgpack.encode(hint))
    for i, action in enumerate(hint.actions):
        valid, _ = parse_hints(msgspec.structs.replace(hint, actions=[action]), _TYPES)
        yield i, valid[0] if valid else None


def last_fetch_index(hint: dict) -> int | None:
    indices = (i for i, h in _actions(hint) if isinstance(h, ht._KVFetchHint))
    return max(indices, default=None)


def _partition(hint, width, rank_local=False):
    _validate_layout(width, rank_local)
    request = isinstance(hint, dict)
    replace = dict if request else msgspec.structs.replace
    parts = defaultdict(list)
    for index, parsed in _actions(hint):
        if not request and (parsed is None or parsed.ACTION_TYPE not in _STANDALONE):
            continue
        action = hint["actions"][index] if request else hint.actions[index]
        if parsed is None:  # Report a request rejection only once.
            parts[0].append(action)
        elif rank_local or width == 1 or isinstance(parsed, ht._KVFetchHint):
            for rank in range(width):
                parts[rank].append(action)
        else:
            payload = action["payload"] if request else action.payload
            groups = defaultdict(list)
            for block in payload["block_hashes"]:
                groups[block % width].append(block)  # Already validated by the parser.
            for rank, blocks in groups.items():
                update = dict(payload, block_hashes=blocks)
                parts[rank].append(replace(action, payload=update))
    return parts


def independent_hints(envelope: ht.KvHintsEnvelope, width: int):
    for rank, actions in _partition(envelope, width).items():
        yield rank, msgspec.structs.replace(envelope, actions=actions)


def request_hints(hint: dict, width: int, *, rank_local: bool = False) -> list[dict]:
    parts = _partition(hint, width, rank_local)
    return [dict(hint, actions=parts[rank]) for rank in range(width)]
