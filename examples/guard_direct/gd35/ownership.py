# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stable TP4 placement for one copy of a replicated MLA block."""

import os

FIRST = "first-hash-byte-mod4-v1"
LOW = "last-hash-byte-mod4-v1"
_GLM_GROUP = bytes(4)


def storage_layout(env, *, smoke=False):
    setting = env.get("D35_LOW_OWNER", "0")
    if setting == "0":
        return FIRST
    if not (
        setting == "1"
        and env.get("DIRECT_MLA_SINGLE") == "1"
        and env.get("D35_FAMILY") == "glm53"
        and env.get("D35_ROLE") == "agg"
        and env.get("D35_N196") == "prefetch"
        and not any(env.get(k) for k in ("D35_ACTIONS", "D35_MOVES", "D35_RETENTION"))
        and (
            env.get("D35_READERS") == "1"
            if smoke
            else env.get("D35_SKIP_STORES") == "1"
        )
    ):
        raise ValueError(
            "D35_LOW_OWNER requires single-copy GLM-5.3 aggregate prefetch "
            "with D35_SKIP_STORES=1 or the isolated reader smoke"
        )
    return LOW


def placement(config):
    """Bind once per component and reject a stale or inconsistent launcher."""
    extra = getattr(config, "extra_config", {})
    smoke = "d35_family" not in extra and os.getenv("DIRECT_SMOKE") == "1"
    layout = storage_layout(os.environ, smoke=smoke)
    if extra.get("direct_mla_owner", FIRST) != layout:
        raise ValueError("Guard owner differs from the storage configuration")
    if layout == FIRST:
        return owner
    if not (
        extra.get("direct_mla_single") is True
        and extra.get("direct_skip_ready") is True
        and (smoke or extra.get("d35_family") == "glm53")
        and config.parallel.world_size == config.parallel.tp_size == 4
        and config.cache.blocks_per_chunk == 1
        and config.cache.tokens_per_hash == 64
        and [(g.group_id, g.tokens_per_block) for g in config.groups] == [(0, 64)]
    ):
        raise ValueError("Unexpected low-byte Guard ownership geometry")
    return low_owner


def owner(key: bytes) -> int:
    # OffloadKey is a block hash followed by a four-byte cache group ID.
    if not isinstance(key, bytes) or len(key) < 5:
        raise ValueError("Expected a block hash and a four-byte group ID")
    return key[0] & 3


def low_owner(key: bytes) -> int:
    # external_hash is big-endian. Its bottom two bits are present even
    # when the router omits the rest of the full offload key.
    if not isinstance(key, bytes) or len(key) < 5 or not key.endswith(_GLM_GROUP):
        raise ValueError("Expected a GLM block hash with group zero")
    return key[-5] & 3


def stripes(mapping, limit, select=owner):
    """Match one native batch per owner to one GPU exchange, including empty owners."""
    groups = [[] for _ in range(4)]
    for key in mapping:
        groups[select(key)].append(key)
    for offset in range(0, max(map(len, groups)), limit):
        yield {
            key: mapping[key]
            for group in groups
            for key in group[offset : offset + limit]
        }
