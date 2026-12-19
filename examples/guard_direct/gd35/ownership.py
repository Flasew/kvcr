# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stable sharded placement for one copy of a replicated MLA block."""


import os

from .topology import launched_size

# The launcher pins layout for the process lifetime and binds it to the
# recovery digest. Never re-read the environment while moving a batch.
INSTANCE_MODE = "DIRECT_INSTANCE_HOST" in os.environ


def owner(key: bytes, tp=None) -> int:
    # OffloadKey is a block hash followed by a four-byte cache group ID.
    if not isinstance(key, bytes) or len(key) < 5:
        raise ValueError("Expected a block hash and a four-byte group ID")
    width = launched_size() if tp is None else tp
    if not INSTANCE_MODE:
        return key[0] % width
    # Route using the exact uint64 the router sees, before the group ID.
    # Power-of-two widths up to 256 only need the least significant byte.
    if width & (width - 1) == 0:
        return key[-5] & (width - 1)
    return int.from_bytes(key[-12:-4], "big") % width


def stripes(mapping, limit, tp):
    """Match one native batch per owner to one GPU exchange, including empty owners."""
    groups = [[] for _ in range(tp)]
    for key in mapping:
        groups[owner(key, tp)].append(key)
    for offset in range(0, max(map(len, groups)), limit):
        yield {
            key: mapping[key]
            for group in groups
            for key in group[offset : offset + limit]
        }
