# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stable TP4 placement for one copy of a replicated MLA block."""


def owner(key: bytes) -> int:
    # OffloadKey is a block hash followed by a four-byte cache group ID.
    if not isinstance(key, bytes) or len(key) < 5:
        raise ValueError("Expected a block hash and a four-byte group ID")
    return key[0] & 3


def stripes(mapping, limit):
    """Match one native batch per owner to one GPU exchange, including empty owners."""
    groups = [[] for _ in range(4)]
    for key in mapping:
        groups[owner(key)].append(key)
    for offset in range(0, max(map(len, groups)), limit):
        yield {
            key: mapping[key]
            for group in groups
            for key in group[offset : offset + limit]
        }
