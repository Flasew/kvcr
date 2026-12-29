# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Validate request-scoped peer confirmations across process boundaries."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Collection

    from ..api import KVCR
    from ..types import BlockKey, CacheTier, QueryStatus


def query_blocks(
    client: KVCR, keys: Collection[BlockKey], request_id: str | None, layout: list[str]
) -> list[tuple[QueryStatus, CacheTier | None]]:
    """A partial local copy cannot satisfy a whole-block restore."""
    return client._core.query(keys, request_id, expected_layout=layout)
