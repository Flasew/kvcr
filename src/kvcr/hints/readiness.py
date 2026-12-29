# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Validate request-scoped peer confirmations across process boundaries."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Annotated

import msgspec

if TYPE_CHECKING:
    from collections.abc import Collection

    from ..api import KVCR
    from ..types import BlockKey, CacheTier, OpHandle, QueryStatus

from .partition import last_fetch_index


def query_blocks(
    client: KVCR, keys: Collection[BlockKey], request_id: str | None, layout: list[str]
) -> list[tuple[QueryStatus, CacheTier | None]]:
    """A partial local copy cannot satisfy a whole-block restore."""
    return client._core.query(keys, request_id, expected_layout=layout)


def probe_blocks(
    client: KVCR, keys: Collection[BlockKey], request_id: str | None, layout: list[str]
) -> tuple[OpHandle, dict[BlockKey, dict]]:
    """Keep peer observations with this job. Read them after poll_completed()."""
    proofs: dict[BlockKey, dict] = {}
    handle = client._core.probe(keys, request_id, layout, proofs=proofs)
    return handle, proofs


def merge_evidence(status: str, parts: list, *, sharded: bool) -> dict | None:
    """Require all source slices for a read. One confirmed miss is sufficient."""
    if status not in ("FETCHABLE", "MISS"):
        return None
    matching = [p if p and p.get("status") == status else None for p in parts]
    if not sharded:
        (proof,) = matching
        return proof
    sufficient = any if status == "MISS" else all
    return {"ranks": matching} if sufficient(matching) else None


class _Window(msgspec.Struct):
    observed_at_monotonic: float
    valid_until_monotonic: float


_Name = Annotated[str, msgspec.Meta(min_length=1)]


class _Writer(msgspec.Struct, frozen=True):
    request_generation: _Name
    source_endpoint: _Name
    source_incarnation: _Name
    source_progress_epoch: Annotated[int, msgspec.Meta(ge=0)]


class RequestReadiness:
    """Discard cached answers when a source changes and revision advances."""

    @classmethod
    def from_hint(cls, envelope: dict, limit: int) -> RequestReadiness | None:
        index = last_fetch_index(envelope)
        if index is None:
            return None
        payload = envelope["actions"][index]["payload"]
        hashes = payload["block_hashes"]
        if len(hashes) > limit:
            raise BufferError("request hint key budget exceeded")
        return cls(payload["source_control_endpoint"], hashes)

    def __init__(self, endpoint: str, hashes: list[int]) -> None:
        self._endpoint = endpoint
        self._hashes = frozenset(hashes)
        self._sources: dict[int, tuple[_Writer, float]] = {}
        self.revision = 0

    def allows(self, router_hash: int) -> bool:
        return router_hash in self._hashes

    def deadline(
        self,
        status: str,
        evidence: dict | None,
        *,
        owner: int | None,
        width: int,
        now: float,
        max_age: float,
    ) -> float | None:
        """Return the earliest expiry or None to retry. No owner means all slices."""
        if evidence is None:
            return None
        if not isinstance(evidence, dict) or status not in ("FETCHABLE", "MISS"):
            raise ValueError("Invalid Guard observation")
        if owner is None:
            parts = evidence.get("ranks")
            if not isinstance(parts, list) or len(parts) != width or not parts:
                raise ValueError("Incomplete TP observation set")
        elif 0 <= owner < width:
            parts = (evidence,)
        else:
            raise ValueError("Invalid Guard owner")
        deadline = math.inf
        for rank, part in enumerate(parts, owner or 0):
            if part is None:
                if status == "MISS":
                    continue
                return None
            if not isinstance(part, dict) or part.get("status") != status:
                raise ValueError("Invalid observation status")
            window = msgspec.convert(part, type=_Window)
            seen, until = window.observed_at_monotonic, window.valid_until_monotonic
            if not -math.inf < seen <= until < math.inf or seen > now:
                raise ValueError("Invalid confirmed observation clock")
            deadline = min(deadline, until, seen + max_age)
            if deadline <= now:
                return None
            if status == "MISS" and part.get("source_incarnation") is None:
                continue  # A timeout has no writer.
            gen = part.get("residency_generation")
            if status == "FETCHABLE" and (type(gen) is not int or gen < 1):
                raise ValueError("Missing residency generation")
            writer = msgspec.convert(part, type=_Writer)
            if writer.source_endpoint != self._endpoint:
                raise ValueError("Confirmed observation source differs from hint")
            old, latest = self._sources.get(rank, (None, -1.0))
            if old is not None and old != writer:
                same_peer = old.source_incarnation == writer.source_incarnation
                older = writer.source_progress_epoch < old.source_progress_epoch
                if seen <= latest or (same_peer and older):
                    return None
                self.revision += 1
            self._sources[rank] = writer, max(seen, latest)
        return deadline if deadline < math.inf else None
