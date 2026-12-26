# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Validate request-scoped peer confirmations across process boundaries."""

from __future__ import annotations

import math

from .partition import last_fetch_index


def merge_evidence(status: str, parts: list, *, sharded: bool) -> dict | None:
    """Require all source slices for a read. One confirmed miss is sufficient."""
    if status not in ("FETCHABLE", "MISS"):
        return None
    matching = [p if p and p.get("status") == status else None for p in parts]
    if not sharded:
        (proof,) = matching
        return proof
    if all(matching) or (status == "MISS" and any(matching)):
        return {"ranks": matching}
    return None


class RequestReadiness:
    """One request's remote read scope and most recent source identities.

    A scheduler may cache a positive answer only until the returned deadline.
    The worker still obtains a new reader claim on delivery. No GPU state or
    framework key format is required here.
    """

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
        self._sources: dict[int, tuple[tuple, float]] = {}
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
        """Return the earliest valid expiry, or None to retry.

        Set owner to None when all shards supply a slice. If revision changes,
        discard cached answers for the affected owner, including pending ones.
        """
        if evidence is None:
            return None
        if not isinstance(evidence, dict) or status not in ("FETCHABLE", "MISS"):
            raise ValueError("Invalid Guard observation")
        if owner is None:
            parts = evidence.get("ranks")
            if not isinstance(parts, list) or len(parts) != width or not parts:
                raise ValueError("Incomplete TP observation set")
            ranks = enumerate(parts)
        else:
            if not 0 <= owner < width:
                raise ValueError("Invalid Guard owner")
            ranks = ((owner, evidence),)
        deadline = math.inf
        for rank, part in ranks:
            if part is None and status == "MISS":
                continue
            if part is None:
                return None
            if not isinstance(part, dict):
                raise ValueError("Invalid Guard observation")
            observed = part.get("observed_at_monotonic")
            until = part.get("valid_until_monotonic")
            if (
                any(
                    type(t) not in (int, float) or not math.isfinite(t)
                    for t in (observed, until)
                )
                or until < observed
                or observed > now
                or part.get("status") != status
            ):
                raise ValueError("Invalid confirmed observation clock/status")
            deadline = min(deadline, until, observed + max_age)
            if deadline <= now:
                return None
            if status == "MISS" and part.get("source_incarnation") is None:
                continue  # Deadline misses have no source identity.
            if not self._accept_source(rank, part, observed):
                return None
        return deadline if math.isfinite(deadline) else None

    def _accept_source(self, rank: int, proof: dict, observed: float) -> bool:
        epoch = proof.get("source_progress_epoch")
        generation = proof.get("residency_generation")
        source = (
            proof.get("request_generation"),
            proof.get("source_endpoint"),
            proof.get("source_incarnation"),
            epoch,
        )
        if (
            any(not isinstance(s, str) or not s for s in source[:3])
            or type(epoch) is not int
            or epoch < 0
            or (
                proof["status"] != "MISS"
                and (type(generation) is not int or generation <= 0)
            )
        ):
            raise ValueError("Invalid confirmed observation identity")
        if self._endpoint != source[1]:
            raise ValueError("Confirmed observation source differs from hint")
        old, latest = self._sources.get(rank, (None, -1.0))
        if old and old != source:
            if observed <= latest or (source[1:3] == old[1:3] and epoch < old[3]):
                return False
            self.revision += 1
        self._sources[rank] = source, max(latest, observed)
        return True
