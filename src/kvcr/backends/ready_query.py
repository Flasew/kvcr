# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Bounded metadata observations. READY snapshots are never read leases.

Caller and progress share only this lock, never the caller's state lock. All
wire I/O and source index inspection run on progress. No native operation IDs,
reader claims, framework callbacks or policy accounting are used here.
"""

import logging
import math
import threading
import uuid
from collections import OrderedDict, deque
from collections.abc import Collection
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Annotated, Literal

import msgspec

from ..types import BlockKey, CacheTier, QueryStatus

if TYPE_CHECKING:
    from ..runtime.progress import _KVCRProgress
    from .remote_fw_dram import _RemoteFWDram

logger = logging.getLogger(__name__)

BATCH = 256
FRAME_KEY_BYTES = 65536
CONCURRENT = 16
BUDGET = 16
MAX_REQUESTS = 128
MAX_REQUEST_KEYS = 524288
MAX_KEYS = 72 * MAX_REQUEST_KEYS
# Even single-key calls can queue without treating temporary wire capacity as
# a model-request error. Logical keys bound memory; only 16 frames can fly.
MAX_QUEUED = MAX_KEYS
MAX_INCOMING = 256
LIFETIME = 5.0
OBSERVATION_TTL = 5.0
RETRY = 0.01


_Identity = Annotated[str, msgspec.Meta(min_length=1, max_length=128)]
_Epoch = Annotated[int, msgspec.Meta(ge=0)]
_Key = Annotated[bytes, msgspec.Meta(min_length=1, max_length=4096)]
_Pool = tuple[
    Annotated[str, msgspec.Meta(max_length=256)], Annotated[int, msgspec.Meta(gt=0)]
]


class _ReadyFrame(msgspec.Struct, kw_only=True):
    """No native handles, agent metadata, or region maps on this path."""

    sender_control_endpoint: Annotated[str, msgspec.Meta(min_length=1, max_length=1024)]
    sender_incarnation: _Identity
    probe_id: _Identity
    request_generation: _Identity
    keys: Annotated[tuple[_Key, ...], msgspec.Meta(min_length=1, max_length=BATCH)]
    # Opaque on the source. Only the target uses its own monotonic clock.
    deadline: float


class _ReadyProbe(_ReadyFrame, tag="ready_probe"):
    remaining_timeout_ms: Annotated[float, msgspec.Meta(gt=0, le=LIFETIME * 1000)]
    source_incarnation: _Identity | None
    source_progress_epoch: _Epoch
    pool_layouts: Annotated[list[_Pool], msgspec.Meta(min_length=1, max_length=256)]


class _ReadyProbeReply(_ReadyFrame, tag="ready_probe_reply"):
    requested_incarnation: _Identity | None
    requested_epoch: _Epoch
    sender_progress_epoch: _Epoch
    state: Literal["stale", "busy", "unavailable", "ready"]
    ready: Annotated[list[bool], msgspec.Meta(max_length=BATCH)]
    generations: Annotated[
        list[Annotated[int, msgspec.Meta(gt=0)] | None], msgspec.Meta(max_length=BATCH)
    ]
    export_sequence: _Epoch | None


@dataclass(slots=True)
class _Observation:
    deadline: float
    ready: bool | None = None
    metadata: dict | None = None
    expires: float = 0


@dataclass(slots=True)
class _Request:
    endpoint: str
    generation: str = field(default_factory=lambda: uuid.uuid4().hex)
    observations: dict[BlockKey, _Observation] = field(default_factory=dict)


@dataclass(slots=True)
class _Probe:
    request_id: str
    generation: str
    endpoint: str
    keys: tuple[BlockKey, ...]
    deadline: float
    probe_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    incarnation: str | None = None
    epoch: int = 0
    retry_at: float = 0


class ReadyQueries:
    def __init__(self, backend: "_RemoteFWDram") -> None:
        self.backend = backend
        self.lock = threading.RLock()
        self.requests: OrderedDict[str, _Request] = OrderedDict()
        self.queued: deque[_Probe] = deque()
        self.active: OrderedDict[str, _Probe] = OrderedDict()
        self.incoming: deque[_ReadyProbe | _ReadyProbeReply] = deque()
        self.peers: dict[str, tuple[str, int, str | None]] = {}
        self.key_count = 0
        self.closed = False
        self._last_poll: float | None = None
        self._epoch = 0
        self._stalled = False

    def needs_progress_poll(self) -> bool:
        return bool(self.queued or self.active or self.incoming)

    def discard(self, request_id: str) -> None:
        with self.lock:
            request = self.requests.pop(request_id, None)
            if request is None:
                return
            self.key_count -= len(request.observations)
            if not any(r.endpoint == request.endpoint for r in self.requests.values()):
                self.peers.pop(request.endpoint, None)
            self.queued = deque(p for p in self.queued if p.request_id != request_id)
            self.active = OrderedDict(
                (i, p) for i, p in self.active.items() if p.request_id != request_id
            )

    def close(self) -> None:
        with self.lock:
            self.closed = True
            self.requests.clear()
            self.queued.clear()
            self.active.clear()
            self.incoming.clear()
            self.peers.clear()
            self.key_count = 0

    def _now(self) -> float:
        return self.backend._kvcr._clock()

    def _current(self, request: _Request, observation: _Observation) -> bool:
        metadata = observation.metadata
        if metadata is None:
            return True
        if metadata["request_generation"] != request.generation:
            return False
        if metadata.get("source_incarnation") is None:
            return True
        return self._peer(request.endpoint) == (
            metadata["source_incarnation"],
            metadata["source_progress_epoch"],
        )

    def _peer(self, endpoint: str) -> tuple[str | None, int]:
        d = self.backend._dangling_ops
        native = d.sources.get(endpoint)
        cached = self.peers.get(endpoint)
        if cached is None:
            return native, 0
        incarnation, epoch, native_at_observation = cached
        if (
            native is not None
            and native != native_at_observation
            and native != incarnation
        ):
            self.peers.pop(endpoint, None)
            return native, 0
        return incarnation, epoch

    def native_ack(self, endpoint: str, incarnation: str) -> None:
        """Called under lock before progress updates the native source map."""
        if self._peer(endpoint)[0] != incarnation:
            self._reset_peer(endpoint)

    def native_refusal(self, endpoint: str, refused: str | None) -> None:
        """Fence a refused source without losing a later peer's confirmation."""
        if self._peer(endpoint)[0] == refused or (
            refused is None and endpoint not in self.backend._dangling_ops.sources
        ):
            self._reset_peer(endpoint)

    def _reset_peer(self, endpoint: str) -> None:
        # Rotate per-request generations instead of scanning every key. Even a
        # later return to the same incarnation must provide fresh proof.
        self.peers.pop(endpoint, None)
        for request in self.requests.values():
            if request.endpoint == endpoint:
                request.generation = uuid.uuid4().hex
        for probe in self.active.values():
            if probe.endpoint == endpoint:
                probe.generation = self.requests[probe.request_id].generation
                probe.incarnation = None
                probe.epoch = 0
                probe.retry_at = 0  # Preserve the original admission deadline.

    def _remember_peer(self, endpoint: str, incarnation: str, epoch: int) -> None:
        # Bound metadata-only peer knowledge by live requests. Never grow native
        # peer maps or modify accepted writes, registrations, routes or fences.
        self.peers[endpoint] = (
            incarnation,
            epoch,
            self.backend._dangling_ops.sources.get(endpoint),
        )

    def query(
        self,
        keys: Collection[BlockKey],
        request_id: str,
        endpoint: str,
        timeout_ms: int,
    ) -> list[tuple[QueryStatus, CacheTier | None]]:
        with self.lock:
            if self.closed:
                return [(QueryStatus.MISS, None)] * len(keys)
            now = self._now()
            request = self.requests.get(request_id)
            if request is None:
                # Reclaim only wholly expired, settled request state. Pending
                # work retains its original deadline and is never displaced.
                for old_id, old in tuple(self.requests.items()):
                    if old.observations and all(
                        o.ready is not None and o.expires <= now
                        for o in old.observations.values()
                    ):
                        self.discard(old_id)
                if len(self.requests) >= MAX_REQUESTS:
                    raise BufferError("READY query request bound exceeded")
                request = _Request(endpoint)
            if request.endpoint != endpoint:
                raise ValueError(
                    "READY query endpoint changed without hint invalidation"
                )
            for key in keys:
                o = request.observations.get(key)
                if (
                    o is not None
                    and o.ready is not None
                    and not self._current(request, o)
                ):
                    o.expires = now
            new = tuple(
                dict.fromkeys(
                    k
                    for k in keys
                    if k not in request.observations
                    or (
                        request.observations[k].ready is not None
                        and request.observations[k].expires <= now
                    )
                )
            )
            added = sum(k not in request.observations for k in new)
            if (
                len(request.observations) + added > MAX_REQUEST_KEYS
                or self.key_count + added > MAX_KEYS
            ):
                raise BufferError("READY query key/queue bound exceeded")
            deadline = now + min(timeout_ms / 1000, LIFETIME)
            batches, batch, size = [], [], 0
            for key in new:
                if len(batch) == BATCH or size + len(key) > FRAME_KEY_BYTES:
                    batches.append(tuple(batch))
                    batch, size = [], 0
                batch.append(key)
                size += len(key)
            if batch:
                batches.append(tuple(batch))
            if len(self.queued) + len(batches) > MAX_QUEUED:
                raise BufferError("READY query key/queue bound exceeded")
            # Admit only after checking every bound. A rejected request cannot
            # consume a slot or leave partially visible observations.
            self.requests[request_id] = request
            for batch in batches:
                self.queued.append(
                    _Probe(request_id, request.generation, endpoint, batch, deadline)
                )
                for key in batch:
                    request.observations[key] = _Observation(deadline)
            self.key_count += added
            if batches:
                self.backend._kvcr._progress._signal_wake()
            result = []
            for key in keys:
                observation = request.observations[key]
                if observation.ready is None and now >= observation.deadline:
                    self._finish(request, key, False, now, reason="deadline")
                if observation.ready is None:
                    result.append((QueryStatus.FETCHING, CacheTier.REMOTE_G2))
                else:
                    result.append(
                        (QueryStatus.FETCHABLE, CacheTier.REMOTE_G2)
                        if observation.ready
                        else (QueryStatus.MISS, None)
                    )
            return result

    def observations(
        self, keys: Collection[BlockKey], request_id: str
    ) -> list[dict | None]:
        with self.lock:
            request = self.requests.get(request_id)
            now = self._now()
            return [
                dict(o.metadata)
                if request
                and (o := request.observations.get(key))
                and o.metadata is not None
                and o.expires > now
                and self._current(request, o)
                else None
                for key in keys
            ]

    def _finish(self, request, key, ready, now, *, expected_deadline=None, **metadata):
        o = request.observations.get(key)
        if (
            o is None
            or o.ready is not None
            or (expected_deadline is not None and o.deadline != expected_deadline)
        ):
            return
        o.ready = ready
        # The pending deadline and observation lifetime are separate. The latter
        # starts only on receipt and is NEVER extended by cache reads/requeries.
        o.expires = now + OBSERVATION_TTL
        o.metadata = dict(
            request_generation=request.generation,
            source_endpoint=request.endpoint,
            observed_at_monotonic=now,
            valid_until_monotonic=o.expires,
            status="FETCHABLE" if ready else "MISS",
            **metadata,
        )

    def receive(self, payload: _ReadyProbe | _ReadyProbeReply) -> None:
        # The typed decoder already bounds each field and drops unknown fields.
        if sum(map(len, payload.keys)) > FRAME_KEY_BYTES or not math.isfinite(
            payload.deadline
        ):
            return
        with self.lock:
            if not self.closed and len(self.incoming) < MAX_INCOMING:
                self.incoming.append(payload)

    def poll(self, progress: "_KVCRProgress") -> bool:
        """Run on progress. Never hold the observation lock across control I/O."""
        now = self._now()
        b = self.backend
        if (
            self._last_poll is not None
            and (now - self._last_poll) * 1000 >= b._kvcr.config.operation_timeout_ms
        ):
            # No pre-stall probe can prove availability in this new epoch.
            # Pending native writes have their own recovery path. Suppress
            # READY until they have drained.
            self._epoch += 1
            self._stalled = True
        self._last_poll = now
        if self._stalled:
            self._stalled = any(
                status.submitted for status in b._dangling_ops.source_writes.values()
            )
        if not self.needs_progress_poll():
            return False
        control = b._control
        own_endpoint = control.endpoint if control is not None else None
        outgoing: list[tuple[str, _ReadyProbe | _ReadyProbeReply]] = []
        with self.lock:
            if self.closed:
                return False
            work = False
            for _ in range(min(BUDGET, len(self.incoming))):
                payload = self.incoming.popleft()
                if isinstance(payload, _ReadyProbe):
                    if own_endpoint and not progress._stop_requested:
                        outgoing.append(
                            (
                                payload.sender_control_endpoint,
                                self._answer(payload, own_endpoint),
                            )
                        )
                else:
                    self._reply(payload)
                work = True
            for _ in range(min(BUDGET, len(self.queued))):
                if len(self.active) >= CONCURRENT:
                    break
                p = self.queued.popleft()
                # Queued probes have never been on the wire. A native peer
                # transition may have rotated their generation since admission.
                p.generation = self.requests[p.request_id].generation
                self.active[p.probe_id] = p
            now = self._now()
            for probe_id, p in tuple(self.active.items()):
                request = self.requests.get(p.request_id)
                if request is None or request.generation != p.generation:
                    self.active.pop(probe_id)
                    continue
                if now >= p.deadline or progress._stop_requested or not own_endpoint:
                    for key in p.keys:
                        self._finish(
                            request,
                            key,
                            False,
                            now,
                            expected_deadline=p.deadline,
                            reason="deadline"
                            if now >= p.deadline
                            else "source_unavailable",
                        )
                    self.active.pop(probe_id)
                    work = True
                    continue
                if now < p.retry_at:
                    continue
                p.retry_at = now + RETRY
                incarnation, epoch = self._peer(p.endpoint)
                if p.incarnation is not None and incarnation != p.incarnation:
                    for key in p.keys:
                        self._finish(
                            request,
                            key,
                            False,
                            now,
                            expected_deadline=p.deadline,
                            reason="source_changed",
                        )
                    self.active.pop(probe_id)
                    continue
                p.incarnation = incarnation
                p.epoch = epoch
                outgoing.append(
                    (
                        p.endpoint,
                        _ReadyProbe(
                            sender_control_endpoint=own_endpoint,
                            sender_incarnation=b._dangling_ops.incarnation,
                            probe_id=p.probe_id,
                            request_generation=p.generation,
                            keys=p.keys,
                            deadline=p.deadline,
                            remaining_timeout_ms=min(LIFETIME, p.deadline - now) * 1000,
                            source_incarnation=p.incarnation,
                            source_progress_epoch=p.epoch,
                            pool_layouts=b._kvcr.pool_layouts,
                        ),
                    )
                )
                work = True
        # This path may retry a dropped packet. It never invalidates a native
        # peer, changes a route, or acknowledges a native write.
        for endpoint, payload in outgoing:
            try:
                send = getattr(control, "send_observation", control.send)
                send(endpoint, msgspec.msgpack.encode(payload))
            except Exception:
                logger.debug("KVCR READY send failed to %s", endpoint, exc_info=True)
        return work

    def _answer(self, payload: _ReadyProbe, own_endpoint: str) -> _ReadyProbeReply:
        b = self.backend
        keys = payload.keys
        response = _ReadyProbeReply(
            sender_control_endpoint=own_endpoint,
            sender_incarnation=b._dangling_ops.incarnation,
            probe_id=payload.probe_id,
            request_generation=payload.request_generation,
            keys=keys,
            deadline=payload.deadline,
            requested_epoch=payload.source_progress_epoch,
            requested_incarnation=payload.source_incarnation,
            sender_progress_epoch=self._epoch,
            state="unavailable",
            ready=[False] * len(keys),
            generations=[None] * len(keys),
            export_sequence=None,
        )
        if (
            payload.source_incarnation != b._dangling_ops.incarnation
            or payload.source_progress_epoch != self._epoch
        ):
            response.state = "stale"
        elif (
            not self._stalled
            and not b._framework_pinning
            and b._kvcr._local_dram is not None
            and payload.pool_layouts == b._kvcr.pool_layouts
        ):
            snapshot = b._kvcr._local_dram._pools.probe_export_subset(
                keys, tuple(name for name, _ in payload.pool_layouts)
            )
            if snapshot is None:
                response.state = "busy"
            else:
                response.state = "ready"
                response.ready, response.generations, response.export_sequence = (
                    snapshot
                )
        return response

    def _reply(self, payload: _ReadyProbeReply) -> None:
        p = self.active.get(payload.probe_id)
        if p is None:
            return
        request = self.requests.get(p.request_id)
        now = self._now()
        if (
            request is None
            or request.generation != p.generation
            or now >= p.deadline
            or payload.sender_control_endpoint != p.endpoint
            or payload.request_generation != p.generation
            or payload.keys != p.keys
            or payload.deadline != p.deadline
            or payload.requested_incarnation != p.incarnation
            or payload.requested_epoch != p.epoch
        ):
            return
        incarnation, epoch = payload.sender_incarnation, payload.sender_progress_epoch
        current, current_epoch = self._peer(p.endpoint)
        if current not in (None, p.incarnation, incarnation):
            return
        if current == incarnation and epoch < current_epoch:
            return
        if payload.state == "stale":
            # Discovery cannot authorize a key. Bind a fresh challenge to
            # exactly this source and epoch on the ORIGINAL deadline.
            self._remember_peer(p.endpoint, incarnation, epoch)
            p.incarnation = incarnation
            p.epoch = epoch
            p.retry_at = 0
            return
        if (
            incarnation != p.incarnation
            or epoch != p.epoch
            or (incarnation, epoch) != (current, current_epoch)
            or payload.state == "busy"
        ):
            return
        flags, generations, sequence = (
            payload.ready,
            payload.generations,
            payload.export_sequence,
        )
        if (
            len(flags) != len(p.keys)
            or len(generations) != len(p.keys)
            or any(flag != (g is not None) for flag, g in zip(flags, generations))
            or (
                payload.state == "ready"
                and (
                    sequence is None
                    or any(g is not None and g > sequence for g in generations)
                )
            )
            or (payload.state == "unavailable" and any(flags))
        ):
            return
        for key, flag, generation in zip(p.keys, flags, generations):
            self._finish(
                request,
                key,
                flag,
                now,
                expected_deadline=p.deadline,
                source_incarnation=p.incarnation,
                source_progress_epoch=epoch,
                export_sequence=sequence,
                residency_generation=generation,
                reason="ready"
                if flag
                else (
                    "source_absent_or_incompatible"
                    if payload.state == "ready"
                    else "source_unavailable"
                ),
            )
        self.active.pop(payload.probe_id)
