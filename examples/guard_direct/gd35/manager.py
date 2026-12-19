# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Metadata-only scheduler manager. The worker/Guard owns storage and READY."""

import logging
import math
import os
from dataclasses import dataclass, field
from itertools import islice
from time import monotonic
from typing import Any

import msgspec
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.metrics import (
    OffloadingConnectorStats,
)
from vllm.v1.kv_offload.base import (
    LookupResult,
    Medium,
    OffloadingEvent,
    OffloadingManager,
    PrepareStoreOutput,
    RequestOffloadingContext,
    StoreTrigger,
)
from vllm.v1.metrics.cache_hit_source import CacheHitSource

from .distributed import deadline
from .hint_scope import HintScope, validate_hint_block_size
from .metrics import (
    METADATA_KEYS,
    METADATA_QUERIES,
    RECEIVE_FAILURES,
    STORE_OFFERED,
    STORE_SKIPPED,
    STORE_UNSETTLED,
    add_rows,
)
from .ownership import low_owner
from .protocol import DirectSpec
from .tp import RankQuorum

logger = logging.getLogger(__name__)


@dataclass
class _RequestState:
    statuses: dict[bytes, tuple[str, str | None]] = field(default_factory=dict)
    # A confirmed miss commits this request to local compute for that key.
    misses: set[bytes] = field(default_factory=set)
    queued: dict[bytes, None] = field(default_factory=dict)
    inflight: set[bytes] = field(default_factory=set)
    # Subset of inflight whose authorization changed after submission.
    deferred_requery: set[bytes] = field(default_factory=set)
    touched: dict[bytes, None] = field(default_factory=dict)
    # Exact union of the four live key containers; never a lifetime history.
    known: set[bytes] = field(default_factory=set)
    hint: dict[str, Any] | None = None
    hint_pending: bool = False
    hint_scope: HintScope | None = None
    load_failed: bool = False
    observations_expire_at: float = 0.0
    rank_identities: dict = field(default_factory=dict)
    remote_identity: tuple | None = None
    remote_observed_at: float = -1.0
    fast_granted: set = field(default_factory=set)
    fast_keys: int = 0
    ready_eligible: bool = False
    ready_sent: bool = False
    ready_keys: int = 0
    ready_cutoffs: int = 0
    ready_refresh: int = 0
    ready_loads: int = 0
    fast_expired: int = 0
    early: object = None
    recheck_ahead: bool = False


class DirectGuardManager(OffloadingManager):
    def __init__(self, config, *, client=None, clock=None):
        self.config = config
        extra = config.extra_config
        validate_hint_block_size(config)
        self._query_ahead = os.getenv("D35_QUERY_AHEAD") == "1"
        self._arrival_hint = os.getenv("D35_ARRIVAL_HINT") == "1"
        if self._arrival_hint and (
            self._query_ahead or os.getenv("D35_PUBLISHED_LOOKUP") != "1"
        ):
            raise ValueError(
                "D35_ARRIVAL_HINT needs D35_PUBLISHED_LOOKUP without D35_QUERY_AHEAD"
            )
        ttl_ms = extra.get("metadata_status_ttl_ms", 5000)
        if type(ttl_ms) is not int or not 1 <= ttl_ms <= 5000:
            raise ValueError("metadata_status_ttl_ms must be an integer in [1, 5000]")
        self._status_ttl = ttl_ms / 1000
        self._clock = clock if clock is not None else monotonic
        self._max_requests = int(extra.get("metadata_max_requests", 4096))
        self._max_keys = int(extra.get("metadata_max_keys_per_request", 65536))
        self._query_batch_keys = int(extra.get("metadata_query_batch_keys", 32768))
        if not 1 <= self._query_batch_keys <= 65536:
            raise ValueError("metadata_query_batch_keys must be in [1, 65536]")
        if min(self._max_requests, self._max_keys) <= 0:
            raise ValueError("metadata bounds must be positive")
        self._client = (
            client
            if client is not None
            else RankQuorum(
                config, max_pending=int(extra.get("metadata_max_pending", 1024))
            )
        )
        self._requests: dict[str, _RequestState] = {}
        self._queries: dict[
            int, tuple[str, _RequestState, tuple[bytes, ...], int, float, int]
        ] = {}
        self._controls: set[int] = set()
        self._finishes: dict[str, None] = {}
        self._poll_id: int | None = None
        self._epoch = 0
        self._events: list[OffloadingEvent] = []
        self._stats = OffloadingConnectorStats()
        self._telemetry = bool(extra.get("enable_telemetry", False))
        # Inventory events are emitted only after the local Guard owns READY
        # data.  A request without a router fetch hint cannot have a remote
        # source, so querying absent keys only burns scheduler/Guard CPU.
        self._inventory_gate = bool(extra.get("metadata_inventory_gate", False))
        self._local_ready: set[bytes] = set()
        self._post_store_poll = False
        self._skip_ready = self._inventory_gate and extra.get(
            "direct_skip_ready", False
        )
        self._active_stores = 0
        self._store_poll_id: int | None = None
        self._store_candidates: list[set[bytes]] | None = None
        self._peer_slots = None
        if os.getenv("D35_SKIP_STORES") == "1":
            if not (
                os.getenv("D35_ROLE") == "agg"
                and os.getenv("D35_N196") == "prefetch"
                and os.getenv("D35_FAMILY") == extra.get("d35_family") == "glm53"
                and not any(
                    os.getenv(k) for k in ("D35_ACTIONS", "D35_MOVES", "D35_RETENTION")
                )
                and self._skip_ready
                and config.enable_kv_cache_events
                and config.parallel.world_size == config.parallel.tp_size == 4
                and extra.get("opportunistic_query") is False
                and extra.get("cpu_bytes_to_use") == 0
                and extra.get("d35_group_id") == 0
                and [(g.group_id, g.tokens_per_block) for g in config.groups]
                == [(0, 64)]
                and config.cache.blocks_per_chunk == 1
                and type(self._client) is RankQuorum
                and self._client.single
                and self._client.full_mask == 15
            ):
                raise ValueError(
                    "D35_SKIP_STORES needs aggregate GLM-5.3 TP4 single-copy prefetch"
                )
            # PackedLayout validates one tensor per rank with at most this
            # many bytes per row. Keep a lower bound on each owner's slots.
            self._store_limit = (
                extra["guard_pool_bytes"] // config.worker_kv_bytes_per_block
            )
            self._store_candidates = [set() for _ in range(4)]
            if self._client.owner is low_owner:
                self._peer_slots = [0] * 4
        self._closed = False
        from .fast_local import FastInventory
        from .sender import Sender

        self._fast_local = FastInventory(self, RankQuorum)
        from .early_local import EarlyLocal

        self._early = EarlyLocal(self)
        self._drain_before_lookup = self._early.probe_all
        from .ready_local import PublishedLocal

        self._ready = PublishedLocal(self)
        self._sender = Sender() if "d35_family" in extra else None
        if self._query_ahead and not (
            self._early.probe_all
            and self._sender is not None
            and os.getenv("D35_FAMILY") == extra["d35_family"] == "glm53"
            and extra.get("opportunistic_query") is False
            and extra.get("d35_group_id") == 0
            and config.parallel.world_size == config.parallel.tp_size == 4
            and [(g.group_id, g.tokens_per_block) for g in config.groups] == [(0, 64)]
        ):
            raise ValueError("D35_QUERY_AHEAD requires the pinned GLM TP4 probe")

        self._quiet_ok = False
        self._notices = None
        if os.getenv("D35_QUIET_POLL") == "1":
            if (
                self._store_candidates is None
                or not self._client._bounded_drain
                or os.getenv("D35_IDLE_STORE") != "1"
            ):
                raise ValueError("Quiet polling requires the bounded idle GLM stack")
            from .protocol import PollHints

            self._notices = PollHints(config)

    def _state(self, request_id: str) -> _RequestState:
        if self._closed:
            raise RuntimeError("direct manager is closed")
        state = self._requests.get(request_id)
        if state is None:
            if len(self._requests) >= self._max_requests:
                raise BufferError("direct metadata request bound exceeded")
            self._requests[request_id] = state = _RequestState()
        return state

    @staticmethod
    def _forget_unused(state, keys):
        for key in keys:
            if (
                key not in state.statuses
                and key not in state.misses
                and key not in state.queued
                and key not in state.inflight
                and key not in state.touched
            ):
                state.known.discard(key)
                if state.hint_scope is not None:
                    state.hint_scope.release((key,))

    def _charge_stores(self, keys=(), *, peer_hashes=()):
        # Monotone bound for a fresh Guard. Count unpublished offers too.
        # resolve_hashes rejects ambiguous source hashes. With low-byte
        # placement, every matching full key is on the same rank, so a
        # broadcast can allocate at most one slot there per hash. Charge
        # every occurrence even on a dropped send or later publication.
        candidates = self._store_candidates
        assert candidates is not None
        for key in keys:
            candidates[self._client.owner(key)].add(key)
        if self._peer_slots is None:
            # The default first-byte owner is absent from router hashes.
            self._store_limit -= len(peer_hashes)
            largest = max(map(len, candidates))
        else:
            for h in peer_hashes:
                self._peer_slots[h & 3] += 1
            largest = max(
                len(c) + self._peer_slots[i] for i, c in enumerate(candidates)
            )
        if largest >= self._store_limit:
            self._store_candidates = None

    def _ensure_hint(self, state, req_context):
        if state.hint is None and req_context.kv_hints is not None:
            hint = msgspec.to_builtins(req_context.kv_hints)
            scope = HintScope.create(self.config, hint, self._max_keys)
            state.hint, state.hint_scope = hint, scope
            if self._ready.out is not None:
                self._ready.register(self, state)
            if self._sender is not None:
                if self._store_candidates is not None:
                    (action,) = hint["actions"]
                    if action["action_type"] == "kv.fetch":
                        self._charge_stores(
                            peer_hashes=action["payload"]["block_hashes"]
                        )
                    else:
                        self._store_candidates = None
                self._sender.on_hint(req_context.req_id, hint)
            state.hint_pending = True

    def _expire_observations(self, state):
        # One conservative deadline for the whole request cache. Adding a
        # response can shorten it, never extend older observations. Reclaim
        # keys only once per expiration, not by scanning on every lookup.
        if state.statuses and self._clock() >= state.observations_expire_at:
            keys = tuple(state.statuses)
            state.statuses.clear()
            state.fast_granted.clear()
            state.observations_expire_at = 0.0
            self._forget_unused(state, keys)

    def _remote_observation_deadline(
        self, state, proof, status, expires_at, current_keys
    ):
        if self._sender is None:
            return self._shard_deadline(state, proof, status, expires_at, current_keys)
        return deadline(
            self._shard_deadline, state, proof, status, expires_at, current_keys
        )

    def _shard_deadline(self, state, proof, status, expires_at, current_keys):
        # Both clocks are the same target host's monotonic clock. Never use a
        # remote host timestamp or restart a lifetime when IPC replies drain.
        if proof is None:
            return None
        observed, valid_until = (
            proof.get(name)
            for name in ("observed_at_monotonic", "valid_until_monotonic")
        )
        if (
            any(
                type(v) not in (int, float) or not math.isfinite(v)
                for v in (observed, valid_until)
            )
            or valid_until < observed
            or observed > self._clock()
            or proof.get("status") != status
        ):
            raise ValueError("invalid confirmed observation clock/status")
        deadline = min(expires_at, valid_until, observed + self._status_ttl)
        if deadline <= self._clock():
            return None
        if status == "MISS" and proof.get("source_incarnation") is None:
            return deadline  # A bounded timeout observation has no peer identity.
        identity = tuple(
            proof.get(name)
            for name in (
                "request_generation",
                "source_endpoint",
                "source_incarnation",
                "source_progress_epoch",
            )
        )
        if (
            any(not isinstance(v, str) or not v for v in identity[:3])
            or type(identity[3]) is not int
            or identity[3] < 0
            or (
                status != "MISS"
                and (
                    type(proof.get("residency_generation")) is not int
                    or proof["residency_generation"] <= 0
                )
            )
        ):
            raise ValueError("invalid confirmed observation identity")
        if state.hint_scope is not None:
            scope = state.hint_scope
            expected = scope.original["actions"][scope.action_index]["payload"][
                "source_control_endpoint"
            ]
            if identity[1] != expected:
                raise ValueError("confirmed observation source differs from hint")
        if state.remote_identity is not None and identity != state.remote_identity:
            if observed <= state.remote_observed_at or (
                identity[1:3] == state.remote_identity[1:3]
                and identity[3] < state.remote_identity[3]
            ):
                return None  # Late observation cannot roll ownership backward.
            for key in tuple(state.misses):
                state.misses.remove(key)
                if key not in state.inflight and key not in current_keys:
                    state.queued[key] = None
            for key, pair in tuple(state.statuses.items()):
                if pair[1] == "REMOTE_G2" or pair[0] == "MISS":
                    del state.statuses[key]
                    if key not in state.inflight and key not in current_keys:
                        state.queued[key] = None
            state.deferred_requery.update(state.inflight)
        state.remote_identity = identity
        state.remote_observed_at = max(state.remote_observed_at, observed)
        return deadline

    def lookup(self, key, req_context):
        # Collect replies that arrived during model execution before making
        # the first decision. Never split a prefix walk with an extra drain.
        if self._drain_before_lookup:
            self._drain_before_lookup = False
            self._drain()
        state = self._state(req_context.req_id)
        if state.early is not None and state.early.first_lookup is None:
            state.early.first_lookup = self._clock()
        if state.load_failed:
            return LookupResult.MISS
        if key in state.misses:
            return LookupResult.MISS
        self._expire_observations(state)
        if key not in state.known and len(state.known) >= self._max_keys:
            raise BufferError("direct metadata key bound exceeded")
        self._ensure_hint(state, req_context)
        if self._inventory_gate and state.hint is None and key not in self._local_ready:
            return LookupResult.MISS
        if state.hint_scope is not None:
            state.hint_scope.observe(key, req_context.get_offload_key_position(key))
        if state.early is not None and self._early.book(self, state, key, req_context):
            return LookupResult.HIT
        if self._fast_local.active and self._fast_local.book(self, state, key):
            return LookupResult.HIT
        if state.ready_eligible:
            decision = self._ready.decide(self, state, key)
            if decision is not None:
                return LookupResult.HIT if decision else LookupResult.MISS
        observed = state.statuses.get(key)
        if observed is not None:
            status, _ = observed
            if status in ("HIT", "FETCHABLE"):
                if (
                    observed[1] == "REMOTE_G2"
                    and state.hint_scope is not None
                    and not state.hint_scope.allows(key)
                ):
                    state.statuses[key] = ("MISS", None)
                    return LookupResult.MISS
                return LookupResult.HIT
            if status == "MISS":
                # An early suffix miss cannot mask a subsequent publication.
                if not (self._query_ahead and key in self._local_ready):
                    return LookupResult.MISS
                del state.statuses[key]
            # FETCHING is transient: never make it a permanent local RETRY.
        if key not in state.queued and key not in state.inflight:
            if key not in state.known and len(state.known) >= self._max_keys:
                raise BufferError("direct metadata key bound exceeded")
            state.known.add(key)
            state.queued[key] = None
        if state.early is not None:
            state.early.deferred = True
        return LookupResult.RETRY

    def get_load_source(self, key, req_context):
        """Attribute cached lookup provenance without acquiring any residency.

        HOST means physical Guard DRAM, not a framework CPU primary cache.
        P2P remains advisory query provenance, not a successful READY claim.
        """
        state = self._requests.get(req_context.req_id)
        if state is None or state.load_failed:
            return CacheHitSource.EXTERNAL_UNSPECIFIED
        self._expire_observations(state)
        status, tier = state.statuses.get(key, (None, None))
        if status not in ("HIT", "FETCHABLE"):
            return CacheHitSource.EXTERNAL_UNSPECIFIED
        if (
            tier == "REMOTE_G2"
            and state.hint_scope is not None
            and not state.hint_scope.allows(key)
        ):
            return CacheHitSource.EXTERNAL_UNSPECIFIED
        sources: dict[str | None, CacheHitSource] = {
            "LOCAL_G2": CacheHitSource.HOST,
            "REMOTE_G2": CacheHitSource.P2P,
            "G3": CacheHitSource.DISK,
        }
        return sources.get(tier, CacheHitSource.EXTERNAL_UNSPECIFIED)

    def mark_load_failure(self, request_id: str) -> None:
        """Recompute this live request without retrying stale remote hints.

        This changes scheduler metadata only. Existing native jobs and GPU
        reservations still complete through the connector's normal fences.
        """
        state = self._requests.get(request_id)
        if state is None or state.load_failed:
            return
        self._fast_local.disable(self, "load_failed")
        self._store_candidates = None
        state.load_failed = True
        state.deferred_requery.clear()
        state.statuses.clear()
        state.misses.clear()
        state.observations_expire_at = 0.0
        state.queued.clear()
        state.known.intersection_update(state.inflight | state.touched.keys())
        if self._telemetry:
            self._stats.increase_counter(RECEIVE_FAILURES)

    def on_new_request(self, req_context):
        new = req_context.req_id not in self._requests
        state = self._state(req_context.req_id)
        self._ensure_hint(state, req_context)
        if new:
            self._early.admit(self, state, req_context)
            if (self._query_ahead or self._arrival_hint) and state.hint_pending:
                if self._arrival_hint:
                    from .arrival_hint import advertised_keys

                    keys = advertised_keys(self, state, req_context)
                else:
                    from .query_ahead import admission_keys

                    keys = admission_keys(self, state, req_context)
                if keys:
                    scope = state.hint_scope
                    for key in keys:
                        scope.observe(key, req_context.get_offload_key_position(key))
                    hint, _, _, _ = scope.flush()
                    if hint != state.hint:
                        raise ValueError("early TP4 query changed the fetch envelope")
                    if self._arrival_hint and not all(scope.allows(k) for k in keys):
                        raise ValueError("unbound TP4 arrival key")
                    logger.info(
                        "KVCR_HINT_SCOPE %s", msgspec.json.encode(scope.proof).decode()
                    )
                    state.known.update(keys)
                    state.queued.update(dict.fromkeys(keys))
                    self._send_pending(req_context.req_id, state, ahead=1)
                    self._client.flush()
        return RequestOffloadingContext()

    def prepare_load(self, keys, req_context):
        state = self._state(req_context.req_id)
        self._ensure_hint(state, req_context)
        keys = tuple(keys)
        if state.load_failed:
            raise ValueError("cannot load a quarantined request")
        if state.hint_scope is not None:
            for key in keys:
                if not state.hint_scope.allows(key) and state.statuses.get(key) != (
                    "HIT",
                    "LOCAL_G2",
                ):
                    raise ValueError(
                        "load key lacks verified hint scope or local READY"
                    )
        hint = self._ready.load_hint(self, state, keys)
        if (
            self._store_candidates is not None
            and self._peer_slots is not None
            and state.hint_scope is not None
        ):
            # Demand names exact keys. A source may have changed which key
            # resolves a truncated hash since the independent prefetch.
            self._charge_stores(keys)
        return DirectSpec(keys, req_context.req_id, hint)

    def get_hint_scope_attestation(self, request_id):
        state = self._requests.get(request_id)
        return (
            dict(state.hint_scope.proof)
            if state
            and state.hint_scope is not None
            and state.hint_scope.proof is not None
            else None
        )

    def prepare_store(self, keys, req_context, *, trigger):
        # No CPU chunk allocation, no framework eviction, no staging-batch flag.
        keys = list(keys)
        offered = len(keys)
        if self._ready.out is not None:
            self._ready.track(self, self._ready.stores, keys)
        unsettled = False
        if self._skip_ready:
            # Ordinarily wait for the inventory poll after all active stores.
            # In a copy-only pool below its conservative capacity bound we
            # can omit redundant ON_COMPUTE offers even during other stores.
            # Only an actual publication qualifies. Omission grants no hit,
            # claim or acknowledgement, and does not advance the poll fence.
            self._drain()
            if self._store_candidates is not None:
                self._charge_stores(keys)
            unsettled = bool(
                self._active_stores
                or self._post_store_poll
                or self._store_poll_id is not None
            )
            state = self._requests.get(req_context.req_id)
            allow_unsettled = (
                self._store_candidates is not None
                and trigger == StoreTrigger.ON_COMPUTE
                and req_context.kv_hints is None
            )
            if (
                (not unsettled or allow_unsettled)
                and state is not None
                and not state.load_failed
                and state.hint is None
            ):
                # A SET of fully published TP keys, never per-request HITs,
                # speculative reservations or acknowledgements. RankQuorum
                # withdraws a key on the first shard removal. Keep GPU source
                # order so vLLM can select and fence the exact remaining rows.
                keys = [
                    key
                    for key in keys
                    if key not in self._local_ready
                    or (unsettled and self._client.owners.get(key) != 15)
                    or key in state.misses
                    or key in state.inflight
                    or key in state.queued
                    or (unsettled and key in state.deferred_requery)
                    or (
                        key in state.statuses
                        and state.statuses[key] != ("HIT", "LOCAL_G2")
                    )
                ]
            if keys:
                self._active_stores += 1
        if self._telemetry:
            self._stats.increase_counter(STORE_OFFERED, offered)
            self._stats.increase_counter(STORE_SKIPPED, offered - len(keys))
            if unsettled:
                self._stats.increase_counter(STORE_UNSETTLED, offered)
        # Empty output consumes the range without creating a transfer job.
        return PrepareStoreOutput(keys, DirectSpec(tuple(keys), req_context.req_id), [])

    def complete_store(self, keys, req_context, *, trigger, success=True):
        if self._skip_ready and keys:
            if self._active_stores <= 0:
                raise RuntimeError("Unpaired direct store completion")
            self._active_stores -= 1
            if not success:
                self._store_candidates = None
            # A failed store can also have evicted keys. The same barrier
            # applies even if its original request is already gone.
            if not self._active_stores:
                self._post_store_poll = True
            return
        # In 0.35 a final vLLM job acknowledgement can arrive after the last
        # on_schedule_end(). Keep the scheduler stepping until a post-store
        # inventory poll has reached every rank. Only Guard publishes READY.
        if (
            self._inventory_gate
            and success
            and any(key not in self._local_ready for key in keys)
        ):
            self._post_store_poll = True

    def touch(self, keys, req_context):
        state = self._state(req_context.req_id)
        keys = tuple(keys)
        new_keys = set(keys).difference(state.known)
        if len(state.known) + len(new_keys) > self._max_keys:
            raise BufferError("direct metadata key bound exceeded")
        state.known.update(new_keys)
        state.touched.update(dict.fromkeys(keys))

    def on_request_finished(self, req_context):
        # Native job/hint ownership persists in the worker until its jobs drain.
        if (
            len(self._finishes) >= self._max_requests
            and req_context.req_id not in self._finishes
        ):
            raise BufferError("direct finish queue bound exceeded")
        finished = self._requests.pop(req_context.req_id, None)
        self._fast_local.finish(req_context.req_id, finished)
        self._ready.finish(req_context.req_id, finished)
        self._early.finish(req_context.req_id, finished)
        self._finishes[req_context.req_id] = None

    def _drain(self):
        for response in self._client.drain():
            sent = None
            if self._fast_local.active:
                sent = self._client._fast_sent.pop(response.id, None)
                if response.error is not None:
                    self._fast_local.disable(self, "worker_error")
            self._controls.discard(response.id)
            if response.id == self._poll_id:
                self._poll_id = None
            if response.id == self._store_poll_id:
                self._store_poll_id = None
            query = self._queries.pop(response.id, None)
            if query is not None:
                request_id, state, keys, epoch, expires_at, ahead = query
                state.inflight.difference_update(keys)
            if query is not None and response.error is None:
                if len(response.statuses) != len(keys):
                    self._forget_unused(state, keys)
                    raise ValueError("query status count does not match requested keys")
                if response.observations and len(response.observations) != len(keys):
                    self._forget_unused(state, keys)
                    raise ValueError(
                        "query observation count does not match requested keys"
                    )
                observations = response.observations or [None] * len(keys)
                current_keys = set(keys)
                retry = []
                for key, pair, proof in zip(
                    keys, response.statuses, observations, strict=True
                ):
                    if len(pair) != 2 or pair[0] not in (
                        "HIT",
                        "FETCHABLE",
                        "FETCHING",
                        "MISS",
                    ):
                        self._forget_unused(state, keys)
                        raise ValueError("invalid query status")
                    status, tier = pair
                    if tier not in (
                        None,
                        "FW_G1",
                        "FW_G2",
                        "LOCAL_G2",
                        "REMOTE_G2",
                        "G3",
                    ):
                        self._forget_unused(state, keys)
                        raise ValueError("invalid query tier")
                    if (
                        self._requests.get(request_id) is state
                        and not state.load_failed
                        and epoch == self._epoch
                        and self._clock() < expires_at
                        and key not in state.deferred_requery
                    ):
                        valid_until = expires_at
                        if (status in ("HIT", "FETCHABLE") and tier == "REMOTE_G2") or (
                            status == "MISS" and proof is not None
                        ):
                            valid_until = self._remote_observation_deadline(
                                state, proof, status, expires_at, current_keys
                            )
                            if valid_until is None:
                                continue
                        if (
                            tier == "REMOTE_G2"
                            and state.hint_scope is not None
                            and not state.hint_scope.allows(key)
                        ):
                            if ahead:
                                continue
                            status, tier = "MISS", None
                        # A speculative miss on an authorized hash may race
                        # prefetch or an expiring remote proof. Retry on demand.
                        # Only an unhinted suffix may cache a bounded negative.
                        if (
                            ahead
                            and status == "MISS"
                            and (self._arrival_hint or state.hint_scope.allows(key))
                        ):
                            continue
                        if self._arrival_hint and ahead and status == "FETCHING":
                            # Retain no transient observation. A newly published
                            # local copy must be eligible on the next demand walk.
                            if ahead == 1:
                                retry.append(key)
                            continue
                        if ahead == 1 and status == "FETCHING":
                            # A cold remote query starts asynchronously. Try
                            # once more at a normal scheduler boundary. Merge
                            # with demand if it has already arrived.
                            state.queued[key] = None
                            state.recheck_ahead = True
                        if status == "MISS" and not ahead:
                            state.misses.add(key)
                        else:
                            state.observations_expire_at = (
                                min(state.observations_expire_at, valid_until)
                                if state.statuses
                                else valid_until
                            )
                            state.statuses[key] = (status, tier)
                            # An arrival observation is request-local. Only a
                            # demand query may renew shared publication age.
                            if self._ready.out is not None and not (
                                self._arrival_hint and ahead
                            ):
                                self._ready.refresh(
                                    self, state, key, (status, tier), sent, valid_until
                                )
                        state.known.add(key)
                if ahead:
                    if retry:
                        self._retry_arrival(request_id, state, retry, response.events)
                    ready = sum(
                        state.statuses.get(k, (None,))[0] in ("HIT", "FETCHABLE")
                        for k in keys
                    )
                    row = dict(
                        request=request_id,
                        attempt=ahead,
                        queried=len(keys),
                        ready=ready,
                    )
                    print(
                        (
                            "DIRECT_ARRIVAL_HINT "
                            if self._arrival_hint
                            else "DIRECT_QUERY_AHEAD "
                        )
                        + msgspec.json.encode(row).decode(),
                        flush=True,
                    )
            if query is not None:
                for key in keys:
                    if key in state.deferred_requery:
                        state.deferred_requery.remove(key)
                        if (
                            self._requests.get(request_id) is state
                            and not state.load_failed
                        ):
                            state.queued[key] = None
                self._forget_unused(state, keys)
            for event in response.events:
                tier = event["tier"]
                if tier not in ("LOCAL_G2", "G3"):
                    raise ValueError(f"unsupported inventory tier: {tier}")
                keys = event["keys"]
                if type(event["removed"]) is not bool or not all(
                    isinstance(k, bytes) for k in keys
                ):
                    raise ValueError("invalid inventory event")
                if event["removed"]:
                    self._store_candidates = None
                    if self._inventory_gate and tier == "LOCAL_G2":
                        self._local_ready.difference_update(keys)
                        if self._early.probe_all:
                            self._early.withdrawn += len(keys)
                    self._epoch += 1
                    for state in self._requests.values():
                        for key in keys:
                            state.statuses.pop(key, None)
                        self._forget_unused(state, keys)
                elif self._inventory_gate and tier == "LOCAL_G2":
                    if self._store_candidates is not None:
                        self._charge_stores(keys)
                    self._local_ready.update(keys)
                self._fast_local.update(self, event, sent)
                if (
                    self._sender is not None
                    and self.config.enable_kv_cache_events
                    and event["removed"]
                ):
                    self._events.append(
                        OffloadingEvent(
                            keys=list(keys),
                            medium=Medium.CPU,
                            removed=True,
                            metadata_only=True,
                        )
                    )
                if self.config.enable_kv_cache_events:
                    self._events.append(
                        OffloadingEvent(
                            keys=list(keys),
                            medium=Medium.CPU if tier == "LOCAL_G2" else Medium.STORAGE,
                            removed=event["removed"],
                            ownership="kvcr",
                            removal_expected=True,
                        )
                    )
            self._early.receive(self, response, sent)
            if self._telemetry:
                add_rows(self._stats, response.stats)
            if response.error is not None:
                raise RuntimeError(f"direct worker metadata error: {response.error}")

    def _retry_arrival(self, request_id, state, retry, events):
        """One nonblocking check for a cold source, never mixed with demand."""
        from .arrival_hint import unresolved
        from .early_local import MAX_PENDING

        if (
            state.queued
            or state.hint_pending
            or any(e["removed"] for e in events)
            or not self._fast_local.active
            or len(self._queries) >= MAX_PENDING
            or len(self._client.pending) >= self._client.max_pending // 2
        ):
            return
        # This reply's events are applied below, before returning to vLLM.
        # A publication only suppresses a probe, never authorizes a load.
        changed = {k for event in events for k in event["keys"]}
        keys = unresolved(
            self,
            (k for k in retry if k not in changed and state.hint_scope.allows(k)),
        )
        if keys:
            state.queued.update(dict.fromkeys(keys))
            self._send_pending(request_id, state, ahead=2)
            self._client.flush()

    def _send_pending(self, request_id, state, *, ahead=0):
        if state.hint_pending:
            self._controls.add(
                self._client.request("hint", request_id, hint=state.hint)
            )
            state.hint_pending = False
            state.ready_sent = True
        if state.queued:
            keys = tuple(islice(state.queued, self._query_batch_keys))
            expires_at = self._clock() + self._status_ttl
            rid = self._client.request("query", request_id, keys)
            if state.recheck_ahead:
                state.recheck_ahead = False
                ahead = 2
            self._queries[rid] = (
                request_id,
                state,
                keys,
                self._epoch,
                expires_at,
                ahead,
            )
            state.inflight.update(keys)
            for key in keys:
                del state.queued[key]
            if self._telemetry:
                self._stats.increase_counter(METADATA_QUERIES)
                self._stats.increase_counter(METADATA_KEYS, len(keys))

    def on_schedule_end(self, context):
        if self._closed:
            return
        quiet, self._quiet_ok = self._quiet_ok, False
        self._drain_before_lookup = self._early.probe_all
        for state in self._requests.values():
            self._expire_observations(state)
        self._drain()
        try:
            # Finish old generations before issuing metadata for a reused ID.
            for request_id in tuple(self._finishes):
                self._controls.add(self._client.request("finish", request_id))
                del self._finishes[request_id]
            for request_id, state in self._requests.items():
                if state.hint_scope is not None and not state.load_failed:
                    hint, changed, rendered, attest = state.hint_scope.flush()
                    # Forgetting a transient reclaims its scope entry. Rebinding
                    # that key need not register an identical envelope again.
                    if self._arrival_hint and state.ready_sent and state.hint == hint:
                        rendered = False
                    state.hint = hint
                    state.hint_pending |= rendered
                    for key in changed:
                        if key in state.misses:
                            state.misses.remove(key)
                            if key not in state.inflight:
                                state.queued[key] = None
                        if key in state.inflight:
                            # Wait for the old query to drain; never accept its
                            # negative or positive under the new hint snapshot.
                            state.deferred_requery.add(key)
                        pair = state.statuses.get(key)
                        if pair is not None and (
                            pair[0] == "MISS" or pair[1] == "REMOTE_G2"
                        ):
                            state.statuses.pop(key)
                            if key not in state.inflight:
                                state.queued[key] = None
                    if attest:
                        logger.info(
                            "KVCR_HINT_SCOPE %s",
                            msgspec.json.encode(state.hint_scope.proof).decode(),
                        )
                if state.ready_eligible:
                    self._ready.dispatch(self, state)
                if state.hint_pending or state.queued:
                    self._send_pending(request_id, state)
                if state.touched:
                    keys = tuple(state.touched)
                    self._controls.add(self._client.request("touch", request_id, keys))
                    state.touched.clear()
                    self._forget_unused(state, keys)
            if self._poll_id is None:
                notices = self._notices
                if (
                    notices is not None
                    and quiet
                    and not self._post_store_poll
                    and self._store_poll_id is None
                    and not self._active_stores
                    and not self._controls
                    and not self._queries
                    and not self._finishes
                    and not self._events
                    and not self._client.pending
                    and not any(c._pending or c._outbox for c in self._client.clients)
                    and not any(
                        s.inflight
                        or s.deferred_requery
                        or s.queued
                        or s.hint_pending
                        or s.touched
                        for s in self._requests.values()
                    )
                    and not context.new_req_ids
                    and not context.preempted_req_ids
                    and notices.clean(self._clock())
                ):
                    # No messages outstanding on any sequenced rank channel.
                    notices.skipped += 1
                else:
                    self._poll_id = self._client.request("poll")
                    if notices is not None:
                        notices.sent += 1
                        notices.deadline = self._clock() + 0.05
                if self._post_store_poll:
                    self._controls.add(self._poll_id)
                    if self._skip_ready:
                        self._store_poll_id = self._poll_id
                    self._post_store_poll = False
        except BufferError:
            # Keep unsent work in the manager and retry after replies drain.
            pass
        self._client.flush()
        self._drain()

    def take_events(self):
        events, self._events = self._events, []
        return events

    def get_stats(self):
        if not self._telemetry:
            return None
        stats, self._stats = self._stats, OffloadingConnectorStats()
        return None if stats.is_empty() else stats

    def has_pending_work(self):
        return bool(
            not self._closed
            and (
                self._finishes
                or self._post_store_poll
                or self._queries
                or self._controls
                or any(
                    s.queued or s.touched or s.hint_pending
                    for s in self._requests.values()
                )
            )
        )

    def shutdown(self):
        if not self._closed:
            self._closed = True
            if self._notices is not None:
                print(
                    "DIRECT_QUIET_POLL",
                    self._notices.skipped,
                    self._notices.sent,
                    flush=True,
                )
                self._notices.close()
            self._client.close()
            if self._sender is not None:
                self._sender.close()
            self._fast_local.close()
            self._ready.close()
            self._early.close()
            self._store_candidates = None
            self._requests.clear()
            self._queries.clear()
            self._controls.clear()
            self._finishes.clear()
            self._events.clear()
