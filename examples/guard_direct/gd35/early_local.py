# SPDX-License-Identifier: Apache-2.0
"""Probe TP4 on admission. Only a scheduled lookup may use a live positive."""

import json
import os
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path

MAX_KEYS = 1024
MAX_PENDING = 16
SCHEDULER = "vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler"


@dataclass
class Probe:
    context: object
    positions: dict
    epoch: int
    sent: float
    deadline: float
    positives: set = field(default_factory=set)
    used: set = field(default_factory=set)
    first_lookup: float | None = None
    drained: float | None = None
    deferred: bool = False
    dropped: bool = False


def admission_keys(m, ctx, *, probe_all=False):
    # The pinned scheduler installs this exact context in _req_status before
    # on_new_request. A finish-only callback has no such active registration.
    from vllm.v1.kv_offload.base import TierFilter, make_offload_key

    if type(ctx).__module__ != SCHEDULER or type(ctx).__name__ != "_VllmReqContext":
        return {}
    try:
        scheduler = ctx._scheduler
        status = scheduler._req_status[ctx.req_id]
        req = status.req
        (group,) = status.config.kv_group_configs
        if not (
            scheduler.manager is m
            and scheduler.access_mode.can_read
            and scheduler._offloading_enabled
            and status.req_context is ctx
            and status.config is scheduler.config
            and status.config.tokens_per_hash == 64
            and group.group_idx == 0
            and group.tokens_per_chunk == group.tokens_per_block == 64
            and group.hashes_per_chunk == 1
            and group.sliding_window_size_in_chunks is None
            and status.max_load_tokens is None
            and not status.load_failed
            and not status.transfer_jobs
            and req.request_id == ctx.req_id
            and ctx.load_tier_filter is TierFilter.ALL
            and not req.skip_reading_external_kv
            and not req.resumable
            and not req.num_computed_tokens
            and req.kv_hints is None
            and req.num_tokens == req.num_prompt_tokens
            and 0 < len(req.block_hashes) <= min(req.num_prompt_tokens // 64, MAX_KEYS)
        ):
            return {}
        positions = {}
        now = m._clock()
        for i, digest in enumerate(req.block_hashes, 1):
            if not isinstance(digest, bytes) or not 0 < len(digest) <= 256:
                return {}
            key = make_offload_key(digest, 0)
            # A missing CPU block may lie within a GPU hit. Scan beyond gaps
            # without predicting how many prefix tokens vLLM will already have.
            if (
                key in m._local_ready
                and m._client.owners.get(key) == 15
                and (probe_all or m._fast_local.until.get(key, float("inf")) <= now)
            ):
                if key in positions:
                    return {}
                positions[key] = i * 64
        return positions
    except (AttributeError, KeyError, TypeError, ValueError):
        return {}


class EarlyLocal:
    def __init__(self, m):
        self.probe_all = os.getenv("D35_PROBE") == "1"
        self.enabled = self.probe_all or os.getenv("D35_EARLY") == "1"
        self.pending = {}
        self.out = None
        self.withdrawn = 0
        if not self.enabled:
            return
        if self.probe_all:
            if not (
                os.getenv("D35_ROLE") == "agg"
                and os.getenv("D35_N196") == "prefetch"
                and not any(
                    os.getenv(k) for k in ("D35_ACTIONS", "D35_MOVES", "D35_RETENTION")
                )
                and not m._fast_local.enabled
                and m._inventory_gate
                and m.config.enable_kv_cache_events
                and m._client.paired
                and m._client.single
                and m._client.full_mask == 15
                and version("vllm") == "0.35.0"
            ):
                raise ValueError(
                    "D35_PROBE requires aggregate TP4 single-copy Guard with FAST off"
                )
        elif not m._fast_local.enabled or version("vllm") != "0.35.0":
            raise ValueError("D35_EARLY requires the pinned D35_FAST deployment")
        self.out = (Path(os.environ["D35_RECEIPTS"]) / "early-local.jsonl").open(
            "x", buffering=1
        )
        self.record(kind="start", ttl=m._status_ttl, cap=MAX_KEYS, window=MAX_PENDING)

    def record(self, **row):
        print(json.dumps(row), file=self.out)

    def admit(self, m, state, ctx):
        q = m._client
        if (
            not self.enabled
            or not (self.probe_all or m._fast_local.enabled)
            or not ctx.req_id
            or ctx.kv_hints is not None
            or state.hint is not None
            or ctx.req_id in m._finishes
            or state.known
            or state.load_failed
            or len(self.pending) >= MAX_PENDING
            or len(q.pending) >= q.max_pending // 2
        ):
            return
        # The pressured profile probes only old observations while enabled.
        # After a withdrawal or failure resume the ordinary all-key probe.
        positions = admission_keys(
            m, ctx, probe_all=self.probe_all and not m._fast_local.active
        )
        if not 0 < len(positions) <= min(m._max_keys, m._query_batch_keys):
            return
        # Age probes from before the first rank could observe a local HIT.
        sent = m._clock()
        rid = q.request("query", ctx.req_id, tuple(positions))
        if not self.probe_all:
            sent = q._fast_sent[rid]
        state.early = Probe(ctx, positions, m._epoch, sent, sent + m._status_ttl)
        self.pending[rid] = (ctx.req_id, state)
        m._controls.add(rid)
        if m._telemetry:
            from .metrics import METADATA_KEYS, METADATA_QUERIES

            m._stats.increase_counter(METADATA_QUERIES)
            m._stats.increase_counter(METADATA_KEYS, len(positions))
        q.flush()  # Nonblocking. Drain only at existing manager safe points.

    def receive(self, m, response, sent):
        entry = self.pending.pop(response.id, None)
        if entry is None:
            return
        name, state = entry
        p = state.early
        p.drained = m._clock()
        if (
            not (self.probe_all or m._fast_local.enabled)
            or response.error is not None
            or m._requests.get(name) is not state
            or state.load_failed
            or state.hint is not None
            or p.context.kv_hints is not None
            or m._epoch != p.epoch
            or (not self.probe_all and sent != p.sent)
            or not 0 <= p.sent <= p.drained < p.deadline
            or len(response.statuses) != len(p.positions)
        ):
            p.dropped = True
            return
        # RankQuorum validates the sole owner or all replicas. Never predict
        # a negative, FETCHING or remote result from an arrival probe.
        for key, pair in zip(p.positions, response.statuses, strict=True):
            if (
                tuple(pair) == ("HIT", "LOCAL_G2")
                and key in m._local_ready
                and m._client.owners.get(key) == 15
            ):
                p.positives.add(key)

    def book(self, m, state, key, ctx):
        p = state.early
        if (
            key not in p.positives
            or not (self.probe_all or m._fast_local.enabled)
            or ctx is not p.context
            or ctx.kv_hints is not None
            or state.hint is not None
            or state.hint_scope is not None
            or state.hint_pending
            or m._epoch != p.epoch
            or state.load_failed
            or key in state.known
            or key in state.deferred_requery
            or key not in m._local_ready
            or m._client.owners.get(key) != 15
            or ctx.get_offload_key_position(key) != p.positions[key]
            or not p.drained <= m._clock() < p.deadline
        ):
            return False
        state.observations_expire_at = (
            min(state.observations_expire_at, p.deadline)
            if state.statuses
            else p.deadline
        )
        state.known.add(key)
        state.statuses[key] = ("HIT", "LOCAL_G2")
        if not self.probe_all:
            state.fast_granted.add(key)
        p.used.add(key)
        return True

    def finish(self, name, state):
        if self.out is None or state is None:
            return
        p = state.early
        if self.probe_all:
            print(
                "DIRECT_ADMISSION",
                json.dumps(
                    dict(
                        request=name,
                        withdrawn=self.withdrawn,
                        queried=len(p.positions) if p else 0,
                        used=len(p.used) if p else 0,
                    )
                ),
                flush=True,
            )
        self.record(
            kind="finish",
            request=name,
            hinted=state.hint is not None,
            load_failed=state.load_failed,
            queried=len(p.positions) if p else 0,
            positive=len(p.positives) if p else 0,
            used=len(p.used) if p else 0,
            dispatch=p.sent if p else None,
            first_lookup=p.first_lookup if p else None,
            drained=p.drained if p else None,
            deferred=p.deferred if p else None,
            dropped=p.dropped if p else None,
        )

    def close(self):
        self.pending.clear()
        if self.out is not None:
            self.out.close()
            self.out = None
