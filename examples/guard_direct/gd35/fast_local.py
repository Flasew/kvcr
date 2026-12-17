# SPDX-License-Identifier: Apache-2.0
"""Use recent, fully published local TP4 inventory for copy-only workloads."""

import json
import os
from pathlib import Path

from .ownership import owner

# Both fixed traces have 10,300 distinct 64-token blocks. With 100 GiB
# per rank the GLM and Muse pools fit 31,100 and 52,851 slots respectively.
# The optimization is disabled well before either pool could fill.
MAX_LOCAL_BLOCKS = 12000


class FastInventory:
    """A positive scheduling observation, never a pin or a delivery receipt."""

    def __init__(self, manager, rank_quorum):
        self.enabled = os.getenv("D35_FAST") == "1"
        # Keep the connector's optional FAST queue override independent.
        self.published = os.getenv("D35_PUBLISHED_LOOKUP") == "1"
        self.active = self.enabled or self.published
        self.until = {}
        self.out = None
        if not self.active:
            return
        cfg = manager.config
        extra = cfg.extra_config
        q = manager._client
        family = os.environ.get("D35_FAMILY")
        if self.published:
            if not (
                family == "glm53"
                and os.getenv("D35_PROBE") == "1"
                and not self.enabled
                and os.getenv("D35_READY") != "1"
                and os.getenv("D35_EARLY") != "1"
                and q.single
                and extra.get("guard_pool_bytes") == 8 * 1024**3
            ):
                raise ValueError(
                    "D35_PUBLISHED_LOOKUP requires the GLM 8 GiB single-copy probe"
                )
            # A packed GLM row uses at most worker_kv_bytes_per_block bytes.
            # Stop trusting publications before an owner exhausts this bound.
            self.capacity = extra["guard_pool_bytes"] // cfg.worker_kv_bytes_per_block
            self.counts = [0] * 4
        if not (
            os.environ.get("D35_ROLE") == "agg"
            and family in {"glm53", "muse"}
            and os.environ.get("D35_N196") == "prefetch"
            and os.environ.get("VLLM_KV_CACHE_LAYOUT") == "BLHNC"
            and not any(
                os.getenv(k) for k in ("D35_ACTIONS", "D35_MOVES", "D35_RETENTION")
            )
            and extra.get("d35_family") == family
            and extra.get("d35_group_id") == 0
            and (self.published or extra.get("guard_pool_bytes") == 100 * 1024**3)
            and extra.get("cpu_bytes_to_use") == 0
            and extra.get("opportunistic_query") is False
            and extra.get("metadata_inventory_gate") is True
            and manager._inventory_gate
            and cfg.enable_kv_cache_events
            and cfg.parallel.world_size == cfg.parallel.tp_size == 4
            and [(g.group_id, g.tokens_per_block) for g in cfg.groups] == [(0, 64)]
            and cfg.cache.blocks_per_chunk == 1
            and cfg.cache.tokens_per_hash == 64
            and type(q) is rank_quorum
            and q.full_mask == 15
            and len(q.clients) == 4
        ):
            raise ValueError(
                "Fast inventory requires the pinned GLM or Muse aggregate profile"
            )
        q._fast_sent = {}
        self.out = (Path(os.environ["D35_RECEIPTS"]) / "fast-local.jsonl").open(
            "x", buffering=1
        )
        self.record(
            kind="start", family=family, ttl=manager._status_ttl, cap=MAX_LOCAL_BLOCKS
        )

    def record(self, **values):
        if self.out is not None:
            print(json.dumps(values), file=self.out)

    def disable(self, manager, reason):
        if not self.active:
            return
        self.active = False
        self.enabled = False
        manager._client._fast_sent = None
        self.until.clear()
        # Return any outstanding fast grants to ordinary lookup. Real loads
        # already issued still obey all the original worker completion checks.
        for state in manager._requests.values():
            for key in state.fast_granted:
                state.statuses.pop(key, None)
            manager._forget_unused(state, tuple(state.fast_granted))
            state.fast_granted.clear()
        self.record(kind="disabled", reason=reason)

    def update(self, manager, event, sent):
        if not self.active:
            return
        if event["removed"] or event["tier"] != "LOCAL_G2":
            self.disable(manager, "withdrawal")
            return
        if len(manager._local_ready) > MAX_LOCAL_BLOCKS:
            self.disable(manager, "capacity")
            return
        now = manager._clock()
        if sent is None or not 0 <= sent <= now:
            self.disable(manager, "missing_clock")
            return
        # Timestamp precedes every rank's response, including threads that
        # replied before the slowest shard. A read cannot renew this deadline.
        bound = sent + manager._status_ttl
        for key in event["keys"]:
            if self.published and key not in self.until:
                rank = owner(key)
                self.counts[rank] += 1
                if self.counts[rank] >= self.capacity:
                    self.disable(manager, "owner_capacity")
                    return
            self.until[key] = bound

    def book(self, manager, state, key):
        if (
            not self.active
            or state.hint is not None
            or state.hint_scope is not None
            or state.hint_pending
            or state.load_failed
            or key in state.misses
            or key in state.statuses
            or key in state.queued
            or key in state.inflight
            or key in state.deferred_requery
            or key not in manager._local_ready
            or manager._client.owners.get(key) != 15
        ):
            return False
        deadline = self.until.get(key, 0.0)
        if manager._clock() >= deadline:
            state.fast_expired += 1
            return False
        state.observations_expire_at = (
            min(state.observations_expire_at, deadline) if state.statuses else deadline
        )
        state.known.add(key)
        state.statuses[key] = ("HIT", "LOCAL_G2")
        state.fast_granted.add(key)
        state.fast_keys += 1
        return True

    def finish(self, request_id, state):
        if self.out is not None and state is not None:
            self.record(
                kind="finish",
                request=request_id,
                hinted=state.hint is not None,
                fast_keys=state.fast_keys,
                expired=state.fast_expired,
                load_failed=state.load_failed,
            )

    def close(self):
        if self.out is not None:
            self.out.close()
            self.out = None
