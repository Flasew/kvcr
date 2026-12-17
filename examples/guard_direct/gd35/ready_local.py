# SPDX-License-Identifier: Apache-2.0
"""Defer demand metadata when a hinted load can use verified local inventory."""

import json
import os
from pathlib import Path


class PublishedLocal:
    def __init__(self, m):
        self.out = None
        if os.getenv("D35_READY") != "1" and not m._fast_local.published:
            return
        if not m._fast_local.active or m._status_ttl > 5.0:
            raise ValueError("D35_READY requires the pinned Fast deployment")
        from .fast_local import MAX_LOCAL_BLOCKS

        self.limit = MAX_LOCAL_BLOCKS
        self.stores = set()
        self.incoming = set()
        self.out = (Path(os.environ["D35_RECEIPTS"]) / "ready-local.jsonl").open(
            "x", buffering=1
        )
        self.log(kind="start", ttl=m._status_ttl, cap=self.limit)

    def log(self, **values):
        print(json.dumps(values), file=self.out)

    def track(self, m, seen, keys):
        # Conservative history, including writes which are NOT yet published.
        # Never infer absence for any key previously offered to either path.
        if m._fast_local.active:
            seen.update(keys)
            if len(seen) > self.limit:
                m._fast_local.disable(m, "ready_history_bound")

    def register(self, m, s):
        from .distributed import rank_hint

        if not m._fast_local.active:
            return
        scope = s.hint_scope
        if scope is None or scope.spans != {0: 64} or scope.block_size != 64:
            m._fast_local.disable(m, "ready_unknown_scope")
            return
        # Even when all loads resolve locally, require the same endpoint and
        # copy-only checks as the original rank fanout.
        for rank in range(4):
            rank_hint(s.hint, rank)
        self.track(m, self.incoming, scope.parents)
        s.ready_eligible = True

    def decide(self, m, s, key):
        """Return True (published), False (outside scope) or None (ordinary query)."""
        if not (
            s.ready_eligible
            and m._fast_local.active
            and not s.load_failed
            and key not in s.known
            and key not in s.statuses
            and key not in s.misses
            and key not in s.inflight
            and key not in s.queued
            and key not in s.deferred_requery
        ):
            return None
        # manager.lookup already fed HintScope the scheduler's key position.
        scope = s.hint_scope
        info = scope.candidates.get(key)
        if info is None:
            return None
        end, span, parent_end, raw = info
        if not (
            end == parent_end
            and span == 64
            and key[-4:] == bytes(4)
            and scope.parent_hashes.get(end) == raw
        ):
            return None
        mask = m._client.owners.get(key, 0)
        inv = m._fast_local
        if key in m._local_ready and mask == 15:
            deadline = inv.until.get(key, 0)
            if m._clock() >= deadline:
                return None
            s.observations_expire_at = (
                min(s.observations_expire_at, deadline) if s.statuses else deadline
            )
            s.known.add(key)
            s.statuses[key] = ("HIT", "LOCAL_G2")
            s.fast_granted.add(key)  # existing withdrawal and failure cleanup
            s.ready_keys += 1
            return True
        from .hint_scope import external_hash

        hashed = external_hash(raw)
        if (
            not mask
            and key not in m._local_ready
            and key not in inv.until
            and hashed not in scope.parents
            and key not in self.stores
            and hashed not in self.incoming
        ):
            # No previously offered local write or authorized remote source.
            # Do not memoize this negative. Later requests may publish it.
            s.ready_cutoffs += 1
            return False
        return None

    @staticmethod
    def dispatch(m, s):
        # In the pressured profile always send the original fetch envelope.
        if m._fast_local.published or not s.ready_eligible or s.ready_sent:
            return
        # No peer request needs registering until the first actual query.
        # A full metadata window keeps hint_pending set for the usual retry.
        s.hint_pending = bool(s.queued or not m._fast_local.enabled)

    @staticmethod
    def load_hint(m, s, keys):
        if (
            s.ready_eligible
            and m._fast_local.enabled
            and not s.ready_sent
            and keys
            and m._clock() < s.observations_expire_at
            and all(
                k in s.fast_granted
                and k in m._local_ready
                and m._client.owners.get(k) == 15
                and s.statuses.get(k) == ("HIT", "LOCAL_G2")
                for k in keys
            )
        ):
            # Only an actual local Guard load may complete this request.
            s.ready_loads += 1
            return None
        return s.hint

    @staticmethod
    def refresh(m, s, key, pair, sent, bound):
        # Called only on a live, epoch-checked ordinary lookup response.
        # No refresh on a cached read or speculative Early result.
        inv = m._fast_local
        if (
            inv.active
            and sent is not None
            and pair == ("HIT", "LOCAL_G2")
            and key in m._local_ready
            and m._client.owners.get(key) == 15
            and 0 <= sent <= m._clock() < bound
        ):
            renewed = min(bound, sent + m._status_ttl)
            if renewed > inv.until.get(key, 0):
                inv.until[key] = renewed
                s.ready_refresh += 1

    def finish(self, name, s):
        if self.out is not None and s is not None:
            self.log(
                kind="finish",
                request=name,
                hinted=s.hint is not None,
                granted=s.ready_keys,
                cutoffs=s.ready_cutoffs,
                refreshed=s.ready_refresh,
                local_loads=s.ready_loads,
                sent=s.ready_sent,
                load_failed=s.load_failed,
            )

    def close(self):
        if self.out is not None:
            self.out.close()
            self.out = None
