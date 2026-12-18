# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Quorum for the local four-rank direct Guard. No transfer bytes pass here."""

import os
from time import monotonic

from .distributed import merge, rank_hint
from .ownership import placement
from .protocol import MetadataClient, Response

_LOCAL_STATUSES = (["HIT", "LOCAL_G2"], ["FETCHING", "LOCAL_G2"], ["MISS", None])


class RankQuorum:
    single = False
    _bounded_drain = False

    def __init__(self, config, *, max_pending):
        self.single = config.extra_config.get("direct_mla_single", False)
        self.owner = placement(config)
        if self.single:
            if config.parallel.world_size != 4:
                raise ValueError("Single-copy Guard requires four owners")
            self.group_suffix = config.groups[0].group_id.to_bytes(4, "big")
        self.max_pending = max_pending
        self._bounded_drain = os.getenv("D35_BOUNDED_DRAIN") == "1"
        self.clients = [
            MetadataClient(config, max_pending=max_pending, rank=rank)
            for rank in range(config.parallel.world_size)
        ]
        self.pending = {}
        self._fast_sent = None
        self.paired = "d35_family" in config.extra_config
        self.owners = {}
        self.full_mask = (1 << len(self.clients)) - 1

    def request(self, kind, request_id="", keys=(), hint=None):
        if not self.paired and (hint is not None or kind == "hint"):
            raise ValueError("Standalone direct Guard serves local requests only")
        if (kind == "hint") != (hint is not None):
            raise ValueError("missing or unexpected hint")
        if len(self.pending) >= self.max_pending:
            raise BufferError("TP metadata window is full")
        if self._fast_sent is not None:
            sent = monotonic()
        order = b""
        if self.single and kind in ("query", "touch"):
            # Keep each IPC channel in sequence so the post-store poll remains
            # a barrier even for a rank with no keys in this batch.
            parts = [[] for _ in self.clients]
            if kind == "query":
                # One byte per requested key until the last rank replies.
                order = bytearray()
            for key in keys:
                rank = self.owner(key)
                if not key.endswith(self.group_suffix):
                    raise ValueError("Unexpected Guard metadata group")
                parts[rank].append(key)
                if kind == "query":
                    order.append(rank)
            ids = [
                client.request(kind, request_id, part)
                if part
                else client.request("poll")
                for client, part in zip(self.clients, parts, strict=True)
            ]
        else:
            hints = [
                rank_hint(hint, rank) if hint is not None else None
                for rank in range(len(self.clients))
            ]
            ids = [
                client.request(kind, request_id, keys, per_rank)
                for client, per_rank in zip(self.clients, hints, strict=True)
            ]
        if len(set(ids)) != 1:
            raise RuntimeError("Direct metadata rank sequence diverged")
        self.pending[ids[0]] = {}, order
        if self._fast_sent is not None:
            self._fast_sent[ids[0]] = sent
        return ids[0]

    def flush(self):
        for client in self.clients:
            client.flush()

    def _events(self, replies):
        # Only publish a logical key once every TP shard has finished. An
        # eviction by any rank withdraws it from the shared READY inventory.
        events = []
        for rank, reply in enumerate(replies):
            bit = 1 << rank
            for event in reply.events:
                if event["tier"] != "LOCAL_G2":
                    raise ValueError("Expected local Guard inventory")
                changes = []
                for key in event["keys"]:
                    old = self.owners.get(key, 0)
                    new = old & ~bit if event["removed"] else old | bit
                    if new:
                        self.owners[key] = new
                    else:
                        self.owners.pop(key, None)
                    if (old == self.full_mask) != (new == self.full_mask):
                        changes.append(key)
                if changes:
                    events.append({**event, "keys": changes})
        return events

    def _merge_single(self, merged, replies, order):
        for rank, reply in enumerate(replies):
            if len(reply.statuses) != order.count(rank):
                raise ValueError("Guard owner status count mismatch")
            if (
                not self.paired
                and reply.observations
                and (
                    len(reply.observations) != len(reply.statuses)
                    or any(item is not None for item in reply.observations)
                )
            ):
                raise ValueError("Unexpected remote Guard observations")
            if not self.paired and any(
                pair not in _LOCAL_STATUSES for pair in reply.statuses
            ):
                raise ValueError("Invalid Guard owner status")
            for event in reply.events:
                if (
                    event.get("tier") != "LOCAL_G2"
                    or type(event.get("removed")) is not bool
                    or not isinstance(event.get("keys"), list)
                    or not event["keys"]
                    or any(
                        self.owner(k) != rank or not k.endswith(self.group_suffix)
                        for k in event["keys"]
                    )
                ):
                    raise ValueError("Invalid inventory event from Guard owner")
                merged.events.append(event)
        if self.paired:
            from .distributed import merge_single

            merge_single(merged, replies, order)
            # Fast admission tests logical completeness. A single validated
            # owner publication supplies all four ranks through fanout.
            for event in merged.events:
                for key in event["keys"]:
                    if event["removed"]:
                        self.owners.pop(key, None)
                    else:
                        self.owners[key] = self.full_mask
            return merged
        if order:
            rows = [iter(reply.statuses) for reply in replies]
            merged.statuses = [next(rows[rank]) for rank in order]
        return merged

    def _merge(self, replies, order=b""):
        if len(replies) != 4:
            raise ValueError("Expected four Guard rank replies")
        merged = Response(id=replies[0].id)
        for reply in replies:
            if reply.error:
                merged.error = reply.error
                return merged
            merged.stats.extend(reply.stats)
        if self.single:
            return self._merge_single(merged, replies, order)
        merged.events = self._events(replies)
        return merge(merged, replies)

    def drain(self):
        if self._bounded_drain and not self.pending:
            return []
        for rank, client in enumerate(self.clients):
            for response in client.drain():
                received, _ = self.pending[response.id]
                if rank in received:
                    raise ValueError("Duplicate metadata response from one TP worker")
                received[rank] = response
        ready = []
        while self.pending:
            number = next(iter(self.pending))
            replies, order = self.pending[number]
            if len(replies) < len(self.clients):
                break
            ready.append(
                self._merge([replies[i] for i in range(len(self.clients))], order)
            )
            del self.pending[number]
        return ready

    def close(self):
        for client in self.clients:
            client.close()
        self.pending.clear()
        self.owners.clear()
