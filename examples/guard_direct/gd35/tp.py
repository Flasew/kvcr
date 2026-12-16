# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Quorum for the local four-rank direct Guard. No transfer bytes pass here."""

from .protocol import MetadataClient, Response


class RankQuorum:
    def __init__(self, config, *, max_pending):
        self.max_pending = max_pending
        self.clients = [
            MetadataClient(config, max_pending=max_pending, rank=rank)
            for rank in range(config.parallel.world_size)
        ]
        self.pending = {}
        self.owners = {}
        self.full_mask = (1 << len(self.clients)) - 1

    def request(self, kind, request_id="", keys=(), hint=None):
        if hint is not None or kind == "hint":
            raise ValueError("Standalone direct Guard serves local requests only")
        if len(self.pending) >= self.max_pending:
            raise BufferError("TP metadata window is full")
        ids = [client.request(kind, request_id, keys) for client in self.clients]
        if len(set(ids)) != 1:
            raise RuntimeError("Direct metadata rank sequence diverged")
        self.pending[ids[0]] = {}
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

    def _merge(self, replies):
        merged = Response(id=replies[0].id)
        for reply in replies:
            if reply.error:
                merged.error = reply.error
                return merged
            merged.stats.extend(reply.stats)
        merged.events = self._events(replies)
        for statuses in zip(*(reply.statuses for reply in replies), strict=True):
            if all(pair == ["HIT", "LOCAL_G2"] for pair in statuses):
                merged.statuses.append(["HIT", "LOCAL_G2"])
            elif any(pair[0] == "MISS" for pair in statuses):
                merged.statuses.append(["MISS", None])
            elif all(
                pair[0] in ("HIT", "FETCHING") and pair[1] == "LOCAL_G2"
                for pair in statuses
            ):
                merged.statuses.append(["FETCHING", "LOCAL_G2"])
            else:
                raise ValueError("Received non-local Guard metadata in TP4 mode")
        return merged

    def drain(self):
        for rank, client in enumerate(self.clients):
            for response in client.drain():
                received = self.pending[response.id]
                if rank in received:
                    raise ValueError("Duplicate metadata response from one TP worker")
                received[rank] = response
        ready = []
        while self.pending:
            number = next(iter(self.pending))
            replies = self.pending[number]
            if len(replies) < len(self.clients):
                break
            ready.append(self._merge([replies[i] for i in range(len(self.clients))]))
            del self.pending[number]
        return ready

    def close(self):
        for client in self.clients:
            client.close()
        self.pending.clear()
        self.owners.clear()
