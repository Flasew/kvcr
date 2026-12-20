# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Quorum for the local sharded direct Guard. No transfer bytes pass here."""

from .hint_scope import owner_hints
from .ownership import owner
from .protocol import MetadataClient, Response
from .topology import size

_LOCAL_STATUSES = (["HIT", "LOCAL_G2"], ["FETCHING", "LOCAL_G2"], ["MISS", None])
_HINTED_STATUSES = _LOCAL_STATUSES + (
    ["FETCHING", "REMOTE_G2"],
    ["FETCHABLE", "REMOTE_G2"],
)


class RankQuorum:
    single = False

    def __init__(self, config, *, max_pending):
        self.single = config.extra_config.get("direct_mla_single", False)
        self._remote = self.single and "direct_private_base" in config.extra_config
        self._hinted = set()
        if self.single:
            size(config.parallel.world_size)
            self.group_suffix = config.groups[0].group_id.to_bytes(4, "big")
        self.max_pending = max_pending
        self.clients = [
            MetadataClient(config, max_pending=max_pending, rank=rank)
            for rank in range(config.parallel.world_size)
        ]
        self.pending = {}
        self.owners = {}
        self.full_mask = (1 << len(self.clients)) - 1

    def request(self, kind, request_id="", keys=(), hint=None):
        if kind == "hint":
            if not self._remote:
                raise ValueError("Remote hints require single-endpoint MLA Guard")
            if not request_id or hint is None or keys:
                raise ValueError("Expected a request-scoped Guard hint")
        elif hint is not None:
            raise ValueError("Unexpected hint on Guard metadata request")
        if len(self.pending) >= self.max_pending:
            raise BufferError("TP metadata window is full")
        order = b""
        if kind == "hint":
            # Every owner must see the same hint generation before its query,
            # even if the current batch contains no keys for that rank.
            ids = [
                client.request("hint", request_id, hint=part)
                for client, part in zip(
                    self.clients, owner_hints(hint, len(self.clients)), strict=True
                )
            ]
        elif self.single and kind in ("query", "touch"):
            # Keep each IPC channel in sequence so the post-store poll remains
            # a barrier even for a rank with no keys in this batch.
            parts = [[] for _ in self.clients]
            if kind == "query":
                # One byte per requested key until the last rank replies.
                order = bytearray()
            for key in keys:
                rank = owner(key, len(self.clients))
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
            ids = [client.request(kind, request_id, keys) for client in self.clients]
        if len(set(ids)) != 1:
            raise RuntimeError("Direct metadata rank sequence diverged")
        if kind == "hint":
            self._hinted.add(request_id)
        elif kind == "finish":
            self._hinted.discard(request_id)
        # A finish or ID reuse can arrive before the preceding replies drain.
        hinted = kind == "query" and request_id in self._hinted
        self.pending[ids[0]] = {}, order, hinted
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

    def _merge_single(self, merged, replies, order, hinted):
        allowed = _HINTED_STATUSES if hinted else _LOCAL_STATUSES
        for rank, reply in enumerate(replies):
            if len(reply.statuses) != order.count(rank):
                raise ValueError("Guard owner status count mismatch")
            if reply.observations and (
                len(reply.observations) != len(reply.statuses)
                or (not hinted and any(item is not None for item in reply.observations))
            ):
                raise ValueError("Unexpected remote Guard observations")
            if any(pair not in allowed for pair in reply.statuses):
                raise ValueError("Invalid Guard owner status")
            for event in reply.events:
                if (
                    event.get("tier") != "LOCAL_G2"
                    or type(event.get("removed")) is not bool
                    or not isinstance(event.get("keys"), list)
                    or not event["keys"]
                    or any(
                        owner(k, len(replies)) != rank
                        or not k.endswith(self.group_suffix)
                        for k in event["keys"]
                    )
                ):
                    raise ValueError("Invalid inventory event from Guard owner")
                # Only the owner publishes and withdraws this key. The manager
                # already maintains a set of the published local inventory.
                merged.events.append(event)
        if order:
            rows = [iter(reply.statuses) for reply in replies]
            merged.statuses = [next(rows[rank]) for rank in order]
            if hinted:
                proofs = [iter(reply.observations) for reply in replies]
                for i, rank in enumerate(order):
                    status = merged.statuses[i][0]
                    proof = next(proofs[rank], None)
                    # READY and its observation are read under separate locks.
                    # Never promote a pending probe or attach remote provenance
                    # to a local hit. The manager checks expiry and incarnation.
                    if status not in ("FETCHABLE", "MISS"):
                        proof = None
                    elif proof is None or proof.get("status") != status:
                        if status == "FETCHABLE":
                            merged.statuses[i] = ["FETCHING", "REMOTE_G2"]
                        proof = None
                    merged.observations.append(proof)
        return merged

    def _merge(self, replies, order=b"", *, hinted=False):
        if len(replies) != self.full_mask.bit_length():
            raise ValueError("Expected one Guard reply per rank")
        merged = Response(id=replies[0].id)
        for reply in replies:
            if reply.error:
                merged.error = reply.error
                return merged
            merged.stats.extend(reply.stats)
        if self.single:
            return self._merge_single(merged, replies, order, hinted)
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
                raise ValueError("Received non-local Guard metadata in local TP mode")
        return merged

    def drain(self):
        for rank, client in enumerate(self.clients):
            for response in client.drain():
                received, _, _ = self.pending[response.id]
                if rank in received:
                    raise ValueError("Duplicate metadata response from one TP worker")
                received[rank] = response
        ready = []
        while self.pending:
            number = next(iter(self.pending))
            replies, order, hinted = self.pending[number]
            if len(replies) < len(self.clients):
                break
            ready.append(
                self._merge(
                    [replies[i] for i in range(len(self.clients))], order, hinted=hinted
                )
            )
            del self.pending[number]
        return ready

    def close(self):
        for client in self.clients:
            client.close()
        self.pending.clear()
        self._hinted.clear()
        self.owners.clear()
