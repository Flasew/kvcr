# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""A replica advertises one address. Equal-layout peers use base port + rank."""

import ipaddress
import struct
from dataclasses import dataclass, field
from threading import Lock

import msgspec

from ..hints import partition
from ..hints.dispatcher import _RAW_MESSAGE_BYTES, decode_hint_envelope
from .control_channels import ZmqPeerControlChannel

_MAX_BYTES = 64 << 20
_BACKLOG_BYTES = 256 << 20
_HEADER = struct.Struct("!8s?HH")


class _ControlRoute(msgspec.Struct):
    type: object = msgspec.UNSET


_CONTROL_ROUTE_DECODER = msgspec.msgpack.Decoder(_ControlRoute)


class _HintFrame(bytes):
    """A validated local envelope queued for the framework owner."""


@dataclass(frozen=True)
class InstanceEndpoint:
    host: str
    port: int
    private_base: int  # compatibility with the single-port launcher
    guard_count: int
    rank_local: bool = field(default=False, kw_only=True)

    def __post_init__(self):
        partition._validate_layout(self.guard_count, self.rank_local)
        if not isinstance(self.host, str):
            raise ValueError("Expected an IPv4 address")
        ip = ipaddress.IPv4Address(self.host)
        if ip.is_unspecified or ip.is_multicast or ip.is_reserved:
            raise ValueError("Expected a concrete IPv4 address")
        # Existing launchers reserve this range even when peers use rank ports.
        for port in (self.port, self.private_base):
            if type(port) is not int or not 1 <= port <= 65536 - self.guard_count:
                raise ValueError("Invalid port range")
        if abs(self.private_base - self.port) < self.guard_count:
            raise ValueError("Invalid or overlapping private control ports")

    @property
    def uri(self):
        return f"tcp://{self.host}:{self.port}"

    @property
    def shard_layout(self):
        # Distinguish the port scheme even at rank zero.
        return self.uri, 0, self.guard_count, self.rank_local

    def private_address(self, rank: int):
        if type(rank) is not int or not 0 <= rank < self.guard_count:
            raise ValueError("Invalid rank")
        return self.host, self.port + rank

    def header(self, rank):
        return _HEADER.pack(b"KVCRrp01", self.rank_local, self.guard_count, rank)


class ShardChannel(ZmqPeerControlChannel):
    """Primary and standby advertise the base even after a listener handoff."""

    _frame_limit = _MAX_BYTES + _HEADER.size

    def __init__(self, instance: InstanceEndpoint, rank: int):
        super().__init__(*instance.private_address(rank), instance.host)
        self.instance, self.rank = instance, rank
        self.endpoint = instance.uri
        self._header = instance.header(rank)
        self._hint_header = b"\xc1" + self._header if rank else b""

        self._hint_lock = Lock()
        self._pending_bytes = self._pending_hints = 0

    def release_hint(self, frame):
        with self._hint_lock:
            self._pending_bytes -= len(frame)
            self._pending_hints -= 1

    def owned_hashes(self, hashes):
        if self.instance.rank_local:
            return hashes
        return (h for h in hashes if h % self.instance.guard_count == self.rank)

    def _send_peer_frame(self, endpoint, message, sockets):
        address, _, port = endpoint.rpartition(":")
        if not address.startswith("tcp://") or len(message) > _MAX_BYTES:
            return False
        if len(port) > 5 or not port.isascii() or not port.isdecimal():
            return False
        base = int(port)
        if not 1 <= base <= 65536 - self.instance.guard_count:
            return False
        target = f"{address}:{base + self.rank}"
        return super()._send_peer_frame(target, self._header + message, sockets)

    def route_hint(self, envelope):
        """Only rank zero forwards. Check all limits before sending any part."""
        ep = self.instance
        remaining = _MAX_BYTES
        local, frames = None, {}
        width = 1 if ep.rank_local else ep.guard_count
        for owner, part in partition.independent_hints(envelope, width):
            if self.rank and not ep.rank_local and owner != self.rank:
                continue
            data = msgspec.msgpack.encode(part)
            if ep.rank_local or owner == self.rank:
                local = _HintFrame(data)
            if not self.rank and (owner or ep.rank_local):
                targets = range(1, ep.guard_count) if ep.rank_local else (owner,)
                remaining -= len(data) * len(targets)
                for target in targets:
                    frames[target] = data
            if len(data) > _RAW_MESSAGE_BYTES or remaining < 0:
                raise ValueError("Expanded hint exceeds control budget")
        if local is not None and not self._fits(local):
            return None
        for rank, data in frames.items():
            endpoint = f"tcp://{ep.host}:{ep.port + rank}"
            frame = b"\xc1" + ep.header(rank) + data
            super()._send_peer_frame(endpoint, frame, self._siblings)
        return local

    def _fits(self, frame):
        with self._hint_lock:
            room = _BACKLOG_BYTES - self._pending_bytes
            return self._pending_hints < 256 and len(frame) <= room

    def recv(self):
        messages = []
        for raw, received in super().recv():
            try:
                if raw.startswith(self._header):
                    data = raw[len(self._header) :]
                    if isinstance(_CONTROL_ROUTE_DECODER.decode(data).type, str):
                        messages.append((data, received))
                    continue
                if not raw.startswith(self._hint_header):
                    continue
                data = raw[len(self._hint_header) :]
                if len(data) > _RAW_MESSAGE_BYTES:
                    continue
                if _CONTROL_ROUTE_DECODER.decode(data).type is not msgspec.UNSET:
                    continue
                hint = decode_hint_envelope(data)
                if self.rank and self.instance.rank_local and len(hint.actions) == 1:
                    # A slice owner needs the whole action. Rank zero validated
                    # it before sending. The owner checks the payload on poll.
                    kind = getattr(hint.actions[0], "action_type", None)
                    if kind not in partition._STANDALONE or not self._fits(data):
                        continue
                    frame = _HintFrame(data)
                else:
                    frame = self.route_hint(hint)
            except (ValueError, RecursionError, TypeError):
                continue
            if frame is not None:
                # Only this thread produces frames. The poll owner can only
                # make more room between admission and enqueue.
                with self._hint_lock:
                    self._pending_bytes += len(frame)
                    self._pending_hints += 1
                messages.append((frame, received))
        return messages
