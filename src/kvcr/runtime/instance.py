# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""A replica advertises one address. Equal-layout peers use base port + rank."""

import ipaddress
import socket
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
        partition._validate_guard_count(self.guard_count)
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
        if type(self.rank_local) is not bool:
            raise ValueError("Invalid rank layout")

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

        # The adapter selects one group of all ranks or one group per rank.
        self._groups = 1 if instance.rank_local else instance.guard_count
        self._hint_lock = Lock()
        self._pending_bytes = self._pending_hints = 0

    def release_hint(self, frame):
        with self._hint_lock:
            self._pending_bytes -= len(frame)
            self._pending_hints -= 1

    def owned_hashes(self, hashes):
        if self._groups == 1:
            return hashes
        return (h for h in hashes if h % self._groups == self.rank)

    def adopt_listener(self, listener_fd: int):
        with socket.fromfd(listener_fd, socket.AF_INET, socket.SOCK_STREAM) as sock:
            if sock.getsockname() != self.control_bind_address() or not sock.getsockopt(
                socket.SOL_SOCKET, socket.SO_ACCEPTCONN
            ):
                raise ValueError("Wrong rank listener")
        super().adopt_listener(listener_fd)
        self.endpoint = self.instance.uri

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
        """Partition a standalone hint before sending any sibling frames."""
        ep = self.instance
        local, frames = None, {}
        remaining = _MAX_BYTES
        for bucket, part in partition.independent_hints(envelope, self._groups):
            owners = range(bucket, ep.guard_count, self._groups)
            if self.rank in owners:
                local = part
            if self.rank:
                continue
            targets = [r for r in owners if r]
            if not targets:
                continue
            data = msgspec.msgpack.encode(part)
            remaining -= len(data) * len(targets)
            if len(data) > _RAW_MESSAGE_BYTES or remaining < 0:
                raise ValueError("Expanded hint exceeds control budget")
            frames.update(dict.fromkeys(targets, data))
        if local is not None:
            # The progress thread is the only producer. Until recv queues this
            # frame, the polling owner can only make more room.
            with self._hint_lock:
                if self._pending_hints >= 256:
                    return None
                room = _BACKLOG_BYTES - self._pending_bytes
            if room < _RAW_MESSAGE_BYTES and len(msgspec.msgpack.encode(local)) > room:
                return None
        for rank, data in frames.items():
            endpoint = f"tcp://{ep.host}:{ep.port + rank}"
            frame = b"\xc1" + ep.header(rank) + data
            super()._send_peer_frame(endpoint, frame, self._siblings)
        return local

    def recv(self):
        messages = []
        for raw, received in super().recv():
            native = raw.startswith(self._header)
            if not native and not raw.startswith(self._hint_header):
                continue
            prefix = self._header if native else self._hint_header
            raw = raw[len(prefix) :]
            try:
                tag = _CONTROL_ROUTE_DECODER.decode(raw).type
            except (ValueError, RecursionError):
                continue
            if native and isinstance(tag, str):
                messages.append((raw, received))
            elif not native and tag is msgspec.UNSET and len(raw) <= _RAW_MESSAGE_BYTES:
                # Only the progress thread may send sibling frames. Cache changes
                # run on the framework owner, just like a call to submit_hint.
                try:
                    local = self.route_hint(decode_hint_envelope(raw))
                    if local is None:
                        continue
                    frame = _HintFrame(msgspec.msgpack.encode(local))
                except (ValueError, RecursionError, TypeError):
                    continue
                with self._hint_lock:
                    if len(frame) > _RAW_MESSAGE_BYTES:
                        continue
                    self._pending_bytes += len(frame)
                    self._pending_hints += 1
                messages.append((frame, received))
        return messages
