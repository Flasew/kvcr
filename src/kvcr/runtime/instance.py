# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""One stable service address, with an internal channel per pool owner."""

from __future__ import annotations

import ipaddress
import socket
import struct
from collections.abc import Iterable
from dataclasses import dataclass, field

from ..backends.remote_ops import _CONTROL_ROUTE_DECODER
from ..hints.partition import _validate_guard_count, shard_for_hash
from .control_channels import ZmqPeerControlChannel

HEADER = struct.Struct("!8sHH")
MAGIC = b"KVCRsh01"
# A rank's slice and a complete block can have identical byte lengths.
RANK_MAGIC = b"KVCRtp01"
# A single native key batch can exceed the independent hint limit.
MAX_CONTROL_BYTES = 64 << 20


def _control_magic(rank_local: bool) -> bytes:
    if type(rank_local) is not bool:
        raise ValueError("Expected a boolean rank_local setting")
    return RANK_MAGIC if rank_local else MAGIC


def unpack_shard(message: bytes, width: int, rank_local: bool):
    """Check the layout before routing a frame. Return the tag for queue selection."""
    if not HEADER.size < len(message) <= MAX_CONTROL_BYTES + HEADER.size:
        raise ValueError("Invalid shard payload length")
    magic, peer_width, rank = HEADER.unpack_from(message)
    if magic != _control_magic(rank_local) or peer_width != width or rank >= width:
        raise ValueError("Incompatible peer shard")
    payload = message[HEADER.size :]
    tag = _CONTROL_ROUTE_DECODER.decode(payload).type
    if not isinstance(tag, str):
        raise ValueError("A shard header requires a native control message")
    return rank, payload, tag


@dataclass(frozen=True)
class InstanceEndpoint:
    """A public control address and a range of private loopback listeners."""

    host: str
    port: int
    private_base: int
    guard_count: int
    rank_local: bool = field(default=False, kw_only=True)

    def __post_init__(self) -> None:
        if not isinstance(self.host, str):
            raise ValueError("Use a concrete IPv4 unicast address")
        addr = ipaddress.IPv4Address(self.host)
        if addr.is_unspecified or addr.is_multicast or addr.is_reserved:
            raise ValueError("Use a concrete IPv4 unicast address")
        _validate_guard_count(self.guard_count)
        _control_magic(self.rank_local)
        for port in (self.port, self.private_base):
            if type(port) is not int or not 1 <= port <= 65535:
                raise ValueError("Invalid control port")
        end = self.private_base + self.guard_count
        if end > 65536 or self.private_base <= self.port < end:
            raise ValueError("Invalid or overlapping private control ports")

    @property
    def shard_layout(self) -> tuple[str, int, int, bool]:
        """The service must agree with its claimant before handing over a pool."""
        return self.uri, self.private_base, self.guard_count, self.rank_local

    @property
    def uri(self) -> str:
        return f"tcp://{self.host}:{self.port}"

    def private_address(self, rank: int) -> tuple[str, int]:
        if type(rank) is not int or not 0 <= rank < self.guard_count:
            raise ValueError("Invalid shard")
        return "127.0.0.1", self.private_base + rank


class ShardChannel(ZmqPeerControlChannel):
    """Worker and standby use exactly the same shard and public reply address."""

    def __init__(self, instance: InstanceEndpoint, rank: int) -> None:
        host, port = instance.private_address(rank)
        super().__init__(host, port, instance.host)
        self.instance = instance
        self.rank = rank
        self.endpoint = instance.uri
        self.shard_layout = instance.shard_layout
        self._header = HEADER.pack(
            _control_magic(instance.rank_local), instance.guard_count, rank
        )

    def owned_hashes(self, hashes: frozenset[int]) -> Iterable[int]:
        """Select this rank's blocks from a broadcast fetch."""
        width = self.instance.guard_count
        if self.instance.rank_local or width == 1:
            return hashes
        return (h for h in hashes if shard_for_hash(h, width) == self.rank)

    def adopt_listener(self, listener_fd: int) -> None:
        # Borrow the fd for validation. Ownership transfers only on success.
        borrowed = socket.socket(fileno=listener_fd)
        try:
            if (
                borrowed.family != socket.AF_INET
                or borrowed.type != socket.SOCK_STREAM
                or borrowed.getsockname() != self.control_bind_address()
                or not borrowed.getsockopt(socket.SOL_SOCKET, socket.SO_ACCEPTCONN)
            ):
                raise ValueError("Wrong private control listener")
        finally:
            borrowed.detach()
        super().adopt_listener(listener_fd)
        self.endpoint = self.instance.uri

    @classmethod
    def standby(
        cls, instance: InstanceEndpoint, rank: int, listener: socket.socket
    ) -> ShardChannel:
        channel = cls(instance, rank)
        with listener:
            # On a failed adoption the caller still owns the descriptor.
            channel.adopt_listener(listener.fileno())
            listener.detach()
        return channel

    def send(self, endpoint: str, message: bytes) -> bool:
        if len(message) > MAX_CONTROL_BYTES:
            return False
        return super().send(endpoint, self._header + message)

    def send_observation(self, endpoint: str, message: bytes) -> bool:
        if len(message) > MAX_CONTROL_BYTES:
            return False
        return super().send_observation(endpoint, self._header + message)
