# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""One stable service address, with an internal channel per pool owner."""

from __future__ import annotations

import ipaddress
import os
import socket
import struct
from dataclasses import dataclass, field

from .control_channels import ZmqPeerControlChannel

HEADER = struct.Struct("!8sHH")
MAGIC = b"KVCRsh01"
# A rank's slice and a complete block can have identical byte lengths.
RANK_MAGIC = b"KVCRtp01"
# A single native key batch can exceed the independent hint limit.
MAX_CONTROL_BYTES = 64 << 20


def _validate_guard_count(guard_count: int) -> None:
    if type(guard_count) is not int or not 1 <= guard_count <= 256:
        raise ValueError("Invalid Guard count")


def _control_magic(rank_local: bool) -> bytes:
    if type(rank_local) is not bool:
        raise ValueError("Expected a boolean rank_local setting")
    return RANK_MAGIC if rank_local else MAGIC


def shard_for_hash(block_hash: int, guard_count: int) -> int:
    """Map an unsigned 64-bit router hash to its Guard on every peer."""
    _validate_guard_count(guard_count)
    if type(block_hash) is not int or not 0 <= block_hash < 1 << 64:
        raise ValueError("Invalid block hash")
    return block_hash % guard_count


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
        if any(
            type(p) is not int or not 1 <= p <= 65535
            for p in (self.port, self.private_base)
        ):
            raise ValueError("Invalid control port")
        end = self.private_base + self.guard_count
        if end > 65536 or self.private_base <= self.port < end:
            raise ValueError("Invalid or overlapping private control ports")

    @property
    def rank_local_width(self) -> int | None:
        """The service must agree with its claimant before handing over a pool."""
        return self.guard_count if self.rank_local else None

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
        self.endpoint = instance.uri
        self.rank_local_width = instance.rank_local_width
        self._header = HEADER.pack(
            _control_magic(instance.rank_local), instance.guard_count, rank
        )

    def adopt_listener(self, listener_fd: int) -> None:
        # Borrow the fd for validation. Ownership transfers only on success.
        borrowed = socket.socket(fileno=listener_fd)
        try:
            if (
                borrowed.family != socket.AF_INET
                or borrowed.getsockopt(socket.SOL_SOCKET, socket.SO_TYPE)
                != socket.SOCK_STREAM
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
        fd = listener.detach()
        try:
            channel.adopt_listener(fd)
        except BaseException:
            os.close(fd)
            raise
        return channel

    def send(self, endpoint: str, message: bytes) -> bool:
        if len(message) > MAX_CONTROL_BYTES:
            return False
        return super().send(endpoint, self._header + message)

    def send_observation(self, endpoint: str, message: bytes) -> bool:
        if len(message) > MAX_CONTROL_BYTES:
            return False
        return super().send_observation(endpoint, self._header + message)
