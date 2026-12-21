# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Route KVCR control traffic only. The service never stages a KV page."""

from __future__ import annotations

import logging
import threading
import time
from collections import Counter
from collections.abc import Callable
from contextlib import ExitStack

import msgspec
import zmq

from ..backends.remote_ops import _CONTROL_ROUTE_DECODER
from ..hints.dispatcher import _RAW_MESSAGE_BYTES, decode_hint_envelope
from ..hints.partition import independent_actions, independent_hints
from ..runtime.instance import (
    HEADER,
    MAGIC,
    MAX_CONTROL_BYTES,
    RANK_MAGIC,
    InstanceEndpoint,
    _control_magic,
    _validate_guard_count,
)

logger = logging.getLogger(__name__)


def route(
    message: bytes, width: int, *, rank_local: bool = False
) -> list[tuple[int, bytes]]:
    """Demultiplex native traffic or partition independent router hints.

    Keep the original message and action IDs. Validate an entire action
    before partitioning so invalid input cannot become a partial move.
    The destination's normal KVCR parser and lease checks still run.
    """
    _validate_guard_count(width)
    magic = _control_magic(rank_local)
    if message.startswith((MAGIC, RANK_MAGIC)):
        if not HEADER.size < len(message) <= MAX_CONTROL_BYTES + HEADER.size:
            raise ValueError("Invalid shard payload length")
        peer_magic, peer_width, rank = HEADER.unpack_from(message)
        if peer_magic != magic:
            raise ValueError("Incompatible peer shard layout")
        if peer_width != width or rank >= width:
            raise ValueError("Incompatible peer shard")
        payload = message[HEADER.size :]
        if not isinstance(_CONTROL_ROUTE_DECODER.decode(payload).type, str):
            raise ValueError("A shard header requires a native control message")
        return [(rank, payload)]
    if len(message) > _RAW_MESSAGE_BYTES:
        raise ValueError("Oversized hint")
    if _CONTROL_ROUTE_DECODER.decode(message).type is not msgspec.UNSET:
        raise ValueError("Missing peer shard header")
    envelope = decode_hint_envelope(message)
    if rank_local:
        # Validate and encode once. Bound the total bytes queued across ranks.
        actions = list(independent_actions(envelope))
        if not actions:
            return []
        part = msgspec.structs.replace(envelope, actions=actions)
        encoded = msgspec.msgpack.encode(part)
        if (
            len(encoded) > _RAW_MESSAGE_BYTES
            or len(encoded) * width > MAX_CONTROL_BYTES
        ):
            raise ValueError("Expanded hint exceeds the control budget")
        return [(rank, encoded) for rank in range(width)]
    result = []
    total = 0
    for rank, part in independent_hints(envelope, width):
        encoded = msgspec.msgpack.encode(part)
        total += len(encoded)
        if len(encoded) > _RAW_MESSAGE_BYTES or total > MAX_CONTROL_BYTES:
            raise ValueError("Expanded hint exceeds the control budget")
        result.append((rank, encoded))
    return result


class InstanceRouter:
    """One socket owner throughout primary death, promotion and reattachment."""

    def __init__(
        self, instance: InstanceEndpoint, fail: Callable[[BaseException], None]
    ):
        self.instance = instance
        self._fail = fail
        self._ready = threading.Event()
        self._stop = threading.Event()
        self._startup_error: BaseException | None = None
        self.last_progress = time.monotonic()
        self.dropped = 0
        self.drops_by_kind: Counter[str] = Counter()
        self._thread = threading.Thread(
            target=self._run, name="kvcr-control", daemon=True
        )
        self._thread.start()
        self._ready.wait()
        if self._startup_error is not None:
            self._thread.join()
            raise self._startup_error

    def _run(self) -> None:
        try:
            with zmq.Context() as ctx, ExitStack() as stack:
                incoming = stack.enter_context(ctx.socket(zmq.PULL))
                incoming.linger = 0
                incoming.rcvhwm = 64
                incoming.maxmsgsize = MAX_CONTROL_BYTES + HEADER.size
                incoming.bind(self.instance.uri)
                outputs = {}

                def output(rank: int, kind: str) -> zmq.Socket:
                    # Hints and READY retries cannot crowd out
                    # lease acknowledgments while a replacement boots.
                    if (rank, kind) not in outputs:
                        host, port = self.instance.private_address(rank)
                        sock = stack.enter_context(ctx.socket(zmq.PUSH))
                        sock.linger = 0
                        sock.sndhwm = {"native": 256, "ready": 32, "hint": 64}[kind]
                        sock.reconnect_ivl = 20
                        sock.connect(f"tcp://{host}:{port}")
                        outputs[rank, kind] = sock
                    return outputs[rank, kind]

                self._ready.set()
                while not self._stop.is_set():
                    self.last_progress = time.monotonic()
                    if not incoming.poll(25):
                        continue
                    frame = incoming.recv()
                    if incoming.getsockopt(zmq.RCVMORE):
                        while incoming.getsockopt(zmq.RCVMORE):
                            incoming.recv()
                        self._drop()
                        continue
                    try:
                        routed = route(
                            frame,
                            self.instance.guard_count,
                            rank_local=self.instance.rank_local,
                        )
                        kind = "hint"
                        if frame.startswith((MAGIC, RANK_MAGIC)):
                            tag = _CONTROL_ROUTE_DECODER.decode(routed[0][1]).type
                            kind = (
                                "ready"
                                if tag in ("ready_probe", "ready_probe_reply")
                                else "native"
                            )
                    except (
                        ValueError,
                        TypeError,
                        AttributeError,
                        RecursionError,
                        msgspec.DecodeError,
                    ):
                        self._drop()
                        continue
                    for rank, payload in routed:
                        try:
                            output(rank, kind).send(payload, flags=zmq.NOBLOCK)
                        except zmq.Again:
                            # Don't block all live shards behind a recovering shard.
                            self._drop(kind)
        except BaseException as error:
            if not self._ready.is_set():
                self._startup_error = error
                self._ready.set()
            elif not self._stop.is_set():
                self._fail(error)

    def _drop(self, kind: str = "invalid") -> None:
        self.drops_by_kind[kind] += 1
        self.dropped += 1
        if self.dropped & (self.dropped - 1) == 0:
            logger.warning("KVCR control frames dropped: %s", dict(self.drops_by_kind))

    def close(self) -> None:
        self._stop.set()
        self._thread.join()
