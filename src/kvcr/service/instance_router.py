# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Route KVCR control traffic only. The service never stages a KV page."""

import logging
import threading
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import Future
from contextlib import ExitStack

import msgspec
import zmq

from ..backends.remote_ops import _CONTROL_ROUTE_DECODER
from ..hints import partition
from ..hints.dispatcher import _RAW_MESSAGE_BYTES, decode_hint_envelope
from ..runtime.instance import (
    HEADER,
    MAGIC,
    MAX_CONTROL_BYTES,
    RANK_MAGIC,
    InstanceEndpoint,
    unpack_shard,
)

logger = logging.getLogger(__name__)


def route(message: bytes, width: int, *, rank_local: bool = False):
    """Classify a frame once and validate a whole action before partitioning it."""
    partition._validate_guard_count(width)
    if message.startswith((MAGIC, RANK_MAGIC)):
        rank, payload, tag = unpack_shard(message, width, rank_local)
        kind = "probe" if tag in ("layout_probe", "layout_probe_ack") else "native"
        return kind, [(rank, payload)]
    if len(message) > _RAW_MESSAGE_BYTES:
        raise ValueError("Oversized hint")
    if _CONTROL_ROUTE_DECODER.decode(message).type is not msgspec.UNSET:
        raise ValueError("Missing peer shard header")
    envelope = decode_hint_envelope(message)
    # All slices share a single hint partition. Encode once, charge every copy.
    partitions = 1 if rank_local else width
    result = []
    total = 0
    for rank, part in partition.independent_hints(envelope, partitions):
        ranks = range(width) if rank_local else (rank,)
        encoded = msgspec.msgpack.encode(part)
        total += len(encoded) * len(ranks)
        if len(encoded) > _RAW_MESSAGE_BYTES or total > MAX_CONTROL_BYTES:
            raise ValueError("Expanded hint exceeds the control budget")
        result.extend((target, encoded) for target in ranks)
    return "hint", result


class InstanceRouter:
    """One socket owner throughout primary death, promotion and reattachment."""

    def __init__(
        self, instance: InstanceEndpoint, fail: Callable[[BaseException], None]
    ):
        self.instance = instance
        self._fail = fail
        self._ready: Future[None] = Future()
        self._stop = threading.Event()
        self.last_progress = time.monotonic()
        self.dropped = 0
        self.drops_by_kind: Counter[str] = Counter()
        self._thread = threading.Thread(
            target=self._run, name="kvcr-control", daemon=True
        )
        self._thread.start()
        self._ready.result()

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
                    # Hints and probes cannot crowd out
                    # lease acknowledgments while a replacement boots.
                    if (rank, kind) not in outputs:
                        host, port = self.instance.private_address(rank)
                        sock = stack.enter_context(ctx.socket(zmq.PUSH))
                        sock.linger = 0
                        sock.sndhwm = {"native": 256, "probe": 32, "hint": 64}[kind]
                        sock.reconnect_ivl = 20
                        sock.connect(f"tcp://{host}:{port}")
                        outputs[rank, kind] = sock
                    return outputs[rank, kind]

                self._ready.set_result(None)
                while not self._stop.is_set():
                    self.last_progress = time.monotonic()
                    if not incoming.poll(25):
                        continue
                    frame = incoming.recv()
                    if incoming.rcvmore:
                        while incoming.rcvmore:
                            incoming.recv()
                        self._drop()
                        continue
                    try:
                        kind, routed = route(
                            frame,
                            self.instance.guard_count,
                            rank_local=self.instance.rank_local,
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
            if not self._ready.done():
                self._ready.set_exception(error)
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
