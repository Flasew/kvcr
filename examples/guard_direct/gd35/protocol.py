# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Local metadata wire contract; this channel never carries KV payloads."""

import fcntl
import hashlib
import os
import stat
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import msgspec
import zmq
from vllm.v1.kv_offload.base import LoadStoreSpec


@dataclass
class DirectSpec(LoadStoreSpec):
    keys: tuple[bytes, ...]
    request_id: str
    hint: dict | None = None


class Request(msgspec.Struct):
    id: int
    kind: Literal["query", "hint", "finish", "touch", "poll"]
    request_id: str = ""
    keys: list[bytes] = msgspec.field(default_factory=list)
    hint: Any = None


class Response(msgspec.Struct):
    id: int
    statuses: list[list[str | None]] = msgspec.field(default_factory=list)
    events: list[dict[str, Any]] = msgspec.field(default_factory=list)
    stats: list[list[Any]] = msgspec.field(default_factory=list)
    error: str | None = None
    observations: list[dict[str, Any] | None] = msgspec.field(default_factory=list)
    # A nonzero count replaces an entire rank's LOCAL_G2 HIT vector.
    # RankQuorum checks it against that owner's original request length.
    local_hits: int = 0


def compact_ready(config):
    if os.getenv("D35_COMPACT_READY") != "1":
        return False
    extra = config.extra_config
    if not (
        extra.get("direct_mla_single") is True
        and extra.get("d35_family") == "glm53"
        and config.parallel.world_size == config.parallel.tp_size == 4
        and os.getenv("D35_ROLE") == "agg"
    ):
        raise ValueError("D35_COMPACT_READY requires single-copy GLM-5.3 aggregate TP4")
    return True


def metadata_endpoint(config, rank) -> str:
    directory = os.environ.get("KVCR_DIRECT_META_DIR")
    if not directory or not Path(directory).is_absolute():
        raise ValueError(
            "KVCR_DIRECT_META_DIR must be an explicit absolute IPC directory"
        )
    identity = msgspec.msgpack.encode(
        [config.engine_id, config.parallel.data_parallel_index, rank]
    )
    digest = hashlib.sha256(identity).hexdigest()[:24]
    path = str(Path(directory) / f"kvcr-direct-{digest}.sock")
    if len(os.fsencode(path)) > 100:
        raise ValueError("KVCR_DIRECT_META_DIR produces an overlong IPC socket path")
    return f"ipc://{path}"


class MetadataClient:
    """Scheduler-owned DEALER. All sends/receives are nonblocking and bounded.

    The worker ROUTER receives exactly [identity, msgpack(Request)] and replies
    [identity, msgpack(Response)]. It must acknowledge every request, including
    hint/finish/touch/poll. Context ownership remains with the caller/ZMQ singleton.
    """

    def __init__(self, config, *, rank, context=None, max_pending: int = 1024):
        if max_pending <= 0:
            raise ValueError("max_pending must be positive")
        self._max_pending = max_pending
        self._bounded_drain = os.getenv("D35_BOUNDED_DRAIN") == "1"
        self._next_id = 0
        self._pending: set[int] = set()
        self._outbox: deque[tuple[int, bytes]] = deque()
        self._closed = False
        endpoint = metadata_endpoint(config, rank)
        self.socket = (context or zmq.Context.instance()).socket(zmq.DEALER)
        self.socket.setsockopt(zmq.LINGER, 0)
        self.socket.setsockopt(zmq.SNDHWM, max_pending)
        self.socket.setsockopt(zmq.RCVHWM, max_pending)
        self.socket.connect(endpoint)

    def request(self, kind, request_id="", keys=(), hint=None) -> int:
        if self._closed:
            raise RuntimeError("metadata client is closed")
        if len(self._pending) >= self._max_pending:
            raise BufferError("metadata request window is full")
        request_id_number = self._next_id
        request = Request(request_id_number, kind, request_id, list(keys), hint)
        payload = msgspec.msgpack.encode(request)
        self._next_id += 1
        self._pending.add(request_id_number)
        self._outbox.append((request_id_number, payload))
        return request_id_number

    def flush(self) -> None:
        while self._outbox:
            try:
                self.socket.send(self._outbox[0][1], zmq.NOBLOCK)
            except zmq.Again:
                break
            self._outbox.popleft()

    def drain(self) -> list[Response]:
        responses = []
        # A dedicated DEALER gets one reply per sent request. The scheduler
        # owns both queues. Unsent requests and requests already acknowledged
        # cannot generate replies. Never change the number or order of polls.
        limit = self._max_pending
        if self._bounded_drain:
            limit = len(self._pending) - len(self._outbox)
        for _ in range(limit):
            try:
                payload = self.socket.recv(zmq.NOBLOCK)
            except zmq.Again:
                break
            response = msgspec.msgpack.decode(payload, type=Response)
            if response.id not in self._pending or (
                self._bounded_drain
                and self._outbox
                and response.id >= self._outbox[0][0]
            ):
                raise ValueError(
                    f"unknown or duplicate metadata response {response.id}"
                )
            self._pending.remove(response.id)
            responses.append(response)
        return responses

    def has_pending_work(self) -> bool:
        return bool(self._pending)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self.socket.close(0)
            self._outbox.clear()
            self._pending.clear()


# Each rank holds an exclusive lock over its advisory byte in the IPC
# directory. A stale or malformed notice means poll. Inventory and
# acknowledgements always travel on the sequenced channel.
def _notice_path(config, rank):
    return metadata_endpoint(config, rank).removeprefix("ipc://") + ".notice"


class _NoticeWriter:
    def __init__(self, fd):
        self.fd = fd
        self.value = 1

    def mark(self, pending):
        value = int(bool(pending))
        if self.fd is None or value == self.value:
            return
        try:
            if os.pwrite(self.fd, bytes((value,)), 0) != 1:
                self.close()
                return
            self.value = value
        except OSError:
            # Dropping the lock forces ordinary polling. A failed hint must
            # never interrupt delivery of the real inventory callback.
            self.close()

    def close(self):
        if self.fd is not None:
            fd, self.fd = self.fd, None
            try:
                os.close(fd)
            except OSError:
                pass


def notice_writer(config):
    path = _notice_path(config, config.parallel.rank)
    fd = os.open(path, os.O_EXCL | os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if os.write(fd, b"\x01") != 1:
            raise RuntimeError("Cannot initialize the rank notice")
        return _NoticeWriter(fd)
    except BaseException:
        os.close(fd)
        raise


class PollHints:
    """Only the scheduler thread reads, opens and closes these notices."""

    def __init__(self, config):
        self.paths = [_notice_path(config, rank) for rank in range(4)]
        self.pages = {}
        self.deadline = 0.0
        self.skipped = 0
        self.sent = 0

    def _clean(self, path):
        if path not in self.pages:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            try:
                info = os.fstat(fd)
                self.pages[path] = (fd, info.st_dev, info.st_ino)
            except BaseException:
                os.close(fd)
                raise
        fd, dev, ino = self.pages[path]
        info = os.stat(path, follow_symlinks=False)
        if not (
            (info.st_dev, info.st_ino) == (dev, ino)
            and stat.S_ISREG(info.st_mode)
            and stat.S_IMODE(info.st_mode) == 0o600
            and info.st_nlink == 1
            and info.st_uid == os.geteuid()
            and info.st_size == 1
        ):
            return False
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return os.pread(fd, 1, 0) == b"\0"
        # The writer closed or died. A stale zero is not a live rank.
        fcntl.flock(fd, fcntl.LOCK_UN)
        return False

    def clean(self, now):
        if now >= self.deadline:
            return False
        try:
            return all(self._clean(path) for path in self.paths)
        except OSError:
            return False

    def close(self):
        for fd, _, _ in self.pages.values():
            os.close(fd)
        self.pages.clear()
