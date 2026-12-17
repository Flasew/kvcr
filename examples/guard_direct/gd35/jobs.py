# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-key API completion is distinct from safe GPU reservation release."""

import time
from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass, field


@dataclass
class DirectResult:
    job_id: int
    success: bool
    transfer_size: int
    transfer_time: float
    kind: str
    failed_block_ids: tuple[int, ...] = ()
    failed_keys: tuple[bytes, ...] = ()


@dataclass
class ForwardGate:
    """One async step, shared by the model thread and its I/O actor."""

    event: object | None = None
    recorded_ns: int | None = None
    ready_ns: int | None = None
    cancelled: bool = False

    def record(self, event, stream):
        # An unrecorded CUDA event queries as complete. Publish it last.
        if self.cancelled or self.event is not None:
            raise RuntimeError("Invalid direct forward gate state")
        event.record(stream)
        self.recorded_ns = time.monotonic_ns()
        self.event = event

    def ready(self):
        if self.ready_ns is None:
            if self.event is None or not self.event.query():
                return False
            self.ready_ns = time.monotonic_ns()
        return True


@dataclass
class IOJob:
    job_id: int
    kind: str
    request_id: str
    mapping: dict
    ready_event: object
    hint: object
    page_bytes: int
    submitted_ns: int = field(default_factory=time.monotonic_ns)
    ready_ns: int | None = None
    first_api_ns: int | None = None
    last_api_ns: int | None = None
    pending_keys: set = field(init=False)
    batches: dict = field(default_factory=dict)
    successful: set = field(default_factory=set)
    failed: set = field(default_factory=set)
    unsent: list = field(init=False)
    full_mapping: dict | None = None
    stripes: deque[dict] = field(default_factory=deque)
    exchanges: list[Future] = field(default_factory=list)
    exchange_failed: bool = False
    forward_gate: ForwardGate | None = None

    def __post_init__(self):
        self.pending_keys = set(self.mapping)
        self.unsent = list(self.mapping)

    def add_operation(self, handle, keys):
        keys = set(keys)
        if handle in self.batches or not keys <= self.pending_keys:
            raise ValueError("Invalid native batch ownership")
        self.batches[handle] = keys
        if self.first_api_ns is None:
            self.first_api_ns = time.monotonic_ns()

    def complete(self, handle, entries):
        remaining = self.batches.get(handle)
        if remaining is None or not set(entries) <= remaining:
            raise ValueError("Unknown/duplicate native completion key")
        for key, entry in entries.items():
            (self.successful if entry.success else self.failed).add(key)
            self.pending_keys.remove(key)
            remaining.remove(key)
        self.last_api_ns = time.monotonic_ns()
        if not remaining:
            del self.batches[handle]

    def releasable(self, hazards):
        return (
            not self.pending_keys
            and not self.batches
            and not hazards.blocks((self.full_mapping or self.mapping).values())
        )

    def result(self):
        if self.pending_keys or self.batches:
            raise RuntimeError("GPU job is still in flight")
        rows = self.full_mapping or self.mapping
        failed = set(rows) if self.exchange_failed else self.failed
        return DirectResult(
            self.job_id,
            not failed,
            len(self.successful) * self.page_bytes,
            (time.monotonic_ns() - self.submitted_ns) / 1e9,
            self.kind,
            tuple(sorted({rows[k] for k in failed})) if self.kind == "load" else (),
            tuple(k for k in rows if k in failed),
        )
