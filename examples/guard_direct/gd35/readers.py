# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TP4 copies from claimed Guard slots into each reader's own GPU pages.

The owner keeps each public fetch claim until exchange returns. A mapping
protects the backing file, never the contents of an individual slot. A lost
peer or ambiguous copy is fatal to the entire TP group. Never close a failed
reader or release its claims while another rank could still be reading.
"""

import hashlib
import json
import os
import socket
import time
from contextlib import ExitStack
from pathlib import Path

import msgspec

from .layout import _ReaderRows
from .local_batch import _Batch, _Cuda, _Pending
from .ownership import low_owner

_RANKS = range(4)
_TIMEOUT = 180
_PACKET = 32 * 1024
_RETAINED = []


def _segments(rank, slots):
    # Ranks 0,1 live on the first CPU and 2,3 on the second. Each wave
    # starts on a different owner per rank, alternating NUMA sockets.
    for base in range(0, max(map(len, slots.values())), 4):
        for delta in (0, 2, 1, 3):
            i = rank ^ delta
            if base < len(slots[i]):
                yield i, base, base + 4


def _socket():
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    sock.settimeout(_TIMEOUT)
    return sock


def _connect(rank, resources):
    """One duplex socket per pair in the launcher's private directory."""
    root = Path(os.environ["DIRECT_RUN_DIR"])
    paths = [str(root / f"readers-{i}") for i in _RANKS]
    peers = {}
    with _socket() as listener:
        listener.bind(paths[rank])
        listener.listen(4)
        deadline = time.monotonic() + _TIMEOUT
        for i in range(rank):
            peer = resources.enter_context(_socket())
            while True:
                try:
                    peer.connect(paths[i])
                    break
                except (FileNotFoundError, ConnectionRefusedError):
                    if time.monotonic() >= deadline:
                        raise
                    time.sleep(0.02)
            peer.sendall(bytes([rank]))
            peers[i] = peer
        for _ in range(3 - rank):
            peer = resources.enter_context(listener.accept()[0])
            peer.settimeout(_TIMEOUT)
            (i,) = peer.recv(2)
            if not rank < i < 4 or i in peers:
                raise RuntimeError("Invalid TP4 reader handshake")
            peers[i] = peer
    return peers


class SharedReaders:
    """One ordered executor per rank, completely independent of model NCCL."""

    def __init__(self, rank, layout, client):
        local = client._pool_hold
        if not (
            isinstance(local, _Batch)
            and local.pinned
            and rank in _RANKS
            and local.rank == rank
            and local.gpu.device_Id == layout.device_index
            and local.gpu.addr == layout.regions[0]["addr"]
            and local.gpu.count == layout.count
            and local.size == layout.page_bytes == local.gpu.stride
            and layout.labels == (local.gpu.label,)
        ):
            raise ValueError("Shared reads require the pinned, packed TP4 layout")
        self.rank = rank
        self.owner = layout.owner
        self.device = layout.device_index
        self.size = local.size
        self.gpu = local.gpu
        self.capacity = local.host.count
        self.cuda = _Cuda(self.device)
        self.connections = ExitStack()
        self.attachments = []
        self.addresses = {rank: local.addr}
        self.pending = None
        self.active = self.poisoned = self.closed = False
        self.jobs = self.pages = self.misses = 0
        self.striped = os.getenv("D35_STRIPED_H2D") == "1"
        self.blocking = os.getenv("D35_READER_BLOCKING") == "1"
        gather = os.getenv("D35_READER_TRITON") == "1"
        self.sm_percent = int(os.getenv("D35_GATHER_PERCENT", "100" if gather else "0"))
        if self.sm_percent not in ((40, 50, 60, 100) if gather else (0,)):
            raise ValueError("Partial gathers require the Triton TP4 reader")
        self.split = None
        self.gathered_pages = 0
        self.burst = int(os.getenv("D35_DMA_WINDOW_PAGES", "0"))
        native = os.getenv("D35_READER_NATIVE") == "1"
        if self.burst not in (0, 4, 8, 16, 32) or (
            self.burst and (not self.blocking or gather)
        ):
            raise ValueError(
                "Windowed H2D requires blocking DMA in 4, 8, 16 or 32 page batches"
            )
        # Bound this reader to eight pending pages without taking the
        # Python GIL to refill the queue. CUDA still chooses stream order.
        if self.burst == 4 and not native:
            raise ValueError("Four-page DMA requires native submission")
        self.drain = int(os.environ.get("D35_DMA_DRAIN_PAGES", "0"))
        if self.drain and (not native or not self.burst or self.drain % self.burst):
            raise ValueError("DMA drain must span a whole number of native bursts")
        self.submitter = None
        if native:
            if not self.burst:
                raise ValueError("Native submission requires a bounded DMA window")
            from .reader_submit import Submitter

            self.submitter = Submitter()
            if self.drain and self.submitter.drain_pages != self.drain:
                raise RuntimeError("Native DMA drain configuration changed")
        self.fences = None
        self.completion = None
        self.kernel = None
        if self.submitter is None and os.getenv("D35_NATIVE_EVENT_SPIN", "0") != "0":
            raise ValueError("Native event spin requires native DMA")
        try:
            self.peers = _connect(rank, self.connections)
            self._map(local)
            if gather:
                from .reader_triton import ReaderKernel

                if self.gpu.addr % 8:
                    raise ValueError("Unaligned TP4 gather destination")
                self.kernel = ReaderKernel(
                    self.cuda.rt,
                    self.addresses.values(),
                    self.size,
                    self.gpu.count,
                    int(os.getenv("D35_READER_SMS", "12")),
                    # This private _Cuda only delivers. Its unused second
                    # stream can run a gather beside the H2D copy engine.
                    self.cuda.streams["deliver" if self.sm_percent == 100 else "fill"],
                )
                if self.sm_percent != 100:
                    self.split = _Split(self.cuda, self.kernel, self.sm_percent)
            self._barrier(b"pinned")
        except BaseException:
            self.close()
            raise
        self._report("start")

    def _gather(self, payload):
        if len(payload) > _PACKET:
            raise ValueError("TP4 reader packet too large")
        for peer in self.peers.values():
            if peer.send(payload) != len(payload):
                raise RuntimeError("Incomplete TP4 reader send")
        results = {self.rank: payload}
        for i, peer in self.peers.items():
            data = peer.recv(_PACKET + 1)
            if not data or len(data) > _PACKET:
                raise RuntimeError("Lost TP4 reader or oversized packet")
            results[i] = data
        return results

    def _barrier(self, tag):
        if any(entry != tag for entry in self._gather(tag).values()):
            raise RuntimeError("Mismatched TP4 reader phase")

    def _map(self, local):
        from kvcr.service.memory import KVCRPoolAttachment, KVCRPoolSpec

        attachment = local.hold._attachment
        spec = attachment._spec
        if (
            attachment.data_address != local.addr
            or spec.data_bytes // self.size != self.capacity
        ):
            raise ValueError("Unexpected Guard slot region")
        geometry = (self.gpu.label, self.size, spec.data_bytes)
        hello = msgspec.msgpack.encode((self.rank, geometry, spec))
        seen = set()
        for i, record in self._gather(hello).items():
            peer, shape, other = msgspec.msgpack.decode(
                record, type=tuple[int, tuple[str, int, int], KVCRPoolSpec]
            )
            identity = (other.device, other.inode)
            if (
                peer != i
                or shape != geometry
                or other.data_bytes != spec.data_bytes
                or identity in seen
            ):
                raise ValueError("Mismatched or aliased TP4 reader pools")
            seen.add(identity)
            if i != self.rank:
                # attach checks device, inode, file mode, size and shared lock.
                mapping = KVCRPoolAttachment.attach(other)
                address = mapping.data_address
                if self.cuda.rt.cudaHostRegister(address, other.data_bytes):
                    self.cuda.rt.cudaGetLastError()
                    mapping.close()
                    raise RuntimeError("Cannot pin peer Guard pool")
                self.attachments.append(mapping)
                self.addresses[i] = address

    def exchange_group(self, jobs):
        """Fuse one certified step. Keep the per-job miss contract on every rank."""
        schedule = (
            jobs[0].reader_seq,
            tuple((j.job_id, len(j.full_mapping)) for j in jobs),
        )
        mapping, slots = {}, {}
        for job in jobs:
            mapping.update(job.full_mapping)
            slots.update(job.owner_slots)
        if self.exchange(
            jobs[0].job_id, mapping, slots, any(j.failed for j in jobs), group=schedule
        ):
            return (True,) * len(jobs)
        # The unanimous miss precedes any DMA. Replay in the agreed order
        # with the same live claims to identify just the failed requests.
        return tuple(
            self.exchange(j.job_id, j.full_mapping, j.owner_slots, bool(j.failed))
            for j in jobs
        )

    def exchange(
        self, job_id, full_mapping, owner_slots, failed, *, group=None, input_gate=None
    ):
        """Return False for a coordinated miss. Any exception poisons the group."""
        if self.closed or self.active or self.poisoned:
            raise RuntimeError("TP4 reader cannot accept another exchange")
        self.active = True
        try:
            return self._exchange(
                job_id, full_mapping, owner_slots, failed, group, input_gate
            )
        except BaseException:
            self.poisoned = True
            _RETAINED.append(self)
            self.connections.close()
            raise
        finally:
            self.active = False

    def _exchange(
        self, job_id, full_mapping, owner_slots, failed, group=None, input_gate=None
    ):
        indices = set(full_mapping.values())
        if not (
            full_mapping
            and len(indices) == len(full_mapping)
            and all(type(k) is int and 0 < k < self.gpu.count for k in indices)
        ):
            raise ValueError("Invalid TP4 reader destination")
        if type(full_mapping) is _ReaderRows and self.owner is low_owner:
            groups = full_mapping.groups
        else:
            groups = [[] for _ in _RANKS]
            for key in full_mapping:
                groups[self.owner(key)].append(key)
        mine = groups[self.rank]
        if set(owner_slots) - set(mine):
            raise ValueError("Claim belongs to another job or owner")
        # Each rank has its own physical GPU page numbers. Compare ordered
        # keys rather than destinations. Fetch completions can arrive in any order.
        keys = tuple(full_mapping)
        digest = hashlib.blake2b(
            msgspec.msgpack.encode((group, keys) if group else keys), digest_size=16
        ).digest()
        slots = [] if failed else [owner_slots[k] for k in mine]
        payload = msgspec.msgpack.encode((job_id, digest, bool(failed), slots))
        peer_slots = {}
        missed = False
        for i, record in self._gather(payload).items():
            job, identity, miss, offsets = msgspec.msgpack.decode(
                record, type=tuple[int, bytes, bool, list[int]]
            )
            if job != job_id or identity != digest:
                raise RuntimeError("Divergent TP4 reader schedule")
            if miss:
                missed = True
                continue
            if (
                len(offsets) != len(groups[i])
                or len(set(offsets)) != len(offsets)
                or any(k < 0 or k >= self.capacity for k in offsets)
            ):
                raise ValueError("Invalid Guard slots")
            peer_slots[i] = offsets
        if missed:
            if not group:
                self.misses += 1
            return False
        segments = (
            _segments(self.rank, peer_slots)
            if self.striped
            else ((i, 0, len(v)) for i, v in peer_slots.items())
        )
        sources, destinations = [], []
        for i, lo, hi in segments:
            for key, slot in zip(groups[i][lo:hi], peer_slots[i][lo:hi], strict=True):
                sources.append(self.addresses[i] + slot * self.size)
                destinations.append(self.gpu.addr + full_mapping[key] * self.size)
        if len(sources) != len(full_mapping):
            raise RuntimeError("Incomplete TP4 reader batch")

        # No active model page aliases these destinations. Only the owner
        # actor releases its claims, after all readers have finished DMA.
        self.cuda.torch.cuda.set_device(self.device)
        self.pending = self.cuda.prepare("deliver", sources, destinations, self.size)
        if self.blocking:
            # Let the host thread sleep during DMA. This executor has only
            # one active batch, and a failed launch poisons it permanently.
            # _Cuda.launch records this event anew after each batch.
            if self.completion is None:
                self.completion = self.cuda.torch.cuda.Event(blocking=True)
            self.pending.event = self.completion
        if input_gate is not None:
            # Only this rank's reader sleeps, with every source claimed.
            # Wait before calling the native API because it permits ANY
            # source access order. A CUDA error poisons the exchange.
            if self.submitter is None or group is not None:
                raise RuntimeError("Expected an individual native restore")
            input_gate.wait()
        if self.submitter is not None:
            self.submitter.submit(self.pending, self.burst)
        elif self.burst and len(sources) > self.burst:
            if self.fences is None:
                self.fences = tuple(
                    self.cuda.torch.cuda.Event(blocking=True) for _ in range(2)
                )
            _windowed(self.cuda, self.pending, self.burst, self.fences)
        elif self.kernel is None:
            self.cuda.launch(self.pending)
        elif self.split is not None:
            self.gathered_pages += self.split.submit(self.pending)
        else:
            self.kernel.submit(self.pending)
            self.gathered_pages += len(sources)
        if self.submitter is None:
            self.pending.event.synchronize()
        self.pending = None
        self._barrier(b"done" + digest)
        # Count logical jobs to preserve the per-job receipt reconciliation.
        self.jobs += len(group[1]) if group else 1
        self.pages += len(sources)
        return True

    def _report(self, stage):
        print(
            "DIRECT_SHARED_READERS",
            json.dumps(
                dict(
                    stage=stage,
                    reader_rank=self.rank,
                    striped=self.striped,
                    blocking=self.blocking,
                    gather_programs=self.kernel.programs if self.kernel else 0,
                    gather_percent=self.sm_percent,
                    gathered_pages=self.gathered_pages,
                    dma_window_pages=self.burst,
                    dma_drain_pages=self.drain,
                    native_submission=self.submitter is not None,
                    native_event_spin=(
                        getattr(self.submitter, "native_event_spin", False) is True
                    ),
                    jobs=self.jobs,
                    misses=self.misses,
                    pages=self.pages,
                    h2d_bytes=self.pages * self.size,
                )
            ),
            flush=True,
        )

    def close(self):
        if self.closed:
            return
        if self.active or self.poisoned or self.pending is not None:
            raise RuntimeError("Cannot unpin a failed or active TP4 reader")
        self.connections.close()
        while self.attachments:
            mapping = self.attachments[-1]
            if self.cuda.rt.cudaHostUnregister(mapping.data_address):
                _RETAINED.append(self)
                raise RuntimeError("Cannot unpin peer Guard pool")
            self.attachments.pop().close()
        self.closed = True
        self._report("stop")


class _Split:
    """Split a certified list of distinct output pages across two streams.

    The full descriptor arrays stay with the reader. The original completion
    event joins both producers before anyone can enter the all-reader barrier.
    Any partial failure poisons the reader and retains the buffers and claims.
    """

    def __init__(self, cuda, kernel, percent):
        self.cuda = cuda
        self.kernel = kernel
        self.percent = percent
        self.done = cuda.torch.cuda.Event()

    def submit(self, pending):
        src, dst, sizes = pending.descriptors
        n = len(src)
        sm = self.kernel.stream
        dma = pending.stream
        if (
            pending.direction != "deliver"
            or not n
            or n != len(dst)
            or n != len(sizes)
            or sm is dma
            or self.percent not in (40, 50, 60)
        ):
            raise ValueError("Invalid split TP4 restore")
        if n < 16:
            self.cuda.launch(pending)
            return 0
        # Keep full four-owner waves together on long striped transfers.
        unit = 16 if n >= 64 else 1
        cut = ((n * self.percent + 50 * unit) // (100 * unit)) * unit
        if not 0 < cut < n:
            raise RuntimeError("Empty TP4 restore partition")
        first = tuple(x[:cut] for x in pending.descriptors)
        rest = tuple(x[cut:] for x in pending.descriptors)
        # Upload gather descriptors first so they do not queue behind the
        # longer H2D. CPU views of both partitions share the retained arrays.
        self.kernel.submit(_Pending("deliver", sm, self.done, first))
        with self.cuda.torch.cuda.stream(dma):
            self.cuda.copy(*rest, is_src_access_order_any=False)
            dma.wait_event(self.done)
            pending.event.record(dma)
        return cut


def _windowed(cuda, pending, pages, fences):
    """Let small model inputs share the H2D copy engine.

    At most two restore batches are queued. Wait on the oldest batch before
    reusing its event. All descriptors stay alive until the normal final event
    and the full TP acknowledgement, also on partial launch failure.
    """
    if pending.direction != "deliver" or len(fences) != 2 or pages not in (8, 16, 32):
        raise ValueError("Invalid TP4 restore window")
    stream = pending.stream
    parts = [x.split(pages) for x in pending.descriptors]
    with cuda.torch.cuda.device(cuda.device), cuda.torch.cuda.stream(stream):
        for j, part in enumerate(zip(*parts, strict=True)):
            fence = fences[j % 2]
            if j >= 2:
                fence.synchronize()
            cuda.copy(*part, is_src_access_order_any=False)
            fence.record(stream)
        pending.event.record(stream)
