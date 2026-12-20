# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Direct GPU endpoints with one owner of KVCR's caller API.

The scheduler's existing job fences retain physical GPU pages. This adapter
acks only completed, non-hazardous jobs; misses have explicit invalid IDs.
"""

import ctypes
import hashlib
import json
import os
import queue
import threading
import time
import traceback
import uuid
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import msgspec
import zmq
from vllm.v1.kv_offload.base import OffloadingWorker, get_offload_block_hash

from .distributed import rank_hint
from .fanout import Fanout
from .hazards import GPUHazards
from .hint_scope import external_hash
from .idle_poll import IdlePoll
from .jobs import DirectResult, ForwardGate, InputGate, IOJob
from .layout import PackedLayout
from .ownership import FIRST, LOW, low_owner, placement, stripes
from .visibility import GPUVisibility

# Failed close cannot let Python free buffers still reachable by native DMA.
_RETAINED_NONQUIESCENT_WORKERS: list["DirectIOActor | DirectGuardWorker"] = []


DIRECT_TRANSPORT = dict(
    UCX_NET_DEVICES="mlx5_0:1",
    UCX_TLS="rc,cuda_copy",
    UCX_MAX_RMA_RAILS="1",
    NIXL_UCX_SGL_ENABLE="1",
    KVCR_NVTX_LEVEL="off",
)


def direct_transport_environment():
    """Read Python's mapping AND the C environment consumed by native UCX."""
    libc = ctypes.CDLL(None)
    libc.getenv.argtypes = [ctypes.c_char_p]
    libc.getenv.restype = ctypes.c_char_p
    native = {}
    for name in DIRECT_TRANSPORT:
        value = libc.getenv(name.encode())
        native[name] = value.decode() if value is not None else None
    return dict(
        python={name: os.environ.get(name) for name in DIRECT_TRANSPORT}, libc=native
    )


def prepare_direct_transport(rank, agent, *, rank_nics=False):
    """Direct Guard's exclusive NIC contract; no generic framework env policy."""
    prior = direct_transport_environment()
    if rank not in range(4):
        raise ValueError(f"Unexpected TP4 rank {rank}")
    device = f"mlx5_{rank if rank_nics else 0}:1"
    expected = dict(DIRECT_TRANSPORT, UCX_NET_DEVICES=device)
    os.environ["UCX_NET_DEVICES"] = device
    effective = direct_transport_environment()
    if any(values != expected for values in effective.values()):
        raise RuntimeError(
            "Direct Guard transport flags differ from the single-NIC contract"
        )
    return dict(
        schema_version=1,
        rank=rank,
        pid=os.getpid(),
        agent=agent,
        owner_tid=threading.get_native_id(),
        prior=prior,
        effective=effective,
        configured_monotonic_ns=time.monotonic_ns(),
    )


class Keys:
    """Match vLLM's integer event hash, excluding the four-byte group ID."""

    @staticmethod
    def encode_to_router(key: bytes) -> int:
        return external_hash(get_offload_block_hash(key))


class _StoreDispatch:
    """Fence exactly one synchronous vLLM dispatch of prior-step writes."""

    def __init__(self, rows):
        self.rows = rows
        self.expected = tuple(rows)
        self.first = self.expected[0][0]
        self.size = len(self.expected)
        self.published = 0
        self.thread = threading.get_ident()
        self.stream = self.handle = self.event = self.wait = None

    def marker(self, job_id, spec, stream, device):
        import torch

        if self.published >= len(self.expected):
            raise RuntimeError("Extra deferred store")
        if (
            len(self.rows) != self.size
            or self.rows[self.published] is not self.expected[self.published]
        ):
            raise RuntimeError("Deferred store queue changed")
        jid, _, dst = self.expected[self.published]
        if job_id != jid or spec is not dst or stream.device.index != device:
            raise RuntimeError("Deferred store identity or device changed")
        if self.event is None:
            # The pinned bridge only resolves CPU pointers between these
            # submissions. All writes precede this first record.
            self.stream = stream
            self.handle = stream.cuda_stream
            self.event = torch.cuda.Event(blocking=True)
            self.event.record(stream)
        elif stream.device != self.stream.device or stream.cuda_stream != self.handle:
            raise RuntimeError("Deferred store stream changed")
        return self.event


def _reader_mode(config, layout):
    """Agree at the existing geometry handoff, before any private collective."""
    mode = os.getenv("D35_READERS_ONLY")
    root = Path(os.environ["DIRECT_RUN_DIR"])
    paths = [root / f"reader-mode-{i}" for i in range(4)]
    if mode is not None:
        # Low ownership already checks the single-copy TP4 GLM 5.3 prefetch
        # geometry and excludes move, retention and action hints.
        valid = (
            mode in ("0", "1")
            and layout.owner is low_owner
            and layout.page_bytes == 3452528
            and layout.device_index == config.parallel.rank
            and os.getenv("D35_N196") == "prefetch"
            and os.getenv("D35_SUBMIT_AFTER") == "sample"
            and os.getenv("D35_TP_BATCH", "0") == "0"
            and os.getenv("D35_READER_GROUP", "0") == "0"
            and all(
                os.getenv(k) == "1"
                for k in (
                    "D35_LOCAL_BATCH",
                    "D35_READERS",
                    "D35_PEER_READERS",
                    "D35_EARLY_READERS",
                    "D35_READER_NATIVE",
                    "D35_READER_BLOCKING",
                )
            )
        )
        with paths[config.parallel.rank].open("x") as f:
            f.write(mode if valid else "invalid")
    layout.wait_for_guard(config)
    # Guard starts only after every rank has published its layout.
    if mode is None:
        if any(p.exists() for p in paths):
            raise RuntimeError("Mixed TP4 reader modes")
    elif not valid or any(not p.is_file() or p.read_text() != mode for p in paths):
        raise RuntimeError("Mixed or unsupported TP4 reader modes")
    return mode


class DirectIOActor(threading.Thread):
    _reader_mode = None

    _compact_hit = None

    def __init__(
        self,
        config,
        layout,
        *,
        client_factory=None,
        visibility=None,
        device_setup=None,
        endpoint=None,
    ):
        super().__init__(name="kvcr-direct-io", daemon=True)
        self.config = config
        self.layout = layout
        self.incoming: queue.Queue[IOJob | tuple[IOJob, ...]] = queue.Queue(maxsize=256)
        self.completed: queue.Queue[DirectResult | tuple[DirectResult, ...]] = (
            queue.Queue()
        )
        self.ready = threading.Event()
        self.stop_requested = threading.Event()
        self.idle_poll = IdlePoll() if os.getenv("D35_IDLE_POLL") == "1" else None
        self.wakeup = self.idle_poll or threading.Event()
        self.reader_wake = os.getenv("D35_READER_WAKE") == "1"
        if self.reader_wake and self.idle_poll is None:
            raise ValueError("D35_READER_WAKE requires D35_IDLE_POLL=1")
        self._reader_sleeps = 0
        self.store_waiter = None
        self._store_waits = {}
        if os.getenv("D35_STORE_WAKE") == "1":
            if self.idle_poll is None:
                raise ValueError("D35_STORE_WAKE requires D35_IDLE_POLL=1")
            import torch

            # Separate from the TP exchange executor. A slow forward must
            # never hold up a restore whose source is already available.
            self.store_waiter = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="store-ready",
                initializer=torch.accelerator.set_device_index,
                initargs=(layout.device_index,),
            )
        self.error = None
        self.quiescent = False
        self.client: Any = None
        self.control = None
        self.client_factory = client_factory
        self.visibility = visibility
        self.device_setup = device_setup
        self.endpoint = endpoint
        self.jobs = OrderedDict()
        self.single = config.extra_config.get("direct_mla_single", False)
        self.owner = placement(config)
        from .protocol import compact_ready

        if compact_ready(config):
            from kvcr.types import CacheTier, QueryStatus

            self._compact_hit = (QueryStatus.HIT, CacheTier.LOCAL_G2)
        if getattr(layout, "owner", self.owner) is not self.owner:
            raise ValueError("Guard actor and packed layout owners differ")
        self.load_order = deque()
        self.executor = None
        self.fanout = None
        self.readers = None
        self.operation_jobs = {}
        self._notice = None
        self.inventory = []
        self.pending_stats = {}
        self._replies: deque[list[bytes]] = deque()
        self.finished_requests = OrderedDict()
        self.agent = "KVCR-DIRECT-" + uuid.uuid4().hex
        self.hazards = GPUHazards(self.agent, self.layout.labels)
        self.last_stats = 0.0
        self._load_streak = 0
        self.chunk_limit = int(
            config.extra_config.get("direct_keys_per_operation", 256)
        )
        self.stripe_limit = min(self.chunk_limit, 64)
        self.reader_drain = os.getenv("D35_READER_DRAIN") == "1"
        if not 1 <= self.chunk_limit <= 4096:
            raise ValueError("Invalid direct keys-per-operation bound")

    def _resilience(self, error):
        from kvcr.types import TransferError

        if not isinstance(error, TransferError):
            raise error
        self.hazards.observe(error)
        print(
            "DIRECT_GPU_HAZARD",
            json.dumps(
                dict(
                    rank=self.config.parallel.rank,
                    op_handle=error.op_handle,
                    state=error.state,
                    active=len(self.hazards.active),
                )
            ),
            flush=True,
        )

    def _submit_hint(self, hint, request_id):
        from kvcr.hints.hint_types import KvHintsEnvelope

        envelope = msgspec.convert(hint, type=KvHintsEnvelope)
        self.client.submit_hint(envelope, request_id)

    def _enqueue_inventory(self, event):
        # The caller API serializes this sink with metadata handling on the
        # I/O actor. Mark before appending. Only this actor clears the notice.
        if self._notice is not None:
            self._notice.mark(True)
        self.inventory.append(
            dict(keys=list(event.keys), removed=event.removed, tier=event.tier.name)
        )

    def _notice_busy(self):
        # Snapshots only veto a skip. Job completion and inventory still use
        # their original queues and the scheduler checks its own live jobs.
        core = self.client._core
        progress = core._progress
        pools = core._local_dram._pools
        return bool(
            self.inventory
            or self.pending_stats
            or self._replies
            or self.jobs
            or self.operation_jobs
            or self._store_waits
            or self.hazards.active
            or not self.incoming.empty()
            or core._outstanding_operations
            or core._completion_queue
            or core._inventory_events
            or core._pending_progress_items
            or core._background_items
            or progress._in_flight_ops
            or progress._active_transfers
            or progress._completed_backlog
            or progress._caller_backlog
            or not progress._submissions.empty()
            or not progress._completed.empty()
            or pools.source_operations
            or not pools._source_state.completions.empty()
        )

    def _create_client(self):
        # Each TP rank owns a separate process. Set its device before KVCR
        # imports NIXL. The separate standby service never changes its env.
        rank = self.config.parallel.rank
        extra = self.config.extra_config
        self.transport_proof = prepare_direct_transport(
            rank, self.agent, rank_nics=extra.get("direct_rank_nics", False)
        )
        from kvcr import KVCR, KVCRBindings
        from kvcr.runtime import control_channels

        if "d35_family" in self.config.extra_config:
            import logging

            import kvcr

            file = Path(os.environ["D35_RECEIPTS"]) / f"hints-{rank}.log"
            logger = logging.getLogger("kvcr.hints.dispatcher")
            logger.setLevel(logging.DEBUG)
            audit = logging.FileHandler(file)
            audit.setFormatter(logging.Formatter("%(created)f %(message)s"))
            logger.addHandler(audit)
            logger.propagate = False
            logger.info("Native KVCR %s", kvcr.__file__)

        control_channels._TIMEOUT_SECONDS = 1200
        from vllm.distributed.kv_transfer.kv_connector.v1.offloading.metrics import (
            OffloadingConnectorStats,
        )

        from kvcr.config import (
            KVCRBackendConfigs,
            KVCRConfig,
            KVCRGuardConfig,
            RemoteFWDramOptions,
        )
        from kvcr.types import CacheTier, RegionDescriptor

        ports = extra.get("control_ports", list(range(17771, 17779)))
        host = extra.get("control_advertise_host", "127.0.0.1")
        self.control = control_channels.ZmqPeerControlChannel(host, ports[rank], host)

        def inventory(event):
            if event.tier is not CacheTier.LOCAL_G2:
                raise RuntimeError("Unexpected direct inventory tier")
            self._enqueue_inventory(event)

        from .place import endpoint

        socket_path, slot = endpoint(extra["guard_socket_path"], rank)
        arguments = (
            KVCRConfig(
                nixl_agent_name=self.agent,
                pool_layouts=self.layout.pool_layouts,
                enable_telemetry=True,
                operation_timeout_ms=30000,
                abandon_timeout_ms=60000,
                nixl_listen_port=0,
                startup_timeout_seconds=900,
            ),
            KVCRBindings(
                framework_control=self.control,
                key_adapter=Keys(),
                inventory_sink=inventory,
                stats_factory=OffloadingConnectorStats,
                on_resilience_event=self._resilience,
            ),
            KVCRBackendConfigs(
                framework_regions=[RegionDescriptor(**r) for r in self.layout.regions],
                remote_fw_dram=RemoteFWDramOptions(
                    opportunistic_query=False,
                    eager_ctrl_connect=False,
                ),
            ),
            KVCRGuardConfig(
                kvcr_service_socket_path=socket_path,
                guard_index=slot,
                compatibility_digest=extra["compatibility_digest"],
            ),
        )
        self.transport_proof["kvcr_create_begin_ns"] = time.monotonic_ns()
        client = KVCR(*arguments)
        try:
            self.transport_proof["kvcr_create_end_ns"] = time.monotonic_ns()
            progress = client._core._progress
            self.transport_proof.update(
                nixl_initialized=(
                    progress._ready.is_set()
                    and progress._nixl_agent is not None
                    and progress.nixl_agent_metadata is not None
                ),
                nixl_progress_tid=progress._thread.native_id,
                after_create=direct_transport_environment(),
            )
            if (
                not self.transport_proof["nixl_initialized"]
                or self.transport_proof["after_create"]
                != self.transport_proof["effective"]
            ):
                raise RuntimeError(
                    "Direct Guard transport/native initialization could not be attested"
                )
            from .local_batch import install

            install(self, client)
        except BaseException:
            try:
                client.close()
            except BaseException:
                # Constructor returned native ownership: failed attestation must
                # not free registered GPU memory if cleanup cannot quiesce.
                self.client = client
                _RETAINED_NONQUIESCENT_WORKERS.append(self)
                raise
            raise
        return client

    def _proof(self):
        if not all(
            callable(getattr(self.client, name, None))
            for name in ("query_ready", "query_ready_observations")
        ):
            raise RuntimeError("Direct confirmed READY query APIs are not available")
        core = self.client._core
        rank = self.config.parallel.rank
        if "KVCR_COMPACT_LRU" in os.environ:
            wanted = os.environ["KVCR_COMPACT_LRU"]
            actual = str(int(core._compact_lru))
            if wanted != actual:
                raise RuntimeError("Direct Guard LRU activation mismatch")
            print(f"DIRECT_COMPACT_LRU {rank} {actual}", flush=True)
        if self._notice is not None or self._compact_hit is not None:
            print(
                f"DIRECT_METADATA {rank} {int(self._notice is not None)} "
                f"{int(self._compact_hit is not None)}",
                flush=True,
            )
        remote = core._remote_fw_dram
        if remote._framework_pinning or remote._options.opportunistic_query:
            raise RuntimeError("Direct requires Guard sources and confirmed queries")
        proof = dict(
            rank=rank,
            pid=os.getpid(),
            agent=self.agent,
            transport=self.transport_proof,
            framework_pinning=remote._framework_pinning,
            remote_query_mode="source_confirmed_ready",
            opportunistic_query=False,
            primary_inventory_published=False,
            primary_host_data_bytes=0,
            guard_pool_bytes=sum(
                length for _, length, _ in core._local_dram._pools._regions.values()
            ),
            framework_region_mem_types=["VRAM"],
            direct_gpu_guard=True,
            gpu_regions=self.layout.regions,
            kv_group_tokens=[g.tokens_per_block for g in self.config.groups],
            group_ids=list(self.layout.group_ids),
            tokens_per_hash=self.config.cache.tokens_per_hash,
            router_hint_block_size=self.config.extra_config.get(
                "router_hint_block_size"
            ),
            metadata_endpoint=self.endpoint,
            direct_mla_single=self.single,
            mla_owner=(LOW if self.owner is low_owner else FIRST)
            if self.single
            else None,
            data_paths=["GPU->own Guard", "own Guard->GPU"]
            + (["peer Guard->GPU"] if "d35_family" in self.config.extra_config else [])
            + (["GPU->TP peers (NCCL)"] if self.single else []),
            visibility=self.visibility.proof(),
            adapter_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        )
        if self._reader_mode == "1":
            proof["data_paths"] = [
                "GPU->own Guard",
                "peer Guard->own Guard",
                "TP4 Guard pools->GPU",
            ]
        print(
            "DIRECT_READY",
            json.dumps(
                dict(
                    rank=rank,
                    pid=os.getpid(),
                    direct_mla_single=self.single,
                    mla_owner=proof["mla_owner"],
                    pools=len(self.layout.regions),
                    group_ids=proof["group_ids"],
                    transfer_label=self.layout.labels[0],
                    kv_group_tokens=proof["kv_group_tokens"],
                    tokens_per_hash=proof["tokens_per_hash"],
                    page_bytes=self.layout.page_bytes,
                    guard_pool_bytes=proof["guard_pool_bytes"],
                    primary_host_data_bytes=0,
                    framework_pinning=remote._framework_pinning,
                    visibility=proof["visibility"],
                    transport=self.transport_proof["effective"],
                    nixl_initialized=self.transport_proof["nixl_initialized"],
                )
            ),
            flush=True,
        )
        run = Path(os.environ["DIRECT_RUN_DIR"])
        (run / f"option-a-rank-{rank}.json").write_text(json.dumps(proof) + "\n")
        (run / f"layout-rank-{rank}.json").write_text(
            json.dumps(
                dict(
                    rank=rank,
                    block_size_bytes=self.layout.page_bytes,
                    gpu_block_count=self.layout.count,
                    group_ids=self.layout.group_ids,
                    framework_host_data_bytes=0,
                )
            )
            + "\n"
        )

    def _stats(self, force=False):
        now = time.monotonic()
        if not force and now - self.last_stats < 1:
            return
        self.last_stats = now
        stats = self.client.get_stats()
        if stats is not None:
            for name, values in stats._values.items():
                kind = stats._types[name]
                for labels, value in values.items():
                    # Sharded pools have different occupancy. Without a rank
                    # label the last scheduler gauge update masks the others.
                    if (
                        self.single
                        and kind == "gauge"
                        and name.split(":")[-1] == "kvcr_state"
                        and len(labels) == 1
                        and labels[0].startswith("local_g2_")
                    ):
                        labels = (f"{labels[0]}:rank{self.config.parallel.rank}",)
                    key = (name, kind, labels)
                    if kind == "counter":
                        self.pending_stats[key] = self.pending_stats.get(key, 0) + value
                    elif kind == "gauge":
                        self.pending_stats[key] = value
                    elif kind == "histogram":
                        self.pending_stats.setdefault(key, []).extend(value)
                    else:
                        raise ValueError("Unknown native metric type")

        if self._notice is not None and self.pending_stats:
            self._notice.mark(True)

    def _flush_replies(self, socket):
        sent = False
        for _ in range(min(16, len(self._replies))):
            try:
                socket.send_multipart(self._replies[0], flags=zmq.NOBLOCK)
            except zmq.Again:
                break
            self._replies.popleft()
            sent = True
        if self._notice is not None and (sent or self._replies):
            # Clear only after sending the sequenced payload. An outstanding
            # reply or actor operation always vetoes suppression.
            self._notice.mark(self._notice_busy())

    def _metadata(self, socket):
        self._flush_replies(socket)
        for _ in range(16):
            if len(self._replies) >= 1024:
                break
            try:
                identity, payload = socket.recv_multipart(flags=zmq.NOBLOCK)
            except zmq.Again:
                break
            message = msgspec.msgpack.decode(payload)
            response = {"id": message["id"]}
            try:
                kind = message["kind"]
                request = message.get("request_id")
                if kind == "query":
                    keys = message["keys"]
                    rows = self.client.query_ready(keys, request, timeout_ms=5000)
                    compact = (
                        self._compact_hit is not None
                        and rows
                        and len(rows) == len(keys)
                        and rows.count(self._compact_hit) == len(keys)
                    )
                    if not compact:
                        response["statuses"] = [
                            [s.name, t.name if t is not None else None] for s, t in rows
                        ]
                    observations = self.client.query_ready_observations(keys, request)
                    if (
                        compact
                        and len(observations) == len(keys)
                        and observations.count(None) == len(keys)
                    ):
                        # Compress only exact local positives. Keep the ordinary
                        # query, expiry, inventory ordering and error path.
                        response["local_hits"] = len(keys)
                    else:
                        if compact:
                            response["statuses"] = [["HIT", "LOCAL_G2"] for _ in rows]
                        response["observations"] = observations
                elif kind == "hint":
                    self._submit_hint(message["hint"], request)
                elif kind == "finish":
                    self.finished_requests[request] = None
                    while len(self.finished_requests) > 4096:
                        self.finished_requests.popitem(last=False)
                    if not any(j.request_id == request for j in self.jobs.values()):
                        self.client.discard_hint(request)
                elif kind == "touch":
                    self.client.align_sequence(message["keys"], use_current_time=True)
                elif kind != "poll":
                    raise ValueError("Unknown direct metadata operation")
            except Exception as error:
                response["error"] = f"{type(error).__name__}: {error}"
            self._stats()
            response.update(
                events=self.inventory,
                stats=[
                    [name, kind, list(labels), value]
                    for (name, kind, labels), value in self.pending_stats.items()
                ],
            )
            self.inventory = []
            self.pending_stats = {}
            self._replies.append([identity, msgspec.msgpack.encode(response)])
        self._flush_replies(socket)

    def _ingest(self):
        for _ in range(16):
            try:
                item = self.incoming.get_nowait()
            except queue.Empty:
                break
            for job in item if isinstance(item, tuple) else (item,):
                if job.job_id in self.jobs:
                    raise ValueError("Duplicate live direct GPU job")
                if job.reader_seq is not None:
                    # Include earlier members of this same group in the
                    # check against the actor's outstanding transfers.
                    pages = set(job.full_mapping.values())
                    if any(
                        not pages.isdisjoint(
                            (other.full_mapping or other.mapping).values()
                        )
                        for other in self.jobs.values()
                    ):
                        raise RuntimeError("Early restore aliases a live GPU transfer")
                self.jobs[job.job_id] = job
                if job.full_mapping is not None:
                    self.load_order.append(job.job_id)
                    if job.owner_slots is None:
                        job.stripes.extend(
                            stripes(job.full_mapping, self.stripe_limit, self.owner)
                        )

    def _store_ready(self, job):
        wait = self._store_waits.get(job.job_id)
        dispatch = getattr(job, "_store_dispatch", None)
        if dispatch is not None:
            if job.ready_event is not dispatch.event:
                raise RuntimeError("Deferred store fence changed")
            # Only the I/O actor accesses dispatch.wait. Even a late arrival
            # must observe a failed synchronize before any successful query.
            if wait is None and dispatch.wait is not None:
                wait = self._store_waits[job.job_id] = dispatch.wait
        if wait is not None:
            if not wait.done():
                job._store_waited = True
                return False
            # A completion callback is only a wakeup. Keep CUDA errors fatal
            # and require a positive query on the owning actor before deposit.
            wait.result()
            if not job.ready_event.query():
                raise RuntimeError("Store CUDA event incomplete after synchronize")
            del self._store_waits[job.job_id]
            return True
        if job.ready_event.query():
            return True
        wait = self.store_waiter.submit(job.ready_event.synchronize)
        if dispatch is not None:
            dispatch.wait = wait
            job._store_wait_launched = True
        self._store_waits[job.job_id] = wait
        job._store_waited = True
        wait.add_done_callback(lambda _: self.wakeup.set())
        return False

    def _launch(self):
        from kvcr.types import MemoryRef

        # Four GET admissions then one PUT when both kinds are ready.
        # Within a kind the OrderedDict rotation is round-robin across jobs.
        loads = deque(j for j in self.jobs.values() if j.kind == "load" and j.unsent)
        stores = deque(j for j in self.jobs.values() if j.kind == "store" and j.unsent)
        drain = False
        while (loads or stores) and len(self.operation_jobs) < 16:
            if stores and (self._load_streak >= 4 or not loads):
                job = stores.popleft()
                self._load_streak = 0
            else:
                job = loads.popleft()
                self._load_streak += 1
            # A local fetch claims a host slot without touching the GPU.
            # Uncertified readers still wait at _advance_exchanges before DMA.
            if job.ready_ns is None and not job.early_claims:
                if self.store_waiter is not None and job.kind == "store":
                    if not self._store_ready(job):
                        continue
                elif not job.ready_event.query():
                    continue
                job.ready_ns = time.monotonic_ns()
            # Bind once before the first host claim. A prefetched peer
            # page goes to the local host pool, never a model destination.
            if job.first_api_ns is None and job.hint is not None:
                self._submit_hint(
                    rank_hint(job.hint, self.config.parallel.rank), job.request_id
                )
            # Shared readers exchange a complete job, so their claims do
            # not need to follow the NCCL stripe boundaries.
            limit = self.chunk_limit
            if job.owner_slots is not None and self.reader_drain:
                drain = True
            elif job.full_mapping is not None:
                limit = self.stripe_limit
            keys = job.unsent[:limit]
            if job.owner_slots is not None:
                # A copy-only hint was bound by _submit_hint above. The public
                # fetch path checks local residency first, then the registered
                # peer source. Both yield the same retained local slot.
                layout = list(self.layout.labels)
                if job.hint is None:
                    handle = self.client.fetch(keys, expected_layout=layout)
                else:
                    handle = self.client.fetch(
                        keys, request_id=job.request_id, expected_layout=layout
                    )
            else:
                refs = {
                    key: [
                        MemoryRef(
                            end_point_name=self.agent,
                            label=label,
                            element_index=job.mapping[key],
                        )
                        for label in self.layout.labels
                    ]
                    for key in keys
                }
                handle = (
                    self.client.deposit(refs, expected_layout=list(self.layout.labels))
                    if job.kind == "store"
                    else self.client.deliver(refs, job.request_id)
                )
            job.add_operation(handle, keys)
            del job.unsent[: len(keys)]
            self.operation_jobs[handle] = job
            self.jobs.move_to_end(job.job_id)
        if drain:
            # Local fetch may already have queued its claims. Drain once
            # before sleeping. Pending peer fetches keep the normal cadence.
            self._poll()

    def _advance_exchanges(self):
        # Native completions may arrive out of order. One executor per rank
        # issues collectives in scheduler order while Guard reads later rows.
        while self.load_order:
            job = self.jobs[self.load_order[0]]
            group = getattr(job, "_reader_group", None)
            if group:
                members = tuple(self.jobs[k] for k in group)
                if not all(j.releasable(self.hazards) for j in members):
                    return
                for member in members:
                    if self.load_order.popleft() != member.job_id:
                        raise RuntimeError("Divergent Guard reader group order")
                future = self.executor.submit(self.readers.exchange_group, members)
                for member in members:
                    member.exchanges.append(future)
                future.add_done_callback(lambda _: self.wakeup.set())
                continue
            gate = job.forward_gate
            if gate is not None:
                if gate.cancelled:
                    # An interrupted step cannot start a TP exchange. Fail
                    # unsent keys and let _poll drain any in-flight DMA and
                    # wait out its hazards before releasing destinations.
                    job.pending_keys.difference_update(job.unsent)
                    job.failed.update(job.unsent)
                    job.unsent.clear()
                    job.stripes.clear()
                    job.exchange_failed = True
                    self.load_order.popleft()
                    continue
                if not gate.ready():
                    return
            if job.ready_event is not None:
                if not job.ready_event.query():
                    return
                if job.early_claims and job.ready_ns is None:
                    job.ready_ns = time.monotonic_ns()
            if job.owner_slots is not None:
                if not job.releasable(self.hazards):
                    return
                # Postpone only the scatter. Keep processing fetch claims,
                # metadata and stores without blocking the actor. The offset
                # is relative to submission, so queued jobs do not compound it.
                if hasattr(job, "_earliest_exchange_ns"):
                    now = time.monotonic_ns()
                    if now < job._earliest_exchange_ns:
                        return
                    job._exchange_enqueue_ns = now
                job.exchanges.append(
                    self.executor.submit(
                        self.readers.exchange,
                        job.job_id,
                        job.full_mapping,
                        job.owner_slots,
                        bool(job.failed),
                        **(
                            {"input_gate": job.input_gate}
                            if job.input_gate is not None
                            else {}
                        ),
                    )
                )
            while job.stripes:
                stripe = job.stripes[0]
                if not job.pending_keys.isdisjoint(stripe) or self.hazards.blocks(
                    stripe.values()
                ):
                    return
                self.visibility.complete_reads()
                job.stripes.popleft()
                job.exchanges.append(
                    self.executor.submit(
                        self.fanout.exchange,
                        job.job_id,
                        stripe,
                        bool(job.failed),
                        len(job.full_mapping),
                    )
                )
            # Avoid an extra poll interval on short restores.
            job.exchanges[-1].add_done_callback(lambda _: self.wakeup.set())
            self.load_order.popleft()

    def _poll(self):
        # KVCR delivers uncertain/quiesced callbacks before returning entries.
        for handle, entries in self.client.poll_completed():
            job = self.operation_jobs.get(handle)
            if job is None:
                raise RuntimeError("Unowned KVCR API completion")
            if job.owner_slots is not None:
                job.retain(entries, self.agent, self.layout.labels[0])
            job.complete(handle, entries)
            if handle not in job.batches:
                del self.operation_jobs[handle]
        self._advance_exchanges()
        for job_id, job in list(self.jobs.items()):
            group = getattr(job, "_reader_group", None)
            if group:
                # The actor's round-robin order may differ from load_order.
                # Only the first member retires the group, as one queue item.
                if (
                    job_id != group[0]
                    or not job.exchanges
                    or not job.exchanges[0].done()
                ):
                    continue
                members = tuple(self.jobs[k] for k in group)
                if not all(j.releasable(self.hazards) for j in members):
                    continue
                outcomes = job.exchanges[0].result()
                for member, success in zip(members, outcomes, strict=True):
                    member.exchange_failed = not success
                    member.release(self.client)
                self._publish(members)
                continue
            if not job.releasable(self.hazards):
                continue
            if job.full_mapping is not None:
                if (
                    job.stripes
                    or (job.owner_slots is not None and not job.exchanges)
                    or not all(f.done() for f in job.exchanges)
                ):
                    continue
                results = [f.result() for f in job.exchanges]
                job.exchange_failed |= not all(results)
                if job.owner_slots is not None:
                    job.release(self.client)
            elif job.kind == "load":
                self.visibility.complete_reads()
            self._publish((job,))

    def _publish(self, jobs):
        results = []
        for job in jobs:
            job_id = job.job_id
            result = job.result()
            results.append(result)
            gate = job.forward_gate
            timings = (
                dict(
                    post_forward_record_ns=gate.recorded_ns,
                    post_forward_ready_ns=gate.ready_ns,
                )
                if gate is not None
                else {}
            )
            if getattr(job, "_store_handoff", False):
                timings.update(store_handoff=True)
            if self.store_waiter is not None and job.kind == "store":
                timings.update(
                    store_wake=True, store_waited=getattr(job, "_store_waited", False)
                )
                dispatch = getattr(job, "_store_dispatch", None)
                if dispatch is not None:
                    timings.update(
                        store_event_first=dispatch.first,
                        store_event_jobs=dispatch.size,
                        store_wait_launched=getattr(job, "_store_wait_launched", False),
                    )
            if job.owner_slots is not None:
                if job.hint is not None:
                    timings.update(peer_reader=True)
                if job.early_claims:
                    if self._reader_mode == "1" and job.reader_seq is None:
                        # A certificate is absent. Report the actual CUDA fence.
                        timings.update(early_claims=True, event_reader=True)
                    else:
                        timings.update(early_claims=True, reader_seq=job.reader_seq)
                if hasattr(job, "_submit_phase"):
                    timings.update(submit_phase=job._submit_phase)
                if hasattr(job, "_earliest_exchange_ns"):
                    timings.update(
                        earliest_exchange_ns=job._earliest_exchange_ns,
                        exchange_enqueue_ns=job._exchange_enqueue_ns,
                    )
                if job.input_gate is not None:
                    timings.update(
                        input_wait_start_ns=job.input_gate.start_ns,
                        input_wait_done_ns=job.input_gate.done_ns,
                    )
                if hasattr(job, "_reader_group"):
                    timings.update(reader_group=job._reader_group)
                timings.update(
                    shared_claims=len(job.owner_slots),
                    shared_h2d_bytes=0
                    if job.exchange_failed
                    else len(job.full_mapping) * job.page_bytes,
                )
            print(
                "DIRECT_JOB",
                json.dumps(
                    dict(
                        rank=self.config.parallel.rank,
                        kind=job.kind,
                        job_id=job_id,
                        requested=len(job.mapping),
                        successful=len(job.successful),
                        failed=len(job.failed),
                        exchange_failed=job.exchange_failed,
                        bytes=result.transfer_size,
                        seconds=result.transfer_time,
                        submit_ns=job.submitted_ns,
                        cuda_ready_ns=job.ready_ns,
                        first_api_ns=job.first_api_ns,
                        last_api_ns=job.last_api_ns,
                        cleanup_complete_ns=time.monotonic_ns(),
                        **timings,
                    )
                ),
                flush=True,
            )
        self.completed.put(results[0] if len(results) == 1 else tuple(results))
        for job in jobs:
            del self.jobs[job.job_id]
            if job.request_id in self.finished_requests and not any(
                j.request_id == job.request_id for j in self.jobs.values()
            ):
                self.client.discard_hint(job.request_id)

    def _reader_timeout(self):
        """Sleep only while the reader executor or a known timer owns progress.

        At this point all completion callbacks have been registered. Their
        eventfd also covers new local jobs. The ROUTER wakes for metadata.
        Unknown backend operations keep their original polling cadence.
        """
        if (
            self.operation_jobs
            or self._replies
            or not self.incoming.empty()
            or self.hazards.active
            or self.stop_requested.is_set()
        ):
            return 0
        core = getattr(self.client, "_core", None)
        if core is None or core._outstanding_operations:
            return 0
        pools = core._local_dram._pools
        if pools.source_operations or not pools._source_state.completions.empty():
            return 0
        timeout = 2
        for jid, job in self.jobs.items():
            if jid in self._store_waits:
                continue
            if job.owner_slots is None:
                return 0
            if job.exchanges:
                if len(job.exchanges) != 1 or job.exchanges[0].done():
                    return 0
                continue
            # A certified restore can have all its claims and still be
            # awaiting its scatter offset. Round down to whole milliseconds.
            if (
                job.ready_event is not None
                or job.pending_keys
                or job.batches
                or not hasattr(job, "_earliest_exchange_ns")
            ):
                return 0
            remaining = job._earliest_exchange_ns - time.monotonic_ns()
            if remaining < 1000000:
                return 0
            timeout = min(timeout, remaining // 1000000)
        return timeout

    def _wait(self):
        if self.idle_poll is None:
            self.wakeup.wait(0.0005 if self.jobs else 0.002)
        elif (
            self.operation_jobs
            or self._replies
            or len(self.jobs) != len(self._store_waits)
        ):
            # Keep progressing transfers and retry blocked sends even if
            # the ROUTER is continuously readable.
            timeout = self._reader_timeout() if self.reader_wake else 0
            if timeout:
                self._reader_sleeps += 1
                self.idle_poll.wait_idle(self.client, cap_ms=timeout)
            else:
                self.wakeup.wait(0.0005)
        elif self.incoming.empty() and (self.jobs or not self.stop_requested.is_set()):
            # Idle, or every job is a store with an armed CUDA waiter.
            # Even during shutdown, sleep between signals until stores drain.
            self.idle_poll.wait_idle(self.client)
        self.wakeup.clear()

    def run(self):
        context = socket = None
        try:
            if self.device_setup is not None:
                self.device_setup()
            else:
                import torch

                torch.accelerator.set_device_index(self.layout.device_index)
            if self.visibility is None:
                self.visibility = GPUVisibility.for_device(self.layout.device_index)
            self.client = (
                self.client_factory(self)
                if self.client_factory
                else self._create_client()
            )
            if self.single:
                if self._reader_mode != "1":
                    self.fanout = Fanout(self.config.parallel.rank, self.layout)
                if os.getenv("D35_READERS") == "1":
                    from .readers import SharedReaders

                    self.readers = SharedReaders(
                        self.config.parallel.rank, self.layout, self.client
                    )
                if self._reader_mode is not None:
                    r = self.readers
                    if (
                        (self.fanout is None) != (self._reader_mode == "1")
                        or r is None
                        or set(r.addresses) != set(range(4))
                        or r.device != self.config.parallel.rank
                        or not r.blocking
                        or r.submitter is None
                    ):
                        raise RuntimeError("Invalid TP4 reader startup")
                    print(
                        f"DIRECT_READERS_ONLY {self._reader_mode} {r.device} "
                        f"{os.getpid()} {int(self.fanout is not None)} "
                        "END_READERS_ONLY",
                        flush=True,
                    )
                self.executor = ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="mla"
                )
            if self.endpoint is None:
                from .protocol import metadata_endpoint

                self.endpoint = metadata_endpoint(
                    self.config, self.config.parallel.rank
                )
            context = zmq.Context()
            socket = context.socket(zmq.ROUTER)
            socket.linger = 0
            socket.setsockopt(zmq.SNDHWM, 256)
            socket.setsockopt(zmq.RCVHWM, 256)
            socket.bind(self.endpoint)
            if os.getenv("D35_QUIET_POLL") == "1":
                from .protocol import notice_writer

                self._notice = notice_writer(self.config)
            if self.client_factory is None:
                self._proof()
            if self.idle_poll is not None:
                self.idle_poll.open(socket)
                print(
                    "DIRECT_IDLE_POLL "
                    + json.dumps(
                        dict(
                            rank=self.config.parallel.rank,
                            active=True,
                            max_idle_ms=self.idle_poll.max_idle_ms,
                            store_wake=self.store_waiter is not None,
                        )
                    ),
                    flush=True,
                )
            self.ready.set()
            while not (
                self.stop_requested.is_set() and self.incoming.empty() and not self.jobs
            ):
                self._metadata(socket)
                self._ingest()
                self._poll()
                self._launch()
                self._stats()
                if (
                    self._notice is not None
                    and not self._notice.value
                    and self._notice_busy()
                ):
                    self._notice.mark(True)
                self._wait()
            self._stats(force=True)
        except BaseException:
            self.error = traceback.format_exc()
            self.ready.set()
        finally:
            if self._notice is not None:
                self._notice.mark(True)
                self._notice.close()
                self._notice = None
            if self.store_waiter is not None:
                self.store_waiter.shutdown(wait=True, cancel_futures=True)
            if self.idle_poll is not None:
                self.idle_poll.close()
                if self.reader_wake:
                    print(
                        f"DIRECT_READER_WAKE {self.config.parallel.rank} "
                        f"{self._reader_sleeps}",
                        flush=True,
                    )
            if self.executor is not None:
                self.executor.shutdown(wait=True, cancel_futures=True)
            if self.client is not None:
                try:
                    if self.readers is not None:
                        if self.error or self.jobs:
                            _RETAINED_NONQUIESCENT_WORKERS.append(self)
                            raise RuntimeError("Retaining failed TP reader and claims")
                        self.readers.close()
                    if self.fanout is not None:
                        self.fanout.close()
                    self.client.close()
                    self.quiescent = True
                except BaseException:
                    self.error = (
                        (self.error or "") + "\nClose failed: " + traceback.format_exc()
                    )
            if self.control is not None and self.quiescent:
                self.control.close()
            if socket is not None:
                socket.close()
            if context is not None:
                context.term()


class DirectGuardWorker(OffloadingWorker):
    _pack_once = False
    _store_dispatch = None
    forward_gate: ForwardGate | None = None
    store_ready = None
    use_readers = False
    reader_meta = None
    input_event = None
    reader_group = None

    def __init__(self, config, kv_caches):
        self.layout = PackedLayout(config, kv_caches)
        mode = _reader_mode(config, self.layout)
        self.config = config
        self.actor = DirectIOActor(config, self.layout)
        self.actor._reader_mode = mode
        if os.getenv("D35_PACK_ONCE") == "1":
            if not self.actor.single or self.actor.owner is not low_owner:
                raise ValueError("D35_PACK_ONCE requires low-byte TP4 ownership")
            self._pack_once = True
            self._packed_stores = self._packed_loads = 0
        self._active = set()
        self._finished = OrderedDict()
        self.actor.start()
        if not self.actor.ready.wait(950):
            raise RuntimeError("Direct Guard initialization did not finish")
        self._check()

    def _check(self):
        if self.actor.error:
            raise RuntimeError("Direct Guard I/O actor failed:\n" + self.actor.error)
        if not self.actor.is_alive() and not self.actor.stop_requested.is_set():
            raise RuntimeError("Direct Guard I/O actor stopped unexpectedly")

    def submit_deferred_stores(self, rows, submit, meta):
        if (
            self._store_dispatch is not None
            or self.store_ready is not None
            or self.reader_group is not None
            or self.forward_gate is not None
            or not self.actor.single
            or self.actor.store_waiter is None
            or meta.jobs_to_flush
            or len(rows) < 2
        ):
            raise RuntimeError("Invalid deferred store dispatch")
        # This model thread is the sole producer. Keep one slot spare and
        # wake per job under queue pressure so put() cannot await our wake.
        q = self.actor.incoming
        if q.qsize() + len(rows) >= q.maxsize:
            return submit(meta)
        self._store_dispatch = dispatch = _StoreDispatch(rows)
        try:
            submit(meta)
            if rows or dispatch.published != len(dispatch.expected):
                raise RuntimeError("Incomplete deferred store dispatch")
        finally:
            self._store_dispatch = None
            dispatch.rows = dispatch.expected = ()
            dispatch.stream = None
            # On partial failure the native queue still owns the valid prefix.
            if dispatch.published:
                self.actor.wakeup.set()

    def _submit(self, job_id, kind, spec, gpu_spec):
        import torch

        self._check()
        dispatch = self._store_dispatch
        if dispatch is not None and (
            kind != "store"
            or threading.get_ident() != dispatch.thread
            or self.store_ready is not None
            or self.actor.store_waiter is None
        ):
            raise RuntimeError("Interleaved deferred store dispatch")
        if job_id in self._active or job_id in self._finished:
            raise ValueError("Duplicate direct GPU job ID")
        if self._pack_once:
            mapping, full_mapping = self.layout.map_low(
                spec.keys, gpu_spec, self.config.parallel.rank, load=kind == "load"
            )
            if kind == "load":
                self._packed_loads += 1
            else:
                self._packed_stores += 1
        else:
            mapping = self.layout.map_indices(spec.keys, gpu_spec)
            full_mapping = None
            if self.actor.single:
                rank = self.config.parallel.rank
                if kind == "load":
                    if len(set(mapping.values())) != len(mapping):
                        raise ValueError(
                            "Duplicate GPU destination in replicated MLA load"
                        )
                    full_mapping = mapping
                mapping = {
                    k: row for k, row in mapping.items() if self.actor.owner(k) == rank
                }
        # Ordinary loads use the same CPU claim and TP acknowledgement as
        # certified reads. They still record and wait for a model stream
        # event below, and start_load_kv still waits for the whole job.
        ordinary = (
            kind == "load" and not self.use_readers and self.actor._reader_mode == "1"
        )
        shared = ordinary or (self.use_readers and kind == "load")
        if shared and (
            full_mapping is None
            or self.forward_gate is not None
            or self.actor.readers is None
            or (
                getattr(spec, "hint", None) is not None
                and (
                    os.getenv("D35_PEER_READERS") != "1"
                    or os.getenv("D35_N196") != "prefetch"
                    or not spec.request_id
                    or (
                        self.reader_meta is not None
                        and not getattr(self.reader_meta, "_gd35_peer_readers", False)
                    )
                )
            )
        ):
            raise RuntimeError("Invalid shared reader restore")
        if ordinary and self.reader_meta is not None:
            raise RuntimeError("Unexpected certificate on an ordinary load")
        early = ordinary or (shared and self.reader_meta is not None)
        seq = getattr(self.reader_meta, "_gd35_reader_seq", None) if early else None
        handoff = kind == "store" and self.store_ready is not None
        if kind == "store" and self.actor.store_waiter is not None:
            # Publish only a recorded blocking event. The optional shared
            # handoff event is nonblocking, so fence it on the model stream.
            stream = torch.cuda.current_stream(self.layout.device_index)
            if handoff:
                self.store_ready.wait(stream)
            if dispatch is None:
                ready = torch.cuda.Event(blocking=True)
                ready.record(stream)
            else:
                ready = dispatch.marker(job_id, spec, stream, self.layout.device_index)
        elif handoff:
            # Every store in the step holds the same recorded event. A later
            # step creates its own event, even while these jobs are pending.
            ready = self.store_ready
        elif seq is not None:
            ids = self.reader_meta.load_jobs[job_id].dst_spec.block_ids.tolist()
            if not 0 < seq[1] < seq[0] or ids != list(full_mapping.values()):
                raise RuntimeError("Early restore differs from certified GPU pages")
            ready = None
        else:
            ready = torch.cuda.Event()
            ready.record(torch.cuda.current_stream(self.layout.device_index))
        job = IOJob(
            job_id,
            kind,
            spec.request_id,
            mapping,
            ready,
            getattr(spec, "hint", None),
            self.layout.page_bytes,
            full_mapping=full_mapping,
            forward_gate=self.forward_gate if kind == "load" else None,
            owner_slots={} if shared else None,
            early_claims=early,
            reader_seq=seq,
        )
        if handoff:
            job._store_handoff = True
        if seq is not None and hasattr(self.reader_meta, "_gd35_submit_phase"):
            job._submit_phase = self.reader_meta._gd35_submit_phase
            offset = getattr(self.reader_meta, "_gd35_reader_offset_us", 0)
            if getattr(self.reader_meta, "_gd35_gate_inputs", False):
                if offset or self.reader_group is not None or self.input_event is None:
                    raise RuntimeError("Invalid gated TP4 restore")
                job.input_gate = InputGate(self.input_event)
            if offset:
                if (
                    job._submit_phase != "sample"
                    or self.reader_group is not None
                    or not 0 < offset <= 8000
                ):
                    raise RuntimeError("Invalid TP4 reader offset")
                job._earliest_exchange_ns = job.submitted_ns + offset * 1000
        if self.reader_group is not None and kind == "load":
            self.reader_group.append(job)
            return True
        if dispatch is not None:
            job._store_dispatch = dispatch
        self.actor.incoming.put(job, timeout=5)
        self._active.add(job_id)
        if dispatch is None:
            self.actor.wakeup.set()
        else:
            dispatch.published += 1
        return True

    def submit_reader_group(self, ids):
        # Publish the complete list from one synchronous bridge dispatch.
        # A partial submission never puts a prefix of a group on the actor.
        jobs = tuple(self.reader_group)
        count = sum(len(j.full_mapping or ()) for j in jobs)
        if (
            not 2 <= len(jobs) <= count <= 768
            or ids != tuple(j.job_id for j in jobs)
            or len(set(ids)) != len(ids)
            or any(
                j.reader_seq is None
                or j.reader_seq != self.reader_meta._gd35_reader_seq
                or j.hint is not None
                or j.owner_slots is None
                or j.ready_event is not None
                for j in jobs
            )
            or len({k for j in jobs for k in j.full_mapping}) != count
            or len({v for j in jobs for v in j.full_mapping.values()}) != count
        ):
            raise RuntimeError("Invalid certified Guard reader group")
        for job in jobs:
            job._reader_group = ids
        self.actor.incoming.put(jobs, timeout=5)
        self._active.update(ids)
        self.actor.wakeup.set()

    def submit_store(self, job_id, src_spec, dst_spec):
        return self._submit(job_id, "store", dst_spec, src_spec)

    def submit_load(self, job_id, src_spec, dst_spec, expedited=False):
        if (self.forward_gate is not None or self.use_readers) and (
            expedited or not self.actor.single
        ):
            raise RuntimeError("Only single-copy async loads can overlap forward")
        return self._submit(job_id, "load", src_spec, dst_spec)

    def cancel_overlap(self):
        if self.forward_gate is not None:
            self.forward_gate.cancelled = True
            self.forward_gate = None
            self.actor.wakeup.set()

    def _accept(self, item):
        for result in item if isinstance(item, tuple) else (item,):
            self._active.remove(result.job_id)
            self._finished[result.job_id] = result

    def _drain(self):
        self._check()
        while True:
            try:
                result = self.actor.completed.get_nowait()
            except queue.Empty:
                break
            self._accept(result)

    def get_finished(self):
        self._drain()
        results = list(self._finished.values())
        self._finished.clear()
        return results

    def wait(self, job_ids):
        deadline = time.monotonic() + 600
        while self._active & job_ids:
            self._check()
            if time.monotonic() > deadline:
                raise TimeoutError(
                    "GPU reuse fence still waits for direct KVCR completion/quiescence"
                )
            # The actor puts all completions on this queue. Wake on the
            # result itself, with a bounded wait to recheck thread failures.
            try:
                result = self.actor.completed.get(timeout=0.1)
            except queue.Empty:
                continue
            self._accept(result)

    def shutdown(self):
        self.cancel_overlap()
        self.actor.stop_requested.set()
        self.actor.wakeup.set()
        self.actor.join(120)
        if self.actor.is_alive() or not self.actor.quiescent:
            _RETAINED_NONQUIESCENT_WORKERS.append(self)
            raise RuntimeError(
                "Direct Guard shutdown retains GPU buffers until native quiescence"
            )
        self._check()
        if self._pack_once:
            print(
                f"DIRECT_PACK_ONCE {self.config.parallel.rank} "
                f"{self._packed_loads} {self._packed_stores}",
                flush=True,
            )
