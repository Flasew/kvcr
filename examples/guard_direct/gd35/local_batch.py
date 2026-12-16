# SPDX-License-Identifier: Apache-2.0
"""Use the pinned vLLM batch copy API for transfers within a rank only."""

import json
import os
import weakref
from collections import Counter
from dataclasses import dataclass
from functools import partial
from pathlib import Path


class _Cuda:
    """One non-default stream per direction. Only progress enqueues copies."""

    def __init__(self, device):
        import torch
        from vllm import _custom_ops
        from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary

        self.device = device
        self.torch = torch
        self.copy = _custom_ops.swap_blocks_batch
        self.rt = CudaRTLibrary()
        if torch.cuda.current_device() != device:
            raise RuntimeError("Direct I/O actor is on the wrong GPU")
        self.streams = {
            d: torch.cuda.Stream(device=device) for d in ("fill", "deliver")
        }
        if any(not s.cuda_stream for s in self.streams.values()):
            raise RuntimeError("Expected non-default CUDA streams")

    def prepare(self, direction, sources, destinations, size):
        torch = self.torch
        descriptors = tuple(
            torch.tensor(values, dtype=torch.int64, device="cpu")
            for values in (sources, destinations, [size] * len(sources))
        )
        return _Pending(
            direction, self.streams[direction], torch.cuda.Event(), descriptors
        )

    def launch(self, pending):
        torch = self.torch
        with torch.cuda.device(self.device), torch.cuda.stream(pending.stream):
            self.copy(*pending.descriptors, is_src_access_order_any=False)
            pending.event.record(pending.stream)


@dataclass
class _Pending:
    direction: str
    stream: object
    event: object
    descriptors: tuple
    failed: bool = False


class _Batch:
    """Substitute only the two transfer calls inside a native _LocalCopyOp.

    The native operation stays in _in_flight_ops and retains its exact type.
    It owns deadlines, uncertain/quiesced callbacks, claims, inventory,
    telemetry, completion and close. The peer paths never see this proxy.
    """

    def __init__(self, client, device, cuda, rank, budget):
        from kvcr.backends.local_dram import _LocalCopyOp
        from kvcr.runtime.progress import _resolve_region

        core = client._core
        self.progress = core._progress
        self.nixl_agent_name = self.progress.nixl_agent_name
        self._completed_backlog = self.progress._completed_backlog
        self.native_submit = self.progress.submit
        self.local_type = _LocalCopyOp
        self.resolve = _resolve_region
        self.regions = core._memory_regions
        self.rank = rank
        self.cuda = cuda
        self.hold = client._pool_hold
        self.active = {}
        self.stats = Counter()
        self.serial = 0
        self.pinned = False
        (self.gpu,), (self.host,) = (list(regs.values()) for regs in self.regions)
        (pool,) = core._local_dram._pools._regions.values()
        self.addr, length, self.size = pool
        if not (
            self.hold is not None
            and core._g3 is None
            and core._local_dram._backend == "UCX"
            and "submit" not in vars(self.progress)
            and self.progress._ready.is_set()
            and self.gpu.mem_type == "VRAM"
            and self.gpu.device_Id == device
            and self.host.mem_type == "DRAM"
            and self.host.addr == self.addr
            and self.host.label == self.gpu.label
            and self.host.size == self.gpu.size == self.size > 0
            and (self.gpu.stride or self.size) >= self.size
            and (self.host.stride or self.size) == self.size
            and length == budget
            and self.host.count == length // self.size
        ):
            raise ValueError("Expected one matching GPU and Guard region")

        # The API releases its hold only *after* NIXL, progress and the
        # controller are quiescent. Interpose before unmapping the same pool.
        client._pool_hold = self
        code = cuda.rt.cudaHostRegister(self.addr, length)
        if code:
            cuda.rt.cudaGetLastError()
            raise RuntimeError(f"Guard cudaHostRegister failed with code {code}")
        self.pinned = True
        self.progress.submit = self.submit
        self.report("start")

    def report(self, stage):
        print(
            "DIRECT_LOCAL_BATCH",
            json.dumps(
                dict(
                    stage=stage,
                    rank=self.rank,
                    op="swap_blocks_batch",
                    pinned=self.pinned,
                    size=self.size,
                    pending=len(self.active),
                    **self.stats,
                )
            ),
            flush=True,
        )

    def submit(self, item):
        if type(item) is self.local_type:
            # Weak reference avoids a per-operation cycle. A failure snapshot
            # made with dataclasses.replace is a plain native completion.
            item.progress = partial(self.advance, weakref.ref(item))
        self.native_submit(item)

    def advance(self, ref, progress, event):
        if progress is not self.progress or not progress.on_thread():
            raise RuntimeError("CUDA copies require the owning progress thread")
        return self.local_type.progress(ref(), self, event)

    def addresses(self, refs, region):
        result = []
        stride = region.stride or self.size
        for ref in refs:
            if (
                self.resolve(ref, self.regions, self.nixl_agent_name) is not region
                or ref.label != region.label
                or (region is self.gpu and ref.element_index == 0)
            ):
                raise ValueError("Invalid local copy descriptor")
            result.append(region.addr + ref.element_index * stride)
        return result

    def submit_transfer(self, operation, src, dst, *, remote_side_agent, backend):
        if not (
            operation == "WRITE"
            and backend == "UCX"
            and remote_side_agent == self.nixl_agent_name
            and self.pinned
            and src
            and len(src) == len(dst)
        ):
            raise ValueError("Expected a self WRITE from the direct Guard adapter")
        fill = src[0].framework
        direction = "fill" if fill else "deliver"
        sources = self.addresses(src, self.gpu if fill else self.host)
        destinations = self.addresses(dst, self.host if fill else self.gpu)
        if len(set(destinations)) != len(dst):
            raise ValueError("Aliased CUDA batch destinations")

        pending = self.cuda.prepare(direction, sources, destinations, self.size)
        self.serial += 1
        token = self.serial
        self.active[token] = pending
        # The batch API may enqueue a subset before raising. Never propagate
        # an ambiguous submit to KVCR as a synchronous, no-DMA rejection.
        try:
            self.cuda.launch(pending)
        except BaseException:  # noqa: BLE001 - every ambiguous launch must retain its token
            pending.failed = True
        return token, not pending.failed

    def poll_transfer(self, token, *, require_completion):
        if not require_completion:
            raise RuntimeError("CUDA transfers always require completion")
        pending = self.active[token]
        try:
            # An unrecorded event reports ready. After any launch or poll
            # error, only a positive query of the entire stream can release.
            fence = pending.stream if pending.failed else pending.event
            if not fence.query():
                return None
        except Exception:  # noqa: BLE001 - retain DMA references until a positive stream query
            pending.failed = True
            return None
        del self.active[token]
        direction = pending.direction
        if pending.failed:
            self.stats["errors"] += 1
            self.report("error")
        else:
            self.stats[direction + "_batches"] += 1
            self.stats[direction + "_bytes"] += self.size * len(pending.descriptors[0])
            if self.stats[direction + "_batches"] in (1, 64, 256):
                self.report("sample")
        return not pending.failed, None

    def release(self):
        if not self.progress.is_quiescent() or self.active:
            raise RuntimeError("Cannot unpin active CUDA or NIXL memory")
        if self.pinned:
            code = self.cuda.rt.cudaHostUnregister(self.addr)
            if code:
                raise RuntimeError(f"Guard cudaHostUnregister failed with code {code}")
            self.pinned = False
            del self.progress.submit
            self.report("stop")
        self.hold.release()


def install(actor, client):
    env = os.environ
    flag = env.get("D35_LOCAL_BATCH", "0")
    if flag == "0":
        return
    rank = actor.config.parallel.rank
    if not (
        flag == "1"
        and env.get("D35_ROLE") == "agg"
        and env.get("D35_FAMILY") in {"glm53", "muse"}
        and env.get("D35_N196") in {"prefetch", "fetch"}
        and env.get("D35_RECEIPTS")
        and Path(__file__).resolve().parents[3]
        == Path(env["D35_RECEIPTS"]).resolve() / "src"
        and env.get("UCX_TLS") == "rc,cuda_copy"
        and env.get("UCX_NET_DEVICES") == f"mlx5_{rank}:1"
        and rank in range(4)
        and actor.config.parallel.tp_size == actor.config.parallel.world_size == 4
        and actor.agent == client._core._progress.nixl_agent_name
        and len(actor.layout.regions) == 1
    ):
        raise ValueError("Unexpected local CUDA batch deployment")
    device = actor.layout.device_index
    _Batch(
        client,
        device,
        _Cuda(device),
        rank,
        actor.config.extra_config["guard_pool_bytes"],
    )
