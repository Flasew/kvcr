# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Optional CUDA 13 copies owned by the progress thread."""

import logging
import os
import time
from collections.abc import Callable, Collection, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ..types import RegionDescriptor

if TYPE_CHECKING:
    from .progress import _DeliveryRow, _RegionMaps, _TransferRef

logger = logging.getLogger(__name__)

_ResolveRegion = Callable[["_TransferRef"], RegionDescriptor]


class _CudaContextLost(BaseException):
    """Bypass per-operation error handlers. Even NIXL cleanup is unsafe."""


@dataclass(slots=True)
class _CudaStream:
    device: int
    handles: list[Any]
    context: Any
    pending: int = 0
    fast_poll_until: float = 0.0


class _CudaCopier:
    """Lend a group of nonblocking streams exclusively to each batch.

    Every attempted launch must be fenced, including a call that raised
    after enqueueing work. Only idle groups can be reused.
    """

    def __init__(
        self, runtime: Any, driver: Any, devices: int, resolve_region: _ResolveRegion
    ) -> None:
        self._copy_streams = {"2": 2, "4": 4}.get(
            os.getenv("KVCR_CUDA_COPY_STREAMS", ""), 1
        )
        self._rt = runtime
        self._driver = driver
        self._resolve_region = resolve_region
        self._idle: list[list[_CudaStream]] = [[] for _ in range(devices)]
        self._allocation_contexts: dict[int, Any] = {}
        self._registered_pools: list[int] = []
        self._pool_context: Any = None
        self._attrs = runtime.cudaMemcpyAttributes()
        self._attrs.srcAccessOrder = (
            runtime.cudaMemcpySrcAccessOrder.cudaMemcpySrcAccessOrderStream
        )

    @classmethod
    def create(
        cls, regions: "_RegionMaps", resolve_region: _ResolveRegion
    ) -> "_CudaCopier | None":
        framework, pools = regions
        if (
            not pools
            or not any(r.mem_type == "VRAM" for r in framework.values())
            or os.getenv("KVCR_LOCAL_CUDA_BATCH", "1") == "0"
        ):
            return None
        try:
            from cuda.bindings import driver, runtime

            if runtime.CUDART_VERSION < 13000 or not hasattr(
                runtime, "cudaMemcpyBatchAsync"
            ):
                return None
            error, count = runtime.cudaGetDeviceCount()
            if error or not count:
                return None
            return cls(runtime, driver, count, resolve_region)
        except Exception:
            logger.debug("CUDA batch copies unavailable", exc_info=True)
            return None

    def register_pools(self, regions: "_RegionMaps") -> None:
        """Pin local DRAM once. NIXL registration alone may leave it pageable."""
        rt = self._rt
        started = time.monotonic()
        registered_bytes = 0
        framework, pools = regions
        vram = [
            r
            for r in framework.values()
            if r.mem_type == "VRAM" and 0 <= r.device_Id < len(self._idle)
        ]
        gpu_pools = {r.label.partition(":")[0] for r in vram}
        devices = {r.device_Id for r in vram}
        try:
            device = next((d for d in devices if self._primary_active(d)), None)
            if device is None:
                logger.info("CUDA registration skipped: no active primary context")
                return
            with self._device(device) as context:
                self._pool_context = context
                for name, pool in pools.items():
                    if name not in gpu_pools:
                        continue
                    size = pool.size * pool.count
                    (error,) = rt.cudaHostRegister(
                        pool.addr, size, rt.cudaHostRegisterPortable
                    )
                    # A caller may already own the registration. Release only ours.
                    if not error:
                        self._registered_pools.append(pool.addr)
                        registered_bytes += size
                    elif error != rt.cudaError_t.cudaErrorHostMemoryAlreadyRegistered:
                        logger.warning(
                            "cudaHostRegister failed for pool %r: %s", name, error
                        )
        except Exception:
            logger.warning("CUDA host registration failed", exc_info=True)
        if registered_bytes:
            logger.info(
                "KVCR CUDA host registration pools=%d size=%.3f GiB elapsed=%.3fs",
                len(self._registered_pools),
                registered_bytes / (1 << 30),
                time.monotonic() - started,
            )

    def prepare_batch(
        self, src: Sequence["_TransferRef"], dst: Sequence["_TransferRef"]
    ) -> tuple[_CudaStream, list[int], list[int], list[int]] | None:
        """Resolve a single-device batch in copy order, respecting region strides."""
        if not src or len(src) != len(dst):
            return None
        deliver = dst[0].framework
        gpu, host = (dst, src) if deliver else (src, dst)
        device = None
        resolved = []
        geometry = {}
        previous = None
        gpu_addrs, host_addrs, sizes = [], [], []
        for gpu_ref, host_ref in zip(gpu, host, strict=True):
            label = gpu_ref.label
            if label != host_ref.label or not gpu_ref.framework or host_ref.framework:
                return None
            # Packed copies repeat one label. Resolve each layout once but
            # always validate the two element indices before using its addresses.
            if previous is None or previous != label:
                previous = label
                layout = geometry.get(label)
                if layout is None:
                    pair = self._region_pair(gpu_ref, host_ref, device)
                    if pair is None:
                        return None
                    resolved.append(pair)
                    vram, dram = pair
                    device = vram.device_Id
                    geometry[label] = layout = (
                        vram.addr,
                        dram.addr,
                        vram.stride or vram.size,
                        vram.size,
                        vram.count,
                        dram.count,
                    )
                gpu_base, host_base, stride, size, gpu_count, host_count = layout
            gpu_index, host_index = gpu_ref.element_index, host_ref.element_index
            if (
                type(gpu_index) is not int
                or not 0 <= gpu_index < gpu_count
                or type(host_index) is not int
                or not 0 <= host_index < host_count
            ):
                raise ValueError("memory reference element_index is outside its region")
            gpu_addrs.append(gpu_base + gpu_index * stride)
            host_addrs.append(host_base + host_index * size)
            sizes.append(size)
        return self._finish_batch(
            device, gpu_addrs, host_addrs, sizes, deliver, resolved
        )

    def prepare_delivery_batch(
        self,
        rows: tuple["_DeliveryRow", ...],
        host: Sequence["_TransferRef"],
    ) -> tuple[_CudaStream, list[int], list[int], list[int]] | None:
        """Build native arrays from the shared, ingress-validated delivery layout."""
        if not rows or len(host) != len(rows) * len(rows[0].labels):
            return None
        first = rows[0]
        device = None
        resolved = []
        width = len(first.labels)
        gpu_addrs = [0] * len(host)
        host_addrs = [0] * len(host)
        # Resolve each column once, preserving row-major order for CUDA.
        for column, label in enumerate(first.labels):
            ref = host[column]
            if label != ref.label or ref.framework:
                return None
            pair = self._region_pair(first.ref(label), ref, device)
            if pair is None:
                return None
            vram, dram = pair
            resolved.append(pair)
            device = vram.device_Id
            gpu_base, stride, gpu_count = (
                vram.addr,
                vram.stride or vram.size,
                vram.count,
            )
            host_base, size, count = dram.addr, dram.size, dram.count
            pos = column
            for row in rows:
                ref = host[pos]
                if label != ref.label or ref.framework:
                    return None
                index, slot = row.index, ref.element_index
                if (
                    type(index) is not int
                    or not 0 <= index < gpu_count
                    or type(slot) is not int
                    or not 0 <= slot < count
                ):
                    raise ValueError(
                        "memory reference element_index is outside its region"
                    )
                gpu_addrs[pos] = gpu_base + index * stride
                host_addrs[pos] = host_base + slot * size
                pos += width
        sizes = [vram.size for vram, _ in resolved] * len(rows)
        return self._finish_batch(device, gpu_addrs, host_addrs, sizes, True, resolved)

    def _region_pair(
        self, gpu: "_TransferRef", host: "_TransferRef", device: int | None
    ) -> tuple[RegionDescriptor, RegionDescriptor] | None:
        vram = self._resolve_region(gpu)
        if vram.mem_type != "VRAM" or (device is not None and vram.device_Id != device):
            return None
        dram = self._resolve_region(host)
        if dram.mem_type != "DRAM" or vram.size != dram.size:
            return None
        return vram, dram

    def _finish_batch(
        self,
        device: int | None,
        gpu_addrs: list[int],
        host_addrs: list[int],
        sizes: list[int],
        deliver: bool,
        resolved: Collection[tuple[RegionDescriptor, RegionDescriptor]],
    ) -> tuple[_CudaStream, list[int], list[int], list[int]] | None:
        # Delivery destinations were checked at admission. A deposit may
        # reuse GPU sources, but two streams must never write the same slot.
        if not deliver and len(set(host_addrs)) != len(host_addrs):
            return None
        if device is None or not 0 <= device < len(self._idle):
            return None
        idle = self._idle[device]
        if not idle and not self._create_stream(device):
            return None
        for vram, _ in resolved:
            if not self._compatible(vram.addr, idle[-1]):
                return None
        stream = idle.pop()
        if deliver:
            return stream, host_addrs, gpu_addrs, sizes
        return stream, gpu_addrs, host_addrs, sizes

    def _compatible(self, addr: int, stream: _CudaStream) -> bool:
        # A custom context can coexist with the primary on the same GPU.
        # Registrations (including wildcard views) outlive the copier.
        owner = self._allocation_contexts.get(addr)
        if owner is None:
            error, owner = self._driver.cuPointerGetAttribute(
                self._driver.CUpointer_attribute.CU_POINTER_ATTRIBUTE_CONTEXT, addr
            )
            if error:
                raise RuntimeError(f"cuPointerGetAttribute failed: {error}")
            if int(owner) == 0:
                # VMM has no owning context. Some Python driver bindings
                # report ordinal zero even on other GPUs, so ask the runtime.
                with self._activate(stream.context):
                    error, attrs = self._rt.cudaPointerGetAttributes(addr)
                if error:
                    raise RuntimeError(f"cudaPointerGetAttributes failed: {error}")
                if (
                    attrs.type != self._rt.cudaMemoryType.cudaMemoryTypeDevice
                    or attrs.device != stream.device
                ):
                    return False
                owner = stream.context
            self._allocation_contexts[addr] = owner
        return owner == stream.context

    def _primary_active(self, device: int) -> bool:
        # cudaSetDevice would create a second context if the framework
        # uses only a custom context.
        error, _, active = self._driver.cuDevicePrimaryCtxGetState(device)
        if error:
            raise RuntimeError(f"cuDevicePrimaryCtxGetState failed: {error}")
        return bool(active)

    @contextmanager
    def _device(self, device: int) -> Iterator[Any]:
        # Restore the exact context used by NIXL, including no context.
        # Restoring a device ordinal can initialize an unrelated GPU.
        error, previous = self._driver.cuCtxGetCurrent()
        if error:
            raise RuntimeError(f"cuCtxGetCurrent failed: {error}")
        try:
            (error,) = self._rt.cudaSetDevice(device)
            if error:
                raise RuntimeError(f"cudaSetDevice failed: {error}")
            error, context = self._driver.cuCtxGetCurrent()
            if error:
                raise RuntimeError(f"cuCtxGetCurrent failed: {error}")
            yield context
        finally:
            try:
                (error,) = self._driver.cuCtxSetCurrent(previous)
                if error:
                    raise RuntimeError(f"cuCtxSetCurrent failed: {error}")
            except Exception as exc:
                # CUDA can report an earlier error even if the restore worked.
                try:
                    error, current = self._driver.cuCtxGetCurrent()
                except Exception as check:
                    raise _CudaContextLost("cannot verify CUDA context") from check
                if error or current != previous:
                    raise _CudaContextLost("cannot restore CUDA context") from exc
                raise

    def _new_handle(self) -> Any:
        error, handle = self._rt.cudaStreamCreateWithFlags(
            self._rt.cudaStreamNonBlocking
        )
        if error:
            raise RuntimeError(f"cudaStreamCreateWithFlags failed: {error}")
        return handle

    def _create_stream(self, device: int) -> bool:
        if not self._primary_active(device):
            return False
        with self._device(device) as context:
            # Keep ownership even if restoring the previous context fails.
            self._idle[device].append(
                _CudaStream(device, [self._new_handle()], context)
            )
        return True

    @contextmanager
    def _activate(self, context: Any) -> Iterator[None]:
        # Even with an explicit stream, the runtime can initialize GPU 0
        # when the progress thread has no current context.
        (error,) = self._driver.cuCtxPushCurrent(context)
        if error:
            raise RuntimeError(f"cuCtxPushCurrent failed: {error}")
        try:
            yield
        finally:
            # Retrying a failed pop could remove the caller's context.
            try:
                error, _ = self._driver.cuCtxPopCurrent()
                if error:
                    raise RuntimeError(f"cuCtxPopCurrent failed: {error}")
            except Exception as exc:
                raise _CudaContextLost("cannot pop CUDA context") from exc

    def submit(
        self,
        stream: _CudaStream,
        src: list[int],
        dst: list[int],
        sizes: list[int],
        *,
        large: bool,
        clock: Callable[[], float],
        deadline: float,
    ) -> bool:
        """Return False only if no copy was attempted before the deadline."""
        count = len(sizes)
        width = self._copy_streams if large and count >= self._copy_streams else 1
        with self._activate(stream.context):
            while len(stream.handles) < width:
                stream.handles.append(self._new_handle())
            for i in range(width):
                if width == 1:
                    d, s, lengths = dst, src, sizes
                else:
                    part = slice(i * count // width, (i + 1) * count // width)
                    d, s, lengths = dst[part], src[part], sizes[part]
                if clock() >= deadline:
                    if stream.pending:
                        raise TimeoutError("CUDA deadline between launches")
                    return False
                # Even an exception from the binding may follow an enqueue.
                stream.pending = i + 1
                (error,) = self._rt.cudaMemcpyBatchAsync(
                    d,
                    s,
                    lengths,
                    len(lengths),
                    [self._attrs],
                    [0],
                    1,
                    stream.handles[i],
                )
                if error:
                    raise RuntimeError(f"cudaMemcpyBatchAsync failed: {error}")
        return True

    def poll(self, stream: _CudaStream) -> bool:
        with self._activate(stream.context):
            while stream.pending:
                (error,) = self._rt.cudaStreamQuery(stream.handles[stream.pending - 1])
                if error == self._rt.cudaError_t.cudaErrorNotReady:
                    return False
                if error:
                    raise RuntimeError(f"cudaStreamQuery failed: {error}")
                stream.pending -= 1
        self.release(stream)
        return True

    def release(self, stream: _CudaStream) -> None:
        self._idle[stream.device].append(stream)

    def close(self) -> None:
        for streams in self._idle:
            while streams:
                stream = streams.pop()
                for handle in stream.handles:
                    try:
                        with self._activate(stream.context):
                            (error,) = self._rt.cudaStreamDestroy(handle)
                        if error:
                            logger.warning("cudaStreamDestroy failed: %s", error)
                    except Exception:
                        logger.warning("cudaStreamDestroy failed", exc_info=True)

        if not self._registered_pools:
            return
        failure = None
        pending = []
        with self._activate(self._pool_context):
            for addr in reversed(self._registered_pools):
                try:
                    (error,) = self._rt.cudaHostUnregister(addr)
                    if error:
                        raise RuntimeError(f"cudaHostUnregister failed: {error}")
                except Exception as exc:
                    pending.append(addr)
                    if failure is None:
                        failure = exc
            self._registered_pools = pending
        if failure is not None:
            raise failure
