# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from hxieustc/vllm guard_direct/layout.py for 0.35 DevicePointers.
"""Register GLM's live, unpadded GPU pages and validate vLLM's pointer vectors."""

import json
import os
import time
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType

import numpy as np

from .ownership import low_owner, placement


class PackedLayout:
    def __init__(self, config, caches):
        self.owner = placement(config)
        if config.parallel.world_size != 4 or config.parallel.tp_size != 4:
            raise ValueError("This GLM direct adapter expects TP4")
        if config.cache.blocks_per_chunk != 1 or len(config.groups) != 1:
            raise ValueError(
                "Expected one full-attention group with one block per chunk"
            )
        if len(caches.group_data_refs) != 1 or not caches.group_data_refs[0]:
            raise ValueError("Unexpected GLM group references")
        single = getattr(config, "extra_config", {}).get("direct_mla_single", False)
        if single and (
            len(caches.tensors) != 1
            or len(caches.group_data_refs[0]) != 1
            or caches.group_data_refs[0][0].tensor_idx != 0
        ):
            raise ValueError("Single-copy Guard requires one packed tensor")
        self.caches = caches
        self.group_ids = (config.groups[0].group_id,)
        self.device_index = int(caches.tensors[0].tensor.device.index)
        self.count = int(caches.tensors[0].tensor.shape[0])
        self.regions = []
        for i, ref in enumerate(caches.group_data_refs[0]):
            tensor = caches.tensors[ref.tensor_idx].tensor
            size = int(ref.page_size_bytes)
            if (
                tensor.device.type != "cuda"
                or tensor.device.index != self.device_index
                or tensor.element_size() != 1
                or len(tensor.shape) != 2
                or int(tensor.shape[0]) != self.count
                or not 0 < size <= int(tensor.shape[1])
                or tensor.stride(0) < size
                or tensor.stride(1) != 1
                # 0.35 can attach an optional canonical map even when
                # canonical_layout=False. We always copy each local page.
                or (
                    ref.mapping is not None
                    and ref.mapping.local_page_size_bytes != size
                )
            ):
                raise ValueError("Unsupported GLM cache geometry or canonical mapping")
            if single and (
                ref.mapping is not None
                or size != int(tensor.shape[1])
                or size != tensor.stride(0)
                or size % 8
                or tensor.data_ptr() % 8
            ):
                raise ValueError("Single-copy Guard requires a full packed page")
            self.regions.append(
                dict(
                    mem_type="VRAM",
                    device_Id=self.device_index,
                    addr=tensor.data_ptr(),
                    stride=int(tensor.stride(0)),
                    size=size,
                    count=self.count,
                    label=f"p{i}",
                )
            )
        from .distributed import label_regions

        label_regions(config, self.regions)
        self.labels = tuple(r["label"] for r in self.regions)
        self.pool_layouts = [(r["label"], r["size"]) for r in self.regions]
        self.page_bytes = sum(r["size"] for r in self.regions)
        if self.page_bytes > config.worker_kv_bytes_per_block:
            raise ValueError("Payload exceeds worker KV allocation")
        self.addresses = np.asarray([r["addr"] for r in self.regions], dtype=np.uint64)
        self.strides = np.asarray([r["stride"] for r in self.regions], dtype=np.uint64)
        self.sizes = np.asarray([r["size"] for r in self.regions], dtype=np.uint64)

    def wait_for_guard(self, config):
        # Size one Guard pool per tensor from the actual padded/packed geometry.
        # The supervisor starts the service only after all four geometries agree.
        rank = config.parallel.rank
        root = Path(os.environ["DIRECT_RUN_DIR"])
        from .place import attest

        attest(root, rank, self.device_index)
        path = root / f"regions-{rank}.json"
        temporary = path.with_suffix(f".{os.getpid()}.tmp")
        temporary.write_text(json.dumps(self.pool_layouts))
        temporary.replace(path)
        deadline = time.monotonic() + 900
        while not (root / "guard-ready").exists():
            if time.monotonic() > deadline:
                raise TimeoutError("Guard service did not bind after layout handoff")
            time.sleep(0.1)

    def map_indices(self, keys, gpu_spec):
        keys = tuple(bytes(k) for k in keys)
        count = len(keys)
        if (
            not count
            or len(set(keys)) != count
            or any(
                len(k) < 5 or int.from_bytes(k[-4:], "big") != self.group_ids[0]
                for k in keys
            )
        ):
            raise ValueError("Unexpected or duplicate GLM key")
        return dict(zip(keys, self._checked_ids(gpu_spec, count), strict=True))

    def map_low(self, keys, gpu_spec, rank, *, load):
        """Validate the packed single-copy layout and partition each key once."""
        if (
            self.owner is not low_owner
            or self.group_ids != (0,)
            or len(self.regions) != 1
        ):
            raise RuntimeError("Unexpected low-byte TP4 layout")
        count = len(keys)
        if not count or rank not in range(4):
            raise ValueError("Empty or invalid TP4 job")
        rows = self._checked_ids(gpu_spec, count)
        if load and len(set(rows)) != count:
            raise ValueError("Duplicate GPU destination in replicated MLA load")
        # The rows come from the same exhaustive pointer check as map_indices.
        # The only supported owner uses the low two bits before the group ID.
        by_key = {}
        groups = ([], [], [], [])
        for key, row in zip(keys, rows, strict=True):
            if type(key) is not bytes:
                key = bytes(key)
            if len(key) < 5 or not key.endswith(b"\0\0\0\0"):
                raise ValueError("Unexpected GLM key")
            by_key[key] = row
            groups[key[-5] & 3].append(key)
        if len(by_key) != count:
            raise ValueError("Duplicate GLM key")
        owned = {key: by_key[key] for key in groups[rank]}
        return owned, _ReaderRows(by_key, groups) if load else None

    def _checked_ids(self, gpu_spec, count):
        if gpu_spec.group_block_counts != (
            count,
        ) or gpu_spec.group_data_ref_counts != (len(self.regions),):
            raise ValueError("GPU page count does not match GLM descriptors")
        # 0.35 flattens pointers in [reference, block] order. Check every
        # pointer, including aliases and row strides, before indexing NIXL.
        ptrs = gpu_spec.ptrs.reshape(len(self.regions), count)
        sizes = gpu_spec.sizes.reshape(ptrs.shape)
        ids = (ptrs[0] - self.addresses[0]) // self.strides[0]
        if np.any(ids == 0) or np.any(ids >= self.count):
            raise ValueError("GPU block is null or outside the registered tensor")
        if not np.all(sizes == self.sizes[:, None]):
            raise ValueError("Unexpected GLM page length")
        if not np.array_equal(
            ptrs, self.addresses[:, None] + self.strides[:, None] * ids
        ):
            raise ValueError("GPU pointers span different blocks within a key")
        return ids.tolist()


class _ReaderRows(Mapping):
    """Immutable key order and TP partitions for a single local reader job."""

    __slots__ = ("_rows", "groups")

    def __init__(self, by_key, groups):
        self._rows = MappingProxyType(by_key)
        self.groups = tuple(map(tuple, groups))

    def __iter__(self):
        return iter(self._rows)

    def __getitem__(self, key):
        return self._rows[key]

    def __len__(self):
        return len(self._rows)

    def values(self):
        return self._rows.values()
