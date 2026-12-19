# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Out-of-tree pinned vLLM spec; no framework CPU data allocation."""

import mmap

from vllm.v1.kv_offload.base import OffloadingSpec

from .hint_scope import validate_hint_block_size
from .metrics import metric_definitions
from .ownership import INSTANCE_MODE
from .topology import from_config

GIB = 1024**3


class KVCRDirectGuardSpec(OffloadingSpec):
    @classmethod
    def build_metric_definitions(cls, extra_config):
        return metric_definitions(extra_config)

    def __init__(self, config):
        super().__init__(config)
        validate_hint_block_size(config)
        parallel = config.parallel
        tp = from_config(parallel)
        if (
            any(
                getattr(parallel, name) != 1
                for name in ("pp_size", "pcp_size", "dcp_size", "data_parallel_size")
            )
            or ("direct_private_base" in self.extra_config) != INSTANCE_MODE
            or len(self.extra_config.get("control_ports", ())) != (1 if INSTANCE_MODE else tp)
        ):
            raise ValueError("GLM Guard requires DP1/PP1/PCP1/DCP1 and matching control topology")
        if self.blocks_per_chunk != 1:
            raise ValueError("direct Guard requires blocks_per_chunk=1")
        if config.canonical_layout:
            raise ValueError(
                "direct Guard requires canonical_layout=False "
                "for certified packed pages"
            )
        if self.extra_config.get("cpu_bytes_to_use", 0) != 0:
            raise ValueError("direct Guard requires zero CPU primary bytes")
        budget = self.extra_config.get("guard_pool_bytes")
        if (
            type(budget) is not int
            or budget % mmap.PAGESIZE
            or not 0 < budget * tp <= 640 * GIB
        ):
            raise ValueError("Invalid page-aligned Guard share or aggregate budget")
        single = self.extra_config.get("direct_mla_single", False)
        if type(single) is not bool:
            raise ValueError("direct_mla_single must be a boolean")
        if single:
            # Leave spec.replicated_layout false. vLLM otherwise suppresses
            # submit_store on the other ranks, which also own rows in this layout.
            validate_hint_block_size(config, required=True)
            if (
                config.replicated_layout is not True
                or self.tokens_per_block != (64,)
            ):
                raise ValueError(
                    "Single-copy Guard requires replicated MLA on local TP "
                    "with one 64-token group"
                )
        for name in ("guard_socket_path", "compatibility_digest"):
            if (
                not isinstance(self.extra_config.get(name), str)
                or not self.extra_config[name]
            ):
                raise ValueError(f"direct Guard requires {name}")
        self._manager = None
        self._worker = None

    def get_manager(self):
        if self._manager is None:
            from .manager import DirectGuardManager

            self._manager = DirectGuardManager(self.config)
        return self._manager

    def get_worker(self, kv_caches):
        if self._worker is None:
            from .worker import DirectGuardWorker

            self._worker = DirectGuardWorker(self.config, kv_caches)
        return self._worker
