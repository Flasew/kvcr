# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Experimental CPython thread switch interval on dedicated TP worker processes."""

import os
import sys

from .worker import DirectGuardWorker


class ShortIntervalWorker(DirectGuardWorker):
    """Give model dispatch a chance to run during long Python callbacks."""

    _prior = None

    def __init__(self, config, kv_caches):
        if not (
            os.getenv("D35_ROLE") == "agg"
            and config.extra_config.get("direct_mla_single") is True
            and config.extra_config.get("d35_family") == "glm53"
            and config.parallel.tp_size == config.parallel.world_size == 4
        ):
            raise ValueError("Short GIL interval requires dedicated GLM TP4 workers")
        super().__init__(config, kv_caches)
        previous = sys.getswitchinterval()
        if previous > 0.00025:
            sys.setswitchinterval(0.00025)
            self._prior = previous
            self._active_interval = sys.getswitchinterval()
        print(
            f"DIRECT_SWITCH_INTERVAL_US {config.parallel.rank} "
            f"{round(sys.getswitchinterval() * 1e6)}",
            flush=True,
        )

    def shutdown(self):
        try:
            super().shutdown()
        finally:
            if self._prior is not None:
                if sys.getswitchinterval() == self._active_interval:
                    sys.setswitchinterval(self._prior)
                self._prior = None
