# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build an isolated wrapper for a single replay. Run before importing nixl."""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

API_SHA = "79ac70eed826672f09a21df7e71c8646654e761961c9783ecd8e145c0a7149a7"
INIT_SHA = "600dd60ddef1a25013fb600de026f4b05ed282ea7683bf242c19a07a6ad3a4cc"
LINE = "        agent_config.pthrDelay = 0\n"
PROBE = """        agent_config.pthrDelay = 0
        if agent_name.startswith(("KVCR-DIRECT-", "KVCR-Guard-")):
            import os
            mode = os.environ.get("D35_NIXL_WAKE", "off")
            if mode not in ("off", "standby", "all"):
                raise ValueError("Invalid D35_NIXL_WAKE")
            role = "standby" if agent_name.startswith("KVCR-Guard-") else "direct"
            if mode in ("all", role):
                if nixl_conf.backends != ["UCX"] or not agent_config.useProgThread:
                    raise RuntimeError("Expected the UCX progress thread")
                agent_config.pthrDelay = 1000
            logger.info("D35_NIXL_WAKE role=%s mode=%s delay_us=%d pid=%d",
                        role, mode, agent_config.pthrDelay, os.getpid())
"""
EXTEND = """from pkgutil import extend_path as _extend_path
__path__ = _extend_path(__path__, __name__)

"""


def digest(data):
    return hashlib.sha256(data).hexdigest()


def render(base):
    """Return the worker files to stage on PYTHONPATH."""
    api, init = [(base / x).read_bytes() for x in ("_api.py", "__init__.py")]
    if (
        digest(api) != API_SHA
        or digest(init) != INIT_SHA
        or api.count(LINE.encode()) != 1
    ):
        raise RuntimeError("Expected NIXL 1.5.2")
    outputs = {
        "nixl_cu13/__init__.py": init.replace(
            b"from ._api import (", EXTEND.encode() + b"from ._api import ("
        ),
        "nixl_cu13/_api.py": api.replace(LINE.encode(), PROBE.encode()),
    }
    for name, data in outputs.items():
        compile(data, name, "exec")
    return outputs


def stage(base, root):
    outputs = render(base)
    (root / "nixl_cu13").mkdir(exist_ok=False)
    for name, data in outputs.items():
        (root / name).write_bytes(data)
    return {name: digest(data) for name, data in outputs.items()}


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Specify a fresh worker directory already on PYTHONPATH")
    spec = importlib.util.find_spec("nixl_cu13")
    if spec is None or spec.origin is None:
        raise RuntimeError("NIXL cu13 wheel not found")
    print(json.dumps(stage(Path(spec.origin).parent, Path(sys.argv[1]))))
