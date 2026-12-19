# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Test the progress timeout against a NIXL 1.5.2 Python source directory."""

import importlib
import os
import shutil
import sys
import tempfile
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

from stage_overlay import stage

STUB = """
DEFAULT_COMM_PORT=10000
NIXL_THREAD_SYNC_NONE,NIXL_THREAD_SYNC_STRICT,NIXL_THREAD_SYNC_RW,NIXL_THREAD_SYNC_DEFAULT=range(4)
DRAM_SEG,VRAM_SEG,FILE_SEG,BLK_SEG,OBJ_SEG,NIXL_WRITE,NIXL_READ=range(7)
class nixlAgentConfig:
    pass
class nixlAgent:
    def __init__(self,name,config):
        self.config=config
        self.name=name
        self.backends=[]
    def getAvailPlugins(self): return ["UCX"]
    def createBackend(self,name,options):
        self.backends.append((name, options))
        return 1
    def getBackendParams(self,handle):
        return {},["DRAM","VRAM"]
"""


def main(api):
    meta = api.parents[1] / "bindings/python/nixl-meta"
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        base = root / "wheel/nixl_cu13"
        base.mkdir(parents=True)
        for name in ("__init__.py", "_api.py", "logging.py"):
            shutil.copyfile(api / name, base / name)
        (base / "_bindings.py").write_text(STUB)
        (base / "_utils.py").write_text("")
        (base.parent / "nixl_meta_utils.py").write_text(
            "def detect_cuda_major(): return 13\n"
        )
        candidate = root / "overlay"
        candidate.mkdir()
        hashes = stage(base, candidate)
        print("staged", hashes)
        with (
            patch.object(
                sys, "path", [str(candidate), str(base.parent), str(meta)] + sys.path
            ),
            patch.dict(sys.modules, numpy=ModuleType("numpy")),
        ):
            importlib.invalidate_caches()
            import nixl

            assert Path(nixl._api.__file__) == candidate / "nixl_cu13/_api.py"
            assert Path(nixl._bindings.__file__) == base / "_bindings.py"

            def create(name):
                config = nixl.nixl_agent_config(
                    num_threads=4,
                    capture_telemetry=True,
                    enable_listen_thread=True,
                    listen_port=0,
                    backends=["UCX"],
                )
                a = nixl.nixl_agent(name, config).agent
                assert a.backends == [("UCX", {"num_threads": "4"})]
                c = a.config
                assert c.useProgThread and c.useListenThread and c.captureTelemetry
                assert c.listenPort == 0 and c.lthrDelay == 100000
                return c.pthrDelay

            for mode, expected in [
                ("off", [0, 0, 0]),
                ("standby", [0, 1000, 0]),
                ("all", [1000, 1000, 0]),
            ]:
                with patch.dict(os.environ, D35_NIXL_WAKE=mode):
                    assert [
                        create(s)
                        for s in ("KVCR-DIRECT-test", "KVCR-Guard-test", "non-kvcr")
                    ] == expected
            with patch.dict(os.environ, D35_NIXL_WAKE="other"):
                try:
                    create("KVCR-DIRECT-test")
                except ValueError:
                    pass
                else:
                    raise AssertionError("Unexpected mode accepted")
        assert (base / "_api.py").read_bytes() == (api / "_api.py").read_bytes()
        (base / "_api.py").write_text("unknown")
        try:
            stage(base, root)
        except RuntimeError:
            pass
        else:
            raise AssertionError("Unexpected source accepted")
        assert not (root / "nixl_cu13").exists()
        print("Pinned wrapper checks passed")


if __name__ == "__main__":
    if len(sys.argv) != 2 or not __debug__:
        raise SystemExit("Supply the pinned NIXL src/api/python path with checks on")
    main(Path(sys.argv[1]))
