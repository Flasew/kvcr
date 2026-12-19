# SPDX-License-Identifier: Apache-2.0
"""Build a disposable import overlay for the Dynamo error translator study."""

import argparse
import hashlib
import json
from pathlib import Path

PINS = {
    "handlers.py": "11966597ffc726cb889535313d1132686a7cdfc6d7d1df1f3519fb7ff6173ce5",
    "errors.py": "0143dee8d1ff7fe4cf2dafc5ae2fd11fe23076d514d2b17d9a3a7c5c66cd96cc",
}
MODES = ("control", "early", "observe", "early-observe")
IMPORT = "    from .errors import _translate_vllm_client_errors as translate\n"
INIT = "        self._first_token_source = first_token_source\n"
EARLY = """        # Only a concrete serving worker needs these optional SDK types.
        from .errors import _translate_vllm_client_errors as _d35_translator  # noqa: F401
"""
HELPERS = """
import sys as _d35_sys
import threading as _d35_threading

_d35_cold = {"mode": %r}

def _d35_stamp(key):
    _d35_cold[key] = (
        time.monotonic_ns(),
        time.thread_time_ns(),
        _d35_threading.get_native_id(),
        "dynamo.vllm.errors" in _d35_sys.modules,
    )

"""
BEFORE = """    if _d35_cold and "before" not in _d35_cold:
        _d35_stamp("before")
"""
AFTER = """    if _d35_cold and "after" not in _d35_cold:
        _d35_stamp("after")
"""
DEFERRED = """                        if _d35_cold:
                            print("D35_LAZY_IMPORT", json.dumps(_d35_cold), flush=True)
                            _d35_cold.clear()
"""


def digest(data):
    return hashlib.sha256(data).hexdigest()


def replace_once(src, key, change):
    if src.count(key) != 1:
        raise ValueError(f"Unexpected source anchor {key!r}")
    return src.replace(key, change)


def render(src, mode):
    if mode not in MODES:
        raise ValueError(mode)
    init = EARLY if mode.startswith("early") else ""
    if "observe" in mode:
        anchor = "def _translate_vllm_client_errors(\n"
        src = replace_once(src, anchor, HELPERS % mode + anchor)
        src = replace_once(src, IMPORT, BEFORE + IMPORT + AFTER)
        anchor = "                        decode_timer.stop_interval()\n"
        src = replace_once(src, anchor, anchor + DEFERRED)
        init = '        _d35_stamp("init")\n' + init + '        _d35_stamp("ready")\n'
    return replace_once(src, INIT, INIT + init)


def stage(root, out, mode):
    """root is the directory on sys.path containing the installed dynamo package."""
    root = Path(root).resolve(strict=True)
    out = Path(out).resolve()
    if out == root or root in out.parents or out.exists():
        raise ValueError("Choose a fresh directory outside the installation")
    package = root / "dynamo"
    backend = package / "vllm"
    files = {name: (backend / name).read_bytes() for name in PINS}
    current = {name: digest(data) for name, data in files.items()}
    if current != PINS:
        raise ValueError(f"Dynamo sources differ from the reviewed version {current}")
    data = render(files["handlers.py"].decode(), mode).encode()
    compile(data, "handlers.py", "exec")
    out.mkdir(mode=0o700)
    for directory in (package, backend):
        private = out / directory.relative_to(root)
        private.mkdir()
        for item in directory.iterdir():
            if item.name == "__pycache__" or item in (backend, backend / "handlers.py"):
                continue
            (private / item.name).symlink_to(item.resolve(strict=True))
        # The shared wheel is precompiled. Preserve that state for errors.py
        # and other imports, without allowing a stale handlers.pyc to win.
        cache = directory / "__pycache__"
        if cache.is_dir():
            local = private / "__pycache__"
            local.mkdir()
            for pyc in cache.glob("*.pyc"):
                if directory == backend and pyc.name.startswith("handlers."):
                    continue
                (local / pyc.name).symlink_to(pyc.resolve(strict=True))
    (private / "handlers.py").write_bytes(data)
    return {"mode": mode, "source": current, "overlay_sha256": digest(data)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("mode", choices=MODES)
    args = parser.parse_args()
    print(json.dumps(stage(args.root, args.out, args.mode), sort_keys=True))
