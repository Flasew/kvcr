# SPDX-License-Identifier: Apache-2.0
"""No CUDA, serving libraries, network or model files required."""

import ast
import asyncio
import contextlib
import csv
import importlib.machinery
import io
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from audit import audit, verify
from stage import MODES, PINS, digest, stage

HERE = Path(__file__).resolve().parent


def find_source():
    if root := os.environ.get("D35_LAZY_ROOT"):
        return Path(root).resolve()
    for parent in HERE.parents:
        candidate = parent / "src/dynamo/components/src"
        if (candidate / "dynamo/vllm/handlers.py").is_file():
            return candidate
    raise FileNotFoundError(
        "Set D35_LAZY_ROOT to the pinned Dynamo components/src folder."
    )


SOURCE = find_source()


def fake_handler(src, trace):
    """Exercise actual staged constructor, wrapper, and generate with inert dependencies."""
    tree = ast.parse(src)
    cls = next(
        s
        for s in tree.body
        if isinstance(s, ast.ClassDef) and s.name == "DecodeWorkerHandler"
    )
    cls.body = [
        f for f in cls.body if getattr(f, "name", "") in ("__init__", "generate")
    ]
    helpers = [
        s
        for s in tree.body
        if ast.unparse(s).startswith(
            (
                "import sys as _d35_sys",
                "import threading as _d35_threading",
                "_d35_cold = ",
                "def _d35_stamp(",
                "def _translate_vllm_client_errors(",
            )
        )
    ]

    class Base:
        def __init__(self, *args, **kwargs):
            self.config = SimpleNamespace(disaggregation_mode="agg")
            self.use_vllm_tokenizer = False
            self._multimodal_request_processor = SimpleNamespace(
                validate_multimodal_request=lambda _: None
            )

        async def _generate_token_mode(self, req, context, rid, nvtx_stages):
            trace("tokens")
            if req.get("fail"):
                raise ValueError("sentinel failure")
            yield {"token_ids": [88]}

    ns = {
        "__package__": "dynamo.vllm",
        "BaseWorkerHandler": Base,
        "normalize_request_token_ids": lambda req: trace("handler"),
        "_backend_metadata_upload_settings": lambda req: None,
        "logger": SimpleNamespace(debug=lambda _: None),
        "DisaggregationMode": SimpleNamespace(DECODE="decode"),
        "_nvtx": SimpleNamespace(
            handler_stages=lambda *_: SimpleNamespace(close=lambda: None)
        ),
        "time_and_log_code_section": lambda _: contextlib.nullcontext(
            SimpleNamespace(stop_interval=lambda: None)
        ),
        "time": time,
        "json": json,
    }
    import __future__

    code = compile(
        ast.Module(helpers + [cls], type_ignores=[]),
        "isolated",
        "exec",
        __future__.annotations.compiler_flag,
    )
    exec(code, ns)  # noqa: S102 - only reviewed, hash-pinned handler fragments
    return ns["DecodeWorkerHandler"]


class TestStudy(unittest.TestCase):
    def test_staging(self):
        for mode in MODES:
            with self.subTest(mode=mode), tempfile.TemporaryDirectory(dir=HERE) as tmp:
                target = Path(tmp) / "private"
                result = stage(SOURCE, target, mode)
                self.assertEqual(result["source"], PINS)
                file = target / "dynamo/vllm/handlers.py"
                self.assertEqual(
                    digest(file.read_bytes()) == PINS["handlers.py"], mode == "control"
                )
                self.assertEqual(
                    file.read_bytes().count(b"_d35_stamp(") > 0, "observe" in mode
                )
                self.assertEqual(
                    (file.parent / "errors.py").resolve(),
                    (SOURCE / "dynamo/vllm/errors.py").resolve(),
                )
                resolved = importlib.machinery.PathFinder.find_spec(
                    "dynamo.vllm.handlers", [str(file.parent)]
                )
                self.assertEqual(Path(resolved.origin), file)
                with self.assertRaises(ValueError):
                    stage(SOURCE, target, mode)
                self.check_handler(file.read_text(), target, mode)

    def check_handler(self, src, target, mode):
        scratch = target / "stub"
        scratch.mkdir()
        (scratch / "errors.py").write_text(
            "import time\ntime.sleep(0.004)\n"
            "def _translate_vllm_client_errors(gen, req, rid):\n"
            "    assert req['number'] == rid\n    return gen\n"
        )
        module = ModuleType("dynamo.vllm")
        module.__path__ = [str(scratch)]
        rows = []

        def trace(tag):
            rows.append(
                {
                    "ns": time.monotonic_ns(),
                    "tid": threading.get_native_id(),
                    "tag": tag,
                }
            )

        seen = []
        context = SimpleNamespace(
            id=lambda: 19, notify_first_token=lambda: seen.append(True)
        )

        async def serve(h):
            for _ in range(2):
                self.assertEqual(
                    [r async for r in h.generate({"number": 19}, context)],
                    [{"token_ids": [88]}],
                )
            with self.assertRaisesRegex(ValueError, "sentinel failure"):
                _ = [r async for r in h.generate({"number": 19, "fail": True}, context)]

        log = io.StringIO()
        with (
            patch.dict(sys.modules, {"dynamo.vllm": module}),
            contextlib.redirect_stdout(log),
        ):
            sys.modules.pop("dynamo.vllm.errors", None)
            cls = fake_handler(src, trace)
            self.assertNotIn("dynamo.vllm.errors", sys.modules)
            obj = cls(None, None, None, None)
            self.assertEqual(
                "dynamo.vllm.errors" in sys.modules, mode.startswith("early")
            )
            asyncio.run(serve(obj))
            self.assertIn("dynamo.vllm.errors", sys.modules)
            self.assertEqual(len(seen), 2)
        if "observe" not in mode:
            self.assertEqual(log.getvalue(), "")
            return
        self.assertEqual(len(log.getvalue().splitlines()), 1)
        (target / "worker.log").write_text(log.getvalue())
        with (target / "dispatch-mock.csv").open("w") as f:
            out = csv.DictWriter(f, list(rows[0]))
            out.writeheader()
            out.writerows(rows)
        result = audit(target, mode)
        self.assertFalse(result["cached_before_init"])
        self.assertEqual(
            result["cached_before_request_import"], mode.startswith("early")
        )
        region = (
            "constructor_import_region_ms"
            if mode.startswith("early")
            else "request_import_ms"
        )
        self.assertGreaterEqual(result[region], 3.9)
        record = json.loads(log.getvalue().split(" ", 1)[1])
        with self.assertRaises(ValueError):
            verify(record, rows[2:], mode)
        record["before"][2] += 1
        with self.assertRaises(ValueError):
            verify(record, rows, mode)

    def test_preserve_precompiled_translator(self):
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            root = Path(tmp) / "mock"
            dest = Path(tmp) / "private"
            sub = Path("dynamo/vllm")
            cache = root / sub / "__pycache__"
            cache.mkdir(parents=True)
            for name in PINS:
                (root / sub / name).symlink_to(SOURCE / sub / name)
                (cache / name.replace(".py", ".cpython-314.pyc")).write_bytes(
                    b"sentinel"
                )
            stage(root, dest, "observe")
            names = [p.name for p in (dest / sub / "__pycache__").glob("*.pyc")]
            self.assertEqual(names, ["errors.cpython-314.pyc"])

    def test_unexpected_sources(self):
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            root = Path(tmp) / "bad"
            target = Path(tmp) / "probe"
            d = root / "dynamo/vllm"
            d.mkdir(parents=True)
            for name in PINS:
                (d / name).write_bytes(b"wrong version")
            with self.assertRaises(ValueError):
                stage(root, target, "early")
            self.assertFalse(target.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
