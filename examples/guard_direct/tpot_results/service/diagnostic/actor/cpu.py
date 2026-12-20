# SPDX-License-Identifier: Apache-2.0
"""Apply the opt-in patch to a disposable copy of a checkout and run CPU checks."""

import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run(repo):
    if not __debug__:
        raise RuntimeError("The archived source checks require assertions")
    assert "VLLM_SOURCE_ROOT" in os.environ
    vllm = Path(os.environ["VLLM_SOURCE_ROOT"]).resolve()
    assert (vllm / "vllm/v1/worker/worker_base.py").is_file()
    ident = json.loads((HERE / "identity.json").read_text())
    change = HERE / "branch.patch"
    assert digest(change) == ident["sha256"]
    archive = subprocess.check_output(
        [
            "git",
            "archive",
            "--format=tar",
            "HEAD",
            "examples/guard_direct",
            "src",
            "tests/unit",
            "pyproject.toml",
        ],
        cwd=repo,
    )
    with TemporaryDirectory() as d:
        base = Path(d)
        src = base / "src"
        src.mkdir()
        with tarfile.open(fileobj=io.BytesIO(archive)) as f:
            assert all(m.isfile() or m.isdir() for m in f.getmembers())
            f.extractall(src, filter="data")
        cmd = ["git", "apply", "--whitespace=error-all"]
        git_env = dict(os.environ, GIT_CEILING_DIRECTORIES=str(base))
        # This experiment predates readers-only restores. Undo that one delta
        # in the disposable export and verify the archived inputs before use.
        worker = "examples/guard_direct/gd35/worker.py"
        if digest(src / worker) != ident["inputs"][worker]:
            reader = HERE / "resources/reader.patch"
            assert digest(reader) == (
                "d525387d9821e804ee641510de31fe6e333266d6375706094bbec15fe82e566b"
            )
            subprocess.run(
                [*cmd, "--reverse", str(reader)], cwd=src, env=git_env, check=True
            )
        for k, h in ident["inputs"].items():
            assert digest(src / k) == h
        for flags in (["--check"], [], ["--check", "--reverse"]):
            subprocess.run(
                [*cmd, *flags, str(change)], cwd=src, env=git_env, check=True
            )
        for k, h in ident["files"].items():
            assert digest(src / k) == h
        paths = (
            HERE,
            src / "examples/guard_direct",
            src / "src",
            src,
            src / "tests/unit",
            vllm,
        )
        (base / "scratch").mkdir()
        env = dict(
            os.environ,
            ROOT=str(src),
            VLLM_SOURCE_ROOT=str(vllm),
            PYTHONPATH=os.pathsep.join(map(str, paths)),
            PYTHONDONTWRITEBYTECODE="1",
            CUDA_VISIBLE_DEVICES="",
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            TMPDIR="/proc/self/cwd/scratch",
        )
        for names in (
            ("test_actor", "metadata_startup"),
            (
                "check_single_fence",
                "check_shared_store",
                "check_early_readers",
                "check_group",
                "check_readers",
            ),
            ("check_quiet_poll", "check_compact_ready"),
        ):
            subprocess.run(
                [sys.executable, "-B", "-m", "unittest", *names],
                cwd=base,
                env=env,
                check=True,
            )


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[5])
