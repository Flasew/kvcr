# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Supervisor for the guard-direct vLLM 0.35 TP4 port."""

import hashlib
import importlib.metadata
import json
import mmap
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from decimal import Decimal
from pathlib import Path

from gd35 import place
from gd35.ownership import LOW, storage_layout

HERE = Path(__file__).resolve().parent
DIRECT_SHA = "239b61aae8ab62114a8543891c769ca6f0d664e0"
GIB = 2**30
RANKS = 4


def source_digest():
    # The launcher also runs from an unpacked source tree without Git metadata.
    root = HERE.parents[1]
    digest = hashlib.sha256()
    for directory in (root / "src" / "kvcr", HERE / "gd35"):
        for path in sorted(directory.rglob("*.py")):
            digest.update(str(path.relative_to(root)).encode() + b"\0")
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def enabled(name, default="1"):
    value = os.environ.get(name, default)
    if value not in {"0", "1"}:
        raise ValueError(f"{name} must be 0 or 1")
    return value == "1"


def pool_budget(*, smoke):
    if smoke:
        return GIB
    gib = os.environ.get("DIRECT_POOL_GIB_PER_RANK", "100")
    if not (gib.isascii() and gib.isdecimal() and 1 <= int(gib) <= 160):
        raise ValueError("DIRECT_POOL_GIB_PER_RANK must be an integer in [1, 160]")
    return int(gib) * GIB


def config_for(sock, digest, budget):
    return {
        "kv_connector": "KVCRDirectGuardConnector",
        "kv_connector_module_path": "gd35.connector",
        "kv_role": "kv_both",
        "kv_load_failure_policy": "recompute",
        "kv_connector_extra_config": {
            "spec_name": "KVCRDirectGuardSpec",
            "spec_module_path": "gd35.spec",
            "cpu_bytes_to_use": 0,
            "guard_pool_bytes": budget,
            "router_hint_block_size": 64,
            "opportunistic_query": False,
            "guard_socket_path": str(sock),
            "compatibility_digest": digest,
            "control_ports": list(range(17771, 17771 + RANKS)),
            "control_advertise_host": "127.0.0.1",
            "metadata_inventory_gate": True,
            "direct_mla_single": enabled("DIRECT_MLA_SINGLE", "0"),
            **({"direct_mla_owner": LOW} if enabled("D35_LOW_OWNER", "0") else {}),
            "direct_skip_ready": enabled("DIRECT_SKIP_READY"),
            "direct_rank_nics": enabled("DIRECT_RANK_NICS"),
            "metadata_max_keys_per_request": 524288,
            "metadata_query_batch_keys": 32768,
            "enable_telemetry": True,
        },
    }


def pool_sizes(sizes, budget):
    # Round at page granularity, retaining a fixed budget per rank.
    pages, spare = divmod(budget, mmap.PAGESIZE)
    if spare or min(sizes) <= 0:
        raise ValueError("Invalid pool size")
    share = [divmod(pages * n, sum(sizes)) for n in sizes]
    counts = [base for base, _ in share]
    by_remainder = sorted(range(len(sizes)), key=lambda i: -share[i][1])
    for i in by_remainder[: pages - sum(counts)]:
        counts[i] += 1
    if min(counts) <= 0 or sum(counts) != pages:
        raise ValueError("Cannot fit the GLM regions in this budget")
    return ",".join(
        format(Decimal(n * mmap.PAGESIZE) / Decimal(GIB), "f") for n in counts
    )


def start_guard(root, env, sock, digest, budget, plans):
    if any(plan != plans[0] for plan in plans):
        raise ValueError("Per-rank memory geometry mismatch")
    sizes = [n for label, n in plans[0]]
    pools = pool_sizes(sizes, budget)
    print(
        "DIRECT_POOLS",
        json.dumps(
            {
                "ranks": RANKS,
                "bytes_per_rank": budget,
                "regions": plans[0],
                "minimum_blocks": min(
                    int(Decimal(x) * GIB) // n for x, n in zip(pools.split(","), sizes)
                ),
            }
        ),
        flush=True,
    )
    command = [
        sys.executable,
        "-m",
        "kvcr.service.server",
        "--startup-timeout-seconds",
        "900",
        "--socket-path",
        str(sock),
        "--pool-dir",
        str(root / "pools"),
        "--guard-count",
        str(RANKS),
        "--pool-sizes-gb",
        pools,
        "--compatibility-digest",
        digest,
    ]
    if place.enabled(env):
        return place.start(command, env, sock, budget, terminate)
    numa = ["numactl", "--interleave=all"]
    if shutil.which(numa[0]) and subprocess.run([*numa, "true"]).returncode == 0:
        command = numa + command
        print("DIRECT_NUMA interleave=all", flush=True)
    else:
        print("DIRECT_NUMA default", flush=True)
    return subprocess.Popen(
        command, env={**env, "CUDA_VISIBLE_DEVICES": ""}, start_new_session=True
    )


def terminate(process):
    if process is None:
        return
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=40)
        except subprocess.TimeoutExpired:
            print(f"DIRECT_TIMEOUT pid={process.pid}", flush=True)
    # Handle a failed API server leaving children in its own process group.
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    for _ in range(50):
        process.poll()
        time.sleep(0.2)
        try:
            os.killpg(process.pid, 0)
        except ProcessLookupError:
            return
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait(timeout=5)


def main():
    bench = sys.argv[1:] == ["--bench"]
    smoke = bench or sys.argv[1:] == ["--smoke"]
    if smoke:
        command = [sys.executable, str(HERE / "smoke.py")]
    elif len(sys.argv) > 2 and sys.argv[1] == "--":
        command = sys.argv[2:]
        if any(arg.split("=")[0] == "--kv-transfer-config" for arg in command):
            raise SystemExit("direct/run.py provides --kv-transfer-config")
    else:
        raise SystemExit(
            "usage: run.py --smoke | --bench | -- python -m "
            "vllm.entrypoints.openai.api_server --model ..."
        )
    from packaging.specifiers import SpecifierSet

    requirements = {
        "vllm": "==0.35.0",
        "nixl": ">=1.5.0,<1.6",
        "msgspec": ">=0.21.0,<1",
        "pyzmq": ">=25,<28",
    }
    versions = {key: importlib.metadata.version(key) for key in requirements}
    sources = source_digest()
    print(
        "DIRECT_VERSIONS",
        json.dumps(
            {**versions, "source_sha256": sources, "guard_direct_base": DIRECT_SHA}
        ),
        flush=True,
    )
    for key, value in versions.items():
        if value not in SpecifierSet(requirements[key]):
            raise RuntimeError(f"Unsupported {key} version {value}")
    stopping = False

    def stop(signum, frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    with tempfile.TemporaryDirectory(prefix="ix-gd-", dir="/dev/shm") as directory:
        root = Path(directory)
        (root / "pools").mkdir()
        (root / "rpc").mkdir()
        sock = root / "guard.sock"
        budget = 8 * GIB if bench else pool_budget(smoke=smoke)
        storage = [budget, enabled("DIRECT_MLA_SINGLE", "0")]
        owner_layout = storage_layout(os.environ, smoke=smoke)
        if owner_layout == LOW:
            if bench:
                raise ValueError(
                    "D35_LOW_OWNER requires a reader smoke or paired service"
                )
            storage.append(owner_layout)
        digest = hashlib.sha256(
            json.dumps([sources, DIRECT_SHA, command, storage]).encode()
        ).hexdigest()
        paired = not smoke and "D35_N196" in os.environ
        if paired:
            if os.environ.get("D35_ROLE") != "agg":
                raise ValueError("Independent TP4 hints require aggregate workers")
            from gd35.distributed import compatibility

            digest = compatibility(command, os.environ, pool_bytes=budget)
        config = config_for(sock, digest, budget)
        if paired:
            from gd35.distributed import configure, event_command

            config = configure(config, os.environ)
            command, events = event_command(command, os.environ)
            print("DIRECT_EVENTS", json.dumps(events), flush=True)
            os.environ.update(
                VLLM_KV_CACHE_LAYOUT="BLHNC", VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES="1"
            )
        print("DIRECT_CONFIG", json.dumps(config), flush=True)
        command += ["--kv-transfer-config", json.dumps(config)]
        env = os.environ.copy()
        env.pop("RUN_DIR", None)
        env.pop("KVCR_TELEMETRY_DIR", None)
        env.update(
            PYTHONPATH=os.pathsep.join(
                filter(
                    None,
                    (str(HERE), str(HERE.parents[1] / "src"), env.get("PYTHONPATH")),
                )
            ),
            DIRECT_RUN_DIR=directory,
            DIRECT_BENCH="1" if bench else "0",
            KVCR_DIRECT_META_DIR=str(root / "rpc"),
            KVCR_NVTX_LEVEL="off",
            VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES="1",
            NIXL_UCX_SGL_ENABLE="1",
            UCX_NET_DEVICES="mlx5_0:1",
            UCX_TLS="rc,cuda_copy",
            UCX_MAX_RMA_RAILS="1",
            UCX_PROTO_ENABLE="y",
            UCX_MEMTYPE_CACHE="n",
            UCX_RNDV_THRESH="4096",
            UCX_ZCOPY_THRESH="4096",
            UCX_RNDV_SCHEME="get_zcopy",
            UCX_REG_NONBLOCK_MEM_TYPES="",
            KVCR_UCX_HOST_REGISTRATION="",
            UCX_REG_NONBLOCK_FALLBACK="n",
        )
        if smoke:
            allow = set()
            if not bench and env.get("D35_READERS") == "1":
                # Preserve only the pinned-reader deployment proof. Never
                # inherit router endpoints, policy flags or a real pool size.
                allow = {
                    "D35_READERS",
                    "D35_READER_TRITON",
                    "D35_READER_SMS",
                    "D35_GATHER_PERCENT",
                    "D35_READER_BLOCKING",
                    "D35_READER_DRAIN",
                    "D35_READER_GROUP",
                    "D35_READER_NATIVE",
                    "D35_NATIVE_EVENT_SPIN",
                    "D35_STORE_WAKE",
                    "D35_IDLE_POLL",
                    "D35_LOW_OWNER",
                    "D35_DMA_WINDOW_PAGES",
                    "D35_DMA_DRAIN_PAGES",
                    "D35_EARLY_READERS",
                    "D35_STRIPED_H2D",
                    "D35_TP_BATCH",
                    "D35_LOCAL_BATCH",
                    "D35_FAMILY",
                    "D35_ROLE",
                    "D35_N196",
                    "D35_RECEIPTS",
                }
            for key in list(env):
                if key.startswith("D35_") and key not in allow:
                    del env[key]
            env["DIRECT_SMOKE"] = "1"
        else:
            env.pop("DIRECT_SMOKE", None)
        plan_files = [root / f"regions-{rank}.json" for rank in range(RANKS)]
        guard = worker = None
        try:
            worker = subprocess.Popen(command, env=env, start_new_session=True)
            deadline = time.monotonic() + (600 if smoke else 3600)
            while not stopping:
                if worker.poll() is not None:
                    return worker.returncode
                if guard is None and all(path.exists() for path in plan_files):
                    plans = [json.loads(path.read_bytes()) for path in plan_files]
                    guard = start_guard(root, env, sock, digest, budget, plans)
                if guard is not None:
                    if guard.poll() is not None:
                        raise RuntimeError(f"Guard exited with {guard.returncode}")
                    if not (root / "guard-ready").exists() and place.ready(guard, sock):
                        (root / "guard-ready").touch()
                if time.monotonic() > deadline and (smoke or guard is None):
                    raise TimeoutError("Timed out waiting for TP4 Guard")
                time.sleep(0.1 if guard is None else 0.25)
            return 0
        finally:
            try:
                terminate(worker)
            finally:
                place.stop(guard, terminate)


if __name__ == "__main__":
    raise SystemExit(main())
