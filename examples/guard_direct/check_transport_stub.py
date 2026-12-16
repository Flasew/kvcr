# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Install test doubles before importing the modules that depend on them.
# ruff: noqa: E402

"""CPU-only control-plane test with fake NIXL and PyTorch.

Set VLLM_SOURCE_ROOT to the directory containing vllm/ to use a local
vLLM 0.35.0 checkout. By default, use the installed package's sources.
"""

import importlib.util
import json
import logging
import os
import sys
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace as S

import msgspec
import numpy as np
import smoke
import zmq
from run import GIB, config_for, pool_sizes


def fake_agent(name, _):
    agent = FakeNixlAgent()
    agent.name = name
    agent.state = "DONE"
    return agent


ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests" / "unit")]


def vllm_root():
    source = os.environ.get("VLLM_SOURCE_ROOT")
    if source:
        return Path(source).expanduser().resolve()
    package = importlib.util.find_spec("vllm")
    if package is None or not package.origin:
        raise RuntimeError(
            "Install vLLM 0.35.0 or set VLLM_SOURCE_ROOT to its source checkout"
        )
    return Path(package.origin).resolve().parents[1]


VLLM_ROOT = vllm_root()

sys.modules["nixl"] = S(
    nixl_agent=fake_agent, nixl_agent_config=S, nixlRemoteDisconnectError=RuntimeError
)
from _kvcr_test_utils import FakeNixlAgent, free_port

from kvcr.service.server import _KVCRService, _parse_pool_sizes_gb


class Row:
    def __init__(self, data):
        self.data = data

    def random_(self, low, high):
        self.data[:] = np.random.randint(low, high, self.data.shape, dtype=np.int8)


class Tensor:
    def __init__(self, shape, device, dtype):
        self.shape = shape
        self.device = S(index=int(device[-1]), type="cuda")
        self.data = np.zeros(shape, dtype)

    def __getitem__(self, index):
        return Row(self.data[index])

    def data_ptr(self):
        return self.data.ctypes.data

    def element_size(self):
        return 1

    def stride(self, i):
        return self.data.strides[i]


def real_module(name):
    path = VLLM_ROOT / (name.replace(".", "/") + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)


sys.modules["torch"] = S(
    Tensor=Tensor,
    int8=np.int8,
    device=str,
    zeros=Tensor,
    manual_seed=np.random.seed,
    equal=lambda left, right: np.array_equal(left.data, right.data),
    accelerator=S(set_device_index=lambda rank: None),
    cuda=S(
        set_device=lambda rank: None,
        synchronize=lambda: None,
        current_stream=lambda rank: None,
        Event=lambda: S(query=lambda: True, record=lambda stream: None),
    ),
)
sys.modules["prometheus_client"] = S(Counter=object, Gauge=object, Histogram=object)
sys.modules["vllm.config"] = S(VllmConfig=object, KVTransferConfig=S)
sys.modules["vllm.config.kv_transfer"] = S(KVTransferConfig=S)
logging.Logger.warning_once = logging.Logger.warning
sys.modules["vllm.logger"] = S(init_logger=logging.getLogger)
real_module("vllm.v1.kv_hints.protocol")
sys.modules["vllm.v1.kv_hints"] = sys.modules["vllm.v1.kv_hints.protocol"]
sys.modules["vllm.utils.math_utils"] = S(cdiv=lambda n, d: (n + d - 1) // d)
sys.modules["vllm.v1.core.kv_cache_utils"] = S(
    BlockHash=bytes, maybe_convert_block_hash=bytes
)
v1 = "vllm.distributed.kv_transfer.kv_connector.v1"
sys.modules[v1.removesuffix(".v1") + ".factory"] = S(KVConnectorFactory=object)
sys.modules[v1 + ".offloading_connector"] = S(OffloadingConnector=object)
for name in [
    "vllm.v1.kv_offload.config",
    "vllm.v1.metrics.cache_hit_source",
    "vllm.v1.kv_offload.base",
    "vllm.v1.kv_offload.factory",
    "vllm.v1.kv_offload.pointer_utils",
    v1 + ".metrics",
    v1 + ".offloading.metrics",
]:
    real_module(name)
from gd35.visibility import GPUVisibility
from gd35.worker import DIRECT_TRANSPORT

GPUVisibility.for_device = lambda device: GPUVisibility(100, 1, None)


def check_prefetch(rank, extra, keys):
    """Address a source rank over its real control socket, outside any request."""
    source = f"tcp://127.0.0.1:{extra['control_ports'][rank]}"
    key = keys[rank % len(keys)]
    # The router sees only the low 64 bits before vLLM's four-byte group ID.
    block_hash = int.from_bytes(key[-12:-4], "big")
    ctx = zmq.Context.instance()
    with ctx.socket(zmq.PULL) as destination, ctx.socket(zmq.PUSH) as router:
        destination.linger = router.linger = 0
        port = destination.bind_to_random_port("tcp://127.0.0.1")
        router.connect(source)
        envelope = dict(
            protocol_version="0.1",
            message_id=f"tp-{rank}",
            actions=[
                dict(
                    action_id="prefetch",
                    action_type="kv.prefetch",
                    action_version="1.0",
                    payload=dict(
                        destination_control_endpoint=f"tcp://127.0.0.1:{port}",
                        block_hashes=[block_hash],
                    ),
                )
            ],
        )
        router.send(msgspec.msgpack.encode(envelope))
        if not destination.poll(5000):
            raise TimeoutError(f"TP{rank} did not resolve independent prefetch")
        reply = msgspec.msgpack.decode(destination.recv())
    [group] = reply["groups"]
    if (
        reply["type"] != "keys_to_fetch"
        or reply["sender_control_endpoint"] != source
        or reply["message_id"] != envelope["message_id"]
        or reply["action_id"] != "prefetch"
        or reply["move"]
        or group["keys"] != [key]
        or group["block_hashes"] != [block_hash]
        or group["sizes"] != smoke.block_sizes()
    ):
        raise AssertionError(f"Wrong TP{rank} prefetch plan: {reply!r}")
    print("DIRECT_PREFETCH_RESOLVED", rank, flush=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="ix-cpu-") as directory:
        root = Path(directory)
        sock = root / "guard.sock"
        sizes = smoke.block_sizes()
        pools = _parse_pool_sizes_gb(pool_sizes(sizes, 16 * 2**20))
        digest = "1" * 64
        os.environ.update(
            DIRECT_TRANSPORT,
            DIRECT_RUN_DIR=directory,
            KVCR_DIRECT_META_DIR=directory,
            DIRECT_SMOKE="1",
        )
        config = config_for(sock, digest, GIB)
        config["kv_connector_extra_config"]["control_ports"] = [
            free_port() for _ in range(4)
        ]
        service = _KVCRService(sock, directory, 4, pools, digest, journal_bytes=2**20)
        server_thread = threading.Thread(target=service.serve_forever, daemon=True)
        server_thread.start()
        try:
            (root / "guard-ready").touch()
            sys.argv = [__file__, "--kv-transfer-config", json.dumps(config)]
            smoke.main(after_store=check_prefetch)
        finally:
            service.shutdown()
            server_thread.join(5)
            service.close()
        print("CPU_STUB_CONTROL_PLANE_PASS (no CUDA or NIXL)")
