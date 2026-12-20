# SPDX-License-Identifier: Apache-2.0
"""Isolated per-GPU graph sentinel. No peer or remote access is issued."""

import json
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from driver import _ContextDriver

rank = int(sys.argv[1])
assert 0 <= rank < 4
torch.set_num_threads(1)
torch.cuda.set_device(rank)
stream = torch.cuda.Stream(device=rank)
torch.cuda.set_stream(stream)
assert torch.cuda.current_device() == rank
driver = _ContextDriver()
cache = torch.zeros(1 << 28, device="cuda", dtype=torch.uint8)
ptr = cache.data_ptr()
buf = torch.ones(8192, device="cuda", dtype=torch.float32)
src = torch.ones((128, 2048, 2048), device="cuda", dtype=torch.bfloat16)
vec = torch.ones((8, 2048), device="cuda", dtype=src.dtype)
out = torch.empty_like(vec)
data = []


def sample():
    return driver.sample(ptr)


def capture(op, n):
    for i in range(40):
        op(i)
    stream.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        for i in range(n):
            op(i)
    return g


def vector(i):
    buf.add_(1.0)


def hbm(i):
    torch.mm(vec, src[i % 128], out=out)


graphs = {"small": capture(vector, 2048), "read": capture(hbm, 512)}
events = [torch.cuda.Event(enable_timing=True) for _ in range(34)]


def stage(name):
    state = sample()
    row = dict(
        rank=rank,
        stage=name,
        flags=state["flags"],
        kv_sync=state["kv_sync"],
        attr_status=state["attr_status"],
    )
    for k, g in graphs.items():
        for _ in range(6):
            g.replay()
        for e in events:
            e.record(stream)
            g.replay()
        stream.synchronize()
        vals = [
            round(a.elapsed_time(b) * 1000, 2)
            for a, b in zip(events[3:-1], events[4:], strict=True)
        ]
        row[k] = vals
        row[k + "_med"] = round(statistics.median(vals), 2)
    assert bool((out == 2048).all().item())
    data.append(row)
    print(
        "MICRO",
        rank,
        name,
        state["flags"],
        state["kv_sync"],
        row["small_med"],
        row["read_med"],
        flush=True,
    )
    Path(f"micro-{rank}.json").write_text(json.dumps(data) + "\n")


def launch():
    from nixl import nixl_agent, nixl_agent_config

    return nixl_agent(
        "sentinel" + str(rank),
        nixl_agent_config(
            num_threads=4,
            capture_telemetry=True,
            enable_listen_thread=True,
            listen_port=0,
            backends=["UCX"],
        ),
    )


def register(agent):
    return agent.register_memory([(ptr, cache.numel(), rank, "")], mem_type="VRAM")


stage("initial")
stage("control")
if rank in (0, 1):
    pre = sample()["flags"]
    if not pre & 0x80:
        driver.enable(pre)
    assert sample()["flags"] == pre | 0x80
stage("context")
with ThreadPoolExecutor(max_workers=1) as pool:
    agent = pool.submit(launch).result()
    stage("agent")
    region = pool.submit(register, agent).result()
    assert region is not None
    stage("registration")
    pinned = torch.zeros(1 << 28, dtype=torch.uint8, pin_memory=True)
    stage("host")
    assert pool.submit(agent.deregister_memory, region).result() is not False
    stage("deregistered")
print("DONE", rank, flush=True)
