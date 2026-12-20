# SPDX-License-Identifier: Apache-2.0
"""TP4 compute replay with the FlashInfer allreduce backend used on the GLM workers."""

import json
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from datetime import timedelta
import torch
import torch.distributed as dist
import flashinfer.comm as comm
from flashinfer.comm.mnnvl import TorchDistBackend
from driver import _ContextDriver

rank = int(sys.argv[1])
assert 0 <= rank < 4
torch.set_num_threads(1)
torch.cuda.set_device(rank)
stream = torch.cuda.Stream(device=rank)
torch.cuda.set_stream(stream)
assert torch.cuda.current_device() == rank
driver = _ContextDriver()
cache = torch.zeros(3110 * 3452528, device="cuda", dtype=torch.uint8)
ptr = cache.data_ptr()
buf = torch.ones(8192, device="cuda", dtype=torch.float32)
src = torch.ones((256, 8192, 8192), device="cuda", dtype=torch.bfloat16)
vec = torch.ones((8, 8192), device="cuda", dtype=src.dtype)
out = torch.empty_like(vec)
data = []
dist.init_process_group(
    backend="gloo",
    rank=rank,
    world_size=4,
    init_method=(Path.cwd()/"tp").as_uri(),
    timeout=timedelta(seconds=60),
)
group = dist.group.WORLD
workspace = comm.create_allreduce_fusion_workspace(
    backend="mnnvl",
    world_size=4,
    rank=rank,
    max_token_num=256,
    hidden_dim=6144,
    dtype=src.dtype,
    comm_backend=TorchDistBackend(group=group),
    group=group,
)
assert workspace.mc_ptr
ar_x = torch.full((8, 6144), float(rank + 1), dtype=src.dtype, device="cuda")


def ar(i):
    return comm.allreduce_fusion(
        input=ar_x,
        workspace=workspace,
        pattern=comm.AllReduceFusionPattern.kAllReduce,
        launch_with_pdl=True,
        trigger_completion_at_end=False,
    )


def mixed(i):
    hbm(i)
    ar(i)


assert bool((ar(0) == 10).all().item())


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
    torch.mm(vec, src[i % 256], out=out)


graphs = {
    "ar": capture(ar, 624),
    "read": capture(hbm, 256),
    "mixed": capture(mixed, 156),
}
events = [torch.cuda.Event(enable_timing=True) for _ in range(34)]


def stage(name):
    stream.synchronize()
    dist.barrier()
    state = sample()
    row = dict(
        rank=rank,
        stage=name,
        flags=state["flags"],
        kv_sync=state["kv_sync"],
        attr_status=state["attr_status"],
    )
    for k, g in graphs.items():
        dist.barrier()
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
    assert bool((out == 8192).all().item())
    data.append(row)
    print(
        "MICRO",
        rank,
        name,
        state["flags"],
        state["kv_sync"],
        row["ar_med"],
        row["mixed_med"],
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
if rank in range(4):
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
    pinned = torch.zeros(8 << 30, dtype=torch.uint8, pin_memory=True)
    stage("host")
    group2 = dist.ProcessGroupNCCL(
        dist.FileStore(str(Path.cwd()/"second"), 4), rank, 4, timeout=timedelta(seconds=60)
    )
    send = ar_x.clone()
    dest = send.new_empty((4 * send.shape[0], send.shape[1]))
    group2._allgather_base(dest, send).wait()
    stream.synchronize()
    assert dest.shape[0] == 32
    stage("private")
    assert pool.submit(agent.deregister_memory, region).result() is not False
    stage("deregistered")
assert bool((ar(0) == 10).all().item())
dist.barrier()
workspace.destroy()
dist.destroy_process_group()
print("DONE", rank, flush=True)
