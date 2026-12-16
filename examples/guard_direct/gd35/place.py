# SPDX-License-Identifier: Apache-2.0
"""Place the four independent Guard pools on the NUMA nodes of their GPUs."""

import ctypes
import json
import mmap
import os
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

NODES = (0, 0, 1, 1)
GIB = 2**30
PCI = re.compile(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]")


def enabled(env):
    flag = env.get("D35_PLACE", "0")
    if flag == "0":
        return False
    if (
        flag != "1"
        or env.get("D35_ROLE") != "agg"
        or env.get("D35_FAMILY") not in ("glm53", "muse")
        or env.get("D35_N196") not in ("fetch", "prefetch")
        or env.get("DIRECT_RANK_NICS") != "1"
        or env.get("DIRECT_SMOKE")
        or not env.get("POD_IP")
        or env.get("POD_IP") != env.get("D35_HOST")
        or not env.get("D35_RECEIPTS")
        or Path(__file__).resolve().parents[3]
        != Path(env["D35_RECEIPTS"]).resolve() / "src"
    ):
        raise ValueError("D35_PLACE requires the dedicated TP4 aggregate deployment")
    return True


def _gpu_pci(index):
    # Called in the process that owns the live KV tensors. nvidia-smi index
    # order need not match CUDA's order after device visibility remapping.
    cuda = ctypes.CDLL("libcuda.so.1")
    device = ctypes.c_int()
    bus = ctypes.create_string_buffer(32)
    if cuda.cuDeviceGet(ctypes.byref(device), index) or cuda.cuDeviceGetPCIBusId(
        bus, len(bus), device
    ):
        raise RuntimeError(f"Cannot identify CUDA device {index}")
    return bus.value.decode().lower()


def _topology(rank, device, sysfs=Path("/sys")):
    if rank not in range(4):
        raise ValueError("Unexpected TP rank")
    gpu = _gpu_pci(device)
    if gpu.startswith("0000") and len(gpu) == 16:
        gpu = gpu[4:]  # Some tools print the 16-bit PCI domain with 8 digits.
    rdma = (sysfs / f"class/infiniband/mlx5_{rank}/device").resolve(strict=True)
    # Newer drivers can expose an auxiliary mlx5_core.rdma device below
    # its PCI function. Select the nearest PCI ancestor, never a bridge.
    nic = next((p for p in reversed(rdma.parts) if PCI.fullmatch(p)), "")
    for bus in (gpu, nic):
        if not PCI.fullmatch(bus):
            raise RuntimeError(f"Unexpected PCI address {bus!r}")
        node = int((sysfs / "bus/pci/devices" / bus / "numa_node").read_text())
        if node != NODES[rank]:
            raise RuntimeError(
                f"Rank {rank} PCI {bus} is on unexpected NUMA node {node}"
            )
    return dict(rank=rank, device=device, gpu=gpu, nic=nic, node=node)


def attest(root, rank, device):
    # The layout handoff atomically publishes regions-{rank}.json *after*
    # this file. The supervisor reads only after all layouts are present.
    if enabled(os.environ):
        with (root / f"pci-{rank}.json").open("x") as out:
            json.dump(_topology(rank, device), out)


def endpoint(sock, rank):
    if not enabled(os.environ):
        return sock, rank
    if rank not in range(4):
        raise ValueError("Unexpected TP rank")
    return f"{sock}.{NODES[rank]}", rank % 2


def _sample(pool, node, budget):
    # The service has already populated these tmpfs pages. Map without
    # writing, fault in a sparse sample and inspect *actual* resident nodes.
    with pool.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
        if len(m) < budget or budget < 64 * mmap.PAGESIZE:
            raise RuntimeError(f"Invalid pool size for {pool}")
        for i in range(64):
            _ = m[len(m) - 1 - i * (budget // 64)]
        lines = Path("/proc/self/numa_maps").read_text().splitlines()
        (entry,) = [line for line in lines if f"file={pool}" in line.split()]
        pages = {int(n): int(p) for n, p in re.findall(r"\bN(\d+)=(\d+)", entry)}
        if set(pages) != {node} or pages[node] < 64:
            raise RuntimeError(f"Unexpected NUMA residency for {pool}: {pages}")
        return pages[node]


class Guards:
    """Lifetime of the two child sessions, including partial startup."""

    def __init__(self, sock, budget, topology):
        self.sock = sock
        self.budget = budget
        self.topology = topology
        self.processes = []
        self.returncode = None
        self.deadline = time.monotonic() + 870  # layout handoff times out at 900 s

    def poll(self):
        for process in self.processes:
            self.returncode = process.poll()
            if self.returncode is not None:
                return self.returncode
        return None

    def ready(self):
        if time.monotonic() > self.deadline:
            raise TimeoutError("Timed out starting both NUMA Guard services")
        if len(self.processes) != 2 or not all(
            Path(f"{self.sock}.{n}").is_socket() for n in (0, 1)
        ):
            return False
        for row in self.topology:
            node = row["node"]
            local = row["rank"] % 2
            directory = self.sock.parent / "pools" / str(node)
            (pool,) = directory.glob(f"kvcr-pool_{local}-*")
            row.update(
                guard=local,
                pid=self.processes[node].pid,
                pool=pool.name,
                resident_pages_sampled=_sample(pool, node, self.budget),
            )
        if self.poll() is not None:
            raise RuntimeError("Guard exited during NUMA verification")
        print("DIRECT_NUMA_VERIFIED", json.dumps(self.topology), flush=True)
        return True


def start(command, env, sock, budget, terminate):
    topology = [
        json.loads((sock.parent / f"pci-{r}.json").read_text()) for r in range(4)
    ]
    if (
        type(budget) is not int
        or budget % GIB
        or not GIB <= budget <= 160 * GIB
        or [(t["rank"], t["node"]) for t in topology] != list(enumerate(NODES))
        or len({t[k] for t in topology for k in ("gpu", "nic")}) != 8
        or command[command.index("--guard-count") + 1] != "4"
    ):
        raise ValueError("Unexpected NUMA deployment geometry")
    guards = Guards(sock, budget, topology)
    try:
        for n in (0, 1):
            directory = sock.parent / "pools" / str(n)
            directory.mkdir()
            args = command.copy()
            args[args.index("--pool-dir") + 1] = str(directory)
            args[args.index("--socket-path") + 1] = f"{sock}.{n}"
            args[args.index("--guard-count") + 1] = "2"
            # Force private tmpfs paths under the run's TemporaryDirectory.
            # An available system hugetlbfs would bypass per-service paths.
            args.append("--disable-hugepages")
            proc = subprocess.Popen(
                ["numactl", f"--cpunodebind={n}", f"--membind={n}", *args],
                env={**env, "CUDA_VISIBLE_DEVICES": ""},
                start_new_session=True,
            )
            guards.processes.append(proc)
            if guards.poll() is not None:
                raise RuntimeError(f"NUMA Guard exited with {guards.returncode}")
        return guards
    except BaseException:
        stop(guards, terminate)
        raise


def ready(guard, sock):
    return guard.ready() if isinstance(guard, Guards) else sock.is_socket()


def stop(guard, terminate):
    if not isinstance(guard, Guards):
        terminate(guard)
        return
    # Reuse the launcher's TERM / process-group KILL / wait sequence for
    # each child. Both must finish within pairctl's 155 s teardown limit.
    with ThreadPoolExecutor(max_workers=2) as executor:
        tasks = [executor.submit(terminate, p) for p in guard.processes]
        for task in tasks:
            task.result()
