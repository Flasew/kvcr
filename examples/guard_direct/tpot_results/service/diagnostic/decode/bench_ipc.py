# SPDX-License-Identifier: Apache-2.0
"""Measure real scheduler-only Guard poll loops with four local toy responders.

Run under the GLM CPU test environment with the parent directory's guard_direct,
the guard repo and pinned vLLM in PYTHONPATH. No network calls or actual GPU work.
The actor process has an isolated local IPC ROUTER per rank. The responder
acknowledges polls with empty events and stats. The fixtures supplement real
clock records and cannot measure GPU overlap.
"""

import argparse
import csv
import gc
import multiprocessing as mp
import os
import statistics as st
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import check_transport_stub  # noqa: F401

# isort: split
import msgspec
import zmq
from gd35.hint_scope import HintScope
from gd35.manager import DirectGuardManager, _RequestState

N = 4
COLD = 57171
RANKS = range(N)


def server(endpoints, ready):
    context = zmq.Context()
    poller = zmq.Poller()
    sockets = []
    for address in endpoints:
        assert address.startswith("ipc://./")
        s = context.socket(zmq.ROUTER)
        s.bind(address)
        sockets.append(s)
        poller.register(s, zmq.POLLIN)
    ready.set()
    while True:
        current = poller.poll(2000)
        for s, _ in current:
            who, payload = s.recv_multipart()
            message = msgspec.msgpack.decode(payload)
            assert message["kind"] == "poll"
            reply = msgspec.msgpack.encode(
                {"id": message["id"], "events": [], "stats": []}
            )
            s.send_multipart([who, reply])


def manager(d, endpoints, width, bounded, flavor):
    cfg = NS(
        extra_config={
            "direct_mla_single": True,
            "d35_family": "glm53",
            "enable_telemetry": True,
            "metadata_inventory_gate": True,
            "guard_pool_bytes": 8 * 1024**3,
            "opportunistic_query": False,
            "cpu_bytes_to_use": 0,
            "router_hint_block_size": 64,
            "direct_skip_ready": True,
            "d35_group_id": 0,
            "direct_mla_owner": "last-hash-byte-mod4-v1",
        },
        enable_kv_cache_events=True,
        worker_kv_bytes_per_block=3452528,
        parallel=NS(world_size=4, tp_size=4, data_parallel_index=0),
        groups=[NS(group_id=0, tokens_per_block=64)],
        engine_id="quiet-" + str(bounded),
        cache=NS(blocks_per_chunk=1, tokens_per_hash=64),
    )
    with (
        patch.dict(
            os.environ,
            D35_BOUNDED_DRAIN=str(bounded),
            D35_SHARED_POLL=str(int(flavor == "shared")),
            D35_RECEIPTS=d,
            D35_FAMILY="glm53",
            D35_ROLE="agg",
            D35_N196="prefetch",
            D35_SKIP_STORES="1",
            D35_LOW_OWNER="1",
            DIRECT_MLA_SINGLE="1",
            D35_PROBE="1",
        ),
        patch("gd35.early_local.version", return_value="0.35.0"),
        patch("gd35.sender.Sender", return_value=None),
        patch("gd35.protocol.metadata_endpoint", lambda cfg, rank: endpoints[rank]),
    ):
        m = DirectGuardManager(cfg)
    for i in range(width):
        s = _RequestState()
        if i % 4 == 0:
            scope = HintScope(
                cfg,
                {
                    "actions": [
                        {
                            "action_type": "kv.fetch",
                            "payload": {
                                "source_control_endpoint": "local",
                                "block_hashes": list(range(256)),
                            },
                        }
                    ]
                },
                0,
                65536,
            )
            s.hint = scope.flush()[0]
            s.hint_scope = scope
        m._requests[str(i)] = s
    assert (
        m._client._shared_poll == (flavor == "shared") and m._client._fast_sent is None
    )
    return m


def run(m, flavor, n, sleep):
    q = m._client

    def iteration(count):
        data = []
        for _ in range(count):
            if sleep:
                time.sleep(sleep / 1000)
            before = time.thread_time_ns()
            wall = time.perf_counter_ns()
            m.on_schedule_end(None)
            data.append(
                (
                    (time.thread_time_ns() - before) / 1000,
                    (time.perf_counter_ns() - wall) / 1000,
                )
            )
        return data

    iteration(10)
    start = q.clients[0]._next_id
    data = iteration(n)
    end = q.clients[0]._next_id
    assert (
        len({c._next_id for c in q.clients}) == 1
        and not m._queries
        and not m._controls
        and len(q.pending) <= 1
    )
    return end - start, data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--width", type=int, default=6)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--ms", type=float, default=10.0)
    parser.add_argument("--rounds", type=int, default=2)
    opts = parser.parse_args()
    opts.variants = ["bounded", "shared"]
    assert __debug__

    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(
        [
            "round",
            "mode",
            "cold_pair_tok_s",
            "width",
            "interval_ms",
            "steps",
            "polls",
            "median_cpu_us",
            "mean_cpu_us",
            "p90_cpu_us",
            "median_wall_us",
            "mean_wall_us",
        ]
    )
    with tempfile.TemporaryDirectory(dir=".") as root:
        endpoints = [f"ipc://./{Path(root).name}/{i}.sock" for i in RANKS]
        context = mp.get_context("spawn")
        ready = context.Event()
        p = context.Process(target=server, args=(endpoints, ready), daemon=True)
        p.start()
        try:
            assert ready.wait(10)
            for idx in range(opts.rounds):
                names = opts.variants[::-1] if idx % 2 else opts.variants
                for name in names:
                    with tempfile.TemporaryDirectory(dir=root) as d:
                        m = manager(d, endpoints, opts.width, 1, name)
                        try:
                            gc.collect()
                            gc.disable()
                            polls, data = run(m, name, opts.iterations, opts.ms)
                        finally:
                            m.shutdown()
                            gc.enable()
                    cpu, wall = zip(*data)
                    vals = [
                        st.median(cpu),
                        st.mean(cpu),
                        st.quantiles(cpu, n=10)[8],
                        st.median(wall),
                        st.mean(wall),
                    ]
                    out.writerow(
                        [
                            idx,
                            name,
                            COLD,
                            opts.width,
                            opts.ms,
                            opts.iterations,
                            polls,
                            *(round(v, 3) for v in vals),
                        ]
                    )
                    assert p.is_alive()
        finally:
            p.terminate()
            p.join()


if __name__ == "__main__":
    main()
