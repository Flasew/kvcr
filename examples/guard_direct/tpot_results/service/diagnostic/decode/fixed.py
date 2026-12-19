# SPDX-License-Identifier: Apache-2.0
"""Cost of sending and draining fixed wire traffic, without IPC or host sleeps."""

import csv
import gc
import sys
from collections import deque
from time import perf_counter_ns, thread_time_ns

import msgspec
import zmq

from check_poll_once import Poll

# isort: split
from gd35.protocol import Request


class Scripted:
    def __init__(self, responses):
        self.responses = responses
        self.tx = []
        self.rx = deque()

    def send(self, payload, flags):
        self.rx.append(self.responses[len(self.tx)])
        self.tx.append(payload)

    def recv(self, flags):
        if not self.rx:
            raise zmq.Again()
        return self.rx.popleft()


def measure(enabled, warm, count, wire, responses):
    q, sockets = Poll().make(enabled)
    for c in q.clients:
        c.socket = Scripted(responses)

    def steps(n):
        for i in range(n):
            submitted = q.request("poll")
            q.flush()
            out = q.drain()
            assert (
                len(out) == 1
                and out[0].id == submitted
                and not out[0].events
                and not out[0].error
            )

    steps(warm)
    gc.collect()
    gc.disable()
    try:
        t0 = thread_time_ns()
        wall = perf_counter_ns()
        steps(count)
        dt = (perf_counter_ns() - wall) / (count * 1000)
        cpu = (thread_time_ns() - t0) / (count * 1000)
    finally:
        gc.enable()
    assert not q.pending
    for c in q.clients:
        assert not (c._pending or c._outbox or c.socket.rx)
        assert c.socket.tx == wire
    return cpu, dt


def main():
    if not __debug__:
        raise SystemExit("Assertions required")
    warm = 200
    count = 3000
    wire = [msgspec.msgpack.encode(Request(i, "poll")) for i in range(warm + count)]
    responses = [
        msgspec.msgpack.encode({"id": i, "events": [], "stats": []})
        for i in range(warm + count)
    ]
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        ["round", "mode", "cold_pair_tok_s", "steps", "mean_cpu_us", "mean_wall_us"]
    )
    for block in range(16):
        for enabled in (0, 1) if block % 2 == 0 else (1, 0):
            cpu, dt = measure(enabled, warm, count, wire, responses)
            writer.writerow(
                [block, "shared" if enabled else "bounded", 57171, count, cpu, dt]
            )


if __name__ == "__main__":
    main()
