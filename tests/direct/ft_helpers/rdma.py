# SPDX-License-Identifier: Apache-2.0
"""Two-pod, two-phase native NIXL test. Start target first, then source.

Both roles use identical SOURCE_IP:PORT TARGET_IP:PORT arguments, localhost
for private sockets, and UCX_TLS/UCX_NET_DEVICES from the environment. Only
two development hosts with mutually reachable ports are needed. No vLLM.
"""

# ruff: noqa: E402  Set up the child and parent import paths first.
import argparse
import os
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import msgspec
import zmq

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("KVCR_FT_PAGE", str(1 << 20))
os.environ["PYTHONPATH"] = os.pathsep.join(
    [
        str(ROOT.parents[1] / "src"),
        str(ROOT.parents[1] / "examples"),
        str(ROOT),
        os.environ.get("PYTHONPATH", ""),
    ]
)
sys.path[:0] = [
    str(ROOT.parents[1] / "src"),
    str(ROOT.parents[1] / "examples"),
    str(ROOT),
]

from check_failover import (
    PAGE,
    _hash,
    _key,
    _read,
    _wait_until,
    _Worker,
    _write,
    client,
    instance,
)

from kvcr import InstanceEndpoint
from kvcr.types import CacheTier, QueryStatus


def send(src, dst, keys, tag):
    action = dict(
        action_id=tag,
        action_type="kv.prefetch",
        action_version="1.0",
        payload=dict(
            destination_control_endpoint=dst.uri,
            block_hashes=[_hash(key) for key in keys],
        ),
    )
    envelope = dict(protocol_version="0.1", message_id=tag, actions=[action])
    with zmq.Context() as ctx, ctx.socket(zmq.PUSH) as sock:
        sock.linger, sock.immediate, sock.sndtimeo = 2000, 1, 5000
        sock.connect(src.uri)
        sock.send(msgspec.msgpack.encode(envelope))


def receive(reader, key, label):
    hit = [(QueryStatus.HIT, CacheTier.LOCAL_G2)]
    _wait_until(lambda: reader[0].query((key,)) == hit, timeout=150)
    _read(reader, key, label)


def run(role, src, dst):
    rank_count = src.guard_count
    victim = rank_count - 1
    source = role == "source"
    local = src if source else dst
    ranks = range(rank_count)
    with instance(local) as service, ExitStack() as stack:
        clients = {}
        if source:
            child = _Worker(service, local, victim, "batch")
            stack.callback(child.close)
        for rank in ranks:
            if source and rank == victim:
                continue
            reader = stack.enter_context(client(service, local, rank))
            clients[rank] = reader
            if source:
                for generation in (1, 3):
                    _write(reader, _key(rank, generation))
        if source:
            child.wait_for("ready")
        print(
            f"RDMA_READY {role} endpoint={local.uri} tp={rank_count} page={PAGE} "
            f"tls={os.getenv('UCX_TLS')} devices={os.getenv('UCX_NET_DEVICES')}",
            flush=True,
        )
        for generation, phase in [(1, "live"), (3, "promoted")]:
            keys = [_key(r, generation) for r in ranks]
            ack = _key(0, generation + 4)
            if source:
                if phase == "promoted":
                    guard = service._registry._guards[victim]
                    child.crash()
                    _wait_until(lambda: guard._serving, timeout=60)
                    assert guard._core.query((keys[victim], _key(victim, 2))) == [
                        (QueryStatus.HIT, CacheTier.LOCAL_G2),
                        (QueryStatus.MISS, None),
                    ]
                    print(f"GUARD_PROMOTED rank={victim} unpublished=miss", flush=True)
                send(src, dst, keys, phase)
                receive(clients[0], ack, "ack-" + phase)
                print(f"PEER_ACK {phase} bytes={PAGE}", flush=True)
            else:
                for r, key in enumerate(keys):
                    receive(clients[r], key, phase + str(r))
                    for j in ranks:
                        if j != r:
                            assert clients[j][0].query((key,)) == [
                                (QueryStatus.MISS, None)
                            ]
                print(
                    f"VERIFIED {phase} shards={rank_count} bytes={rank_count * PAGE}",
                    flush=True,
                )
                # Signal byte verification over the same two published endpoints.
                _write(clients[0], ack)
                send(dst, src, [ack], "ack-" + phase)
        if not source:
            time.sleep(2)  # Keep the source of the last acknowledgment alive.
        assert service._router.dropped == 0, service._router.dropped
    print("TWO_HOST_PASS", role, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=["source", "target"])
    parser.add_argument("source")
    parser.add_argument("target")
    parser.add_argument("--tp", type=int, default=4)
    args = parser.parse_args()
    if not 2 <= args.tp <= 256 or args.tp & (args.tp - 1):
        parser.error("test keys require a power-of-two width of at least two")

    def endpoint(text):
        host, value = text.rsplit(":", 1)
        port = int(value)
        return InstanceEndpoint(host, port, port + 1, args.tp)

    run(args.role, endpoint(args.source), endpoint(args.target))
