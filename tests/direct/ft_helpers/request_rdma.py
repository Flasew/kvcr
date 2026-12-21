# SPDX-License-Identifier: Apache-2.0
"""Two-host Direct kv.fetch through live and promoted source owners.

Run source and target with the same SOURCE_IP:PORT TARGET_IP:PORT --tp 4.
Set UCX_TLS, UCX_NET_DEVICES and VLLM_SOURCE_ROOT (vLLM 0.35 checkout).
Each instance publishes one Guard endpoint. A test-only TCP barrier on
SOURCE_PORT + TP + 1 carries one byte per phase in each direction.
The test exercises native NIXL between host buffers. GPU memory and intra-TP
fanout use the CPU harness. No router hint or prefetch is issued.
"""

import argparse
import os
import socket
import sys
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT.parent)]

from check_failover import _payload  # noqa: E402
from ft_helpers import rdma  # noqa: E402


def _exchange(sock, marker, *, send):
    if send:
        sock.sendall(marker)
    elif sock.recv(1) != marker:
        raise RuntimeError(f"Unexpected peer state during {marker!r}")


def _source(stack, service, endpoint, sync):
    width = endpoint.guard_count
    victim = width - 1
    listener = stack.enter_context(socket.create_server(sync))
    listener.settimeout(120)
    child = rdma._Worker(service, endpoint, victim, "batch")
    stack.callback(child.close)
    primaries = []
    for rank in range(victim):
        primary = stack.enter_context(rdma.client(service, endpoint, rank))
        primaries.append(primary)
        for generation in (1, 3):
            rdma._write(primary, rdma._key(rank, generation))
    child.wait_for("ready")
    print("REQUEST_SOURCE_READY", endpoint.uri, flush=True)
    peer = stack.enter_context(listener.accept()[0])
    peer.settimeout(120)
    _exchange(peer, b"L", send=True)
    _exchange(peer, b"L", send=False)
    # Fetch leaves the published source blocks intact. Crash the last owner
    # after its next write, before that write enters the recovery journal.
    hit = (rdma.QueryStatus.HIT, rdma.CacheTier.LOCAL_G2)
    for rank, (native, _) in enumerate(primaries):
        assert native.query([rdma._key(rank, 1)]) == [hit]
    guard = service._registry._guards[victim]
    child.crash()
    rdma._wait_until(lambda: guard._serving, timeout=60)
    keys = [rdma._key(victim, generation) for generation in (1, 2, 3)]
    assert guard._core.query(keys) == [hit, (rdma.QueryStatus.MISS, None), hit]
    print(f"REQUEST_PROMOTED rank={victim} unpublished=miss", flush=True)
    _exchange(peer, b"P", send=True)
    _exchange(peer, b"P", send=False)


def _fetch(src, manager, workers, buffers, phase, generation):
    from check_request_fetch import _begin, _finish, _lookup, _transfer
    from vllm.v1.kv_offload.base import LookupResult as L
    from vllm.v1.metrics.cache_hit_source import CacheHitSource

    width = src.guard_count
    keys = [rdma._key(rank, generation) for rank in reversed(range(width))]
    plain = _begin(manager, phase + "-plain", keys)
    assert _lookup(manager, plain, keys) == [L.MISS] * width
    _finish(manager, plain)
    for pages in buffers:
        pages.fill(0)

    # Check the interrupted write through the same request and endpoint.
    probe = keys if phase == "live" else keys + [rdma._key(width - 1, 2)]
    ctx = _begin(manager, phase, probe, src.uri, no_retain=True)
    statuses = _lookup(manager, ctx, probe)
    assert statuses == [L.HIT] * width + [L.MISS] * (len(probe) - width), statuses
    assert all(manager.get_load_source(k, ctx) == CacheHitSource.P2P for k in keys)
    assert not any(buf.any() for buf in buffers)
    results = _transfer(workers, manager.prepare_load(keys, ctx), generation)
    assert all(r.success and r.transfer_size == rdma.PAGE for r in results), results
    expected = b"".join(map(_payload, keys))
    assert all(pages.tobytes() == expected for pages in buffers)
    manager.complete_load(keys, ctx)
    _finish(manager, ctx)
    print(
        f"REQUEST_FETCH_VERIFIED {phase} p2p={width} miss={len(probe) - width} "
        f"bytes={len(expected)} replicas={len(buffers)}",
        flush=True,
    )


def _target(stack, service, src, dst, sync):
    # guard_direct.placement reads DIRECT_INSTANCE_HOST once at import time.
    from check_request_fetch import _harness

    manager, workers, buffers = _harness(stack, service, dst)
    print("REQUEST_TARGET_READY", dst.uri, flush=True)
    deadline = time.monotonic() + 120
    while True:
        try:
            peer = stack.enter_context(socket.create_connection(sync, timeout=2))
            break
        except (ConnectionRefusedError, TimeoutError):
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.2)
    peer.settimeout(120)
    for marker, phase, generation in ((b"L", "live", 1), (b"P", "promoted", 3)):
        _exchange(peer, marker, send=False)
        _fetch(src, manager, workers, buffers, phase, generation)
        _exchange(peer, marker, send=True)


def run(role, src, dst):
    local = src if role == "source" else dst
    sync = (src.host, src.port + src.guard_count + 1)
    with ExitStack() as stack:
        root = stack.enter_context(tempfile.TemporaryDirectory(prefix="kvreq-"))
        os.environ.update(
            DIRECT_INSTANCE_HOST=local.host,
            DIRECT_MLA_SINGLE="1",
            DIRECT_MLA_FANOUT="nccl",
            DIRECT_TP_SIZE=str(local.guard_count),
            KVCR_DIRECT_META_DIR=root,
            VLLM_KV_CACHE_LAYOUT="BLHNC",
            DIRECT_MLA_PREFETCH="0",
            DIRECT_ASYNC_NIXL="0",
        )
        print(
            f"REQUEST_FETCH {role} endpoint={local.uri} tp={local.guard_count} "
            f"page={rdma.PAGE} tls={os.getenv('UCX_TLS')} "
            f"devices={os.getenv('UCX_NET_DEVICES')}",
            flush=True,
        )
        service = stack.enter_context(rdma.instance(local))
        if role == "source":
            _source(stack, service, src, sync)
        else:
            _target(stack, service, src, dst, sync)
        assert service._router.dropped == 0, service._router.dropped
    print("TWO_HOST_REQUEST_FETCH_PASS", role, flush=True)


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
        return rdma.InstanceEndpoint(host, port, port + 1, args.tp)

    run(args.role, endpoint(args.source), endpoint(args.target))
