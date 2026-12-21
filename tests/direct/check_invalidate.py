# SPDX-License-Identifier: Apache-2.0
"""Invalidate selected shards across Guard promotion and handback over loopback."""

from contextlib import ExitStack

import msgspec
import zmq
from check_failover import (
    LOOPBACK,
    TIMEOUT,
    _hash,
    _key,
    _ports,
    _read,
    _Worker,
    _write,
    client,
    instance,
)
from check_router import _observe
from ft_helpers.fixtures import _wait_until

from kvcr import InstanceEndpoint
from kvcr.hints.results import HintStatus
from kvcr.types import CacheTier, QueryStatus

HIT = (QueryStatus.HIT, CacheTier.LOCAL_G2)
MISS = (QueryStatus.MISS, None)


def _invalidate(sock, cores, phase, keys):
    owners = {_hash(key) % len(cores) for key in keys}
    with ExitStack() as stack:
        receipts = {r: _observe(stack, core) for r, core in cores.items()}
        sock.send(
            msgspec.msgpack.encode(
                {
                    "protocol_version": "0.1",
                    "message_id": phase,
                    "actions": [
                        {
                            "action_id": "remove",
                            "action_type": "kv.invalidate",
                            "action_version": "1.0",
                            "payload": {"block_hashes": [_hash(key) for key in keys]},
                        }
                    ],
                }
            )
        )
        _wait_until(lambda: all(receipts[r] for r in owners), timeout=15)
        for rank, results in receipts.items():
            assert len(results) == int(rank in owners), (rank, results)
            for result in results:
                assert (
                    result.message_id == phase and result.status is HintStatus.COMPLETED
                )
                assert not result.failures, result


def test_invalidate():
    width, victim = 4, 1
    port = _ports(width + 1)
    ep = InstanceEndpoint(LOOPBACK, port, port + 1, width)
    with instance(ep) as svc, ExitStack() as stack:
        router = svc._router
        guard = svc._registry._guards[victim]
        child = _Worker(svc, ep, victim, mode="batch")
        stack.callback(child.close)
        child.wait_for("ready")
        live = {}
        for rank in range(width):
            if rank != victim:
                live[rank] = stack.enter_context(client(svc, ep, rank))
                _write(live[rank], _key(rank, 1))

        child.crash()  # SIGKILL after writing a third page, before publication.
        _wait_until(
            lambda: guard._serving and svc._health_status(TIMEOUT)[0] == 200,
            timeout=TIMEOUT,
        )
        removed, interrupted, keep = (_key(victim, i) for i in (1, 2, 3))
        keys = [removed, interrupted, keep]
        assert guard._core.query(keys) == [HIT, MISS, HIT]
        cores = {r: kv._core for r, (kv, _) in live.items()}
        cores[victim] = guard._core
        ctx = stack.enter_context(zmq.Context())
        sock = stack.enter_context(ctx.socket(zmq.PUSH))
        sock.linger, sock.sndtimeo, sock.immediate = 0, 5000, 1
        sock.connect(ep.uri)
        _invalidate(sock, cores, "promoted", [removed, _key(0, 1)])
        assert guard._core.query(keys) == [MISS, MISS, HIT]
        assert live[0][0].query([_key(0, 1)]) == [MISS]

        # The replacement must inherit only the surviving committed key.
        recovered = []
        replacement = stack.enter_context(
            client(svc, ep, victim, recovered_local_keys=recovered.extend)
        )
        assert recovered == [keep] and not guard._serving
        assert replacement[0].query(keys) == [MISS, MISS, HIT]
        _read(replacement, keep, "survivor")
        cores[victim] = replacement[0]._core
        _invalidate(sock, cores, "handback", [keep])
        assert replacement[0].query(keys) == [MISS, MISS, MISS]
        for rank in (2, 3):
            _read(live[rank], _key(rank, 1), "untouched")
        assert svc._router is router and not router.dropped
    print("INVALIDATE_PASS promoted+live=2 handback=1 untouched=2")


if __name__ == "__main__":
    test_invalidate()
