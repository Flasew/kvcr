# SPDX-License-Identifier: Apache-2.0
"""Kill one primary at the journal boundary. Use real NIXL over loopback.

Requires Linux pidfds and the native NIXL UCX backend. The source and peer
use private temporary pools. The only process killed is this test's worker.
"""

import ctypes
import os
import queue
import signal
import socket
import subprocess
import sys
import tempfile
import threading
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ft_helpers.fixtures import _router_hint, _wait_until, free_port

from kvcr import KVCR, InstanceEndpoint, KVCRBindings, KVCRClient, ShardChannel
from kvcr.config import (
    KVCRBackendConfigs,
    KVCRConfig,
    KVCRGuardConfig,
    RemoteFWDramOptions,
)
from kvcr.runtime.control_channels import KVCRServiceError
from kvcr.runtime.core import _KVCRCore
from kvcr.service import memmap
from kvcr.service.recovery_journal import _RECOVERY_DECODER, RecoveryJournal
from kvcr.service.server import _KVCRService
from kvcr.types import (
    BlockKey,
    CacheTier,
    MemoryRef,
    OpEntryStatus,
    QueryStatus,
    RegionDescriptor,
)

PAGE = int(os.environ.get("KVCR_FT_PAGE", os.sysconf("SC_PAGE_SIZE")))
DIGEST = "2" * 64
LOOPBACK = "127.0.0.1"
TIMEOUT = 60
LAYOUT = [("p0", PAGE)]
OS_PAGE = os.sysconf("SC_PAGE_SIZE")
POOL_BYTES = ((PAGE * 8 + OS_PAGE - 1) // OS_PAGE) * OS_PAGE


def _ports(count):
    for _ in range(50):
        base = free_port(count)
        try:
            with ExitStack() as stack:
                for p in range(base, base + count):
                    stack.enter_context(socket.create_server((LOOPBACK, p)))
                return base
        except OSError:
            continue
    raise RuntimeError("no loopback port range available")


@contextmanager
def instance(endpoint):
    with ExitStack() as stack:
        stack.enter_context(patch.object(memmap, "hugetlb_enabled", False))
        stack.enter_context(patch.object(memmap, "_hugetlbfs_mounts", lambda: []))
        root = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="kvft-")))
        service = _KVCRService(
            root / "guard.sock",
            root,
            endpoint.guard_count,
            (POOL_BYTES,),
            DIGEST,
            journal_bytes=1 << 20,
            startup_timeout_seconds=TIMEOUT,
            instance=endpoint,
        )
        thread = threading.Thread(target=service.serve_forever, daemon=True)
        thread.start()
        stack.callback(service.close)
        stack.callback(thread.join, TIMEOUT)
        stack.callback(service.shutdown)
        yield service


@contextmanager
def services(width):
    with ExitStack() as stack:
        base = _ports(2 * (width + 1))
        replicas = []
        for index in range(2):
            port = base + index * (width + 1)
            endpoint = InstanceEndpoint(LOOPBACK, port, port + 1, width)
            replicas.append((stack.enter_context(instance(endpoint)), endpoint))
        yield tuple(replicas)


def _hash(key):
    return int.from_bytes(key[-12:-4], "big")


@contextmanager
def client(service, endpoint, rank, *, recovered_local_keys=None):
    name = f"ft-{endpoint.host}-{endpoint.port}-{rank}-{os.getpid()}"
    buf = ctypes.create_string_buffer(PAGE)
    kvcr = KVCR(
        KVCRConfig(
            nixl_agent_name=name,
            pool_layouts=LAYOUT,
            nixl_listen_port=0,
            startup_timeout_seconds=TIMEOUT,
            operation_timeout_ms=10000,
            abandon_timeout_ms=20000,
        ),
        KVCRBindings(
            key_adapter=SimpleNamespace(encode_to_router=_hash),
            framework_control=ShardChannel(endpoint, rank),
            recovered_local_keys=recovered_local_keys,
        ),
        KVCRBackendConfigs(
            framework_regions=[
                RegionDescriptor(addr=ctypes.addressof(buf), size=PAGE, label="p0")
            ],
            remote_fw_dram=RemoteFWDramOptions(eager_ctrl_connect=False),
        ),
        KVCRGuardConfig(str(service.socket_path), rank, DIGEST),
    )
    try:
        yield kvcr, buf
    finally:
        kvcr.close()


def _key(rank, generation):
    return BlockKey((rank + generation * 1024).to_bytes(32, "big") + bytes(4))


def _payload(key):
    return bytes([0xA0 + _hash(key) % 32, _hash(key) // 1024]) * (PAGE // 2)


def _refs(kvcr, key):
    ref = MemoryRef(
        element_index=0, label="p0", end_point_name=kvcr.config.nixl_agent_name
    )
    return {key: [ref]}


def _result(kvcr, op, key):
    completed = {}

    def poll():
        completed.update(kvcr.poll_completed())
        return op in completed

    _wait_until(poll, timeout=TIMEOUT)
    return completed[op][key]


def _write(primary, key):
    kvcr, buf = primary
    buf.raw = _payload(key)
    op = kvcr.deposit(_refs(kvcr, key), expected_layout=["p0"])
    assert _result(kvcr, op, key).success


def _read(peer, key, phase, source=None, missing=False):
    kvcr, buf = peer
    buf.raw = bytes(PAGE)
    if source is not None:
        assert kvcr.query((key,)) == [(QueryStatus.MISS, None)]
        kvcr.submit_hint(_router_hint(source, (_hash(key),), phase), phase)
    op = kvcr.deliver(_refs(kvcr, key), request_id=phase)
    result = _result(kvcr, op, key)
    if missing:
        assert (
            result.status is OpEntryStatus.UNAVAILABLE
            and result.reason == "not_resident"
        ), result
    else:
        assert result.success, (phase, result)
    assert buf.raw == (bytes(PAGE) if missing else _payload(key)), phase


def _worker(sock, host, port, private, width, rank, mode):
    port, width, rank = int(port), int(width), int(rank)
    endpoint = InstanceEndpoint(host, port, int(private), width)
    service = SimpleNamespace(socket_path=sock)
    good, partial = _key(rank, 1), _key(rank, 2)
    expected = [[good]] if mode == "replacement" else []
    recovered = []
    start = _KVCRCore.start

    def check_before_start(core):
        # A replacement must seed the Direct scheduler before serving requests.
        assert recovered == expected, (mode, recovered)
        return start(core)

    with (
        patch.object(_KVCRCore, "start", check_before_start),
        client(
            service, endpoint, rank, recovered_local_keys=recovered.append
        ) as primary,
    ):
        if mode in ("initial", "batch"):
            _write(primary, good)
            if mode == "batch":
                _write(primary, _key(rank, 3))
        else:
            _read(primary, good, "recovered")
            assert primary[0].query((partial,)) == [(QueryStatus.MISS, None)]
            _write(primary, _key(rank, 3))
        # Ordinary writes do not replay inventory. The interrupted deposit was
        # physically present in the pool but must never appear in this batch.
        assert recovered == expected, (mode, recovered)
        print("FT ready", flush=True)
        command = sys.stdin.readline().strip()
        assert recovered == expected, (mode, recovered)
        if command == "interrupt":
            original = RecoveryJournal.publish

            def block_publish(journal, record_type, key, payload):
                if key == partial and (slots := _RECOVERY_DECODER.decode(payload).g2):
                    ((label, slot),) = slots
                    assert label == "p0" and 0 <= slot < 8
                    addr = journal._pool.data_address + slot * PAGE
                    assert ctypes.string_at(addr, PAGE) == _payload(partial)
                    # The pool has been written. Do not publish the recovery record.
                    print("FT before-publish", flush=True)
                    threading.Event().wait(TIMEOUT)
                    raise AssertionError("test did not kill the child in time")
                return original(journal, record_type, key, payload)

            with patch.object(RecoveryJournal, "publish", block_publish):
                _write(primary, partial)
            raise AssertionError("journal barrier was skipped")


class _Worker:
    def __init__(self, service, endpoint, rank, mode="initial"):
        self.expected_exit = 0
        self.proc = subprocess.Popen(
            [
                sys.executable,
                "-B",
                "-u",
                __file__,
                "worker",
                str(service.socket_path),
                endpoint.host,
                str(endpoint.port),
                str(endpoint.private_base),
                str(endpoint.guard_count),
                str(rank),
                mode,
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        self.markers = queue.Queue()
        threading.Thread(target=self._output, daemon=True).start()

    def _output(self):
        for line in self.proc.stdout:
            if line.startswith("FT "):
                self.markers.put(line.strip())
            else:
                print(line, end="", file=sys.stderr)
        self.markers.put("EOF")

    def wait_for(self, marker):
        result = self.markers.get(timeout=TIMEOUT)
        assert result == "FT " + marker, (marker, result, self.proc.poll())

    def crash(self):
        self.proc.stdin.write("interrupt\n")
        self.proc.stdin.flush()
        self.wait_for("before-publish")
        self.proc.kill()
        self.expected_exit = -signal.SIGKILL
        assert self.proc.wait(timeout=TIMEOUT) == self.expected_exit

    def close(self):
        self.proc.stdin.close()
        try:
            exit_code = self.proc.wait(timeout=10)
            if sys.exc_info()[0] is None:
                assert exit_code == self.expected_exit, (self.proc.pid, exit_code)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(timeout=TIMEOUT)
            raise
        finally:
            self.proc.stdout.close()


def _refuse_duplicate(service, rank, expected="held by another worker"):
    address = service._registry._guards[rank]._pool_lease.bind_address
    try:
        hold = KVCRClient(service.socket_path).claim(rank, LAYOUT, DIGEST, address)
    except KVCRServiceError as exc:
        assert expected in str(exc), str(exc)
    else:
        hold.release(activated=False)
        raise AssertionError("Guard accepted a second live holder")


@contextmanager
def _pause_promotion(guard, worker):
    # Hold only this Guard after pidfd death confirmation. Contention on any
    # service-wide lock here would prevent a healthy sibling from serving.
    entered = threading.Event()
    proceed = threading.Event()
    promote = guard._promote

    def pause():
        entered.set()
        if not proceed.wait(TIMEOUT):
            raise TimeoutError("unreleased test barrier")
        promote()

    with patch.object(guard, "_promote", pause):
        try:
            worker.crash()
            assert entered.wait(TIMEOUT)
            yield
        finally:
            proceed.set()


def test_failover():
    width = 2
    victim, sibling = width - 1, 0
    good, partial = _key(victim, 1), _key(victim, 2)
    with services(width) as ((svc, endpoint), target), ExitStack() as stack:

        def spawn(rank, mode="initial"):
            child = _Worker(svc, endpoint, rank, mode)
            stack.callback(child.close)
            return child

        first, other = spawn(victim), spawn(sibling)
        peer = stack.enter_context(client(*target, victim))
        peer_other = stack.enter_context(client(*target, sibling))
        first.wait_for("ready")
        other.wait_for("ready")
        source = endpoint.uri
        assert target[1].uri != source
        public_router = svc._router
        guard = svc._registry._guards[victim]
        neighbor = svc._registry._guards[sibling]
        lease = guard._pool_lease.current
        other_lease = neighbor._pool_lease.current
        assert guard._pool_lease.bind_address == endpoint.private_address(victim)
        assert neighbor._pool_lease.bind_address == endpoint.private_address(sibling)
        listener = guard._pool_lease.listener
        _refuse_duplicate(svc, victim)
        _read(peer, good, "before", source)
        print("FT primary read, duplicate refused", flush=True)
        with _pause_promotion(guard, first):
            assert svc._health_status(TIMEOUT) == (503, "guard promoting")
            assert svc._health_status(TIMEOUT, ready=False)[0] == 200
            _refuse_duplicate(svc, victim, expected="is busy")
            _read(peer_other, _key(sibling, 1), "while-promoting", source)
            assert neighbor._pool_lease.current is other_lease and not neighbor._serving
        _wait_until(
            lambda: guard._serving and svc._health_status(TIMEOUT)[0] == 200,
            timeout=TIMEOUT,
        )
        assert guard._pool_lease.current is None
        assert lease.incarnation in guard.dead_incarnations
        assert guard._core.query((good, partial)) == [
            (QueryStatus.HIT, CacheTier.LOCAL_G2),
            (QueryStatus.MISS, None),
        ]
        _read(peer, good, "promoted", source)
        _read(peer, partial, "unpublished", source, missing=True)
        _read(peer_other, _key(sibling, 1), "sibling", source)
        assert neighbor._pool_lease.current is other_lease and not neighbor._serving
        print("FT promoted, committed read, unpublished miss, sibling live", flush=True)
        replacement = spawn(victim, "replacement")
        replacement.wait_for("ready")
        new_lease = guard._pool_lease.current
        assert not guard._serving and new_lease is not None and new_lease is not lease
        assert new_lease.incarnation != lease.incarnation
        guard.release(lease)  # delayed notification must not revoke the new owner
        assert guard._pool_lease.current is new_lease
        _refuse_duplicate(svc, victim)
        _read(peer, good, "handback", source)
        _read(peer, _key(victim, 3), "new-write", source)
        assert other.proc.poll() is None and neighbor._pool_lease.current is other_lease
        assert guard._pool_lease.listener is listener
        assert svc._router is public_router and not public_router.dropped
        assert not target[0]._router.dropped
        print(
            "FT_PASS replacement received only committed inventory before startup,"
            " stale release ignored, new write read",
            flush=True,
        )


if __name__ == "__main__":
    if sys.argv[1:2] == ["worker"]:
        _worker(*sys.argv[2:])
    else:
        test_failover()
