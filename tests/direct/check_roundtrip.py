"""One local KVCR service with an independent Guard and client per TP rank.

Use the sharded client, lease protocol, scheduler and peer mesh with CPU
arrays. Simulate CUDA and NIXL. Guard control listeners bind to loopback only.
"""

import os
import tempfile
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from unittest.mock import patch

import check_transport_stub as st
import smoke
from guard_direct import nixl_peer, run
from guard_direct.worker import DirectIOActor

from kvcr.service import memmap


class FakePeerAgent:
    pages = {}
    tx = Counter()

    def __init__(self, rank):
        self.rank = rank

    def register_memory(self, items, mem_type):
        return self.rank

    def deregister_memory(self, reg):
        assert self.rank == reg

    def get_agent_metadata(self):
        return f"mla-peer-{self.rank}"

    def add_remote_agent(self, name):
        return name

    def remove_remote_agent(self, name):
        pass

    def prep_xfer_dlist(self, name, table, mem_type):
        assert mem_type == "VRAM" and table.shape == (1, 5)
        return int(name.rsplit("-", 1)[-1]) if name else self.rank

    def release_dlist_handle(self, h):
        pass

    def make_prepped_xfer(self, kind, src, local, dst, remote):
        assert kind == "WRITE" and src == self.rank and dst in self.pages and src != dst
        return src, local, dst, remote

    def transfer(self, h):
        src, local, dst, remote = h
        assert len(local) == len(remote)
        self.pages[dst][remote] = self.pages[src][local]
        self.tx[src, dst] += len(local)
        return "DONE"

    def check_xfer_state(self, h):
        return "DONE"

    def release_xfer_handle(self, h):
        pass


class Peer(nixl_peer.NixlFanout):
    def __init__(self, rank, layout):
        FakePeerAgent.pages[rank] = layout.caches.tensors[0].tensor.data
        super().__init__(rank, layout)

    def exchange(self, *args):
        # CPU stubs have no torch.cuda.device context.
        return self._exchange(*args)


def check_maps(tp):
    """Check every request independently, including wraps at odd TP sizes."""
    n = smoke.REQUEST_BLOCKS
    count = smoke.BURST_REQUESTS * n
    assert count == 6248 and smoke.BURST_REQUESTS == 4
    starts = []
    for r in range(tp):
        src, dst = smoke.page_maps(count, r, tp)
        starts.append((src[0], dst[0]))
        assert sorted(src) == list(range(1, count + 1))
        assert sorted(dst) == list(range(count + 1, count * 2 + 1))
        for q in range(smoke.BURST_REQUESTS):
            spans = list(smoke.page_spans(src, dst, q * n, n))
            assert [i for a, _ in spans for i in range(a.start, a.stop)] == src[
                q * n : (q + 1) * n
            ]
            assert [i for _, b in spans for i in range(b.start, b.stop)] == dst[
                q * n : (q + 1) * n
            ]
    assert all(len(set(column)) == tp for column in zip(*starts))


def test_roundtrip():
    memmap.hugetlb_enabled = False
    memmap._hugetlbfs_mounts = lambda: []
    tp = run.tp_size()
    ranks = range(tp)
    check_maps(tp)
    clients = []
    real = DirectIOActor._create_client

    def created(actor):
        clients.append(actor.config.parallel.rank)
        value = real(actor)
        if instance:
            assert actor.control.endpoint == instance.uri
            assert actor.control.control_bind_address() == instance.private_address(
                actor.config.parallel.rank
            )
        return value

    with tempfile.TemporaryDirectory(prefix="gds-") as directory:
        root = Path(directory)
        sock = root / "guard.sock"
        size = sum(smoke.block_sizes())
        assert size == 3503040
        # Enough for the two unique pages per rank plus alignment slack.
        budget = 16 << 20
        pools = st._parse_pool_sizes_gb(run.pool_sizes([size], budget))
        digest = "2" * 64
        os.environ.update(
            st.DIRECT_TRANSPORT,
            DIRECT_RUN_DIR=directory,
            KVCR_DIRECT_META_DIR=directory,
            DIRECT_SMOKE="1",
        )
        config = run.config_for(sock, digest, budget)
        extra = config["kv_connector_extra_config"]
        assert extra["control_advertise_host"] == "127.0.0.1"
        instance = None
        if "DIRECT_INSTANCE_HOST" in os.environ:
            from kvcr import InstanceEndpoint

            assert len(extra["control_ports"]) == 1
            extra["control_ports"] = [st.free_port()]
            instance = InstanceEndpoint(
                "127.0.0.1", extra["control_ports"][0], extra["direct_private_base"], tp
            )
        else:
            assert len(extra["control_ports"]) == tp
            extra["control_ports"] = [st.free_port() for _ in ranks]
        # Force one row per stripe, including empty-owner rows in the subloads.
        extra["direct_keys_per_operation"] = 1
        assert extra["direct_skip_ready"], "Expected duplicate filtering"
        service = st._KVCRService(
            sock, directory, tp, pools, digest, journal_bytes=2**20, instance=instance
        )
        th = threading.Thread(target=service.serve_forever, daemon=True)
        th.start()
        barrier = threading.Barrier(tp, timeout=35)
        try:
            (root / "guard-ready").touch()
            with (
                patch.object(
                    st.Row, "zero_", lambda self: self.data.fill(0), create=True
                ),
                patch.object(
                    nixl_peer, "_create_agent", lambda r, sgl: FakePeerAgent(r)
                ),
                patch.object(nixl_peer, "NixlFanout", Peer),
                patch.object(DirectIOActor, "_create_client", created),
                ThreadPoolExecutor(max_workers=tp) as pool,
            ):
                jobs = [pool.submit(smoke.exercise, i, barrier, config) for i in ranks]
                try:
                    for f in as_completed(jobs, timeout=75):
                        f.result()
                finally:
                    barrier.abort()
        finally:
            service.shutdown()
            th.join(5)
            service.close()
        assert sorted(clients) == list(ranks), clients
        # Each owner sees two stores and three reads. Repeating a store,
        # skipping an empty owner or missing a row adds no transfer bytes.
        puts, gets = st.LocalAgent.deposits, st.LocalAgent.loads
        assert len(puts) == tp and set(puts) == set(gets)
        assert set(puts.values()) == {2 * size}, puts
        assert set(gets.values()) == {3 * size}, gets
        peers = {(i, j): 3 for i in ranks for j in ranks if i != j}
        assert FakePeerAgent.tx == peers, FakePeerAgent.tx
        print(
            "SHARDED_PASS",
            f"tp={tp} clients={len(clients)}",
            f"stored={sum(puts.values())} loaded={sum(gets.values())}",
            f"peer_bytes={sum(FakePeerAgent.tx.values()) * size}",
        )


if __name__ == "__main__":
    test_roundtrip()
