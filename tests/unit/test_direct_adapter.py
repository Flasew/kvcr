# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU checks for request-scoped hints on one sharded Guard endpoint."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import pytest

from kvcr import shard_for_hash
from kvcr.service.server import _parse_pool_sizes_gb

with patch.object(
    sys, "path", [str(Path(__file__).resolve().parents[2] / "examples"), *sys.path]
):
    from guard_direct import placement, run
    from guard_direct.metadata import RankQuorum, Response


@pytest.mark.parametrize("width", [1, 2, 3, 4, 8, 255, 256])
def test_owner_matches_native_sharding(monkeypatch, width):
    monkeypatch.setattr(placement, "INSTANCE_MODE", True)
    for raw in [b"\xff", bytes(range(8)), bytes(range(32)), b"\xff" * 32]:
        expected = shard_for_hash(int.from_bytes(raw[-8:], "big"), width)
        for group in (0, 1, 513):
            assert placement.owner(raw + group.to_bytes(4, "big"), width) == expected


def test_launcher_uses_one_host_budget_and_one_public_port(monkeypatch):
    monkeypatch.setenv("DIRECT_INSTANCE_HOST", "127.0.0.1")
    monkeypatch.setenv("DIRECT_INSTANCE_PORT", "17771")
    monkeypatch.setenv("DIRECT_PRIVATE_BASE", "27771")
    monkeypatch.setenv("DIRECT_MLA_SINGLE", "1")
    monkeypatch.setenv("DIRECT_TP_SIZE", "3")
    monkeypatch.setenv("DIRECT_POOL_GIB", "240")
    monkeypatch.delenv("DIRECT_POOL_GIB_PER_RANK", raising=False)
    assert run.pool_budget() == 80 * run.GIB
    config = run.config_for("guard.sock", "digest", run.pool_budget())
    extra = config["kv_connector_extra_config"]
    assert config["kv_connector_module_path"] == "guard_direct.connector"
    assert extra["spec_module_path"] == "guard_direct.spec"
    assert extra["control_ports"] == [17771]
    assert extra["guard_pool_bytes"] == 80 * run.GIB
    monkeypatch.setenv("DIRECT_INSTANCE_PORT", "27773")
    with pytest.raises(ValueError, match="overlapping"):
        run.endpoint()


class HintQuorumTests(unittest.TestCase):
    def setUp(self):
        mode = patch.object(placement, "INSTANCE_MODE", True)
        mode.start()
        self.addCleanup(mode.stop)
        self.clients = [Mock() for _ in range(4)]
        for client in self.clients:
            client.request.side_effect = iter(range(8))
            client.drain.return_value = []
        config = SimpleNamespace(
            extra_config=dict(direct_mla_single=True, direct_private_base=5000),
            parallel=SimpleNamespace(world_size=4),
            groups=[SimpleNamespace(group_id=0)],
        )
        with patch("guard_direct.metadata.MetadataClient", side_effect=self.clients):
            self.q = RankQuorum(config, max_pending=8)
        self.addCleanup(self.q.close)
        self.keys = [n.to_bytes(8, "big") + bytes(4) for n in (2, 0, 6, 3)]
        self.hint = {
            "protocol_version": "0.1",
            "message_id": "m",
            "actions": [
                dict(
                    action_id="a",
                    action_type="kv.fetch",
                    action_version="1.0",
                    payload=dict(
                        source_control_endpoint="tcp://source:1",
                        block_hashes=[2, 0, 6, 3],
                    ),
                )
            ],
        }

    def test_broadcast_and_owner_reassembly(self):
        self.q.request("hint", "r", hint=self.hint)
        self.q.request("query", "r", self.keys)
        self.q.request("finish", "r")
        statuses = [
            ["FETCHABLE", "REMOTE_G2"],
            ["HIT", "LOCAL_G2"],
            ["MISS", None],
            ["FETCHING", "REMOTE_G2"],
        ]
        proof = dict(
            status="FETCHABLE", source_progress_epoch=3, valid_until_monotonic=1.5
        )
        timeout = dict(
            status="MISS", source_incarnation=None, valid_until_monotonic=1.25
        )
        # A prior probe may finish between the READY read and the proof read.
        observations = [proof, proof, timeout, proof]
        for rank, idx in enumerate(([1], [], [0, 2], [3])):
            client = self.clients[rank]
            part = [self.keys[i] for i in idx]
            self.assertEqual(
                client.request.call_args_list,
                [
                    call("hint", "r", hint=self.hint),
                    call("query", "r", part) if part else call("poll"),
                    call("finish", "r", ()),
                ],
            )
            response = Response(
                id=1,
                statuses=[statuses[i] for i in idx],
                observations=[observations[i] for i in idx],
            )
            replies = [Response(id=0), response, Response(id=2)]
            # Even the empty owner must acknowledge the hint.
            client.drain.side_effect = [[], replies] if rank == 1 else [replies, []]
        self.assertEqual(self.q.drain(), [])
        hint, result, finish = self.q.drain()
        self.assertEqual((hint.id, result.id, finish.id), (0, 1, 2))
        self.assertEqual(result.statuses, statuses)
        self.assertEqual(result.observations, [proof, None, timeout, None])

    def test_unconfirmed_fetch_is_retried(self):
        replies = [Response(id=0) for _ in self.clients]
        replies[0].statuses = [["FETCHABLE", "REMOTE_G2"]]
        for observations in ([], [None], [dict(status="MISS")]):
            replies[0].observations = observations
            merged = self.q._merge(replies, bytes([0]), hinted=True)
            self.assertEqual(merged.statuses, [["FETCHING", "REMOTE_G2"]])
            self.assertEqual(merged.observations, [None])
        replies[0].observations = [None, None]
        with self.assertRaisesRegex(ValueError, "observations"):
            self.q._merge(replies, bytes([0]), hinted=True)
        replies[0].observations = []
        replies[0].statuses = [["HIT", "REMOTE_G2"]]
        with self.assertRaisesRegex(ValueError, "status"):
            self.q._merge(replies, bytes([0]), hinted=True)

    def test_no_remote_authority_after_finish(self):
        self.q.request("hint", "r", hint=self.hint)
        self.q.request("finish", "r")
        self.q.request("query", "r", self.keys[:1])
        for rank, client in enumerate(self.clients):
            statuses = [["FETCHING", "REMOTE_G2"]] if rank == 2 else []
            client.drain.return_value = [
                Response(id=0),
                Response(id=1),
                Response(id=2, statuses=statuses),
            ]
        with self.assertRaisesRegex(ValueError, "status"):
            self.q.drain()

    def test_hint_requires_scoped_control_message(self):
        with self.assertRaises(ValueError):
            self.q.request("hint", hint=self.hint)
        with self.assertRaises(ValueError):
            self.q.request("query", "r", self.keys, hint=self.hint)
        with self.assertRaises(ValueError):
            self.q.request("hint", "r")
        for client in self.clients:
            client.request.assert_not_called()

    def test_replaced_fetch_uses_last_valid_scope(self):
        from guard_direct.hint_scope import HintScope

        config = SimpleNamespace(
            extra_config=dict(router_hint_block_size=64),
            groups=[SimpleNamespace(group_id=0, tokens_per_block=64)],
            cache=SimpleNamespace(blocks_per_chunk=1, tokens_per_hash=64),
        )
        action = self.hint["actions"][0]
        self.hint["actions"].extend(
            [
                dict(action, payload=dict(action["payload"], block_hashes=[0])),
                dict(action, payload=dict(action["payload"], no_retain="invalid")),
            ]
        )
        scope = HintScope.create(config, self.hint, 32)
        for i, key in enumerate(self.keys, 1):
            scope.observe(key, i * 64)
        scope.flush()
        self.assertEqual(
            [scope.allows(k) for k in self.keys], [False, True, False, False]
        )


def test_guard_pool_allocation():
    from guard_direct.run import GIB, pool_sizes

    for budget in [GIB, 100 * GIB]:
        for sizes in [
            [41984] * 78 + [8448] * 21,
            [3503040],
            [41984] * 79 + [8448] * 22,
        ]:
            shares = _parse_pool_sizes_gb(pool_sizes(sizes, budget))
            assert sum(shares) == budget
            assert (
                min(n // size for n, size in zip(shares, sizes))
                >= budget // sum(sizes) - 1
            )


def response(hit, removed=False, change=False):
    return Response(
        id=1,
        statuses=[["HIT", "LOCAL_G2"] if hit else ["MISS", None]],
        events=[dict(removed=removed, tier="LOCAL_G2", keys=[b"K"])] if change else [],
    )


def test_replica_quorum_and_withdrawal():
    tp = RankQuorum.__new__(RankQuorum)
    tp.owners = {}
    tp.full_mask = 15

    assert tp._merge([response(1, change=True)] * 3 + [response(0)]).statuses == [
        ["MISS", None]
    ]
    merged = tp._merge([response(1)] * 3 + [response(1, change=True)])
    assert merged.statuses == [["HIT", "LOCAL_G2"]] and len(merged.events) == 1
    assert not merged.events[0]["removed"]
    assert tp._merge([response(1)] * 3 + [response(0, True, True)]).events[0]["removed"]


def test_layout_rejects_wrong_address(monkeypatch):
    np = pytest.importorskip("numpy")
    from guard_direct.layout import PackedLayout

    monkeypatch.setenv("DIRECT_TP_SIZE", "4")
    monkeypatch.delenv("DIRECT_MLA_SINGLE", raising=False)
    S = SimpleNamespace

    plan = [41984] * 78 + [8448] * 21
    cfg = S(
        parallel=S(world_size=4, tp_size=4, local_world_size=4, rank=0),
        cache=S(blocks_per_chunk=1),
        groups=[S(group_id=0)],
        worker_kv_bytes_per_block=sum(plan),
    )

    def make_tensor(i, n):
        return S(
            tensor=S(
                device=S(type="cuda", index=2),
                shape=[64, n],
                data_ptr=lambda: 2**40 + i * 2**28,
                element_size=lambda: 1,
                stride=lambda j: [n + 32, 1][j],
            )
        )

    caches = S(
        group_data_refs=[
            [
                S(tensor_idx=i, page_size_bytes=n, mapping=S(local_page_size_bytes=n))
                for i, n in enumerate(plan)
            ]
        ],
        tensors=[make_tensor(i, n) for i, n in enumerate(plan)],
    )
    layout = PackedLayout(cfg, caches)
    ids = np.array([1, 3, 17], dtype=np.uint64)
    spec = S(
        group_block_counts=(3,),
        group_data_ref_counts=(len(plan),),
        ptrs=(layout.addresses[:, None] + layout.strides[:, None] * ids).ravel(),
        sizes=np.repeat(layout.sizes, len(ids)),
    )
    keys = tuple(bytes([i, 0, 0, 0, 0]) for i in range(len(ids)))
    assert list(layout.map_indices(keys, spec).values()) == ids.tolist()
    spec.ptrs[-1] += 1
    with pytest.raises(ValueError):
        layout.map_indices(keys, spec)
