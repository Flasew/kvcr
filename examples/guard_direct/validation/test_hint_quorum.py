# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU checks for request-scoped hints on one sharded Guard endpoint."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import check_transport_stub  # noqa: F401  Install vLLM's CPU test doubles.
from gd35.protocol import Response
from gd35.tp import RankQuorum


class HintQuorumTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("gd35.ownership.INSTANCE_MODE", True))
        self.clients = [Mock() for _ in range(4)]
        for client in self.clients:
            client.request.side_effect = iter(range(8))
            client.drain.return_value = []
        config = SimpleNamespace(
            extra_config=dict(direct_mla_single=True, direct_private_base=5000),
            parallel=SimpleNamespace(world_size=4),
            groups=[SimpleNamespace(group_id=0)],
        )
        with patch("gd35.tp.MetadataClient", side_effect=self.clients):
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
        from gd35.hint_scope import HintScope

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

    def test_incarnation_change_invalidates_only_its_owner(self):
        from gd35.manager import DirectGuardManager, _RequestState

        manager = DirectGuardManager(
            SimpleNamespace(
                extra_config=dict(direct_mla_single=True),
                parallel=SimpleNamespace(world_size=4),
                enable_kv_cache_events=False,
            ),
            client=self.q,
            clock=lambda: 4.0,
        )
        self.addCleanup(manager.shutdown)
        state = _RequestState()
        first, other, sibling, _ = self.keys  # owners 2, 0, 2, 3

        def observe(key, generation, when):
            proof = dict(
                request_generation="r",
                source_endpoint="tcp://source:1",
                source_incarnation=generation,
                source_progress_epoch=1,
                residency_generation=1,
                observed_at_monotonic=when,
                valid_until_monotonic=5.0,
                status="FETCHABLE",
            )
            return manager._remote_observation_deadline(
                state, proof, "FETCHABLE", 6.0, {key}, key
            )

        for key, incarnation in ((first, "a"), (other, "b")):
            self.assertEqual(observe(key, incarnation, 2.0), 5.0)
            state.statuses[key] = ("FETCHABLE", "REMOTE_G2")
        self.assertIn(first, state.statuses)
        self.assertEqual(observe(sibling, "new", 3.0), 5.0)
        self.assertEqual(set(state.statuses), {other})
        self.assertEqual(set(state.queued), {first})
        self.assertIsNone(observe(first, "a", 2.0))
        self.assertEqual(set(state.statuses), {other})


if __name__ == "__main__":
    unittest.main()
