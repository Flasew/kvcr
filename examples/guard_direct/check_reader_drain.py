# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise synchronous and pending TP4 claims using the actual actor loop methods."""

import os
import unittest
from concurrent.futures import Future
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import check_transport_stub as stub
from gd35.jobs import IOJob


class ReaderDrain(unittest.TestCase):
    def actor(self, *, enabled=True, shared=True, chunk=256, peer=False):
        cfg = NS(
            parallel=NS(rank=0),
            extra_config={
                "direct_mla_single": True,
                "direct_keys_per_operation": chunk,
            },
        )
        with patch.dict(os.environ, D35_READER_DRAIN=str(int(enabled))):
            actor = stub.worker.DirectIOActor(cfg, NS(labels=["kv"]), visibility=Mock())
        actor.readers = Mock()
        actor.executor = Mock()
        self.done = actor.executor.submit.return_value = Future()
        self.entries = {}
        self.mapping = {}
        for i in range(73):
            key = bytes([0, i, 0, 0, 0])
            self.mapping[key] = i + 1
            ref = NS(label="kv", element_index=i, end_point_name=actor.agent)
            self.entries[key] = NS(success=True, descriptors=[ref], release_handle=i)
        self.keys = list(self.mapping)
        actor.client = Mock()
        actor.client.fetch.side_effect = (101, 102)
        actor.client.release.side_effect = lambda claims: [(h, True) for h in claims]
        actor.incoming.put(
            IOJob(
                11,
                "load",
                "request",
                self.mapping,
                NS(query=lambda: True),
                {"peer": True} if peer else None,
                64,
                full_mapping=self.mapping,
                owner_slots={} if shared else None,
            )
        )
        actor._ingest()
        return actor

    def test_local_claims_start_before_sleep_without_early_release(self):
        actor = self.actor()
        actor.client.poll_completed.return_value = [(101, self.entries)]
        actor._launch()
        actor.client.fetch.assert_called_once_with(self.keys, expected_layout=["kv"])
        actor.executor.submit.assert_called_once_with(
            actor.readers.exchange,
            11,
            self.mapping,
            dict(zip(self.keys, range(73), strict=True)),
            False,
        )
        actor.client.release.assert_not_called()
        self.assertTrue(actor.completed.empty())
        self.done.set_result(True)
        actor.client.poll_completed.return_value = []
        with patch("builtins.print"):
            actor._poll()
        actor.client.release.assert_called_once()
        self.assertTrue(actor.completed.get_nowait().success)

    def test_oversized_job_keeps_chunk_bound_and_waits_out_gpu_hazard(self):
        actor = self.actor(chunk=70)
        actor.hazards.active[2] = {73}
        actor.client.poll_completed.side_effect = [
            [(101, {k: self.entries[k] for k in self.keys[:70]})],
            [(102, {k: self.entries[k] for k in self.keys[70:]})],
            [],
        ]
        actor._launch()
        actor.executor.submit.assert_not_called()
        actor._launch()
        self.assertEqual(
            [call.args[0] for call in actor.client.fetch.call_args_list],
            [self.keys[:70], self.keys[70:]],
        )
        actor.executor.submit.assert_not_called()
        actor.hazards.active.clear()
        actor._poll()
        actor.executor.submit.assert_called_once()

    def test_pending_peer_claims_keep_normal_poll_order(self):
        actor = self.actor(peer=True)
        actor.client.poll_completed.side_effect = [[], [(101, self.entries)]]
        actor._submit_hint = Mock()
        with patch.object(stub.worker, "rank_hint", return_value="hint"):
            actor._launch()
        actor.client.fetch.assert_called_once_with(
            self.keys, expected_layout=["kv"], request_id="request"
        )
        actor._launch()
        actor.client.poll_completed.assert_called_once_with()
        actor.executor.submit.assert_not_called()
        actor._poll()
        actor.executor.submit.assert_called_once()
        actor.client.release.assert_not_called()

    def test_disabled_or_nonshared_preserves_64_key_stripes(self):
        for shared in [True, False]:
            actor = self.actor(shared=shared, enabled=not shared)
            actor._launch()
            op = actor.client.fetch if shared else actor.client.deliver
            self.assertEqual(list(op.call_args.args[0]), self.keys[:64])
            actor.client.poll_completed.assert_not_called()


if __name__ == "__main__":
    unittest.main()
