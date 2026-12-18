# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run the pinned vLLM 0.35 event tracker on CPU. See check_transport_stub."""

import gc
import json
import sys
import unittest
import weakref
from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import check_transport_stub as stub
from gd35.distributed import configure, event_command
from gd35.state_agent import take_events

# Import the production tracker with plain event containers and one attention
# group. Neither the manager lock nor event publication needs a GPU.
utils = sys.modules["vllm.v1.core.kv_cache_utils"]
utils.resolve_block_hashes = lambda hashes, width, block: hashes
utils.to_event_extra_keys = lambda keys: keys
sys.modules["vllm.distributed.kv_events"] = NS(
    MEDIUM_CPU="CPU",
    MEDIUM_STORAGE="STORAGE",
    BlockStored=NS,
    BlockRemoved=NS,
    KVCacheEvent=NS,
)
sys.modules["vllm.v1.core.single_type_kv_cache_manager"] = NS(
    MambaManager=type("Mamba", (), {}), get_kv_cache_kind=None
)
sys.modules["vllm.v1.kv_cache_interface"] = NS(KVCacheGroup=object)
sys.modules["vllm.v1.request"] = NS(Request=object)
path = stub.v1 + ".offloading.events"
stub.real_module(path)
tracker = sys.modules[path]
base = sys.modules["vllm.v1.kv_offload.base"]
group = NS(
    group_idx=0,
    tokens_per_chunk=64,
    tokens_per_block=64,
    hashes_per_chunk=1,
    manager_cls=object,
    sliding_window_size_in_chunks=None,
    kv_event_group_spec=tracker.OffloadingEventGroupSpec("full", None),
)


def key(n):
    return base.make_offload_key(n.to_bytes(32, "big"), 0)


def event(*indices, removed=False):
    return base.OffloadingEvent(
        keys=[key(i) for i in indices],
        medium=base.Medium.CPU,
        removed=removed,
        ownership="kvcr",
        removal_expected=True,
    )


class Request(base.ReqContext):
    pass


class BaseConnector:
    def take_events(self):
        return self.original_events


with patch.dict(
    sys.modules,
    {stub.v1 + ".offloading_connector": NS(OffloadingConnector=BaseConnector)},
):
    from gd35.connector import KVCRDirectGuardConnector


class StateAgentTest(unittest.TestCase):
    def setUp(self):
        self.t = tracker.OffloadingEventsTracker(
            NS(enable_kv_cache_events=True, self_describing_kv_events=True)
        )
        self.s = NS(
            _req_status={},
            _events_tracker=self.t,
            _manager_locked=nullcontext,
            manager=NS(take_events=Mock()),
        )

    def attach(self, name, *indices):
        context = Request(name)
        hashes = [base.get_offload_block_hash(key(i)) for i in indices]
        for n, i in enumerate(indices):
            context.set_offload_key_position(key(i), 64 * (n + 1))
        req = NS(
            block_hashes=hashes,
            all_token_ids=[i for i in indices for _ in range(64)],
            lora_request=None,
            resumable=False,
            kv_transfer_params=None,
        )
        self.t.on_new_request(context, req, (group,))
        self.s._req_status[name] = NS(req_context=context)
        return weakref.ref(context)

    def drain(self, *events):
        self.s.manager.take_events.return_value = events
        return list(take_events(self.s))

    def test_metadata_follows_real_residency(self):
        a = self.attach("a", 1, 2)
        b = self.attach("b", 1, 3)
        self.assertEqual(self.drain(), [])
        self.assertFalse(self.t._pending_event_metadata)
        raw = event(2, 1, 3)
        out = self.drain(raw)
        self.assertIsNone(raw.req_context)
        self.assertEqual([x.token_ids for x in out], [[2] * 64, [1] * 64, [3] * 64])
        self.assertEqual(out[0].parent_block_hash, out[1].block_hashes[0])
        self.assertEqual(out[2].parent_block_hash, out[1].block_hashes[0])
        self.assertTrue(all(x.block_size == 64 and x.ownership == "kvcr" for x in out))
        self.s._req_status.clear()
        gc.collect()
        self.assertIsNone(a())
        self.assertIsNone(b())
        # Duplicate promotion uses the one retained snapshot, independent of
        # the original request. A removal and re-store preserve order.
        self.assertEqual(self.drain(raw), out)
        self.assertEqual(len(self.t._pending_event_metadata), 3)
        records = self.drain(event(2, removed=True), event(2))
        self.assertEqual(records[-1], out[0])
        self.drain(event(1, 2, 3, removed=True))
        self.assertFalse(self.t._pending_event_metadata)

    def test_unknown_key_does_not_withdraw_owner(self):
        self.attach("a", 1)
        # The stock event for key 2 has no geometry.
        (original,) = self.t.take_events([event(2)])
        self.assertEqual(original.block_size, 0)
        known, removed = self.drain(event(1, 2), event(2, removed=True))
        self.assertEqual(known.token_ids, [1] * 64)
        self.assertEqual(removed.block_hashes, original.block_hashes)
        self.t.reset()
        self.assertFalse(self.t._pending_event_metadata)

    def test_opt_in_and_repeated_removal(self):
        connector = object.__new__(KVCRDirectGuardConnector)
        connector._kv_transfer_config = NS(kv_connector_extra_config={})
        connector.original_events = iter([event(1)])
        self.assertIs(connector.take_events(), connector.original_events)
        connector._kv_transfer_config.kv_connector_extra_config = {
            "dynamo_state_agent": {"raw_advertise_host": "10.0.0.4"}
        }
        connector.scheduler = self.s
        with patch("builtins.print"):
            for i in range(64):
                self.attach("reuse-id", i)
                self.s.manager.take_events.return_value = [
                    event(i),
                    event(i),
                    event(i, removed=True),
                ]
                stores = list(connector.take_events())
                self.assertEqual(stores[0].token_ids, [i] * 64)
                self.assertEqual(stores[0], stores[1])
                self.s._req_status.clear()
                self.assertFalse(self.t._pending_event_metadata)

    def test_worker_only_projection(self):
        import msgspec
        from gd35.state_agent import worker_projection

        class Stored(msgspec.Struct):
            block_size: int = 64
            medium: str = "CPU"
            group_idx: int = 0
            locality: str | None = None
            ownership: str | None = "kvcr"

        class Removed(msgspec.Struct):
            medium: str = "CPU"
            group_idx: int = 0
            locality: str | None = None
            ownership: str | None = "kvcr"

        module = sys.modules["vllm.distributed.kv_events"]
        with patch.multiple(module, BlockStored=Stored, BlockRemoved=Removed):
            raw = [Stored(), Removed()]
            skip = [
                Stored(0),
                Stored(locality="REMOTE"),
                Removed(medium="STORAGE"),
                Removed(group_idx=1),
                Stored(ownership=None),
                NS(),
            ]
            out = list(worker_projection([*raw, *skip]))
            self.assertEqual(
                out[:4],
                [raw[0], Stored(ownership=None), raw[1], Removed(ownership=None)],
            )
            self.assertEqual(out[4:], skip)
            self.assertEqual([x.ownership for x in raw], ["kvcr", "kvcr"])

    def test_topic_matches_dynamo_owner(self):
        import hashlib

        owner = "a" * 32 + ":" + "1" * 32 + "/" + "0" * 16 + "/" + "b" * 32
        state = dict(raw_advertise_host="192.0.2.2", cache_owner_ids={"0": owner})
        env = dict(
            D35_HOST="192.0.2.2", D35_REPLICA="1", KVA_STATE_AGENT=json.dumps(state)
        )
        cmd, config = event_command(["vllm"], env)
        self.assertEqual(
            config["topic"], hashlib.sha256(owner.encode()).hexdigest()[:16]
        )
        self.assertEqual(event_command(cmd, env), (cmd, config))
        config["topic"] = "wrong"
        with self.assertRaisesRegex(ValueError, "topic"):
            event_command([*cmd[:-1], json.dumps(config)], env)

    def test_owner_scope(self):
        host = "10.4.1.3"
        owner = "a" * 32 + ":" + "b" * 32 + "/" + "0" * 16 + "/" + "1" * 32
        env = dict(D35_ROLE="agg", D35_HOST=host)
        config = {
            "kv_connector_extra_config": dict(
                direct_rank_nics=True,
                direct_skip_ready=True,
                cpu_bytes_to_use=0,
                guard_socket_path="/tmp/test.sock",
                opportunistic_query=False,
            )
        }

        def setup(owners, ip=host):
            state = dict(raw_advertise_host=ip, cache_owner_ids=owners)
            return configure(config, dict(env, KVA_STATE_AGENT=json.dumps(state)))[
                "kv_connector_extra_config"
            ]

        with self.assertRaises(ValueError):
            configure(config, dict(env, DIRECT_WORKER_EVENTS="bad"))
        toggle = dict(env, DIRECT_WORKER_EVENTS="1")
        self.assertTrue(
            configure(config, toggle)["kv_connector_extra_config"][
                "direct_worker_events"
            ]
        )
        agent = dict(raw_advertise_host=host, cache_owner_ids={"0": owner})
        with self.assertRaises(ValueError):
            configure(config, dict(toggle, KVA_STATE_AGENT=json.dumps(agent)))
        before = configure(config, env)
        self.assertNotIn("dynamo_state_agent", before["kv_connector_extra_config"])
        result = setup({"0": owner})
        self.assertEqual(result["dynamo_state_agent"]["raw_advertise_host"], host)
        (tier,) = result["secondary_tiers"]
        self.assertEqual(tier["kvcr_service_socket_path"], "/tmp/test.sock")
        self.assertEqual(configure(config, env), before)
        for owners in ({"1": owner}, {"0": "bad"}, {"0": owner, "1": owner}):
            with self.assertRaises(ValueError):
                setup(owners)
        with self.assertRaises(ValueError):
            setup({"0": owner}, "10.4.1.5")


if __name__ == "__main__":
    unittest.main()
