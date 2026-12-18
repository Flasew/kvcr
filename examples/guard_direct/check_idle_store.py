# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU differential tests against vLLM 0.35's ON_COMPUTE handler and selector."""

import importlib.util
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import check_transport_stub as stub
from vllm.v1.kv_offload.base import RequestOffloadingContext, StoreTrigger


class Full:
    @staticmethod
    def reachable_block_mask(**kwargs):
        return None


class Sliding:
    class Params:
        pass


def replay_boundaries(num_prompt_tokens, num_hash_lookahead_tokens):
    assert num_hash_lookahead_tokens == 0
    return max(0, num_prompt_tokens - 1), num_prompt_tokens


def load_fixture():
    root = stub.v1 + ".offloading"
    deps = {
        "typing_extensions": NS(override=lambda fn: fn),
        stub.v1.removesuffix(".v1") + ".utils": NS(
            get_max_offload_tokens=lambda _: None
        ),
        root + ".common": NS(ReqId=str),
        root + ".events": NS(
            OffloadingEventsTracker=object,
            OffloadingEventGroupSpec=object,
            get_offloading_event_group_spec=None,
        ),
        "vllm.v1.core.kv_cache_utils": NS(is_mamba_prefix_caching_group=None),
        "vllm.v1.core.kv_cache_coordinator": NS(replay_boundaries=replay_boundaries),
        "vllm.v1.core.single_type_kv_cache_manager": NS(
            SingleTypeKVCacheManager=Full, SlidingWindowManager=Sliding
        ),
        "vllm.v1.kv_cache_interface": NS(ManagerConfig=object, KVCacheConfig=object),
        "vllm.v1.core.sched.output": NS(SchedulerOutput=object),
        "vllm.v1.request": NS(
            Request=object, RequestStatus=NS(FINISHED_ABORTED="abort")
        ),
    }
    with patch.dict(sys.modules, deps):
        stub.real_module(root + ".state")
        for name in ("base", "candidates", "on_compute"):
            stub.real_module(root + ".store_triggers." + name)
        from gd35 import idle_store

        return sys.modules[root + ".state"], idle_store


state, idle = load_fixture()
KEY = StoreTrigger.ON_COMPUTE


def scheduler():
    group = state.GroupOffloadConfig(
        0, 64, 64, 1, None, None, 64, NS(manager_cls=Full, params=None)
    )
    config = state.SchedulerOffloadConfig(
        (group,), 1, 64, 4, False, False, alignment_tokens=64, retention_interval=0
    )
    events = Mock()
    return NS(
        config=config,
        _events_tracker=events,
        _store_handlers={KEY: idle.OnComputeStoreHandler(config, events)},
        _mamba_align_size=None,
        _req_status={},
    )


def request(config, rid):
    req = NS(
        request_id=rid,
        block_hashes=[b"a", b"b"],
        num_prompt_tokens=128,
        num_computed_tokens=128,
        num_tokens=129,
        shared_prefix_boundary=0,
        kv_transfer_params=None,
        status="running",
    )
    req.is_finished = lambda: req.status != "running"
    status = state.RequestOffloadState(config, req, Mock(), RequestOffloadingContext())
    status.update_offload_keys()
    status.update_block_id_groups(([21, 22],))
    return status


class IdleStore(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, D35_IDLE_STORE="1"))
        self.enterContext(patch.object(idle, "version", return_value="0.35.0"))
        self.s = scheduler()
        self.ref = self.s._store_handlers[KEY]
        self.assertTrue(idle.install(self.s))
        self.h = self.s._store_handlers[KEY]
        self.assertIs(type(self.ref), idle.OnComputeStoreHandler)
        self.assertIs(type(self.h), idle.IdleStoreHandler)
        self.states = {rid: request(self.s.config, rid) for rid in ("r", "s")}
        self.out = NS(
            num_scheduled_tokens={"r": 1, "s": 1},
            finished_req_ids=set(),
            preempted_req_ids=set(),
            scheduled_new_reqs=[],
        )
        for h in (self.ref, self.h):
            for rid in self.states:
                h._next_stored_chunk_idxs[rid] = [2]

    def compare(self, *, skipped=False, retry=False):
        snapshots = []
        before = self.h.skipped_steps
        for h in (self.ref, self.h):
            self.s._events_tracker.reset_mock()
            sink = Mock()
            sink.prepare_store.side_effect = lambda keys, ctx: NS(
                keys_to_store=[] if retry else keys,
                keys_to_retry=keys if retry else [],
                store_spec="store",
            )
            h.build_store_jobs(self.out, self.states, sink)
            jobs = [
                (rid, keys, gpu.block_ids.tolist(), spec, call.kwargs)
                for call in sink.add_job.call_args_list
                for rid, keys, gpu, spec in [call.args]
            ]
            snapshots.append(
                (
                    jobs,
                    sink.prepare_store.call_args_list,
                    self.s._events_tracker.record_store.call_args_list,
                    h._next_stored_chunk_idxs,
                )
            )
        self.assertEqual(snapshots[0], snapshots[1])
        self.assertEqual(self.h.skipped_steps - before, int(skipped))
        return jobs

    def test_empty_and_one_new_block_in_mixed_batch(self):
        self.assertEqual(self.s.config.retention_interval, 0)
        self.compare(skipped=True)
        self.assertEqual(self.h.skipped_rows, 2)
        r = self.states["s"]
        r.req.block_hashes.append(b"next")
        r.req.num_tokens = 192
        r.req.num_computed_tokens = 191
        r.update_offload_keys()
        r.update_block_id_groups(([38],))
        self.assertEqual(self.compare(retry=True), [])
        self.assertEqual(self.h._next_stored_chunk_idxs["s"], [2])
        (job,) = self.compare()
        self.assertEqual(job[2], [38])
        self.assertEqual(job[4]["deferred_fence_block_ids"], [38])
        self.assertIsNone(job[4]["fenced_block_ids"])
        self.compare(skipped=True)

    def test_dense_retention_on_a_full_group(self):
        s = scheduler()
        s.config = s.config._replace(retention_interval=None)
        s._store_handlers[KEY] = idle.OnComputeStoreHandler(s.config, s._events_tracker)
        self.assertTrue(idle.install(s))

    def test_connector_installation_is_scheduler_local(self):
        class Base:
            def __init__(self, vllm_config, role, kv_cache_config):
                self._vllm_config = vllm_config
                self._kv_transfer_config = NS(kv_connector_extra_config=kv_cache_config)
                self.connector_scheduler = scheduler() if role == "scheduler" else None

            def shutdown(self):
                self.stopped = True

        mod = importlib.util.spec_from_file_location(
            "gd35._connector_fixture",
            Path(__file__).parent / "gd35/connector.py",
        )
        unit = importlib.util.module_from_spec(mod)
        modules = {
            stub.v1 + ".offloading_connector": NS(OffloadingConnector=Base),
            "gd35.idle_store": idle,
        }
        with patch.dict(sys.modules, modules), patch.dict(os.environ, D35_ROLE="agg"):
            mod.loader.exec_module(unit)
            cfg = NS(speculative_config=None, cache_config=NS(cache_dtype="fp8_ds_mla"))
            extra = {"direct_mla_single": True, "d35_family": "glm53"}
            connector = unit.KVCRDirectGuardConnector
            with patch.dict(os.environ, D35_IDLE_STORE="0"):
                original = connector(cfg, "scheduler", extra)
            active = connector(cfg, "scheduler", extra)
            unchanged = connector(cfg, "worker", extra)
            self.assertIsNone(original._idle_store)
            self.assertIsNone(unchanged._idle_store)
            self.assertIsInstance(active._idle_store, idle.IdleStoreHandler)
            self.assertIs(
                active._idle_store, active.connector_scheduler._store_handlers[KEY]
            )
            self.assertIs(
                type(original.connector_scheduler._store_handlers[KEY]),
                idle.OnComputeStoreHandler,
            )
            with self.assertRaisesRegex(ValueError, "single-copy"):
                connector(cfg, "scheduler", {})
            for c in (original, active, unchanged):
                c.shutdown()
                self.assertTrue(c.stopped)

    def test_finish_preemption_restart_reset(self):
        self.out.preempted_req_ids = {"s"}
        self.compare()
        self.out.preempted_req_ids.clear()
        for h in (self.h, self.ref):
            h.on_request_restarted("s")
        self.assertEqual(self.compare()[0][2], [21, 22])
        for h in (self.h, self.ref):
            h.reset()
        self.assertEqual(len(self.compare()), 2)
        self.out.finished_req_ids = {"s"}
        del self.out.num_scheduled_tokens["s"]
        self.states["s"].req.status = "abort"
        for h in (self.h, self.ref):
            h.on_request_removed("s")
        self.assertEqual(self.compare()[0][2], [21, 22])

    def test_no_assumptions_about_new_rows_or_single_prefill_position(self):
        self.out.scheduled_new_reqs = [object()]
        self.compare()
        self.out.scheduled_new_reqs = []
        self.states["r"].req.num_computed_tokens = 127
        self.compare()
        self.states["r"].req.num_computed_tokens = 128
        self.out.num_scheduled_tokens["r"] = 2
        self.compare()
        self.out.num_scheduled_tokens["r"] = 1
        self.states.pop("r")
        self.compare()
        self.out.num_scheduled_tokens.clear()
        self.compare()

    def test_install_preserves_stock_and_running_instances(self):
        self.assertFalse(idle.install(self.s))
        self.assertIs(self.s._store_handlers[KEY], self.h)
        s = scheduler()
        original = s._store_handlers[KEY]
        with patch.dict(os.environ, D35_IDLE_STORE="0"):
            self.assertFalse(idle.install(s))
        with patch.object(idle, "version", return_value="0.34.0"):
            self.assertFalse(idle.install(s))
        cfg = s.config
        group = cfg.kv_group_configs[0]
        for altered in (
            cfg._replace(retention_interval=256),
            cfg._replace(num_workers=2),
            cfg._replace(num_hash_lookahead_tokens=1),
            cfg._replace(kv_group_configs=(group, group)),
            cfg._replace(kv_group_configs=(group._replace(requires_cow_source=True),)),
            cfg._replace(
                kv_group_configs=(group._replace(sliding_window_size_in_chunks=2),)
            ),
        ):
            s.config = altered
            self.assertFalse(idle.install(s))
        s.config = cfg
        s._req_status["r"] = self.states["r"]
        self.assertFalse(idle.install(s))
        s._req_status.clear()
        original._next_stored_chunk_idxs["old"] = [1]
        self.assertFalse(idle.install(s))
        self.assertIs(s._store_handlers[KEY], original)


if __name__ == "__main__":
    unittest.main()
