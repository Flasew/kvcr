# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E402
"""vLLM 0.35 prefix lookup with native Guard request hints on loopback.

Run in a fresh process. Only the scheduler's unused framework dependencies,
GPU buffers and local exchange are stubbed. Offloading request construction,
hash positions, prefix decisions and tier filter parsing use the pinned code.
"""

import contextlib
import os
import sys
import tempfile
import time
from types import SimpleNamespace as NS
from unittest.mock import Mock

import check_request_fetch as probe

# Load native NIXL before installing vLLM test doubles.
# isort: split
import check_transport_stub as st
from check_failover import _hash, _key, _write, client, services


def dep(path, *names, **kw):
    sys.modules[path] = NS(**{n: type(n, (), {}) for n in names}, **kw)


v = st.v1
o = v + ".offloading."
dep("vllm.distributed.kv_events", "KVCacheEvent")
dep(
    v.rsplit(".", 1)[0] + ".utils",
    "yield_req_data",
    get_max_offload_tokens=lambda p: None,
)
dep(v + ".base", "KVConnectorMetadata", "KVConnectorWorkerMetadata")
dep(
    o + "events",
    "OffloadingEventsTracker",
    "OffloadingEventGroupSpec",
    "get_offloading_event_group_spec",
)
dep(
    o + "store_triggers",
    "OnComputeStoreHandler",
    "OnHandoffStoreHandler",
    "StoreTriggerHandler",
)
dep("vllm.v1.core.kv_cache_manager", "KVCacheBlocks")
dep("vllm.v1.core.sched.output", "SchedulerOutput")
dep(
    "vllm.v1.core.single_type_kv_cache_manager",
    "MambaManager",
    "SingleTypeKVCacheManager",
    SlidingWindowManager=NS(Params=type("P", (), {})),
)
dep(
    "vllm.v1.kv_cache_interface",
    "ManagerConfig",
    "KVCacheConfig",
    get_reusable_prefix_length=lambda x: x,
)
dep("vllm.v1.request", "Request")
dep("vllm.v1.outputs", "KVConnectorOutput")
sys.modules["vllm.v1.core.kv_cache_utils"].is_mamba_prefix_caching_group = lambda x: (
    False
)
sys.modules["vllm.utils.math_utils"].round_down = lambda n, b: n // b * b
for mod in ["common", "state", "scheduler"]:
    st.real_module(o + mod)
sc = sys.modules[o + "scheduler"]
from guard_direct.connector import _LocalPrefix
from vllm.v1.kv_hints import KvHintAction, KvHintsEnvelope


def run(stack, width):
    os.environ.update(
        DIRECT_TP_SIZE=str(width),
        DIRECT_MLA_SINGLE="1",
        DIRECT_MLA_FANOUT="nccl",
        DIRECT_ASYNC_NIXL="0",
    )
    os.environ["KVCR_DIRECT_META_DIR"] = stack.enter_context(
        tempfile.TemporaryDirectory(prefix="kvsc-")
    )
    (src, source), (dst, dest) = stack.enter_context(services(width))
    keys = [_key(r, 1) for r in range(width)]
    for r in range(width):
        primary = stack.enter_context(client(src, source, r))
        _write(primary, keys[r])
    m, workers, buffers = probe._harness(stack, dst, dest)
    s = sc.OffloadingConnectorScheduler.__new__(sc.OffloadingConnectorScheduler)
    group = sc.GroupOffloadConfig(0, 64, 64, 1, None, None, 64, NS(params=None))
    s.config = NS(
        kv_group_configs=[group],
        tokens_per_hash=64,
        sync_load_budget_bytes=0,
        retention_interval=None,
        supports_partial_tail=False,
    )
    s.manager = m
    s._req_status = {}
    s._step_region = None
    s._events_tracker = Mock(self_describing_enabled=False)
    s._connector_stats = Mock()
    s._store_handlers = {}
    s._current_batch_sync_loads = set()
    s._offloading_enabled = True
    s.access_mode = NS(can_read=True)
    s._sliding_window_groups = []
    s._full_attention_groups = [0]
    s._lookup_groups = [0]
    s._chunks_being_loaded = set()
    s._maximal_prefix_lookup = _LocalPrefix(s)

    def lookup(job, allowed, expected, tiers=None, **advice):
        hint = None
        if allowed:
            payload = dict(
                source_control_endpoint=source.uri,
                block_hashes=[_hash(k) for k in allowed],
                **advice,
            )
            hint = KvHintsEnvelope(
                "0.1", str(job), [KvHintAction("a", "kv.fetch", "1.0", payload)]
            )
        req = NS(
            request_id="reused",
            kv_transfer_params=None if tiers is None else {"kv_load_tiers": tiers},
            kv_hints=hint,
            block_hashes=[k[:-4] for k in keys],
            resumable=False,
            num_tokens=64 * width + 1,
            skip_reading_external_kv=False,
        )
        s.on_new_request(req)
        ctx = s._req_status[req.request_id].req_context
        assert ctx.kv_hints == hint
        deadline = time.monotonic() + 15
        while True:
            try:
                found, _ = s.get_num_new_matched_tokens(req, 0)
                m.on_schedule_end(None)
            finally:
                s._release_step()
            if found is not None:
                break
            if time.monotonic() > deadline:
                raise TimeoutError(f"Lookup {job} did not settle")
            time.sleep(0.002)
        assert found == 64 * expected, (job, found, expected)
        if found:
            probe._load(m, workers, buffers, keys[:expected], ctx, job)
        else:
            probe._finish(m, ctx)
        s._remove_request(req.request_id)
        print("SCHEDULER_LOOKUP", job, "matched_tokens", found, flush=True)

    local = [dict(medium="cpu", locality="local")]
    remote = [dict(medium="cpu", locality="remote")]
    lookup(1, None, 0)
    lookup(2, keys[:2], 2)
    lookup(3, keys, width, remote)
    lookup(4, None, 0)
    lookup(5, keys, 0, local)
    lookup(6, keys, 0, [dict(medium="storage")])
    # Suppress every read while still applying the independent retention advice.
    lookup(7, keys, 0, [], no_retain=True)
    assert all(not r.success for r in probe._store(m, workers, keys, 8))
    lookup(9, keys, 0, [], no_retain=False)
    assert all(r.success for r in probe._store(m, workers, keys, 10))
    lookup(11, None, width, local)
    lookup(12, None, 0, remote)
    lookup(13, None, 0, [])
    lookup(14, keys, width, local)
    print("VLLM035_SCHEDULER_PASS", width, flush=True)


if __name__ == "__main__":
    with contextlib.ExitStack() as stack:
        run(stack, 4)
