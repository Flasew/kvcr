# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Adapt the direct connector to vLLM 0.35's native TP job and failure fences."""

from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)


class KVCRDirectGuardConnector(OffloadingConnector):
    """0.35 propagates failed_recving and per-job worker failures natively."""

    @classmethod
    def kv_cache_access(cls, kv_transfer_config):
        from vllm.config.kv_transfer import KVCacheAccess

        # NIXL registers these GPU addresses with UCX. v0.35 must back each
        # extensible KV segment with a single physical allocation.
        return KVCacheAccess.REGISTERS

    def take_events(self):
        extra = self._kv_transfer_config.kv_connector_extra_config
        worker_events = extra.get("direct_worker_events", False)
        if not worker_events and not extra.get("dynamo_state_agent"):
            return super().take_events()
        from .state_agent import take_events, worker_projection

        events = take_events(self.scheduler)
        return worker_projection(events) if worker_events else events

    def update_connector_output(self, connector_output):
        assert self.connector_scheduler is not None
        for request_id in connector_output.failed_recving or ():
            self.connector_scheduler.manager.mark_load_failure(request_id)
        super().update_connector_output(connector_output)

    def start_load_kv(self, forward_context, **kwargs) -> None:
        # Submit the whole step first so the ranks can pipeline Guard reads
        # with redistribution. The private TP fanout and model collectives
        # must not be launched in conflicting orders across the four GPUs.
        super().start_load_kv(forward_context, **kwargs)
        jobs = self._connector_metadata.load_jobs
        if jobs:
            worker = self.connector_worker.worker
            if worker.actor.single:
                # wait retains completed results for vLLM's normal drain,
                # including failed page IDs. Leave stores asynchronous.
                worker.wait(set(jobs))

    def may_load_async(self, request):
        """Queue plausible native reads even when the prefill budget is full.

        This is only a queue hint. vLLM still measures the local prefix,
        verifies an actual offload hit and allocates all destinations.
        """
        from vllm.v1.kv_offload.base import make_offload_key

        if super().may_load_async(request):
            return True
        if not self.connector_scheduler.manager._fast_local.enabled:
            return False
        if (
            request.skip_reading_external_kv
            or not request.block_hashes
            or request.num_computed_tokens
            or request.num_tokens <= 64
        ):
            return False
        m = self.connector_scheduler.manager
        state = m._requests.get(request.request_id)
        k = make_offload_key(request.block_hashes[len(request.block_hashes) // 2], 0)
        eligible = (
            state is not None
            and (state.early is not None or state.hint_scope is not None)
        ) or (k in m._local_ready and m._client.owners.get(k) == 15)
        if eligible:
            print("DIRECT_AHEAD_QUEUE", request.request_id, flush=True)
        return eligible

    def build_connector_meta(self, scheduler_output):
        meta = super().build_connector_meta(scheduler_output)
        if (
            meta is not None
            and meta.load_jobs
            and self.connector_scheduler.manager._fast_local.enabled
        ):
            import json

            print(
                "DIRECT_AHEAD_STEP",
                scheduler_output.total_num_scheduled_tokens,
                len(meta.load_jobs),
                flush=True,
            )
            print(
                "DIRECT_AHEAD_JOBS",
                json.dumps(
                    [[job_id, entry.req_id] for job_id, entry in meta.load_jobs.items()]
                ),
                flush=True,
            )
        return meta
