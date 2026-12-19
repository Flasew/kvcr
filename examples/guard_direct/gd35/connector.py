# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Adapt the direct connector to vLLM 0.35's native TP job and failure fences."""

import os

from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)

from .jobs import ForwardGate


class KVCRDirectGuardConnector(OffloadingConnector):
    """0.35 propagates failed_recving and per-job worker failures natively."""

    _overlap_meta = None
    _reserved_meta = None
    _previous_exchange = None
    _store_handoff_failed = False
    _idle_store = None
    _host_hits = False
    _input_gate = False
    _shared_store_event = False

    def __init__(self, vllm_config, role, kv_cache_config):
        super().__init__(vllm_config, role, kv_cache_config)
        if os.getenv("D35_SHARED_STORE_EVENT") == "1":
            self._enable_shared_store_event()
        self._lazy_tables = os.getenv("D35_LAZY_TABLES") == "1"
        self._input_gate = os.getenv("D35_READER_INPUT_GATE") == "1"
        if self._lazy_tables and self.connector_scheduler is not None:
            self._require_single_agg("D35_LAZY_TABLES")
            if os.getenv("D35_EARLY_READERS") != "1":
                raise ValueError("D35_LAZY_TABLES requires D35_EARLY_READERS=1")
            print("DIRECT_LAZY_TABLES enabled 1", flush=True)
        if self.connector_scheduler is not None and os.getenv("D35_IDLE_STORE") == "1":
            from vllm.v1.kv_offload.base import StoreTrigger

            from .idle_store import install

            self._require_single_agg("D35_IDLE_STORE")
            enabled = install(self.connector_scheduler)
            if enabled:
                self._idle_store = self.connector_scheduler._store_handlers[
                    StoreTrigger.ON_COMPUTE
                ]
            print("DIRECT_IDLE_STORE enabled", int(enabled), flush=True)
        if self.connector_scheduler is not None and os.getenv("D35_HOST_HITS") == "1":
            from importlib.metadata import version

            from .manager import DirectGuardManager

            self._require_single_agg("D35_HOST_HITS")
            sched = self.connector_scheduler
            self._host_hits = (
                version("vllm") == "0.35.0"
                and type(sched.manager) is DirectGuardManager
                and len(sched.config.kv_group_configs) == 1
                and sched.config.kv_group_configs[0].sliding_window_size_in_chunks
                is None
                and sched.config.kv_group_configs[0].tokens_per_chunk == 64
                and sched.config.blocks_per_chunk == 1
            )
            self._source_calls = self._linear_calls = self._linear_tokens = 0
            print("DIRECT_HOST_HITS enabled", int(self._host_hits), flush=True)

    def shutdown(self):
        handler = self._idle_store
        super().shutdown()
        if self._host_hits:
            print(
                f"DIRECT_HOST_HITS counts {self._source_calls} "
                f"{self._linear_calls} {self._linear_tokens}",
                flush=True,
            )
        if handler is not None:
            print(
                "DIRECT_IDLE_STORE skipped",
                handler.skipped_steps,
                handler.skipped_rows,
                flush=True,
            )

    def get_external_cache_hit_sources(self, request, num_external_tokens):
        """Attribute an accepted hit. This hook cannot issue a load or add credit."""
        if self._host_hits and num_external_tokens > 0:
            self._source_calls += 1
            result = self._linear_sources(request.request_id, num_external_tokens)
            if result is not None:
                self._linear_calls += 1
                self._linear_tokens += num_external_tokens
                return result
        return super().get_external_cache_hit_sources(request, num_external_tokens)

    def _linear_sources(self, rid, count):
        sched = self.connector_scheduler
        req = sched._req_status[rid]
        ctx = req.req_context
        state = sched.manager._requests.get(ctx.req_id)
        if (
            state is None
            or state.load_failed
            or ctx.kv_hints is not None
            or state.hint is not None
            or state.hint_scope is not None
            or state.hint_pending
        ):
            return None
        # A gap, overlap or clipped endpoint needs vLLM's full sweep. Validate
        # before the first provenance lookup, which can expire request state.
        start = cursor = req.num_locally_computed_tokens
        for lo, hi, _ in req.load_key_ranges:
            if lo != cursor or hi <= lo:
                return None
            cursor = hi
        if cursor != start + count:
            return None
        # Exactly one source covers each interval. Preserve every original
        # per-key expiry check, including an expiry in the middle of the hit.
        sources = {}
        lookup = sched.manager.get_load_source
        for lo, hi, key in req.load_key_ranges:
            tier = lookup(key, ctx)
            sources[tier] = sources.get(tier, 0) + (hi - lo)
        return sources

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

    def _enable_shared_store_event(self):
        self._require_single_agg("D35_SHARED_STORE_EVENT")
        if (
            os.getenv("D35_IDLE_POLL") != "1"
            or os.getenv("D35_STORE_WAKE") != "1"
            or os.getenv("D35_STORE_HANDOFF") == "1"
        ):
            raise ValueError(
                "D35_SHARED_STORE_EVENT requires idle poll and store wake "
                "with the native deferred store queue"
            )
        self._shared_store_event = True

    def _require_single_agg(self, option):
        extra = self._kv_transfer_config.kv_connector_extra_config
        # The single-copy spec already enforces one local TP4 group, DP/PP=1.
        if not (
            extra.get("direct_mla_single") is True
            and extra.get("d35_family") == "glm53"
            and os.environ.get("D35_ROLE") == "agg"
            and self._vllm_config.speculative_config is None
            and self._vllm_config.cache_config.cache_dtype == "fp8_ds_mla"
        ):
            raise ValueError(f"{option} requires single-copy GLM-5.3 aggregate TP4")

    def _mark_overlap(self, output, meta):
        """Certify reserved pages before dispatch to the pinned MP workers."""
        self._require_single_agg("D35_OVERLAP")
        jobs = meta.load_jobs
        if (
            not jobs
            or not output.total_num_scheduled_tokens
            or output.has_sync_kv_loads
            or any(job.sync for job in jobs.values())
        ):
            return
        # Async destinations are unhashed reservations. Compare against
        # all live model pages, including cached pages from earlier steps.
        pages = set()
        cache = self._kv_cache_manager
        for job in jobs.values():
            ids = job.dst_spec.block_ids.tolist()
            if (
                job.req_id in output.num_scheduled_tokens
                or not ids
                or min(ids) <= 0
                or len(set(ids)) != len(ids)
                or not pages.isdisjoint(ids)
                or not set(ids).issubset(
                    cache.get_blocks(job.req_id).get_unhashed_block_ids()
                )
            ):
                raise RuntimeError("Invalid asynchronous Guard reservation")
            pages.update(ids)
        for rid in output.num_scheduled_tokens:
            if not pages.isdisjoint(cache.get_block_ids(rid)[0]):
                raise RuntimeError("Guard load aliases a scheduled GPU page")
        # The 0.35 MP executor pickles the connector metadata. Keep ordinary,
        # sync, mixed and no-forward steps on the unmodified submission path.
        meta._gd35_async = tuple(jobs)
        if os.environ.get("D35_READERS") == "1":
            # Select one exchange protocol for the entire batch on all ranks.
            # Only copy-only hints can populate a claimed local host slot.
            # Its GPU destination still requires a certificate or an event.
            local = all(j.src_spec.hint is None for j in jobs.values())
            peer = (
                not local
                and os.getenv("D35_PEER_READERS") == "1"
                and os.getenv("D35_N196") == "prefetch"
                and not any(
                    os.getenv(k) for k in ("D35_MOVES", "D35_RETENTION", "D35_ACTIONS")
                )
            )
            meta._gd35_readers = local or peer
            meta._gd35_peer_readers = peer
            # Decide over the entire ordered schedule, never over a rank's
            # subset of keys or the set of claims it happens to have ready.
            if (
                os.getenv("D35_READER_GROUP") == "1"
                and local
                and len(jobs) > 1
                and len(pages) <= 768
                and all(
                    len(getattr(j.src_spec, "keys", ())) == len(j.dst_spec.block_ids)
                    for j in jobs.values()
                )
            ):
                keys = [k for j in jobs.values() for k in j.src_spec.keys]
                if len(set(keys)) == len(keys) == len(pages):
                    meta._gd35_reader_group = tuple(jobs)
            # In a multi-token step a post-graph callback can be tens of
            # milliseconds away. The reservation certificate still applies
            # to the original, pre-forward path. Decide once for all ranks.
            if os.getenv("D35_PREFILL_OVERLAP") == "1":
                meta._gd35_prefill_overlap = any(
                    n > 1 for n in output.num_scheduled_tokens.values()
                )
            shift = int(os.getenv("D35_READER_OFFSET_US", "0"))
            if self._input_gate:
                if (
                    shift
                    or os.getenv("D35_SUBMIT_AFTER") not in ("graph", "sample")
                    or os.getenv("D35_READER_GROUP") == "1"
                    or os.getenv("D35_EARLY_READERS") != "1"
                    or os.getenv("D35_READER_NATIVE") != "1"
                ):
                    raise ValueError(
                        "Input gate requires individual untimed certified native reads"
                    )
                meta._gd35_gate_inputs = all(
                    n == 1 for n in output.num_scheduled_tokens.values()
                )
            if shift:
                if (
                    not 0 < shift <= 8000
                    or os.getenv("D35_SUBMIT_AFTER") != "sample"
                    or os.getenv("D35_READER_GROUP") == "1"
                    or os.getenv("D35_EARLY_READERS") != "1"
                ):
                    raise ValueError(
                        "Reader offset requires individual post-sample restores"
                    )
                if output.num_scheduled_tokens and all(
                    n == 1 for n in output.num_scheduled_tokens.values()
                ):
                    meta._gd35_reader_offset_us = shift

    def handle_preemptions(self, kv_connector_metadata):
        if self._store_handoff_failed:
            raise RuntimeError("Cannot resume a failed Guard store handoff")
        if self._overlap_meta is not None or self._reserved_meta is not None:
            raise RuntimeError("Previous Guard forward has not released its loads")
        if self._previous_exchange is not None:
            # The V2 runner calls this before the next model collective,
            # including CUDA graph replay. Polling may already have drained
            # some jobs. Waiting here neither consumes nor republishes them.
            self.connector_worker.worker.wait(self._previous_exchange)
            self._previous_exchange = None
        # vLLM submits deferred stores and flushes conflicting writes first.
        if (
            self._shared_store_event
            and not kv_connector_metadata.jobs_to_flush
            and len(self.connector_worker._unsubmitted_store_jobs) > 1
        ):
            bridge = self.connector_worker
            try:
                if not bridge._is_store_writer:
                    raise RuntimeError("Deferred stores on a non-writer")
                bridge.worker.submit_deferred_stores(
                    bridge._unsubmitted_store_jobs,
                    super().handle_preemptions,
                    kv_connector_metadata,
                )
            except BaseException:
                # vLLM clears its list only after the last submission. A
                # prefix may already have been deposited when an RPC fails.
                self._store_handoff_failed = True
                bridge._unsubmitted_store_jobs.clear()
                raise
        else:
            super().handle_preemptions(kv_connector_metadata)
        meta = kv_connector_metadata
        ids = getattr(meta, "_gd35_async", None)
        if ids is None:
            return
        # In the V2 runner the scheduler's reservation survives graph
        # dispatch. Keep the store flush above, then launch certified reads
        # at a model callback without appending an event to the model stream.
        phase = os.getenv("D35_SUBMIT_AFTER")
        if phase and getattr(meta, "_gd35_reader_seq", None) is not None:
            if (
                phase not in ("graph", "sample")
                or os.getenv("D35_EARLY_READERS") != "1"
                or not getattr(meta, "_gd35_readers", False)
                or ids != tuple(meta.load_jobs)
                or any(j.sync for j in meta.load_jobs.values())
            ):
                raise RuntimeError("Invalid reserved Guard load batch")
            if getattr(meta, "_gd35_prefill_overlap", False):
                self._dispatch_overlap(meta)
                return
            if getattr(meta, "_gd35_gate_inputs", False):
                # On vLLM 0.35 V2 this stream already contains the forward
                # inputs. Record before the graph. No worker or actor wait.
                import torch

                worker = self.connector_worker.worker
                marker = torch.cuda.Event(blocking=True)
                marker.record(torch.cuda.current_stream(worker.layout.device_index))
                # Keep the CUDA object local to this process even if the
                # scheduler's metadata were ever serialized again.
                worker.input_event = marker
            self._reserved_meta = meta
            return
        self._dispatch_overlap(meta)

    def finish_forward(self):
        super().finish_forward()
        if self._reserved_meta is not None and os.getenv("D35_SUBMIT_AFTER") == "graph":
            self._dispatch_reserved("graph")

    def _dispatch_reserved(self, phase):
        meta = self._reserved_meta
        if meta is not self._connector_metadata or self._overlap_meta is not None:
            raise RuntimeError("Mismatched reserved Guard metadata")
        # Never re-submit a partially issued batch after an error.
        self._reserved_meta = None
        meta._gd35_submit_phase = phase
        self._dispatch_overlap(meta)

    def _dispatch_overlap(self, meta):
        ids = meta._gd35_async
        bridge = self.connector_worker
        worker = bridge.worker
        if (
            not worker.actor.single
            or worker.forward_gate is not None
            or ids != tuple(meta.load_jobs)
            or any(j.sync for j in meta.load_jobs.values())
        ):
            raise RuntimeError("Invalid pre-forward Guard load batch")
        shared = getattr(meta, "_gd35_readers", False)
        worker.use_readers = shared
        if shared and os.getenv("D35_EARLY_READERS") == "1":
            worker.reader_meta = meta
        group = getattr(meta, "_gd35_reader_group", None)
        grouped = group and getattr(meta, "_gd35_reader_seq", None) is not None
        if not shared:
            worker.forward_gate = ForwardGate()
        try:
            if grouped:
                if (
                    worker.reader_meta is not meta
                    or group != ids
                    or getattr(meta, "_gd35_peer_readers", False)
                    or any(j.src_spec.hint is not None for j in meta.load_jobs.values())
                ):
                    raise RuntimeError("Invalid grouped Guard restore")
                worker.reader_group = []
            bridge.start_kv_transfers(meta)
            if grouped:
                worker.submit_reader_group(group)
        except BaseException:
            worker.cancel_overlap()
            raise
        finally:
            worker.use_readers = False
            worker.reader_meta = None
            worker.input_event = None
            if grouped:
                worker.reader_group = None
        self._overlap_meta = meta

    def wait_for_save(self):
        """Submit this step's deferred stores after sampling on the V2 runner."""
        if self._store_handoff_failed:
            raise RuntimeError("Cannot resume a failed Guard store handoff")
        meta = self._connector_metadata
        if (
            os.getenv("D35_STORE_HANDOFF") != "1"
            or not meta.store_jobs
            or self._previous_exchange is not None
        ):
            # The next-step NCCL fence, if present, still precedes all stores.
            return super().wait_for_save()
        self._require_single_agg("D35_STORE_HANDOFF")
        bridge = self.connector_worker
        worker = bridge.worker
        if (
            not worker.actor.single
            or not bridge._is_store_writer
            or bridge._unsubmitted_store_jobs
            or worker.store_ready is not None
            or worker.forward_gate is not None
            or self._overlap_meta is not None
            or getattr(meta, "_gd35_stores_submitted", False)
        ):
            raise RuntimeError("Invalid Guard store handoff")

        import torch

        # vLLM already popped stores requiring an immediate flush in pre_forward.
        # Use its normal queue and submit loop for the rest. Empty metadata
        # prevents a second flush or load submission. Future reuse still calls
        # worker.wait on the original job IDs, even for cancelled requests.
        try:
            super().wait_for_save()
            event = torch.cuda.Event()
            event.record(torch.cuda.current_stream(worker.layout.device_index))
            worker.store_ready = event
            super().handle_preemptions(
                type(meta)(load_jobs={}, store_jobs={}, jobs_to_flush=None)
            )
            meta._gd35_stores_submitted = True
        except BaseException:
            # A partial batch remains owned by the actor until quiescence.
            # Never retry it or manufacture acknowledgements on teardown.
            self._store_handoff_failed = True
            bridge._unsubmitted_store_jobs.clear()
            raise
        finally:
            worker.store_ready = None

    def start_load_kv(self, forward_context, **kwargs) -> None:
        meta = self._connector_metadata
        jobs = meta.load_jobs
        if self._reserved_meta is not None:
            # This is also the fallback for a runner with no graph callback.
            self._dispatch_reserved("sample")
        if self._overlap_meta is not None:
            import torch

            worker = self.connector_worker.worker
            try:
                if meta is not self._overlap_meta or tuple(jobs) != meta._gd35_async:
                    raise RuntimeError("Mismatched Guard post-forward metadata")
                if getattr(meta, "_gd35_readers", False):
                    # No model collective: let vLLM poll completions normally.
                    # The worker reports a load only after its CPU barrier.
                    return
                # In vLLM 0.35's V2 GPU runner this follows forward and sampling.
                # Native reads may finish early, but NCCL must follow the model.
                worker.forward_gate.record(
                    torch.cuda.Event(),
                    torch.cuda.current_stream(worker.layout.device_index),
                )
            except BaseException:
                worker.cancel_overlap()
                raise
            finally:
                self._overlap_meta = None
            worker.forward_gate = None
            worker.actor.wakeup.set()
            if os.environ.get("D35_NEXT_FENCE") == "1":
                self._previous_exchange = set(jobs)
                return
        else:
            if getattr(meta, "_gd35_async", None) is not None:
                raise RuntimeError("Missing pre-forward submission or repeated release")
            super().start_load_kv(forward_context, **kwargs)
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
        if meta is not None and os.environ.get("D35_OVERLAP") == "1":
            self._mark_overlap(scheduler_output, meta)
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
