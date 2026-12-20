# SPDX-License-Identifier: Apache-2.0
"""Pre-service diagnostic only. No real requests or KV claims are present."""


def _shape_test(worker, directory, sources):
    import hashlib
    import json
    import time
    from unittest.mock import patch

    import torch
    from vllm.v1.worker.gpu.input_batch import InputBatch

    runner = worker.model_runner
    manager = runner.cudagraph_manager
    original = manager.run_fullgraph
    make = InputBatch.make_dummy
    device = worker.device
    stream = torch.cuda.current_stream(device)
    copy = torch.cuda.Stream(device=device)
    rows = []
    # Include a short history, a long history, width 1 and representative widths.
    schedule = [(8, 4095), (1, 16383), (4, 16383), (8, 16383), (10, 16383), (12, 16383)]
    size = 32 * 3452528
    iters = 12
    result = {
        "sources": sources,
        "rank": int(worker.rank),
        "bytes_per_burst": size,
        "bursts": 8,
        "rounds": iters,
        "rows": rows,
        "schedule": schedule,
        "blocks": int(runner.kv_cache_config.num_blocks),
    }
    assert len(runner.kv_caches) > 0 and runner.speculator is None
    with torch.inference_mode(), runner.eplb.suppress():
        # Isolated scratch, independent of model and KV buffers.
        host = torch.full((size,), 73, dtype=torch.uint8, device="cpu", pin_memory=True)
        scratch = torch.empty_like(host, device=device)
        scratch.copy_(host, non_blocking=True)
        for cache in runner.kv_caches:
            cache.zero_()
        torch.cuda.synchronize(device)
        stats = []

        def seeded(*args, **kwargs):
            kwargs["is_padding"] = False
            b = make(*args, **kwargs)
            assert b.num_reqs == width and b.num_tokens == width
            b.input_ids.copy_(ids)
            return b

        def replay(desc):
            assert desc.num_tokens == width
            begin = time.monotonic_ns()
            for _ in range(4):
                out = original(desc)
            # Snapshot is taken outside all timed windows.
            initial = out.clone()
            events = []

            def marker():
                return torch.cuda.Event(enable_timing=True)

            for mode in (0, 1, 1, 0) if index % 2 == 0 else (1, 0, 0, 1):
                for i in range(iters):
                    events.append((mode, i, marker(), marker(), marker(), marker()))
            for _, _, a, b, c, d in events:
                for event in (a, b, c, d):
                    event.record(stream)
            stream.synchronize()
            for mode, i, a, b, c, d in events:
                a.record(stream)
                out = original(desc)
                b.record(stream)
                # Queue eight synthetic host-to-device copies alongside the graph.
                # A stream dependency joins the private buffer before the next step.
                if mode:
                    copy.wait_event(a)
                    with torch.cuda.stream(copy):
                        c.record(copy)
                        for _ in range(8):
                            scratch.copy_(host, non_blocking=True)
                        d.record(copy)
                    stream.wait_event(d)
            stream.synchronize()

            def signature(x):
                return hashlib.sha256(
                    x.contiguous().view(torch.uint8).cpu().numpy().tobytes()
                ).hexdigest()

            first = signature(initial)
            last = signature(out)
            assert torch.isfinite(out).all().item()
            assert torch.any(out != 0).item()
            assert torch.equal(ids, runner.input_buffers.input_ids[:width])
            assert torch.all(
                runner.input_buffers.seq_lens[:width] == context + 1
            ).item()
            for j, (mode, i, a, b, c, d) in enumerate(events):
                rows.append(
                    {
                        "shape": index,
                        "width": width,
                        "context": context,
                        "phase": j // iters,
                        "iteration": i,
                        "dma": mode,
                        "graph_ms": a.elapsed_time(b),
                        "offset_ms": a.elapsed_time(c) if mode else None,
                        "dma_ms": c.elapsed_time(d) if mode else None,
                    }
                )
            stats.append(
                {
                    "shape": index,
                    "first": first,
                    "last": last,
                    "input": signature(ids),
                    "elapsed_ns": time.monotonic_ns() - begin,
                }
            )
            return out

        with (
            patch.object(InputBatch, "make_dummy", staticmethod(seeded)),
            patch.object(manager, "run_fullgraph", replay),
        ):
            for index, (width, context) in enumerate(schedule):
                ids = torch.tensor(
                    [13 + ((k + 1) * 7907) % 49007 for k in range(width)],
                    device=device,
                    dtype=runner.input_buffers.input_ids.dtype,
                )
                runner._dummy_run(width, uniform_decode=True, context_len=context)
                assert len(stats) == index + 1
        # Read back the disjoint copy destination only after all measurements.
        assert torch.equal(scratch.cpu(), host)
        result["stats"] = stats
        result["post_check"] = True
        (directory / f"shape-rank-{worker.rank}.json").write_text(
            json.dumps(result) + "\n"
        )
        print("SHAPE_OK", worker.rank, len(rows), flush=True)
