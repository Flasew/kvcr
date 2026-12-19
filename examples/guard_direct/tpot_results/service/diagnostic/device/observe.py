# SPDX-License-Identifier: Apache-2.0
"""Append to both isolated worker sitecustomize files for diagnostic runs only."""

import os as _dp_os


# Comparing source files at startup prevents silent boundary drift.
_DP_SOURCE = {
    "vllm.v1.worker.gpu_worker": (
        "9dd2f01600643b2d2fbde827113539787998082c7981b2c5aef32fc0a96c159a",
    ),
    "vllm.v1.worker.gpu.model_runner": (
        "8ee0bbf9fbb00e62274df713bab8a926cbf7af42a0081e81d5c02e05e1a49692",
    ),
    "vllm.v1.worker.gpu.cudagraph_utils": (
        "26043b8d291d103847415aa7085c98efc5426c59131ec48c0484dab0c60e12fe",
    ),
}


def _dp_check(condition, message):
    if not condition:
        raise RuntimeError(message)


def _dp_sources(worker):
    import hashlib
    import sys
    from importlib.metadata import version
    from pathlib import Path

    _dp_check(version("vllm") == "0.35.0", "vLLM version")
    _dp_check(
        type(worker.model_runner)
        is sys.modules["vllm.v1.worker.gpu.model_runner"].GPUModelRunner,
        "V2 GPU runner",
    )
    _dp_check(
        type(worker.model_runner.cudagraph_manager)
        is sys.modules["vllm.v1.worker.gpu.cudagraph_utils"].ModelCudaGraphManager,
        "V2 graph manager",
    )
    config = worker.parallel_config
    _dp_check(
        config.tensor_parallel_size == 4
        and config.pipeline_parallel_size == config.data_parallel_size == 1
        and 0 <= worker.rank < 4,
        "TP4 only",
    )
    found = {}
    for mod, allowed in _DP_SOURCE.items():
        digest = hashlib.sha256(
            Path(sys.modules[mod].__file__).read_bytes()
        ).hexdigest()
        _dp_check(digest in allowed, mod + " " + digest)
        found[mod] = digest
    return found


def _dp_signature(items):
    # Run only when triggered by the post-client marker.
    import hashlib
    import json

    return hashlib.sha256(
        json.dumps(sorted(items), separators=(",", ":")).encode()
    ).hexdigest()


class _DeviceProbe:
    """Capture event pairs on one model stream. No CUDA waits on model calls."""

    def __init__(self, worker, cuda, directory, sources, *, capacity=512):
        import time
        import threading

        self.now = time.monotonic_ns
        self.rank = worker.rank
        self.sources = sources
        self.device = worker.device
        self.directory = directory
        self.cuda = cuda
        self.stream = cuda.current_stream()
        _dp_check(self.stream.device == self.device, "GPU mismatch")
        _dp_check(not cuda.is_current_stream_capturing(), "unexpected CUDA capture")
        self.thread = threading.get_ident
        self.owner = self.thread()
        self.records = []
        self.active = None
        self.idle_calls = 0
        self.error = None
        self.sealed = False
        self.events = []
        # Materialize CUDA handles before live requests. No event marked during
        # serving is recorded again, including on a long or invalid trace.
        for _ in range(capacity):
            bank = [cuda.Event(enable_timing=True) for _ in range(4)]
            for event in bank:
                event.record(self.stream)
            self.events.append(bank)
        self.installed_ns = self.now()

    def _stamp(self, index, marker):
        stream = self.cuda.current_stream()
        _dp_check(
            self.thread() == self.owner
            and self.stream.cuda_stream == stream.cuda_stream
            and self.stream.device == stream.device,
            "model stream or worker thread changed",
        )
        self.events[index][marker].record(stream)
        return self.now()

    def begin(self, output):
        _dp_check(self.active is None, "missing sample")
        n = output.total_num_scheduled_tokens
        if n == 0:
            self.idle_calls += 1
            return
        _dp_check(not self.sealed, "step after export")
        i = len(self.records)
        _dp_check(i < len(self.events), "event capacity")
        host = self._stamp(i, 0)
        self.active = {
            "begin_ns": host,
            "total": n,
            "items": tuple(output.num_scheduled_tokens.items()),
        }

    def graph_begin(self, desc):
        # Ignore warmup calls outside a real nonempty execute_model.
        if self.active is None:
            return
        _dp_check("graph_begin_ns" not in self.active, "two full replays")
        self.active["padded"] = desc.num_tokens
        self.active["graph_begin_ns"] = self._stamp(len(self.records), 1)

    def graph_end(self):
        if self.active is not None:
            self.active["graph_end_ns"] = self._stamp(len(self.records), 2)

    def end(self):
        _dp_check(self.active is not None, "sample without execution")
        self.active["end_ns"] = self._stamp(len(self.records), 3)
        self.records.append(self.active)
        self.active = None

    def export(self):
        """Read timings only after host trigger and last event readiness."""
        _dp_check(self.error is None and not self.sealed, "invalid or duplicate export")
        n = len(self.records)
        if not n or self.active is not None or not self.events[n - 1][3].query():
            return None
        self.sealed = True
        output = []
        for i, raw in enumerate(self.records):
            start, before, after, stop = self.events[i]
            row = {k: v for k, v in raw.items() if k != "items"}
            row["seq"] = i + 1
            row["requests"] = len(raw["items"])
            row["signature"] = _dp_signature(raw["items"])
            row["step_ms"] = start.elapsed_time(stop)
            if i:
                previous = self.events[i - 1]
                row["between_steps_ms"] = previous[3].elapsed_time(start)
            if "graph_begin_ns" in raw:
                row["before_graph_ms"] = start.elapsed_time(before)
                row["graph_ms"] = before.elapsed_time(after)
                row["after_graph_ms"] = after.elapsed_time(stop)
                if i and "graph_end_ns" in self.records[i - 1]:
                    row["between_graphs_ms"] = previous[2].elapsed_time(before)
            output.append(row)
        _dp_check(
            len(self.records) == n and self.active is None and self.error is None,
            "trace changed during export",
        )
        return {
            "schema": 1,
            "rank": self.rank,
            "pid": _dp_os.getpid(),
            "sources": self.sources,
            "installed_ns": self.installed_ns,
            "export_ns": self.now(),
            "idle_calls": self.idle_calls,
            "rows": output,
        }

    def fail(self, exc):
        if self.error is not None:
            return
        self.error = str(exc)
        print("D35_DEVICE_ERROR", self.rank, type(exc).__name__, self.error, flush=True)

    def guarded(self, fn, *args):
        # Propagate application exceptions normally. Observer exceptions only
        # invalidate these measurements, never rerun a worker method.
        if self.error is None:
            try:
                fn(*args)
            except Exception as exc:
                self.fail(exc)

    def write_on_trigger(self):
        import json
        import time

        trigger = self.directory / "device-export.request"
        while self.error is None and not trigger.exists():
            time.sleep(0.5)
        if self.error is not None:
            return
        with self.cuda.device(self.device):
            for _ in range(60):
                result = self.export()
                if result is not None:
                    file = self.directory / f"device-rank-{self.rank}.json"
                    tmp = file.with_suffix(".partial")
                    with tmp.open("x") as f:
                        json.dump(result, f, separators=(",", ":"), allow_nan=False)
                    # Never replace another rank/process record.
                    _dp_os.link(tmp, file)
                    tmp.unlink()
                    return
                time.sleep(0.05)
            raise RuntimeError("stream did not finish after export trigger")

    def wrap(self, worker):
        from functools import wraps
        import threading

        manager = worker.model_runner.cudagraph_manager
        original_execute = worker.execute_model
        original_sample = worker.sample_tokens
        original_replay = manager.run_fullgraph

        @wraps(original_execute)
        def execute(scheduler_output):
            self.guarded(self.begin, scheduler_output)
            return original_execute(scheduler_output)

        @wraps(original_sample)
        def sample(grammar_output):
            result = original_sample(grammar_output)
            self.guarded(self.end)
            return result

        @wraps(original_replay)
        def replay(desc):
            self.guarded(self.graph_begin, desc)
            result = original_replay(desc)
            self.guarded(self.graph_end)
            return result

        worker.execute_model = execute
        worker.sample_tokens = sample
        manager.run_fullgraph = replay
        threading.Thread(
            target=self.guarded,
            args=(self.write_on_trigger,),
            name="d35-device-export",
            daemon=True,
        ).start()


def _dp_arm(module):
    from functools import wraps
    from pathlib import Path

    cls = module.Worker
    original = cls.compile_or_warm_up_model
    directory = Path(__file__).resolve().parent

    @wraps(original)
    def compile_or_warm_up_model(worker):
        result = original(worker)
        try:
            _dp_check(not hasattr(worker, "_d35_device_probe"), "repeat warmup")
            observer = _DeviceProbe(
                worker, module.torch.cuda, directory, _dp_sources(worker)
            )
            worker._d35_device_probe = observer
            observer.wrap(worker)
            print(f"D35_DEVICE_ARMED {worker.rank} {_dp_os.getpid()}", flush=True)
        except Exception as exc:
            print("D35_DEVICE_ERROR", type(exc).__name__, str(exc), flush=True)
        return result

    cls.compile_or_warm_up_model = compile_or_warm_up_model


def _dp_install():
    import sys
    from importlib import machinery

    target = "vllm.v1.worker.gpu_worker"

    class Finder:
        def find_spec(self, fullname, path=None, target_module=None):
            if fullname != target:
                return None
            spec = machinery.PathFinder.find_spec(fullname, path)
            if spec is None or not getattr(spec.loader, "exec_module", None):
                return None
            original = spec.loader.exec_module

            def execute(module):
                original(module)
                if self in sys.meta_path:
                    sys.meta_path.remove(self)
                try:
                    _dp_arm(module)
                except Exception as exc:
                    print("D35_DEVICE_ERROR", type(exc).__name__, str(exc), flush=True)

            spec.loader.exec_module = execute
            return spec

    if target in sys.modules:
        _dp_arm(sys.modules[target])
    else:
        sys.meta_path.insert(sys.meta_path.index(machinery.PathFinder), Finder())


if _dp_os.getenv("D35_DEVICE_OBSERVER") == "1":
    try:
        _dp_install()
    except Exception as _dp_exc:
        print("D35_DEVICE_ERROR", type(_dp_exc).__name__, str(_dp_exc), flush=True)
