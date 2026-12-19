# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Append this file to the isolated sitecustomize.py in a diagnostic launch.
# Both arms require D35_DISPATCH_OBSERVER=1. This module is passive by default.


def _kvcr_install_dispatch_observer():
    import os

    if os.environ.get("D35_DISPATCH_OBSERVER") != "1":
        return
    import atexit
    import sys
    import threading
    import time
    from importlib import machinery

    monitor = getattr(sys, "monitoring", None)
    if monitor is None:
        print("DISPATCH_UNAVAILABLE no local monitor", file=sys.stderr)
        return
    target = {
        "dynamo.vllm.handlers": {
            "DecodeWorkerHandler.generate": "handler",
            "DecodeWorkerHandler._generate_token_mode": "tokens",
            "BaseWorkerHandler.generate_tokens": "generate",
        },
        "vllm.v1.engine.async_llm": {
            "AsyncLLM.add_request": "request",
            "AsyncLLM.get_supported_tasks": "cached_tasks",
            "AsyncLLM._add_request": "enqueue",
        },
        "vllm.v1.engine.core_client": {
            "AsyncMPClient.get_supported_tasks_async": "task_rpc",
            "AsyncMPClient.add_request_async": "send",
        },
        "vllm.v1.engine.input_processor": {
            "InputProcessor.process_inputs_async": "inputs",
            "InputProcessor.process_inputs": "render",
        },
        "vllm.v1.engine.core": {
            "EngineCore.get_supported_tasks": "task_server",
            "EngineCore.preprocess_add_request": "prepare",
            "EngineCore.add_request": "accept",
        },
        "vllm.v1.executor.abstract": {
            "Executor.supported_tasks": "task_tp",
        },
    }
    # 0, 1, 2 and 5 are reserved for debuggers, coverage, profilers and
    # optimizers. Leave all previously registered tools untouched.
    tool = next((k for k in (3, 4) if monitor.get_tool(k) is None), None)
    if tool is None:
        print("DISPATCH_UNAVAILABLE no tool slot", file=sys.stderr)
        return
    monitor.use_tool_id(tool, "kvcr-cold-dispatch")
    start_only = {"handler", "tokens", "generate", "request"}
    correlated = {
        "tokens",
        "generate",
        "request",
        "enqueue",
        "send",
        "inputs",
        "render",
        "prepare",
        "accept",
    }
    active = {}
    events = []
    registered = []
    errors = []
    root = os.path.dirname(os.path.abspath(__file__))
    pid = os.getpid()
    anchor = None
    done = False
    mono = time.monotonic_ns
    cpu = time.thread_time_ns
    tid = threading.get_native_id
    local_events = monitor.events
    disabled = monitor.DISABLE

    def child():
        nonlocal pid, anchor, done
        pid = os.getpid()
        anchor = None
        done = False
        events.clear()

    os.register_at_fork(after_in_child=child)

    def flush():
        nonlocal done
        if done or not events:
            return
        done = True
        try:
            path = os.path.join(root, f"dispatch-{pid}.csv")
            with open(path, "x", encoding="ascii") as f:
                f.write("ns,thread_ns,tid,tag,edge,request\n")
                f.writelines(",".join(map(str, row)) + "\n" for row in events)
                f.write("# armed " + ",".join(sorted(registered)) + "\n")
                f.writelines("# error " + message + "\n" for message in errors)
        except Exception as exc:  # noqa: BLE001 - probe failures must not fail service
            print("DISPATCH_UNAVAILABLE", type(exc).__name__, file=sys.stderr)
        events.clear()

    atexit.register(flush)

    def mark(code, edge):
        nonlocal anchor
        if done:
            return disabled
        now = mono()
        try:
            label = active[code]
            # The executor may be inspected before serving. Arm the time
            # limit only when an actual generation request reaches Python.
            if anchor is None and label in (
                "handler",
                "tokens",
                "request",
                "prepare",
                "accept",
            ):
                anchor = now
            if (
                len(events) >= 4096
                or anchor is not None
                and now - anchor >= 250_000_000
            ):
                flush()
                return disabled
            stamp = cpu()
            rid = ""
            if label in correlated:
                loc = sys._getframe(2).f_locals
                raw = loc.get("request_id")
                if raw is None and label in ("enqueue", "send", "prepare", "accept"):
                    raw = getattr(loc.get("request"), "request_id", None)
                if type(raw) is str:
                    prefix = raw.removeprefix("cmpl-")[:36]
                    if (
                        len(prefix) == 36
                        and prefix[8] == prefix[13] == prefix[18] == prefix[23] == "-"
                        and prefix.replace("-", "").isalnum()
                        and prefix.isascii()
                    ):
                        rid = prefix
            events.append((now, stamp, tid(), label, edge, rid))
        except Exception as exc:  # noqa: BLE001 - probe failures must not fail service
            errors.append(type(exc).__name__)
            return disabled
        return None

    def on_start(code, offset):
        return mark(code, "in")

    def on_return(code, offset, result):
        return mark(code, "out")

    monitor.register_callback(tool, local_events.PY_START, on_start)
    monitor.register_callback(tool, local_events.PY_RETURN, on_return)

    def arm(module, wanted):
        # Inspect class dictionaries directly. Never invoke descriptors,
        # cached properties, model logic or request handling.
        for name, label in wanted.items():
            cls, method = name.split(".")
            obj = getattr(module, cls, None)
            member = None if obj is None else vars(obj).get(method)
            if label == "task_tp" and member is not None:
                member = getattr(member, "func", None)
            code = getattr(member, "__code__", None)
            if code is None or code.co_qualname != name:
                errors.append("unavailable " + name)
                continue
            active[code] = label
            mask = local_events.PY_START
            if label not in start_only:
                mask |= local_events.PY_RETURN
            monitor.set_local_events(tool, code, mask)
            registered.append(label)

    class Finder:
        def find_spec(self, fullname, path=None, target_module=None):
            if fullname not in target:
                return None
            spec = machinery.PathFinder.find_spec(fullname, path, target_module)
            if spec is None or not isinstance(spec.loader, machinery.SourceFileLoader):
                errors.append("unsupported loader " + fullname)
                return spec
            loader = spec.loader
            run = loader.exec_module
            selected = target.pop(fullname)

            def execute(module):
                del loader.exec_module
                run(module)
                try:
                    arm(module, selected)
                    if not target and self in sys.meta_path:
                        sys.meta_path.remove(self)
                except Exception as exc:  # noqa: BLE001 - probe failures must not fail service
                    errors.append("install " + type(exc).__name__)

            loader.exec_module = execute
            return spec

    for fullname in list(target):
        if fullname in sys.modules:
            arm(sys.modules[fullname], target.pop(fullname))
    if target:
        sys.meta_path.insert(sys.meta_path.index(machinery.PathFinder), Finder())


try:
    _kvcr_install_dispatch_observer()
except Exception as _dispatch_err:  # noqa: BLE001 - optional diagnostic
    print("DISPATCH_UNAVAILABLE", type(_dispatch_err).__name__, flush=True)
