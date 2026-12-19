# Does loading the exception translator delay the first request?

This is a CPU-tested experiment for the GLM-5.3 aggregate service. No live effect has been measured. The shared cold prompt compute reference for two TP4 GB200 replicas is 57,171 positions/s.

## Motivation

The first call to `DecodeWorkerHandler.generate` entered token mode after 16.95 and 33.51 ms on the two Guard workers in 72r. The matched Mooncake values in 72z were 13.15 and 5.39 ms. Each call consumed 0.84–0.94 ms of thread CPU. The next 60 calls in those initial bursts each took less than 0.058 ms. This interval precedes vLLM capability lookup, scheduler admission and any request-triggered KV exchange.

The pinned Dynamo handler calls a synchronous wrapper that imports `_translate_vllm_client_errors` from `.errors` before advancing the token generator. This is a plausible place for an initial wait. Existing data cannot distinguish that import from other work inside the same interval. Even a measured import delay could include waiting for file access, the GIL or CPU scheduling. The measurements here cannot separate those causes.

## Intervention

[stage.py](stage.py) creates a private Python overlay outside the installed wheel. It verifies the SHA-256 digests of both source files and the uniqueness of each source anchor. It links already compiled dependency bytecode, including the translator if present, while excluding stale handler bytecode. Each worker launch uses a fresh overlay. The control and treatment have the same directory structure.

* `observe` timestamps the existing import on its first call and checks the module cache before and after the import. It also measures an empty constructor region.
* `early-observe` adds the same import at the end of `DecodeWorkerHandler.__init__`, after the base class initializes. It retains the request-side import and reports how much time moved into construction. Optional SDK discovery stays lazy.
* `control` serves the original handler with no timers.
* `early` adds only the constructor import. The hot request path, exception conversion and responses stay unchanged. A missing dependency would now fail during worker setup.

The observer emits one line after the first generated chunk. Its clocks and logging can change latency. Keep diagnostic measurements separate from throughput and TTFT results. No generated request or model warmup is needed.

## Run locally

From this folder run `python3 -B test_lazy.py`. The test finds the local Dynamo sources used for this campaign. For another checkout, set `D35_LAZY_ROOT` to its `components/src` directory. The test uses real hash-checked constructor, wrapper and generator code with inert engine dependencies and a mock delayed translator. It checks the timing and thread joins, return values, first-token notification, error propagation, preserved bytecode and refusal of unexpected source versions. It does not exercise the actual SDK, serving runtime or hardware.

## Integrate into a new live experiment

1. Start a separate case namespace and freeze the mode, script digests, parent deployment, two hosts, order and fresh clients. Use the original bounded wait, hints, router, concurrency, 217-request trace and per-rank 10 GiB HBM / 8 GiB host KV. Apply **the same import mode** to Guard and Mooncake within each matched pair. Balance stack order and mode order across repetitions. Retain normal source, rank, owner, output and scheduler checks.
2. Set `WORKDIR` to the worker root containing the dynamic package. Before starting the service, stage the script on each worker and run the following with a fresh case label and one of the four modes. The output directory must be new, private and outside the collected worker tree. Record the returned digests in the run manifest. Do not archive the overlay or follow its symlinks.

   ```sh
   python3 -B stage.py ${WORKDIR}/dynamic "${WORKDIR}/lazy-$label" "$mode"
   ```
3. In the private **worker** configuration only, insert `${WORKDIR}/lazy-$label` immediately before `${WORKDIR}/dynamic` in `PYTHONPATH`. Keep the existing paired directory first, with `PYTHONDONTWRITEBYTECODE=1`. Preserve the original frontend and client. Confirm that the resolved handler path points to the private copy and that its bytes match the recorded overlay SHA-256. To roll back, launch with the original environment.
4. For the two observed modes include [the dispatcher observer](../observe.py) after the usual GC probe in the paired worker's `sitecustomize.py`, and enable `D35_DISPATCH_OBSERVER=1` for both stacks. Collect the worker directories normally. Run the original dispatcher audit on each arm, then run `python3 -B audit.py "$mode" "$worker0" "$worker1"` locally. One receipt per worker must bracket the import inside the first same-thread handler-to-token interval. Compare the constructor, import, remaining handler time and first scheduler step. Report a pre-existing cache hit as such.
5. If the import explains a material part of the first interval, compare `control` and `early` with **all dispatch probes removed**. Preserve the shared GC configuration. Report constructor/readiness time separately from cold request service, total replay throughput and send/ready TTFT. Count every pair. A lower first-step time alone cannot establish an improvement in steady TPOT.
