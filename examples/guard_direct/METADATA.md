<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Optional metadata controls for aggregate Guard

These two experiments target scheduler and actor CPU time in the
[GLM-5.3 aggregate profile](AGGREGATE.md). Both default to off. Use the
same build and switches on the scheduler and all four TP ranks of each
replica. Start fresh engines when changing either switch.

The comparison uses vLLM 0.35.0, one 64-token cache group, single-copy
MLA, the low-byte owner mapping and copy-only prefetch hints. In the
existing bounded profile with `D35_SKIP_STORES=1`, `D35_IDLE_STORE=1`
and `D35_BOUNDED_DRAIN=1`, add either or both settings to each Guard
worker launch environment.

```bash
export D35_COMPACT_READY=1
export D35_QUIET_POLL=1
```

The controls leave KV capacity, the router, the bounded wait scheduler,
the transfer path and the store completion fences unchanged. Both can
operate with the [native restore controls](RESTORE.md).

## Compress all-local replies

A probe spanning 256 keys can return the same local HIT status hundreds
of times. Each actor still queries all its keys and reads the observations.
When every key on that rank has a local HIT and every observation is empty,
`D35_COMPACT_READY` sends one count in place of the repeated vector. The
scheduler checks each count against its original owner assignments. It
requires replies from all ranks, including those with no assigned keys.

A miss, pending transfer, remote status or observation keeps that rank on
the existing wire format. A mixed response is expanded before the regular
proof checks. Inventory messages, statistics and errors still travel on the
sequenced channel. The transfer must still acquire its own valid claim.

## Suppress an empty poll

Every standalone metadata poll wakes four actors. `D35_QUIET_POLL` can
skip one such poll on a decode step with no store candidate. The handler
checks live vLLM job IDs, reset fences, load and flush tables **before**
vLLM clears them. The manager consumes this permission once. Arrivals,
preemptions, pending work, buffered messages and the post-store barrier
still require normal polling.

Each actor holds an exclusive lock on a one-byte notice in its engine's
private IPC directory. It marks the notice dirty before queuing inventory.
Only a successful reply send with no remaining work can clear it. The
scheduler checks all four files and locks. A missing, malformed or stale
notice restores ordinary polling. A writer failure releases its lock.
Use a fresh local directory per engine. An existing writer file prevents
startup. The launcher creates a new directory for each run.

A new publication can arrive just after the scheduler samples a rank.
It remains queued. The next eligible poll transfers it in order. A 50 ms
heartbeat is checked on scheduler steps. If the scheduler stops stepping,
this gives no wall-clock delivery guarantee. This optimization depends on
vLLM 0.35.0 and the specific KVCR progress and inventory implementation.

## Verify activation

Check each Guard replica separately. With both switches enabled, expect
four `DIRECT_METADATA <rank> 1 1` markers. The two values indicate an open
notice writer and an enabled compact encoder. At shutdown check both lines.

* `DIRECT_QUIET_POLL <skipped> <sent>` counts standalone polls only.
  Skips cannot exceed the step count in `DIRECT_IDLE_STORE skipped`.
* `DIRECT_COMPACT_READY <queries> <rank_replies> <keys>` counts fully
  compressed queries and then all compressed nonempty rank replies and
  their keys. A partially compressed query contributes only to the latter
  two counters.

A zero count can reflect a workload that never met the conditions. Compare
service time, tail latency, successful delivery and output agreement with
matched full replays before drawing a performance conclusion.

## Run CPU tests

Run from the repository root with the [Direct Guard dependencies](README.md).
Set `VLLM_SOURCE_ROOT` to the directory containing the vLLM 0.35.0 source
package if that version is not installed.

```bash
python3 -B examples/guard_direct/check_compact_ready.py -v
python3 -B examples/guard_direct/check_quiet_poll.py -v
```

These checks use synthetic TP4 channels, CPU buffers, real KVCR inventory
and local file locks with a fake NIXL agent. They cover mixed replies,
invalid counts, stale proofs, reordered replies, eviction, inherited
store barriers, actor loss and write failures. They do not time GPU work.
