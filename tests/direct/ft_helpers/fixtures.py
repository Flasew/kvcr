# SPDX-License-Identifier: Apache-2.0
"""Local KVCR test helpers. No dependency on the upstream test suite."""

import random
import time
from pathlib import Path

from kvcr.hints.hint_types import KvHintsEnvelope, _HintAction


def _wait_until(predicate, *, timeout):
    until = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= until:
            raise AssertionError(f"KVCR did not make progress in {timeout} s")
        time.sleep(0.001)


def free_port(count):
    """Choose a candidate below the ephemeral range. Caller probes the range."""
    try:
        limit = int(
            Path("/proc/sys/net/ipv4/ip_local_port_range").read_text().split()[0]
        )
    except (OSError, ValueError, IndexError):
        limit = 32768
    return random.randint(max(1024, limit // 2), limit - count)


def _router_hint(endpoint, hashes, message_id):
    action = _HintAction(
        "fetch",
        "kv.fetch",
        "1.0",
        {
            "source_control_endpoint": endpoint,
            "block_hashes": list(hashes),
        },
    )
    return KvHintsEnvelope("0.1", message_id, [action])
