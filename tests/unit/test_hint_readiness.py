# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from kvcr.hints.readiness import RequestReadiness, merge_evidence


def test_cached_request_scope_and_source_replacement():
    def fetch(key, **kw):
        payload = dict(source_control_endpoint="tcp://peer:1", block_hashes=[key], **kw)
        return dict(
            action_id=str(key),
            action_type="kv.fetch",
            action_version="1.0",
            payload=payload,
        )

    hint = dict(
        protocol_version="0.1",
        message_id="m",
        actions=[fetch(1), fetch(2), fetch(3, no_retain="bad")],
    )
    scope = RequestReadiness.from_hint(hint, 32)
    assert scope and [scope.allows(k) for k in (1, 2, 3)] == [False, True, False]
    a = dict(
        status="FETCHABLE",
        request_generation="r",
        source_endpoint="tcp://peer:1",
        source_incarnation="a",
        source_progress_epoch=1,
        residency_generation=1,
        observed_at_monotonic=1.0,
        valid_until_monotonic=5.0,
    )
    b = dict(a, source_incarnation="b", valid_until_monotonic=4.0)

    def check(parts, now=3.0):
        evidence = merge_evidence("FETCHABLE", parts, sharded=True)
        return scope.deadline(
            "FETCHABLE", evidence, owner=None, width=2, now=now, max_age=5.0
        )

    assert check([a, None]) is None
    assert check([a, b]) == 4.0
    assert check([a, b], now=4.0) is None
    assert scope.revision == 0
    replacement = dict(b, source_incarnation="c", observed_at_monotonic=2.0)
    assert check([a, replacement]) == 4.0
    assert scope.revision == 1
    assert check([a, b]) is None
    with pytest.raises(ValueError, match="source differs"):
        check([a, dict(b, source_endpoint="tcp://other:2")])
    with pytest.raises(ValueError, match="clock"):
        check([a, dict(b, observed_at_monotonic=float("nan"))])
