# SPDX-License-Identifier: Apache-2.0
"""Specialized local LRU must preserve hints, claims and the recovery mirror."""

import ctypes

import pytest
from _kvcr_test_utils import (
    FakeNixlAgent,
    _buffer_region,
    _mem_descriptor,
    _new_local_kvcr,
    _poll_until,
)

from kvcr.policy import LRUPolicy
from kvcr.service.recovery_journal import _attach_journal, _RecoveryMirror
from kvcr.types import BlockKey, PlacementAction


def _exercise(monkeypatch, value, *, policy=None, stamp=1234.0):
    if value is None:
        monkeypatch.delenv("KVCR_COMPACT_LRU", raising=False)
    else:
        monkeypatch.setenv("KVCR_COMPACT_LRU", value)
    source = ctypes.create_string_buffer(
        b"a" * 16 + b"b" * 16 + b"c" * 16 + b"d" * 16, 64
    )
    local = ctypes.create_string_buffer(48)
    agent = FakeNixlAgent()
    agent.state = "DONE"
    inventory, frames = [], []
    kv = _new_local_kvcr(
        agent,
        local,
        3,
        inventory.append,
        policy=policy,
        framework_regions=[_buffer_region(source, 16)],
    )
    core = kv._core
    assert core._compact_lru == (value == "1" and policy is None)
    core._clock = lambda: stamp
    pools = core._local_dram._pools
    mirror = _RecoveryMirror(("",))

    class Journal:
        def publish(self, *args):
            frames.append(args)
            mirror.apply(*args)
            return True

    _attach_journal(pools, Journal())
    a, b, c, d = (BlockKey(x) for x in (b"a", b"b", b"c", b"d"))

    def wait(handle):
        [(op, results)] = _poll_until(kv, bool)
        assert handle == op and all(e.success for e in results.values())
        return results

    def order():
        q = pools._evictable
        return [(k, q.score(k)) for k in q.candidates(frozenset())]

    try:
        wait(
            kv.deposit(
                {
                    a: [_mem_descriptor(0)],
                    b: [_mem_descriptor(1)],
                    c: [_mem_descriptor(2)],
                }
            )
        )
        assert local.raw == source.raw[:48]
        wait(kv.deposit({b: [_mem_descriptor(1)]}))
        held = wait(kv.fetch([b]))[b].release_handle
        assert held is not None
        kv.align_sequence([a, a, BlockKey(b"unknown"), c, b], use_current_time=True)
        before = order()
        assert [k for k, _ in before] == [c, a]
        wait(kv.deposit({d: [_mem_descriptor(3)]}))
        assert local.raw == source.raw[:32] + source.raw[48:]
        assert kv.release([held]) == [(held, True)]
        assert kv.release([held]) == [(held, False)]
        after = order()
        assert [k for k, _ in after] == [b, a, d]
        recovered = mirror.take_records()
        assert set(recovered) == {a, b, d}
        assert recovered[b].position == 4
        assert len(agent.transfers) == 2
        return local.raw, before, after, frames, inventory, pools.telemetry_state()
    finally:
        kv.close()


@pytest.mark.parametrize("stamp", [1234.0, 1797000000.0])
def test_compact_lru_matches_full_scoring(monkeypatch, stamp):
    reference = _exercise(monkeypatch, None, stamp=stamp)
    assert _exercise(monkeypatch, "1", stamp=stamp) == reference
    assert _exercise(monkeypatch, "0", stamp=stamp) == reference


def test_explicit_lru_preserves_callbacks(monkeypatch):
    class Spy(LRUPolicy):
        def __init__(self):
            self.admitted = []
            self.ingested = []
            self.scored = []
            self.aligned = []

        def decide_ingest(self, meta, *args, **kwargs):
            self.admitted.append(meta.block_key)
            return PlacementAction.KEEP, None

        def on_ingest(self, meta, source):
            self.ingested.append(meta.block_key)

        def on_align_sequence(self, blocks, use_current_time):
            self.aligned.append([(b.block_key, b.position) for b in blocks])

        def eviction_score(self, meta, source):
            self.scored.append(meta.block_key)
            return super().eviction_score(meta, source)

    spy = Spy()
    actual = _exercise(monkeypatch, "1", policy=spy)
    assert actual == _exercise(monkeypatch, None)
    assert spy.ingested == spy.admitted == [b"a", b"b", b"c", b"d"]
    assert spy.aligned == [[(b"a", 0), (b"c", 3), (b"b", 4)]]
    assert {b"a", b"b", b"c", b"d"} == set(spy.scored)
