# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Install test doubles before importing the modules that depend on them.
# ruff: noqa: E402

"""Offline structural tests. Native NIXL and vLLM imports are stubbed only here."""

import sys
from pathlib import Path
from types import SimpleNamespace as S

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
sys.modules["nixl"] = S(
    nixl_agent=None, nixl_agent_config=None, nixlRemoteDisconnectError=RuntimeError
)
sys.modules["vllm.v1.kv_offload.base"] = S(LoadStoreSpec=object)

from gd35.layout import PackedLayout
from gd35.protocol import Response
from gd35.tp import RankQuorum
from run import GIB, pool_sizes

from kvcr.service.server import _parse_pool_sizes_gb

for path in list((HERE / "gd35").glob("*.py")) + [HERE / "run.py", HERE / "smoke.py"]:
    compile(path.read_bytes(), str(path), "exec")
print("Syntax passed")
for budget in [GIB, 100 * GIB]:
    for sizes in [[41984] * 78 + [8448] * 21, [3503040], [41984] * 79 + [8448] * 22]:
        shares = _parse_pool_sizes_gb(pool_sizes(sizes, budget))
        assert sum(shares) == budget
        assert (
            min(n // size for n, size in zip(shares, sizes)) >= budget // sum(sizes) - 1
        )
print("Guard service page-aligned allocation passed")

tp = RankQuorum.__new__(RankQuorum)
tp.owners = {}
tp.full_mask = 15


def response(hit, removed=False, change=False):
    return Response(
        id=1,
        statuses=[["HIT", "LOCAL_G2"] if hit else ["MISS", None]],
        events=[dict(removed=removed, tier="LOCAL_G2", keys=[b"K"])] if change else [],
    )


assert tp._merge([response(1, change=True)] * 3 + [response(0)]).statuses == [
    ["MISS", None]
]
merged = tp._merge([response(1)] * 3 + [response(1, change=True)])
assert merged.statuses == [["HIT", "LOCAL_G2"]] and len(merged.events) == 1
assert not merged.events[0]["removed"]
assert tp._merge([response(1)] * 3 + [response(0, True, True)]).events[0]["removed"]
print("TP4 lookup quorum and withdrawal passed")

plan = [41984] * 78 + [8448] * 21
cfg = S(
    parallel=S(world_size=4, tp_size=4, local_world_size=4, rank=0),
    cache=S(blocks_per_chunk=1),
    groups=[S(group_id=0)],
    worker_kv_bytes_per_block=sum(plan),
)


def make_tensor(i, n):
    return S(
        tensor=S(
            device=S(type="cuda", index=2),
            shape=[64, n],
            data_ptr=lambda: 2**40 + i * 2**28,
            element_size=lambda: 1,
            stride=lambda j: [n + 32, 1][j],
        )
    )


caches = S(
    group_data_refs=[
        [
            S(tensor_idx=i, page_size_bytes=n, mapping=S(local_page_size_bytes=n))
            for i, n in enumerate(plan)
        ]
    ],
    tensors=[make_tensor(i, n) for i, n in enumerate(plan)],
)
layout = PackedLayout(cfg, caches)
ids = np.array([1, 3, 17], dtype=np.uint64)
spec = S(
    group_block_counts=(3,),
    group_data_ref_counts=(len(plan),),
    ptrs=(layout.addresses[:, None] + layout.strides[:, None] * ids).ravel(),
    sizes=np.repeat(layout.sizes, len(ids)),
)
keys = tuple(bytes([i, 0, 0, 0, 0]) for i in range(len(ids)))
assert list(layout.map_indices(keys, spec).values()) == ids.tolist()
spec.ptrs[-1] += 1
try:
    layout.map_indices(keys, spec)
except ValueError:
    pass
else:
    raise RuntimeError("Failed to reject mismatched GPU pointers")
print("Layer-major page mapping and wrong-address rejection passed")
