#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$(realpath ../../src):$(realpath ../../examples):$PWD"
export DIRECT_MLA_SINGLE=1 VLLM_KV_CACHE_LAYOUT=BLHNC OPENBLAS_NUM_THREADS=1
export DIRECT_TP_SIZE=4 DIRECT_RANK_DEVICES="mlx5_0:1,mlx5_1:1,mlx5_2:1,mlx5_3:1"
unset DIRECT_INSTANCE_HOST DIRECT_INSTANCE_PORT DIRECT_PRIVATE_BASE DIRECT_GUARD_DIR
unset DIRECT_POOL_GIB_PER_RANK DIRECT_POOL_GIB DIRECT_ASYNC_NIXL DIRECT_SAFE_STORE_SKIP DIRECT_MLA_PREFETCH DIRECT_BATCH_LOOKUP DIRECT_DRAIN_BEFORE_LOOKUP DIRECT_MLA_FANOUT DIRECT_BENCH
py="${PYTHON:-python3}"
"$py" -B -m pytest -q ../unit/test_direct_adapter.py
"$py" -B -m unittest -b -q check_store
"$py" -B -m unittest -b -q check_lookup
DIRECT_INSTANCE_HOST=127.0.0.1 "$py" -B -m unittest -b -q check_scheduler_recovery
export DIRECT_MLA_FANOUT=nixl DIRECT_ASYNC_NIXL=1 DIRECT_BATCH_LOOKUP=1
export DIRECT_DRAIN_BEFORE_LOOKUP=1 DIRECT_MLA_PREFETCH=0 DIRECT_SAFE_STORE_SKIP=0
for tp in 1 2 3 4 8; do
    export DIRECT_TP_SIZE=$tp
    # Stub workers share os.environ in one process, unlike real vLLM workers.
    DIRECT_RANK_DEVICES=sim:1
    for ((i=1;i<tp;i++));do DIRECT_RANK_DEVICES+=,sim:1; done
    export DIRECT_RANK_DEVICES
    timeout 85s "$py" -Bu check_roundtrip.py
    DIRECT_INSTANCE_HOST=127.0.0.1 timeout 85s "$py" -Bu check_roundtrip.py
done
