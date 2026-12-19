#!/usr/bin/env bash
# Native host-memory transfers only. Requires Linux, NIXL UCX and loopback.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$(realpath ../../../src):$(realpath ..):$PWD"
export DIRECT_INSTANCE_HOST=127.0.0.1
export UCX_TLS=tcp,self UCX_NET_DEVICES=lo OPENBLAS_NUM_THREADS=1
export UCX_LOG_LEVEL=error NIXL_LOG_LEVEL=ERROR
"${PYTHON:-python3}" -B -u test_failover.py
"${PYTHON:-python3}" -B -u test_router.py
"${PYTHON:-python3}" -B -u test_invalidate.py
