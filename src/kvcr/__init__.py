# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Framework-neutral KV Cache Runner."""

from .api import (
    DURATION_METRIC,
    KVCR,
    STATE_METRIC,
    TRANSFER_BLOCKS_METRIC,
    TRANSFER_BYTES_METRIC,
    UNSERVED_BLOCKS_METRIC,
    KVCRBindings,
)
from .hints import ROUTER_HINT_CAPABILITIES, ROUTER_HINT_KEY
from .hints.partition import shard_for_hash
from .runtime.control_channels import (
    KVCRGuardProtocolError,
    KVCRMsgFramingError,
    KVCRServiceError,
    KVCRSocketError,
    ZmqPeerControlChannel,
)
from .runtime.instance import InstanceEndpoint, ShardChannel
from .service.protocol import (
    KVCRClient,
    KVCRPoolHold,
)

__all__ = [
    "DURATION_METRIC",
    "KVCR",
    "STATE_METRIC",
    "TRANSFER_BLOCKS_METRIC",
    "TRANSFER_BYTES_METRIC",
    "UNSERVED_BLOCKS_METRIC",
    "InstanceEndpoint",
    "KVCRBindings",
    "KVCRClient",
    "KVCRMsgFramingError",
    "KVCRGuardProtocolError",
    "KVCRPoolHold",
    "KVCRServiceError",
    "ROUTER_HINT_CAPABILITIES",
    "ROUTER_HINT_KEY",
    "KVCRSocketError",
    "ShardChannel",
    "ZmqPeerControlChannel",
    "shard_for_hash",
]
