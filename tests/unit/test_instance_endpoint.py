# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Native peer routes and independent hints across a shared control address."""

from contextlib import closing

import msgspec
import pytest
from _kvcr_test_utils import free_port, listening_socket

from kvcr import InstanceEndpoint, ShardChannel
from kvcr.runtime.instance import HEADER, MAGIC, RANK_MAGIC, unpack_shard

_LOCAL = "127.0.0.1"


def test_shard_rejects_wrong_listener_and_keeps_public_reply_address():
    with listening_socket() as listener:
        rank = 2
        ep = InstanceEndpoint(_LOCAL, free_port(), listener.getsockname()[1] - rank, 4)
        channel = ShardChannel.standby(ep, rank, listener.dup())
        with closing(channel):
            assert channel.control_bind_address() == listener.getsockname()
            assert channel.endpoint == ep.uri
            with pytest.raises(ValueError):
                ShardChannel.standby(ep, 1, listener.dup())
            with pytest.raises(ValueError):
                ShardChannel(ep, 0).adopt_listener(listener.fileno())
            assert listener.getsockname() == ep.private_address(rank)


def test_mismatched_peer_header_never_selects_a_shard():
    payload = msgspec.msgpack.encode({"type": "write_probe"})
    assert unpack_shard(HEADER.pack(MAGIC, 4, 3) + payload, 4, False) == (
        3,
        payload,
        "write_probe",
    )
    for header in [(MAGIC, 4, 4), (MAGIC, 8, 1), (RANK_MAGIC, 4, 3)]:
        with pytest.raises(ValueError):
            unpack_shard(HEADER.pack(*header) + payload, 4, False)
