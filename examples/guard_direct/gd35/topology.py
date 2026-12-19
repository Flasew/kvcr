# SPDX-License-Identifier: Apache-2.0
"""One complete local TP group. Each rank holds its own Guard lease."""
import os
import re


def size(value):
    if type(value) is str and value.isascii() and value.isdecimal():
        value = int(value)
    if type(value) is not int or not 1 <= value <= 256:
        raise ValueError("Local TP size must fit one-byte mesh and key identifiers")
    return value


def launched_size():
    return size(os.environ.get("DIRECT_TP_SIZE"))


def rank_devices(tp):
    """Require a deliberate map, including repeated entries for shared NICs."""
    entries = os.environ.get("DIRECT_RANK_DEVICES", "").split(",")
    devices = tuple(entry.strip() for entry in entries)
    if len(devices) != size(tp) or not all(
        re.fullmatch(r"[A-Za-z0-9_.-]+:[1-9][0-9]*", entry) for entry in devices
    ):
        raise ValueError(f"Set DIRECT_RANK_DEVICES to {tp} NIC:port entries in GPU order")
    return devices


def from_config(parallel):
    tp = size(parallel.tp_size)
    if (
        parallel.world_size != tp
        or parallel.local_world_size != tp
        or parallel.rank not in range(tp)
        or tp != launched_size()
    ):
        raise ValueError("Direct requires one complete local TP group matching DIRECT_TP_SIZE")
    return tp
