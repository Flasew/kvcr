# SPDX-License-Identifier: Apache-2.0
"""Benchmark input only. Fan out the actual router-selected engine hashes."""

import json
import os
import time
import uuid
from pathlib import Path

import msgspec
import zmq

from .distributed import RANKS, endpoint, rank_hint


class Sender:
    def __init__(self):
        self.mode = os.environ["D35_N196"]
        if self.mode not in ("fetch", "prefetch"):
            raise ValueError("D35_N196 must be fetch or prefetch")
        port = int(os.environ.get("D35_PORT", "17771"))
        self.peer = "tcp://" + os.environ["D35_N196_PEER"] + f":{port}"
        self.local = "tcp://" + os.environ["D35_HOST"] + f":{port}"
        endpoint(self.local, 0)
        endpoint(self.peer, 0)
        if self.peer == self.local:
            raise ValueError("Expected two distinct replicas")
        self.sockets = []
        self.log = (Path(os.environ["D35_RECEIPTS"]) / "observer.jsonl").open(
            "x", buffering=1
        )
        # Open the same connections in both conditions.
        for rank in range(RANKS):
            socket = zmq.Context.instance().socket(zmq.PUSH)
            socket.linger = 0
            socket.immediate = 1
            socket.sndhwm = 64
            socket.connect(endpoint(self.peer, rank))
            self.sockets.append(socket)

    def on_hint(self, request_id, hint):
        rank_hint(hint, 0)
        (action,) = hint["actions"]
        payload = action["payload"]
        if payload["source_control_endpoint"] != self.peer:
            raise ValueError("Unexpected source for TP4 hint")
        hashes = payload["block_hashes"]
        tag = "n196-" + uuid.uuid4().hex
        queued = []
        when = time.time()
        if self.mode == "prefetch" and hashes:
            # Advertised hashes retain only the low 64 bits. In single-copy
            # mode owner(key) uses the first byte of the full hash, which
            # the sender does not have. Send control to every source rank.
            # Each source resolves only its own inventory and sends those
            # full keys to the corresponding destination rank.
            for rank, socket in enumerate(self.sockets):
                message = dict(
                    protocol_version="0.1",
                    message_id=uuid.uuid4().hex,
                    actions=[
                        dict(
                            action_type="kv.prefetch",
                            action_version="1.0",
                            action_id=f"{tag}-{rank}",
                            payload=dict(
                                block_hashes=hashes,
                                destination_control_endpoint=endpoint(self.local, rank),
                            ),
                        )
                    ],
                )
                try:
                    socket.send(msgspec.msgpack.encode(message), zmq.NOBLOCK)
                except zmq.Again:
                    continue
                queued.append(rank)
        print(
            json.dumps(
                dict(
                    request=request_id,
                    mode=self.mode,
                    hash_count=len(hashes),
                    tag=tag,
                    queued_ranks=queued,
                    start=when,
                    end=time.time(),
                )
            ),
            file=self.log,
        )

    def close(self):
        for s in self.sockets:
            s.close()
        self.log.close()
