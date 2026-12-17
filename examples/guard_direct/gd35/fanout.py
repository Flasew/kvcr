# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Replicate locally restored MLA rows over a private TP4 NCCL group."""

import hashlib
import os
from datetime import timedelta


class Fanout:
    """Run exchanges in scheduler order on a dedicated thread and CUDA stream."""

    # Bound scratch independently of the number of tokens in a request.
    CHUNK = 8

    def __init__(self, rank, layout):
        import torch
        import torch.distributed as dist

        self.rank = rank
        self.owner = layout.owner
        self.batch = os.environ.get("D35_TP_BATCH") == "1"
        if self.batch:
            # Use larger chunks only on this dedicated benchmark path.
            self.CHUNK = 32
        self.device = layout.device_index
        self.stream = torch.cuda.Stream(device=self.device)
        # Bitwise copies in 8-byte lanes, including the FlashMLA padding.
        self.rows = layout.caches.tensors[0].tensor.view(torch.int64)
        self.store = dist.FileStore(
            os.path.join(os.environ["DIRECT_RUN_DIR"], "mla"), 4
        )
        self.group = dist.ProcessGroupNCCL(
            self.store, rank, 4, timeout=timedelta(seconds=180)
        )

        # Initialize the communicator and reserve bounded scratch before the
        # first request. Both tensors remain on the exchange stream for life.
        with torch.cuda.stream(self.stream), torch.inference_mode():
            self.scratch = self.rows.new_empty((4 * self.CHUNK, self.rows.shape[1]))
            self.send = self.rows.new_zeros((self.CHUNK, self.rows.shape[1]))
            self.group._allgather_base(self.scratch, self.send).wait()
            # Exercise the indexing kernels on private scratch only.
            index = self.send.new_zeros(1)
            torch.index_select(self.scratch, 0, index, out=self.send[:1])
            self.scratch.index_copy_(0, index, self.send[:1])
            self.stream.synchronize()

    def exchange(self, job_id, full_mapping, failed, total_keys):
        import torch

        with (
            torch.cuda.device(self.device),
            torch.cuda.stream(self.stream),
            torch.inference_mode(),
        ):
            try:
                return self._exchange(torch, job_id, full_mapping, failed, total_keys)
            finally:
                # vLLM may recycle all destination pages as soon as we ack.
                self.stream.synchronize()

    def _exchange(self, torch, job_id, full_mapping, failed, total_keys):
        groups = [[] for _ in range(4)]
        digest = hashlib.blake2b(digest_size=8)
        for key, index in full_mapping.items():
            groups[self.owner(key)].append(index)
            digest.update(len(key).to_bytes(4, "big"))
            digest.update(key)
        # A failed owner or divergent schedule must never publish partial KV.
        # Physical page IDs can differ across ranks, only keys must agree.
        fields = [
            job_id,
            total_keys,
            len(full_mapping),
            self.rows.shape[1],
            int.from_bytes(digest.digest(), "big", signed=True),
            int(failed),
        ]
        if self.batch:
            # One upload of the header and all local scatter positions. The
            # exchanged header stays fixed-size even on a divergent mapping.
            sections = [len(fields)] + [len(g) for g in groups]
            packed = torch.tensor(
                fields + [i for g in groups for i in g],
                dtype=torch.int64,
                device=self.device,
            )
            header, *indices = packed.split(sections)
        else:
            header = torch.tensor(fields, dtype=torch.int64, device=self.device)
        headers = header.new_empty((4, header.numel()))
        self.group._allgather_base(headers, header).wait()
        peer_headers = headers.tolist()
        if any(h[:-1] != peer_headers[0][:-1] for h in peer_headers):
            raise RuntimeError("Inconsistent MLA load order or geometry")
        if any(h[-1] for h in peer_headers):
            return False

        width = max(map(len, groups))
        chunk = min(self.CHUNK, width)
        if not self.batch:
            indices = [header.new_tensor(g) for g in groups]
        send = self.send
        for start in range(0, width, chunk):
            n = min(chunk, width - start)
            src = indices[self.rank][start : start + n]
            if len(src):
                torch.index_select(self.rows, 0, src, out=send[: len(src)])
            if len(src) < n:
                send[len(src) : n].zero_()
            recv = self.scratch[: 4 * n].view(4, n, -1)
            self.group._allgather_base(recv, send[:n]).wait()
            for rank, ids in enumerate(indices):
                if rank != self.rank and len(ids) > start:
                    dst = ids[start : start + n]
                    self.rows.index_copy_(0, dst, recv[rank, : len(dst)])
        return True

    def close(self):
        self.group.shutdown()
