# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Wait for scheduler metadata or a local event when the TP actor is idle."""

import os
import threading

import zmq


class IdlePoll(threading.Event):
    """Only the I/O actor owns the ROUTER, poller and descriptor lifetime.

    The model thread, exchange callbacks and store waiter signal an Event. Linux
    eventfd also interrupts a ZMQ wait without touching another thread's
    socket. Only stores with an armed waiter may idle before deposit.
    """

    max_idle_ms = 10

    def __init__(self):
        super().__init__()
        self._write_lock = threading.Lock()
        self._armed = False
        self._fd = None
        self._poller = None

    def open(self, socket):
        self._poller = zmq.Poller()
        self._poller.register(socket, zmq.POLLIN)
        self._fd = os.eventfd(0, os.EFD_NONBLOCK | os.EFD_CLOEXEC)
        self._poller.register(self._fd, zmq.POLLIN)

    def close(self):
        # A late shutdown signal must never write a recycled descriptor.
        with self._write_lock:
            self._armed = False
            self._poller = None
            if self._fd is not None:
                os.close(self._fd)
                self._fd = None

    def set(self):
        super().set()
        with self._write_lock:
            if self._armed:
                try:
                    os.eventfd_write(self._fd, 1)
                except BlockingIOError:
                    # A saturated counter already guarantees a wakeup.
                    pass

    def wait_idle(self, client, *, cap_ms=None):
        # Native work does not signal this event. Keep the previous 2 ms
        # bound for known operations, including independently served reads.
        # These snapshots only choose a timeout, never prove quiescence.
        core = getattr(client, "_core", None)
        if core is None or core._outstanding_operations:
            timeout = 2
        else:
            pools = core._local_dram._pools
            pending = (
                pools.source_operations or not pools._source_state.completions.empty()
            )
            timeout = 2 if pending else self.max_idle_ms
        if cap_ms is not None:
            timeout = min(timeout, cap_ms)
        with self._write_lock:
            # A concurrent set either happened already or will see _armed.
            if self.is_set():
                return
            self._armed = True
        try:
            for source, _ in self._poller.poll(timeout):
                if source == self._fd:
                    os.eventfd_read(self._fd)
        finally:
            with self._write_lock:
                self._armed = False
