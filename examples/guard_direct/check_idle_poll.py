# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the actor's idle wait using real eventfd and in-process ZMQ."""

import json
import os
import queue
import threading
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import check_transport_stub as stub
import zmq
from gd35.idle_poll import IdlePoll


def client():
    pools = NS(source_operations=0, _source_state=NS(completions=queue.SimpleQueue()))
    core = NS(_outstanding_operations=0, _local_dram=NS(_pools=pools))
    return NS(
        _core=core,
        get_stats=lambda: None,
        poll_completed=lambda: [],
        close=Mock(),
    )


def actor(enabled=True):
    with patch.dict(os.environ, D35_IDLE_POLL=str(int(enabled))):
        return stub.worker.DirectIOActor(
            NS(parallel=NS(rank=2), extra_config={}),
            NS(labels=("kv",)),
            visibility=Mock(),
            client_factory=lambda _: client(),
            device_setup=lambda: None,
            endpoint="inproc://guard-idle",
        )


class IdleTests(unittest.TestCase):
    def test_default_and_active_paths(self):
        for enabled in [False, True]:
            a = actor(enabled)
            self.assertEqual(isinstance(a.wakeup, IdlePoll), enabled)
            with patch.object(a.wakeup, "wait") as wait:
                if not enabled:
                    a._wait()
                    wait.assert_called_once_with(0.002)
                a.jobs[1] = True
                a._wait()
                wait.assert_called_with(0.0005)
                if enabled:
                    a.jobs.clear()
                    a._replies.append([b"blocked"])
                    wait.reset_mock()
                    a._wait()
                    wait.assert_called_once_with(0.0005)
                    a._replies.clear()
                    a.incoming.put(object())
                    wait.reset_mock()
                    a._wait()
                    wait.assert_not_called()

    def test_pending_backend_and_early_signal(self):
        c = client()
        w = IdlePoll()
        poller = w._poller = Mock()
        poller.poll.return_value = []
        w.set()
        w.wait_idle(c)
        poller.poll.assert_not_called()
        w.clear()
        w.wait_idle(c)
        poller.poll.assert_called_once_with(10)
        c._core._outstanding_operations = 1
        w.wait_idle(c)
        poller.poll.assert_called_with(2)
        c._core._outstanding_operations = 0
        pools = c._core._local_dram._pools
        pools.source_operations = 1
        w.wait_idle(c)
        pools.source_operations = 0
        pools._source_state.completions.put(True)
        w.wait_idle(c)
        self.assertEqual(
            [x.args for x in poller.poll.call_args_list], [(10,), (2,), (2,), (2,)]
        )

    def test_real_actor_wakes_for_metadata_and_shutdown(self):
        # This inproc DEALER must share the actor's private context.
        context = zmq.Context()
        peer = context.socket(zmq.DEALER)
        peer.linger = 0
        a = actor()
        polling = threading.Event()
        poll = zmq.Poller.poll

        def observed(poller, timeout):
            polling.set()
            return poll(poller, timeout)

        with (
            patch.object(zmq, "Context", return_value=context),
            patch.object(zmq.Poller, "poll", observed),
            patch.object(IdlePoll, "max_idle_ms", 5000),
            patch("builtins.print") as log,
        ):
            a.start()
            try:
                self.assertTrue(a.ready.wait(2))
                self.assertIsNone(a.error)
                self.assertTrue(polling.wait(2))
                (line,) = log.call_args.args
                self.assertTrue(line.startswith("DIRECT_IDLE_POLL "))
                receipt = json.loads(line.removeprefix("DIRECT_IDLE_POLL "))
                self.assertTrue(receipt["active"])
                self.assertEqual(receipt["rank"], 2)
                peer.connect(a.endpoint)
                polling.clear()
                peer.send(stub.msgspec.msgpack.encode(dict(kind="poll", id=23)))
                self.assertTrue(peer.poll(1500))
                self.assertEqual(stub.msgspec.msgpack.decode(peer.recv())["id"], 23)
                self.assertTrue(polling.wait(2))
                # A local signal must interrupt a poll even when no IPC
                # message arrives. Then a second signal stops the actor.
                polling.clear()
                a.wakeup.set()
                self.assertTrue(polling.wait(2))
            finally:
                peer.close()
                a.stop_requested.set()
                a.wakeup.set()
                a.join(2)
            self.assertFalse(a.is_alive())
            self.assertIsNone(a.error)
            self.assertTrue(a.quiescent)
            a.client.close.assert_called_once()
            self.assertIsNone(a.wakeup._fd)
            a.wakeup.set()  # A final callback cannot write to a closed FD.


if __name__ == "__main__":
    unittest.main()
