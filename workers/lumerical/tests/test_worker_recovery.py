import http.client
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from photonpilot_worker.worker import Client, Worker


RUN = {"id": "next", "execution_mode": "demo", "spec": {}}
CLAIM = {"run": RUN, "lease_token": "lease"}


def response(value):
    return io.BytesIO(value if isinstance(value, bytes) else json.dumps(value).encode())


class WorkerRecovery(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        client = Client("http://localhost", "offline")
        self.worker = Worker(client, "local", "demo", Path(directory.name))
        self.open = self.enterContext(patch.object(client.opener, "open"))
        self.enterContext(patch("photonpilot_worker.worker.sax_missing", return_value=["sax", "jax"]))
        clock = self.enterContext(patch("photonpilot_worker.worker.time"))
        self.sleep = clock.sleep
        clock.monotonic.return_value = 100
        self.enterContext(patch("sys.stderr", new=io.StringIO()))

    def test_poll_recovery(self):
        for endpoint in ("register", "claim"):
            for bad in (b"", b"\xff", b"<html>", b"{", [], None, 1, "text"):
                with self.subTest(endpoint=endpoint, bad=bad):
                    self.check_recovery(endpoint, bad)

    def test_invalid_claim(self):
        for bad in ({}, {"run": []}, {"run": RUN},
                    *({**CLAIM, "lease_token": value} for value in (None, 1, " ", "\ud800")),
                    *({**CLAIM, "run": value} for value in (
                        "job", {}, {**RUN, "id": "../bad"}, {**RUN, "id": 3},
                        {**RUN, "execution_mode": "lumerical"}, {**RUN, "spec": []}))):
            with self.subTest(bad=bad):
                self.check_recovery("claim", bad)

    def check_recovery(self, endpoint, bad):
        self.open.reset_mock()
        self.sleep.reset_mock()
        replies = [bad, {}, CLAIM] if endpoint == "register" else [{}, bad, CLAIM]
        self.open.side_effect = map(response, replies)
        with patch.object(self.worker, "run_job", side_effect=self.worker.stop) as job:
            self.worker.stopping = False
            self.worker.serve()
            job.assert_called_once_with(RUN, "lease")
        self.sleep.assert_called_once_with(2)
        self.assertTrue(self.open.call_args_list[1].args[0].full_url.endswith("/" + endpoint))

    def test_failure_report_is_best_effort(self):
        for error in (TimeoutError(), OSError(), http.client.IncompleteRead(b""), response(b"{")):
            with self.subTest(error=error):
                self.worker.stopping = False
                self.open.reset_mock()
                first = {**CLAIM, "run": {**RUN, "id": "first"}}
                self.open.side_effect = [response({}), response(first), OSError(), error, response(CLAIM)]
                original = self.worker.run_job

                def dispatch(run, lease):
                    if run["id"] == "first":
                        return original(run, lease)
                    self.worker.stop()

                with patch.object(self.worker, "run_job", side_effect=dispatch) as job:
                    self.worker.serve()
                    job.assert_called_with(RUN, "lease")
                self.assertTrue(self.open.call_args_list[3].args[0].full_url.endswith("/first/fail"))
                self.assertIsNone(self.worker.active)
                self.sleep.assert_not_called()

    def test_once_and_interrupts(self):
        for reply in ({"run": None}, CLAIM):
            self.open.side_effect = [response({}), response(reply)]
            with patch.object(self.worker, "run_job") as job:
                self.worker.serve(once=True)
                self.assertEqual(job.call_count, int(reply == CLAIM))
        self.open.side_effect = [response(b"{")]
        with self.assertRaises(json.JSONDecodeError):
            self.worker.serve(once=True)
        for interrupt in (KeyboardInterrupt, SystemExit):
            self.open.side_effect = interrupt
            with self.assertRaises(interrupt):
                self.worker.serve()
        self.sleep.assert_not_called()
