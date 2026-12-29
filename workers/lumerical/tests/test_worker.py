import hashlib
import io
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from email.message import Message
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import MagicMock, patch

from photonpilot_worker.worker import APIError, Client, InvalidResponse, Worker, terminate_tree
from test_science import spec


DEEP_HEARTBEAT = b"[" * 100_000 + b'"private-marker"' + b"]" * 100_000


class FakeClient:
    def __init__(self, cancel=False):
        self.calls = []
        self.cancel = cancel

    def post(self, path, body):
        self.calls.append((path, body))
        return {"cancelled": self.cancel} if path.endswith("/heartbeat") else {}


class WorkerProtocolTests(unittest.TestCase):
    def test_completion_http_framing(self):
        ack = b'{"id":"size","status":"completed"}'
        fixed = b"Content-Length: %d\r\n" % len(ack)
        chunked = b"Transfer-Encoding: chunked\r\n"
        chunks = b"\r\n%x\r\n%s\r\n0\r\n" % (len(ack), ack)
        run = {"id": "size", "execution_mode": "demo", "budget": {"timeout_seconds": 30}}

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                action = self.path.split("/")[-1]
                actions.append(action)
                reply = wire if action == "complete" else b'\r\n{"cancelled":false}'
                self.wfile.write(b"HTTP/1.1 200 OK\r\nConnection: close\r\n" + reply)

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            threading.Thread(target=server.serve_forever, daemon=True).start()
            self.addCleanup(server.shutdown)
            client = Client(f"http://127.0.0.1:{server.server_port}", "test")
            for valid, wire in (
                (True, fixed + b"\r\n" + ack),
                (True, chunked + chunks + b"\r\n"),
                (True, chunked + chunks + b"X-Test: ok\r\n\r\n"),
                (False, fixed + b"Content-Length: %d\r\n\r\n" % (len(ack) + 10) + ack),
                (False, chunked + chunks),
                (False, chunked + chunks + b"X-Test: ok\r\n"),
                (False, fixed + chunked + chunks + b"\r\n"),
            ):
                actions = []
                with self.subTest(wire=wire), tempfile.TemporaryDirectory() as directory, \
                     patch("photonpilot_worker.worker.start_job") as spawn, \
                     patch("sys.stdout", new_callable=io.StringIO) as out, \
                     patch("sys.stderr", new_callable=io.StringIO) as err:
                    def start(*args, cwd, **kwargs):
                        Path(cwd, "result.json").write_text('{"result": {}}', encoding="utf-8")
                        process = MagicMock()
                        process.poll.return_value = process.returncode = 0
                        return process

                    spawn.side_effect = start
                    Worker(client, "one", "demo", Path(directory)).run_job(run, "lease")
                    self.assertEqual(actions, ["events", "heartbeat", "complete"])
                    self.assertEqual("Completed size" in out.getvalue(), valid)
                    self.assertEqual("Completion unconfirmed" in err.getvalue(), not valid)

    def test_completion_response_boundaries(self):
        client = Client("http://127.0.0.1", "test")
        ack = b'{"id":"size","status":"completed"}'
        old = 16 << 20

        def post(data, length=None):
            stream = io.BytesIO(data)
            stream.status = 200
            stream.headers = Message()
            if length is not None:
                stream.headers["Content-Length"] = str(length)
            with patch.object(client.opener, "open", return_value=stream):
                return client.post("/worker/runs/size/complete", b"{}")

        for size in (len(ack), old - 1, old, old + 1, (24 << 20) + 2017):
            with self.subTest(size=size):
                self.assertEqual(post(ack.rjust(size)), json.loads(ack))
        for data in (b"", b"{", b"{}", ack.replace(b"size", b"other"), ack.replace(b"completed", b"running"),
                     ack.ljust(old) + b"!"):
            with self.subTest(size=len(data)), self.assertRaises(ValueError):
                post(data)
        with self.assertRaises(InvalidResponse):
            post(ack, len(ack) + 1)
        with patch("photonpilot_worker.worker.COMPLETION_RESPONSE_LIMIT", len(ack)):
            self.assertEqual(post(ack), json.loads(ack))
            with self.assertRaises(InvalidResponse):
                post(ack + b" ")

    def test_completion_wire_limit(self):
        limit = 25165824
        run = {"id": "size", "execution_mode": "demo", "budget": {"timeout_seconds": 30}}
        envelope = {"worker_id": "test-worker", "lease_token": "lease", "result": {"text": "光"}}
        overhead = len(json.dumps(envelope, allow_nan=False).encode())
        for delta, state in ((-1, "ok"), (0, "ok"), (1, "ok"), (1, "cancel"),
                             (1, "expired"), (1, "drop"), (1, "bad"),
                             (1, "deep"), (1, "unexpected")):
            with self.subTest(delta=delta, state=state), tempfile.TemporaryDirectory() as directory:
                client = Client("http://127.0.0.1", "test")
                worker = Worker(client, "test-worker", "demo", Path(directory))
                actions = []
                sizes, errors = [], []
                size = limit + delta

                def respond(request, **kwargs):
                    action = request.full_url.rsplit("/", 1)[-1]
                    actions.append(action)
                    if action == "events":
                        job = next(Path(directory).rglob("job.json"))
                        result = {"text": "光" + "x" * (size - overhead)}
                        job.with_name("result.json").write_text(json.dumps({"result": result}), encoding="utf-8")
                    if action == "heartbeat" and actions.count(action) == 2:
                        if state == "cancel":
                            return io.BytesIO(b'{"cancelled": true}')
                        if state == "expired":
                            raise APIError(409, "private-marker")
                        if state == "drop":
                            raise TimeoutError("private-marker")
                        if state == "deep":
                            return io.BytesIO(DEEP_HEARTBEAT)
                        if state == "unexpected":
                            raise RuntimeError("private-marker")
                        if state == "bad":
                            return io.BytesIO(b"private-marker")
                    if action == "complete":
                        sizes.append(len(request.data))
                        response = io.BytesIO(b'{"id":"size","status":"completed"}')
                        response.headers = Message()
                        response.status = 200
                        return response
                    if action == "fail":
                        errors.append(json.loads(request.data)["error"])
                    return io.BytesIO(b'{"cancelled": false}')

                with patch.object(client.opener, "open", side_effect=respond), \
                     patch("photonpilot_worker.worker.start_job") as spawn, \
                     patch("photonpilot_worker.worker.terminate_tree"), \
                     patch("sys.stderr", new_callable=io.StringIO) as err:
                    spawn.return_value.poll.return_value = spawn.return_value.returncode = 0
                    worker.run_job(run, "lease")
                expected = ["events", "heartbeat", "complete" if delta <= 0 else "heartbeat"]
                if delta > 0 and state == "ok":
                    expected.append("fail")
                self.assertEqual(actions, expected)
                self.assertEqual(sizes, [size] if delta <= 0 else [])
                message = f"Completion request too large ({size} bytes, limit {limit} bytes)"
                self.assertEqual(errors, [message] if "fail" in expected else [])
                reasons = {"expired": "HTTP 409", "drop": "communication error", "bad": "invalid response",
                           "deep": "invalid response", "unexpected": "unexpected error"}
                if state in reasons:
                    diagnostic = f"Heartbeat during oversize recheck: {reasons[state]}; lease renewal unconfirmed"
                    self.assertEqual(err.getvalue(), f"{diagnostic}. {message}\n")
                elif state == "cancel":
                    self.assertEqual(err.getvalue(), "")


    def test_artifact_upload_lease(self):
        run = {"id": "run_upload", "execution_mode": "demo", "spec": {"version": "2.0"},
               "budget": {"timeout_seconds": 30}}
        for case in ("fast", "slow", "cancel", "cancel_error", "invalid", "disconnect", "upload_error"):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as directory:
                client = FakeClient()
                worker = Worker(client, "test-worker", "demo", Path(directory))
                worker.heartbeat_interval = 60 if case == "fast" else 0.01
                actions, uploads, beats, errors = [], [], [], []
                renewed = threading.Event()
                cancelled = case in ("cancel", "cancel_error")

                def post(path, body):
                    action = path.rsplit("/", 1)[-1]
                    actions.append(action)
                    if action == "events":
                        root = next(Path(directory).rglob("job.json")).parent
                        (root / "result.json").write_text('{"result": {}}', encoding="utf-8")
                        (root / "artifacts").mkdir()
                        for name in ("a.mat", "b.mat"):
                            (root / "artifacts" / name).touch()
                    if action == "fail":
                        errors.append(body["error"])
                    if action == "heartbeat" and uploads:
                        beats.append(threading.current_thread())
                        if len(beats) >= 2:
                            renewed.set()
                            if case == "disconnect":
                                raise TimeoutError("private-marker")
                            if case == "invalid":
                                return {"cancelled": 0}
                            return {"cancelled": cancelled}
                    return {"cancelled": False}

                def upload(run_id, worker_id, lease, path):
                    uploads.append(path.name)
                    if len(uploads) == 1 and case != "fast":
                        renewed.wait(2)
                        if case in ("upload_error", "cancel_error"):
                            raise OSError("upload failed")
                    return {"asset_id": path.name}

                client.post = post
                client.upload_artifact = upload
                with patch("photonpilot_worker.worker.start_job") as spawn, \
                     patch("photonpilot_worker.worker.terminate_tree"), \
                     patch("sys.stderr", new_callable=io.StringIO) as err:
                    spawn.return_value.poll.return_value = spawn.return_value.returncode = 0
                    worker.run_job(run, "lease")
                if case in ("disconnect", "invalid"):
                    reason = "communication error" if case == "disconnect" else "invalid response"
                    diagnostic = f"Heartbeat during artifact upload: {reason}; lease renewal unconfirmed"
                    self.assertEqual(errors, [diagnostic])
                    self.assertIn(diagnostic, err.getvalue())
                    self.assertNotIn("private-marker", err.getvalue())
                if cancelled:
                    self.assertEqual(err.getvalue(), "")
                success = case in ("fast", "slow")
                self.assertEqual(uploads, ["a.mat", "b.mat"] if success else ["a.mat"])
                terminal = [a for a in actions if a in ("complete", "fail")]
                self.assertEqual(terminal, ["complete"] if success else [] if cancelled else ["fail"])
                self.assertIsNone(worker.active)
                if case == "fast":
                    self.assertEqual(actions, ["events", "heartbeat", "complete"])
                else:
                    self.assertTrue(renewed.is_set())
                    self.assertFalse(any(t.is_alive() for t in beats))

    def test_completion_response_errors_only_report_validation_rejection(self):
        run = {"id": "run_check", "execution_mode": "demo", "budget": {"timeout_seconds": 30}}
        for error in (TimeoutError(), ConnectionResetError(), InvalidResponse("short response"),
                      json.JSONDecodeError("bad response", "", 0), APIError(503, "busy"), APIError(400, "invalid result")):
            with self.subTest(error=error), tempfile.TemporaryDirectory() as directory:
                client = Client("http://127.0.0.1", "test")
                worker = Worker(client, "test-worker", "demo", Path(directory))
                paths = []

                def respond(request, **kwargs):
                    action = request.full_url.rsplit("/", 1)[-1]
                    paths.append(action)
                    if action == "events":
                        job = next(Path(directory).rglob("job.json"))
                        job.with_name("result.json").write_text('{"result": {}}', encoding="utf-8")
                    if action == "complete":
                        response = MagicMock()
                        response.__enter__.return_value.headers = Message()
                        response.__enter__.return_value.read.side_effect = error
                        return response
                    return io.BytesIO(b'{"cancelled": false}')

                with patch.object(client.opener, "open", side_effect=respond), \
                     patch("photonpilot_worker.worker.start_job") as spawn, \
                     patch("photonpilot_worker.worker.terminate_tree"), \
                     patch("sys.stderr", new_callable=io.StringIO) as stderr:
                    spawn.return_value.poll.return_value = spawn.return_value.returncode = 0
                    worker.run_job(run, "lease")
                expected = ["events", "heartbeat", "complete"]
                if isinstance(error, APIError) and error.status == 400:
                    expected.append("fail")
                else:
                    self.assertIn("Completion unconfirmed", stderr.getvalue())
                self.assertEqual(paths, expected)

    def test_invalid_heartbeat_fences_running_and_finished_jobs(self):
        run = {"id": "run_check", "execution_mode": "demo", "budget": {"timeout_seconds": 30}}
        for running, response, reason in (
            (True, b"", "invalid response"),
            (False, b"{}", "invalid response"),
            (False, b'{"cancelled":0}', "invalid response"),
            (False, APIError(403, "private-marker"), "HTTP 403"),
            (False, DEEP_HEARTBEAT, "invalid response"),
            (True, ConnectionError("private-marker"), "communication error"),
        ):
            with self.subTest(running=running, reason=reason, deep=response is DEEP_HEARTBEAT), tempfile.TemporaryDirectory() as directory:
                client = Client("http://127.0.0.1", "test")
                worker = Worker(client, "test-worker", "demo", Path(directory))
                paths, errors = [], []

                def respond(request, **kwargs):
                    action = request.full_url.rsplit("/", 1)[-1]
                    paths.append(action)
                    if action == "events":
                        job = next(Path(directory).rglob("job.json"))
                        job.with_name("result.json").write_text('{"result": {}}', encoding="utf-8")
                    if action == "fail":
                        errors.append(json.loads(request.data)["error"])
                    if action == "heartbeat" and isinstance(response, Exception):
                        raise response
                    return io.BytesIO(response if action == "heartbeat" else b"{}")

                with patch.object(client.opener, "open", side_effect=respond), \
                     patch("photonpilot_worker.worker.start_job") as spawn, \
                     patch("photonpilot_worker.worker.terminate_tree") as terminate, \
                     patch("sys.stderr", new_callable=io.StringIO) as err:
                    spawn.return_value.poll.side_effect = [None, 0] if running else [0]
                    spawn.return_value.returncode = 0
                    worker.run_job(run, "lease")
                    self.assertEqual(paths, ["events", "heartbeat", "fail"])
                    phase = "while running" if running else "before submission"
                    self.assertEqual(errors, [f"Heartbeat {phase}: {reason}; lease renewal unconfirmed"])
                    self.assertIn(errors[0], err.getvalue())
                    self.assertNotIn("private-marker", err.getvalue())
                    if running:
                        terminate.assert_called_once_with(spawn.return_value)
                    self.assertIsNone(worker.active)

    def test_authenticated_source_redirects_are_not_followed(self):
        seen = []

        class RedirectHandler(BaseHTTPRequestHandler):
            def do_GET(self):
                seen.append(self.path)
                self.send_response(302)
                self.send_header("Location", "/credential-sink")
                self.end_headers()

            def log_message(self, *_):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), RedirectHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            client = Client(f"http://127.0.0.1:{server.server_port}", "worker-secret")
            with tempfile.TemporaryDirectory() as directory:
                with self.assertRaises(APIError):
                    client.source("run_a", "worker", "lease-secret", Path(directory) / "source.fsp")
            self.assertEqual(seen, ["/api/worker/runs/run_a/source"])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_download_preserves_only_project_extension(self):
        client = Client("http://127.0.0.1:8080", "worker-secret")
        with tempfile.TemporaryDirectory() as directory:
            for ext in ("lms", "ldev", "icp", "fsp"):
                response = io.BytesIO(b"verified")
                response.headers = {
                    "X-Asset-Id": "asset_src_1",
                    "X-Content-SHA256": hashlib.sha256(b"verified").hexdigest(),
                    "Content-Disposition": f'attachment; filename="../design.{ext}"',
                }
                with patch.object(client.opener, "open", return_value=response):
                    _, path = client.source(
                        "run_a", "worker", "lease", Path(directory) / "source.part",
                        expected_asset_id="asset_src_1", trusted_root=Path(directory),
                    )
                    self.assertEqual(path, Path(directory) / f"source.{ext}")
                    self.assertEqual(path.read_bytes(), b"verified")

    def test_source_integrity_is_checked(self):
        class Response(io.BytesIO):
            headers = {
                "X-Asset-Id": "asset_src_1",
                "X-Content-SHA256": hashlib.sha256(b"expected").hexdigest(),
            }

        client = Client("http://127.0.0.1:8080", "worker-secret")
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "source.fsp"
            with patch.object(client.opener, "open", return_value=Response(b"corrupted")):
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    client.source("run_a", "worker", "lease", target, expected_asset_id="asset_src_1")
            self.assertFalse(target.exists())

    def test_source_rejects_missing_or_mismatched_asset_id_m7(self):
        client = Client("http://127.0.0.1:8080", "worker-secret")
        body = b"lumerical-fsp-fixture"
        digest = hashlib.sha256(body).hexdigest()
        with tempfile.TemporaryDirectory() as directory:
            for headers in (
                {"X-Content-SHA256": digest, "Content-Disposition": 'attachment; filename="src.fsp"'},
                {"X-Asset-Id": "asset_wrong", "X-Content-SHA256": digest, "Content-Disposition": 'attachment; filename="src.fsp"'},
            ):
                resp = io.BytesIO(body)
                resp.headers = headers
                with patch.object(client.opener, "open", return_value=resp):
                    with self.assertRaisesRegex(ValueError, "X-Asset-Id"):
                        client.source(
                            "run_a", "worker", "lease", Path(directory) / "source.part",
                            expected_asset_id="asset_approved", trusted_root=Path(directory),
                        )
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_cancel_fences_completion_and_scrubs_child_environment(self):
        client = FakeClient(cancel=True)
        captured = {}
        native_popen = subprocess.Popen

        def spawn(*args, **kwargs):
            if args[0][0] == sys.executable:
                captured.update(kwargs["env"])
            return native_popen(*args, **kwargs)

        with tempfile.TemporaryDirectory() as directory:
            worker = Worker(client, "test-worker", "demo", Path(directory))
            run = {"id": "run_cancel", "execution_mode": "demo", "spec": spec(), "budget": {"max_trials": 12, "timeout_seconds": 300}}
            with patch.dict(os.environ, {"OPENAI_API_KEY": "not-for-solver", "WORKER_TOKEN": "not-for-solver", "PYTHONPATH": "workers/lumerical/src"}):
                with patch("photonpilot_worker.worker.subprocess.Popen", side_effect=spawn):
                    worker.run_job(run, "private-lease")
            self.assertFalse(any(path.endswith("/complete") for path, _ in client.calls))
            self.assertNotIn("OPENAI_API_KEY", captured)
            self.assertNotIn("WORKER_TOKEN", captured)
            self.assertEqual(captured["PYTHONIOENCODING"], "utf-8")
            self.assertTrue(all(Path(p).is_absolute() for p in captured["PYTHONPATH"].split(os.pathsep)))
            self.assertIsNone(worker.active)

    def test_timeout_fences_completion(self):
        client = FakeClient()
        with tempfile.TemporaryDirectory() as directory:
            worker = Worker(client, "test-worker", "demo", Path(directory))
            run = {"id": "run_timeout", "execution_mode": "demo", "spec": spec(), "budget": {"max_trials": 12, "timeout_seconds": 300}}
            with patch("photonpilot_worker.worker.time.monotonic", side_effect=[0, 301]):
                worker.run_job(run, "private-lease")
            self.assertFalse(any(path.endswith("/complete") for path, _ in client.calls))
            self.assertTrue(any(path.endswith("/fail") and "budget" in body["error"] for path, body in client.calls))

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux process-group regression")
    def test_group_is_killed_even_if_parent_already_exited(self):
        child_code = "import signal,time;signal.signal(signal.SIGTERM,signal.SIG_IGN);print('ready',flush=True);time.sleep(60)"
        parent_code = (
            "import subprocess,sys;"
            f"p=subprocess.Popen([sys.executable,'-c',{child_code!r}],stdout=subprocess.PIPE,text=True);"
            "p.stdout.readline();print(p.pid,flush=True)"
        )
        process = subprocess.Popen([sys.executable, "-c", parent_code], stdout=subprocess.PIPE, text=True, start_new_session=True)
        try:
            child_pid = int(process.stdout.readline().strip())
            process.wait(timeout=5)
            terminate_tree(process)
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline:
                status = Path(f"/proc/{child_pid}/stat")
                if not status.exists() or status.read_text().split()[2] == "Z":
                    return
                time.sleep(0.01)
            self.fail("Solver descendant survived termination of an exited group leader")
        finally:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait(timeout=5)
            process.stdout.close()


if __name__ == "__main__":
    unittest.main()

class SolverEnvironmentTest(unittest.TestCase):
    def test_secrets_are_not_inherited(self):
        from unittest.mock import patch
        from photonpilot_worker.worker import solver_environment
        with patch.dict("os.environ", dict(WORKER_TOKEN="a", API_TOKEN="b", OPENAI_API_KEY="c",
                                          LUMERICAL_TOKEN="d", LM_LICENSE_FILE="license"), clear=True):
            self.assertEqual(solver_environment(), {"LM_LICENSE_FILE": "license"})
