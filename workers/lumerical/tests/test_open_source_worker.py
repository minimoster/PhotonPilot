"""Tests for P2b-2 WSL2/Linux idle open-source worker skeleton, self-check, and isolation."""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from email.message import Message
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from photonpilot_worker import __version__
from photonpilot_worker.guardrails import CATALOG, ROOT, contract_digest
from photonpilot_worker.open_source_worker import (
    OpenSourceWorker,
    contains_forbidden_host_content,
    main as open_source_main,
    probe_open_source_capabilities,
    validate_remote_artifact_bytes,
)
from photonpilot_worker.worker import (
    APIError,
    Client,
    Worker,
    _resolve_windows_bare_on_path,
    resolve_l1_python,
    start_job as real_start_job,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


class OpenSourceCapabilityAndDigestTests(unittest.TestCase):
    def test_contract_digest_matches_single_source_and_go(self):
        single_source = REPO_ROOT / "packages" / "contracts" / "pdk-guardrails.v1.json"
        if single_source.is_file():
            raw = single_source.read_bytes().replace(b"\r\n", b"\n")
            expected = hashlib.sha256(raw).hexdigest()
            self.assertEqual(contract_digest(), expected)
        else:
            raw = (ROOT / "pdk-guardrails.v1.json").read_bytes().replace(b"\r\n", b"\n")
            self.assertEqual(contract_digest(), hashlib.sha256(raw).hexdigest())

        go_bin = os.environ.get("GO_BIN") or shutil.which("go")
        cp_dir = REPO_ROOT / "services" / "control-plane"
        if go_bin and cp_dir.is_dir():
            # Verify via Go's ContractDigest unit test against the same single-source file.
            proc = subprocess.run(
                [go_bin, "test", "-run", "^TestContractDigestMatchesSingleSourceFile$", "./internal/controlplane"],
                cwd=str(cp_dir),
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.assertEqual(len(contract_digest()), 64)

    def test_probe_missing_dependencies_never_advertises_unavailable_or_commercial_backends(self):
        # All optional packages missing.
        caps = probe_open_source_capabilities(find_spec_fn=lambda _: None, runtime_kind="wsl2-linux", platform_name="linux-wsl2")
        self.assertEqual(caps["backends"], [])
        self.assertEqual(caps["engines"], [])
        self.assertEqual(caps["tiers"], [])
        self.assertEqual(caps["stacks"], [])
        self.assertEqual(caps["packs"], [])
        self.assertEqual(caps["worker_version"], __version__)
        self.assertEqual(caps["contract_digest"], contract_digest())
        self.assertEqual(caps["runtime_kind"], "wsl2-linux")
        self.assertEqual(caps["missing_dependencies"]["l1_scipy_fdms"], ["numpy", "scipy"])
        self.assertEqual(caps["missing_dependencies"]["l1_sax_jax"], ["sax", "jax"])
        self.assertEqual(caps["missing_dependencies"]["l1_femwell"], ["femwell"])
        self.assertEqual(caps["missing_dependencies"]["l1_pymeep"], ["meep"])
        self.assertNotIn("l2_lumerical_native", caps["backends"])
        self.assertNotIn("l2_lumerical_native", caps["missing_dependencies"])

        # Module discovery alone cannot prove CPU initialization.
        probe = patch("photonpilot_worker.open_source_worker.sax_missing", return_value=["sax", "jax"])
        probe.start()
        self.addCleanup(probe.stop)
        with patch("photonpilot_worker.open_source_worker.femwell_missing", return_value=["femwell"]), \
                patch("sys.platform", "linux"):
            caps_all_present = probe_open_source_capabilities(find_spec_fn=lambda _: object(), runtime_kind="linux", platform_name="linux")
        self.assertEqual(caps_all_present["backends"], [])
        self.assertEqual(caps_all_present["missing_dependencies"], {"l1_sax_jax": ["sax", "jax"], "l1_femwell": ["femwell"]})

        # When an enabled open-source backend is implemented AND deps exist, it is advertised;
        # missing scipy removes it cleanly without falling back.
        present_scipy = probe_open_source_capabilities(
            implemented_backends=("l1_scipy_fdms", "l1_sax_jax", "l2_lumerical_native"),
            find_spec_fn=lambda name: object() if name in ("numpy", "scipy", "sax", "jax") else None,
        )
        self.assertEqual(present_scipy["backends"], ["l1_scipy_fdms"])
        self.assertEqual(present_scipy["tiers"], ["L1_fast_physics"])
        self.assertEqual(present_scipy["stacks"], ["soi_220nm"])
        self.assertEqual(present_scipy["engines"], sorted(CATALOG["solver_backends"]["l1_scipy_fdms"]["engines"]))
        self.assertNotIn("l1_scipy_fdms", present_scipy["missing_dependencies"])
        self.assertNotIn("l2_lumerical_native", present_scipy["backends"])

        missing_scipy = probe_open_source_capabilities(
            implemented_backends=("l1_scipy_fdms",),
            find_spec_fn=lambda name: object() if name == "numpy" else None,
        )
        self.assertEqual(missing_scipy["backends"], [])
        self.assertEqual(missing_scipy["missing_dependencies"]["l1_scipy_fdms"], ["scipy"])

    def test_zero_lumapi_import_and_isolated_token_env(self):
        src_root = str(REPO_ROOT / "workers" / "lumerical" / "src")
        env = {
            **os.environ,
            "PYTHONPATH": src_root,
            "WORKER_TOKEN": "commercial-token-must-not-be-used",
            "LUMERICAL_PYTHON_PATH": r"C:\Ansys\Lumerical\api\python",
            "LM_LICENSE_FILE": "1055@license.local",
        }
        env.pop("PHOTONPILOT_OPEN_SOURCE_WORKER_TOKEN", None)
        env.pop("OPEN_SOURCE_WORKER_TOKEN", None)

        # Fresh process import must never load lumapi, lumerical, windows_job, or engines.session.
        check_imports = (
            "import json, sys; "
            "import photonpilot_worker.open_source_worker as m; "
            "bad = [k for k in sys.modules if any(b in k for b in ('lumapi', 'photonpilot_worker.lumerical', 'windows_job', 'engines.session'))]; "
            "print(json.dumps({'bad': bad, 'digest': m.probe_open_source_capabilities()['contract_digest']}))"
        )
        proc = subprocess.run([sys.executable, "-c", check_imports], env=env, capture_output=True, text=True, timeout=20, check=True)
        out = json.loads(proc.stdout)
        self.assertEqual(out["bad"], [])
        self.assertEqual(out["digest"], contract_digest())

        # Must refuse to start when only commercial WORKER_TOKEN is present.
        with patch.dict(os.environ, env, clear=True):
            with self.assertRaises(SystemExit):
                open_source_main(["--once"])

        # --probe-only succeeds cleanly with no token and outputs contract_digest.
        buf = io.StringIO()
        with patch("sys.stdout", buf), \
                patch("photonpilot_worker.open_source_worker.sax_missing", return_value=["sax", "jax"]), \
                patch("photonpilot_worker.open_source_worker.femwell_missing", return_value=["femwell"]):
            rc = open_source_main(["--probe-only"])
        self.assertEqual(rc, 0)
        probed = json.loads(buf.getvalue())
        self.assertEqual(probed["backends"], [])
        self.assertEqual(probed["contract_digest"], contract_digest())

    def test_shared_remote_body_cases(self):
        for case in json.loads((ROOT / "remote-body-cases.json").read_text(encoding="utf-8")):
            with self.subTest(case=case):
                body = case["text"].encode()
                if case["reject"]:
                    with self.assertRaises(ValueError):
                        validate_remote_artifact_bytes(".sparam", body)
                else:
                    validate_remote_artifact_bytes(".sparam", body)

    def test_host_path_and_license_isolation_guards(self):
        for bad in (
            r"C:\Users\dev\design.fsp",
            "D:/Ansys/Lumerical/file.lms",
            r"\\fileserver\share\chip.gds",
            "LM_LICENSE_FILE=1055@host",
            "import lumapi",
        ):
            self.assertTrue(contains_forbidden_host_content(bad), bad)
        for clean in (
            "http://127.0.0.1:8080",
            "https://control.local:8443/api/worker/claim",
            "/var/lib/photonpilot/open-source",
            "asset_1234567890abcdef",
            "universal-lumerical-v2",
        ):
            self.assertFalse(contains_forbidden_host_content(clean), clean)

        client = Client("http://127.0.0.1:8080", "open-source-token-test-12345678")
        with self.assertRaises(ValueError):
            OpenSourceWorker(client, "wsl-w1", r"C:\Windows\Temp\work", runtime_kind="wsl2-linux", reject_host_paths=True)
        with self.assertRaises(ValueError):
            OpenSourceWorker(client, "wsl-w1", r"\\server\share\work", runtime_kind="wsl2-linux", reject_host_paths=True)


class OpenSourceWorkerProtocolTests(unittest.TestCase):
    def test_register_heartbeat_claim_asset_sha256_safe_refusal_and_stale_lease(self):
        asset_bytes = b"('p1','TE',1,'p2',1,'transmission')\n(1, 3)\n1.93e14 0.7 0.0\n"
        asset_sha = hashlib.sha256(asset_bytes).hexdigest()
        corrupt_mode = {"corrupt": False}
        stale_mode = {"stale": False}
        recorded: list[tuple[str, str, dict | None]] = []
        get_headers: list[tuple[str | None, str | None]] = []

        run_payload = {
            "id": "run_os_1",
            "execution_mode": "demo",
            "budget": {"max_trials": 1, "timeout_seconds": 30},
            "required_capabilities": {
                "execution_mode": "demo",
                "engine": "interconnect",
                "backend_id": "l1_sax_jax",
                "fidelity_tier": "L1_fast_physics",
                "stack_id": "soi_220nm",
                "device_pack": "interconnect_circuit",
                "contract_digest": contract_digest(),
            },
            "spec": {
                "version": "2.0",
                "engine": "interconnect",
                "solver_backend": "l1_sax_jax",
                "upstream_artifacts": [
                    {"role": "sparam_compact_model", "asset_id": "asset_clean_1", "sha256": asset_sha}
                ],
            },
        }
        claim_queue = [
            {"run": None},
            {"run": run_payload, "lease_id": "lid_os_1", "lease_token": "lease_os_1"},
        ]

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length)) if length else {}
                recorded.append(("POST", self.path, body))
                if self.headers.get("Authorization") != "Bearer open-source-token-0123456789":
                    self.send_response(401)
                    self.end_headers()
                    return
                if self.path == "/api/worker/register":
                    self._json(200, {"id": body["id"], "status": "idle"})
                elif self.path == "/api/worker/heartbeat":
                    self._json(200, {"id": body["worker_id"], "status": "idle"})
                elif self.path == "/api/worker/claim":
                    reply = claim_queue.pop(0) if claim_queue else {"run": None}
                    self._json(200, reply)
                elif self.path.endswith("/fail"):
                    if stale_mode["stale"]:
                        self._json(409, {"code": "lease_revoked", "error": "Lease revoked"})
                    else:
                        self._json(200, {"id": "run_os_1", "status": "failed"})
                elif self.path.endswith("/heartbeat"):
                    if stale_mode["stale"]:
                        self._json(409, {"code": "lease_revoked", "error": "Lease revoked"})
                    else:
                        self._json(200, {"cancelled": False})
                else:
                    self._json(404, {"code": "not_found", "error": "unknown"})

            def do_GET(self):
                recorded.append(("GET", self.path, None))
                if self.path == "/api/worker/runs/run_os_1/upstream/asset_clean_1":
                    get_headers.append((self.headers.get("X-Lease-Id"), self.headers.get("X-Expected-SHA256")))
                    payload = b"corrupted-bytes" if corrupt_mode["corrupt"] else asset_bytes
                    self.send_response(200)
                    self.send_header("X-Asset-Id", "asset_clean_1")
                    self.send_header("X-Content-SHA256", asset_sha)
                    self.send_header("Content-Disposition", 'attachment; filename="splitter.sparam"')
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                self._json(404, {"code": "not_found", "error": "unknown"})

            def _json(self, code: int, obj: dict):
                raw = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            client = Client(f"http://127.0.0.1:{server.server_port}", "open-source-token-0123456789")
            with tempfile.TemporaryDirectory() as tmp:
                worker = OpenSourceWorker(
                    client,
                    "wsl-os-test",
                    tmp,
                    find_spec_fn=lambda _: None,
                    runtime_kind="wsl2-linux",
                    platform_name="linux-wsl2",
                    reject_host_paths=False,
                )
                # 1. Register + Heartbeat + idle claim
                worker.register()
                worker.heartbeat()
                first_claim = worker.claim_once()
                self.assertIsNone(first_claim["run"])

                # Verify registration fields
                reg_body = recorded[0][2]
                self.assertEqual(reg_body["backends"], [])
                self.assertEqual(reg_body["contract_digest"], contract_digest())
                self.assertEqual(reg_body["worker_version"], __version__)
                self.assertEqual(reg_body["runtime_kind"], "wsl2-linux")
                self.assertEqual(reg_body["missing_dependencies"]["l1_sax_jax"], ["sax", "jax"])

                # 2. Claim run -> fetch upstream asset verified by asset_id + sha256 -> safely refuse unsupported backend
                second_claim = worker.claim_once()
                self.assertEqual(second_claim["run"]["id"], "run_os_1")
                worker.handle_job(second_claim["run"], second_claim["lease_token"], second_claim["lease_id"])
                self.assertEqual(get_headers[0], ("lid_os_1", asset_sha))
                fail_calls = [body for method, path, body in recorded if method == "POST" and path.endswith("/fail")]
                self.assertEqual(len(fail_calls), 1)
                self.assertEqual(fail_calls[0]["lease_id"], "lid_os_1")
                self.assertEqual(fail_calls[0]["diagnostic"]["code"], "GUARDRAIL_REJECTED")
                self.assertIn("l1_sax_jax", fail_calls[0]["error"])
                # Must never call /complete on unsupported backend.
                self.assertFalse(any(path.endswith("/complete") for _, path, _ in recorded))

                # 3. Corrupted upstream asset bytes fail SHA-256 verification and report failure.
                corrupt_mode["corrupt"] = True
                with self.assertRaisesRegex(ValueError, "SHA256"):
                    worker.handle_job(run_payload, "lease_os_1", "lid_os_1")
                corrupt_mode["corrupt"] = False

                # 4. Stale / revoked lease heartbeat and fail are rejected with 409 APIError.
                stale_mode["stale"] = True
                with self.assertRaises(APIError) as ctx:
                    client.post("/worker/runs/run_os_1/heartbeat", {"worker_id": "wsl-os-test", "lease_id": "lid_os_1", "lease_token": "lease_os_1"})
                self.assertEqual(ctx.exception.status, 409)
                with self.assertRaises(APIError) as ctx2:
                    client.post("/worker/runs/run_os_1/fail", {"worker_id": "wsl-os-test", "lease_id": "lid_os_1", "lease_token": "lease_os_1", "error": "stale"})
                self.assertEqual(ctx2.exception.status, 409)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_l1_probe_targets_photonpilot_l1_python_empty_venv_h3(self):
        client = Client("http://127.0.0.1:8080", "worker-token-test-00000000")
        with tempfile.TemporaryDirectory() as tmp:
            venv_dir = Path(tmp) / "empty-venv"
            # Use default `python -m venv --without-pip` (no --copies) so Linux creates a
            # symlink to the base interpreter whose .resolve() matches sys.executable.resolve().
            subprocess.run(
                [sys.executable, "-m", "venv", "--without-pip", str(venv_dir)],
                check=True,
                capture_output=True,
                text=True,
                timeout=30,
            )
            venv_python = venv_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
            self.assertTrue(venv_python.is_file(), f"missing venv python at {venv_python}")
            if os.name != "nt":
                self.assertTrue(venv_python.is_symlink(), "expected default Linux symlink venv")

            worker = Worker(client, "l1-probe-worker", "demo", Path(tmp) / "work")
            # Even when the main process has numpy & scipy, pointing PHOTONPILOT_L1_PYTHON
            # to a default symlink empty venv MUST probe the venv via subprocess and report missing deps.
            with patch("photonpilot_worker.worker._has_module", return_value=True), \
                 patch.dict(os.environ, {"PHOTONPILOT_L1_PYTHON": str(venv_python)}):
                caps = worker.capabilities()
            self.assertNotIn("l1_scipy_fdms", caps["backends"])
            self.assertNotIn("l1_scipy_fvm", caps["backends"])
            self.assertNotIn("L1_fast_physics", caps["tiers"])
            self.assertEqual(caps["missing_dependencies"]["l1_scipy_fdms"], ["numpy", "scipy"])
            self.assertEqual(caps["missing_dependencies"]["l1_scipy_fvm"], ["numpy", "scipy"])

            # Non-existent PHOTONPILOT_L1_PYTHON also fails closed.
            with patch("photonpilot_worker.worker._has_module", return_value=True), \
                 patch.dict(os.environ, {"PHOTONPILOT_L1_PYTHON": str(Path(tmp) / "does-not-exist-python")}):
                caps_missing = worker.capabilities()
            self.assertNotIn("l1_scipy_fdms", caps_missing["backends"])
            self.assertEqual(caps_missing["missing_dependencies"]["l1_scipy_fdms"], ["numpy", "scipy"])

    def test_l1_relative_photonpilot_l1_python_pinned_across_probe_and_job_cwd_h3(self):
        client = Client("http://127.0.0.1:8080", "worker-token-test-00000000")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            startup_dir = root / "startup"
            startup_dir.mkdir()
            other_dir = root / "other_cwd"
            other_dir.mkdir()
            work_root = root / "work_root"
            work_root.mkdir()

            empty_venv = startup_dir / "rel_empty_venv"
            subprocess.run(
                [sys.executable, "-m", "venv", "--without-pip", str(empty_venv)],
                check=True,
                capture_output=True,
                text=True,
                timeout=30,
            )
            rel_empty = os.path.join("rel_empty_venv", "Scripts", "python.exe") if os.name == "nt" else os.path.join("rel_empty_venv", "bin", "python")
            expected_empty_abs = os.path.abspath(str(startup_dir / rel_empty))
            if os.name != "nt":
                self.assertTrue(Path(expected_empty_abs).is_symlink(), "expected default Linux symlink venv")

            # Bare command name on PATH resolves to an absolute path.
            bare_name = "python" if os.name == "nt" else "python3"
            if shutil.which(bare_name):
                with patch.dict(os.environ, {"PHOTONPILOT_L1_PYTHON": bare_name}):
                    self.assertTrue(os.path.isabs(resolve_l1_python()))

            prev_cwd = os.getcwd()
            try:
                os.chdir(startup_dir)
                with patch.dict(os.environ, {"PHOTONPILOT_L1_PYTHON": rel_empty}):
                    self.assertEqual(resolve_l1_python(), expected_empty_abs)
                    empty_worker = Worker(client, "rel-empty-worker", "demo", work_root)
                    self.assertEqual(empty_worker._l1_python, expected_empty_abs)
                    self.assertTrue(os.path.isabs(empty_worker._l1_python))

                    # Even after leaving startup_dir, the pinned absolute symlink path
                    # preserves venv isolation during probe and executes from a separate job_dir.
                    os.chdir(other_dir)
                    with patch("photonpilot_worker.worker._has_module", return_value=True):
                        caps_empty = empty_worker.capabilities()
                    self.assertNotIn("l1_scipy_fdms", caps_empty["backends"])
                    self.assertEqual(caps_empty["missing_dependencies"]["l1_scipy_fdms"], ["numpy", "scipy"])

                    # Execute the pinned interpreter from an independent job_dir via run_job.
                    launched_cmds: list[list[str]] = []
                    posted: list[tuple[str, dict]] = []

                    def fake_post(path: str, data: dict):
                        posted.append((path, data))
                        if path.endswith("/heartbeat"):
                            return {"cancelled": False}
                        return {"ok": True}

                    def spy_start_job(command, **kwargs):
                        launched_cmds.append(list(command))
                        result_path = command[command.index("--result-file") + 1]
                        child_code = (
                            "import json, pathlib, sys; "
                            "pathlib.Path(sys.argv[1]).write_text("
                            "json.dumps({'result': {'solver_adapter': 'mode_fde_scipy', "
                            "'execution_mode': 'demo', 'engine': 'mode_fde', "
                            "'backend_id': 'l1_scipy_fdms', 'fidelity_tier': 'L1_fast_physics', "
                            "'summary': {'sys_executable': sys.executable, 'sys_prefix': sys.prefix}}}), "
                            "encoding='utf-8')"
                        )
                        return real_start_job([command[0], "-c", child_code, result_path], **kwargs)

                    run = {
                        "id": "run_rel_l1",
                        "execution_mode": "demo",
                        "budget": {"max_trials": 1, "timeout_seconds": 30},
                        "required_capabilities": {
                            "execution_mode": "demo",
                            "engine": "mode_fde",
                            "backend_id": "l1_scipy_fdms",
                            "fidelity_tier": "L1_fast_physics",
                        },
                        "spec": {
                            "version": "2.0",
                            "execution_mode": "demo",
                            "engine": "mode_fde",
                            "fidelity_tier": "L1_fast_physics",
                        },
                    }
                    with patch.object(client, "post", side_effect=fake_post), \
                         patch("photonpilot_worker.worker.start_job", side_effect=spy_start_job):
                        empty_worker.run_job(run, "lease_rel_1", lease_id="lid_rel_1")

                    self.assertEqual(len(launched_cmds), 1)
                    self.assertEqual(launched_cmds[0][0], expected_empty_abs)
                    self.assertTrue(os.path.isabs(launched_cmds[0][0]))
                    if os.name != "nt":
                        self.assertTrue(Path(launched_cmds[0][0]).is_symlink())
                    completes = [
                        json.loads(payload.decode("utf-8")) if isinstance(payload, (bytes, bytearray)) else payload
                        for path, payload in posted
                        if path.endswith("/complete")
                    ]
                    self.assertEqual(len(completes), 1)
                    summary = completes[0]["result"]["summary"]
                    self.assertEqual(
                        os.path.realpath(summary["sys_prefix"]),
                        os.path.realpath(str(empty_venv)),
                    )

                # Positive relative symlink venv: probe reports SciPy ready and run_job executes
                # the same pinned interpreter from a separate job_dir without FileNotFoundError.
                os.chdir(startup_dir)
                ready_venv = startup_dir / "rel_ready_venv"
                subprocess.run(
                    [sys.executable, "-m", "venv", "--without-pip", str(ready_venv)],
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                rel_ready = os.path.join("rel_ready_venv", "Scripts", "python.exe") if os.name == "nt" else os.path.join("rel_ready_venv", "bin", "python")
                expected_ready_abs = os.path.abspath(str(startup_dir / rel_ready))
                purelib = subprocess.run(
                    [expected_ready_abs, "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=15,
                ).stdout.strip()
                Path(purelib).mkdir(parents=True, exist_ok=True)
                (Path(purelib) / "numpy.py").write_text("# stub for relative venv probe test\n", encoding="utf-8")
                (Path(purelib) / "scipy.py").write_text("# stub for relative venv probe test\n", encoding="utf-8")

                with patch.dict(os.environ, {"PHOTONPILOT_L1_PYTHON": rel_ready}):
                    ready_worker = Worker(client, "rel-ready-worker", "demo", work_root)
                    self.assertEqual(ready_worker._l1_python, expected_ready_abs)
                    os.chdir(other_dir)
                    with patch("photonpilot_worker.worker._has_module", return_value=False):
                        caps_ready = ready_worker.capabilities()
                    self.assertIn("l1_scipy_fdms", caps_ready["backends"])
                    self.assertNotIn("l1_scipy_fdms", caps_ready["missing_dependencies"])

                    ready_cmds: list[list[str]] = []
                    ready_posted: list[tuple[str, dict]] = []

                    def fake_post_ready(path: str, data: dict):
                        ready_posted.append((path, data))
                        if path.endswith("/heartbeat"):
                            return {"cancelled": False}
                        return {"ok": True}

                    def spy_start_job_ready(command, **kwargs):
                        ready_cmds.append(list(command))
                        result_path = command[command.index("--result-file") + 1]
                        child_code = (
                            "import importlib.util, json, pathlib, sys; "
                            "pathlib.Path(sys.argv[1]).write_text("
                            "json.dumps({'result': {'solver_adapter': 'mode_fde_scipy', "
                            "'execution_mode': 'demo', 'engine': 'mode_fde', "
                            "'backend_id': 'l1_scipy_fdms', 'fidelity_tier': 'L1_fast_physics', "
                            "'summary': {'sys_prefix': sys.prefix, "
                            "'has_scipy': importlib.util.find_spec('scipy') is not None}}}), "
                            "encoding='utf-8')"
                        )
                        return real_start_job([command[0], "-c", child_code, result_path], **kwargs)

                    run_ready = {**run, "id": "run_rel_l1_ready"}
                    with patch.object(client, "post", side_effect=fake_post_ready), \
                         patch("photonpilot_worker.worker.start_job", side_effect=spy_start_job_ready):
                        ready_worker.run_job(run_ready, "lease_rel_2", lease_id="lid_rel_2")

                    self.assertEqual(ready_cmds[0][0], expected_ready_abs)
                    ready_completes = [
                        json.loads(p.decode("utf-8")) if isinstance(p, (bytes, bytearray)) else p
                        for path, p in ready_posted
                        if path.endswith("/complete")
                    ]
                    self.assertEqual(len(ready_completes), 1)
                    ready_summary = ready_completes[0]["result"]["summary"]
                    self.assertTrue(ready_summary["has_scipy"])
                    self.assertEqual(
                        os.path.realpath(ready_summary["sys_prefix"]),
                        os.path.realpath(str(ready_venv)),
                    )
            finally:
                os.chdir(prev_cwd)

    def test_l1_bare_command_name_uses_path_not_cwd_h3(self):
        client = Client("http://127.0.0.1:8080", "worker-token-test-00000000")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work_root = root / "work_root"
            work_root.mkdir()
            empty_venv = root / "empty_venv"
            ready_venv = root / "ready_venv"
            for venv_dir in (empty_venv, ready_venv):
                subprocess.run(
                    [sys.executable, "-m", "venv", "--without-pip", str(venv_dir)],
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
            bin_sub = "Scripts" if os.name == "nt" else "bin"
            exe_name = "python.exe" if os.name == "nt" else "python"
            empty_bin = empty_venv / bin_sub
            ready_bin = ready_venv / bin_sub
            empty_python = os.path.abspath(str(empty_bin / exe_name))
            ready_python = os.path.abspath(str(ready_bin / exe_name))

            purelib = subprocess.run(
                [ready_python, "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
                check=True,
                capture_output=True,
                text=True,
                timeout=15,
            ).stdout.strip()
            Path(purelib).mkdir(parents=True, exist_ok=True)
            (Path(purelib) / "numpy.py").write_text("# stub for bare PATH test\n", encoding="utf-8")
            (Path(purelib) / "scipy.py").write_text("# stub for bare PATH test\n", encoding="utf-8")

            prev_cwd = os.getcwd()
            try:
                # 1. Bare name with PATH=empty_venv and CWD=ready_venv/bin MUST use PATH (not CWD).
                os.chdir(ready_bin)
                with patch.dict(os.environ, {"PHOTONPILOT_L1_PYTHON": "python", "PATH": str(empty_bin)}), \
                     patch("photonpilot_worker.worker._has_module", return_value=True):
                    resolved = resolve_l1_python()
                    self.assertEqual(os.path.normcase(resolved), os.path.normcase(empty_python))
                    if os.name != "nt":
                        self.assertTrue(Path(resolved).is_symlink())
                    caps = Worker(client, "bare-empty-path", "demo", work_root).capabilities()
                self.assertNotIn("l1_scipy_fdms", caps["backends"])
                self.assertEqual(caps["missing_dependencies"]["l1_scipy_fdms"], ["numpy", "scipy"])

                # 2. Reverse: bare name with PATH=ready_venv and CWD=empty_venv/bin MUST advertise L1.
                os.chdir(empty_bin)
                with patch.dict(os.environ, {"PHOTONPILOT_L1_PYTHON": "python", "PATH": str(ready_bin)}), \
                     patch("photonpilot_worker.worker._has_module", return_value=False):
                    resolved_ready = resolve_l1_python()
                    self.assertEqual(os.path.normcase(resolved_ready), os.path.normcase(ready_python))
                    if os.name != "nt":
                        self.assertTrue(Path(resolved_ready).is_symlink())
                    caps_ready = Worker(client, "bare-ready-path", "demo", work_root).capabilities()
                self.assertIn("l1_scipy_fdms", caps_ready["backends"])
                self.assertNotIn("l1_scipy_fdms", caps_ready["missing_dependencies"])

                # 3. Bare name missing from PATH must fail closed even when CWD contains python.
                os.chdir(ready_bin)
                with patch.dict(os.environ, {"PHOTONPILOT_L1_PYTHON": "python", "PATH": ""}), \
                     patch("photonpilot_worker.worker._has_module", return_value=True):
                    self.assertEqual(resolve_l1_python(), "")
                    caps_none = Worker(client, "bare-no-path", "demo", work_root).capabilities()
                self.assertNotIn("l1_scipy_fdms", caps_none["backends"])
                self.assertEqual(caps_none["missing_dependencies"]["l1_scipy_fdms"], ["numpy", "scipy"])

                # 4. Explicit relative ./python still honors CWD over PATH.
                explicit_cwd = f".{os.sep}{exe_name}"
                with patch.dict(os.environ, {"PHOTONPILOT_L1_PYTHON": explicit_cwd, "PATH": str(empty_bin)}), \
                     patch("photonpilot_worker.worker._has_module", return_value=False):
                    self.assertEqual(os.path.normcase(resolve_l1_python()), os.path.normcase(ready_python))
                    caps_explicit = Worker(client, "explicit-cwd-bin", "demo", work_root).capabilities()
                self.assertIn("l1_scipy_fdms", caps_explicit["backends"])
            finally:
                os.chdir(prev_cwd)

    def test_windows_bare_command_pathext_python311_semantics_h3(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            empty_bin = root / "empty_bin"
            ready_bin = root / "ready_bin"
            empty_bin.mkdir()
            ready_bin.mkdir()
            empty_exe = empty_bin / "python.exe"
            ready_exe = ready_bin / "python.exe"
            for exe in (empty_exe, ready_exe):
                exe.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
                exe.chmod(0o755)

            prev_cwd = os.getcwd()
            try:
                # CWD has ready_bin/python.exe, PATH has only empty_bin -> bare 'python' and
                # 'python.exe' MUST resolve via PATHEXT against PATH, never CWD (Python 3.11+ safe).
                os.chdir(ready_bin)
                hit_bare = _resolve_windows_bare_on_path(
                    "python", str(empty_bin), pathext_env=".COM;.EXE;.BAT;.CMD", pathsep=";"
                )
                self.assertEqual(os.path.normcase(hit_bare), os.path.normcase(os.path.abspath(str(empty_exe))))
                hit_ext = _resolve_windows_bare_on_path(
                    "python.exe", str(empty_bin), pathext_env=".COM;.EXE;.BAT;.CMD", pathsep=";"
                )
                self.assertEqual(os.path.normcase(hit_ext), os.path.normcase(os.path.abspath(str(empty_exe))))

                # Empty PATH must fail closed even when CWD contains python.exe.
                self.assertEqual(
                    _resolve_windows_bare_on_path("python", "", pathext_env=".COM;.EXE", pathsep=";"),
                    "",
                )

                # Reverse with empty segments and quoted PATH entry resolves ready_bin/python.exe.
                os.chdir(empty_bin)
                hit_quoted = _resolve_windows_bare_on_path(
                    "python", f';;"{ready_bin}";', pathext_env=".COM;.EXE;.BAT;.CMD", pathsep=";"
                )
                self.assertEqual(os.path.normcase(hit_quoted), os.path.normcase(os.path.abspath(str(ready_exe))))

                # Symlinked PATH target is kept un-dereferenced (no Path.resolve()).
                if os.name != "nt":
                    link_bin = root / "link_bin"
                    link_bin.mkdir()
                    link_exe = link_bin / "python.exe"
                    os.symlink(empty_exe, link_exe)
                    hit_link = _resolve_windows_bare_on_path(
                        "python", str(link_bin), pathext_env=".COM;.EXE", pathsep=";"
                    )
                    self.assertEqual(hit_link, os.path.abspath(str(link_exe)))
                    self.assertTrue(Path(hit_link).is_symlink())
            finally:
                os.chdir(prev_cwd)

    def test_handle_job_and_run_job_reject_symlink_run_id_dir_h5(self):
        payload = b"('p1','TE',1,'p2',1,'transmission')\n"
        digest = hashlib.sha256(payload).hexdigest()
        client = Client("http://127.0.0.1:8080", "open-source-token-0123456789")
        fail_calls: list[dict] = []

        def fake_open(req, timeout=30):
            if req.full_url.endswith("/fail"):
                fail_calls.append(json.loads(req.data))
                return io.BytesIO(b'{"id":"run_h5_link","status":"failed"}')
            resp = io.BytesIO(payload)
            resp.headers = Message()
            resp.headers["X-Asset-Id"] = "asset_ok"
            resp.headers["X-Content-SHA256"] = digest
            resp.headers["Content-Disposition"] = 'attachment; filename="ok.sparam"'
            return resp

        run = {
            "id": "run_h5_link",
            "execution_mode": "demo",
            "budget": {"max_trials": 1, "timeout_seconds": 30},
            "required_capabilities": {"backend_id": "l1_sax_jax"},
            "spec": {
                "version": "2.0",
                "engine": "interconnect",
                "upstream_artifacts": [
                    {"role": "sparam_compact_model", "asset_id": "asset_ok", "sha256": digest}
                ],
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work_root = root / "work_root"
            work_root.mkdir()
            outside = root / "outside"
            outside.mkdir()
            run_dir = work_root / "run_h5_link"

            created_real_symlink = False
            try:
                os.symlink(outside, run_dir, target_is_directory=True)
                created_real_symlink = True
            except OSError:
                created_real_symlink = False

            os_worker = OpenSourceWorker(client, "wsl-h5-root", work_root, reject_host_paths=False)
            std_worker = Worker(client, "std-h5-root", "demo", work_root)
            if created_real_symlink:
                with patch.object(client.opener, "open", side_effect=fake_open):
                    with self.assertRaisesRegex(ValueError, "symlink"):
                        os_worker.handle_job(run, "lease_h5", "lid_h5")
                    std_worker.run_job(run, "lease_h5", lease_id="lid_h5")
                self.assertEqual(list(outside.iterdir()), [])
                self.assertEqual(len(fail_calls), 2)
                self.assertIn("symlink", fail_calls[0]["error"].lower())
                self.assertIn("symlink", fail_calls[1]["error"].lower())
            else:
                run_dir.mkdir()
                orig_is_symlink = Path.is_symlink

                def fake_is_symlink(p: Path) -> bool:
                    return p.name == "run_h5_link" or orig_is_symlink(p)

                with patch.object(Path, "is_symlink", fake_is_symlink), \
                     patch.object(client.opener, "open", side_effect=fake_open):
                    with self.assertRaisesRegex(ValueError, "symlink"):
                        os_worker.handle_job(run, "lease_h5", "lid_h5")
                    std_worker.run_job(run, "lease_h5", lease_id="lid_h5")
                self.assertEqual(list(outside.iterdir()), [])
                self.assertEqual(len(fail_calls), 2)

    def test_open_source_worker_blocks_poisoned_body_before_disk_write_h4(self):
        poison_bytes = b"('p1','TE',1,'p2',1,'transmission')\n# D:/demo LM_LICENSE_FILE=1055@host\n"
        poison_sha = hashlib.sha256(poison_bytes).hexdigest()
        client = Client("http://127.0.0.1:8080", "open-source-token-0123456789")

        def fake_open(req, timeout=30):
            if req.full_url.endswith("/fail"):
                return io.BytesIO(b'{"id":"run_h4","status":"failed"}')
            resp = io.BytesIO(poison_bytes)
            resp.headers = Message()
            resp.headers["X-Asset-Id"] = "asset_poison_1"
            resp.headers["X-Content-SHA256"] = poison_sha
            resp.headers["Content-Disposition"] = 'attachment; filename="clean.sparam"'
            return resp

        run = {
            "id": "run_h4",
            "execution_mode": "demo",
            "budget": {"max_trials": 1, "timeout_seconds": 30},
            "required_capabilities": {"backend_id": "l1_sax_jax"},
            "spec": {
                "version": "2.0",
                "engine": "interconnect",
                "upstream_artifacts": [
                    {"role": "sparam_compact_model", "asset_id": "asset_poison_1", "sha256": poison_sha}
                ],
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            work_root = Path(tmp) / "work"
            worker = OpenSourceWorker(client, "wsl-h4-py", work_root, reject_host_paths=False)
            with patch.object(client.opener, "open", side_effect=fake_open):
                with self.assertRaisesRegex(ValueError, "forbidden host path"):
                    worker.handle_job(run, "lease_h4", "lid_h4")
            # Poisoned body must NEVER be written to disk anywhere under work_root.
            written_files = [p for p in work_root.rglob("*") if p.is_file()]
            self.assertEqual(written_files, [])

        # Non-whitelisted binary (.mat) also refused in memory.
        with self.assertRaisesRegex(ValueError, "not an allowed remote text format"):
            validate_remote_artifact_bytes(".mat", b"MATLAB 5.0 MAT-file")

    def test_upstream_artifact_rejects_symlink_escape_h5_and_missing_asset_id_m2(self):
        payload = b"('p1','TE',1,'p2',1,'transmission')\n"
        digest = hashlib.sha256(payload).hexdigest()
        client = Client("http://127.0.0.1:8080", "worker-token-test-00000000")

        def make_resp(*, include_asset_id: bool = True, asset_id: str = "asset_ok"):
            resp = io.BytesIO(payload)
            resp.headers = Message()
            if include_asset_id:
                resp.headers["X-Asset-Id"] = asset_id
            resp.headers["X-Content-SHA256"] = digest
            resp.headers["Content-Disposition"] = 'attachment; filename="ok.sparam"'
            return resp

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work_dir = root / "job"
            work_dir.mkdir()
            outside = root / "outside"
            outside.mkdir()

            # M2: missing or mismatched X-Asset-Id must be rejected and write nothing.
            for kwargs in ({"include_asset_id": False}, {"include_asset_id": True, "asset_id": "asset_other"}):
                with patch.object(client.opener, "open", return_value=make_resp(**kwargs)):
                    with self.assertRaisesRegex(ValueError, "X-Asset-Id"):
                        client.upstream_artifact(
                            "run_m2", "w1", "lease", "asset_ok", "sparam_compact_model",
                            work_dir / "upstream_m2", expected_sha256=digest, trusted_root=work_dir,
                        )
            self.assertEqual([p for p in (work_dir / "upstream_m2").glob("*") if p.is_file()], [])

            # H5: symlink upstream directory pointing outside job dir must be rejected.
            symlink_dir = work_dir / "upstream"
            created_real_symlink = False
            try:
                os.symlink(outside, symlink_dir, target_is_directory=True)
                created_real_symlink = True
            except OSError:
                created_real_symlink = False

            if created_real_symlink:
                with patch.object(client.opener, "open", return_value=make_resp()):
                    with self.assertRaisesRegex(ValueError, "symlink"):
                        client.upstream_artifact(
                            "run_h5", "w1", "lease", "asset_ok", "sparam_compact_model",
                            symlink_dir, expected_sha256=digest, trusted_root=work_dir,
                        )
                self.assertEqual(list(outside.iterdir()), [])
            else:
                # Fallback check on Windows environments without symlink creation privileges.
                symlink_dir.mkdir()
                orig_is_symlink = Path.is_symlink

                def fake_is_symlink(p: Path) -> bool:
                    return p.name == "upstream" or orig_is_symlink(p)

                with patch.object(Path, "is_symlink", fake_is_symlink), \
                     patch.object(client.opener, "open", return_value=make_resp()):
                    with self.assertRaisesRegex(ValueError, "symlink"):
                        client.upstream_artifact(
                            "run_h5", "w1", "lease", "asset_ok", "sparam_compact_model",
                            symlink_dir, expected_sha256=digest, trusted_root=work_dir,
                        )
                self.assertEqual(list(outside.iterdir()), [])

    def test_cross_process_env_isolation_dev_and_wsl2_launcher_h6(self):
        # H6 part 1: scripts/service-env.mjs strips all *WORKER_TOKEN* vars from pi-harness.
        node_bin = shutil.which("node")
        if node_bin:
            script = (
                "import { filterServiceEnv } from './scripts/service-env.mjs';"
                "const src = {"
                "  API_TOKEN: 'u', WORKER_TOKEN: 'w', OPEN_SOURCE_WORKER_TOKEN: 'os1',"
                "  PHOTONPILOT_OPEN_SOURCE_WORKER_TOKEN: 'os2', HARNESS_TOKEN: 'h',"
                "  PI_API_KEY: 'llm', PATH: '/usr/bin'"
                "};"
                "console.log(JSON.stringify({"
                "  api: filterServiceEnv(src, 'api'),"
                "  harness: filterServiceEnv(src, 'pi-harness'),"
                "  worker: filterServiceEnv(src, 'worker'),"
                "  web: filterServiceEnv(src, 'web')"
                "}));"
            )
            proc = subprocess.run(
                [node_bin, "--input-type=module", "-e", script],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=15,
                check=True,
            )
            filtered = json.loads(proc.stdout)
            self.assertNotIn("WORKER_TOKEN", filtered["harness"])
            self.assertNotIn("OPEN_SOURCE_WORKER_TOKEN", filtered["harness"])
            self.assertNotIn("PHOTONPILOT_OPEN_SOURCE_WORKER_TOKEN", filtered["harness"])
            self.assertNotIn("API_TOKEN", filtered["harness"])
            self.assertEqual(filtered["harness"]["HARNESS_TOKEN"], "h")
            self.assertEqual(filtered["harness"]["PI_API_KEY"], "llm")
            self.assertEqual(filtered["api"]["OPEN_SOURCE_WORKER_TOKEN"], "os1")
            self.assertEqual(filtered["api"]["PHOTONPILOT_OPEN_SOURCE_WORKER_TOKEN"], "os2")
            self.assertEqual(set(filtered["worker"].keys()), {"WORKER_TOKEN", "PATH"})
            self.assertEqual(set(filtered["web"].keys()), {"PATH"})

        # H6 part 2: scripts/start-wsl2-open-source-worker.sh uses env -i allowlist,
        # stripping ANSYS_LICENSE, FLEXLM_LICENSE, LM_LICENSE_FILE, WORKER_TOKEN, etc.
        if os.name != "nt":
            with tempfile.TemporaryDirectory() as tmp:
                spy = Path(tmp) / "spy_python.sh"
                spy.write_text("#!/usr/bin/env bash\nenv\n", encoding="utf-8")
                spy.chmod(0o755)
                poisoned_env = {
                    "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                    "HOME": os.environ.get("HOME", tmp),
                    "PYTHON_BIN": str(spy),
                    "PHOTONPILOT_OPEN_SOURCE_WORKER_TOKEN": "os-token-allowlisted-12345678",
                    "PHOTONPILOT_CONTROL_PLANE_URL": "http://127.0.0.1:8080",
                    "ANSYS_LICENSE": "secret-ansys",
                    "FLEXLM_LICENSE": "1055@secret",
                    "ANSYSLMD_LICENSE_FILE": "1055@secret",
                    "LM_LICENSE_FILE": "1055@secret",
                    "LUMERICAL_PYTHON_PATH": "/opt/lumerical",
                    "WORKER_TOKEN": "commercial-worker-secret",
                    "API_TOKEN": "user-api-secret",
                    "HARNESS_TOKEN": "harness-secret",
                    "OPENAI_API_KEY": "sk-secret",
                }
                proc = subprocess.run(
                    ["bash", str(REPO_ROOT / "scripts" / "start-wsl2-open-source-worker.sh"), "--probe-only"],
                    env=poisoned_env,
                    capture_output=True,
                    text=True,
                    timeout=15,
                    check=True,
                )
                child_env = dict(
                    line.split("=", 1) for line in proc.stdout.splitlines() if "=" in line
                )
                self.assertEqual(child_env.get("PHOTONPILOT_OPEN_SOURCE_WORKER_TOKEN"), "os-token-allowlisted-12345678")
                self.assertEqual(child_env.get("PHOTONPILOT_CONTROL_PLANE_URL"), "http://127.0.0.1:8080")
                for forbidden in (
                    "ANSYS_LICENSE",
                    "FLEXLM_LICENSE",
                    "ANSYSLMD_LICENSE_FILE",
                    "LM_LICENSE_FILE",
                    "LUMERICAL_PYTHON_PATH",
                    "WORKER_TOKEN",
                    "API_TOKEN",
                    "HARNESS_TOKEN",
                    "OPENAI_API_KEY",
                ):
                    self.assertNotIn(forbidden, child_env, f"{forbidden} leaked through launcher")


if __name__ == "__main__":
    unittest.main()
