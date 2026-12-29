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
)
from photonpilot_worker.worker import APIError, Client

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

        # Even if sax/jax/femwell/meep were installed, P2b-2 idle skeleton never advertises them ready.
        caps_all_present = probe_open_source_capabilities(find_spec_fn=lambda _: object())
        self.assertEqual(caps_all_present["backends"], [])
        self.assertEqual(caps_all_present["missing_dependencies"], {})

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
        with patch("sys.stdout", buf):
            rc = open_source_main(["--probe-only"])
        self.assertEqual(rc, 0)
        probed = json.loads(buf.getvalue())
        self.assertEqual(probed["backends"], [])
        self.assertEqual(probed["contract_digest"], contract_digest())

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


if __name__ == "__main__":
    unittest.main()
