"""WSL2 / Linux open-source worker.

Outbound-only connection to the Go control plane using an independent open-source
worker token. Never listens on inbound sockets, never imports lumapi or commercial
Lumerical modules, never reads Ansys/Lumerical license environment variables, and
never accesses Windows drive or UNC paths.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import signal
import socket
import sys
import time
from tempfile import TemporaryDirectory
from pathlib import Path
from typing import Any, Callable

from . import __version__
from .guardrails import ALL_PACKS, CATALOG, backend_key, contract_digest, diagnosis
from .worker import Worker, femwell_missing, sax_missing, CONTROL_ERRORS, Client, InvalidResponse, _ensure_safe_dir_within, detect_runtime_kind

# Optional open-source backend dependencies probed via importlib.util.find_spec.
OPEN_SOURCE_BACKEND_MODULES: dict[str, tuple[str, ...]] = {
    "l1_scipy_fdms": ("numpy", "scipy"),
    "l1_scipy_fvm": ("numpy", "scipy"),
    "l1_sax_jax": ("sax", "jax"),
    "l1_femwell": ("femwell",),
    "l1_pymeep": ("meep",),
}

IMPLEMENTED_OPEN_SOURCE_BACKENDS: tuple[str, ...] = ("l1_sax_jax", "l1_femwell")

_WIN_DRIVE_RE = re.compile(r"(?ai)(?:^|[^a-z0-9_])[a-z]:[\\/]")
_WIN_UNC_RE = re.compile(r"""\\\\(?:[A-Za-z0-9_.-]+\\|[?.]\\)""")
_LICENSE_LEAK_RE = re.compile(
    r"(?ai)\b(?:lm_license_file|ansyslmd_license_file|ansysli_servers|ansys_license(?:_file)?|"
    r"lumerical_python_path|lumerical_mapping_file|flexlm_license(?:_file)?|lumapi)\b"
)
ALLOWED_REMOTE_TEXT_SUFFIXES = frozenset({".sparam", ".json", ".txt", ".csv"})


def validate_remote_artifact_bytes(suffix: str, data: bytes) -> None:
    """Validate remote artifact body in memory before writing to disk (H4)."""
    ext = suffix.lower()
    if ext not in ALLOWED_REMOTE_TEXT_SUFFIXES:
        raise ValueError(f"Artifact extension '{ext}' is not an allowed remote text format")
    if b"\x00" in data:
        raise ValueError("Remote text artifact contains binary NUL bytes")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("Remote text artifact is not valid UTF-8") from exc
    if contains_forbidden_host_content(text):
        raise ValueError("Remote artifact content contains forbidden host path or commercial license marker")
    if ext == ".json":
        parsed = json.loads(text)
        if contains_forbidden_host_content(parsed):
            raise ValueError("Remote JSON artifact contains forbidden host path or commercial license marker")


def contains_forbidden_host_content(value: Any) -> bool:
    """Detect Windows drive paths, UNC paths, or commercial Lumerical license markers."""
    if isinstance(value, str):
        return bool(
            _WIN_DRIVE_RE.search(value)
            or _WIN_UNC_RE.search(value)
            or _LICENSE_LEAK_RE.search(value)
        )
    if isinstance(value, dict):
        return any(
            contains_forbidden_host_content(k) or contains_forbidden_host_content(v)
            for k, v in value.items()
        )
    if isinstance(value, (list, tuple)):
        return any(contains_forbidden_host_content(item) for item in value)
    return False


def _module_available(name: str, find_spec_fn: Callable[[str], Any]) -> bool:
    try:
        return find_spec_fn(name) is not None
    except (ValueError, ModuleNotFoundError):
        return False


def probe_open_source_capabilities(
    *,
    implemented_backends: tuple[str, ...] = IMPLEMENTED_OPEN_SOURCE_BACKENDS,
    find_spec_fn: Callable[[str], Any] = importlib.util.find_spec,
    max_concurrency: int = 1,
    active_jobs: int = 0,
    runtime_kind: str | None = None,
    platform_name: str | None = None,
) -> dict[str, Any]:
    """Probe real optional Python packages and emit exact open-source capabilities.

    Backends with missing dependencies, disabled catalog entries, unimplemented
    solvers, or commercial provenance are never advertised as ready.
    """
    detected_kind, detected_platform = detect_runtime_kind()
    kind = runtime_kind or detected_kind
    plat = platform_name or detected_platform

    missing_dependencies: dict[str, list[str]] = {}
    ready_backends: list[str] = []
    engines: set[str] = set()
    tiers: set[str] = set()
    stacks: set[str] = set()
    packs: set[str] = set()

    implemented_set = set(implemented_backends)
    for backend_id, modules in OPEN_SOURCE_BACKEND_MODULES.items():
        cap = CATALOG["solver_backends"].get(backend_id)
        if not cap or cap.get("provenance") == "lumerical" or cap.get("tier") == "L2_high_fidelity_lumerical":
            continue
        missing = [mod for mod in modules if not _module_available(mod, find_spec_fn)]
        if not missing and backend_id == "l1_sax_jax" and backend_id in implemented_set:
            missing = sax_missing(sys.executable)
        if not missing and backend_id == "l1_femwell" and backend_id in implemented_set:
            if sys.platform != "linux" or kind not in ("linux", "wsl2-linux") or plat not in ("linux", "linux-wsl2", "wsl2-linux"):
                missing = ["linux"]
            else:
                missing = femwell_missing()
        if missing:
            missing_dependencies[backend_id] = missing
            continue
        if backend_id in implemented_set and cap.get("enabled"):
            ready_backends.append(backend_id)
            engines.update(cap.get("engines", ()))
            tiers.add(cap["tier"])
            stacks.update(cap.get("stacks", ()))
            packs.update([cap["device_pack"]] if "device_pack" in cap else ALL_PACKS)

    return {
        "engines": sorted(engines),
        "backends": sorted(ready_backends),
        "tiers": sorted(tiers),
        "stacks": sorted(stacks),
        "packs": sorted(packs),
        "worker_version": __version__,
        "contract_digest": contract_digest(),
        "max_concurrency": max_concurrency,
        "active_jobs": active_jobs,
        "missing_dependencies": missing_dependencies,
        "runtime_kind": kind,
        "platform": plat,
    }


class OpenSourceWorker:
    """Outbound-only WSL2/Linux open-source worker with SHA-256 asset checks."""

    def __init__(
        self,
        client: Client,
        worker_id: str,
        work_root: Path | str,
        *,
        max_concurrency: int = 1,
        implemented_backends: tuple[str, ...] = IMPLEMENTED_OPEN_SOURCE_BACKENDS,
        find_spec_fn: Callable[[str], Any] = importlib.util.find_spec,
        runtime_kind: str | None = None,
        platform_name: str | None = None,
        reject_host_paths: bool | None = None,
    ):
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", worker_id):
            raise ValueError("Invalid open-source WORKER_ID")
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be >= 1")
        raw_root = str(work_root)
        enforce_paths = (runtime_kind == "wsl2-linux" or os.name != "nt") if reject_host_paths is None else reject_host_paths
        if enforce_paths and contains_forbidden_host_content(raw_root):
            raise ValueError("Open-source worker work_root must not reference Windows drive or UNC paths")
        if Path(raw_root).is_symlink():
            raise ValueError("Refusing symlink work_root directory")
        self.client = client
        self.id = worker_id
        self.mode = "demo"
        self.max_concurrency = max_concurrency
        self.implemented_backends = tuple(implemented_backends)
        self.find_spec_fn = find_spec_fn
        self.runtime_kind = runtime_kind
        self.platform_name = platform_name
        self.work_root = Path(raw_root).resolve()
        self.work_root.mkdir(parents=True, exist_ok=True)
        self._caps = None
        self.runner = None
        self.stopping = False
        self.active_jobs = 0

    def stop(self, *_):
        self.stopping = True
        if self.runner:
            self.runner.stop()

    def capabilities(self) -> dict[str, Any]:
        # Match the full worker: smoke once per process, never during a live lease.
        if self._caps is not None:
            return {**self._caps, "active_jobs": self.active_jobs}
        self._caps = probe_open_source_capabilities(
            implemented_backends=self.implemented_backends,
            find_spec_fn=self.find_spec_fn,
            max_concurrency=self.max_concurrency,
            active_jobs=self.active_jobs,
            runtime_kind=self.runtime_kind,
            platform_name=self.platform_name,
        )
        return dict(self._caps)

    def register(self) -> dict[str, Any]:
        caps = self.capabilities()
        host = socket.gethostname()
        if contains_forbidden_host_content(host):
            host = "wsl2-open-source"
        resp = self.client.post(
            "/worker/register",
            {
                "id": self.id,
                "name": f"{host} · open-source",
                "mode": self.mode,
                **caps,
            },
        )
        if not isinstance(resp, dict):
            raise InvalidResponse("Invalid open-source worker registration response")
        return resp

    def heartbeat(self) -> dict[str, Any]:
        caps = self.capabilities()
        resp = self.client.post(
            "/worker/heartbeat",
            {
                "worker_id": self.id,
                "engines": caps["engines"],
                "backends": caps["backends"],
                "tiers": caps["tiers"],
                "stacks": caps["stacks"],
                "packs": caps["packs"],
                "worker_version": caps["worker_version"],
                "contract_digest": caps["contract_digest"],
                "max_concurrency": caps["max_concurrency"],
                "active_jobs": self.active_jobs,
                "missing_dependencies": caps["missing_dependencies"],
                "runtime_kind": caps["runtime_kind"],
                "platform": caps["platform"],
            },
        )
        if not isinstance(resp, dict):
            raise InvalidResponse("Invalid open-source worker heartbeat response")
        return resp

    def claim_once(self) -> dict[str, Any]:
        caps = self.capabilities()
        claim = self.client.post(
            "/worker/claim",
            {
                "worker_id": self.id,
                "mode": self.mode,
                "engines": caps["engines"],
                "backends": caps["backends"],
                "tiers": caps["tiers"],
                "stacks": caps["stacks"],
                "packs": caps["packs"],
                "worker_version": caps["worker_version"],
                "contract_digest": caps["contract_digest"],
                "max_concurrency": caps["max_concurrency"],
                "active_jobs": self.active_jobs,
                "missing_dependencies": caps["missing_dependencies"],
            },
        )
        if not isinstance(claim, dict) or "run" not in claim:
            raise InvalidResponse("Invalid claim response")
        return claim

    def fetch_upstream_artifacts(
        self,
        run: dict[str, Any],
        lease_token: str,
        lease_id: str,
        work_dir: Path,
    ) -> list[dict[str, str]]:
        """Download and SHA-256 verify all upstream artifacts strictly by opaque asset_id."""
        spec = run.get("spec") or {}
        refs = spec.get("upstream_artifacts") or []
        if not refs:
            return []
        upstream_dir = work_dir / "upstream"
        manifest: list[dict[str, str]] = []
        for ref in refs:
            asset_id = ref.get("asset_id", "")
            role = ref.get("role", "")
            pinned_sha = ref.get("sha256", "")
            if contains_forbidden_host_content(ref):
                raise ValueError("Upstream artifact reference contains forbidden host path or license data")
            digest, local_path = self.client.upstream_artifact(
                run["id"],
                self.id,
                lease_token,
                asset_id,
                role,
                upstream_dir,
                expected_sha256=pinned_sha,
                lease_id=lease_id,
                trusted_root=self.work_root,
                content_validator=validate_remote_artifact_bytes,
            )
            manifest.append(
                {
                    "role": role,
                    "asset_id": asset_id,
                    "sha256": digest,
                    "path": str(local_path.resolve()),
                }
            )
        return manifest

    def handle_job(self, run: dict[str, Any], lease_token: str, lease_id: str = "") -> None:
        """Validate isolation boundaries, verify assets, and safely refuse unimplemented solvers."""
        if not isinstance(run, dict) or not isinstance(run.get("id"), str):
            raise InvalidResponse("Invalid claimed run")
        run_id = run["id"]
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", run_id):
            raise InvalidResponse("Unsafe run identifier")
        if not isinstance(lease_token, str) or not lease_token.strip():
            raise InvalidResponse("Invalid lease token")

        credentials: dict[str, str] = {"worker_id": self.id, "lease_token": lease_token}
        if lease_id:
            credentials["lease_id"] = lease_id
        endpoint = f"/worker/runs/{run_id}"
        lease_dir = self.work_root / run_id / hashlib.sha256(lease_token.encode()).hexdigest()[:16]
        self.active_jobs += 1
        try:
            if run.get("execution_mode") != "demo":
                raise ValueError("Open-source worker refuses commercial Lumerical runs")
            if contains_forbidden_host_content(run):
                raise ValueError("Open-source worker refuses run payload containing host paths or license markers")
            work_dir = _ensure_safe_dir_within(self.work_root, lease_dir)
            frozen = run.get("required_capabilities") or {}
            backend_id = str(frozen.get("backend_id") or (run.get("spec") or {}).get("solver_backend") or "")
            if backend_id == "l2_lumerical_native":
                raise ValueError("Open-source worker refuses commercial backend l2_lumerical_native")
            if backend_id == "l1_femwell" and (run.get("source_asset_id") or run["spec"].get("upstream_artifacts")):
                raise ValueError("Femwell does not consume upstream assets")
            manifest = self.fetch_upstream_artifacts(run, lease_token, lease_id, work_dir)
            caps = self.capabilities()
            if backend_id not in IMPLEMENTED_OPEN_SOURCE_BACKENDS or backend_id not in caps["backends"]:
                msg = (
                    f"Unsupported open-source solver backend '{backend_id or 'unspecified'}' "
                    f"(no silent downgrade permitted)"
                )
                diag = diagnosis("GUARDRAIL_REJECTED", msg)["diagnostic"]
                self.client.post(endpoint + "/fail", {**credentials, "error": msg, "diagnostic": diag})
                return
            spec = run["spec"]
            cap = CATALOG["solver_backends"][backend_id]
            expected = dict(execution_mode="demo", engine=cap["engines"][0], fidelity_tier=cap["tier"],
                            device_pack=cap["device_pack"])
            if (spec.get("version") != "2.0" or spec.get("solver_backend") != backend_id
                    or any(spec.get(k) != v for k, v in expected.items())
                    or any(frozen.get(k) != v for k, v in dict(expected, backend_id=backend_id,
                           stack_id="soi_220nm", contract_digest=contract_digest()).items())):
                raise ValueError("Open-source job does not match frozen capabilities")
            if backend_id == "l1_sax_jax" and (len(manifest) != 1 or manifest[0]["role"] != "sparam_compact_model"
                                               or not spec["upstream_artifacts"][0].get("sha256")):
                raise ValueError("SAX job requires a pinned splitter")
            backend_key(spec)
            # Never write job files through pre-existing lease-directory links.
            with TemporaryDirectory(dir=work_dir) as isolated:
                self.runner = Worker(self.client, self.id, "demo", Path(isolated))
                self.runner.run_job(run, lease_token, lease_id, verified_manifest=manifest)
        except Exception as exc:
            try:
                if contains_forbidden_host_content(str(exc)):
                    exc = ValueError("Rejected unsafe open-source payload")
                diag = diagnosis("GUARDRAIL_REJECTED", str(exc)[:300])["diagnostic"]
                self.client.post(endpoint + "/fail", {**credentials, "error": str(exc)[:1500], "diagnostic": diag})
            except CONTROL_ERRORS:
                pass
            raise
        finally:
            self.runner = None
            self.active_jobs = max(0, self.active_jobs - 1)

    def serve(self, once: bool = False, *, poll_interval: float = 1.0, heartbeat_interval: float = 10.0) -> None:
        registered = False
        last_heartbeat = 0.0
        while not self.stopping:
            try:
                now = time.monotonic()
                if not registered:
                    self.register()
                    registered = True
                    last_heartbeat = now
                elif now - last_heartbeat >= heartbeat_interval:
                    self.heartbeat()
                    last_heartbeat = now
                claim = self.claim_once()
                if claim["run"] is not None:
                    try:
                        self.handle_job(claim["run"], claim.get("lease_token", ""), claim.get("lease_id", ""))
                    except Exception as exc:
                        # handle_job already reports failures with the original lease.
                        # Never retry the job or echo untrusted payloads here.
                        if once:
                            raise
                        print(f"Open-source job stopped: {type(exc).__name__}", file=sys.stderr, flush=True)
                    if once:
                        return
                elif once:
                    return
                else:
                    time.sleep(poll_interval)
            except CONTROL_ERRORS as exc:
                print(f"Open-source worker connection: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                registered = False
                if once:
                    raise
                time.sleep(2.0)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true", help="Register, poll once, and exit")
    parser.add_argument("--probe-only", action="store_true", help="Print probed open-source capabilities as JSON and exit")
    args = parser.parse_args(argv)

    max_conc = int(os.environ.get("PHOTONPILOT_MAX_CONCURRENCY", "1"))
    if args.probe_only:
        print(json.dumps(probe_open_source_capabilities(max_concurrency=max_conc), indent=2, sort_keys=True))
        return 0

    control_url = (
        os.environ.get("PHOTONPILOT_CONTROL_PLANE_URL")
        or os.environ.get("CONTROL_PLANE_URL")
        or "http://127.0.0.1:8080"
    )
    token = (
        os.environ.get("PHOTONPILOT_OPEN_SOURCE_WORKER_TOKEN")
        or os.environ.get("OPEN_SOURCE_WORKER_TOKEN")
        or ""
    )
    if not token:
        raise SystemExit("PHOTONPILOT_OPEN_SOURCE_WORKER_TOKEN (or OPEN_SOURCE_WORKER_TOKEN) is required")
    worker_id = (
        os.environ.get("PHOTONPILOT_OPEN_SOURCE_WORKER_ID")
        or os.environ.get("PHOTONPILOT_WORKER_ID")
        or os.environ.get("WORKER_ID")
        or "wsl2-open-source-worker"
    )
    runtime_kind = (
        os.environ.get("PHOTONPILOT_RUNTIME_KIND")
        or os.environ.get("PHOTONPILOT_WORKER_RUNTIME")
        or ""
    ).strip() or None
    work_dir = os.environ.get("PHOTONPILOT_WORK_DIR", ".data/open-source-worker")
    client = Client(control_url, token)
    worker = OpenSourceWorker(client, worker_id, work_dir, max_concurrency=max_conc, runtime_kind=runtime_kind)
    signal.signal(signal.SIGINT, worker.stop)
    signal.signal(signal.SIGTERM, worker.stop)
    print(f"PhotonPilot WSL2/Linux open-source worker id={worker_id} url={control_url}", flush=True)
    worker.serve(once=args.once)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
