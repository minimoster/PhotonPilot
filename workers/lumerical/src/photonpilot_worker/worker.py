"""Authenticated polling worker with leased jobs and bounded child processes."""

from __future__ import annotations

import argparse
from email.message import Message
import hashlib
import http.client
import importlib.util
import json
import os
import platform
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

from . import __version__
from .guardrails import ALL_PACKS, ALL_STACKS, CATALOG, contract_digest


def detect_runtime_kind() -> tuple[str, str]:
    """Return (runtime_kind, platform_label) without reading commercial env vars."""
    override = os.environ.get("PHOTONPILOT_RUNTIME_KIND", "").strip()
    allowed = {"windows-native", "wsl2-linux", "linux", "macos", "container"}
    if override in allowed:
        return override, override
    if sys.platform == "win32":
        return "windows-native", "windows"
    if sys.platform == "darwin":
        return "macos", "darwin"
    if sys.platform.startswith("linux"):
        is_wsl = bool(os.environ.get("WSL_DISTRO_NAME") or os.environ.get("WSL_INTEROP"))
        if not is_wsl:
            try:
                version = Path("/proc/version").read_text(encoding="utf-8", errors="ignore").lower()
                is_wsl = "microsoft" in version or "wsl" in version
            except OSError:
                is_wsl = False
        if is_wsl:
            return "wsl2-linux", "linux-wsl2"
        return "linux", "linux"
    return "linux", platform.system().lower() or "unknown"


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ValueError, ModuleNotFoundError):
        return False


_WIN_DEFAULT_PATHEXT = ".COM;.EXE;.BAT;.CMD"


def _win_pathext_candidates(name: str, pathext_env: str | None = None) -> list[str]:
    raw_exts = (
        pathext_env if pathext_env is not None else os.environ.get("PATHEXT")
    ) or _WIN_DEFAULT_PATHEXT
    exts: list[str] = []
    seen: set[str] = set()
    for part in raw_exts.split(";"):
        ext = part.strip().rstrip(".")
        if not ext:
            continue
        if not ext.startswith("."):
            ext = "." + ext
        key = ext.upper()
        if key not in seen:
            seen.add(key)
            exts.append(ext)
    candidates: list[str] = []
    if any(name.upper().endswith(ext.upper()) for ext in exts):
        candidates.append(name)
    for ext in exts:
        lower = name + ext.lower()
        candidates.append(lower)
        exact = name + ext
        if exact != lower:
            candidates.append(exact)
    return candidates


def _resolve_windows_bare_on_path(
    cmd: str,
    path_env: str,
    pathext_env: str | None = None,
    *,
    pathsep: str = os.pathsep,
) -> str:
    """Resolve a bare command across PATH entries using PATHEXT without CWD fallback."""
    names = _win_pathext_candidates(cmd, pathext_env)
    seen_dirs: set[str] = set()
    for raw_entry in path_env.split(pathsep):
        entry = raw_entry.strip().strip('"')
        if not entry:
            continue
        norm_dir = os.path.normcase(entry)
        if norm_dir in seen_dirs:
            continue
        seen_dirs.add(norm_dir)
        for filename in names:
            candidate = os.path.join(entry, filename)
            if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
                return os.path.abspath(candidate)
    return ""


def resolve_l1_python(raw_override: str | None = None) -> str:
    """Resolve the host-controlled Python interpreter used for L1 execution and probing.

    Anchors explicit paths (with a path separator or drive) against CWD and bare
    command names against PATH via shutil.which, without calling Path.resolve(),
    keeping Linux symlink venvs bound to their pyvenv.cfg while remaining valid when
    child jobs run with cwd=job_dir.
    """
    override = (
        os.environ.get("PHOTONPILOT_L1_PYTHON", "") if raw_override is None else raw_override
    ).strip()
    if not override:
        return os.path.abspath(sys.executable)
    has_path_prefix = (
        os.sep in override
        or (os.altsep is not None and os.altsep in override)
        or bool(os.path.splitdrive(override)[0])
    )
    if has_path_prefix:
        candidate = os.path.abspath(override)
        if not os.path.isfile(candidate) and os.name == "nt":
            for suffixed in _win_pathext_candidates(candidate):
                if os.path.isfile(suffixed) and os.access(suffixed, os.X_OK):
                    return os.path.abspath(suffixed)
        return candidate
    if os.name == "nt":
        # Avoid CPython win32 shutil.which prepending os.curdir ahead of PATH and
        # Python 3.11 shutil.which skipping PATHEXT for directory-qualified paths.
        path_env = os.environ.get("PATH")
        if path_env is not None:
            return _resolve_windows_bare_on_path(override, path_env)
    found = shutil.which(override)
    return os.path.abspath(found) if found else ""


def _ensure_safe_dir_within(trusted_root: Path, target_dir: Path) -> Path:
    """Create/validate target_dir strictly inside trusted_root without traversing symlinks."""
    if trusted_root.is_symlink():
        raise ValueError("Refusing symlink trusted_root directory")
    root_real = trusted_root.resolve()
    if not root_real.is_dir():
        raise ValueError("Trusted root directory does not exist")
    try:
        rel = target_dir.relative_to(trusted_root)
    except ValueError:
        try:
            rel = target_dir.relative_to(root_real)
        except ValueError as exc:
            raise ValueError("Target directory escapes trusted job root") from exc
    cur = root_real
    for part in rel.parts:
        if part in ("", "."):
            continue
        if part == "..":
            raise ValueError("Parent traversal is forbidden inside trusted job root")
        cur = cur / part
        if cur.is_symlink():
            raise ValueError(f"Refusing symlink directory segment '{part}'")
        if cur.exists():
            if not cur.is_dir():
                raise ValueError(f"Expected directory at '{part}'")
        else:
            cur.mkdir(mode=0o700)
        if cur.is_symlink():
            raise ValueError(f"Refusing symlink directory segment '{part}'")
    resolved = cur.resolve()
    try:
        resolved.relative_to(root_real)
    except ValueError as exc:
        raise ValueError("Resolved target directory escapes trusted job root") from exc
    return resolved


def _safe_write_bytes_no_symlink(trusted_root: Path, target_dir: Path, filename: str, data: bytes) -> Path:
    """Atomically write bytes inside a verified non-symlink directory without following symlinks."""
    if not re.fullmatch(r"[a-zA-Z0-9_.-]{1,200}", filename) or filename in (".", ".."):
        raise ValueError("Unsafe artifact filename")
    safe_dir = _ensure_safe_dir_within(trusted_root, target_dir)
    target = safe_dir / filename
    part = safe_dir / f".{filename}.{os.urandom(8).hex()}.part"
    if target.is_symlink() or part.is_symlink():
        raise ValueError("Refusing to write through a symbolic link")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    if hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY
    fd = os.open(str(part), flags, 0o600)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    try:
        if safe_dir.is_symlink() or target.is_symlink() or part.is_symlink():
            raise ValueError("Refusing symlink during artifact finalization")
        safe_dir.resolve().relative_to(trusted_root.resolve())
        part.replace(target)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    return target


class APIError(RuntimeError):
    def __init__(self, status: int, message: str):
        self.status = status
        super().__init__(message)


class InvalidResponse(ValueError):
    pass


CONTROL_ERRORS = (APIError, InvalidResponse, OSError, http.client.HTTPException, json.JSONDecodeError, UnicodeError)


class NoCredentialRedirect(urllib.request.HTTPRedirectHandler):
    """Authenticated worker requests must never forward credentials on redirects."""

    def redirect_request(self, request, fp, code, message, headers, new_url):
        raise APIError(code, "Control-plane redirects are disabled for authenticated worker requests")


# Matches the Go complete handler's decode limit.
COMPLETION_LIMIT = 24 << 20
# Go echoes the result in a Run. HTML escaping can turn each '&' into
# six bytes (144 MiB total). Allow another 16 MiB for Run metadata and evidence.
COMPLETION_RESPONSE_LIMIT = 6 * COMPLETION_LIMIT + (16 << 20)


def encode_json(body: dict[str, Any]) -> bytes:
    return json.dumps(body, allow_nan=False).encode()


class CompletionResponse(http.client.HTTPResponse):
    def _read_and_discard_trailer(self):
        # http.client accepts EOF instead of the final CRLF. Require the
        # terminator even after trailer fields, with a bounded trailer budget.
        remaining = 64 << 10
        while remaining:
            line = self.fp.readline(remaining)
            if not line.endswith(b"\r\n"):
                raise InvalidResponse("Incomplete completion trailer")
            if line == b"\r\n":
                return
            remaining -= len(line)
        raise InvalidResponse("Completion trailer too large")


class CompletionTransport:
    def do_open(self, http_class, req, **kwargs):
        if not getattr(req, "is_completion", False):
            return super().do_open(http_class, req, **kwargs)

        def connect(*args, **options):
            connection = http_class(*args, **options)
            connection.response_class = CompletionResponse
            return connection

        return super().do_open(connect, req, **kwargs)


class HTTPHandler(CompletionTransport, urllib.request.HTTPHandler):
    pass


class HTTPSHandler(CompletionTransport, urllib.request.HTTPSHandler):
    pass


class Client:
    def __init__(self, base: str, token: str):
        parsed = urlparse(base)
        if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username or parsed.password:
            raise ValueError("CONTROL_PLANE_URL must be an http(s) URL without embedded credentials")
        if not token:
            raise ValueError("WORKER_TOKEN is required")
        self.base = base.rstrip("/")
        self.token = token
        self.opener = urllib.request.build_opener(NoCredentialRedirect(), HTTPHandler(), HTTPSHandler())

    def post(self, path: str, body: dict[str, Any] | bytes) -> Any:
        request = urllib.request.Request(
            self.base + "/api" + path,
            data=body if isinstance(body, bytes) else encode_json(body),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.token}"},
            method="POST",
        )
        complete = re.fullmatch(r"/worker/runs/([^/]+)/complete", path)
        request.is_completion = complete is not None
        try:
            with self.opener.open(request, timeout=15) as response:
                if complete:
                    data = response.read(COMPLETION_RESPONSE_LIMIT + 1)
                    if len(data) > COMPLETION_RESPONSE_LIMIT:
                        raise InvalidResponse("Completion response too large")
                    # A bounded HTTPResponse.read can return short without raising.
                    lengths = response.headers.get_all("Content-Length", [])
                    encodings = response.headers.get_all("Transfer-Encoding", [])
                    if encodings and (lengths or [v.lower() for v in encodings] != ["chunked"]):
                        raise InvalidResponse("Ambiguous completion framing")
                    if any(str(len(data)) != length for length in lengths):
                        raise InvalidResponse("Incomplete completion response")
                    run = json.loads(data)
                    if (response.status != 200 or not isinstance(run, dict)
                            or run.get("id") != complete[1] or run.get("status") != "completed"):
                        raise InvalidResponse("Expected the completed run")
                    return run
                data = response.read(16 * 1024 * 1024)
                if not data and path == "/worker/register":
                    raise InvalidResponse("Empty registration response")
                return json.loads(data) if data else {}
        except urllib.error.HTTPError as exc:
            raw = exc.read(2000).decode(errors="replace")
            raise APIError(exc.code, f"Control plane returned {exc.code}: {raw}") from exc

    def upload_artifact(self, run_id, worker_id, lease, path, lease_id: str = ""):
        roles = {".mat": "temperature_map", ".sparam": "sparam_compact_model",
                 "project_manifest.json": "project_manifest"}
        role = roles.get(path.name) or roles.get(path.suffix)
        if not role or not lease or not re.fullmatch(r"[a-zA-Z0-9_.-]+", path.name):
            raise ValueError("Invalid artifact or lease")
        boundary = os.urandom(24).hex()
        content = path.read_bytes()
        digest = hashlib.sha256(content).hexdigest()
        header = (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
                  f'filename="{path.name}"\r\nContent-Type: application/octet-stream\r\n\r\n')
        req_headers = {
            "Authorization": f"Bearer {self.token}",
            "X-Worker-Id": worker_id,
            "X-Lease-Token": lease,
            "X-Content-SHA256": digest,
            "Content-Type": f"multipart/form-data; boundary={boundary}",
        }
        if lease_id:
            req_headers["X-Lease-Id"] = lease_id
        request = urllib.request.Request(
            self.base + f"/api/worker/runs/{run_id}/artifacts",
            data=header.encode() + content + f"\r\n--{boundary}--\r\n".encode(),
            headers=req_headers,
        )
        try:
            with self.opener.open(request, timeout=60) as response:
                asset = json.load(response)
        except urllib.error.HTTPError as exc:
            raw = exc.read(2000).decode(errors="replace")
            raise APIError(exc.code, f"Control plane returned {exc.code}: {raw}") from exc
        if asset["run_id"] != run_id or asset["sha256"] != digest:
            raise ValueError("Artifact identity mismatch")
        return {"role": role, "asset_id": asset["id"], "sha256": asset["sha256"]}

    def source(
        self,
        run_id: str,
        worker_id: str,
        lease_token: str,
        destination: Path,
        lease_id: str = "",
        expected_asset_id: str = "",
        trusted_root: Path | None = None,
    ) -> tuple[str, Path]:
        root = trusted_root if trusted_root is not None else destination.parent
        _ensure_safe_dir_within(root, destination.parent)
        req_headers = {"Authorization": f"Bearer {self.token}", "X-Worker-Id": worker_id, "X-Lease-Token": lease_token}
        if lease_id:
            req_headers["X-Lease-Id"] = lease_id
        request = urllib.request.Request(
            self.base + f"/api/worker/runs/{run_id}/source",
            headers=req_headers,
        )
        hasher = hashlib.sha256()
        total = 0
        limit = int(os.environ.get("MAX_ASSET_BYTES", 256 << 20))
        chunks = bytearray()
        with self.opener.open(request, timeout=20) as response:
            header_asset = response.headers.get("X-Asset-Id", "")
            if not header_asset or (expected_asset_id and header_asset != expected_asset_id):
                raise ValueError("Source response is missing or mismatched X-Asset-Id")
            expected_hash = response.headers.get("X-Content-SHA256", "")
            if not re.fullmatch(r"[a-fA-F0-9]{64}", expected_hash):
                raise ValueError("Source response is missing its SHA-256 integrity header")
            while chunk := response.read(65536):
                total += len(chunk)
                if total > limit:
                    raise ValueError("Source project exceeds MAX_ASSET_BYTES")
                hasher.update(chunk)
                chunks.extend(chunk)
            headers = Message()
            headers["Content-Disposition"] = response.headers.get("Content-Disposition", "")
            suffix = Path(headers.get_filename() or "source.fsp").suffix.lower()
        digest = hasher.hexdigest()
        if digest != expected_hash.lower():
            raise ValueError("Downloaded source does not match its stored SHA-256")
        if suffix not in {".fsp", ".lms", ".ldev", ".icp"}:
            raise ValueError("Unsupported project extension")
        # Never trust the server filename as a local path; write safely without following symlinks.
        source = _safe_write_bytes_no_symlink(root, destination.parent, f"{destination.stem}{suffix}", bytes(chunks))
        return digest, source

    def upstream_artifact(
        self,
        run_id: str,
        worker_id: str,
        lease_token: str,
        asset_id: str,
        role: str,
        destination_dir: Path,
        expected_sha256: str = "",
        lease_id: str = "",
        trusted_root: Path | None = None,
        content_validator: Callable[[str, bytes], None] | None = None,
    ) -> tuple[str, Path]:
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,160}", asset_id):
            raise ValueError("Unsafe upstream asset identifier")
        expected_suffix = {"temperature_map": ".mat", "sparam_compact_model": ".sparam", "project_manifest": ".json"}.get(role)
        if not expected_suffix:
            raise ValueError(f"Unsupported upstream artifact role '{role}'")
        root = trusted_root if trusted_root is not None else destination_dir.parent
        # Validate target directory containment & symlink safety BEFORE downloading or writing.
        _ensure_safe_dir_within(root, destination_dir)
        req_headers = {"Authorization": f"Bearer {self.token}", "X-Worker-Id": worker_id, "X-Lease-Token": lease_token}
        if lease_id:
            req_headers["X-Lease-Id"] = lease_id
        if expected_sha256:
            req_headers["X-Expected-SHA256"] = expected_sha256
        request = urllib.request.Request(
            self.base + f"/api/worker/runs/{run_id}/upstream/{asset_id}",
            headers=req_headers,
        )
        hasher = hashlib.sha256()
        total = 0
        limit = int(os.environ.get("MAX_ASSET_BYTES", 256 << 20))
        chunks = bytearray()
        try:
            with self.opener.open(request, timeout=30) as response:
                header_asset = response.headers.get("X-Asset-Id", "")
                if header_asset != asset_id:
                    raise ValueError("Upstream artifact response is missing or mismatched X-Asset-Id")
                header_hash = response.headers.get("X-Content-SHA256", "")
                if not re.fullmatch(r"[a-fA-F0-9]{64}", header_hash):
                    raise ValueError("Upstream artifact response is missing its SHA-256 integrity header")
                while chunk := response.read(65536):
                    total += len(chunk)
                    if total > limit:
                        raise ValueError("Upstream artifact exceeds MAX_ASSET_BYTES")
                    hasher.update(chunk)
                    chunks.extend(chunk)
                headers = Message()
                headers["Content-Disposition"] = response.headers.get("Content-Disposition", "")
                suffix = Path(headers.get_filename() or f"{asset_id}{expected_suffix}").suffix.lower()
        except urllib.error.HTTPError as exc:
            raw = exc.read(2000).decode(errors="replace")
            raise APIError(exc.code, f"Control plane returned {exc.code}: {raw}") from exc
        digest = hasher.hexdigest()
        if digest != header_hash.lower():
            raise ValueError("Downloaded upstream artifact does not match X-Content-SHA256")
        if expected_sha256 and digest != expected_sha256.lower():
            raise ValueError("Downloaded upstream artifact does not match spec pinned SHA-256")
        if suffix != expected_suffix:
            raise ValueError(f"Upstream artifact extension '{suffix}' does not match role '{role}'")
        data = bytes(chunks)
        if content_validator is not None:
            content_validator(suffix, data)
        target = _safe_write_bytes_no_symlink(root, destination_dir, f"{asset_id}{suffix}", data)
        return digest, target


def numerical_environment():
    allowed = {"PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "TMPDIR", "HOME", "USERPROFILE",
               "APPDATA", "LOCALAPPDATA", "LD_LIBRARY_PATH"}
    return {**{k: os.environ[k] for k in allowed if k in os.environ},
            "PYTHONPATH": str(Path(__file__).resolve().parents[1])}


def sax_environment():
    return {**numerical_environment(), "JAX_PLATFORMS": "cpu"}


def femwell_environment():
    return {**numerical_environment(), "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1", "MPLBACKEND": "Agg"}


def femwell_missing() -> list[str]:
    try:
        probe = subprocess.run(
            [sys.executable, "-c", "from photonpilot_worker.engines.femwell_solver import smoke; smoke(); print('femwell-ok')"],
            env=femwell_environment(), timeout=45, capture_output=True, check=False)
        if probe.returncode == 0 and probe.stdout.strip().endswith(b"femwell-ok"):
            return []
    except (OSError, subprocess.TimeoutExpired):
        pass
    return ["femwell"]


def sax_missing(python: str) -> list[str]:
    # Probe in the actual solver interpreter. A native initialization crash must
    # never take down registration or enable an untested backend.
    if not python or not os.path.isfile(python):
        return ["sax", "jax"]
    if os.path.abspath(python) == os.path.abspath(sys.executable):
        missing = [m for m in ("sax", "jax") if not _has_module(m)]
        if missing:
            return missing
    try:
        check = subprocess.run(
            [python, "-c", "from photonpilot_worker.engines.sax_jax_solver import smoke; smoke(); print('sax-cpu-ok')"],
            env=sax_environment(), timeout=45, capture_output=True, check=False)
        if check.returncode == 0 and check.stdout.strip().endswith(b"sax-cpu-ok"):
            return []
    except (OSError, subprocess.TimeoutExpired):
        pass
    return ["sax", "jax"]


def solver_environment() -> dict[str, str]:
    allowed = {"PATH", "PYTHONPATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "TMPDIR", "HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "LD_LIBRARY_PATH", "DISPLAY", "QT_QPA_PLATFORM"}
    return  {key: value for key, value in os.environ.items() if key in allowed or key.startswith(("LUMERICAL_", "ANSYS", "LM_LICENSE")) and not any(part in key.upper() for part in ("TOKEN", "SECRET", "PASSWORD", "KEY"))}


def start_job(command, **kwargs):
    if os.name == "nt":
        from .windows_job import start
        return start(command, **kwargs)
    return subprocess.Popen(command, start_new_session=True, **kwargs)


def terminate_tree(process: subprocess.Popen) -> None:
    if os.name == "nt":
        from .windows_job import stop
        if not stop(process) and process.poll() is None:
            try:
                subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                               env=solver_environment(), capture_output=True, timeout=15, check=False)
            except (OSError, subprocess.TimeoutExpired):
                pass
            if process.poll() is None:
                process.kill()
    else:
        # The group may outlive its leader. Never skip group cleanup merely
        # because the Python job process already exited.
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        # A native solver child may ignore SIGTERM after its Python parent
        # exits. Fence the remaining group even when wait() succeeded.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        raise RuntimeError("Could not confirm local job-process termination")


class Worker:
    heartbeat_interval = 2.0

    def __init__(self, client: Client, worker_id: str, mode: str, work_root: Path, *, max_concurrency: int = 1):
        if mode not in ("demo", "lumerical"):
            raise ValueError("WORKER_MODE must be demo or lumerical")
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", worker_id):
            raise ValueError("Invalid WORKER_ID")
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be >= 1")
        if work_root.is_symlink():
            raise ValueError("Refusing symlink work_root directory")
        self.client, self.id, self.mode = client, worker_id, mode
        self.max_concurrency = max_concurrency
        self.work_root = work_root.resolve()
        self.work_root.mkdir(parents=True, exist_ok=True)
        self._l1_python_env_raw = os.environ.get("PHOTONPILOT_L1_PYTHON", "").strip()
        self._l1_python = resolve_l1_python(self._l1_python_env_raw)
        self.stopping = False
        self.active: subprocess.Popen | None = None

    def _resolve_l1_python(self) -> tuple[str, bool]:
        current_raw = os.environ.get("PHOTONPILOT_L1_PYTHON", "").strip()
        if current_raw == self._l1_python_env_raw:
            return self._l1_python, bool(current_raw)
        return resolve_l1_python(current_raw), bool(current_raw)

    def _probe_l1_scipy_missing(self) -> list[str]:
        target_python, has_override = self._resolve_l1_python()
        # Do NOT call Path.resolve() to compare interpreters: on Linux a default symlink
        # venv (`python -m venv --without-pip`) symlinks to the base binary while isolating
        # site-packages via pyvenv.cfg beside the un-dereferenced symlink path.
        if not has_override and os.path.abspath(target_python) == os.path.abspath(sys.executable):
            return [mod for mod in ("numpy", "scipy") if not _has_module(mod)]
        if not os.path.isfile(target_python):
            return ["numpy", "scipy"]
        probe_env = {
            k: v
            for k, v in os.environ.items()
            if k in ("PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "TMPDIR", "HOME", "USERPROFILE", "LD_LIBRARY_PATH")
        }
        probe_code = (
            "import importlib.util, json; "
            "print(json.dumps([m for m in ('numpy', 'scipy') if importlib.util.find_spec(m) is None]))"
        )
        try:
            proc = subprocess.run(
                [target_python, "-c", probe_code],
                env=probe_env,
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            if proc.returncode == 0:
                parsed = json.loads(proc.stdout.strip())
                if isinstance(parsed, list) and all(isinstance(x, str) for x in parsed):
                    return parsed
        except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError, ValueError):
            pass
        return ["numpy", "scipy"]

    def capabilities(self, active_jobs: int = 0) -> dict[str, Any]:
        from .engines import ALL_V2_ENGINES
        from .engines.runner import ADAPTERS
        from .engines.session import probe_capabilities

        runtime_kind, platform_label = detect_runtime_kind()
        missing_dependencies: dict[str, list[str]] = {}
        backends: list[str] = []
        engines: list[str] = []
        tiers: list[str] = []
        stacks: list[str] = []
        packs: list[str] = []

        if self.mode == "demo":
            backends.append("l0_analytic")
            tiers.append("L0_analytic")
            engines = sorted(ALL_V2_ENGINES)
            stacks = list(ALL_STACKS)
            packs = list(ALL_PACKS)
            sax_errors = sax_missing(self._resolve_l1_python()[0])
            if sax_errors:
                missing_dependencies["l1_sax_jax"] = sax_errors
            else:
                backends.append("l1_sax_jax")
                tiers.append("L1_fast_physics")
            l1_missing = self._probe_l1_scipy_missing()
            if l1_missing:
                missing_dependencies["l1_scipy_fdms"] = list(l1_missing)
                missing_dependencies["l1_scipy_fvm"] = list(l1_missing)
            else:
                backends.extend(["l1_scipy_fdms", "l1_scipy_fvm"])
                if "L1_fast_physics" not in tiers:
                    tiers.append("L1_fast_physics")
        else:
            if ADAPTERS:
                available = probe_capabilities()["engines"]
                engines = sorted({key[0] for key in ADAPTERS if key[0] in available})
            if engines:
                backends = ["l2_lumerical_native"]
                tiers = ["L2_high_fidelity_lumerical"]
                stacks = list(ALL_STACKS)
                packs = list(ALL_PACKS)
            else:
                missing_dependencies["l2_lumerical_native"] = ["lumapi"]

        return {
            "engines": engines,
            "backends": backends,
            "tiers": tiers,
            "stacks": stacks,
            "packs": packs,
            "worker_version": __version__,
            "contract_digest": contract_digest(),
            "max_concurrency": self.max_concurrency,
            "active_jobs": active_jobs,
            "missing_dependencies": missing_dependencies,
            "runtime_kind": runtime_kind,
            "platform": platform_label,
        }

    def stop(self, *_):
        self.stopping = True
        if self.active is not None:
            terminate_tree(self.active)

    def _heartbeat_cancelled(self, endpoint: str, body: dict[str, Any], phase: str) -> bool:
        # Only fixed categories may reach stderr or the persisted failure event.
        try:
            reply = self.client.post(endpoint + "/heartbeat", body)
        except APIError as exc:
            reason = f"HTTP {exc.status}"
        except (ValueError, RecursionError):
            reason = "invalid response"
        except (OSError, http.client.HTTPException):
            reason = "communication error"
        except Exception:
            reason = "unexpected error"
        else:
            if isinstance(reply, dict) and isinstance(reply.get("cancelled"), bool):
                return reply["cancelled"]
            reason = "invalid response"
        raise ValueError(f"Heartbeat {phase}: {reason}; lease renewal unconfirmed")

    def _upload_artifacts(self, artifacts: Path, run_id: str, credentials: dict[str, str]) -> list | None:
        paths = sorted(artifacts.iterdir())
        if not paths:
            return []
        stop = threading.Event()
        gate = threading.Lock()
        cancelled = False
        failure = None

        def renew():
            nonlocal cancelled, failure
            while not stop.wait(self.heartbeat_interval):
                with gate:
                    try:
                        cancelled = self._heartbeat_cancelled(
                            f"/worker/runs/{run_id}", credentials, "during artifact upload"
                        )
                    except Exception as exc:
                        failure = exc
                        return
                    if cancelled:
                        return

        refs = []
        upload_error = None
        thread = threading.Thread(target=renew, name="artifact-heartbeat")
        thread.start()
        try:
            for path in paths:
                if path.is_symlink() or not path.is_file() or path.resolve().parent != artifacts.resolve():
                    raise ValueError("Invalid artifact path")
                # Wait for any pending renewal before admitting the next file.
                with gate:
                    if cancelled or failure is not None or self.stopping:
                        break
                upload_kwargs = {"lease_id": credentials["lease_id"]} if credentials.get("lease_id") else {}
                refs.append(self.client.upload_artifact(run_id, self.id, credentials["lease_token"], path, **upload_kwargs))
        except Exception as exc:
            upload_error = exc
        finally:
            stop.set()
            thread.join()
        if failure is not None:
            raise failure
        if cancelled:
            return None
        if upload_error is not None:
            raise upload_error
        if self.stopping:
            raise RuntimeError("Worker stopped during artifact upload")
        return refs

    def _validate_job(self, run: object, lease: object) -> None:
        if not isinstance(run, dict) or not isinstance(run.get("id"), str):
            raise InvalidResponse("Invalid claimed run")
        run_id = run["id"]
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", run_id):
            raise InvalidResponse("Unsafe run identifier")
        if run.get("execution_mode") != self.mode:
            raise InvalidResponse("Claimed job does not match this worker mode")
        if not isinstance(lease, str) or not lease.strip():
            raise InvalidResponse("Invalid lease token")
        lease.encode("utf-8")

    def run_job(self, run: dict[str, Any], lease: str, lease_id: str = "", *, verified_manifest=None) -> None:
        self._validate_job(run, lease)
        run_id = run["id"]
        # Lease-specific directories prevent an old attempt overwriting a new one.
        # Validate every segment starting from top-level work_root (including run_id).
        lease_dir = self.work_root / run_id / hashlib.sha256(lease.encode()).hexdigest()[:16]
        credentials = {"worker_id": self.id, "lease_token": lease}
        if lease_id:
            credentials["lease_id"] = lease_id
        endpoint = f"/worker/runs/{run_id}"
        submitting = False
        failure_data = {}
        try:
            work_dir = _ensure_safe_dir_within(self.work_root, lease_dir)
            source = work_dir / "source.fsp"
            if self.mode == "lumerical" and run.get("spec", {}).get("project_source", {}).get("mode") != "parameterized_builder":
                if not run.get("source_asset_id"):
                    raise ValueError("A real existing-project run needs an uploaded source asset")
                source_kwargs: dict[str, Any] = {
                    "expected_asset_id": str(run["source_asset_id"]),
                    "trusted_root": self.work_root,
                }
                if lease_id:
                    source_kwargs["lease_id"] = lease_id
                source_hash, source = self.client.source(run_id, self.id, lease, work_dir / "source.part", **source_kwargs)
                (work_dir / "source-sha256.txt").write_text(source_hash + "\n", encoding="utf-8")
            spec = run.get("spec") or {}
            if spec.get("version") == "2.0" and spec.get("upstream_artifacts"):
                upstream_dir = work_dir / "upstream"
                # Open-source jobs already fetched and scanned the pinned assets.
                manifest: list[dict[str, str]] = list(verified_manifest or ())
                pending = spec["upstream_artifacts"] if verified_manifest is None else ()
                for ref in pending:
                    up_kwargs = {"expected_sha256": ref.get("sha256", ""), "trusted_root": self.work_root}
                    if lease_id:
                        up_kwargs["lease_id"] = lease_id
                    digest, local_path = self.client.upstream_artifact(
                        run_id,
                        self.id,
                        lease,
                        ref["asset_id"],
                        ref["role"],
                        upstream_dir,
                        **up_kwargs,
                    )
                    manifest.append({
                        "role": ref["role"],
                        "asset_id": ref["asset_id"],
                        "sha256": digest,
                        "path": str(local_path.resolve()),
                    })
                _ensure_safe_dir_within(self.work_root, upstream_dir)
                (upstream_dir / "manifest.json").write_text(
                    json.dumps(manifest, allow_nan=False, indent=2), encoding="utf-8"
                )
            job_file = work_dir / "job.json"
            result_file = work_dir / "result.json"
            result_file.unlink(missing_ok=True)
            job_file.write_text(json.dumps(run, allow_nan=False, ensure_ascii=False), encoding="utf-8")
            message = "Starting isolated analytic demonstration" if self.mode == "demo" else "Starting native experiment"
            if spec.get("fidelity_tier") == "L1_fast_physics":
                message = "Starting isolated open numerical experiment"
            self.client.post(endpoint + "/events", {**credentials, "type": "progress", "message": message})
            python_bin = os.path.abspath(sys.executable)
            if run.get("spec", {}).get("fidelity_tier") == "L1_fast_physics" and run["spec"]["execution_mode"] == "demo":
                # Host-controlled path, never supplied by user spec or model.
                if verified_manifest is None:
                    python_bin, _ = self._resolve_l1_python()
                if not python_bin:
                    raise FileNotFoundError("Configured PHOTONPILOT_L1_PYTHON executable was not found on PATH")
            command = [python_bin, "-m", "photonpilot_worker.execute", "--job-file", str(job_file), "--result-file", str(result_file), "--work-dir", str(work_dir), "--source-file", str(source.resolve())]
            # Provider and control-plane tokens are not passed to the solver child.
            if spec.get("solver_backend") == "l1_femwell":
                child_env = femwell_environment()
            else:
                child_env = sax_environment() if spec.get("solver_backend") == "l1_sax_jax" else solver_environment()
            # Progress includes µm; redirected logs must also work on Windows GBK hosts.
            child_env["PYTHONIOENCODING"] = "utf-8"
            # The job cwd differs from the worker cwd; preserve import/config
            # resolution without leaking provider credentials into the child.
            source_root = str(Path(__file__).resolve().parents[1])
            inherited_paths = [str(Path(path).resolve()) for path in child_env.get("PYTHONPATH", "").split(os.pathsep) if path]
            child_env["PYTHONPATH"] = os.pathsep.join([source_root, *inherited_paths])
            for key in ("LUMERICAL_MAPPING_FILE", "LUMERICAL_PYTHON_PATH"):
                if key in child_env:
                    child_env[key] = str(Path(child_env[key]).resolve())
            child_env["PYTHONUNBUFFERED"] = "1"
            start = time.monotonic()
            timeout = run["budget"]["timeout_seconds"]
            with (work_dir / "solver.log").open("wb") as log:
                self.active = start_job(command, stdout=log, stderr=subprocess.STDOUT, cwd=str(work_dir), env=child_env)
                next_heartbeat = 0.0
                while self.active.poll() is None:
                    if self.stopping:
                        raise RuntimeError("Worker is stopping")
                    now = time.monotonic()
                    if now - start > timeout:
                        raise TimeoutError("Authorized solver time budget exhausted")
                    if now >= next_heartbeat:
                        # On a lost control connection, stop instead of executing beyond an uncertain lease.
                        if self._heartbeat_cancelled(
                            endpoint, {**credentials, "message": "Solver job process is active"}, "while running"
                        ):
                            terminate_tree(self.active)
                            return
                        next_heartbeat = now + self.heartbeat_interval
                    time.sleep(0.2)
                returncode = self.active.returncode
            if self.stopping:
                raise RuntimeError("Worker stopped before result submission")
            if self._heartbeat_cancelled(endpoint, credentials, "before submission"):
                return
            if not result_file.exists():
                raise RuntimeError(f"Solver process exited {returncode} without a result envelope")
            payload = json.loads(result_file.read_text(encoding="utf-8"))
            if payload.get("error"):
                if "diagnostic" in payload:
                    failure_data["diagnostic"] = payload["diagnostic"]
                raise RuntimeError(payload["error"])
            if returncode != 0:
                raise RuntimeError(f"Solver process exited {returncode}")
            submit_result = payload["result"]
            if run.get("spec", {}).get("version") == "2.0":
                artifacts = work_dir / "artifacts"
                if artifacts.is_dir() and not artifacts.is_symlink():
                    refs = self._upload_artifacts(artifacts, run_id, credentials)
                    if refs is None:
                        return
                    if refs:
                        submit_result = {**submit_result, "produced_artifacts": refs}
                # Per v2 contract, omit local evidence_bundle on initial submission so Go seals
                # the canonical SHA-256 over Go's typed JSON including produced_artifacts.
                submit_result = {k: v for k, v in submit_result.items() if k != "evidence_bundle"}
            extra = {"diagnostic": payload["diagnostic"]} if "diagnostic" in payload else {}
            frozen = run.get("required_capabilities")
            if isinstance(frozen, dict):
                extra.update({
                    "execution_mode": run.get("execution_mode", frozen.get("execution_mode", "")),
                    "engine": spec.get("engine") or frozen.get("engine", ""),
                    "backend_id": submit_result.get("backend_id") or frozen.get("backend_id", ""),
                    "fidelity_tier": submit_result.get("fidelity_tier") or frozen.get("fidelity_tier", ""),
                })
            completion = encode_json({**credentials, **extra, "result": submit_result})
            if len(completion) > COMPLETION_LIMIT:
                # Uploads and encoding may have outlived the lease.
                message = f"Completion request too large ({len(completion)} bytes, limit {COMPLETION_LIMIT} bytes)"
                try:
                    if self._heartbeat_cancelled(endpoint, credentials, "during oversize recheck"):
                        return
                except ValueError as exc:
                    print(f"{exc}. {message}", file=sys.stderr, flush=True)
                    return
                raise RuntimeError(message)
            submitting = True
            self.client.post(endpoint + "/complete", completion)
            print(f"Completed {run_id} ({self.mode})", flush=True)
        except Exception as exc:
            # Only a validation rejection confirms that completion did not commit.
            if submitting and not (isinstance(exc, APIError) and exc.status == 400):
                print(f"Completion unconfirmed for {run_id}: {type(exc).__name__}", file=sys.stderr, flush=True)
                return
            if self.active is not None:
                terminate_tree(self.active)
            try:
                if verified_manifest is not None:
                    backend = (run.get("required_capabilities") or {}).get("backend_id")
                    label = {"l1_sax_jax": "SAX", "l1_femwell": "Femwell"}.get(backend, "numerical")
                    self.client.post(endpoint + "/fail", {**credentials, "error": f"Open-source {label} job failed"})
                else:
                    self.client.post(endpoint + "/fail", {**credentials, **failure_data, "error": str(exc)[:1500]})
            except CONTROL_ERRORS:
                # A cancelled/expired lease must remain terminal. Never retry completion.
                pass
            if verified_manifest is not None:
                print(f"Open-source job {run_id} stopped: {type(exc).__name__}", file=sys.stderr, flush=True)
            else:
                print(f"Job {run_id} stopped: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        finally:
            active, self.active = self.active, None
            if os.name == "nt" and active is not None and vars(active).get("_worker_job"):
                terminate_tree(active)

    def serve(self, once: bool = False):
        caps = self.capabilities(active_jobs=0)
        last_registration = 0.0
        while not self.stopping:
            try:
                if time.monotonic() - last_registration >= 10:
                    registration = self.client.post("/worker/register", {
                        "id": self.id,
                        "name": f"{socket.gethostname()} · {self.mode}",
                        "mode": self.mode,
                        **caps,
                    })
                    if not isinstance(registration, dict):
                        raise InvalidResponse("Invalid registration response")
                    last_registration = time.monotonic()
                claim = self.client.post("/worker/claim", {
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
                    "active_jobs": 0,
                    "missing_dependencies": caps["missing_dependencies"],
                })
                if not isinstance(claim, dict) or "run" not in claim:
                    raise InvalidResponse("Invalid claim response")
                if claim["run"] is not None:
                    self._validate_job(claim["run"], claim.get("lease_token"))
                    if not isinstance(claim["run"].get("spec"), dict):
                        raise InvalidResponse("Invalid claimed spec")
                    lease_id = claim.get("lease_id")
                    if isinstance(lease_id, str) and lease_id.strip():
                        self.run_job(claim["run"], claim["lease_token"], lease_id=lease_id)
                    else:
                        self.run_job(claim["run"], claim["lease_token"])
                    if once:
                        return
                elif once:
                    return
                else:
                    time.sleep(1)
            except CONTROL_ERRORS as exc:
                print(f"Worker connection: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                if once:
                    raise
                time.sleep(2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true", help="Claim and process at most one job")
    args = parser.parse_args()
    mode = os.environ.get("WORKER_MODE", "demo")
    client = Client(os.environ.get("CONTROL_PLANE_URL", "http://127.0.0.1:8080"), os.environ.get("WORKER_TOKEN", ""))
    worker = Worker(client, os.environ.get("WORKER_ID", f"local-{mode}-worker"), mode, Path(os.environ.get("PHOTONPILOT_WORK_DIR", ".data/worker")))
    signal.signal(signal.SIGINT, worker.stop)
    signal.signal(signal.SIGTERM, worker.stop)
    print(f"PhotonPilot worker mode={mode}; synthetic mode does not require a Lumerical license", flush=True)
    worker.serve(args.once)


if __name__ == "__main__":
    main()
