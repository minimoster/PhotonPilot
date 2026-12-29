#!/usr/bin/env bash
set -euo pipefail

# Outbound-only WSL2 / Linux open-source worker launcher (P2b-2).
# Uses an explicit env -i allowlist so commercial license variables (ANSYS*,
# LUMERICAL*, FLEXLM*, *LICENSE*) and commercial WORKER_TOKEN / API_TOKEN /
# HARNESS_TOKEN can never leak into the open-source worker process.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

PROBE_ONLY=0
for arg in "$@"; do
  if [[ "${arg}" == "--probe-only" ]]; then
    PROBE_ONLY=1
  fi
done

OS_TOKEN="${PHOTONPILOT_OPEN_SOURCE_WORKER_TOKEN:-${OPEN_SOURCE_WORKER_TOKEN:-}}"
if [[ "${PROBE_ONLY}" -eq 0 && -z "${OS_TOKEN}" ]]; then
  echo "Error: set PHOTONPILOT_OPEN_SOURCE_WORKER_TOKEN before launching the WSL2 open-source worker." >&2
  exit 1
fi

CONTROL_URL="${PHOTONPILOT_CONTROL_PLANE_URL:-${CONTROL_PLANE_URL:-http://127.0.0.1:8080}}"
WORKER_SRC="${REPO_ROOT}/workers/lumerical/src"

ENV_ARGS=(
  "PATH=${PATH:-/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin}"
  "PHOTONPILOT_CONTROL_PLANE_URL=${CONTROL_URL}"
  "PYTHONPATH=${WORKER_SRC}"
  "PYTHONUNBUFFERED=1"
)

if [[ -n "${OS_TOKEN}" ]]; then
  ENV_ARGS+=("PHOTONPILOT_OPEN_SOURCE_WORKER_TOKEN=${OS_TOKEN}")
fi

# Forward only safe, explicitly allowlisted system and open-source worker vars.
for var in \
  HOME USER LOGNAME LANG LC_ALL LC_CTYPE TZ TMPDIR TERM \
  SSL_CERT_FILE SSL_CERT_DIR VIRTUAL_ENV CONDA_PREFIX \
  WSL_DISTRO_NAME WSL_INTEROP \
  PHOTONPILOT_OPEN_SOURCE_WORKER_ID PHOTONPILOT_WORKER_ID \
  PHOTONPILOT_WORK_DIR PHOTONPILOT_MAX_CONCURRENCY \
  PHOTONPILOT_RUNTIME_KIND PHOTONPILOT_WORKER_RUNTIME; do
  if [[ -n "${!var:-}" ]]; then
    ENV_ARGS+=("${var}=${!var}")
  fi
done

exec env -i "${ENV_ARGS[@]}" "${PYTHON_BIN}" -m photonpilot_worker.open_source_worker "$@"
