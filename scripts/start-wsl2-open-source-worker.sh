#!/usr/bin/env bash
set -euo pipefail

# Outbound-only WSL2 / Linux open-source worker launcher (P2b-2).
# Scrubs any commercial Lumerical/Ansys license variables and commercial WORKER_TOKEN.
unset WORKER_TOKEN LUMERICAL_PYTHON_PATH LUMERICAL_MAPPING_FILE LM_LICENSE_FILE ANSYSLMD_LICENSE_FILE ANSYSLI_SERVERS

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

if [[ -z "${PHOTONPILOT_OPEN_SOURCE_WORKER_TOKEN:-${OPEN_SOURCE_WORKER_TOKEN:-}}" ]]; then
  echo "Error: set PHOTONPILOT_OPEN_SOURCE_WORKER_TOKEN before launching the WSL2 open-source worker." >&2
  exit 1
fi

export PHOTONPILOT_CONTROL_PLANE_URL="${PHOTONPILOT_CONTROL_PLANE_URL:-http://127.0.0.1:8080}"
export PYTHONPATH="${REPO_ROOT}/workers/lumerical/src${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1

exec "${PYTHON_BIN}" -m photonpilot_worker.open_source_worker "$@"
