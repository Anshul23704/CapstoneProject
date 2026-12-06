#!/usr/bin/env bash
# ==============================================================================
# BACKUP SETUP SCRIPT (macOS / Linux)
# ==============================================================================
# NOTE: This script is provided strictly as a BACKUP convenience wrapper.
# The recommended primary installation method is creating a Python 3.12 venv
# and running:
#   pip install -r requirements.txt          (macOS MPS / CPU / Linux)
#   pip install -r requirements-cuda.txt     (Linux NVIDIA CUDA 12.4)
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

REQ_FILE="requirements.txt"
if [[ "${1:-}" == "--cuda" ]]; then
  REQ_FILE="requirements-cuda.txt"
fi

echo "[BACKUP SETUP] Using requirements file: $REQ_FILE"

if command -v uv >/dev/null 2>&1; then
  echo "[BACKUP SETUP] Found 'uv' — creating .venv and installing dependencies..."
  uv venv .venv --python 3.12 || uv venv .venv
  # shellcheck disable=SC1091
  source .venv/bin/activate
  uv pip install -r "$REQ_FILE"
else
  PYTHON_BIN="${PYTHON_BIN:-python3}"
  echo "[BACKUP SETUP] Using $PYTHON_BIN to create .venv..."
  "$PYTHON_BIN" -m venv .venv
  # shellcheck disable=SC1091
  source .venv/bin/activate
  python -m pip install --upgrade pip
  pip install -r "$REQ_FILE"
fi

if [[ -d "frontend" ]] && command -v npm >/dev/null 2>&1; then
  echo "[BACKUP SETUP] Installing frontend npm dependencies..."
  (cd frontend && npm install)
else
  echo "[BACKUP SETUP] Skipping frontend npm install (npm not found or frontend/ missing)."
fi

echo "[BACKUP SETUP] Verifying configuration..."
python config.py
echo "[BACKUP SETUP] Done. Activate with: source .venv/bin/activate"
