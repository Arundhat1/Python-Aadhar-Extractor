#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

VENV_DIR="${SCRIPT_DIR}/.venv"
VENV_PY="${VENV_DIR}/bin/python"
REQ_FILE="${SCRIPT_DIR}/requirements.txt"

echo "[Document AI] Preparing Local Document AI Backend (127.0.0.1:8008)..."

find_python() {
  if command -v python3.12 >/dev/null 2>&1; then
    echo "python3.12"
    return 0
  fi
  if command -v python3 >/dev/null 2>&1; then
    echo "python3"
    return 0
  fi
  return 1
}

if [[ ! -x "${VENV_PY}" ]]; then
  if ! SYS_PY="$(find_python)"; then
    echo "ERROR: Python 3.12 (or python3) was not found." >&2
    echo "Install Python 3.12:" >&2
    echo "  macOS (Homebrew): brew install python@3.12" >&2
    echo "  Ubuntu/Debian:    sudo apt-get update && sudo apt-get install -y python3.12 python3.12-venv" >&2
    exit 1
  fi

  if ! "${SYS_PY}" -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 12) else 1)"; then
    echo "WARNING: Recommended Python version is 3.12; detected $("${SYS_PY}" --version 2>&1)." >&2
  fi

  echo "[Document AI] Creating virtual environment at ${VENV_DIR}..."
  if ! "${SYS_PY}" -m venv "${VENV_DIR}"; then
    echo "ERROR: Failed to create virtual environment. On Ubuntu/Debian, install python3.12-venv." >&2
    exit 1
  fi

  echo "[Document AI] Installing dependencies from requirements.txt..."
  "${VENV_PY}" -m pip install -r "${REQ_FILE}"
fi

if ! "${VENV_PY}" -c "import fastapi, uvicorn, cv2, pytesseract, pypdf, pypdfium2" >/dev/null 2>&1; then
  echo "[Document AI] Installing missing dependencies from requirements.txt..."
  "${VENV_PY}" -m pip install -r "${REQ_FILE}"
fi

if ! command -v tesseract >/dev/null 2>&1; then
  echo "WARNING: 'tesseract' was not found on PATH. OCR extraction requires Tesseract + eng traineddata:" >&2
  echo "  macOS:         brew install tesseract" >&2
  echo "  Ubuntu/Debian: sudo apt-get update && sudo apt-get install -y tesseract-ocr tesseract-ocr-eng libglib2.0-0" >&2
fi

exec "${VENV_PY}" -m src.server --ensure-token "$@"
