#!/usr/bin/env bash
# Bootstrap and run a DirMap remote compute worker on Linux or macOS (e.g. Apple Silicon Mac).
#
# Usage:
#   ./tools/setup-worker.sh --server https://85.211.195.104 --token "<DIRMAP_WORKER_TOKEN>" [--name "MacBook-Air-M4"] [--concurrency 2] [--insecure]
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
WORKER_HOME="${DIRMAP_WORKER_HOME:-$HOME/.local/share/dirmap-worker}"
VENV_DIR="${DIRMAP_WORKER_VENV:-$WORKER_HOME/venv}"
SITE_DIR="$WORKER_HOME/site-packages"
OCR_DIR="${DIRMAP_WORKER_OCR:-$WORKER_HOME/ocr}"

if [[ "$(uname -s)" == "Darwin" ]]; then
  export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
  if ! command -v python3.12 >/dev/null 2>&1 && ! command -v python3.13 >/dev/null 2>&1; then
    if command -v brew >/dev/null 2>&1; then
      echo "[setup-worker] Installing python@3.12 and tesseract via Homebrew..."
      brew install python@3.12 tesseract
    fi
  elif ! command -v tesseract >/dev/null 2>&1 && command -v brew >/dev/null 2>&1; then
    echo "[setup-worker] Installing tesseract via Homebrew..."
    brew install tesseract
  fi
fi

PYTHON_BIN="${DIRMAP_WORKER_PYTHON:-}"
if [[ -z "$PYTHON_BIN" ]]; then
  for cand in python3 python3.12 python3.13 python3.14; do
    if command -v "$cand" >/dev/null 2>&1; then
      if "$cand" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)' 2>/dev/null; then
        PYTHON_BIN="$(command -v "$cand")"
        break
      fi
    fi
  done
fi

if [[ -z "$PYTHON_BIN" ]]; then
  echo "[setup-worker] ERROR: Python 3.12+ is required." >&2
  exit 1
fi

REQ_SHA="$("$PYTHON_BIN" -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$ROOT/requirements.txt")"
RUN_PYTHON=""

if [[ -x "$VENV_DIR/bin/python" ]] && "$VENV_DIR/bin/python" -m pip --version >/dev/null 2>&1; then
  RUN_PYTHON="$VENV_DIR/bin/python"
elif mkdir -p "$WORKER_HOME" && "$PYTHON_BIN" -m venv "$VENV_DIR" >/dev/null 2>&1; then
  RUN_PYTHON="$VENV_DIR/bin/python"
else
  rm -rf "$VENV_DIR"
  RUN_PYTHON="$PYTHON_BIN"
fi

if [[ "$RUN_PYTHON" == "$VENV_DIR/bin/python" ]]; then
  REQ_STAMP="$VENV_DIR/.req-sha"
  if [[ ! -f "$REQ_STAMP" ]] || [[ "$(cat "$REQ_STAMP")" != "$REQ_SHA" ]]; then
    echo "[setup-worker] Installing Python dependencies into $VENV_DIR..."
    "$RUN_PYTHON" -m pip install --no-cache-dir --upgrade pip
    "$RUN_PYTHON" -m pip install --no-cache-dir -r "$ROOT/requirements.txt"
    printf '%s\n' "$REQ_SHA" > "$REQ_STAMP"
  fi
else
  mkdir -p "$SITE_DIR"
  REQ_STAMP="$SITE_DIR/.req-sha"
  if [[ ! -f "$REQ_STAMP" ]] || [[ "$(cat "$REQ_STAMP")" != "$REQ_SHA" ]]; then
    echo "[setup-worker] Installing Python dependencies into $SITE_DIR..."
    "$RUN_PYTHON" -m pip install --no-cache-dir --target "$SITE_DIR" --upgrade -r "$ROOT/requirements.txt"
    printf '%s\n' "$REQ_SHA" > "$REQ_STAMP"
  fi
  export PYTHONPATH="$SITE_DIR${PYTHONPATH:+:$PYTHONPATH}"
fi

# Ensure Tesseract OCR is available on Linux workers even when not installed system-wide.
if ! command -v tesseract >/dev/null 2>&1; then
  if [[ ! -x "$OCR_DIR/usr/bin/tesseract" ]] && [[ "$(uname -s)" == "Linux" ]]; then
    echo "[setup-worker] Extracting portable Tesseract OCR into $OCR_DIR..."
    DIRMAP_OCR_DIR="$OCR_DIR" "$RUN_PYTHON" -B "$ROOT/tools/setup_ocr.py" || true
  fi
  if [[ -x "$OCR_DIR/usr/bin/tesseract" ]]; then
    export DIRMAP_TESSERACT="$OCR_DIR/usr/bin/tesseract"
    export LD_LIBRARY_PATH="$OCR_DIR/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export TESSDATA_PREFIX="$OCR_DIR/usr/share/tesseract-ocr/5/tessdata"
  elif [[ -x "/tmp/dirmap-ocr/usr/bin/tesseract" ]]; then
    export DIRMAP_TESSERACT="/tmp/dirmap-ocr/usr/bin/tesseract"
    export LD_LIBRARY_PATH="/tmp/dirmap-ocr/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export TESSDATA_PREFIX="/tmp/dirmap-ocr/usr/share/tesseract-ocr/5/tessdata"
  fi
fi

if [[ "${1:-}" == "--setup-only" ]]; then
  echo "[setup-worker] Environment ready (python=$RUN_PYTHON, OCR=${DIRMAP_TESSERACT:-$(command -v tesseract || echo none)})"
  exit 0
fi

exec "$RUN_PYTHON" -B "$ROOT/tools/compute_worker.py" "$@"
