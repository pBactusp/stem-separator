#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

echo "=================================================="
echo "  BassLab - Local AI Music Stem Separator"
echo "=================================================="
echo

PY_CMD=""
for cand in python3 python; do
  if command -v "$cand" >/dev/null 2>&1; then
    if "$cand" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3,10) else 1)' >/dev/null 2>&1; then
      PY_CMD="$cand"
      break
    fi
  fi
done

if [ -z "$PY_CMD" ]; then
  echo "ERROR: Python 3.10 or newer is required."
  echo "Install it via your system package manager (e.g. sudo apt install python3 python3-venv)."
  exit 1
fi

if [ ! -x ".venv/bin/python" ]; then
  "$PY_CMD" setup.py
else
  ".venv/bin/python" setup.py
fi

echo
echo "Starting BassLab server... (Press Ctrl+C or click 'Shut Down' in the browser to stop.)"
exec ".venv/bin/python" app.py "$@"
