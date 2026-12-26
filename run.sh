#!/usr/bin/env bash
# Set SKIP_INSTALL=1 to use the current Python environment.
set -e
cd "$(dirname "$0")"
PY=python3
if [ -z "$SKIP_INSTALL" ]; then
  [ -d .venv ] || $PY -m venv .venv
  . .venv/bin/activate; PY=python
  $PY -m pip install -r requirements.txt
fi
$PY cuda/build.py || echo "Build failed: using the NumPy fallback."
exec $PY -m backend.app
