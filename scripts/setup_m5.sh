#!/usr/bin/env bash
# Create the Python environment for WATR Decision MX on Apple silicon.
# mlx-lm needs Python >= 3.11; macOS ships 3.9, so this uses uv to fetch Python 3.12 into .venv.
set -euo pipefail
cd "$(dirname "$0")/.."

if command -v uv >/dev/null 2>&1; then
  uv venv --python 3.12 .venv
  uv pip install --python .venv/bin/python -r requirements.txt
else
  PY="$(command -v python3.12 || command -v python3.11 || true)"
  if [ -z "$PY" ]; then
    echo "Need uv (brew install uv) or Python 3.11+ (brew install python@3.12)." >&2
    exit 1
  fi
  "$PY" -m venv .venv
  .venv/bin/pip install -r requirements.txt
fi
.venv/bin/python -c "import mlx.core as mx, mlx_lm; print('mlx', mx.__version__, '| mlx-lm', mlx_lm.__version__, '| device', mx.default_device())"
echo "Environment ready. Next: source .venv/bin/activate && PROFILE=quick ./scripts/run_m5.sh"
