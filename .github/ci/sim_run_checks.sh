#!/usr/bin/env bash
# Host checks for the configuration contract and result reporting. No CUDA required.
set -eu
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/python"
export PYTHONDONTWRITEBYTECODE=1
python_cmd=${PYTHON:-python3}
if [ -z "${PYTHON:-}" ] && ! "$python_cmd" --version >/dev/null 2>&1; then
    # Some Windows installations expose Python 3 only as python.
    python_cmd=python
fi
"$python_cmd" -m unittest discover -v -s tests/host/sim_run
echo "[OK] sim run checks passed"
