#!/usr/bin/env bash
# Example 4 (adjoint inverse design). See README.md.
#     run.sh              quick setting: case D, one-parameter adjoint optimisation from one start (case_d.py, issue #128)
#     run.sh quick --start S0   the same from another start (options reach case_d.py only after the mode word)
#     run.sh validate     the pixel design (v9b): VOID until its registration is in the design note
# Exit 0 pass, 1 a rule failed, 2 VOID (a run did not decay, a binary or SciPy is missing, unknown mode).
set -u
MODE=${1:-quick}
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd) || exit 2
ROOT=$(cd -- "$HERE/../.." && pwd) || exit 2
OUT=${OUT:-$HERE/out}
PYTHON=${PYTHON:-python3}
case "$MODE" in
  quick)
    command -v "$PYTHON" >/dev/null 2>&1 || { echo "VOID: Python interpreter unavailable: $PYTHON" >&2; exit 2; }
    "$PYTHON" -c 'import numpy, scipy' || {
      printf 'VOID: %s could not import NumPy and SciPy for %s/case_d.py\n' "$PYTHON" "$HERE" >&2
      exit 2
    }
    [[ -x "$ROOT/bin/femtowave_fp64" ]] || { echo "VOID: executable unavailable: $ROOT/bin/femtowave_fp64 (tools/build_v1.sh)" >&2; exit 2; }
    mkdir -p -- "$OUT" || exit 2
    RUN=$(mktemp -d "$OUT/case_d.XXXXXXXX") || exit 2
    echo "Results: $RUN (mode: quick, case D)"
    exec "$PYTHON" "$HERE/case_d.py" "$RUN" "$ROOT" "${@:2}" ;;
  validate)
    echo "VOID: the pixel design (v9b) is not registered yet (issue #128); nothing to run" >&2; exit 2 ;;
  *)
    echo "VOID: unknown mode '$MODE' (use: run.sh | run.sh validate)" >&2; exit 2 ;;
esac
