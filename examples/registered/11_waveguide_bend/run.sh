#!/usr/bin/env bash
# Example 11 -- silicon waveguide bend: the bend mode (conformal transformation) and the straight-to-bend junction loss,
# with the host-side mode solver (src/mode_solver.hpp). No GPU: a C++17 compiler is enough. See README.md.
#     examples/registered/11_waveguide_bend/run.sh
# Exit code: 0 every check within its tolerance, 1 a check or plotting failed, 2 the program could not be built or run.
set -u
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$HERE/../../.." && pwd)
OUT=${OUT:-$HERE/out}; mkdir -p "$OUT" || { echo "cannot create output directory: $OUT" >&2; exit 2; }
CXX=${CXX:-g++}
$CXX -O2 -std=c++17 -I "$ROOT/src" "$HERE/bend_modes.cc" -o "$OUT/bend_modes" || { echo "build failed"; exit 2; }
"$OUT/bend_modes" "$OUT"; rc=$?
if [ "$rc" -ne 0 ] && [ "$rc" -ne 1 ]; then
    echo "waveguide bend could not complete output in $OUT" >&2
    exit 2
fi
python3 "$HERE/plot.py" "$OUT"
case $? in
    0) echo "  plot: $OUT/bend_example.png" ;;
    3|127) echo "  (plot skipped: needs python3, numpy and matplotlib)" ;;
    *) rc=1 ;;
esac
exit "$rc"
