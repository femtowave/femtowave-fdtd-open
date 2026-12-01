#!/usr/bin/env bash
# Example 9 -- thermo-optic phase shifter: dn_eff/dT of a silicon strip and the heater length x temperature for pi,
# with the host-side mode solver (src/mode_solver.hpp). No GPU: a C++17 compiler is enough. See README.md.
#     examples/registered/09_thermo_optic_phase_shifter/run.sh
# Exit code: 0 every check within its tolerance, 1 a check or plotting failed, 2 the program could not be built or run.
set -u
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$HERE/../../.." && pwd)
OUT=${OUT:-$HERE/out}; mkdir -p "$OUT" || { echo "cannot create output directory: $OUT" >&2; exit 2; }
CXX=${CXX:-g++}
$CXX -O2 -std=c++17 -I "$ROOT/src" "$HERE/phase_shifter.cc" -o "$OUT/phase_shifter" || { echo "build failed"; exit 2; }
"$OUT/phase_shifter" "$OUT"; rc=$?
if [ "$rc" -ne 0 ] && [ "$rc" -ne 1 ]; then
    echo "phase shifter could not complete output in $OUT" >&2
    exit 2
fi
python3 "$HERE/plot.py" "$OUT"
case $? in
    0) echo "  plot: $OUT/phase_shifter_example.png" ;;
    3|127) echo "  (plot skipped: needs python3, numpy and matplotlib)" ;;
    *) rc=1 ;;
esac
exit "$rc"
