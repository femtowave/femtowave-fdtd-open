#!/usr/bin/env bash
# Example 3 -- quarter-wave Bragg mirror (distributed Bragg reflector) at normal incidence (--scene pbc-oblique, cell
# units), compared with the exact transfer-matrix solution of the discrete grid (tools/o4gate.py dtmm).
# See README.md in this folder. Run from anywhere after tools/build_v1.sh:
#     examples/registered/03_bragg_mirror/run.sh
# Exit code: 0 every comparison within its tolerance, 1 a comparison failed, 2 a run failed or could not be judged.
set -u
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$HERE/../../.." && pwd)
FW=${FW:-$ROOT/bin/femtowave}; G="python3 $ROOT/tools/o4gate.py"; REF="python3 $HERE/reference.py"
[ -x "$FW" ] || { echo "build first: tools/build_v1.sh"; exit 2; }
OUT=${OUT:-$HERE/out}; mkdir -p "$OUT"
rc=0
note() { case $1 in 0) ;; 1) rc=$(( rc > 1 ? rc : 1 ));; *) rc=2;; esac; }

# vacuum | (H L)^8 | vacuum: n_H 2.0 (eps 4), 9 cells; n_L 1.5 (eps 2.25), 12 cells; quarter-wave at 72 cells
LAYERS=$($REF layers | awk '{printf "--layer %s %s %s ", $1, $2, $3}')
DTMM=$($REF layers | awk '{printf "%s,%s,%s ", $1, $2, $3}')
WRONG=$($REF layers-wrong | awk '{printf "%s,%s,%s ", $1, $2, $3}')
[ -n "$LAYERS" ] || { echo "reference.py did not produce the stack"; exit 2; }

echo "== quarter-wave Bragg mirror, 8 pairs n_H 2.0 / n_L 1.5, lambda0 = 72 cells, normal incidence, 40-100 cells, 241 frequencies"
"$FW" --scene pbc-oblique --nx 2 --ny 2 --nz 400 $LAYERS --taper 0.5 --lref 60 --deg 0 --pol s --nf 241 \
    --steps 32000 --out "$OUT/dbr.dat" > "$OUT/dbr.log" 2>&1 || { echo "  run failed (see $OUT/dbr.log)"; exit 2; }
printf "  vs discrete TMM:     "; $G dtmm "$OUT/dbr.dat" s 90 1e-4 $DTMM; note $?
printf "  R+T = 1:             "; $G cons "$OUT/dbr.dat" 90 1e-4; note $?
# reverse test: the same run judged against a stack whose first H layer is one cell thicker must fail the same ruler
printf "  reverse (wrong stack, must FAIL): "; $G dtmm "$OUT/dbr.dat" s 90 1e-4 $WRONG; r=$?
case $r in 1) ;; 0) echo "  the reverse test did not bite"; rc=2;; *) rc=2;; esac
$REF spectrum "$OUT/dbr.dat" > "$OUT/tmm_at_run.dat" && $REF spectrum > "$OUT/tmm_fine.dat" || rc=2
$REF stopband | sed 's/^/  /'
python3 "$HERE/plot.py" "$OUT" 2>/dev/null && echo "  plot: $OUT/bragg_mirror_example.png" || echo "  (plot skipped: needs matplotlib)"
exit $rc
