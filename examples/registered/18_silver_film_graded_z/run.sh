#!/usr/bin/env bash
# Example 18 -- a 20 nm silver (Drude) film in air at normal incidence, 272.54-999.31 THz (300-1100 nm), --scene pbc, against
# the analytic transfer-matrix solution (tools/tmm.py). Graded z (fine cells on the film only) against a uniform
# fine grid with the same physical layout. Registration v1 (README), fixed 2026-11-21 before any run.
#     examples/registered/18_silver_film_graded_z/run.sh            # the example: one run (uniform 2 nm), gate F2
#     examples/registered/18_silver_film_graded_z/run.sh evidence   # also the three runs behind the warnings (gates F1, F3)
# Exit 0: every gate run passed (F3 must fail as required). 1: a gate went the wrong way. 2: cannot judge.
set -u
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$HERE/../../.." && pwd)
FW=${FW:-$ROOT/bin/femtowave}; T="python3 $ROOT/tools/tmm.py"
[ -x "$FW" ] || { echo "build first: tools/build_v1.sh"; exit 2; }
OUT=${OUT:-$HERE/out}; mkdir -p "$OUT"
AG="--eps-inf 9.04603 --wp 1.5779137936666154e16 --gamma 5.0e13"           # the Drude silver of Example 1 case b
TAG="--drude 9.04603 1.5779137936666154e16 5.0e13"
FILM="--scene pbc --radius-um 100 --height-um 0.02 --nx 8 --ny 8 --dx-nm 8 --dy-nm 8 --fmin-thz 272.54 --fmax-thz 999.31 --nfreq 101 --nmax 40000 --auto-stop-enabled 0"
# physical layout, the same in every run: CPML 0.512 um, source 32 nm from it, monitor 160 nm after the source,
# 320 nm from the monitor to the film (lengths in cells of the coarse spacing C: 512 / C, 32 / C, 160 / C, 320 / C)
run() {  # TAG COARSE_NM [FINE_NM RATIO]
  local tag=$1 C=$2 h=${3:-} r=${4:-}; local W="$OUT/$tag"; rm -rf "$W"; mkdir -p "$W"
  local G=""; [ -n "$h" ] && G="--dz-fine-nm $h --z-grading-ratio $r"
  ( cd "$W" && "$FW" $FILM $AG --dz-nm $C $G --pml-thickness $(( 512 / C )) --src-from-pml $(( 32 / C )) \
      --src-to-mon $(( 160 / C )) --mon-to-obj $(( 320 / C )) --output-dir . > log.txt 2>&1 ) || { echo "  run $tag failed (see $W/log.txt)"; return 2; }
  local S; S=$(find "$W" -name '*spectra*.dat' | head -1); [ -n "$S" ] || { echo "  no spectra in $W"; return 2; }
  cp "$S" "$W/spectra.dat"
  echo "  $tag: $(grep -o 'Nz=[0-9]*' "$W/log.txt" | head -1) $(grep -o 'loop [0-9.]* s' "$W/log.txt" | head -1)"
}
rc=0; EV=${1:-}
run uni2 2 || rc=2                         # the example: uniform 2 nm everywhere
if [ "$EV" = evidence ]; then
  run g8 8 2 1.189207115 || rc=2           # graded: 8 nm in air and CPML, 2 nm on the film (ratio 2^(1/4))
  run g16 16 2 1.189207115 || rc=2         # graded: 16 nm -> 2 nm (F3, must fail)
  run uni8 8 || rc=2                       # uniform 8 nm (the film is 3 cells): reported
fi
[ $rc = 0 ] || exit 2
j() { $T compare "$OUT/$1/spectra.dat" --d-um 0.02 $TAG "${@:2}"; }
printf "F2 uniform 2 nm, tol 2e-3:              "; j uni2 --tol 2e-3; r2=$?; RS="$r2"
if [ "$EV" = evidence ]; then
  printf "F1 graded 8 -> 2 nm, tol 2e-3:          "; j g8 --tol 2e-3; r1=$?
  printf "F3 graded 16 -> 2 nm must exceed 2e-3:  "; j g16 --tol 2e-3 --must-exceed; r3=$?
  printf "   uniform 8 nm (reported):             "; j uni8
  RS="$r2 $r1 $r3"
fi
$T spectrum --d-um 0.02 $TAG --fmin 272.54 --fmax 999.31 --n 501 > "$OUT/tmm.dat"
python3 "$HERE/plot.py" "$OUT" 2>/dev/null && echo "  plot: $OUT/silver_film.png" || echo "  (plot skipped: needs matplotlib)"
for r in $RS; do [ $r = 2 ] && exit 2; done
for r in $RS; do [ $r = 0 ] || rc=1; done
[ $rc = 0 ] && echo "[OK] example 18: every gate run went as registered" || echo "[FAIL] example 18 (see the lines above)"
exit $rc
