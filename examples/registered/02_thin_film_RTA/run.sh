#!/usr/bin/env bash
# Example 2 -- thin film R / T / A (periodic scenes), compared with the analytic transfer-matrix solution.
# See README.md in this folder. For a GPU run, build with tools/build_v1.sh:
#     examples/registered/02_thin_film_RTA/run.sh         # both parts (about 1 minute on an RTX 3060)
#     examples/registered/02_thin_film_RTA/run.sh a       # only part a
# For a CPU run, build with the g++ commands in docs/install.md:
#     FW="$PWD/ci_bin/femtowave_cpu" OUT="$PWD/ci_bin/film_cpu" examples/registered/02_thin_film_RTA/run.sh b
# FW selects the solver. PYTHON selects the interpreter for the checks and plot (default: python3).
# Exit code: 0 every comparison within its tolerance, 1 a comparison failed, 2 a run failed or could not be judged.
set -u
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$HERE/../../.." && pwd)
FW=${FW:-$ROOT/bin/femtowave}
PYTHON=${PYTHON:-python3}
PARTS=${1-ab}
case "$PARTS" in
  a|b|ab) ;;
  *) printf 'invalid part selector %q (expected a, b, or ab)\n' "$PARTS" >&2; exit 2 ;;
esac
if [ ! -x "$FW" ]; then
  if [[ $PARTS == b && $FW != "$ROOT/bin/femtowave" ]]; then
    printf 'Solver unavailable or not executable: %s\n' "$FW" >&2
    printf 'For part b on CPU, build the driver with the g++ commands in docs/install.md#start-without-an-nvidia-gpu and set FW to that executable.\n' >&2
  else
    echo "build first: tools/build_v1.sh"
  fi
  exit 2
fi
if ! command -v "$PYTHON" >/dev/null 2>&1; then
  printf 'VOID: Python interpreter unavailable: %s (set PYTHON)\n' "$PYTHON" >&2
  exit 2
fi
OUT=${OUT:-$HERE/out}; mkdir -p "$OUT"
rc=0
note() { case $1 in 0) ;; 1) rc=$(( rc > 1 ? rc : 1 ));; *) rc=2;; esac; }
DRUDE="--drude 11.68 8.569993e13 1.887530e13"      # doped Si: eps_inf, wp (rad/s), gamma (rad/s); = materials/si_drude.json

if [[ $PARTS == *a* ]]; then
  echo "== a) absorbing film at normal incidence: air | doped-Si 2.4 um | air, 20-40 THz, 500 frequencies"
  for dx in 20 40; do
    W="$OUT/a_dx$dx"; rm -rf "$W"; mkdir -p "$W"
    ( cd "$W" && "$FW" --scene pbc --radius-um 100 --height-um 2.4 --nx 8 --ny 8 --dx-nm $dx --dy-nm $dx --dz-nm $dx \
        --pml-thickness 24 --src-from-pml 4 --src-to-mon 20 --mon-to-obj 56 --nfreq 500 --nmax 40000 --auto-stop-enabled 0 \
        > log.txt 2>&1 ) || { echo "  run dx=$dx failed (see $W/log.txt)"; rc=2; continue; }
    S=$(find "$W" -name '*spectra*.dat' | head -1); cp "$S" "$W/spectra.dat" 2>/dev/null
    printf "  dx = %s nm: " $dx
    if [ "$dx" = 20 ]; then
      "$PYTHON" "$ROOT/tools/tmm.py" compare "$W/spectra.dat" --d-um 2.4 $DRUDE --tol 2e-3
    else
      "$PYTHON" "$ROOT/tools/tmm.py" compare "$W/spectra.dat" --d-um 2.4 $DRUDE
    fi
    note $?
  done
  "$PYTHON" "$ROOT/tools/tmm.py" spectrum --d-um 2.4 $DRUDE --fmin 20 --fmax 40 --n 500 > "$OUT/a_tmm.dat"
fi
if [[ $PARTS == *b* ]]; then
  echo "== b) lossless film at oblique incidence (--scene pbc-oblique, cell units): eps 2.25, 25 cells thick"
  SL="--nx 2 --ny 2 --nz 400 --layer 199.5 224.5 2.25 --taper 0.5 --lref 60"
  for c in "n0|--deg 0 --pol s --steps 16000|90" "s30|--deg 30 --pol s --steps 16000|50" "p30|--deg 30 --pol p --steps 16000|50"; do
    tag=${c%%|*}; r=${c#*|}; args=${r%|*}; th=${r#*|}; pol=s; [[ $tag == p* ]] && pol=p
    "$FW" --scene pbc-oblique $SL $args --out "$OUT/b_$tag.dat" > "$OUT/b_$tag.log" 2>&1 || { echo "  run $tag failed"; rc=2; continue; }
    printf "  %-4s vs TMM:   " $tag
    "$PYTHON" "$ROOT/tools/o4gate.py" dtmm "$OUT/b_$tag.dat" $pol $th 1e-4 199.5,224.5,2.25; note $?
    printf "  %-4s R+T = 1:  " $tag
    "$PYTHON" "$ROOT/tools/o4gate.py" cons "$OUT/b_$tag.dat" $th 1e-4; note $?
  done
fi
if "$PYTHON" "$HERE/plot.py" "$OUT"; then
  printf '  plot: %s/thin_film_example.png\n' "$OUT"
else
  printf '  plot failed: %s %s/plot.py %s\n' "$PYTHON" "$HERE" "$OUT" >&2
fi
exit $rc
