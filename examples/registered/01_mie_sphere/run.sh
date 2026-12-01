#!/usr/bin/env bash
# Example 1 -- Mie scattering from a sphere (open-space scene), compared with the analytic Mie solution.
# See README.md in this folder. Run from anywhere after tools/build_v1.sh:
#     examples/registered/01_mie_sphere/run.sh            # case d (default): mid-infrared ZnS-like sphere, 89.3 s on an RTX 3060
#                                                         # in pilot job MIDIR6; registration run EX1D: 88.8 s, [OK]
#     examples/registered/01_mie_sphere/run.sh a          # only case a, the quick check (6 s on an RTX 3060, job EX4M)
#     examples/registered/01_mie_sphere/run.sh abc        # the three visible-band cases (368 s on an RTX 3060, job EX4M)
#     examples/registered/01_mie_sphere/run.sh abcd       # all four
# Environment (all optional):
#     FW      solver executable (default: bin/femtowave in the repository)
#     OUT     results directory (default: out/ in this folder; the tutorial wrapper examples/01_mie_sphere/run.sh
#             exports OUT=examples/01_mie_sphere/out before it calls this script)
#     PYTHON  interpreter for tools/mie.py and plot.py (default: python3), e.g. PYTHON=~/femtowave-venv/bin/python
#     SHOW=1  also open the plot in a window after the PNG is saved (plot.py --show); over ssh, copy the PNG with scp
# Exit code: 0 every comparison within its tolerance, 1 a comparison failed, 2 a run failed or could not be judged.
# The last lines are one verdict per selected case: [OK], [FAIL] or [VOID] (not judged; exit code 2).
set -u
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$HERE/../../.." && pwd)
FW=${FW:-$ROOT/bin/femtowave}; PYTHON=${PYTHON:-python3}
mie() { "$PYTHON" "$ROOT/tools/mie.py" "$@"; }
[ -x "$FW" ] || { echo "build first: tools/build_v1.sh"; exit 2; }
OUT=${OUT:-$HERE/out}; mkdir -p "$OUT" || exit 2; OUT=$(cd "$OUT" && pwd)
echo "results: $OUT"
command -v "$PYTHON" > /dev/null 2>&1 || { echo "[VOID] Python interpreter '$PYTHON' not found (set PYTHON); no comparison can be judged"; exit 2; }
CASES=${1:-d}; rc=0
note() { case $1 in 0) ;; 1) rc=$(( rc > 1 ? rc : 1 ));; *) rc=2;; esac; }

# Registered tolerances in percent, "EXT SCA", copied from README.md in this folder (table "Tolerances and recorded
# results"). They must equal the --tol-rel / --tol-sca values on the compare lines below (case a passes --tol-rel
# only, which README.md states is applied to both EXT and SCA). A case with no entry here is not judged.
reg_tol() { case $1 in a) echo "3 3";; b) echo "10.2 21.1";; c) echo "10.3 20.5";; d) echo "0.9 0.9";; esac; }
for c in a b c d; do
  [[ $CASES == *$c* ]] || continue
  [ -n "$(reg_tol "$c")" ] || { echo "[VOID] no registered tolerance for case $c"; exit 2; }
done

# verdict CASE STATUS TEXT : turns the exit status and the printed discrepancies of `tools/mie.py compare` into
# one conclusion line (printed at the end) and folds the status into rc.
VERDICTS=()
le() { awk -v a="$1" -v b="$2" 'BEGIN { exit !(a + 0 <= b + 0) }'; }
verdict() { local c=$1 st=$2 txt=$3 tx ts tol ex sc
  read -r tx ts <<< "$(reg_tol "$c")"
  if [ "$tx" = "$ts" ]; then tol="$tx %"; else tol="$tx % (EXT) / $ts % (SCA)"; fi
  case $st in 0|1) ;; *) VERDICTS+=("[VOID] Example 1 case $c: tools/mie.py compare exited $st; not judged"); note 2; return;; esac
  ex=$(printf '%s\n' "$txt" | sed -n 's/.*max|dEXT|\/max(Qext) = \([^ ]*\) %.*/\1/p' | tail -1)
  sc=$(printf '%s\n' "$txt" | sed -n 's/.*max|dSCA|\/max(Qsca) = \([^ ]*\) %.*/\1/p' | tail -1)
  if [ -z "$ex" ] || [ -z "$sc" ]; then
    VERDICTS+=("[VOID] Example 1 case $c: tools/mie.py compare exited $st without printing both discrepancies; not judged"); note 2; return
  fi
  if [ "$st" = 0 ]; then
    if le "$ex" "$tx" && le "$sc" "$ts"; then
      VERDICTS+=("[OK] Example 1 case $c: max|dQ_ext| $ex % and max|dQ_sca| $sc % within the registered $tol")
    else  # the compare flags in this script and the registered table disagree: do not claim a pass
      VERDICTS+=("[VOID] Example 1 case $c: tools/mie.py passed, but max|dQ_ext| $ex % / max|dQ_sca| $sc % is not within the registered $tol; tolerance flags and README.md disagree"); note 2; return
    fi
  else
    VERDICTS+=("[FAIL] Example 1 case $c: max|dQ_ext| $ex % and max|dQ_sca| $sc %; tools/mie.py compare failed against the registered $tol")
  fi
  note "$st"; }
norun() { VERDICTS+=("[VOID] Example 1 case $1: the run failed or wrote no fdtd_spectra*.dat (see $OUT/$1/log.txt); not judged"); note 2; }

# run TAG NMAX OBJECT [ENV...] : open space, 140 cells per axis (1 nm), 50 wavelengths 300-900 nm, sphere radius 40 nm.
# The flags are the driver's; it hands the scene the positional form `NMAX OBJECT 140 50 40.0` (PR #124, gate F1:
# byte-identical). NMAX is the upper limit: the automatic shutoff (PR #122) stops the run once the field has decayed.
run() { local tag=$1 nmax=$2 obj=$3; shift 3; local W="$OUT/$tag"; rm -rf "$W"; mkdir -p "$W"
  ( cd "$W" && env "$@" "$FW" --scene openspace --nmax "$nmax" --object "$obj" --grid-n 140 --nfreq 50 --radius-nm 40.0 > log.txt 2>&1 ) || { echo "  run $tag failed (see $W/log.txt)"; return 1; }
  grep -E '^\[SHUTOFF\] (stopped|nmax)' "$W/log.txt" | tail -1 | sed 's/^/  /' >&2
  find "$W" -name 'fdtd_spectra*.dat' | head -1; }

# Case d structure file, byte-identical to zns_r1300.json of pilot job MIDIR6 (its [STRUCT] line reported fnv1a64
# 95998e6faa44e8fc). The material key "silicon" is inherited from the pilot's silicon template and is only a label:
# the permittivity is the "eps" value, 5.0625 (n = 2.25, ZnS-like, lossless, non-dispersive).
zns_json() { cat <<'EOF'
{
  "femtowave_structure": 1,
  "units": "nm",
  "materials": { "silicon": { "eps": 5.0625 } },
  "objects": [
    { "name": "sphere", "shape": "sphere", "material": "silicon", "center": [0, 0, 0], "radius": 1300 }
  ]
}
EOF
}
# run_d : the flags of pilot job MIDIR6 at shutoff level 1e-3, unchanged: 64 nm cells, 156 cells per axis, output band
# 4400-8000 nm at 401 wavelengths, absorbing layer 1600 nm (FDTD_PML_NM; 25 cells of 64 nm), --nmax 150000 as the upper
# limit; the pilot stopped at step 37888. Prints the spectrum path on stdout; the [SHUTOFF] line and failures on stderr.
run_d() { local W="$OUT/d"; rm -rf "$W"; mkdir -p "$W" || return 1
  zns_json > "$W/zns_r1300.json" || return 1
  ( cd "$W" && FDTD_PML_NM=1600 "$FW" --scene openspace --structure "$W/zns_r1300.json" --radius-nm 1300 --grid-n 156 \
      --dx-nm 64 --lmin-nm 4400 --lmax-nm 8000 --nfreq 401 --nmax 150000 --auto-shutoff 1e-3 > log.txt 2>&1 ) \
    || { echo "  run d failed (see $W/log.txt)" >&2; return 1; }
  grep -E '^\[SHUTOFF\] (stopped|nmax)' "$W/log.txt" | tail -1 | sed 's/^/  /' >&2
  find "$W" -name 'fdtd_spectra*.dat' | head -1; }

if [[ $CASES == *a* ]]; then
  echo "== a) dielectric sphere, eps = 2.25 (n = 1.5), r = 40 nm, --nmax 30000 (upper limit; the automatic shutoff may stop earlier)"
  S=$(run a 30000 dielectric) || { rc=2; S=; }
  if [ -n "$S" ]; then
    C=$(mie compare "$S" --r-nm 40 --eps 2.25 --tol-rel 0.03); st=$?; [ -n "$C" ] && printf '%s\n' "$C"
    verdict a "$st" "$C"
    mie spectrum --r-nm 40 --eps 2.25 --lmin 300 --lmax 900 --n 50 > "$OUT/a/mie.dat"
  else norun a; fi
fi
if [[ $CASES == *b* ]]; then
  echo "== b) Drude sphere (built-in silver-like Drude: eps_inf 9.04603, wp 1.5779e16 rad/s, gamma 5e13 rad/s), r = 40 nm, --nmax 150000 (upper limit; the automatic shutoff may stop earlier)"
  S=$(run b 150000 drude) || { rc=2; S=; }
  if [ -n "$S" ]; then
    C=$(mie compare "$S" --r-nm 40 --drude 9.04603 1.5779137936666154e16 5.0e13 --tol-rel 0.102 --tol-sca 0.211); st=$?; [ -n "$C" ] && printf '%s\n' "$C"
    verdict b "$st" "$C"
    mie spectrum --r-nm 40 --drude 9.04603 1.5779137936666154e16 5.0e13 --lmin 300 --lmax 900 --n 50 > "$OUT/b/mie.dat"
  else norun b; fi
fi
if [[ $CASES == *c* ]]; then
  echo "== c) silver from a material file (materials/Ag_SCP_M3.json, 3-pole fit to Johnson & Christy), r = 40 nm, --nmax 60000 (upper limit; the automatic shutoff may stop earlier)"
  S=$(run c 60000 drude FDTD_MATERIAL_JSON="$ROOT/materials/Ag_SCP_M3.json") || { rc=2; S=; }
  if [ -n "$S" ]; then
    C=$(mie compare "$S" --r-nm 40 --material-json "$ROOT/materials/Ag_SCP_M3.json" --tol-rel 0.103 --tol-sca 0.205); st=$?; [ -n "$C" ] && printf '%s\n' "$C"
    verdict c "$st" "$C"
    mie spectrum --r-nm 40 --material-json "$ROOT/materials/Ag_SCP_M3.json" --lmin 300 --lmax 900 --n 50 > "$OUT/c/mie.dat"
  else norun c; fi
fi
if [[ $CASES == *d* ]]; then
  echo "== d) ZnS-like dielectric sphere, eps = 5.0625 (n = 2.25), r = 1300 nm, 64 nm cells, 4400-8000 nm at 401 wavelengths, absorbing layer 1600 nm, shutoff level 1e-3, --nmax 150000 (upper limit)"
  S=$(run_d) || { rc=2; S=; }
  if [ -n "$S" ]; then
    nrow=$(grep -cE '^[[:space:]]*[-+0-9.]' "$S")
    if [ "$nrow" != 401 ]; then
      VERDICTS+=("[VOID] Example 1 case d: $S has $nrow data rows, expected 401 (--nfreq 401); not judged"); note 2
    else
      C=$(mie compare "$S" --r-nm 1300 --eps 5.0625 --tol-rel 0.009 --tol-sca 0.009); st=$?; [ -n "$C" ] && printf '%s\n' "$C"
      verdict d "$st" "$C"
    fi
    mie spectrum --r-nm 1300 --eps 5.0625 --lmin 4400 --lmax 8000 --n 401 > "$OUT/d/mie.dat"
  else norun d; fi
fi

# Plot (does not change the exit code). plot.py prints the PNG paths. Over ssh, copy the PNGs to your machine with scp.
read -r TDX TDS <<< "$(reg_tol d)"
if ! "$PYTHON" -c 'import matplotlib' > /dev/null 2>&1; then
  echo "  plot skipped: matplotlib missing — python3 -m venv ~/femtowave-venv && ~/femtowave-venv/bin/pip install numpy scipy matplotlib && source ~/femtowave-venv/bin/activate"
elif [ "${SHOW:-0}" = 1 ]; then
  "$PYTHON" "$HERE/plot.py" "$OUT" --tol-d "$TDX" "$TDS" --show || echo "  plot skipped: plot.py failed or found no finished case in $OUT"
else
  "$PYTHON" "$HERE/plot.py" "$OUT" --tol-d "$TDX" "$TDS" || echo "  plot skipped: plot.py failed or found no finished case in $OUT"
fi

if [ ${#VERDICTS[@]} -eq 0 ]; then echo "[VOID] Example 1: no case a, b, c or d selected ('$CASES'); nothing judged"; exit 2; fi
for v in "${VERDICTS[@]}"; do echo "$v"; done
exit $rc
