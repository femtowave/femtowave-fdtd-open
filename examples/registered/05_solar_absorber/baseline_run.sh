#!/usr/bin/env bash
# R2 geometry and R3 reference. REGISTERED BEFORE RUN, thresholds immutable:
# S1_tmm: fp32 at 2.5 nm, 1201 frequencies spanning 400--1000 nm,
# every |A_fdtd-A_tmm| <= 0.01, no disk, air/silica(30 nm,eps=2.10)/Au(150 nm)/air.
# S1_cons: max|1-R-T-A| <= 1e-3. S1_shutoff: explicit [SHUTOFF] stopped.
# Repeat S1 once in fp64 if fp32 error <= 0.02 (including a red result).
# Red fp32 stays red. Stage 2 forbidden unless all fp32 Stage 1 gates pass.
# S2_cons: max|1-R-T-A| <= 1e-3 at EACH 10,5,2.5 nm mesh.
# S2_mesh: 5 vs 2.5 nm global sampled absorption maximum shift <= 5 nm,
# and absolute peak absorption change <= 0.02; all three meshes required.
# S2_shutoff: explicit [SHUTOFF] stopped in EACH mesh run.
# All runs: 300 nm square period, Ex, +z; no symmetry; fp32 production.
# Physical CPML 240 nm, source/CPML 40 nm, source/ref 100 nm,
# ref/object 200 nm; height region 300 nm. E2 shutoff 1e-8, nmax 100000.
# Spectral autostop deferred past nmax so only the registered E2 rule stops.
# Hold the shared GPU lock externally for this entire script.
set -u
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$HERE/../../.." && pwd)
OUT=${OUT:-$HERE/out}; mkdir -p "$OUT"
FW=${FW:-$ROOT/bin/femtowave}; FW64=${FW64:-$ROOT/bin/femtowave_fp64}
. "$ROOT/tools/gatelib.sh"
export FDTD_AUTO_SHUTOFF=1e-8
unset FDTD_SYM_X FDTD_SYM_Y
emit() {
  local status name detail
  while read -r status name detail; do
    case $status in
      OK) gate_ok "$name" "$TAG $detail";;
      FAIL) gate_bad "$name" "$TAG $detail";;
      VOID) gate_void "$name" "$TAG $detail";;
      *) echo "$status $name $detail";;
    esac
  done < "$1"
}
run() {
  local dx=$1 scene=$2 binary=$3 n p s r g
  TAG=$4; W=$OUT/$TAG; mkdir -p "$W"
  read -r n p s r g < <(python3 - "$dx" <<'PY'
import sys
d=float(sys.argv[1]); print(*(round(v/d) for v in (300,240,40,100,200)))
PY
)
  echo "RUN $TAG dx_nm=$dx nx=$n ny=$n"
  timeout 7200 "$binary" --scene pbc --structure "$ROOT/examples/05_solar_absorber/$scene.json" \
    --nx "$n" --ny "$n" --dx-nm "$dx" --dy-nm "$dx" --dz-nm "$dx" --height-um 0.3 \
    --pml-thickness "$p" --src-from-pml "$s" --src-to-mon "$r" --mon-to-obj "$g" \
    --fmin-thz 299.792458 --fmax-thz 749.481145 --nfreq 1201 \
    --nmax 100000 --nmin-auto 100001 --auto-stop-enabled 1 --map-enabled 0 \
    --checkpoint-every 100000 --output-dir "$W/raw" > "$W/log.txt" 2>&1
  echo $? > "$W/exit.txt"
  cp "$W/raw/adm_unitcell_spectra_complex.dat" "$W/spectra.dat" 2>/dev/null || true
}
if [ "${1:-all}" != stage2 ]; then
run 2.5 planar "$FW" s1_fp32
python3 "$HERE/judge.py" "$W" --stage 1 > "$W/verdicts.txt"; emit "$W/verdicts.txt"
s1=0; grep -qE '^(FAIL|VOID) ' "$W/verdicts.txt" && s1=1
if python3 - "$W/metrics.json" <<'PY'
import json,sys
try: sys.exit(0 if json.load(open(sys.argv[1]))['tmm_error'] <= .02 else 1)
except (OSError,ValueError): sys.exit(1)
PY
then
  run 2.5 planar "$FW64" s1_fp64
  # Diagnostic repeat retains its own lines; it cannot replace the fp32 gate.
  python3 "$HERE/judge.py" "$W" --stage 1 > "$W/verdicts.txt"
  sed 's/S1_/S1_fp64_/g' "$W/verdicts.txt" > "$W/diagnostic.txt"; emit "$W/diagnostic.txt"
fi
if [ "$s1" != 0 ]; then echo 'STAGE 1 RED OR VOID: stage 2 and publication stopped'; gate_exit; fi
if [ "${1:-all}" = stage1 ]; then gate_exit; fi
else
  # Resume using the saved Stage 1 spectrum, successful exit and shutoff log.
  # Rejudge against the same fixed reference; a missing or red prerequisite blocks.
  TAG=s1_fp32; W=$OUT/$TAG
  python3 "$HERE/judge.py" "$W" --stage 1 > "$OUT/prerequisite.txt"
  emit "$OUT/prerequisite.txt"
  if grep -qE '^(FAIL|VOID) ' "$OUT/prerequisite.txt"; then gate_exit; fi
fi
for dx in 10 5 2.5; do
  run "$dx" baseline_structure "$FW" "s2_dx$dx"
  python3 "$HERE/judge.py" "$W" --stage 2 > "$W/verdicts.txt"; emit "$W/verdicts.txt"
done
python3 - "$OUT" > "$OUT/mesh.txt" <<'PY'
import json,sys
from pathlib import Path
try:
    m=[json.loads((Path(sys.argv[1])/('s2_dx'+d)/'metrics.json').read_text()) for d in ('10','5','2.5')]
    dl=abs(m[1]['peak_nm']-m[2]['peak_nm']); da=abs(m[1]['peak_absorption']-m[2]['peak_absorption'])
    print('OK' if dl<=5 and da<=.02 else 'FAIL','S2_mesh',f'peak_shift_nm={dl:.9g} peak_change={da:.9g}')
except Exception as e: print('VOID','S2_mesh',type(e).__name__)
PY
TAG=all_meshes; emit "$OUT/mesh.txt"
gate_exit
