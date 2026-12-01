#!/usr/bin/env bash
# verify_accuracy.sh -- chunked-DFT accuracy gate (doc 58 §5 / §5.1 / §12.4)
#
#   tools/verify_accuracy.sh <scene_openspace.cu> [--long] [--label NAME]
#
# What it checks: the chunked (GEMM) DFT backend against the running DFT of THE SAME BUILD,
# for both precisions that ship:
#     fp64 build  -> chunked uses DGEMM      fp32 production build -> chunked uses SGEMM
#
# Registered criteria (doc 58 §5; same meaning as registered there, NOT to be loosened):
#   G-abs   max over wavelengths and over {EXT, ABS, SCA} of |C - B| <= 1e-6      (dielectric, drude_trunc[, drude_long])
#           C = chunked, B = running, same build.  ABSOLUTE ruler: the dielectric ABS column is a residual,
#           a per-column relative difference is undefined there (doc 58 §5.1).
#   G-null  vacuum: max |value| over {EXT, ABS, SCA} <= 1e-5, for B and for C       (no scatterer => all three are residuals)
# Teeth (doc 07 R5):
#   T-cmp   comparator self-test: B vs B+2e-6 must FAIL, B vs B+5e-7 must PASS
#   T-path  every chunked run must print the expected inner GEMM ("fp64 DGEMM" / "fp32 SGEMM"),
#           every running run must print "Monitor backend: RunningDFT"
#   T-bug   fp32 build with -DFDTD_C32_BUG_SHIFT (compile-time macro — NOT an env var, doc 58 §5 lesson):
#           binary md5 must differ from the clean build, and G-abs on drude_trunc must turn RED.
#
# Cases are the registered 30,000-step golden configurations. The 1000-step fast cases are NOT used:
# at 1000 steps the spectra are transients (vacuum EXT ~ 2.2), and the criterion was not registered there.
# drude_long (150,000 steps, ~14 min per fp64 run) only with --long.
#
# Exit: 0 all green; 1 any red; 2 any void (build failure, missing output, cannot judge); 5 a tooth failed.
set -u
unset FDTD_DFT_BACKEND FDTD_C32_T FDTD_RERUN_AT
export FDTD_AUTO_SHUTOFF=0   # fixed-length comparisons between DFT backends (docs/autostop.md section 8: the shutoff is off here)
export FDTD_TIMING=0
CUDA=${CUDA:-/usr/local/cuda-12.6}
ARCH=${ARCH:--arch=sm_86}
HERE="$(cd "$(dirname "$0")" && pwd)"
SRC=""; LABEL=acc; LONG=0
while [ $# -gt 0 ]; do
  case "$1" in
    --long)  LONG=1; shift ;;
    --label) LABEL="$2"; shift 2 ;;
    *)       SRC="$1"; shift ;;
  esac
done
[ -f "$SRC" ] || { echo "usage: verify_accuracy.sh <scene_openspace.cu> [--long] [--label NAME]"; exit 2; }

TOL_ABS=1e-6
TOL_NULL=1e-5
CASES=("30000 3 140 50 40.0|dielectric_r40_g140|abs"
       "30000 1 140 50 40.0|drude_r40_truncated|abs"
       "30000 4 140 50 40.0|vacuum_r40_g140|null")
[ $LONG = 1 ] && CASES+=("150000 1 140 50 40.0|drude_r40_g140_long|abs")

FP64="-O3 $ARCH -std=c++17 -lcublas"
# fp32 side: production flags + -DFDTD_C32_FP32. The chunked GEMM precision is selected by FDTD_C32_FP32,
# NOT by FDTD_USE_FLOAT (scene_openspace.cu ~3715). Without it the "fp32" side would silently run DGEMM;
# the T-path tooth detects that (exit 5).
FP32="-O3 $ARCH --use_fast_math -std=c++17 -DFDTD_USE_FLOAT -DFDTD_C32_FP32 -lcublas"
WORK="acc_${LABEL}"; rm -rf "$WORK"; mkdir -p "$WORK" bin
NR=0; NV=0; NT=0
red()  { echo "  [FAIL] $*"; NR=$((NR+1)); }
void() { echo "  [VOID] $*"; NV=$((NV+1)); }
ok()   { echo "  [OK]   $*"; }
tooth(){ echo "  [TOOTH-BROKEN] $*"; NT=$((NT+1)); }

echo "=============================================================="
echo " verify_accuracy.sh  src=$SRC  md5=$(md5sum "$SRC" | cut -c1-12)  long=$LONG"
echo "=============================================================="
echo "[0] comparator self-test (T-cmp)"
REFDAT=""
for f in "$HERE/../tests/golden_openspace/dielectric_r40_g140.dat"; do [ -f "$f" ] && REFDAT="$f"; done
if [ -z "$REFDAT" ]; then void "T-cmp: no reference .dat to self-test on"
else python3 "$HERE/absdiff.py" selftest "$REFDAT" $TOL_ABS | sed 's/^/  /'; [ ${PIPESTATUS[0]} -eq 0 ] || tooth "T-cmp comparator"; fi

echo "[1] build"
build() { $CUDA/bin/nvcc $2 -o "$1" "$SRC" > "$WORK/build_$(basename $1).log" 2>&1; }
build bin/acc64_$LABEL "$FP64"                          || void "fp64 build failed"
build bin/acc32_$LABEL "$FP32"                          || void "fp32 build failed"
build bin/accbug_$LABEL "$FP32 -DFDTD_C32_BUG_SHIFT"    || void "fp32 BUG_SHIFT build failed"
for b in acc64 acc32 accbug; do [ -f bin/${b}_$LABEL ] && echo "  bin/${b}_$LABEL md5=$(md5sum bin/${b}_$LABEL | cut -c1-12)"; done
if [ -f bin/acc32_$LABEL ] && [ -f bin/accbug_$LABEL ] && cmp -s bin/acc32_$LABEL bin/accbug_$LABEL; then
  tooth "T-bug: BUG_SHIFT binary is identical to the clean build (macro not taking effect)"; fi

run() {  # run <bin> <backend> <args> <dir>
  mkdir -p "$4"; ( cd "$4" && FDTD_DFT_BACKEND=$2 "../../bin/$1" $3 > run.txt 2>&1; echo $? > .rc )
  local f; f=$(find "$4" -maxdepth 1 -name "fdtd_spectra*.dat" | head -1)
  [ -n "$f" ] && mv "$f" "$4/out.dat"
}
path_ok() {  # path_ok <dir> <backend> <gemm>
  if [ "$2" = running ]; then grep -q "Monitor backend: RunningDFT" "$1/run.txt"
  else grep -q "inner=$3" "$1/run.txt"; fi
}

echo "[2] runs + gates"
for entry in "${CASES[@]}"; do
  IFS='|' read -r ARGS NAME KIND <<< "$entry"
  for P in 64 32; do
    GEMM=$([ $P = 64 ] && echo "fp64 DGEMM" || echo "fp32 SGEMM")
    [ -f bin/acc${P}_$LABEL ] || { void "$NAME fp$P: no binary"; continue; }
    dB="$WORK/${NAME}_fp${P}_running"; dC="$WORK/${NAME}_fp${P}_chunked"
    S=$(date +%s); run acc${P}_$LABEL running "$ARGS" "$dB"; run acc${P}_$LABEL chunked "$ARGS" "$dC"; E=$(( $(date +%s)-S ))
    if [ ! -f "$dB/out.dat" ] || [ ! -f "$dC/out.dat" ]; then void "$NAME fp$P: missing output (rc B=$(cat $dB/.rc) C=$(cat $dC/.rc))"; continue; fi
    path_ok "$dB" running "" || tooth "T-path $NAME fp$P running: backend line not found"
    path_ok "$dC" chunked "$GEMM" || tooth "T-path $NAME fp$P chunked: '$GEMM' not found"
    if [ "$KIND" = abs ]; then
      M=$(python3 "$HERE/absdiff.py" cmp "$dC/out.dat" "$dB/out.dat" $TOL_ABS); rc=$?
      case $rc in 0) ok "G-abs  $NAME fp$P ($GEMM)  $M  [${E}s]";; 1) red "G-abs  $NAME fp$P ($GEMM)  $M";; *) void "G-abs $NAME fp$P  $M";; esac
    else
      for X in B:$dB C:$dC; do
        M=$(python3 "$HERE/absdiff.py" null "${X#*:}/out.dat" $TOL_NULL); rc=$?
        case $rc in 0) ok "G-null $NAME fp$P ${X%%:*}  $M";; 1) red "G-null $NAME fp$P ${X%%:*}  $M";; *) void "G-null $NAME fp$P  $M";; esac
      done
    fi
  done
done

echo "[3] tooth T-bug (BUG_SHIFT must turn G-abs red on drude_r40_truncated)"
if [ -f bin/accbug_$LABEL ] && [ -f "$WORK/drude_r40_truncated_fp32_running/out.dat" ]; then
  d="$WORK/tooth_bug"; run accbug_$LABEL chunked "30000 1 140 50 40.0" "$d"
  if [ -f "$d/out.dat" ]; then
    M=$(python3 "$HERE/absdiff.py" cmp "$d/out.dat" "$WORK/drude_r40_truncated_fp32_running/out.dat" $TOL_ABS); rc=$?
    if [ $rc -eq 1 ]; then ok "T-bug bites: $M"; else tooth "T-bug did not bite: $M"; fi
  else void "T-bug: no output"; fi
else void "T-bug: prerequisites missing"; fi

echo "--------------------------------------------------------------"
echo " red=$NR  void=$NV  broken-teeth=$NT"
[ $NT -gt 0 ] && { echo " RESULT: a tooth is broken — the gate cannot be trusted (exit 5)"; exit 5; }
[ $NR -gt 0 ] && { echo " RESULT: FAIL (exit 1)"; exit 1; }
[ $NV -gt 0 ] && { echo " RESULT: VOID — not green (exit 2)"; exit 2; }
echo " RESULT: PASS (exit 0)"; exit 0
