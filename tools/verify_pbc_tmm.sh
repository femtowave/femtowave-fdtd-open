#!/usr/bin/env bash
# verify_pbc_tmm.sh -- the periodic scene against an EXTERNAL reference (merge program, doc 86, jobs 406/407).
#
#   air | doped-Si Drude slab 2.4 um | air, normal incidence, 500 frequencies 20-40 THz, 40000 steps, auto-stop off.
#   Reference: tools/analytic_tmm.py (Airy/TMM, written from the textbook formula, calls no project code).
#
#   Gates (fixed in doc 66 section 4 before any of this ran; never relaxed):
#     T-32   bin/femtowave       dx = 20 nm: max|dR|, max|dT| <= 2e-3      (406: 9.50e-4 / 9.81e-4; 407 CCPR 9.50e-4 / 9.80e-4)
#     T-64   bin/femtowave_fp64  dx = 20 nm: <= 2e-3                        (406 / 407: 9.51e-4 / 9.46e-4)
#     T-rev  bin/femtowave_fp64  dx = 80 nm: MUST exceed 2e-3 (the gate has teeth; 407: 1.52e-2)
#   Optional: MATERIAL_JSON=<file> runs all three with --material-json and TMM_JSON=<file> (eps from the same JSON).
#
#   exit 0 all green, 1 a red, 2 no valid verdict (a run failed or an output is missing).
#   Needs tools/build_v1.sh to have been run. About 10 s on an RTX 3060.
set -u
cd "$(dirname "$0")/.."
B32=bin/femtowave; B64=bin/femtowave_fp64
[ -x $B32 ] && [ -x $B64 ] || { echo "build first: tools/build_v1.sh"; exit 2; }
W=${WORK:-vtmm}; rm -rf "$W"; mkdir -p "$W"
EXTRA=""; if [ -n "${MATERIAL_JSON:-}" ]; then EXTRA="--material-json $(readlink -f "$MATERIAL_JSON")"; export TMM_JSON=$(readlink -f "$MATERIAL_JSON"); fi
slab() { echo "--radius-um 100 --height-um 2.4 --nx 8 --ny 8 --dx-nm $1 --dy-nm $1 --dz-nm $1 --pml-thickness 24 --src-from-pml 4 --src-to-mon 20 --mon-to-obj 56 --nfreq 500 --nmax 40000 --auto-stop-enabled 0"; }
run() { local tag=$1 b=$2 dx=$3; mkdir -p "$W/$tag"; ( cd "$W/$tag" && "../../$b" --scene pbc $(slab $dx) $EXTRA > r.txt 2>&1 ) || return 1
  find "$W/$tag" -name '*spectra*.dat' | head -1; }
S32=$(run t32 $B32 20) || { echo "T-32 run failed"; exit 2; }
S64=$(run t64 $B64 20) || { echo "T-64 run failed"; exit 2; }
S80=$(run t80 $B64 80) || { echo "T-rev run failed"; exit 2; }
red=0; void=0
chk() { local name=$1; shift; local m; m=$(python3 tools/tmm_gate.py "$@"); local rc=$?
  case $rc in 0) echo "  [OK]   $name  $m";; 1) echo "  [RED]  $name  $m"; red=1;; *) echo "  [VOID] $name  $m"; void=1;; esac; }
chk "T-32  fp32 20 nm vs TMM (<= 2e-3)" tmm "$S32" 2e-3
chk "T-64  fp64 20 nm vs TMM (<= 2e-3)" tmm "$S64" 2e-3
chk "T-rev fp64 80 nm must exceed 2e-3" rev "$S80" 2e-3
[ $void -ne 0 ] && exit 2
[ $red -ne 0 ] && exit 1
exit 0
