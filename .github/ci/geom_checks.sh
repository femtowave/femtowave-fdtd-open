#!/usr/bin/env bash
# CI (no GPU): geometry audit (item B1). Every structure of the open-space and PBC scenes is placed on the Yee lattice
# by the scenes' own host code (FDTD_GEOM_AUDIT=<json>, returns before any CUDA call), and tools/geom_audit.py checks
# mirror symmetry per axis on the physical sample positions.
#
# The two scenes are CUDA sources, so unlike cpu_checks.sh the binary is compiled with nvcc; no GPU is needed to build
# it or to run the audit. Device code is emitted as PTX only (no ptxas), which keeps the build short; the host code
# is the production code (same macros as the production profile of tools/build_v1.sh). Every audit runs with
# CUDA_VISIBLE_DEVICES=-1, so a CUDA call before the dump would fail even on a machine that has a GPU.
set -eu
cd "$(dirname "$0")/../.."
NVCC=${CUDA:-/usr/local/cuda}/bin/nvcc
[ -x "$NVCC" ] || NVCC=$(command -v nvcc || true)
[ -n "$NVCC" ] || { echo "geom_checks: nvcc not found (set CUDA=<toolkit root>); the scenes are CUDA sources"; exit 1; }
B=ci_bin/geom; mkdir -p $B
ARCH="-arch=compute_75 -code=compute_75"
FP32="-O1 $ARCH -std=c++17 -DFDTD_USE_FLOAT -DFDTD_C32_FP32 -DFDTD_PRODUCTION_CHUNKED -I src"
echo "== build ($("$NVCC" --version | grep -o 'release [0-9.]*'), PTX only)"
"$NVCC" $FP32 -DFDTD_SCENE_NO_MAIN -c -o $B/pbc.o src/scene_pbc.cu 2> $B/build_pbc.log
"$NVCC" $FP32 -DFDTD_SCENE_NO_MAIN -c -o $B/open.o src/scene_openspace.cu 2> $B/build_open.log
"$NVCC" -O1 $ARCH -std=c++17 -DFDTD_USE_FLOAT -DFDTD_SCENE_NO_MAIN -c -o $B/bloch.o src/scene_pbc_oblique.cu 2> $B/build_bloch.log
"$NVCC" $FP32 -DFDTD_SCENE_LINK_TUS -DFDTD_SCENE_WITH_BLOCH -c -o $B/driver.o src/fdtd.cu 2> $B/build_driver.log
"$NVCC" $ARCH -o $B/fw $B/pbc.o $B/open.o $B/bloch.o $B/driver.o -lcublas
FW=$PWD/$B/fw; T="python3 tools/geom_audit.py"; bad=0
audit() {   # audit NAME ENV... -- ARGS...   (writes $B/NAME.json)
    local name=$1; shift; local envs=(); while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
    env "${envs[@]}" CUDA_VISIBLE_DEVICES=-1 FDTD_GEOM_AUDIT=$PWD/$B/$name.json "$FW" "$@" > $B/$name.log 2>&1 \
        || { echo "  FAIL $name: the audit run failed"; cat $B/$name.log; bad=1; return 0; }
}
check() {   # check NAME: the checker must pass
    if $T check $B/$1.json > $B/$1.txt; then echo "  ok   $1  ($(tail -1 $B/$1.txt))"
    else echo "  FAIL $1"; grep -E 'FAIL|NO' $B/$1.txt | head -20; bad=1; fi
}
echo "== checker self-test"; $T selftest || bad=1
OPEN="--scene openspace 1000 1"
echo "== open space: symmetry of every structure"
audit o100 -- $OPEN 100 5 20;                                       check o100
audit o101 -- $OPEN 101 5 20;                                       check o101
audit o100sx FDTD_SYM_X=1 -- $OPEN 100 5 20;                        check o100sx
audit o100sy FDTD_SYM_Y=1 -- $OPEN 100 5 20;                        check o100sy
audit o100sxy FDTD_SYM_X=1 FDTD_SYM_Y=1 -- $OPEN 100 5 20;          check o100sxy
audit o81p8 FDTD_PML_CELLS=8 -- $OPEN 81 5 12;                      check o81p8
audit o100q FDTD_QSCA2=14 -- $OPEN 100 5 20;                        check o100q
audit o101q FDTD_QSCA2=13 -- $OPEN 101 5 20;                        check o101q
audit o100qs FDTD_QSCA2=14 FDTD_SYM_X=1 FDTD_SYM_Y=1 -- $OPEN 100 5 20; check o100qs
audit o90shell -- --scene openspace 1000 2 90 5 20 10;              check o90shell
echo "== open space: a symmetry-plane run against the full grid (distance from the centre on the plane axis)"
for h in o100sx o100sy o100sxy; do
    if $T compare $B/o100.json $B/$h.json > $B/cmp_$h.txt; then echo "  ok   $h vs o100  ($(tail -1 $B/cmp_$h.txt))"
    else echo "  FAIL $h vs o100"; grep NO $B/cmp_$h.txt | head; bad=1; fi
done
if $T compare $B/o100q.json $B/o100qs.json > $B/cmp_q.txt; then echo "  ok   o100qs vs o100q  ($(tail -1 $B/cmp_q.txt))"
else echo "  FAIL o100qs vs o100q"; grep NO $B/cmp_q.txt | head; bad=1; fi
echo "== PBC"
mkdir -p $B/pbc_out
PBC="--scene pbc --output-dir $PWD/$B/pbc_out --radius-um 0.3 --height-um 0.4"
audit p24 -- $PBC --nx 24 --ny 20;                                  check p24
audit p25 -- $PBC --nx 25 --ny 25 --pml-thickness 8;                check p25
echo "== reverse tests: the checker must bite"
audit rbug FDTD_GEOM_AUDIT_BUG=1 -- $OPEN 100 5 20
set +e; $T check $B/rbug.json > $B/rbug.txt; r=$?; set -e
if [ $r = 1 ] && grep -q 'FAIL tfsf.Ex.z' $B/rbug.txt; then echo "  ok   FDTD_GEOM_AUDIT_BUG=1 (sff+1 in the dump) is caught: $(grep -c '^  FAIL' $B/rbug.txt) failing structures"
else echo "  FAIL the sff+1 tooth was not caught (rc $r)"; bad=1; fi
python3 - $B/o100.json $B/redit.json <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
for e in d["samples"]:          # hand edit: the high-x flux face one cell too far out (Ez only, its H partner kept)
    if e["name"] == "flux.x.Ez.hi": e["x"] = [e["x"][0] + 1, e["x"][1] + 1]
json.dump(d, open(sys.argv[2], "w"))
PY
set +e; $T check $B/redit.json > $B/redit.txt; r=$?; set -e
if [ $r = 1 ] && grep -q 'FAIL flux.x.Ez' $B/redit.txt && grep -q 'FAIL colocate:flux.x.hi.EzHy' $B/redit.txt; then
    echo "  ok   hand-edited flux face (x+1) is caught as an asymmetric pair and as an E/H colocation error"
else echo "  FAIL the hand-edited flux face was not caught (rc $r)"; bad=1; fi
audit rtf FDTD_SYM_X=1 FDTD_SYM_BUG_TF=1 -- $OPEN 100 5 20
set +e; $T compare $B/o100.json $B/rtf.json > $B/rtf.txt; r=$?; set -e
if [ $r = 1 ] && grep -q 'NO  tfsf' $B/rtf.txt; then echo "  ok   FDTD_SYM_BUG_TF=1 (TF region not extended to the plane) is caught by compare"
else echo "  FAIL compare did not catch FDTD_SYM_BUG_TF (rc $r)"; bad=1; fi
echo "== src/ffloat.hpp on the device: --use_fast_math keeps the explicitly rounded instructions (PTX)"
"$NVCC" -O3 $ARCH --use_fast_math -std=c++17 -I src -ptx -o $B/ffloat.ptx tests/host/ffloat_device.cu 2> $B/build_ffloat.log || { cat $B/build_ffloat.log; bad=1; }
# --use_fast_math implies -ftz=true, so the rounded instructions appear as add.rn.ftz.f32 etc.
for op in add sub fma; do
  c=$(grep -c -E "\b$op\.rn(\.ftz)?\.f32" $B/ffloat.ptx 2>/dev/null || true)
  if [ "${c:-0}" -gt 0 ]; then echo "  ok   $op.rn[.ftz].f32 present ($c)"; else echo "  FAIL $op.rn[.ftz].f32 missing from the ffloat PTX"; bad=1; fi
done
# reverse: the same probe with plain + and - in place of __fadd_rn / __fsub_rn must lose the .rn add and sub
mkdir -p $B/ffplain && sed -e 's/return __fadd_rn(a, b);/return a + b;/' -e 's/return __fsub_rn(a, b);/return a - b;/' src/ffloat.hpp > $B/ffplain/ffloat.hpp
if "$NVCC" -O3 $ARCH --use_fast_math -std=c++17 -I $B/ffplain -ptx -o $B/ffplain.ptx tests/host/ffloat_device.cu 2> $B/build_ffplain.log; then
  if grep -q -E "\b(add|sub)\.rn(\.ftz)?\.f32" $B/ffplain.ptx; then echo "  FAIL reverse: plain + / - still show .rn add/sub, the PTX check cannot bite"; bad=1
  else echo "  ok   reverse: plain + / - give no .rn add/sub (the PTX check bites)"; fi
else cat $B/build_ffplain.log; bad=1; fi
[ $bad = 0 ] && echo "geometry checks passed" || { echo "geometry checks FAILED"; exit 1; }
