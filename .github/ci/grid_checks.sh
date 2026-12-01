#!/usr/bin/env bash
# CI (no GPU): graded grids. --scene pbc: graded z (steps NU1/NU2, src/grid_axis.hpp); --scene openspace: graded x, y, z
# (step NU3, src/graded_open.hpp; items 5-7 below).
#   1. host unit test of the axis builder (tests/unit/grid_axis_test.cc): a uniform axis stores the old scalar bit for
#      bit (and the host expressions that read it give the old bits); graded: sum of spacings = length, dual = mean of
#      neighbouring primal, ratio limit, exact fine block; refusals. Reverse build (dual = primal) must exit 1.
#   2. tools/graded_lattice.py selftest: the independent 1-D lattice reference (uniform limit == tools/o4gate.py rt,
#      vacuum R = 0 / T = 1, R + T = 1 lossless, second-order convergence to the continuous TMM on a smooth mapping).
#   3. the scene's own host code (nvcc, PTX only, as geom_checks.sh): FDTD_NU_AXIS_ONLY=1 writes z_axis.txt (spacings,
#      positions, plane indices, dt, the Drude Ex nodes of the material fill) and returns before any CUDA call;
#      tools/graded_lattice.py axischeck rebuilds all of it independently and must agree (uniform and graded layouts).
#      Structure-file cases check exact zH alignment, Ex/Ey/Ez material IDs at their staggered z positions,
#      unchanged uniform lateral spacings and counts, and refusal of an off-grid named layer interface.
#   4. every refusal: ratio > 1.2, grading reaching a monitor, grading moved into the CPML (test hook
#      FDTD_NU_BUG_CPML), substrate layout, mirror, geometry audit, other scenes, a non-default frame, options without
#      --dz-fine-nm, fine >= coarse. Each must fail with its own message.
# Open space, graded x, y, z (step NU3, src/graded_open.hpp, FDTD_NU_FINE_NM):
#   5. host unit test tests/unit/graded_open_test.cc (layout, exact mirror positions, face widths, guards, refusals,
#      the Yee-position material fill: uniform tables == the old uniform fill voxel for voxel, graded: mirror symmetry
#      per axis and sphere-volume convergence); reverse builds (-DGRADED_OPEN_TEST_BUG_FILL, -DFDTD_GRID_AXIS_BUG_DUAL)
#      must exit 1. tools/graded_open.py selftest (independent axis rebuild, exact 1-D lattice of the graded line).
#   6. the scene's own host code (FDTD_GEOM_AUDIT, no CUDA call): tools/geom_audit.py check on the graded positions
#      (every structure mirror-symmetric per axis, flux-box E/H colocation), tools/graded_open.py axischeck (node tables
#      == the independent rebuild) and fillcheck (material maps == the tool's own fill), scenes 1-4 and several layouts;
#      reverse tests: FDTD_NU_BUG_FILL (uniform fill formula) must fail fillcheck, a hand-edited node table must fail the
#      symmetry check.
#   7. open-space refusals, each with its own message: grading reaching the flux box / TF/SF box, the block moved into
#      the CPML (FDTD_NU_BUG_CPML), odd gridN, ratio > 1.2, fine >= coarse, FDTD_NU_RATIO without FDTD_NU_FINE_NM,
#      symmetry planes, the DPW, the volume monitor, a negative pad.
set -eu
cd "$(dirname "$0")/../.."
B=ci_bin/grid; mkdir -p $B
CXX="g++ -O2 -std=c++17 -ffp-contract=off -Wall -I src"
echo "== unit test (tests/unit/grid_axis_test.cc)"
$CXX tests/unit/grid_axis_test.cc -o $B/grid_axis_test
$B/grid_axis_test > $B/grid_axis_test.log || { cat $B/grid_axis_test.log; exit 1; }
tail -1 $B/grid_axis_test.log
echo "== reverse test: the unit test built with the dual spacing set to the primal one (FDTD_GRID_AXIS_BUG_DUAL) must fail"
$CXX -DFDTD_GRID_AXIS_BUG_DUAL tests/unit/grid_axis_test.cc -o $B/grid_axis_bug
set +e; $B/grid_axis_bug > $B/grid_axis_bug.log; r=$?; set -e
[ $r = 1 ] || { echo "the grid-axis reverse test did not bite (rc $r)"; exit 1; }
echo "  ok   $(grep -c '^  FAIL' $B/grid_axis_bug.log) checks fail with the dual spacing wrong"
echo "== 1-D lattice reference self-test (tools/graded_lattice.py)"
python3 tools/graded_lattice.py selftest

NVCC=${CUDA:-/usr/local/cuda}/bin/nvcc
[ -x "$NVCC" ] || NVCC=$(command -v nvcc || true)
[ -n "$NVCC" ] || { echo "grid_checks: nvcc not found (set CUDA=<toolkit root>); the scene is a CUDA source"; exit 1; }
ARCH="-arch=compute_75 -code=compute_75"
FP32="-O1 $ARCH -std=c++17 -DFDTD_USE_FLOAT -DFDTD_C32_FP32 -DFDTD_PRODUCTION_CHUNKED -I src"
echo "== build ($("$NVCC" --version | grep -o 'release [0-9.]*'), PTX only)"
"$NVCC" $FP32 -DFDTD_SCENE_NO_MAIN -c -o $B/pbc.o src/scene_pbc.cu 2> $B/build_pbc.log
"$NVCC" $FP32 -DFDTD_SCENE_NO_MAIN -c -o $B/open.o src/scene_openspace.cu 2> $B/build_open.log
"$NVCC" -O1 $ARCH -std=c++17 -DFDTD_USE_FLOAT -DFDTD_SCENE_NO_MAIN -c -o $B/bloch.o src/scene_pbc_oblique.cu 2> $B/build_bloch.log
"$NVCC" $FP32 -DFDTD_SCENE_LINK_TUS -DFDTD_SCENE_WITH_BLOCH -c -o $B/driver.o src/fdtd.cu 2> $B/build_driver.log
"$NVCC" $ARCH -o $B/fw $B/pbc.o $B/open.o $B/bloch.o $B/driver.o -lcublas
FW=$PWD/$B/fw; bad=0
echo "== the scene's z axis == the independent rebuild (FDTD_NU_AXIS_ONLY, no CUDA call)"
F="--radius-um 100 --nx 8 --ny 8 --pml-thickness 24 --src-from-pml 4 --src-to-mon 20"
n=0
while IFS= read -r A; do
    n=$((n+1)); W=$B/ax$n; rm -rf $W
    if ! CUDA_VISIBLE_DEVICES=-1 FDTD_NU_AXIS_ONLY=1 "$FW" --scene pbc $A --output-dir $W > $B/ax$n.log 2>&1; then
        echo "  FAIL axis $n: the run failed"; cat $B/ax$n.log; bad=1; continue; fi
    if m=$(python3 tools/graded_lattice.py axischeck $W/z_axis.txt $A); then echo "  ok   axis $n: $m"
    else echo "  FAIL axis $n ($A): $m"; bad=1; fi
done <<EOF
$F --height-um 0.04 --mon-to-obj 20 --dx-nm 80 --dy-nm 80 --dz-nm 80 --dz-fine-nm 10 --z-grading-ratio 1.189207115002721
$F --height-um 0.04 --mon-to-obj 20 --dx-nm 80 --dy-nm 80 --dz-nm 80 --dz-fine-nm 10 --z-grading-ratio 1.2 --z-fine-pad 0
$F --height-um 0.02 --mon-to-obj 20 --dx-nm 16 --dy-nm 16 --dz-nm 16 --dz-fine-nm 2 --z-grading-ratio 1.2 --nfreq 50
$F --height-um 0.037 --mon-to-obj 6 --dx-nm 40 --dy-nm 40 --dz-nm 40 --dz-fine-nm 3 --z-grading-ratio 1.13 --z-fine-pad 5 --nz 300
$F --height-um 0.04 --mon-to-obj 20 --dx-nm 80 --dy-nm 80 --dz-nm 10
$F --height-um 2.4 --mon-to-obj 56 --dx-nm 20 --dy-nm 20 --dz-nm 20
--dz-fine-nm 10 --dz-nm 40
--dz-nm 40
EOF
echo "== graded z with a structure file (no CUDA call)"
python3 tests/host/graded_structure_axis.py "$FW" "$B/structure_axis"
echo "== refusals (each must fail with its own message)"
G="--radius-um 100 --height-um 0.04 --nx 8 --ny 8 --dx-nm 80 --dy-nm 80 --dz-nm 80 --mon-to-obj 20 --dz-fine-nm 10"
refuse() {   # refuse NAME PATTERN ENV... -- ARGS...
    local name=$1 pat=$2; shift 2; local envs=(); while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
    set +e; env "${envs[@]}" CUDA_VISIBLE_DEVICES=-1 FDTD_NU_AXIS_ONLY=1 "$FW" "$@" --output-dir $B/ref > $B/ref.log 2>&1; local r=$?; set -e
    if [ $r != 0 ] && grep -q -- "$pat" $B/ref.log; then echo "  ok   $name: $(grep -m1 FATAL $B/ref.log | cut -c1-150)"
    else echo "  FAIL $name (rc $r, expected a message with '$pat')"; cat $B/ref.log; bad=1; fi
}
# (the scene takes the FIRST occurrence of a flag: overrides go before $G)
refuse "ratio 1.25"                "exceeds the limit 1.2"         X=0 -- --scene pbc --z-grading-ratio 1.25 $G
refuse "grading reaches k_ref"      "overlaps the reflection monitor" X=0 -- --scene pbc --mon-to-obj 1 $G
refuse "grading in the CPML (hook)" "overlaps the CPML (low z)"     FDTD_NU_BUG_CPML=1 -- --scene pbc $G
refuse "substrate layout"           "default layout only"           X=0 -- --scene pbc --layout substrate $G
refuse "substrate with structure"    "default layout only"           X=0 -- --scene pbc --layout substrate --dz-fine-nm 2 --structure "$B/structure_axis/stack.json"
refuse "mirror (substrate only)"    "default layout only"           X=0 -- --scene pbc --layout substrate --mirror 1 $G
refuse "geometry audit"             "not implemented for a graded"  FDTD_GEOM_AUDIT=$B/x.json -- --scene pbc $G
refuse "fine >= coarse"             "must be smaller than the coarse" X=0 -- --scene pbc --dz-nm 10 $G
refuse "ratio without --dz-fine-nm" "need --dz-fine-nm"             X=0 -- --scene pbc --z-grading-ratio 1.1
refuse "pbc-oblique"                "for --scene pbc only"          X=0 -- --scene pbc-oblique --dz-fine-nm 5
refuse "open space"                 "for --scene pbc only"          X=0 -- --scene openspace 100 3 140 50 40 --dz-fine-nm 5
refuse "non-default frame"          "only available in the core frame" X=0 -- --scene pbc $G --direction +x
echo "== open space: unit test (tests/unit/graded_open_test.cc)"
$CXX tests/unit/graded_open_test.cc -o $B/graded_open_test
$B/graded_open_test > $B/graded_open_test.log || { cat $B/graded_open_test.log; exit 1; }
grep 'volume error' $B/graded_open_test.log; tail -1 $B/graded_open_test.log
for h in GRADED_OPEN_TEST_BUG_FILL FDTD_GRID_AXIS_BUG_DUAL; do
    $CXX -D$h tests/unit/graded_open_test.cc -o $B/graded_open_bug
    set +e; $B/graded_open_bug > $B/graded_open_bug.log; r=$?; set -e
    if [ $r = 1 ]; then echo "  ok   reverse build -D$h: $(grep -c '^  FAIL' $B/graded_open_bug.log) checks fail"
    else echo "  FAIL reverse build -D$h did not bite (rc $r)"; bad=1; fi
done
echo "== open space: subpixel smoothing unit test (tests/unit/subpixel_test.cc)"
$CXX -O2 tests/unit/subpixel_test.cc -o $B/subpixel_test
$B/subpixel_test > $B/subpixel_test.log || { cat $B/subpixel_test.log; exit 1; }
tail -1 $B/subpixel_test.log
$CXX -O2 -DSUBPIX_TEST_BUG_ASYM tests/unit/subpixel_test.cc -o $B/subpixel_bug
set +e; $B/subpixel_bug > $B/subpixel_bug.log; r=$?; set -e
if [ $r = 1 ]; then echo "  ok   reverse build -DSUBPIX_TEST_BUG_ASYM: $(grep -c '^  FAIL' $B/subpixel_bug.log) checks fail"
else echo "  FAIL reverse build -DSUBPIX_TEST_BUG_ASYM did not bite (rc $r)"; bad=1; fi
echo "== open space: tools/graded_open.py selftest"
python3 tools/graded_open.py selftest
echo "== open space: the scene's graded layout (FDTD_GEOM_AUDIT, no CUDA call): symmetry, node tables, material maps"
GA="python3 tools/geom_audit.py"; GO="python3 tools/graded_open.py"
oaudit() {   # oaudit NAME ENV... -- ARGS...
    local name=$1; shift; local envs=(); while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
    env "${envs[@]}" CUDA_VISIBLE_DEVICES=-1 FDTD_GEOM_AUDIT=$PWD/$B/$name.json "$FW" --scene openspace "$@" > $B/$name.log 2>&1
}
while IFS='|' read -r name envs args; do
    if ! oaudit $name $envs -- $args; then echo "  FAIL $name: the audit run failed"; cat $B/$name.log; bad=1; continue; fi
    set +e; $GA check $B/$name.json > $B/$name.chk; ra=$?; b=$($GO axischeck $B/$name.json); rb=$?
    $GO fillcheck $B/$name.json > $B/$name.fill; rc=$?; set -e; a=$(tail -1 $B/$name.chk); c=$(tail -1 $B/$name.fill)
    if [ $ra = 0 ] && [ $rb = 0 ] && [ $rc = 0 ]; then echo "  ok   $name: $a | $(echo "$b" | cut -c1-100) | $c"
    else echo "  FAIL $name: $a | $b | $c"; bad=1; fi
done <<'LAYOUTS'
og1|FDTD_NU_FINE_NM=1|1000 1 160 5 40 20 4
og2|FDTD_NU_FINE_NM=1|1000 2 160 5 40 20 4
og3|FDTD_NU_FINE_NM=1 FDTD_NU_RATIO=1.189207115002721 FDTD_QSCA2=14|1000 3 160 5 40 20 4
og4|FDTD_NU_FINE_NM=1 FDTD_NU_OUTER=1|1000 4 136 5 40 20 4
og5|FDTD_NU_FINE_NM=2 FDTD_NU_PAD=0 FDTD_NU_RATIO=1.1 FDTD_NU_OUTER=1|1000 1 120 5 30.5 20 8
og6|FDTD_NU_FINE_NM=0.7 FDTD_NU_PAD=5 FDTD_PML_CELLS=8 FDTD_NU_OUTER=1|1000 3 150 5 17.3 10 3.1
og7|FDTD_NU_FINE_NM=0.7 FDTD_PML_CELLS=8|1000 3 150 5 17.3 10 3.1
og8|FDTD_NU_FINE_NM=1 FDTD_NU_PAD=32 FDTD_QSCA2=14|1000 3 208 5 40 20 4
og9|FDTD_NU_FINE_NM=1 FDTD_NU_OUTER=1 FDTD_QSCA2=14|1000 3 160 5 40 20 4
LAYOUTS
oaudit ogbf FDTD_NU_FINE_NM=1 FDTD_NU_BUG_FILL=1 -- 1000 3 160 5 40 20 4 || true
set +e; $GO fillcheck $B/ogbf.json > $B/ogbf.txt; r=$?; set -e
if [ $r = 1 ]; then echo "  ok   FDTD_NU_BUG_FILL=1 (uniform fill formula on the graded grid) is caught: $(tail -1 $B/ogbf.txt)"
else echo "  FAIL fillcheck did not catch FDTD_NU_BUG_FILL (rc $r)"; bad=1; fi
python3 - $B/og1.json $B/ogedit.json <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
d["axes"]["x"]["H"][d["graded"]["c"] + d["graded"]["q"] + 2] += 0.3   # one half node of the high-x ramp moved by 0.3 nm
json.dump(d, open(sys.argv[2], "w"))
PY
set +e; $GA check $B/ogedit.json > $B/ogedit.txt; r=$?; set -e
if [ $r = 1 ]; then echo "  ok   a hand-edited node table (one x half node moved) is caught: $(grep -c '  FAIL' $B/ogedit.txt) failing structures"
else echo "  FAIL the hand-edited node table was not caught (rc $r)"; bad=1; fi
echo "== open space: refusals (each must fail with its own message)"
orefuse() {   # orefuse NAME PATTERN ENV... -- ARGS...
    local name=$1 pat=$2; shift 2; local envs=(); while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
    set +e; env "${envs[@]}" CUDA_VISIBLE_DEVICES=-1 FDTD_GEOM_AUDIT=$PWD/$B/oref.json "$FW" --scene openspace "$@" > $B/oref.log 2>&1; local r=$?; set -e
    if [ $r != 0 ] && grep -q -- "$pat" $B/oref.log; then echo "  ok   $name: $(grep -m1 FATAL $B/oref.log | cut -c1-150)"
    else echo "  FAIL $name (rc $r, expected a message with '$pat')"; cat $B/oref.log; bad=1; fi
}
OA="1000 3 160 5 40 20 4"
orefuse "ramp at the flux box"      "overlaps the NTFF flux box"      FDTD_NU_FINE_NM=1 FDTD_NU_OUTER=1 -- 1000 3 134 5 40 20 4
orefuse "ramp at the TF/SF box"     "overlaps the TF/SF box"          FDTD_NU_FINE_NM=1 FDTD_NU_OUTER=1 -- 1000 3 128 5 40 20 4
orefuse "inner: pad 6"              "must be >= 7"                    FDTD_NU_FINE_NM=1 FDTD_NU_PAD=6 -- $OA
orefuse "inner: no coarse room"     "overlaps the CPML (low end)"     FDTD_NU_FINE_NM=1 -- 1000 3 120 5 40 20 4
orefuse "block in the CPML (hook)"  "overlaps the CPML (low end)"     FDTD_NU_FINE_NM=1 FDTD_NU_BUG_CPML=1 -- $OA
orefuse "odd gridN"                 "needs an even gridN"             FDTD_NU_FINE_NM=1 -- 1000 3 161 5 40 20 4
orefuse "ratio 1.25"                "exceeds the limit 1.2"           FDTD_NU_FINE_NM=1 FDTD_NU_RATIO=1.25 -- $OA
orefuse "fine >= coarse"            "must be smaller than the coarse" FDTD_NU_FINE_NM=4 -- $OA
orefuse "ratio without the fine"    "need FDTD_NU_FINE_NM"            FDTD_NU_RATIO=1.1 -- $OA
orefuse "symmetry plane x"          "symmetry planes"                 FDTD_NU_FINE_NM=1 FDTD_SYM_X=1 -- $OA
orefuse "symmetry plane y"          "symmetry planes"                 FDTD_NU_FINE_NM=1 FDTD_SYM_Y=1 -- $OA
orefuse "oblique incidence (DPW)"   "discrete plane wave"             FDTD_NU_FINE_NM=1 FDTD_INCIDENT_DIR=1,2,0 -- $OA
orefuse "volume monitor"            "volume monitor"                  FDTD_NU_FINE_NM=1 FDTD_VOLMON=vol -- $OA
orefuse "negative pad"              "FDTD_NU_PAD must be >= 0"        FDTD_NU_FINE_NM=1 FDTD_NU_PAD=-1 -- $OA
[ $bad = 0 ] || { echo "grid checks FAILED"; exit 1; }
echo "grid checks passed"
