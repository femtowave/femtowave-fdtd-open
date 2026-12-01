#!/usr/bin/env bash
# CI (no GPU): the general non-uniform mesh builder of NU-G1a (src/mesh_builder.hpp, docs/mesh.md). Host only; no scene
# includes the header yet, so nothing here can change a run.
#   1. tests/unit/mesh_builder_test.cc: unit checks; N0c (every refusal with its code); N2h (the open-space layout of
#      graded_open.hpp and the pbc block of grid_axis.hpp through the builder: primal spacings identical bit for bit
#      over the registered parameter matrix).
#   2. tests/unit/mesh_compare.py: N0a (C++ header vs Python twin tools/mesh_builder.py on 1000 seeded random region
#      sets: same spacings bit for bit, same refusal codes; >= 40 accepted and >= 10 refused) and N0b (invariants).
#   3. reverse tests, each must make step 1 or 2 fail: FDTD_MESH_BUG=1 (dual spacing taken as the primal),
#      FDTD_MESH_BUG=2 (merging of colliding regions disabled), FDTD_MESH_TWIN_BUG=1 (the twin's ramp uses ratio^(j+1)).
# -ffp-contract=off: no fused multiply-add, so the C++ arithmetic is the twin's, operation for operation.
set -eu
cd "$(dirname "$0")/../.."
B=ci_bin/mesh; mkdir -p $B
CXX="g++ -O2 -std=c++17 -Wall -Wextra -ffp-contract=off -I src"
echo "== unit test, N0c, N2h (tests/unit/mesh_builder_test.cc)"
$CXX tests/unit/mesh_builder_test.cc -o $B/mesh_builder_test
$B/mesh_builder_test > $B/unit.log || { cat $B/unit.log; exit 1; }
grep -E "^  (open space|pbc block|SOI axis):" $B/unit.log
tail -1 $B/unit.log
echo "== N0a, N0b: C++ vs the Python twin on random region sets"
python3 tests/unit/mesh_compare.py $B/mesh_builder_test $B/work
echo "== reverse tests: each must fail"
bad=0
bites() {   # bites NAME COMMAND...
    local name=$1; shift
    set +e; "$@" > $B/rev_$name.log 2>&1; local r=$?; set -e
    if [ $r = 1 ]; then echo "  ok   $name: $(tail -1 $B/rev_$name.log)"
    else echo "  FAIL $name did not bite (rc $r)"; tail -5 $B/rev_$name.log; bad=1; fi
}
for b in 1 2; do $CXX -DFDTD_MESH_BUG=$b tests/unit/mesh_builder_test.cc -o $B/bug$b; done
bites dual_is_primal  python3 tests/unit/mesh_compare.py $B/bug1 $B/w1
bites no_merge        python3 tests/unit/mesh_compare.py $B/bug2 $B/w2
bites twin_ramp_j1    env FDTD_MESH_TWIN_BUG=1 python3 tests/unit/mesh_compare.py $B/mesh_builder_test $B/wt
[ $bad = 0 ] || { echo "mesh checks FAILED"; exit 1; }
echo "mesh checks passed"
