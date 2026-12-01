#!/usr/bin/env bash
# CI (no GPU): the structure file (docs/structure_file.md; src/json_mini.hpp, src/structure.hpp and the structure-file
# shapes of src/geometry.hpp). The reader and the shapes are host-only, so they are checked here with g++; the GPU-side
# acceptance (every built-in open-space scene written as a file gives byte-identical spectra) is a GPU job.
#   1. host unit test tests/unit/structure_test.cc: strict JSON, every refusal with the key's path, repeat expansion,
#      reach, the file sphere == the built-in sphere at 1e6 lattice points, box / ellipsoid / cylinder membership.
#   2. every file under examples/07_structure_file/structures/ loads.
#   3. reverse tests: a copy of a header with one rule broken must make the unit test exit 1.
set -eu
cd "$(dirname "$0")/../.."
B=ci_bin/structure; mkdir -p $B
CXX="g++ -O2 -std=c++17 -Wall -Wextra -I src"
echo "== unit test (tests/unit/structure_test.cc)"
$CXX tests/unit/structure_test.cc -o $B/structure_test
$B/structure_test > $B/structure_test.log || { cat $B/structure_test.log; exit 1; }
tail -1 $B/structure_test.log
echo "== example structure files load"
cat > $B/load.cc <<'CC'
#include "structure.hpp"
int main(int c, char** v) { int bad = 0; for (int i = 1; i < c; ++i) { fdtd::structure::Structure s; std::string e;
  if (!fdtd::structure::load(v[i], s, e)) { std::printf("  FAIL %s\n", e.c_str()); bad = 1; } else std::printf("  ok   %s: %zu objects, reach %.6g nm\n", v[i], s.objects.size(), s.reach_nm()); }
  return bad; }
CC
$CXX $B/load.cc -o $B/load
$B/load examples/07_structure_file/structures/*.json
echo "== reverse tests: a broken rule must be caught"
bad=0
reverse() {   # reverse NAME FILE SED-EXPRESSION
    local name=$1 file=$2 expr=$3; local D=$B/rev_$name; rm -rf $D; mkdir -p $D; cp src/json_mini.hpp src/structure.hpp src/geometry.hpp $D/
    sed -e "$expr" src/$file > $D/$file
    cmp -s $D/$file src/$file && { echo "  FAIL $name: the sed expression changed nothing"; bad=1; return; }
    g++ -O2 -std=c++17 -I $D tests/unit/structure_test.cc -o $D/t
    set +e; $D/t > $D/t.log; local r=$?; set -e
    if [ $r = 1 ]; then echo "  ok   $name: $(grep -c '^  FAIL' $D/t.log) checks fail"
    else echo "  FAIL $name did not bite (rc $r)"; cat $D/t.log; bad=1; fi
}
reverse sphere_slots_swapped structure.hpp 's/SphereShape(st.m(O.radius), m); s->cx = cx; s->cz = cz; s->cy = cy;/SphereShape(st.m(O.radius), m); s->cx = cx; s->cz = cy; s->cy = cz;/'
reverse unknown_keys_accepted structure.hpp 's/        if (!ok) {/        if (false) {/'
reverse ellipsoid_axes_swapped structure.hpp 's/s->ay = st.m(O.v\[1\]); s->az = st.m(O.v\[2\]);/s->ay = st.m(O.v[2]); s->az = st.m(O.v[1]);/'
reverse box_full_size structure.hpp 's/s->hx = st.m(0.5 \* O.v\[0\]);/s->hx = st.m(O.v[0]);/'
reverse duplicate_keys_accepted json_mini.hpp 's/for (const auto\& kv : v.obj) if (kv.first == k) {/if (false) {/'
reverse polygon_edge_inconsistent geometry.hpp 's/const bool ya = vy\[a\] > y, yb = vy\[b\] > y;/const bool ya = vy[a] >= y, yb = vy[b] > y;/'
reverse via_only_from_layer structure.hpp 's/O.z0 = a0 < b0 ? a0 : b0; O.z1 = a1 > b1 ? a1 : b1;/O.z0 = a0; O.z1 = a1;/'
reverse um_as_nm structure.hpp 's/return unit_nm == 1.0 ? x \* 1.0e-9 : x \* 1.0e-6;/return x * 1.0e-9;/'
[ $bad = 0 ] || { echo "structure checks FAILED"; exit 1; }
echo "structure checks passed"
