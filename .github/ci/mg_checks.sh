#!/usr/bin/env bash
# CI (no GPU): the x-slab domain plan of --scene openspace (src/open_domain.hpp; FDTD_OPEN_DOMAINS, FDTD_OPEN_SPLIT,
# FDTD_OPEN_DEVICES; docs 108, 113). The header is host-only, so the plan and the split rule the scene uses are checked
# here with g++; the GPU-side parts (halo copies, device replicas, bit-identity of the outputs) are the MG jobs' gates.
#   1. host unit test tests/unit/open_domain_test.cc: N = 1 identity (no variable, FDTD_OPEN_DOMAINS=1, one device ->
#      one slab (0, Nx)); equal splits for N = 2, 3, 4 by FDTD_OPEN_DOMAINS and by the device count, contiguous and
#      covering the grid, every plane admissible, the nearest-admissible rule when the target is refused; the unequal
#      split FDTD_OPEN_SPLIT=45,95 and its consistency rules (FDTD_OPEN_DOMAINS, device count); every refusal with its
#      own message (CPML, TF/SF faces, flux-box and QSCA2 faces with their H pairs, FDTD_SYM_X, non-increasing /
#      out-of-range / empty planes, no admissible plane); x_slab_owner.
#   2. reverse tests: the same test built against a copy of the header with one rule weakened (the low CPML bound off
#      by one; the QSCA2 rule removed; the nearest-admissible search starting at -1 instead of +1) must exit 1 each.
# The periodic plan (mg_plan_domains in src/scene_pbc.cu) is a static function of a CUDA source and has no host-only
# header; it is covered by the GPU jobs (MG1a-c, MG2a-b), not here.
set -eu
cd "$(dirname "$0")/../.."
B=ci_bin/mg; mkdir -p $B
CXX="g++ -O2 -std=c++17 -Wall -Wextra -I src"
echo "== unit test (tests/unit/open_domain_test.cc)"
$CXX tests/unit/open_domain_test.cc -o $B/open_domain_test
$B/open_domain_test > $B/open_domain_test.log || { cat $B/open_domain_test.log; exit 1; }
tail -1 $B/open_domain_test.log
echo "== reverse tests: a weakened split rule must be caught"
bad=0
reverse() {   # reverse NAME SED-EXPRESSION
    local name=$1 expr=$2; local D=$B/rev_$name; rm -rf $D; mkdir -p $D
    sed -e "$expr" src/open_domain.hpp > $D/open_domain.hpp
    cmp -s $D/open_domain.hpp src/open_domain.hpp && { echo "  FAIL $name: the sed expression changed nothing"; bad=1; return; }
    g++ -O2 -std=c++17 -I $D tests/unit/open_domain_test.cc -o $D/t
    set +e; $D/t > $D/t.log; local r=$?; set -e
    if [ $r = 1 ]; then echo "  ok   $name: $(grep -c '^  FAIL' $D/t.log) checks fail"
    else echo "  FAIL $name did not bite (rc $r)"; cat $D/t.log; bad=1; fi
}
reverse cpml_off_by_one 's/if (s <= g.nxPML_1 + 1) return/if (s <= g.nxPML_1) return/'
reverse no_qsca2_rule   's/if (g.n2 > 0) {/if (false) {/'
reverse search_minus_first 's/for (int sgn = +1; sgn >= -1 \&\& chosen < 0; sgn -= 2)/for (int sgn = -1; sgn <= +1 \&\& chosen < 0; sgn += 2)/'
[ $bad = 0 ] || { echo "mg checks FAILED"; exit 1; }
echo "mg checks passed"
