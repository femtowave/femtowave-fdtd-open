#!/usr/bin/env bash
# CI (no GPU): the waveguide eigenmode solver (src/mode_solver.hpp, feature F1, docs/mode_solver.md), host only.
#   1. unit test tests/unit/mode_solver_test.cc: 1-D slab modes against an independent shooting recurrence on the same
#      samples (exact to round-off) and against the continuous slab dispersion relation (order, error at 2.5 nm, mode
#      count); orthogonality (1-D, and the discrete power orthogonality of 2-D modes); the 2-D solver on a slab against
#      the 1-D solver; convergence of a strip mode on 40 / 20 / 10 nm grids; eigen-residuals; the discrete dispersion
#      helpers; the Hessenberg QR and the banded assembly. Tolerances fixed before the first run (docs/mode_solver.md).
#   2. reverse tests: the same test built against a copy of the header with one deliberate error must exit 1 each.
set -eu
cd "$(dirname "$0")/../.."
python3 tests/host/test_wg_gate.py
B=ci_bin/wg; mkdir -p $B
CXX="g++ -O2 -std=c++17 -ffp-contract=off -Wall -Wextra"
echo "== unit test (tests/unit/mode_solver_test.cc)"
$CXX -I src tests/unit/mode_solver_test.cc -o $B/mode_solver_test
$B/mode_solver_test > $B/mode_solver_test.log || { cat $B/mode_solver_test.log; exit 1; }
grep -E '^  (ok|FAIL)' $B/mode_solver_test.log | sed 's/^  ok   /  ok   /'
tail -1 $B/mode_solver_test.log
echo "== reverse tests: each deliberate error must make the unit test exit 1"
bad=0
reverse() {   # reverse NAME DESCRIPTION SED-EXPRESSION
    local name=$1 what=$2 expr=$3; local D=$B/rev_$name; rm -rf $D; mkdir -p $D
    sed -e "$expr" src/mode_solver.hpp > $D/mode_solver.hpp
    cmp -s $D/mode_solver.hpp src/mode_solver.hpp && { echo "  FAIL $name: the sed expression changed nothing"; bad=1; return; }
    $CXX -I $D tests/unit/mode_solver_test.cc -o $D/t
    set +e; $D/t > $D/t.log 2>&1; local r=$?; set -e
    if [ $r = 1 ]; then echo "  ok   $name ($what): $(grep -c '^  FAIL' $D/t.log) gates fail"
    else echo "  FAIL $name ($what) did not bite (rc $r)"; bad=1; fi
}
reverse p_epsz  "eps_z replaced by eps_x in P (2-D)"      's|const double epsz = g.ez\[k\];   // p-epsz|const double epsz = g.ex[k];   // p-epsz|'
reverse tm_epsz "eps_z replaced by eps_x in the 1-D TM operator" 's|c\[i\] = 1.0 / s.node\[i\];   // tm-epsz|c[i] = 1.0 / s.half[i];   // tm-epsz|'
reverse q_epsy  "eps_y replaced by eps_x in Q (2-D)"      's|const double epsy = g.ey\[k\];   // q-epsy|const double epsy = g.ex[k];   // q-epsy|'
echo "== tests/host/test_ex13_s1.py (example 13 S1 judge: slab reference, PASS/FAIL/VOID cases)"
python3 tests/host/test_ex13_s1.py || bad=$((bad + 1))
[ $bad = 0 ] || { echo "wg checks FAILED"; exit 1; }
echo "wg checks passed"
