#!/usr/bin/env bash
# Host checks of the stop rules (docs/autostop.md): the energy gate's registered checks (section 5) and the automatic
# shutoff (section 8): its decision in C++ (tests/unit/auto_shutoff_test.cc, plus the reverse build that removes the
# t_clear guard and must fail) and its registered 1-D model checks (tools/autostop_model.py shutoff_selftest).
set -euo pipefail
cd "$(dirname "$0")/../.."
python3 tools/autostop_model.py selftest
echo "== automatic shutoff: decision unit test (tests/unit/auto_shutoff_test.cc)"
mkdir -p ci_bin
CXX="g++ -O2 -std=c++17 -Wall -I src"
$CXX tests/unit/auto_shutoff_test.cc -o ci_bin/auto_shutoff_test
ci_bin/auto_shutoff_test
echo "== automatic shutoff: reverse build (t_clear guard removed) must fail"
$CXX -DFDTD_SHUTOFF_BUG=1 tests/unit/auto_shutoff_test.cc -o ci_bin/auto_shutoff_bug
set +e; ci_bin/auto_shutoff_bug > ci_bin/auto_shutoff_bug.log 2>&1; r=$?; set -e
[ $r = 1 ] || { echo "reverse build did not bite (rc $r)"; cat ci_bin/auto_shutoff_bug.log; exit 1; }
echo "  ok   $(grep -c '\[FAIL\]' ci_bin/auto_shutoff_bug.log) checks fail without the guard"
echo "== automatic shutoff: registered 1-D model checks (docs/autostop.md section 8)"
python3 tools/autostop_model.py shutoff_selftest
echo "autostop checks passed"
