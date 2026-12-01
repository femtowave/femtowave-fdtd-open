#!/usr/bin/env bash
# CI (no GPU): registered example diagnostics, Example 9 silicon energy share, and CSV output checks.
set -eu
cd "$(dirname "$0")/../.."
python3 tests/host/test_ex01_plot.py
python3 tests/host/test_case_d_decay.py
python3 tests/host/test_case_d_index_contract.py
python3 tests/host/test_thin_film_runner.py
python3 tests/host/test_thin_film_plot.py
python3 tests/host/test_preflight.py
python3 tests/host/test_ex13_check.py
B=ci_bin/example
mkdir -p "$B"
"${CXX:-g++}" -O2 -std=c++17 -I src tests/host/test_phase_shifter_energy.cc -o "$B/phase_shifter_energy"
"$B/phase_shifter_energy"
python3 -u tests/host/test_registered_csv.py --plotting-only
bash .github/ci/issue_312_checks.sh fixtures
echo "[OK] example checks passed"
