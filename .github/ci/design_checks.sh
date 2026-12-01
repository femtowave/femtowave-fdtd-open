#!/usr/bin/env bash
# CI (no GPU): the --design file formats and host model (docs/inverse_design_m1.md): src/design_region.hpp against
# python/femtowave/design.py (eps map, source list and signal, the solver's DFT convention, the region file, snapping,
# refusals, reverse checks). See tests/host/test_design_files.py. Needs python3 + numpy.
set -eu
cd "$(dirname "$0")/../.."
B=ci_bin/design; mkdir -p $B
g++ -O2 -std=c++17 -Wall -Wextra -Werror -I src tests/host/design_files.cpp -o $B/design_files
echo "== tests/host/test_design_files.py (Python writer vs the C++ reader, source signal and DFT, region file)"
python3 tests/host/test_design_files.py $B/design_files > $B/design.log || { cat $B/design.log; exit 1; }
tail -1 $B/design.log
echo "== tests/host/test_flux.py (M1-c flux objective: plane wave on the lattice, exact gradient, teeth, reverse checks)"
python3 tests/host/test_flux.py > $B/flux.log || { cat $B/flux.log; exit 1; }
tail -1 $B/flux.log
echo "== tests/host/test_m1c_loop.py (M1-c: incident intensity, objective plumbing, adjoint source filter, the L-BFGS-B loop)"
python3 tests/host/test_m1c_loop.py > $B/m1c_loop.log || { cat $B/m1c_loop.log; exit 1; }
tail -1 $B/m1c_loop.log
python3 tests/host/test_case_d_start.py
bash .github/ci/example_checks.sh
echo "design checks passed"
