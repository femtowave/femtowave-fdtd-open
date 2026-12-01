#!/usr/bin/env bash
# CI (no GPU): host model of the open-space DFT monitor arithmetic (item B4): running vs chunked (fp64 DGEMM and fp32
# SGEMM models) vs a direct long-double DFT, partial last chunk, 1e5-step phase-recursion drift, E/H half-step phase.
# The formulas are re-typed from src/scene_openspace.cu with file:line references; see tests/host/dft_openspace_math.cpp.
set -eu
cd "$(dirname "$0")/../.."
B=$(mktemp -d "${TMPDIR:-/tmp}/dftchk.XXXXXX"); trap 'rm -rf "$B"' EXIT
g++ -O2 -std=c++17 -Wall -Wextra -Werror -o "$B/dft_openspace_math" tests/host/dft_openspace_math.cpp
"$B/dft_openspace_math"
python3 tools/ntff_batch_preflight.py
.github/ci/ntff_compare_checks.sh
python3 tests/host/incident_conditioning_test.py
