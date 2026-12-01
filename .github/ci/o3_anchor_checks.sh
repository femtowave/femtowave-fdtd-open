#!/usr/bin/env bash
# Standalone host checks for O3 step 0. Optional arguments go to the fixture builder.
set -eu
cd "$(dirname "$0")/../.."
B=ci_bin/o3_anchor
mkdir -p "$B"
"${PYTHON:-python3}" tests/host/o3_planner_inputs.py "$B/input" "$@"
CXX=${CXX:-g++}
"$CXX" -O2 -std=c++17 -Wall -Wextra -ffp-contract=off -Isrc tests/unit/z_anchor_planner_test.cc -o "$B/planner"
"$CXX" -O2 -std=c++17 -Wall -Wextra -ffp-contract=off -Isrc tests/host/o3_legacy_film.cc -o "$B/legacy_film"
"$B/planner" "$B/input" "${O3_REPEATS:-1}" "$B/axis.bits"
"$B/legacy_film"
