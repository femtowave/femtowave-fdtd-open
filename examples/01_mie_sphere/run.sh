#!/usr/bin/env bash
# Example 1 (Mie scattering from a sphere), tutorial entry point: runs the checked script in
# examples/registered/01_mie_sphere with the same arguments and environment, and returns its exit code.
# Results go to examples/01_mie_sphere/out/ (next to this tutorial page) unless OUT is already set.
# FW, PYTHON and SHOW are passed through unchanged; see the header of the registered run.sh.
TUT=$(cd "$(dirname "$0")" && pwd) || exit 2
export OUT="${OUT:-$TUT/out}"
exec "$TUT/../registered/01_mie_sphere/run.sh" "$@"
