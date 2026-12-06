#!/usr/bin/env bash
# Example 3 (silicon strip waveguide), tutorial entry point: runs the checked script in
# examples/registered/13_si_waveguide with the same arguments and environment, and returns its exit code.
# Results go to examples/03_si_waveguide/out/ (next to this tutorial page) unless OUT is already set.
# FW, FW64, PYTHON and WAVEGUIDE_SLAB_CHECK are passed through unchanged; see the header of the registered run.sh.
TUT=$(cd "$(dirname "$0")" && pwd) || exit 2
export OUT="${OUT:-$TUT/out}"
exec bash "$TUT/../registered/13_si_waveguide/run.sh" "$@"
