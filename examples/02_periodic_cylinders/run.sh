#!/usr/bin/env bash
# Example 2 (periodic doped-Si cylinders vs RCWA), tutorial entry point: runs the checked script in
# examples/registered/14_doped_si_cylinders with the same arguments and environment, and returns its exit code.
# Results go to examples/02_periodic_cylinders/out/ (next to this tutorial page) unless OUT is already set.
# FW and REGEN are passed through unchanged; see the header of the registered run.sh.
TUT=$(cd "$(dirname "$0")" && pwd) || exit 2
export OUT="${OUT:-$TUT/out}"
exec "$TUT/../registered/14_doped_si_cylinders/run.sh" "$@"
