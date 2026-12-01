#!/usr/bin/env bash
# Run the acceptance suite against a source file.
#
# Why this wrapper exists: verify.sh and verify_pbc.sh take the reference directory as an
# argument and fall back to bare names (`golden_ref`, `fast_ref`) if it is omitted. Those
# defaults are a trap — in this project's history a stale reference directory was picked
# up that way and the mistake stayed hidden for weeks. **Always pass --ref explicitly.**
# This script does that and nothing else; the tools themselves are unmodified.
#
# usage:
#   tools/run_acceptance.sh fast   src/scene_openspace.cu
#   tools/run_acceptance.sh full   src/scene_openspace.cu
#   tools/run_acceptance.sh pbc    src/scene_pbc.cu   <baseline.cu>
set -euo pipefail
cd "$(dirname "$0")/.."
MODE=${1:-}; SRC=${2:-}

# verify.sh CREATES a missing reference directory from the run and exits 0 ("not a verification"); through this
# wrapper that would turn a deleted reference into a green run. The references are part of the repository, so a
# missing one here is an error; to record new references call tools/verify.sh directly (see tests/README.md).
need_ref() { ls "$1"/*.dat > /dev/null 2>&1 || { echo "reference directory $1 is missing or has no .dat files -- not a verification (record references with tools/verify.sh directly)" >&2; exit 2; }; }
case "$MODE" in
  fast|full) need_ref "tests/$([ "$MODE" = fast ] && echo fast_openspace || echo golden_openspace)" ;;
esac

case "$MODE" in
  fast) exec tools/verify.sh     "$SRC" --ref tests/fast_openspace   --label fast ;;
  full) exec tools/verify.sh     "$SRC" --full --ref tests/golden_openspace --label full ;;
  accuracy) shift 2; exec tools/verify_accuracy.sh "$SRC" --label accuracy "$@" ;;   # v1.1; add --long for the 150k-step case
  pbc)
    BASE=${3:-}
    [ -n "$BASE" ] || { echo "pbc mode needs a baseline source: tools/run_acceptance.sh pbc <src> <baseline>" >&2; exit 2; }
    exec tools/verify_pbc.sh "$SRC" --baseline "$BASE" --ref tests/golden_pbc --label pbc ;;
  pbc-plrc)   # merge M3: the v1 / M1 reference (PLRC dispersion) is still reproducible with --disp plrc
    exec tools/verify_pbc.sh "$SRC" --ref tests/golden_pbc_plrc --label pbcplrc \
      --case "--dx-nm 20 --dy-nm 20 --dz-nm 20 --pml-thickness 24 --src-from-pml 4 --src-to-mon 20 --mon-to-obj 56 --nfreq 500 --nmax 500 --disp plrc" ;;
  pbc-tmm)    # merge M1/M2: periodic scene vs analytic TMM, fp32 and fp64 (needs tools/build_v1.sh first; <source.cu> is ignored)
    exec tools/verify_pbc_tmm.sh ;;
  *)
    cat >&2 <<USAGE
usage: tools/run_acceptance.sh {fast|full|pbc|pbc-plrc|pbc-tmm|accuracy} <source.cu> [baseline.cu]

  fast  open-space, four short cases, bit-identical
  full  open-space, four golden cases (~20 min), bit-identical + speed
  pbc   periodic, bit-identical + interleaved speed gate against a baseline build
  accuracy  chunked (DGEMM/SGEMM) vs running DFT, absolute gate max|C-B| <= 1e-6 (~5 min; --long adds 150k steps)
  pbc-plrc  periodic, --disp plrc against tests/golden_pbc_plrc (the v1 PLRC reference), bit-identical
  pbc-tmm   periodic slab vs analytic TMM, fp32 + fp64 <= 2e-3, 80 nm reverse test (built binaries)

exit codes come from the underlying tool:
  0 pass   1 outputs differ   2 speed gate failed   3 a run did not complete honestly
  accuracy: 0 pass  1 red  2 void  5 a tooth is broken
USAGE
    exit 2 ;;
esac
