#!/usr/bin/env bash
# Chosen geometry; quick=5 nm, validate=1.25 nm uniform cells.
# CV gates and known limitations: STEP3_PROTOCOL.md and STEP4_PROTOCOL.md.
# Caller checks nvidia-smi and holds /tmp/femtowave_gpu.lock.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../.." && pwd)
MODE=${1:-quick}
case "$MODE" in
  quick) dx=5;;
  validate|finest) dx=1.25;;
  stage1|stage2|all) exec bash "$HERE/baseline_run.sh" "$MODE";;
  *) echo 'Use quick or validate for the chosen design, or stage1/stage2/all for the baseline'; exit 2;;
esac
export FW=${FW:-$ROOT/bin/femtowave}
export OUT=${OUT:-$ROOT/out/ex05/$MODE}
export JOB_ID=${JOB_ID:-local_$MODE}
bash "$HERE/step3_point.sh" "$dx" 10 60 CV
