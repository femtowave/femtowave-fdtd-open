#!/usr/bin/env bash
# Host-only manual option evidence verifier; no solver or GPU execution.
set -eu
cd "$(dirname "$0")/../.."
python3 tests/host/test_manual_contract.py
echo "manual contract verifier checks passed (host only)"
