#!/usr/bin/env bash
# One-time verification for #316: checks the capability-catalog link edits against the release baseline
# hard-coded in tools/audit_capabilities.py. Not a CI gate: it requires the catalog to equal that baseline.
# The audited and baseline commits must be present locally.
set -eu
cd "$(dirname "$0")/.."
exec "${PYTHON:-python3}" tools/audit_capabilities.py "$@"
