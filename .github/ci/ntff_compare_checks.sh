#!/usr/bin/env bash
# Host-only gate for the NTFF comparator and its diagnostics.
set -eu
cd "$(dirname "$0")/../.."
"${PYTHON:-python3}" tests/host/ntff_compare_negative.py
