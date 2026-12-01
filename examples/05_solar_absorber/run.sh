#!/usr/bin/env bash
# Tutorial entry point for the registered chosen design.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
exec bash "$HERE/../registered/05_solar_absorber/run.sh" "${1:-quick}"
