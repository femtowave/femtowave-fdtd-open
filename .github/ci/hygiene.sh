#!/usr/bin/env bash
# CI: no personal data, one project name, every shell script parses, every Python file compiles.
set -eu
cd "$(dirname "$0")/../.."
bad=0
# The project's contact address femtowave250@gmail.com is allowed (maintainer's instruction, 2026-11-22); any other address is not.
if grep -rInE 'hotmail|gmail\.com|outlook\.com|yahoo\.|/home/[a-z]+/|C:\\Users\\' --exclude-dir=.git --exclude=hygiene.sh . | grep -v 'femtowave250@gmail\.com' | grep . ; then echo "personal data or a local path in the tree"; bad=1; fi
if grep -rIn 'fdtd-gpu' --exclude-dir=.git --exclude=hygiene.sh . ; then echo "old project name"; bad=1; fi
for f in $(git ls-files '*.sh' 2>/dev/null || find . -name '*.sh'); do bash -n "$f" || { echo "syntax: $f"; bad=1; }; done
# scripts that CI, jobs or users run directly must be executable (job 435: two new CI scripts lost the bit in a patch)
for f in .github/ci/*.sh tools/*.sh examples/*/run.sh; do [ "$f" = tools/gatelib.sh ] && continue; [ -x "$f" ] || { echo "not executable: $f"; bad=1; }; done
python3 -m py_compile $(git ls-files '*.py' 2>/dev/null || find . -name '*.py') || bad=1
[ $bad = 0 ] && echo "hygiene passed"; exit $bad
