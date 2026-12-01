#!/usr/bin/env bash
# Reproduce the Example 7 prerequisite and c3 preservation checks.
set -euo pipefail
cd "$(dirname "$0")/../.."

if [[ $# != 2 ]]; then
    echo "Usage: bash tests/host/check_issue_318.sh PYTHON_WITHOUT_SCIPY PYTHON_WITH_SCIPY" >&2
    exit 2
fi

baseline=0963cd2d690454ec9395ce8363d0de370a7283fe
readme=examples/07_structure_file/README.md
guide=$(git show HEAD:docs/install.md)
current=$(git show "HEAD:$readme")
preflight=$(grep -F 'python3 -c "import scipy; print(scipy.__version__)" || echo ' <<< "$guide")
warning='SciPy unavailable. Example 4, Example 7 case c (including the default abc run), and the host analytic checks need SciPy.'

fail() {
    printf '[FAIL] %s\n' "$*" >&2
    exit 1
}

python3() {
    "$PYTHON_EXE" "$@"
}
export -f python3

grep -Fq 'For optional plots, run' <<< "$guide" ||
    fail 'the install guide must keep plots optional'
grep -Fq 'Install SciPy before running case `c` or the default combined run (`abc`)' <<< "$current" ||
    fail 'the example must document both invocations'

printf 'Documented preflight (environment without SciPy):\n%s\n' "$preflight"
"$1" -I -c 'import importlib.util, sys; sys.exit(importlib.util.find_spec("scipy") is not None)' ||
    fail 'the first interpreter must have no SciPy'
# Show the guide's message without the interpreter traceback and its local paths.
missing=$(PYTHON_EXE="$1" bash -c "$preflight" 2>/dev/null)
printf '%s\n' "$missing"
[[ "$missing" == "$warning" ]] || fail 'unexpected missing-SciPy message'
echo '[OK] SciPy prerequisite for case c and the default abc run; plotting remains optional'

printf 'c3 preservation against %s\n' "$baseline"
for path in examples/07_structure_file/run.sh \
            examples/07_structure_file/structures/s2_core_shell.json \
            tools/mie.py tools/mie_coated.py; do
    previous_blob=$(git rev-parse --verify "$baseline:$path")
    current_blob=$(git rev-parse --verify "HEAD:$path")
    [[ "$previous_blob" == "$current_blob" ]] || fail "changed baseline file $path"
    printf 'Identical blob: %s\n' "$path"
done
previous=$(git show "$baseline:$readme")
c3_record() {
    sed -n '/^| c3 |/p; /^c3 at 1 nm \/ 50 wavelengths/,/^$/p'
}
expected=$(c3_record <<< "$previous")
actual=$(c3_record <<< "$current")
[[ "$actual" == "$expected" && "$actual" == *'**fail** (10.2 % / 21.1 %)'* ]] ||
    fail 'the registered c3 thresholds or recorded failure changed'
sed -n '/^| c3 |/p' <<< "$actual"
echo '[OK] c3 thresholds, recorded failure, and comparison inputs preserved'

printf 'Documented preflight (environment with SciPy):\n%s\n' "$preflight"
version=$(PYTHON_EXE="$2" bash -c "$preflight" 2>/dev/null)
printf '%s\n' "$version"
[[ "$version" =~ ^[0-9]+\.[0-9]+ ]] || fail 'the SciPy preflight did not print a version'
echo '[OK] SciPy import printed its version'
echo 'python3 tools/mie_coated.py selftest'
PYTHON_EXE="$2" python3 tools/mie_coated.py selftest
