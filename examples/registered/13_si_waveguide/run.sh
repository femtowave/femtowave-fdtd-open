#!/usr/bin/env bash
# Example 13 -- silicon strip waveguide (--scene waveguide). See README.md. Exit 0 all checks pass, 1 a check failed, 2 a run
# failed or could not be judged.
# S1 tolerance fixed 2026-11-19 12:51Z (UTC) before any S1 run
#     run.sh              quick setting: one fp32 run, width 0.50 um, judged by tools/wg_gate.py --profile gpu32 (W1-W5)
#     run.sh validate     the five registered runs and checks (W1-W5, E1, E2, h_sign reverse test); WAVEGUIDE_SLAB_CHECK=1 adds the analytic slab check
set -u

MODE=${1:-quick}
case "$MODE" in
    quick|validate) ;;
    *) echo "VOID: unknown mode '$MODE' (use: run.sh | run.sh validate)" >&2; exit 2 ;;
esac
SLAB_CHECK="${WAVEGUIDE_SLAB_CHECK-${EX13_S1:-0}}"
if [[ "$MODE" == quick && "$SLAB_CHECK" == 1 ]]; then
    echo "VOID: WAVEGUIDE_SLAB_CHECK=1 needs 'run.sh validate'" >&2; exit 2
fi

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd) || exit 2
ROOT=$(cd -- "$HERE/../../.." && pwd) || exit 2
FW=${FW:-$ROOT/bin/femtowave}
FW64=${FW64:-$ROOT/bin/femtowave_fp64}
OUT=${OUT:-$HERE/out}
PYTHON=${PYTHON:-python3}
GATE="$ROOT/tools/wg_gate.py"

command -v "$PYTHON" >/dev/null 2>&1 || {
    echo "VOID: Python interpreter unavailable: $PYTHON" >&2
    exit 2
}
binaries=("$FW"); [[ "$MODE" == validate ]] && binaries+=("$FW64")
for binary in "${binaries[@]}"; do
    [[ -x "$binary" ]] || {
        echo "VOID: executable unavailable: $binary" >&2
        exit 2
    }
done
[[ -f "$GATE" ]] || {
    echo "VOID: gate script unavailable: $GATE" >&2
    exit 2
}

# A fresh directory prevents a failed run from reusing stale output.
mkdir -p -- "$OUT" || exit 2
RUN=$(mktemp -d "$OUT/run.XXXXXXXX") || exit 2
echo "Results: $RUN (mode: $MODE)"

status=0
record_status() {
    case "$1" in
        0) ;;
        1) [[ "$status" -eq 0 ]] && status=1 ;;
        *) status=2 ;;
    esac
    return 0
}

common=(
    --scene waveguide
    --dx-um 0.02 --lambda-um 1.55
    --wg-height-um 0.22 --n-core 3.48 --n-clad 1.444
    --nx 120 --ny 100 --nz 230
    --pml 12 --pml-smax 2.2 --courant 0.5
    --steps 10000 --bandwidth 0.05
    --src-k 50 --mon-k 30,80,180
)

simulate() {
    local binary=$1 width=$2 target=$3 bug=$4
    local rc
    echo "Running: $binary, width=$width um, bug=${bug:-none}"
    (
        # Normal cases must not inherit a deliberate error from the caller.
        unset FDTD_WG_BUG
        if [[ -n "$bug" ]]; then
            export FDTD_WG_BUG="$bug"
        fi
        "$binary" "${common[@]}" --wg-width-um "$width" --out "$target"
    ) >"$target.log" 2>&1
    rc=$?
    if [[ "$rc" -ne 0 || ! -s "$target" ]]; then
        echo "VOID: simulation failed or produced no data: $target (exit $rc)" >&2
        echo "Log: $target.log" >&2
        return 2
    fi
    return 0
}

if [[ "$MODE" == quick ]]; then
    f32="$RUN/w0.50_fp32.dat"
    simulate "$FW" 0.50 "$f32" ""
    rc=$?
    record_status "$rc"
    if [[ "$rc" -eq 0 ]]; then
        "$PYTHON" "$GATE" "$f32" --profile gpu32     # W1-W5 at the registered fp32 tolerances
        record_status "$?"
    fi
    echo "Example exit status: $status (0=PASS, 1=FAIL, 2=VOID)"
    exit "$status"
fi

# validate: the five registered runs and checks, unchanged.
for width in 0.50 0.40; do
    f32="$RUN/w${width}_fp32.dat"
    f64="$RUN/w${width}_fp64.dat"

    simulate "$FW" "$width" "$f32" ""
    rc32=$?
    record_status "$rc32"
    simulate "$FW64" "$width" "$f64" ""
    rc64=$?
    record_status "$rc64"

    if [[ "$rc32" -eq 0 && "$rc64" -eq 0 ]]; then
        "$PYTHON" "$HERE/judge.py" check "$f32" "$f64" --gate "$GATE"
        record_status "$?"

        "$PYTHON" "$HERE/plot.py" "$f32" "$f64" \
            --out "$RUN/w${width}.png" ||
            echo "Optional plotting failed for width=$width; see diagnostics." >&2
    else
        echo "VOID: cannot compare both precisions for width=$width" >&2
    fi
done

reverse="$RUN/w0.50_h_sign_fp64.dat"
simulate "$FW64" 0.50 "$reverse" h_sign
rc=$?
record_status "$rc"
if [[ "$rc" -eq 0 ]]; then
    "$PYTHON" "$HERE/judge.py" reverse "$reverse" \
        --gate "$GATE" --expect-fail W1
    record_status "$?"
fi

if [[ "$SLAB_CHECK" == 1 ]]; then
    slab="$RUN/w8.0_s1_fp64.dat"
    (
        # Preserve total lateral cladding:
        # nx_s1 = nx_base + (width_s1 - width_base) / dx
        #       = 120 + (8.0 - 0.50) / 0.02 = 495.
        # Replace the existing option; do not rely on duplicate-option semantics.
        for ((i=0; i<${#common[@]}; i++)); do
            if [[ "${common[$i]}" == --nx ]]; then
                common[$((i + 1))]=495
                break
            fi
        done
        simulate "$FW64" 8.0 "$slab" ""
    )
    rc=$?
    record_status "$rc"
    if [[ "$rc" -eq 0 ]]; then
        "$PYTHON" "$HERE/judge.py" s1 "$slab" --gate "$GATE"
        record_status "$?"
    fi
fi

echo "Example exit status: $status (0=PASS, 1=FAIL, 2=VOID)"
exit "$status"
