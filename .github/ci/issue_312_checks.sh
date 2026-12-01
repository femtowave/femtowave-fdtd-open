#!/usr/bin/env bash
# Host evidence for the Example 9 and 11 documentation and launcher contracts.
set -euo pipefail
cd "$(dirname "$0")/../.."

thermal=examples/registered/09_thermo_optic_phase_shifter
bend=examples/registered/11_waveguide_bend

fail() {
    printf '[FAIL] %s\n' "$*" >&2
    exit 1
}

if [[ ${1:-} == docs && $# == 2 ]]; then
    python3 - "$2" "$thermal" "$bend" <<'PY'
import subprocess
import sys
from pathlib import Path

baseline, thermal, bend = sys.argv[1:]


def git(*args):
    return subprocess.check_output(["git", *args])


def require(condition, message):
    if not condition:
        sys.exit(f"[FAIL] {message}")


def table(text, section):
    body = text.split(f"## {section}\n", 1)[1].split("\n## ", 1)[0]
    return [line for line in body.splitlines() if line.startswith("|")]


base_hash = git("rev-parse", f"{baseline}^{{commit}}").decode().strip()
print(f"Release baseline {base_hash}", flush=True)
inputs = ["src/mode_solver.hpp", "tests/host/test_phase_shifter_energy.cc"]
for directory, driver, label, outputs, figure, number, time, original, rounded in (
    (thermal, "phase_shifter.cc", "Example 9", ("sweep.csv",),
     "phase_shifter_example.png", 22, 3283, "24297d6bfc122d846aeb6e73bd39cebf62038592", "55 min"),
    (bend, "bend_modes.cc", "Example 11", ("bend_sweep.csv", "fields_R5.csv"),
     "bend_example.png", 20, 133, "36c53e884326d6bab9ac391fab634d6b0dddbd8e", "2 min"),
):
    inputs.extend(f"{directory}/{file}" for file in ("run.sh", "plot.py", driver, figure))
    path = f"{directory}/README.md"
    raw = Path(path).read_bytes()
    require(b"\r" not in raw and not raw.startswith(b"\xef\xbb\xbf"), f"{label} README encoding")
    current = raw.decode("utf-8")
    previous = git("show", f"{base_hash}:{path}").decode()
    for section in ("Checks, tolerances fixed before the run", "What you should see (measured)"):
        rows = table(current, section)
        require(rows and rows == table(previous, section), f"{label} table changed: {section}")
    print(f"[OK] {label} acceptance and measurement tables match the release baseline")

    for name in (*outputs, figure):
        require(f"`{name}`" in current, f"{label} missing output filename: {name}")
    require(f"`{directory}/out/`" in current
            and f'{directory}/plot.py "{directory}/out"' in current
            and f"`{figure}` directly" in current, f"{label} documented output directory")
    print(f"[OK] {label} README gives the default output directory, direct filenames and standalone command")

    historical_paths = git("ls-tree", "-r", "--name-only", original).decode().splitlines()
    historical_path = next(path for path in historical_paths if path.endswith(directory.split("/")[-1] + "/README.md"))
    historical = git("show", f"{original}:{historical_path}").decode()
    require(rounded in historical and f"took {time} s" in current
            and f"/pull/{number})" in current and "pending provenance" in current,
            f"{label} historical citation")
    print(f"[OK] {label} cites PR #{number} for {time} s, retains the rounded runtime from {original}, and marks missing provenance")

for path in inputs:
    require(Path(path).read_bytes() == git("show", f"{base_hash}:{path}"), f"changed baseline input: {path}")
print("[OK] Both launchers, plotters, drivers and published figures, the shared solver header, and the energy test match the release baseline")
PY
    exit
fi

mode=${1:-}
[[ $# == 1 && ( $mode == fixtures || $mode == bend ) ]] ||
    fail "usage: $0 docs BASELINE | fixtures | bend"

scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
export MPLCONFIGDIR="$scratch/plot-config"
export LC_ALL=C

# Hide third-party imports while still exercising the real plotting entry point.
python3() { command python3 -I -S "$@"; }

check_csvs() {
    local out=$1
    shift
    local file
    for file in "$@"; do
        [[ -s "$out/$file" && ! -e "$out/out/$file" ]] || fail "missing or misplaced $file"
    done
}

check_figure() {
    local out=$1 figure=$2
    [[ -s "$out/$figure" && ! -e "$out/out/$figure" ]] || fail "missing or misplaced $figure"
}

check_skip() {
    local out=$1 figure=$2 log=$3
    [[ ! -e "$out/$figure" && ! -e "$out/out/$figure" ]] &&
        grep -Fq '(plot skipped: needs python3, numpy and matplotlib)' "$log" ||
        fail "plot skip for $figure"
}

if [[ $mode == bend ]]; then
    export -f python3
    OUT="$scratch/bend" bash "$bend/run.sh" >"$scratch/bend.log" 2>&1 || {
        cat "$scratch/bend.log"
        fail "bend launcher exited unsuccessfully"
    }
    unset -f python3
    for gate in B1 B2 B3 B4 B5 reverse:; do
        grep -F "  ok   $gate " "$scratch/bend.log" || fail "missing passing bend gate $gate"
    done
    grep -F 'R = 3 um (reported, not gated)' "$scratch/bend.log"
    grep '^wall time ' "$scratch/bend.log"
    check_csvs "$scratch/bend" bend_sweep.csv fields_R5.csv
    check_skip "$scratch/bend" bend_example.png "$scratch/bend.log"
    printf '[OK] Example 11 CPU launcher returned 0 and wrote both CSVs directly under OUT with plotting skipped\n'
    exit
fi

# The compiler stand-in writes a fixture executable. CSV values below are synthetic.
cat >"$scratch/fixture-compiler" <<'COMPILER'
#!/usr/bin/env bash
set -eu
while [[ $1 != -o ]]; do shift; done
cat >"$2" <<'SOLVER'
#!/usr/bin/env bash
set -eu
case "${0##*/}" in
    phase_shifter)
        cat >"$1/sweep.csv" <<'CSV'
0.40,TE0,2.2,0.00019,0,0,0,4000
0.50,TE0,2.4,0.00018,0,0,0,4300
0.40,TM0,1.7,0.00010,0,0,0,7700
0.50,TM0,1.8,0.00012,0,0,0,6400
CSV
        ;;
    bend_modes)
        # R (um), n_eff, E loss (dB), E x H loss (dB), 1-eta, centroid shift (nm)
        printf '3,2.4,0.04,0.05,0.00917,24\n5,2.4,0.01,0.02,0.00230,12\n' >"$1/bend_sweep.csv"
        printf '0,0,0.1,0.2\n0,1,0.2,0.4\n1,0,0.3,0.3\n1,1,0.5,0.6\n' >"$1/fields_R5.csv"
        ;;
    *) exit 2 ;;
esac
exit "$FIXTURE_STATUS"
SOLVER
chmod +x "$2"
COMPILER
chmod +x "$scratch/fixture-compiler"

check_fixture() {
    local label=$1 directory=$2 figure=$3
    shift 3
    local expected actual out log
    export -f python3
    for expected in 0 1; do
        out="$scratch/$label-skip-$expected"
        log="$out.log"
        actual=0
        OUT="$out" CXX="$scratch/fixture-compiler" FIXTURE_STATUS="$expected" \
            bash "$directory/run.sh" >"$log" 2>&1 || actual=$?
        [[ $actual == "$expected" ]] || fail "$label fixture expected status $expected, got $actual"
        check_csvs "$out" "$@"
        check_skip "$out" "$figure" "$log"
        printf '[OK] %s launcher returned fixture status %s with CSVs directly under OUT and plotting skipped\n' "$label" "$actual"
    done
    export -n -f python3

    out="$scratch/$label-skip-0"
    command python3 "$directory/plot.py" "$out" || fail "$label standalone plot"
    check_figure "$out" "$figure"
    printf '[OK] %s standalone plot wrote %s directly under OUT\n' "$label" "$figure"

    out="$scratch/$label-plot"
    OUT="$out" CXX="$scratch/fixture-compiler" FIXTURE_STATUS=0 \
        bash "$directory/run.sh" >"$out.log" 2>&1 || { cat "$out.log"; fail "$label fixture launcher plot"; }
    check_csvs "$out" "$@"
    check_figure "$out" "$figure"
    printf '[OK] %s launcher returned 0 and wrote %s directly under OUT with plotting available\n' "$label" "$figure"
}

check_fixture 'Example 9' "$thermal" phase_shifter_example.png sweep.csv
check_fixture 'Example 11' "$bend" bend_example.png bend_sweep.csv fields_R5.csv
