#!/usr/bin/env bash
# verify_pbc.sh -- acceptance tool for the PBC solver
#
#   verify_pbc.sh <candidate.cu> [--baseline <src.cu>] [--ref DIR] [--label NAME]
#                                [--rounds N] [--record] [--case "FLAGS"] [--min-run-ms MS]
#
# ############ What it guarantees ############
#   1. Numerics: the candidate's two output files (spectra / monitors) are bit-identical to the
#      reference directory -- the only sound safeguard for a mechanical refactor (doc 07 gate 1).
#   2. Speed: candidate and baseline are run interleaved within the same invocation and compared
#      by their minimum wall time; the candidate must not be more than 3.5% slower than the baseline.
#   3. Fairness: every run must have rc=0, print `Step N / N`, and save BOTH output files
#      -- skipping one file saves a few hundred ms, the same order as the 3.5% threshold.
#
# ############ Why interleaved, not separate runs ############
#   The same binary drifts 6.37% between jobs (GPU clock 210 MHz cold -> 1905 MHz warm),
#   but only 1.76% over 5 back-to-back runs within one job.
#   => Runs must be interleaved within one invocation (A,B,A,B,...); resolution floor = 2 x 1.76% ~= 3.5%.
#
# ############ Exit codes (same spirit as verify.sh) ############
#   0  all passed          1  not bit-identical       2  speed regression >3.5%
#   3  fairness violated   4  GPU busy (speed untrustworthy)   6  no valid verdict (incl. CANNOT JUDGE)
set -u
CUDA=${CUDA:-/usr/local/cuda-12.6}
HERE="$(cd "$(dirname "$0")" && pwd)"   # tools/ (datcheck.py)
# Default flags include -DFDTD_USE_FLOAT and -I src.
#   -DFDTD_USE_FLOAT: this tool verifies the fp32 PBC build (the production precision).
#   If a build fails the script exits 6 ("no valid verdict") -- that means the tool never ran,
#   not that nothing changed. NVCCFLAGS from the environment overrides these defaults.
#   -I src is not strictly needed (quoted includes resolve relative to the including file),
#   but it lets the command work from any working directory.
ARCH=${ARCH:--arch=sm_86}   # same variable and default as tools/build_v1.sh
NVCCFLAGS=${NVCCFLAGS:--O3 $ARCH --use_fast_math -std=c++17 -DFDTD_USE_FLOAT -I src}

# Production-scale case. Always give ALL layout flags -- omit one and the grid changes, making the comparison meaningless.
CASE_DEFAULT="--dx-nm 20 --dy-nm 20 --dz-nm 20 --pml-thickness 24 --src-from-pml 4 --src-to-mon 20 --mon-to-obj 56 --nfreq 500 --nmax 500"

# Default rounds = 9, chosen by measurement: the same binary was run 30 times, then |d_min| of a
#   degenerate (A == B) comparison was computed by interleaved resampling (take 2R consecutive runs,
#   assign A/B alternately, slide over all start points -- this keeps time correlation; independent
#   sampling would underestimate it):
#       R=3 -> 95th percentile 2.53%   R=5 -> 1.46%   R=9 -> 0.63%   R=13 -> 0.13%
#   Pre-registered rule: the smallest R with 95th percentile < 1.0% => 9.
#   => The 3.5% threshold is 5.5x this 0.63% noise floor.
SRC=""; BASE=""; REF="golden_pbc"; LABEL=""; ROUNDS=9; RECORD=0; CASE="$CASE_DEFAULT"; CAND_ENV=""
# --min-run-ms: the shortest baseline run (minimum wall time, ms) for which the speed gate gives a verdict.
# Default and floor 2000 (smaller values are refused), below which the 3.5% resolution is known not to hold. A larger value
# is a stricter, pre-registered requirement on the run length (docs/speed_measurement.md: at least 10x the 7614 ms
# default-case run => 76140); a shorter run is then "no valid verdict", never a pass.
MINRUN=2000
while [ $# -gt 0 ]; do
  case "$1" in
    --baseline) BASE="$2"; shift 2 ;;
    --ref)      REF="$2";  shift 2 ;;
    --label)    LABEL="$2"; shift 2 ;;
    --rounds)   ROUNDS="$2"; shift 2 ;;
    --record)   RECORD=1; shift ;;
    --case)     CASE="$2"; shift 2 ;;
    --min-run-ms) MINRUN="$2"; shift 2 ;;
    # --cand-env: environment variables applied to the CANDIDATE side only. Used to check that the
    # speed gate has teeth -- e.g. CUDA_LAUNCH_BLOCKING=1 is clearly slower but does not change
    # the numbers, so the speed gate must turn red.
    --cand-env) CAND_ENV="$2"; shift 2 ;;
    *)          SRC="$1"; shift ;;
  esac
done
[ -n "$SRC" ] || { echo "Usage: verify_pbc.sh <candidate.cu> [--baseline src.cu] [--ref DIR] [--rounds N] [--record]"; exit 6; }
[ -f "$SRC" ] || { echo "Not found: $SRC"; exit 6; }
[[ "$MINRUN" =~ ^[0-9]+$ ]] || { echo "--min-run-ms needs a whole number of milliseconds, got '$MINRUN'"; exit 6; }
[ "$MINRUN" -ge 2000 ] || { echo "--min-run-ms cannot go below the 2000 ms floor (it may only make the gate stricter), got $MINRUN"; exit 6; }
[ -n "$LABEL" ] || LABEL=$(basename "$SRC" .cu)
WORK="vpbc_${LABEL}"

echo "=============================================================="
echo " verify_pbc.sh  cand=$SRC"
echo "                base=${BASE:-(none, numerics gate only)}  ref=$REF  rounds=$ROUNDS  min_run_ms=$MINRUN  cand_env=[${CAND_ENV}]"
echo " case: $CASE"
echo "=============================================================="

# ---- Build ------------------------------------------------------------------
mkdir -p bin "$WORK"
build() {  # build <tag> <src>  -> echoes the binary path; returns non-zero on failure
  local tag="$1" src="$2"
  local out="bin/pbc_${tag}"   # ⚠ Must not be on the previous line: under set -u all words of one local are expanded first, so ${tag} is not yet assigned
  $CUDA/bin/nvcc $NVCCFLAGS -o "$out" "$src" > "$WORK/build_${tag}.log" 2>&1 || {
    echo "  *** $tag build failed ***" >&2; grep -m4 error "$WORK/build_${tag}.log" >&2; return 1; }
  echo "$out"
}
echo "[1/4] build"
BIN_C=$(build cand "$SRC") || exit 6
echo "  cand  src md5=$(md5sum "$SRC" | cut -c1-12)  bin md5=$(md5sum "$BIN_C" | cut -c1-12)"
BIN_B=""
if [ -n "$BASE" ]; then
  [ -f "$BASE" ] || { echo "Baseline not found: $BASE"; exit 6; }
  BIN_B=$(build base "$BASE") || exit 6
  echo "  base  src md5=$(md5sum "$BASE" | cut -c1-12)  bin md5=$(md5sum "$BIN_B" | cut -c1-12)"
fi

# ---- GPU exclusive? (precondition of the speed gate, methodology 11) --------
GPU_BUSY=0
# ⚠ The pattern must NOT match bin/pbc_*, which this script starts itself; otherwise it would always report busy.
#    It only looks for processes of the other measurement harnesses (the verify.sh family).
n=$(pgrep -f 'bin/(vrf|ab|cli|flip|c32)_' 2>/dev/null | wc -l)
[ "$n" -gt 0 ] && { echo "  *** $n other measurement process(es) on the GPU -- speed numbers untrustworthy ***"; GPU_BUSY=1; }

# ---- Run once and check fairness --------------------------------------------
run_once() {  # run_once <bin> <dir> [env...] -> echo "<wall_ms> <ok>"
  local b="$1" d="$2"; shift 2
  rm -rf "$d"; mkdir -p "$d"
  local S=$(date +%s%N)
  ( cd "$d" && env "$@" "../../$b" $CASE > run.txt 2>&1 ); local RC=$?
  local T=$(( ($(date +%s%N)-S)/1000000 ))
  local NMAX=$(echo "$CASE" | grep -oP '\-\-nmax \K[0-9]+')
  local done_ok=0 sav=0
  grep -q "Step ${NMAX} / ${NMAX}" "$d/run.txt" && done_ok=1
  [ "$(grep -c 'Saved' "$d/run.txt")" -ge 2 ] && sav=1
  local ok=0; { [ "$RC" -eq 0 ] && [ "$done_ok" -eq 1 ] && [ "$sav" -eq 1 ]; } || ok=1
  echo "$T $ok"
}
spec() { find "$1" -name '*spectra*.dat' | head -1; }
mons() { find "$1" -name '*monitors*.dat' | head -1; }

# ---- [2/4] Numerics gate: bit-identical -------------------------------------
echo "[2/4] numerics gate (bit-identical)"
read T0 OK0 < <(run_once "$BIN_C" "$WORK/num" $CAND_ENV)
if [ "$OK0" -ne 0 ]; then
  echo "  *** candidate did not finish normally (rc / Step / saved files: one of them failed) ***"
  tail -3 "$WORK/num/run.txt" | sed 's/^/      /'
  exit 3
fi
CS=$(spec "$WORK/num"); CM=$(mons "$WORK/num")
if [ "$RECORD" = "1" ]; then
  # never record a missing, empty or non-finite output as the reference
  DC=$(python3 "$HERE/datcheck.py" "${CS:-(no spectra file)}" "${CM:-(no monitors file)}" 2>&1) || {
    echo "  *** candidate output is not a valid reference ***"; printf '%s\n' "$DC" | sed 's/^/      /'; exit 6; }
  mkdir -p "$REF"; cp "$CS" "$REF/spectra.dat"; cp "$CM" "$REF/monitors.dat"
  md5sum "$REF"/*.dat | tee "$REF/MD5SUMS.txt" | sed 's/^/  /'
  echo "  -> reference created. This run is not a verification."
  exit 0
fi
if [ ! -d "$REF" ]; then echo "  *** reference directory $REF does not exist (run with --record first) ***"; exit 6; fi
FAIL=0
for pair in "spectra.dat:$CS" "monitors.dat:$CM"; do
  nm="${pair%%:*}"; f="${pair##*:}"
  # Identical is not the same as valid: without this, a missing file on both sides (md5 of nothing == md5 of
  # nothing) or two empty / NaN files passed as BIT-IDENTICAL. Both files must be finite numeric tables.
  if ! DC=$(python3 "$HERE/datcheck.py" "${f:-(no candidate $nm)}" "$REF/$nm" 2>&1); then
    printf "  %-14s *** invalid output ***\n" "$nm"; printf '%s\n' "$DC" | sed 's/^/      /'; FAIL=$((FAIL+1)); continue; fi
  a=$(md5sum "$f" | cut -d' ' -f1); b=$(md5sum "$REF/$nm" | cut -d' ' -f1)
  if [ "$a" = "$b" ]; then printf "  %-14s BIT-IDENTICAL\n" "$nm"
  else printf "  %-14s *** DIFFERENT ***  %s vs %s\n" "$nm" "${a:0:12}" "${b:0:12}"; FAIL=$((FAIL+1)); fi
done

# ---- [3/4] Speed gate: interleaved -----------------------------------------
SLOW=0; SPEED_VOID=0; SPEED_CJ=0; SPEED_TXT="(no baseline, not measured)"
if [ -n "$BIN_B" ]; then
  echo "[3/4] speed gate ($ROUNDS interleaved rounds, resolution floor 3.5%)"
  : > "$WORK/times.txt"
  bad=0
  for r in $(seq 1 "$ROUNDS"); do
    for who in cand base; do
      if [ "$who" = cand ]; then b="$BIN_C"; ENVV="$CAND_ENV"; else b="$BIN_B"; ENVV=""; fi
      read T OK < <(run_once "$b" "$WORK/${who}_$r" $ENVV)
      printf "    r%d %-4s wall=%6d ms  %s\n" "$r" "$who" "$T" "$([ "$OK" -eq 0 ] && echo "" || echo '*** fairness violated ***')"
      [ "$OK" -ne 0 ] && bad=1
      echo "$who $T" >> "$WORK/times.txt"
    done
  done
  if [ "$bad" -ne 0 ]; then echo "  *** some runs violated fairness -- no speed verdict ***"; exit 3; fi
  # Per-run scratch directory: fixed /tmp names were shared between users on the GPU machine, and a failed write there
  # left another user's stale numbers to be read back as this run's verdict (#65).
  SPD=$(mktemp -d "${TMPDIR:-/tmp}/vpbc.XXXXXX") || SPD=""
  [ -n "$SPD" ] && trap 'rm -rf -- "$SPD"' EXIT
  SPEED_TXT=$(python3 - "$WORK/times.txt" "${SPD:-/nonexistent}" <<'PY'
import sys, statistics, collections
by=collections.defaultdict(list)
for l in open(sys.argv[1]):
    k,t=l.split(); by[k].append(float(t))
# ---- Estimator: the MINIMUM wall time, not the median ----
# Interference is one-sided: host-side contention can only make a run slower, never faster.
# Measured (same binary, two sets of 10 runs):
#     minimum 7614 / 7623 -> 0.12% apart
#     median  7767 / 7670 -> 1.3% apart
# The slow runs had the same GPU clock as the fast ones (1887-1891 MHz) and warm-up did not remove them,
# so they are host-side interference, not GPU state => the minimum estimates how fast the binary can run.
c=min(by["cand"]); b=min(by["base"])
cm=statistics.median(by["cand"]); bm=statistics.median(by["base"])
d=(c-b)/b*100
dm=(cm-bm)/bm*100
print("cand %.0f ms  base %.0f ms  => %+.2f%%   [minimum estimate, used for verdict]"%(c,b,d))
print("      (for reference: median estimate cand %.0f / base %.0f => %+.2f%%; "
      "cand spread %.3f, base spread %.3f)"
      %(cm,bm,dm,max(by["cand"])/min(by["cand"]),max(by["base"])/min(by["base"])))
# The criterion must be well-posed under the tested conditions (doc 07 methodology 1):
# the 3.5% resolution was measured on runs of several seconds (8 s runs, 1.76% noise).
# If a single run takes only 1-2 s, jitter dominates and 3.5% is meaningless => no verdict (VOID).
# b here is the minimum, not the median.
open(sys.argv[2]+"/delta","w").write("%.4f"%d)
open(sys.argv[2]+"/base","w").write("%.1f"%b)
PY
) || SPEED_CJ=1
  echo "  $SPEED_TXT"
  D=$(cat "${SPD:-/nonexistent}/delta" 2>/dev/null); BMED=$(cat "${SPD:-/nonexistent}/base" 2>/dev/null)
  NUM='^-?[0-9]+(\.[0-9]+)?$'
  [[ "$D" =~ $NUM ]] && [[ "$BMED" =~ $NUM ]] || SPEED_CJ=1
  if [ "$SPEED_CJ" -ne 0 ]; then
    echo "  *** the speed numbers could not be written or read back (work directory: ${SPD:-none}) -- CANNOT JUDGE ***"
  elif [ "$(awk -v b="$BMED" -v m="$MINRUN" 'BEGIN{print (b<m)?1:0}')" = "1" ]; then
    echo "  *** a baseline run takes only ${BMED} ms, below the required ${MINRUN} ms (--min-run-ms)"
    echo "      => speed gate has no valid verdict ***"
    SPEED_VOID=1
  fi
  [ "$SPEED_CJ" -ne 0 ] || SLOW=$(awk -v d="$D" 'BEGIN{print (d>3.5)?1:0}')
fi

# ---- [4/4] Verdict ----------------------------------------------------------
echo "[4/4] verdict"
echo "--------------------------------------------------------------"
if [ "$FAIL" -ne 0 ]; then echo " RESULT: FAIL  ($FAIL output file(s) differ from the reference)"; exit 1; fi
if [ "$GPU_BUSY" = 1 ]; then echo " RESULT: bit-identical, but speed could not be measured (GPU busy) -- not a pass"; exit 4; fi
if [ "$SPEED_CJ" -ne 0 ]; then echo " RESULT: bit-identical, but CANNOT JUDGE speed (speed numbers not written or read back) -- not a pass"; exit 6; fi
if [ "${SPEED_VOID:-0}" -ne 0 ]; then echo " RESULT: bit-identical, but the speed gate has no valid verdict (runs too short) -- not a pass"; exit 6; fi
if [ "$SLOW" -ne 0 ]; then echo " RESULT: FAIL  (bit-identical, but >3.5% slower than baseline: $SPEED_TXT)"; exit 2; fi
echo " RESULT: PASS  (both output files bit-identical; speed $SPEED_TXT)"; exit 0
