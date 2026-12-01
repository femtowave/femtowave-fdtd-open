#!/usr/bin/env bash
CUDA_EXTRA="${CUDA_EXTRA:-}"   # extra flags (e.g. -D...) passed through to nvcc
# Acceptance tool -- bit-identical output + no speed regression
#
#   verify.sh <src.cu> [--full] [--ref DIR] [--label NAME]
#
# Two tiers (a full golden run takes ~15 min, ~14 min of it the 150k-step drude case;
# too slow to run after every change):
#
#   fast tier (default, tens of seconds): short runs that still exercise EVERY code path.
#                        Bit-identity is a binary verdict, so a short run is valid as long as it hits the same paths.
#   full tier (--full): the real four golden cases; run before declaring a step done.
#
# Exit code 0 = all bit-identical; non-zero = differences (a failure, not "close enough")
set -u
CUDA=${CUDA:-/usr/local/cuda-12.6}
# GPU architecture: same variable and default as tools/build_v1.sh (ARCH=-arch=sm_70 for a V100).
ARCH=${ARCH:--arch=sm_86}
HERE="$(cd "$(dirname "$0")" && pwd)"   # tools/ (datcheck.py)

# Per-group timing is controlled by FDTD_TIMING (1 = on, two cudaDeviceSynchronize calls per step).
# The speed gate relies on us/step, so this tool turns it on explicitly instead of relying on the source default.
# That way the production default can be 0 (no syncs) without changing this tool.
export FDTD_TIMING=1
# The bit-identical tier always measures the DEFAULT backend; an inherited FDTD_DFT_BACKEND=chunked
# would silently change what is compared (the chunked gate is tools/verify_accuracy.sh).
unset FDTD_DFT_BACKEND FDTD_C32_T FDTD_RERUN_AT
# The golden and fast cases are fixed-length runs compared by MD5: the automatic shutoff (on by default,
# docs/autostop.md section 8) would stop a decayed case early and change its hash, so it is off here.
export FDTD_AUTO_SHUTOFF=0
SRC=""; MODE=fast; REF=""; LABEL=""
while [ $# -gt 0 ]; do
  case "$1" in
    --full)  MODE=full; shift ;;
    --ref)   REF="$2"; shift 2 ;;
    --label) LABEL="$2"; shift 2 ;;
    *)       SRC="$1"; shift ;;
  esac
done
[ -n "$SRC" ] || { echo "Usage: verify.sh <src.cu> [--full] [--ref DIR] [--label NAME]"; exit 2; }
[ -f "$SRC" ] || { echo "Not found: $SRC"; exit 2; }
[ -n "$LABEL" ] || LABEL=$(basename "$SRC" .cu)
[ -n "$REF" ]   || REF=$([ $MODE = full ] && echo "golden_ref" || echo "fast_ref")

# Fast tier: short runs covering the three material paths (drude / non-dispersive dielectric / vacuum),
#       with two different gridN values to catch stride mistakes.
#   args: nmax scene gridN nfreq radius
FAST_CASES=(
  "1000 1 100 50 20.0|drude_g100"
  "1000 3 100 50 20.0|dielectric_g100"
  "1000 4 100 50 20.0|vacuum_g100"
  "1000 1 140 50 40.0|drude_g140"
)
FULL_CASES=(
  "30000  4 140 50 40.0|vacuum_r40_g140"
  "30000  3 140 50 40.0|dielectric_r40_g140"
  "150000 1 140 50 40.0|drude_r40_g140_long"
  "30000  1 140 50 40.0|drude_r40_truncated_NEGATIVE"
)

echo "=============================================================="
echo " verify.sh   src=$SRC   mode=$MODE   ref=$REF   label=$LABEL   cuda_extra=[$CUDA_EXTRA]"
echo "=============================================================="
echo "[1/3] build"
BIN="bin/vrf_$LABEL"
mkdir -p bin
$CUDA/bin/nvcc -O3 $ARCH -lcublas $CUDA_EXTRA -o "$BIN" "$SRC" 2>&1 \
  | grep -vE "warning #(550|177)-D|^ +|^ *\^|^$|Remark:" | head -20
[ ${PIPESTATUS[0]} -ne 0 ] && { echo "  *** build failed ***"; exit 1; }
echo "  OK  src md5=$(md5sum "$SRC" | cut -c1-12)  bin md5=$(md5sum "$BIN" | cut -c1-12)"

# ---- Speed-gate precondition: no other measurement running on the GPU ------
# Jobs are started as independent processes, so two jobs can share the same GPU.
# Bit comparison is unaffected (results are deterministic), but speed numbers become meaningless.
# Note: pgrep returns 1 when nothing matches, so do not write `pgrep -c ... || echo 0` (it yields two lines).
GPU_BUSY=0
n=$(pgrep -f 'bin/(vrf|ab|cli|flip)_' 2>/dev/null | wc -l)
if [ "$n" -gt 0 ]; then
  echo "[0/3] $n measurement process(es) on the GPU, waiting for them to finish (up to 30 min)"
  for i in $(seq 1 180); do
    sleep 10
    n=$(pgrep -f 'bin/(vrf|ab|cli|flip)_' 2>/dev/null | wc -l)
    [ "$n" -eq 0 ] && { echo "      idle (waited $((i*10)) s)"; break; }
  done
  [ "$n" -gt 0 ] && { echo "      *** still $n process(es); speed numbers will be marked untrustworthy ***"; GPU_BUSY=1; }
fi

echo "[2/3] run"
[ $MODE = full ] && CASES=("${FULL_CASES[@]}") || CASES=("${FAST_CASES[@]}")
WORK="vrf_${LABEL}_${MODE}"
rm -rf "$WORK" && mkdir -p "$WORK"
declare -a TIMES=()
for entry in "${CASES[@]}"; do
  ARGS="${entry%%|*}"; NAME="${entry##*|}"
  d="$WORK/$NAME"; mkdir -p "$d"; ( cd "$d" || exit 1
    S=$(date +%s%N); "../../$BIN" $ARGS > run.txt 2>&1; RC=$?
    W=$(( ($(date +%s%N)-S)/1000000 ))
    echo "$RC $W" > .rc
  )
  read -r RC W < "$d/.rc"
  F=$(find "$d" -name "fdtd_spectra*.dat" | head -1)
  if [ "$RC" -ne 0 ] || [ -z "$F" ]; then
    printf "  %-28s rc=%s  *** no output ***\n" "$NAME" "$RC"
    grep -m2 -E "FATAL|error" "$d/run.txt" 2>/dev/null | sed 's/^/      /'
  else
    mv "$F" "$d/$NAME.dat"
    printf "  %-28s rc=0  %6d ms\n" "$NAME" "$W"
    # Five timing groups, for comparison against 08_speed_baseline.md
    grep -E "incident_H|H_full|incident_E|E_full|phase\+accum" "$d/run.txt" \
      | sed 's/^/      /'
    # Also written to TIMINGS.txt for mechanical comparison: comparing by eye risks matching numbers
    # from different parameters (e.g. r=40nm against an r=20nm baseline gives a false "37% slower").
    GPU=$(grep -oP '\(\s*\K[0-9.]+(?= us/step)' "$d/run.txt" | awk '{t+=$1} END {printf "%.1f", t}')
    echo "$NAME $W ${GPU:-0}" >> "$WORK/TIMINGS.txt"
  fi
done

echo "[3/3] bit comparison  (ref=$REF)"
if [ ! -d "$REF" ]; then
  echo "  reference directory does not exist -- creating it from this run's output"
  mkdir -p "$REF"
  for entry in "${CASES[@]}"; do
    NAME="${entry##*|}"; D="$WORK/$NAME/$NAME.dat"
    if [ -f "$D" ] && DC=$(python3 "$HERE/datcheck.py" "$D" 2>&1); then cp "$D" "$REF/"
    else echo "  *** $NAME has no valid output; reference incomplete *** ${DC:-}"; fi
  done
  n=$(ls "$REF"/*.dat 2>/dev/null | wc -l)
  if [ "$n" -ne "${#CASES[@]}" ]; then
    echo "  *** only $n/${#CASES[@]} reference files created -- reference incomplete, not usable ***"
    rm -rf "$REF"; exit 1
  fi
  cp "$WORK/TIMINGS.txt" "$REF/TIMINGS.txt" 2>/dev/null
  md5sum "$REF"/*.dat | tee "$REF/MD5SUMS.txt" | sed 's/^/  /'
  echo "  -> reference created ($n cases). This run is not a verification."
  exit 0
fi
FAIL=0; N=0
for entry in "${CASES[@]}"; do
  NAME="${entry##*|}"; A="$WORK/$NAME/$NAME.dat"; B="$REF/$NAME.dat"
  N=$((N+1))
  if [ ! -f "$A" ]; then printf "  %-28s *** missing output ***\n" "$NAME"; FAIL=$((FAIL+1)); continue; fi
  # A reference is always created with every case (see above), so a missing file is a broken reference, not a skip.
  # (It used to be skipped; with every file missing the run reported "PASS (0/0 bit-identical)".)
  if [ ! -f "$B" ]; then printf "  %-28s *** missing in reference %s ***\n" "$NAME" "$REF"; FAIL=$((FAIL+1)); continue; fi
  # Identical is not the same as valid: two empty (or two NaN) files have the same md5. Both files must be
  # non-empty numeric tables with finite entries before bit identity means anything (tools/datcheck.py).
  if ! DC=$(python3 "$HERE/datcheck.py" "$A" "$B" 2>&1); then
    printf "  %-28s *** invalid output ***\n" "$NAME"; printf '%s\n' "$DC" | sed 's/^/      /'; FAIL=$((FAIL+1)); continue; fi
  ma=$(md5sum "$A" | cut -d' ' -f1); mb=$(md5sum "$B" | cut -d' ' -f1)
  if [ "$ma" = "$mb" ]; then
    printf "  %-28s BIT-IDENTICAL\n" "$NAME"
  else
    FAIL=$((FAIL+1))
    printf "  %-28s *** DIFFERENT ***  %s vs %s\n" "$NAME" "${ma:0:12}" "${mb:0:12}"
    # Print the largest relative difference, to help locate the change
    python3 - "$A" "$B" <<'PY' 2>/dev/null | sed 's/^/      /'
import sys
a=[l.split() for l in open(sys.argv[1]) if not l.startswith('#') and l.strip()]
b=[l.split() for l in open(sys.argv[2]) if not l.startswith('#') and l.strip()]
if len(a)!=len(b): print(f"row count {len(a)} vs {len(b)}"); raise SystemExit
worst=(0,None)
for r,(x,y) in enumerate(zip(a,b)):
    for c,(p,q) in enumerate(zip(x,y)):
        fp,fq=float(p),float(q)
        d=abs(fp-fq)/max(abs(fq),1e-300)
        if d>worst[0]: worst=(d,(r,c,p,q))
if worst[1]:
    r,c,p,q=worst[1]; print(f"max relative diff {worst[0]:.3e} @ row={r} col={c}: {p} vs {q}")
PY
  fi
done

# ---- Speed gate (mechanical, same case vs same case) ------------------------
SLOW=0
if [ -f "$REF/TIMINGS.txt" ] && [ -f "$WORK/TIMINGS.txt" ]; then
  echo
  echo "[speed gate] same case vs same case (sum of five GPU groups, us/step)"
  printf "  %-28s %10s %10s %8s\n" case ref now delta
  while read -r NAME W GPU; do
    R=$(awk -v n="$NAME" '$1==n {print $3}' "$REF/TIMINGS.txt")
    [ -z "$R" ] && continue
    D=$(awk -v a="$GPU" -v b="$R" 'BEGIN{ if(b>0) printf "%.1f", 100*(a-b)/b; else print "0" }')
    FLAG=""
    over=$(awk -v d="$D" 'BEGIN{print (d>10)?1:0}')
    warn=$(awk -v d="$D" 'BEGIN{print (d>5)?1:0}')
    [ "$warn" = 1 ] && FLAG="  <- slower"
    [ "$over" = 1 ] && { FLAG="  <- *** slower by more than 10% ***"; SLOW=$((SLOW+1)); }
    printf "  %-28s %10s %10s %7s%%%s\n" "$NAME" "$R" "$GPU" "$D" "$FLAG"
  done < "$WORK/TIMINGS.txt"
  echo "  (GPU timing varies a few % run to run; >5% is a warning, >10% is a regression)"
  if [ "$GPU_BUSY" = 1 ]; then
    echo "  *** other measurements were running on the GPU; the speed numbers above are not trustworthy and are not used for the verdict ***"
    SLOW=0
  fi
fi


# ---- Precision-layer gate (float flip, structural check) --------------------
# Why: with real_t==double, bit-identity CANNOT show whether the precision layers are separated correctly;
# a misclassification only shows up once real_t becomes fp32.
# Criterion: after rebuilding with -DFDTD_USE_FLOAT, the coefficients printed on the host must be
#       character-for-character identical -- the coefficient layer (coeff_t) must not depend on real_t.
# This check has caught a real misclassification (a probe accumulator wrongly typed as real_t).
FLIP=0
if [ "$MODE" = fast ]; then
  echo
  echo "[layer gate] float flip (-DFDTD_USE_FLOAT)"
  $CUDA/bin/nvcc -O3 $ARCH -lcublas $CUDA_EXTRA -DFDTD_USE_FLOAT -o "bin/flip_$LABEL" "$SRC" > "$WORK/flip_build.log" 2>&1
  if [ $? -ne 0 ]; then
    echo "  *** float build failed -- layering incomplete; errors by kind: ***"
    grep -oP 'error: \K.*' "$WORK/flip_build.log" | sed 's/[0-9]\+/N/g' | sort | uniq -c | sort -rn | head -6 | sed 's/^/    /'
    FLIP=1
  else
    rm -rf "$WORK/_fd" "$WORK/_ff" && mkdir -p "$WORK/_fd" "$WORK/_ff"
    # $WORK/_fd is two levels below the tree root, where bin/ lives
    ( cd "$WORK/_fd" && "../../$BIN" 200 1 100 50 20.0 > r.txt 2>&1 )
    ( cd "$WORK/_ff" && "../../bin/flip_$LABEL" 200 1 100 50 20.0 > r.txt 2>&1 )
    PAT="PLRC:|dchi0=|stability"
    nd=$(grep -cE "$PAT" "$WORK/_fd/r.txt"); nf=$(grep -cE "$PAT" "$WORK/_ff/r.txt")
    if [ "$nd" -eq 0 ] || [ "$nf" -eq 0 ]; then   # nothing to compare is not a pass
      echo "  *** no coefficient lines to compare (default run: $nd, float run: $nf) ***"
      head -2 "$WORK/_fd/r.txt" "$WORK/_ff/r.txt" | sed 's/^/    /'
      FLIP=1
    elif diff -q <(grep -E "$PAT" "$WORK/_fd/r.txt") <(grep -E "$PAT" "$WORK/_ff/r.txt") > /dev/null 2>&1; then
      echo "  coefficient layer unaffected by real_t (character-for-character identical)"
    else
      echo "  *** coefficient layer is contaminated by real_t ***"
      diff <(grep -E "$PAT" "$WORK/_fd/r.txt") <(grep -E "$PAT" "$WORK/_ff/r.txt") | sed 's/^/    /'
      FLIP=1
    fi
  fi
fi

echo "--------------------------------------------------------------"
if [ $FAIL -ne 0 ]; then echo " RESULT: FAIL  ($FAIL/$N not bit-identical)"; exit 1; fi
if [ $N -eq 0 ]; then echo " RESULT: FAIL  (no case was compared)"; exit 1; fi
if [ $SLOW -ne 0 ]; then echo " RESULT: FAIL  (bit-identical, but $SLOW case(s) slower by >10%)"; exit 2; fi
if [ "$GPU_BUSY" = 1 ]; then echo " RESULT: bit-identical, but speed could not be measured (GPU busy) -- not a pass"; exit 4; fi
if [ ${FLIP:-0} -ne 0 ]; then echo " RESULT: FAIL  (bit-identical, speed OK, but precision layering is incomplete)"; exit 3; fi
echo " RESULT: PASS  ($N/$N bit-identical, no speed regression, layering complete)"; exit 0