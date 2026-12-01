#!/usr/bin/env bash
# Example 14 -- periodic array of doped-silicon cylinders (--scene pbc): R, T, A against an independent RCWA reference
# (tools/rcwa2d.py). See README.md. Two settings:
#     examples/registered/14_doped_si_cylinders/run.sh             # quick setting: ONE run, dx 40 nm, CPML 192 cells (7.68 um), the
#                                                       # automatic shutoff at its default level; about 5 minutes on an RTX 3060
#                                                       # (job MDS2: stop at step 72624, 302 s); about 4 % off RCWA (Q1 sanity bound)
#     examples/registered/14_doped_si_cylinders/run.sh validate    # registration v3: dx 40 nm, dx 20 nm and the reverse test, fixed length
#                                                       # (40000 x 40 / dx steps, every z length fixed in um, CPML 1.92 um); gates C1-C3
#     examples/registered/14_doped_si_cylinders/run.sh validate-v4 # registration v4 (2026-11-21, not yet run): CPML 7.68 um on both grids,
#                                                       # 160000 x 40 / dx steps (12.2 ps), gates C1-C4; EX14_PART=a|b splits it into
#                                                       # two jobs for a 6 h runner (a: dx 40, dx 40 at twice the length, dx 20; b: the reverse test)
#     REGEN=1 ... run.sh [validate]                     # also recompute the RCWA reference (about 15 min on one core)
# Exit 0 every gate passes, 1 a gate fails, 2 a run failed or could not be judged.
set -u
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$HERE/../../.." && pwd)
FW=${FW:-$ROOT/bin/femtowave}; OUT=${OUT:-$HERE/out}; mkdir -p "$OUT"
[ -x "$FW" ] || { echo "build first: tools/build_v1.sh"; exit 2; }
MODE=${1:-quick}
G0=1.887530e13                                                      # doped Si: eps_inf 11.68, wp 8.569993e13, gamma G0 rad/s, as examples/02
GEO="--radius-um 1.6 --height-um 2.4 --period-um 7.0"               # one cylinder per 7 um square cell, axis along z
BAND="--fmin-thz 20 --fmax-thz 40 --nfreq 41"
REF="$HERE/reference_rcwa_M15.dat"
if [ "${REGEN:-0}" = 1 ]; then
  python3 "$ROOT/tools/rcwa2d.py" spectrum --period-um 7.0 --radius-um 1.6 --height-um 2.4 --drude 11.68 8.569993e13 1.887530e13 \
      --fmin-thz 20 --fmax-thz 40 --n 41 --orders 15 --rule nv > "$OUT/reference.dat" || exit 2; REF="$OUT/reference.dat"
fi
# run TAG DX GAMMA PML_CELLS NMAX AUTOSTOP(0|1) : one periodic run in $OUT/TAG (EXTRA: more flags); spectra copied to $OUT/TAG/spectra.dat
run() {
  local tag=$1 dx=$2 gam=$3 pml=$4 nmax=$5 auto=$6; local W="$OUT/$tag"; rm -rf "$W"; mkdir -p "$W"
  echo "== $tag: dx = dy = dz = $dx nm, CPML $pml cells, nmax $nmax, auto-stop $auto"
  local t0; t0=$(date +%s)
  ( cd "$W" && "$FW" --scene pbc $GEO --eps-inf 11.68 --wp 8.569993e13 --gamma $gam --dx-nm $dx --dy-nm $dx --dz-nm $dx --pml-thickness $pml \
      --src-from-pml $(( 4 * 40 / dx )) --src-to-mon $(( 20 * 40 / dx )) --mon-to-obj $(( 112 * 40 / dx )) $BAND --nmax $nmax --auto-stop-enabled $auto ${EXTRA:-} \
      > log.txt 2>&1 ) || { echo "  run $tag failed (see $W/log.txt)"; return 2; }
  local S; S=$(find "$W" -name '*spectra*.dat' | head -1); [ -n "$S" ] || { echo "  no spectra file in $W"; return 2; }
  cp "$S" "$W/spectra.dat"
  echo "  $(( $(date +%s) - t0 )) s; $(grep -E '^\[SHUTOFF\] (stopped|nmax|off)' "$W/log.txt" | tail -1)"
}
rc=0
case "$MODE" in
  quick)
    # the quick setting (README section 1): one run; the shutoff (default level 1e-6) decides the length, 160000 is the cap.
    # The periodic scene's spectral rule is switched off (--spec-tol 0 --field-tol 0): on this structure its relative R/T
    # change never settles (job MDS2: 5e-3 to 6e-2 at step 72600 against its 5e-4 threshold), so it would only add log lines.
    EXTRA="--spec-tol 0 --field-tol 0" run dx40 40 $G0 192 160000 1 || exit 2
    python3 "$HERE/compare.py" --quick "$OUT/dx40/spectra.dat" "$REF"; rc=$?
    python3 "$HERE/plot.py" "$OUT/dx40/spectra.dat" "$REF" "$OUT/cylinders.png" 2>/dev/null || echo "  (plot skipped: needs matplotlib)"
    ;;
  validate)
    # registration v3 (README section 2): fixed length, every z length the same in um on both grids (CPML 1.92 um)
    run dx40 40 $G0 48 40000 0 || rc=2
    run dx20 20 $G0 96 80000 0 || rc=2
    run tooth 20 3.775060e13 96 80000 0 || rc=2                      # reverse test: twice the damping
    [ $rc = 0 ] || exit 2
    python3 "$HERE/compare.py" "$OUT/dx20/spectra.dat" "$OUT/dx40/spectra.dat" "$REF" --tooth "$OUT/tooth/spectra.dat"; rc=$?
    python3 "$HERE/plot.py" "$OUT/dx20/spectra.dat" "$OUT/dx40/spectra.dat" "$REF" "$OUT/cylinders.png" 2>/dev/null || echo "  (plot skipped)"
    ;;
  validate-v4)
    # registration v4 (README section 2): pending validation setting; fixed length, CPML 7.68 um on both grids, C4 = N vs 2N
    N40=${N40:-160000}; PART=${EX14_PART:-all}
    if [ "$PART" != b ]; then
      run dx40 40 $G0 192 $N40 0 || rc=2
      run dx40x2 40 $G0 192 $(( 2 * N40 )) 0 || rc=2                 # C4: the same setup run twice as long
      run dx20 20 $G0 384 $(( 2 * N40 )) 0 || rc=2
    fi
    [ "$PART" != a ] && { run tooth 20 3.775060e13 384 $(( 2 * N40 )) 0 || rc=2; }
    [ $rc = 0 ] || exit 2
    if [ "$PART" = b ]; then python3 "$HERE/compare.py" --tooth-only "$OUT/tooth/spectra.dat" "$REF"; exit $?; fi
    python3 "$HERE/compare.py" "$OUT/dx20/spectra.dat" "$OUT/dx40/spectra.dat" "$REF" --long "$OUT/dx40x2/spectra.dat" \
        $( [ "$PART" = all ] && echo --tooth "$OUT/tooth/spectra.dat" ); rc=$?
    python3 "$HERE/plot.py" "$OUT/dx20/spectra.dat" "$OUT/dx40/spectra.dat" "$REF" "$OUT/cylinders.png" 2>/dev/null || echo "  (plot skipped)"
    ;;
  *) echo "usage: run.sh [quick|validate|validate-v4]"; exit 2 ;;
esac
exit $rc
