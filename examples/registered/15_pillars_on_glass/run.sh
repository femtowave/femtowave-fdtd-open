#!/usr/bin/env bash
# Example 15 -- dielectric pillars on a glass substrate (--scene pbc --layout substrate --structure), against RCWA
# (tools/rcwa2d.py --n-sub). See README.md. Exit 0 every gate passes, 1 a gate fails, 2 a run failed or could not be judged.
# v2: the source band (--fmin-thz 290 --fmax-thz 510) covers 600-1000 nm; v1 (HPC PV14) used the default 20-40 THz
# source, so the incident flux was ~0 in the monitored band (Sinc ~1e-9..1e-8): C1 red (43), on record.
# Two grids (10 and 5 nm) with the same physical lengths (every gap in cells scales with 1/dx) and the same run time
# (2.0 ps), and a reverse run with eps 5.76 instead of 6.25.
set -u
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$HERE/../../.." && pwd)
FW=${FW:-$ROOT/bin/femtowave}; OUT=${OUT:-$HERE/out}; mkdir -p "$OUT"
[ -x "$FW" ] || { echo "build first: tools/build_v1.sh"; exit 2; }
run() {  # run TAG DX STRUCTURE
  local tag=$1 dx=$2 st=$3 s=$(( 10 / $2 )); local W="$OUT/$tag"; rm -rf "$W"; mkdir -p "$W"
  echo "== $tag: dx = $dx nm, $st"
  ( cd "$W" && "$FW" --scene pbc --layout substrate --structure "$HERE/$st" --height-um 0.25 --period-um 0.40 --n-glass 1.45 \
      --dx-nm $dx --dy-nm $dx --dz-nm $dx --pml-thickness $(( 24 * s )) --src-gap $(( 6 * s )) --air-top $(( 30 * s )) \
      --glass-mon $(( 30 * s )) --glass-tail $(( 30 * s )) --dft-lmin-nm 600 --dft-lmax-nm 1000 --dft-nl 41 --fmin-thz 290 --fmax-thz 510 \
      --nmax $(( 105000 * s )) --output-dir . > log.txt 2>&1 ) || { echo "  run $tag failed (see $W/log.txt)"; return 2; }
  [ -s "$W/substrate_flux.dat" ] || { echo "  no substrate_flux.dat in $W"; return 2; }
}
rc=0
run dx10 10 pillars.json || rc=2
run dx5 5 pillars.json || rc=2
run reverse 5 pillars_reverse.json || rc=2
[ $rc = 0 ] || exit 2
python3 "$HERE/compare.py" "$OUT/dx5/substrate_flux.dat" "$OUT/dx10/substrate_flux.dat" "$OUT/reverse/substrate_flux.dat" "$ROOT/tools/rcwa2d.py" "$OUT/rcwa.dat"; rc=$?
python3 "$HERE/plot.py" "$OUT/dx5/substrate_flux.dat" "$OUT/dx10/substrate_flux.dat" "$OUT/rcwa.dat" "$OUT/pillars.png" 2>/dev/null || echo "  (plot skipped)"
exit $rc
