#!/usr/bin/env bash
# Example 5 -- describing an open-space structure in a file (--structure FILE, scene code 5). See README.md.
#     examples/07_structure_file/run.sh a     # acceptance: the built-in scenes as files, byte-identical (a few minutes)
#     examples/07_structure_file/run.sh b     # new structures: silver dimer, silver nanorod, dielectric pillar + cap
#     examples/07_structure_file/run.sh c     # the sphere files against Mie and the coated-sphere solution
# Exit code: 0 all checks pass, 1 a check failed, 2 a run failed or could not be judged.
set -u
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$HERE/../.." && pwd)
FW=${FW:-$ROOT/bin/femtowave}; S=$HERE/structures
[ -x "$FW" ] || { echo "build first: tools/build_v1.sh"; exit 2; }
OUT=${OUT:-$HERE/out}; mkdir -p "$OUT"
CASES=${1:-abc}; rc=0
note() { case $1 in 0) ;; 1) rc=$(( rc > 1 ? rc : 1 ));; *) rc=2;; esac; }
# run TAG NMAX SCENE RADIUS [CORE] [-- ENV...] [--structure FILE]: gridN 140, 1 nm cells, 50 wavelengths
run() { local tag=$1; shift; local W="$OUT/$tag"; rm -rf "$W"; mkdir -p "$W"
  ( cd "$W" && env $ENVS "$FW" --scene openspace "$@" > log.txt 2>&1 ) || { echo "  run $tag failed (see $W/log.txt)"; return 1; }
  find "$W" -maxdepth 1 -name 'fdtd_spectra*.dat' | head -1; }
same() {   # same NAME FLAGS-RUN FILE-RUN
  if [ -n "$2" ] && [ -n "$3" ] && cmp -s "$2" "$3"; then echo "  PASS $1: byte-identical"; else echo "  FAIL $1: spectra differ"; rc=1; fi; }
if [[ $CASES == *a* ]]; then
  echo "== a) the built-in scenes written as structure files (1000 steps; spectra must be byte-identical)"
  ENVS=X=1
  for c in "1 s1_drude_sphere" "3 s3_dielectric_sphere" "4 s4_vacuum"; do set -- $c
    A=$(run f$1 1000 $1 140 50 40.0) || rc=2; B=$(run s$1 1000 5 140 50 40.0 --structure "$S/$2.json") || rc=2; same "scene $1 vs $2" "$A" "$B"; done
  A=$(run f2 1000 2 140 50 40.0 25.0) || rc=2; B=$(run s2 1000 5 140 50 40.0 25.0 --structure "$S/s2_core_shell.json") || rc=2
  same "scene 2 (core 25 nm) vs s2_core_shell" "$A" "$B"
  ENVS="FDTD_MATERIAL_JSON=$ROOT/materials/Ag_SCP_M3.json"; A=$(run fm 1000 1 140 50 40.0) || rc=2
  ENVS=X=1; B=$(run sm 1000 5 140 50 40.0 --structure "$S/ag_sphere_file.json") || rc=2
  same "scene 1 + FDTD_MATERIAL_JSON vs ag_sphere_file" "$A" "$B"
fi
if [[ $CASES == *b* ]]; then
  echo "== b) new structures (60000 steps each); EXT, ABS, SCA peaks (no reference: reported, not checked)"
  ENVS=X=1
  for c in "ag_dimer 45.0" "ag_nanorod 34.0" "glass_cube_on_pillar 34.0"; do set -- $c
    R=$(run $1 60000 5 140 50 $2 --structure "$S/$1.json") || { rc=2; continue; }
    python3 - "$R" "$1" <<'PY'
import sys
rows=[[float(x) for x in l.split()] for l in open(sys.argv[1]) if l.strip() and not l.lstrip().startswith('#')]
mx=max(r[1] for r in rows)
pk=lambda c: max(rows,key=lambda r:r[c])[0]
print(f"  {sys.argv[2]:22s} EXT peak {pk(1):7.1f} nm (Q {mx:.4g}), ABS peak {pk(2):7.1f} nm, SCA peak {pk(3):7.1f} nm")
PY
  done
fi
if [[ $CASES == *c* ]]; then
  # tolerances fixed before the first run (README): s3, s1 those of example 1 (cases a, b); s2 those of the solid Drude sphere
  MIE="python3 $ROOT/tools/mie.py"; COAT="python3 $ROOT/tools/mie_coated.py"; D="9.04603 1.5779137936666154e16 5.0e13"
  ENVS=X=1
  echo "== c1) s3_dielectric_sphere (eps 2.25, r 40 nm, 30000 steps) vs Mie: tolerance 3 % / 3 %"
  R=$(run c_s3 30000 5 140 50 40.0 --structure "$S/s3_dielectric_sphere.json") && { $MIE compare "$R" --r-nm 40 --eps 2.25 --tol-rel 0.03; note $?; } || rc=2
  echo "== c2) s1_drude_sphere (built-in Drude, r 40 nm, 150000 steps) vs Mie: tolerance 10.2 % / 21.1 %"
  R=$(run c_s1 150000 5 140 50 40.0 --structure "$S/s1_drude_sphere.json") && { $MIE compare "$R" --r-nm 40 --drude $D --tol-rel 0.102 --tol-sca 0.211; note $?; } || rc=2
  echo "== c3) s2_core_shell (Drude shell r 40 nm, eps 2.25 core r 25 nm, 150000 steps) vs coated sphere: tolerance 10.2 % / 21.1 %"
  R=$(run c_s2 150000 5 140 50 40.0 --structure "$S/s2_core_shell.json") && {
    $COAT compare "$R" --a-nm 25 --b-nm 40 --core-eps 2.25 --shell-drude $D --tol-rel 0.102 --tol-sca 0.211; note $?
    echo "   reverse: the same run against the solid Drude sphere must exceed the tolerance"
    $MIE compare "$R" --r-nm 40 --drude $D --tol-rel 0.102 --tol-sca 0.211 --must-exceed; note $?; } || rc=2
fi
exit $rc
