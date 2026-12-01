#!/usr/bin/env bash
# CI (no GPU): the user-frame layer (src/frame.hpp). The driver is built with stand-in scenes that print what they
# receive, so the translation of every argument can be checked on a CPU; the pbc-oblique scene is real (CPU build).
set -eu
cd "$(dirname "$0")/../.."
mkdir -p ci_bin/frame; B=ci_bin/frame
cat > $B/stub.cc <<'CC'
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
static int dump(const char* who, int argc, char** argv) {
    std::printf("%s argv:", who); for (int i = 1; i < argc; ++i) std::printf(" %s", argv[i]); std::printf("\n");
    const char* E[] = {"FDTD_INCIDENT_DIR", "FDTD_INCIDENT_POL", "FDTD_SYM_X", "FDTD_SYM_Y", "FDTD_SYM_Z"};
    for (auto e : E) if (const char* v = std::getenv(e)) std::printf("env %s=%s\n", e, v);
    for (int i = 1; i + 1 < argc; ++i) if (std::string(argv[i]) == "--particles-file") {
        std::ifstream f(argv[i + 1]); std::string l; while (std::getline(f, l)) if (l[0] != '#') std::printf("particle %s\n", l.c_str()); }
    return 0;
}
namespace fdtd_scene_pbc { int scene_main(int argc, char** argv) { return dump("pbc", argc, argv); } }
namespace fdtd_scene_open { int scene_main(int argc, char** argv) { return dump("open", argc, argv); } }
CC
g++ -O2 -std=c++17 -x c++ -DFDTD_SCENE_NO_MAIN -c src/scene_pbc_oblique.cu -o $B/bloch.o
g++ -O2 -std=c++17 -x c++ -DFDTD_SCENE_LINK_TUS -DFDTD_SCENE_WITH_BLOCH -I src -c src/fdtd.cu -o $B/driver.o
g++ -O2 -std=c++17 -c $B/stub.cc -o $B/stub.o
g++ $B/bloch.o $B/driver.o $B/stub.o -o $B/fw
FW=$B/fw; bad=0
expect() { local name=$1 want=$2; shift 2; local got; got=$("$@" 2>&1 | grep -v '^\[frame\]' | tr '\n' '|'); 
  if [ "$got" = "$want" ]; then echo "  ok   $name"; else echo "  FAIL $name"; echo "       got  $got"; echo "       want $want"; bad=1; fi; }
printf "0.5 0.3 0.6\n1.5 0.9 0.4\n" > $B/pa.txt
echo "== translation of arguments"
# pbc: the core frame is the default (+z, E along x), so a default run is passed through untouched
expect "pbc default = core frame, passed through" "pbc argv: --nx 8 --dx-nm 20 --dy-nm 30 --period-um 2.0 --particles-file $B/pa.txt|particle 0.5 0.3 0.6|particle 1.5 0.9 0.4|" \
  $FW --scene pbc --nx 8 --dx-nm 20 --dy-nm 30 --period-um 2.0 --particles-file $B/pa.txt
expect "pbc +z, E along y: x/y flags swap, particles rotated by -90 deg about z" \
  "pbc argv: --period-um 2.0 --particles-file TMP --ny 8 --dx-nm 30 --dy-nm 20|particle 0.29999999999999999 1.5 0.59999999999999998|particle 0.90000000000000002 0.5 0.40000000000000002|" \
  bash -c "$FW --scene pbc --polarization y --nx 8 --dx-nm 20 --dy-nm 30 --period-um 2.0 --particles-file $B/pa.txt | sed 's#/tmp/femtowave_particles_[A-Za-z0-9]*#TMP#'"
expect "pbc -x, E along y: propagation length from --nx" "pbc argv: --nx 8 --ny 9 --nz 99|" $FW --scene pbc --direction -x --polarization y --nx 99 --ny 8 --nz 9
# open space: the core frame is the default (+z, E along x), so a default run is passed through untouched
expect "openspace default = core frame, passed through" \
  "open argv: 6000 3 140 50 40|env FDTD_INCIDENT_DIR=1,2,0|env FDTD_INCIDENT_POL=0,0,1|env FDTD_SYM_X=1|" \
  env FDTD_INCIDENT_DIR=1,2,0 FDTD_INCIDENT_POL=0,0,1 FDTD_SYM_X=1 $FW --scene openspace 6000 3 140 50 40
expect "openspace -z, E along x: vectors and symmetry planes rotated by 180 deg about x" \
  "open argv: 100|env FDTD_INCIDENT_DIR=1,-2,0|env FDTD_INCIDENT_POL=0,0,-1|env FDTD_SYM_X=1|" \
  env FDTD_INCIDENT_DIR=1,2,0 FDTD_INCIDENT_POL=0,0,1 FDTD_SYM_X=1 $FW --scene openspace --direction -z 100
expect "openspace +y, E along z: user y is core z, user z is core x" \
  "open argv: 100|env FDTD_INCIDENT_DIR=0,0,1|env FDTD_SYM_X=1|" \
  env FDTD_INCIDENT_DIR=0,1,0 FDTD_SYM_Z=1 $FW --scene openspace --direction +y --polarization z 100
expect "polarization parallel to direction is refused" "FATAL: --polarization must be perpendicular to --direction|" $FW --scene pbc --direction +x --polarization x
expect "pbc-oblique refuses --polarization" "FATAL: --scene pbc-oblique takes --pol s|p (relative to the plane of incidence), not --polarization|" $FW --scene pbc-oblique --polarization x
expect "an axis option without a value is refused" "FATAL: option --nx needs a value|" $FW --scene pbc --polarization y --nmax 50 --nx
expect "a bad direction is refused" "FATAL: --direction must be one of +x -x +y -y +z -z|" $FW --scene pbc --direction up
expect "pbc field monitor only in the core frame" "FATAL: --field-monitor-enabled is only available in the core frame (--direction +z --polarization x, the default)|" $FW --scene pbc --polarization y --field-monitor-enabled 1

# Issue #204, ruling R4. Keep the original H122 failure and judge the
# propagation-ordered control independently through the real CPU scene.
h122_scene=(--scene pbc-oblique --nx 4 --ny 4 --nz 64 --pml 6)
h122_run=(--steps 8 --nf 2)
h122_rc=0
"$FW" "${h122_scene[@]}" --src-z 16 --ref-z 26 --trn-z 48 \
  "${h122_run[@]}" --out "$B/h122_baseline.dat" --direction -z > "$B/h122_baseline.log" 2>&1 || h122_rc=$?
if [ "$h122_rc" = 1 ] &&
  grep -Fxq 'FATAL: need pml < src-z < ref-z < trn-z < nz - pml' "$B/h122_baseline.log"; then
    echo "[FAIL] H122 (historical baseline): exit $h122_rc"
    grep -Fx 'FATAL: need pml < src-z < ref-z < trn-z < nz - pml' "$B/h122_baseline.log"
    echo "[OK] H122-baseline-preserved"
else
    echo "[FAIL] H122-baseline-preserved: exit $h122_rc"
    cat "$B/h122_baseline.log"
    bad=1
fi

# The scene must complete, report the expected core planes, and write output.
if "$FW" "${h122_scene[@]}" --src-z 48 --ref-z 38 --trn-z 16 \
  "${h122_run[@]}" --out "$B/h122_control.dat" --direction -z > "$B/h122_control.log" 2>&1 &&
  grep -Fxq '[BLOCH] planes: source z=16  reflection z=26  transmission z=48; 0 layers, 0 spheres' "$B/h122_control.log" &&
  grep -Fxq "[BLOCH] wrote $B/h122_control.dat" "$B/h122_control.log" &&
  [ -s "$B/h122_control.dat" ]; then
    echo '[OK] H122-negative-direction-control: exit 0, core planes 16/26/48, output written'
else
    echo '[FAIL] H122-negative-direction-control'
    cat "$B/h122_control.log"
    bad=1
fi

echo "== physics: light from the other side of an asymmetric lossless stack (pbc-oblique, CPU)"
L="--nx 2 --ny 2 --nz 400 --layer 150 160 2.25 --layer 170 190 4 --taper 0.5 --steps 16000 --deg 30 --pol p"
$FW --scene pbc-oblique $L --out $B/up.dat > /dev/null
$FW --scene pbc-oblique $L --direction -z --out $B/dn.dat > /dev/null
python3 - $B/up.dat $B/dn.dat <<'PY' || bad=1
import sys, numpy as np
a, b = (np.loadtxt(f) for f in sys.argv[1:3]); s = (a[:, 3] >= 0) & (a[:, 3] <= 50)
d = max(abs(a[s, 4] - b[s, 4]).max(), abs(a[s, 5] - b[s, 5]).max())
print('  lossless stack, -z vs +z (R and T are the same from both sides): %.2e (tol 1e-5)' % d); sys.exit(0 if d <= 1e-5 else 1)
PY
echo "== a stack that is not mirror-symmetric in z (spheres at three heights, diffracting): the direction must matter"
G="--nx 12 --ny 12 --nz 240 --steps 6000 --taper 0.5 --lmin 12 --lmax 30 --lref 20 --deg 30 --pol s"
$FW --scene pbc-oblique $G --phi 20 --sphere 2 2 110 2 9 --sphere 7 3 125 2.5 9 --sphere 3 8 118 1.8 9 --out $B/g_up.dat > /dev/null
$FW --scene pbc-oblique $G --phi 20 --sphere 2 2 110 2 9 --sphere 7 3 125 2.5 9 --sphere 3 8 118 1.8 9 --direction -z --out $B/g_dn.dat > /dev/null
# the same problem written by hand in the core frame: x -> 12 - x, z -> 240 - z, azimuth 180 - 20
$FW --scene pbc-oblique $G --phi 160 --sphere 10 2 130 2 9 --sphere 5 3 115 2.5 9 --sphere 9 8 122 1.8 9 --out $B/g_core.dat > /dev/null
python3 - $B/g_up.dat $B/g_dn.dat $B/g_core.dat <<'PY' || bad=1
import sys, numpy as np
a, b, c = (np.loadtxt(f) for f in sys.argv[1:4]); s = (a[:, 3] >= 0) & (a[:, 3] <= 50)
d1 = max(abs(a[s, 4] - b[s, 4]).max(), abs(a[s, 5] - b[s, 5]).max()); d2 = abs(b - c).max()
print('  +z vs -z: %.2e (must exceed 1e-3)' % d1); print('  -z vs the same problem written in the core frame: %.2e (must be 0)' % d2)
sys.exit(0 if (d1 > 1e-3 and d2 == 0) else 1)
PY
[ $bad = 0 ] && echo "frame checks passed" || { echo "frame checks FAILED"; exit 1; }
