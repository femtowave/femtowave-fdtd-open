#!/usr/bin/env bash
# CI (no GPU): the waveguide scene (src/scene_waveguide.cu, feature F2, docs/waveguide.md) built and run on the CPU.
# The per-cell updates are __host__ __device__ (the pattern of scene_pbc_oblique.cu), so this is the same code the GPU
# runs, in fp64. Steps:
#   1. build the scene alone and the driver with -DFDTD_SCENE_WITH_WG; command-line refusals (unknown flag, --direction,
#      a driver built without the scene);
#   2. the registered test case (TE0 of a 0.50 x 0.22 um strip, 20 nm cells, 10000 steps) judged by tools/wg_gate.py:
#      unidirectional injection, mode purity, phase velocity, normalisation, lossless propagation (tolerances fixed
#      before the first run; docs/waveguide.md);
#   3. reverse tests: the same case with each deliberate error (FDTD_WG_BUG) must fail its gate.
# The four runs of steps 2-3 run in parallel; about 12 min each on one core.
set -eu
cd "$(dirname "$0")/../.."
B=ci_bin/wgs; mkdir -p $B
CXX="g++ -O2 -std=c++17"
echo "== build: scene alone, and the driver with -DFDTD_SCENE_WITH_WG (CPU, fp64)"
$CXX -x c++ -I src src/scene_waveguide.cu -o $B/wg
$CXX -x c++ -DFDTD_SCENE_NO_MAIN -I src -c src/scene_waveguide.cu -o $B/wg.o
$CXX -x c++ -DFDTD_SCENE_NO_MAIN -c src/scene_pbc_oblique.cu -o $B/bloch.o
$CXX -x c++ -DFDTD_SCENE_LINK_TUS -DFDTD_SCENE_WITH_BLOCH -DFDTD_SCENE_WITH_WG -I src -c src/fdtd.cu -o $B/driver.o
$CXX -x c++ -DFDTD_SCENE_LINK_TUS -DFDTD_SCENE_WITH_BLOCH -I src -c src/fdtd.cu -o $B/driver_nowg.o
$CXX -c .github/ci/stub_scenes.cc -o $B/stub.o
g++ $B/wg.o $B/bloch.o $B/driver.o $B/stub.o -o $B/femtowave_cpu
g++ $B/bloch.o $B/driver_nowg.o $B/stub.o -o $B/femtowave_cpu_nowg
echo "== CLI: refusals"
expect2() { set +e; "$@" > $B/cli.log 2>&1; local r=$?; set -e; [ $r = 2 ] || { echo "  FAIL ($r): $*"; cat $B/cli.log; exit 1; }; echo "  ok   exit 2: $(head -1 $B/cli.log)"; }
expect2 $B/femtowave_cpu --scene waveguide --bogus 1
expect2 $B/femtowave_cpu --scene waveguide --direction +x
expect2 $B/femtowave_cpu_nowg --scene waveguide
echo "== the registered case and the reverse tests (four runs in parallel)"
for t in normal e_only h_sign k0_plain; do mkdir -p $B/r_$t; done
for t in normal e_only h_sign k0_plain; do
  if [ $t = normal ]; then ( cd $B/r_$t && ../femtowave_cpu --scene waveguide --out wg.dat > log.txt 2>&1 ) &
  else ( cd $B/r_$t && FDTD_WG_BUG=$t ../femtowave_cpu --scene waveguide --out wg.dat > log.txt 2>&1 ) & fi
done
wait
bad=0
echo "-- registered case"
grep -E '^\[WG\] (mode|time)' $B/r_normal/log.txt | sed 's/^/  /'
python3 tools/wg_gate.py $B/r_normal/wg.dat || bad=1
for c in e_only:W1 h_sign:W1 k0_plain:W3; do
  t=${c%%:*}; g=${c#*:}; echo "-- reverse: FDTD_WG_BUG=$t must fail $g"
  python3 tools/wg_gate.py $B/r_$t/wg.dat --expect-fail $g | grep -E 'reverse test|FAIL' || true
  python3 tools/wg_gate.py $B/r_$t/wg.dat --expect-fail $g > /dev/null || bad=1
done
[ $bad = 0 ] || { echo "waveguide scene checks FAILED"; exit 1; }
echo "waveguide scene checks passed"
