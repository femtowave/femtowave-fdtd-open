#!/usr/bin/env bash
# CI (no GPU): build femtowave's pbc-oblique scene and the driver on the CPU and run the physics checks that do not need
# a GPU. The per-cell code is the same source the GPU runs (it is __host__ __device__); jobs 385 and 419 showed the CPU
# fp64 build equals the GPU fp64 build to 1e-13.
set -eu
cd "$(dirname "$0")/../.."
export PYTHON=${PYTHON:-python3}
bash tools/preflight.sh cpu
mkdir -p ci_bin
echo "== unit test: slot order (x, z, y) <-> physical frame (src/storage_frame.hpp), host-only"
g++ -O2 -std=c++17 -ffp-contract=off -Wall -I src tests/unit/storage_frame_test.cc -o ci_bin/storage_frame_test
ci_bin/storage_frame_test > ci_bin/storage_frame_test.log || { cat ci_bin/storage_frame_test.log; exit 1; }
tail -1 ci_bin/storage_frame_test.log
echo "== unit test: open-space flags -> positional arguments (src/open_flags.hpp), host-only"
g++ -O2 -std=c++17 -Wall -I src tests/unit/open_flags_test.cc -o ci_bin/open_flags_test
ci_bin/open_flags_test > ci_bin/open_flags_test.log || { cat ci_bin/open_flags_test.log; exit 1; }
tail -1 ci_bin/open_flags_test.log
echo "== reverse test: the same unit test built with the det(P) sign dropped (FDTD_STORAGE_FRAME_BUG_SIGN) must fail"
g++ -O2 -std=c++17 -ffp-contract=off -DFDTD_STORAGE_FRAME_BUG_SIGN -I src tests/unit/storage_frame_test.cc -o ci_bin/storage_frame_bug
set +e; ci_bin/storage_frame_bug > ci_bin/storage_frame_bug.log; r=$?; set -e
[ $r = 1 ] || { echo "the storage-frame reverse test did not bite (rc $r)"; exit 1; }
echo "  ok   $(grep -c '^  FAIL' ci_bin/storage_frame_bug.log) checks fail with the sign dropped"
g++ -O2 -std=c++17 -x c++ -DFDTD_SCENE_NO_MAIN -c src/scene_pbc_oblique.cu -o ci_bin/bloch.o
g++ -O2 -std=c++17 -x c++ -DFDTD_SCENE_LINK_TUS -DFDTD_SCENE_WITH_BLOCH -c src/fdtd.cu -o ci_bin/driver.o
g++ -O2 -std=c++17 -c .github/ci/stub_scenes.cc -o ci_bin/stub.o
g++ ci_bin/bloch.o ci_bin/driver.o ci_bin/stub.o -o ci_bin/femtowave_cpu
FW=$PWD/ci_bin/femtowave_cpu
echo "== CLI: unknown scene must exit 2"
set +e; $FW --scene bogus >/dev/null 2>&1; r=$?; set -e; [ $r = 2 ] || { echo "unknown scene exit $r"; exit 1; }
echo "== example 2, part b (lossless film, 0 and 30 degrees, s and p) vs the exact discrete TMM"
FW=$FW OUT=$PWD/ci_bin/ex2 examples/registered/02_thin_film_RTA/run.sh b
echo "== reverse test: a wrong Bloch phase (x1.02) must fail the same 1e-2 ruler used in job 386"
FDTD_BLOCH_BUG_PHASE=1.02 $FW --scene pbc-oblique --nx 2 --ny 2 --nz 400 --layer 199.5 224.5 2.25 --taper 0.5 --deg 30 --pol s \
    --steps 16000 --out ci_bin/tooth.dat > ci_bin/tooth.log 2>&1
set +e; "$PYTHON" tools/o4gate.py dtmm ci_bin/tooth.dat s 50 1e-2 199.5,224.5,2.25; r=$?; set -e
[ $r = 1 ] || { echo "the reverse test did not bite (rc $r)"; exit 1; }
echo "== pbc-oblique order-resolved monitor: Parseval identity, propagating orders vs plane, reverse (tests/host/check_oblique_orders.py)"
"$PYTHON" tests/host/check_oblique_orders.py "$FW" ci_bin/orders
echo "== src/ffloat.hpp: error-free transformations exact, float-float within 2^-44 (tests/host/test_ffloat.cpp)"
g++ -O2 -std=c++17 -ffp-contract=off -Wall -Wextra -Werror -I src tests/host/test_ffloat.cpp -o ci_bin/test_ffloat
ci_bin/test_ffloat
echo "== reverse test: two_sum without its error term (-DFF_BUG_TWOSUM) must fail"
g++ -O2 -std=c++17 -ffp-contract=off -DFF_BUG_TWOSUM -I src tests/host/test_ffloat.cpp -o ci_bin/test_ffloat_bug
set +e; ci_bin/test_ffloat_bug > ci_bin/test_ffloat_bug.log 2>&1; r=$?; set -e
[ $r = 1 ] || { echo "the float-float reverse test did not bite (rc $r)"; exit 1; }
echo "== oblique pair seam adjoint and signed ghost locations"
g++ -O2 -std=c++17 -ffp-contract=off -Wall -Wextra -Werror -I src tests/host/test_oblique_seam.cpp -o ci_bin/test_oblique_seam
ci_bin/test_oblique_seam
set +e; ci_bin/test_oblique_seam --reverse > ci_bin/test_oblique_reverse.log; r=$?; set -e
[ $r = 1 ] || { echo "the oblique seam sign reverse did not bite (rc $r)"; exit 1; }
echo "[OK] Host seam sign reverse rejected"
echo "== oblique pair CPU build with explicit replay dt, compared with discrete TMM"
FDTD_OBLIQUE_CORE=new "$FW" --scene pbc-oblique --monitor plane --nx 2 --ny 2 --nz 400 \
    --layer 199.5 224.5 2.25 --taper 0.5 --courant 0.47 --deg 30 --pol s \
    --steps 16000 --out ci_bin/oblique_pair.dat > ci_bin/oblique_pair.log 2>&1
grep -q '^# dt_code=.* dt_field_code=.* dt_SI_s=' ci_bin/oblique_pair.dat
"$PYTHON" tools/o4gate.py dtmm ci_bin/oblique_pair.dat s 50 1e-4 199.5,224.5,2.25
for mode in orders order0; do
    set +e; FDTD_OBLIQUE_CORE=new "$FW" --scene pbc-oblique --monitor "$mode" > ci_bin/oblique_monitor.log 2>&1; r=$?; set -e
    [ "$r" = 1 ] && grep -q 'supports only --monitor plane' ci_bin/oblique_monitor.log ||
        { echo "oblique pair did not reject monitor $mode"; exit 1; }
done
echo "[OK] Host pair CPU replay and monitor refusals"
echo "== O3 interface-anchor planner (host): unit tests, legacy film fill"
bash .github/ci/o3_anchor_checks.sh > ci_bin/o3_anchor_checks.log 2>&1 || { tail -20 ci_bin/o3_anchor_checks.log; echo "O3 anchor host checks failed"; exit 1; }
tail -1 ci_bin/o3_anchor_checks.log
# The private checkout verifies the optional build and the plain source boundary.
if [ -f .github/ci/tb_build_checks.sh ]; then
    bash .github/ci/tb_build_checks.sh
fi
echo "CPU checks passed"
