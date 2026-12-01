#!/usr/bin/env bash
# CI (no GPU): the waveguide scene's CPML psi arrays are stored only in the PML slabs (PR #135). The per-cell code is
# shared by the CPU and GPU builds, so the CPU build is compared byte for byte with the same scene from origin/main on
# a reduced case, in fp64 and fp32; then the deliberate error FDTD_WG_BUG=psi_slab (slab one cell too narrow) must
# change the data rows. Registered before the first run (2026-11-21); the GPU byte comparison is tools/gpu_jobs/wg_gate.
set -u
cd "$(dirname "$0")/../.."
B=ci_bin/wgpsi; mkdir -p $B
git show origin/main:src/scene_waveguide.cu > $B/wg_main.cu 2>/dev/null || git show main:src/scene_waveguide.cu > $B/wg_main.cu 2>/dev/null || { echo "SKIPPED: main's src/scene_waveguide.cu not available (shallow checkout?)"; exit 2; }
CXX="g++ -O2 -std=c++17"
for v in main new; do src=$B/wg_main.cu; [ $v = new ] && src=src/scene_waveguide.cu
  $CXX -x c++ -I src $src -o $B/wg64_$v || exit 2; $CXX -x c++ -DFDTD_USE_FLOAT -I src $src -o $B/wg32_$v || exit 2; done
A="--dx-um 0.02 --lambda-um 1.55 --wg-height-um 0.22 --n-core 3.48 --n-clad 1.444 --nx 60 --ny 50 --nz 80 --pml 12 --pml-smax 2.2 --courant 0.5 --steps 400 --bandwidth 0.05 --src-k 30 --mon-k 20,50 --wg-width-um 0.50"
bad=0
for b in 64 32; do for v in main new; do $B/wg${b}_$v $A --out $B/out_${b}_$v.dat > $B/log_${b}_$v.txt 2>&1 || { echo "FAIL: run fp$b $v"; bad=1; }; done
  if cmp -s $B/out_${b}_main.dat $B/out_${b}_new.dat; then echo "[OK] fp$b CPU output byte-identical to main ($(wc -c < $B/out_${b}_new.dat) bytes)"; else echo "[FAIL] fp$b CPU output differs from main"; bad=1; fi; done
FDTD_WG_BUG=psi_slab $B/wg64_new $A --out $B/out_bug.dat > $B/log_bug.txt 2>&1 || { echo "FAIL: psi_slab run"; bad=1; }
if grep -v '^#' $B/out_64_new.dat | cmp -s - <(grep -v '^#' $B/out_bug.dat); then echo "[FAIL] reverse test psi_slab: data rows identical (the slab map is not exercised)"; bad=1; else echo "[OK] reverse test psi_slab: data rows differ"; fi
[ $bad = 0 ] && echo "wg psi checks passed"; exit $bad
