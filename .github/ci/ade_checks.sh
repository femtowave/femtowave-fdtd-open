#!/usr/bin/env bash
# CI (no GPU): unit test of the centered-Q (Tustin) dispersion update, host only (item B8).
# tests/unit/ade_dispersion_test.cc re-types the per-cell recurrence of both scenes (open space: fused and unfused
# kernels, real and complex branch; PBC: path A and path B) and drives it with a harmonic curl input in fp64 and in
# fp32 storage / arithmetic. It measures eps_d(w) = (dt/eps0) U / ((z-1) E) and requires: the kernels equal the
# Tustin map of the JSON eps(w) to round-off, the two scenes agree, eps_d - eps_c converges at second order in dt,
# the loss sign is right. Materials: si_drude, si_drude_pr, si_lorentz, Ag_Drude_1P, Ag_JC1972_5P, Ag_SCP_M3.
# Reverse tests: the same program built with each of four deliberate errors must exit 1.
set -eu
cd "$(dirname "$0")/../.."
mkdir -p ci_bin
CXX="g++ -O2 -std=c++17 -ffp-contract=off -Wall -I src"
echo "== ADE unit test (tests/unit/ade_dispersion_test.cc)"
$CXX tests/unit/ade_dispersion_test.cc -o ci_bin/ade_dispersion_test
ci_bin/ade_dispersion_test materials > ci_bin/ade_dispersion_test.log || { cat ci_bin/ade_dispersion_test.log; exit 1; }
sed -n '/^summary/,$p' ci_bin/ade_dispersion_test.log
grep -E 'observed order|Froehlich|continuous .* nm, discrete' ci_bin/ade_dispersion_test.log
echo "== reverse tests: each deliberate error must make the unit test exit 1"
for b in 1:"beta sign flipped" 2:"Tustin 1/2 dropped" 3:"open space 2 Re -> Re" 4:"PBC g without the factor 2"; do
  n=${b%%:*}; what=${b#*:}
  $CXX -DFDTD_ADE_BUG=$n tests/unit/ade_dispersion_test.cc -o ci_bin/ade_bug$n
  set +e; ci_bin/ade_bug$n materials > ci_bin/ade_bug$n.log 2>&1; r=$?; set -e
  [ $r = 1 ] || { echo "reverse test $n ($what) did not bite (rc $r)"; tail -20 ci_bin/ade_bug$n.log; exit 1; }
  echo "  ok   bug $n ($what): $(grep -c '^  \[FAIL\]' ci_bin/ade_bug$n.log) summary/order checks fail"
done
echo "== shared CCPR parity and loss sign checks"
$CXX tests/unit/ccpr_test.cc -o ci_bin/ccpr_test
ci_bin/ccpr_test materials
set +e; ci_bin/ccpr_test materials --reverse-loss > ci_bin/ccpr_reverse_loss.log 2>&1; r=$?; set -e
[ "$r" = 1 ] && grep -q '^\[FAIL\] discrete loss sign:' ci_bin/ccpr_reverse_loss.log || {
  echo "CCPR reverse loss check did not bite (rc $r)"
  cat ci_bin/ccpr_reverse_loss.log
  exit 1
}
echo "  ok   reversed loss: $(cat ci_bin/ccpr_reverse_loss.log)"
echo "== passive harmonic interface host checks"
python3 -m unittest tests.host.test_passive_harmonic_interface tests.host.test_sphere_interface_geometry
echo "ADE checks passed"
