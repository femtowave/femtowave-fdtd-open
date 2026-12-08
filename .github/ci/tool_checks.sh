#!/usr/bin/env bash
# CI (no GPU): the analytic reference tools check themselves, and the shipped golden outputs still agree with them.
set -euo pipefail
cd "$(dirname "$0")/../.."

echo "== manual-contract verifier: wrong-guard, crash, fallback and missing-family negative controls"
bash .github/ci/manual_contract_checks.sh
echo "== registered periodic-cylinder quick geometry"; python3 tools/check_fig_geometry.py
echo "== tools/mie.py selftest (textbook value, lossless, Rayleigh)"; python3 tools/mie.py selftest
echo "== golden open-space outputs vs Mie (the tolerances of example 1)"
python3 tools/mie.py compare tests/golden_openspace/dielectric_r40_g140.dat --r-nm 40 --eps 2.25 --tol-rel 0.03
python3 tools/mie.py compare tests/golden_openspace/drude_r40_g140_long.dat --r-nm 40 --drude 9.04603 1.5779137936666154e16 5.0e13 --tol-rel 0.102 --tol-sca 0.211
echo "== reverse test: a 44 nm Mie reference must not match the 40 nm sphere"
python3 tools/mie.py compare tests/golden_openspace/dielectric_r40_g140.dat --r-nm 44 --eps 2.25 --tol-rel 0.03 --must-exceed
echo "== tools/mie_coated.py selftest (core = shell, core -> 0, shell -> 0 against mie.py; quasistatic coated sphere)"
python3 tools/mie_coated.py selftest
D="9.04603 1.5779137936666154e16 5.0e13"
echo "== mie_coated with core = shell must accept the golden Drude sphere at the tolerances of example 1"
python3 tools/mie_coated.py compare tests/golden_openspace/drude_r40_g140_long.dat --a-nm 25 --b-nm 40 --core-drude $D --shell-drude $D --tol-rel 0.102 --tol-sca 0.211
echo "== reverse test: a glass-core (25 nm) coated sphere must not match the solid Drude sphere"
python3 tools/mie_coated.py compare tests/golden_openspace/drude_r40_g140_long.dat --a-nm 25 --b-nm 40 --core-eps 2.25 --shell-drude $D --tol-rel 0.102 --tol-sca 0.211 --must-exceed
echo "== tools/tmm.py: the doc 66 film at 20, 30, 40 THz"
python3 tools/tmm.py spectrum --d-um 2.4 --material-json materials/si_drude.json --n 3 | python3 -c "
import sys, numpy as np
d = np.loadtxt(sys.stdin); ref = np.array([[0.10361588865, 0.86216455725], [0.66638386668, 0.32840719378], [0.40183001791, 0.59223078030]])
e = np.abs(d[:, 1:3] - ref).max(); ok = e < 1e-9
print('%s Drude film reference: max diff vs recorded values %.2e' % ('[OK]' if ok else '[FAIL]', e))
sys.exit(0 if ok else 1)"
echo "== normal-incidence spectrum, scalar near-zero permittivity, and nonfinite rejection"
python3 tests/host/test_tmm_spectrum.py
echo "== continuum TMM reference (registered analytic cases)"
python3 tests/host/test_tmm_reference.py
echo '== continuum TMM reference (cross-check tables)'
python3 tools/tmm_reference_crosscheck.py
echo "== tools/tmm_oblique.py selftest (Fresnel, Brewster, slab TMM, Abeles matrices, R+T=1; reverse cases)"; python3 tools/tmm_oblique.py selftest
python3 tests/host/test_tmm_oblique_critical.py
python3 tests/host/test_tmm_oblique_absorbing.py
echo "== tools/rcwa1d.py selftest (flat limit vs tmm_oblique, R+T=1, convergence; reverse cases)"; python3 tools/rcwa1d.py selftest
echo "== tools/o4gate.py: signed per-row angles in dtmm, pair, and cons (synthetic and reverse cases)"
python3 tools/test_o4gate_angles.py
echo "== tools/o4gate.py: discrete TMM at general azimuth"
python3 tests/host/test_o4gate_azimuth.py
echo "== fixed-angle oblique sweeps: TMM accuracy, refinement, and wrong-angle reverse"
python3 tests/host/test_bragg_spectrum.py
echo "== material files"; python3 tools/check_material_json.py --selftest materials/
echo "== web editor material library matches materials/"; python3 tools/editor_materials.py --check
python3 tests/host/test_material_cli.py
echo "== check_material_json.eps_of vs tools/mie.py on every material file; the pre-#84 sign must fail (issue #84)"
python3 tests/host/test_material_sign.py
echo "== tools/flux_edge_check.py: flux-box edge weight (Poynting balance, doc g4) and the near-to-far-field transform (doc ff)"
python3 tools/flux_edge_check.py
echo "== tools/mie_band_metrics.py: RMS-only default and resonance profile (issue #36 reverse cases included)"
python3 tests/host/test_mie_band_metrics.py
echo "== landing hero: complex Yee co-location and matched incident normalisation"
echo "== tools/autostop_model.py: physical stop rule (stored energy), passivity, reverse test (docs/autostop.md)"
.github/ci/autostop_checks.sh
echo "== limitations provenance and negative cases"
if [[ -e tools/audit_limitations_provenance.py ]]; then
    python3 -B tools/audit_limitations_provenance.py
    python3 -B tests/host/test_audit_limitations_provenance.py
else
    echo "[info] limitations provenance audit absent (private export exclusion)"
fi
echo "tool checks passed"
