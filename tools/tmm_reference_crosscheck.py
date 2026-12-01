"""Regenerate the continuum reference comparison tables on the host."""

from contextlib import redirect_stdout
import io
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

import graded_lattice
import precision_1d
import tmm
from analytic_tmm import C0, drude_eps, tmm_slab
from o4gate import rt as lattice_rt
from tmm_oblique import stack
from tmm_reference import transfer_matrix_method


# Absolute bounds on dimensionless powers, fixed before the v3 run.
CONTINUUM_ATOL = 1e-12
PRINTED_ATOL = 1e-11  # The spectrum command rounds R and T to 11 significant digits.
SILICON_NATIVE_ATOL = 5e-3  # Includes the known vacuum-speed difference.
SILVER_NATIVE_ATOL = 5e-4
LATTICE_ATOL = 2.5e-3  # Includes lattice dispersion and interface discretization.
ISSUE_267_ATOL = 1e-3

ROOT = Path(__file__).resolve().parents[1]
C_REFERENCE = 3e8
SI_DRUDE = (11.68, 8.569993e13, 1.887530e13)
POLARIZATIONS = (("TE", "s"), ("TM", "p"))
CELL_M = 1e-9
FILM = [(199.5, 224.5, 2.25)]
COURANT = 0.5


def reference(f, eps, thickness, polarization="TE", angle=0, vacuum_speed=C0):
    """Return powers for nonmagnetic media at a specified vacuum phase speed."""
    n = [np.broadcast_to(np.sqrt(e + 0j), f.shape) for e in eps]
    z = [1 / index for index in n]
    # Keep the material evaluated at the physical frequency when matching phase.
    return transfer_matrix_method(thickness, n[1:-1], z[1:-1], f * (C_REFERENCE / vacuum_speed),
                                  (n[0], z[0]), (n[-1], z[-1]), angle, polarization)[:3]


def original_tm_mu_eq_NZ(angle, n_inc, n_sub):
    """Return the historical reflectance for one nonmagnetic interface."""
    n = np.array([n_inc, n_sub])
    z = 1 / n
    mu_inc, mu_sub = n * z
    kz_inc, kz_sub = np.sqrt(n**2 - (n_inc * np.sin(np.deg2rad(angle)))**2)
    # Superseded TM formula: it used mu=N*Z in place of epsilon=N/Z.
    r = (mu_sub * kz_inc - mu_inc * kz_sub) / (mu_inc * kz_sub + mu_sub * kz_inc)
    return abs(r)**2


def max_errors(actual, expected):
    return np.max(np.abs(np.asarray(actual) - expected), axis=-1)


def table(title, columns):
    print(f"\n### {title}\n")
    print("| " + " | ".join((*columns, "Gate")) + " |")
    print("| " + " | ".join("---" for _ in range(len(columns) + 1)) + " |")


def row(label, values, ok):
    verdict = "[OK]" if ok else "[FAIL]"
    cells = [label, *(f"{value:.12g}" for value in values), verdict]
    print("| " + " | ".join(cells) + " |")
    return bool(ok)


def within(errors, tol):
    return np.all(np.asarray(errors) <= tol)


def interface_rows():
    table("TM air-to-glass interface",
          ("Incidence", "Original R", "Delivered R", "Fresnel R", "Max absolute R/T error"))
    f = np.array([C0 / 600e-9])
    results = []
    for label, angle in (("Brewster", np.rad2deg(np.arctan(1.5))), ("60 degrees", 60)):
        delivered = reference(f, (1, 2.25), (), "TM", angle)
        exact = stack((1, 2.25), (), 2 * np.pi * f, 2 * np.pi * f / C0 * np.sin(np.deg2rad(angle)))
        errors = max_errors(delivered[:2], (exact["R_p"], exact["T_p"]))
        original = original_tm_mu_eq_NZ(angle, 1, 1.5)
        results.append(row(label, (original, delivered[0].item(), exact["R_p"].item(), max(errors)),
                           within(errors, CONTINUUM_ATOL)))
    return results


def normal_cli(f, thickness):
    # Use the same spectrum entry point as the command line, including its printed precision.
    args = ["spectrum", "--d-um", str(thickness / 1e-6), "--n", str(len(f)),
            "--fmin", str(f[0] / 1e12), "--fmax", str(f[-1] / 1e12),
            "--material-json", str(ROOT / "materials/si_drude.json")]
    output = io.StringIO()
    with redirect_stdout(output):
        rc = tmm.main(args)
    if rc != 0:
        raise RuntimeError(f"normal-incidence spectrum returned {rc}")
    return np.loadtxt(io.StringIO(output.getvalue()))[:, 1:3].T


def gate_cli(directory, f, powers, material, tol):
    spectra = directory / "spectra.dat"
    np.savetxt(spectra, np.column_stack((f / 1e12, *powers)))
    env = os.environ.copy()
    env.pop("TMM_JSON", None)
    if material is not None:
        env["TMM_JSON"] = str(material)
    result = subprocess.run([sys.executable, str(ROOT / "tools/tmm_gate.py"),
                             "tmm", str(spectra), str(tol)],
                            env=env, text=True, capture_output=True, check=False)
    match = re.search(r"max\|dR\| (\S+) +max\|dT\| (\S+)", result.stdout)
    if match is None or result.returncode not in (0, 1):
        return (np.nan, np.nan), False
    return tuple(map(float, match.groups())), result.returncode == 0


def part_a_rows():
    table("Example 2 Part A and normal-incidence films",
          ("Reference", "Native max abs dR", "Native max abs dT",
           "Phase-matched max abs dR", "Phase-matched max abs dT"))
    f = np.linspace(20, 40, 500) * 1e12
    d = 2.4e-6
    eps = drude_eps(f, *SI_DRUDE)
    native = [reference(f, (1, eps, 1), [d], pol, vacuum_speed=C_REFERENCE)[:2]
              for pol, _ in POLARIZATIONS]
    matched = [reference(f, (1, eps, 1), [d], pol)[:2] for pol, _ in POLARIZATIONS]

    results = []

    def compare(label, target, index=0, matched_tol=CONTINUUM_ATOL):
        delta_native = max_errors(target, native[index])
        delta_matched = max_errors(target, matched[index])
        results.append(row(label, (*delta_native, *delta_matched),
                           within(delta_native, SILICON_NATIVE_ATOL) and within(delta_matched, matched_tol)))

    compare("Airy slab", tmm_slab(f, eps, d)[:2])
    compare("Normal spectrum, printed rows", normal_cli(f, d), matched_tol=PRINTED_ATOL)

    with TemporaryDirectory() as temp:
        for label, filename in (("built-in Drude", None), ("Drude JSON", "si_drude.json"),
                                ("pole-residue JSON", "si_drude_pr.json")):
            material = ROOT / "materials" / filename if filename else None
            native_error, native_ok = gate_cli(Path(temp), f, native[0], material, SILICON_NATIVE_ATOL)
            matched_error, matched_ok = gate_cli(Path(temp), f, matched[0], material, CONTINUUM_ATOL)
            results.append(row(f"Normal comparison command, {label}", (*native_error, *matched_error),
                               native_ok and matched_ok))

    options = graded_lattice.opts(["--radius-um", "100", "--height-um", "2.4", "--nx", "8", "--ny", "8",
                                   "--dx-nm", "20", "--dy-nm", "20", "--dz-nm", "20",
                                   "--wp", str(SI_DRUDE[1]), "--gamma", str(SI_DRUDE[2])])
    compare("Graded-grid continuum evaluator", graded_lattice.tmm_rt(options, f))
    oblique = stack((1, eps, 1), [d], 2 * np.pi * f, 0)
    for index, (pol, mode) in enumerate(POLARIZATIONS):
        compare(f"Oblique continuum stack, {pol}", (oblique[f"R_{mode}"], oblique[f"T_{mode}"]), index)

    f = np.linspace(272.54, 999.31, 501) * 1e12
    d = 20e-9
    eps = drude_eps(f, 9.04603, 1.5779137936666154e16, 5e13)
    target = tmm_slab(f, eps, d)[:2]
    delta_native = max_errors(target, reference(f, (1, eps, 1), [d], vacuum_speed=C_REFERENCE)[:2])
    delta_matched = max_errors(target, reference(f, (1, eps, 1), [d])[:2])
    results.append(row("Example 18 silver Airy slab", (*delta_native, *delta_matched),
                       within(delta_native, SILVER_NATIVE_ATOL) and within(delta_matched, CONTINUUM_ATOL)))
    return results


def thin_film(w, kp):
    """Convert dimensionless cell units to SI at the same vacuum phase."""
    thickness = [(FILM[0][1] - FILM[0][0]) * CELL_M]
    eps = (1, FILM[0][2], 1)
    omega = w * C0 / CELL_M
    f = omega / (2 * np.pi)
    angles = np.rad2deg(np.arcsin(kp / w))
    continuum = stack(eps, thickness, omega, kp / CELL_M)
    powers = {
        pol: np.array([reference(np.array([fi]), eps, thickness, pol, angle)[:2]
                       for fi, angle in zip(f, angles)])[:, :, 0].T
        for pol, _ in POLARIZATIONS
    }
    return f, thickness[0], angles, continuum, powers


def part_b_rows():
    table("Example 2 Part B",
          ("Reference and polarization", "Nominal degrees", "Samples", "Max abs dR", "Max abs dT"))
    results = []
    grid = np.linspace(2 * np.pi / 100, 2 * np.pi / 40, 61)
    for nominal in (0, 30):
        kp = 2 * np.pi / 60 * np.sin(np.deg2rad(nominal))
        w = grid[kp / grid <= np.sin(np.deg2rad(50))]
        f, d, _, continuum, powers = thin_film(w, kp)
        for pol, mode in POLARIZATIONS:
            errors = max_errors(powers[pol], (continuum[f"R_{mode}"], continuum[f"T_{mode}"]))
            results.append(row(f"Oblique continuum stack, {pol}", (nominal, len(w), *errors),
                               within(errors, CONTINUUM_ATOL)))
            discrete = np.array([lattice_rt(mode, FILM, wi, kp, COURANT) for wi in w]).T
            errors = max_errors(powers[pol], discrete)
            results.append(row(f"Discrete lattice, {pol}", (nominal, len(w), *errors),
                               within(errors, LATTICE_ATOL)))
        if nominal == 0:
            for label, target in (("Airy slab", tmm_slab(f, FILM[0][2], d)[:2]),
                                  ("Scalar precision model", precision_1d.tmm(FILM[0][2], d / CELL_M,
                                                                            w / (2 * np.pi)))):
                errors = np.max([max_errors(actual, target) for actual in powers.values()], axis=0)
                results.append(row(f"{label}, TE/TM max", (nominal, len(w), *errors),
                                   within(errors, CONTINUUM_ATOL)))
    return results


def issue_267_rows():
    table("Issue #267 two-row fixture",
          ("Polarization", "omega per cell", "Angle (degrees)", "Continuum abs dR", "Continuum abs dT",
           "Lattice abs dR", "Lattice abs dT"))
    w = np.array([0.09, 0.10])
    kp = 0.05
    _, _, angles, continuum, powers = thin_film(w, kp)
    results = []
    for pol, mode in POLARIZATIONS:
        exact = np.array([continuum[f"R_{mode}"], continuum[f"T_{mode}"]])
        discrete = np.array([lattice_rt(mode, FILM, wi, kp, COURANT) for wi in w]).T
        continuum_errors = np.abs(powers[pol] - exact)
        lattice_errors = np.abs(powers[pol] - discrete)
        for i, wi in enumerate(w):
            errors = continuum_errors[:, i]
            gap = lattice_errors[:, i]
            results.append(row(pol, (wi, angles[i], *errors, *gap),
                               within(errors, CONTINUUM_ATOL) and within(gap, ISSUE_267_ATOL)))
    return results


def total_internal_reflection_rows():
    table("Lossless slab with total internal reflection", ("Polarization", "R", "T", "A"))
    results = []
    for pol, _ in POLARIZATIONS:
        powers = reference(np.array([C0 / 600e-9]), (2.25, 0.5**2, 0.625**2), [300e-9], pol, 30)
        values = [power.item() for power in powers]
        results.append(row(pol, values, within(np.abs(np.subtract(values, (1, 0, 0))), CONTINUUM_ATOL)))
    return results


def main():
    results = (interface_rows() + part_a_rows() + part_b_rows()
               + issue_267_rows() + total_internal_reflection_rows())
    passed = sum(results)
    print(f"\n{'[OK]' if all(results) else '[FAIL]'} TMM_CROSSCHECK {passed}/{len(results)} rows passed")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
