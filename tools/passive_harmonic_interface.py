#!/usr/bin/env python3
"""Host preflight for a causal diagonal metal/vacuum interface trial.

This is the exact harmonic normal and arithmetic tangential mixture of the
built-in Drude model, blended by the squared surface-normal projection.
It is deliberately distinct from Fan et al.'s magnitude-weighted D-VP-EP.
No FDTD result is implied by the material-only checks here.
"""

import argparse

import numpy as np


C = 299792458.0
EPS_INF = 9.04603
WP = 1.5779137936666154e16
GAMMA = 5.0e13


def drude(omega):
    return EPS_INF - WP**2 / (omega * (omega + 1j * GAMMA))


def exact_effective(omega, fraction, normal_square):
    metal = drude(omega)
    tangential = (1 - fraction) + fraction * metal
    normal = metal / (fraction + (1 - fraction) * metal)
    return normal_square * normal + (1 - normal_square) * tangential


def pole_residue(fraction, normal_square):
    """Return eps_inf and solver-convention (a,c) half-poles in rad/s.

    The solver uses eps(w)=eps_inf-sum[c/(i*w+a)+conj(c)/(i*w+conj(a))].
    Interior fractions use two real Drude poles and one complex normal pair.
    """
    if not 0 < fraction < 1 or not 0 <= normal_square <= 1:
        raise ValueError("fraction must be interior and normal_square in [0,1]")
    a = fraction + (1 - fraction) * EPS_INF
    eps_normal_inf = EPS_INF / a
    eps_tangent_inf = (1 - fraction) + fraction * EPS_INF
    eps_inf = normal_square * eps_normal_inf + (1-normal_square) * eps_tangent_inf
    strength = (1-normal_square) * fraction * WP**2 / (2*GAMMA)
    omega0_sq = (1-fraction) * WP**2/a - GAMMA**2/4
    if omega0_sq <= 0:
        raise ValueError("fraction too close to one for a complex normal pair")
    omega0 = np.sqrt(omega0_sq)
    k = normal_square * fraction * WP**2 / a**2
    poles = np.array([-GAMMA+0j, 0+0j, -GAMMA/2-1j*omega0])
    residues = np.array([-strength+0j, strength+0j,
                         1j*k/(2*omega0)])
    return float(eps_inf), poles, residues


def ccp_response(omega, eps_inf, poles, residues):
    s = 1j*np.asarray(omega)
    result = np.full_like(s, eps_inf, dtype=complex)
    for pole, residue in zip(poles, residues):
        result -= residue/(s+pole) + residue.conjugate()/(s+pole.conjugate())
    return result


def local_step_matrix(eps_inf, poles, residues, dt):
    """Centered-Q material substep with zero curl H, retyped from the solver."""
    alpha = (1 + poles*dt/2)/(1 - poles*dt/2)
    beta = (residues*dt/2)/(1 - poles*dt/2)
    den = eps_inf + 2*np.sum(beta.real)

    def step(state):
        e, qr0, qr1, qr2, qi2 = state
        q = np.array([qr0+0j, qr1+0j, qr2+1j*qi2])
        qstar = alpha*q + beta*e
        enew = (eps_inf*e + 2*np.sum(q.real)
                - 2*np.sum(qstar.real))/den
        qnew = alpha*q + beta*(e+enew)
        return np.r_[enew, qnew[0].real, qnew[1].real,
                     qnew[2].real, qnew[2].imag]

    matrix = np.column_stack([step(np.eye(5)[index]) for index in range(5)])
    return matrix, float(den)


def yee_1d_step_matrix(fraction, normal_square, dx, cells=8):
    """Periodic 1D Yee+ADE map: bulk metal, one mixed cell, and vacuum.

    The second periodic interface is left as a staircase. This screen tests
    one coupled field/material stencil, not all 3D sphere modes.
    """
    if cells < 6 or cells % 2:
        raise ValueError("even cells >= 6 required")
    dt = 0.5*dx/C
    eps = np.ones(cells)
    pole = np.zeros((cells, 3), dtype=complex)
    residue = np.zeros((cells, 3), dtype=complex)
    for j in range(cells//2):
        eps[j] = EPS_INF
        value = WP**2/(2*GAMMA)
        pole[j] = [-GAMMA, 0, -GAMMA]
        residue[j] = [-value, value, 0]
    eps[cells//2], pole[cells//2], residue[cells//2] = pole_residue(
        fraction, normal_square)
    pole[cells//2+1:] = -GAMMA
    alpha = (1+pole*dt/2)/(1-pole*dt/2)
    beta = (residue*dt/2)/(1-pole*dt/2)
    denominator = eps+2*np.sum(beta.real, axis=1)
    if np.min(denominator) <= 0:
        raise AssertionError("nonpositive Yee cell denominator")
    size = 8*cells

    def step(state):
        e = state[:cells]
        h = state[cells:2*cells]
        qr = state[2*cells:5*cells].reshape(cells, 3)
        qi = state[5*cells:].reshape(cells, 3)
        q = qr+1j*qi
        qstar = alpha*q+beta*e[:, None]
        curl = -0.5*(h-np.roll(h, 1))
        enew = (eps*e + 2*np.sum(q.real-qstar.real, axis=1)
                + curl)/denominator
        qnew = alpha*q+beta*(e+enew)[:, None]
        hnew = h-0.5*(np.roll(enew, -1)-enew)
        return np.r_[enew, hnew, qnew.real.ravel(), qnew.imag.ravel()]

    return np.column_stack([step(np.eye(size)[j]) for j in range(size)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fraction-step", type=float, default=1/64)
    args = parser.parse_args()
    fractions = np.arange(args.fraction_step, 1, args.fraction_step)
    normals = np.linspace(0, 1, 21)
    lam = np.linspace(250, 1100, 851)
    omega = 2*np.pi*C/(lam*1e-9)
    max_relative = 0.
    min_loss = np.inf
    min_den = np.inf
    max_eigen = 0.
    max_yee_eigen = 0.
    for fraction in fractions:
        for normal_square in normals:
            eps_inf, poles, residues = pole_residue(fraction, normal_square)
            exact = exact_effective(omega, fraction, normal_square)
            fitted = ccp_response(omega, eps_inf, poles, residues)
            max_relative = max(max_relative, float(np.max(
                np.abs(fitted-exact)/np.maximum(1, np.abs(exact)))))
            min_loss = min(min_loss, float(np.min(fitted.imag)))
            for dx in (1e-9, 0.5e-9):
                matrix, den = local_step_matrix(eps_inf, poles, residues,
                                                0.5*dx/C)
                min_den = min(min_den, den)
                max_eigen = max(max_eigen, float(np.max(
                    np.abs(np.linalg.eigvals(matrix)))))
    for fraction in (0.1, 0.5, 0.9):
        for normal_square in (0., 0.25, 0.5, 0.75, 1.):
            matrix = yee_1d_step_matrix(fraction, normal_square, 1e-9)
            max_yee_eigen = max(max_yee_eigen, float(np.max(
                np.abs(np.linalg.eigvals(matrix)))))
    print(f"fractions={len(fractions)} normals={len(normals)} "
          f"max_relative_response_error={max_relative:.9g} "
          f"min_loss={min_loss:.9g} min_denE={min_den:.9g} "
          f"max_local_eigen_modulus={max_eigen:.9g} "
          f"max_1d_yee_eigen_modulus={max_yee_eigen:.9g}")
    passed = (max_relative <= 1e-10 and min_loss >= -1e-10
              and min_den > 0 and max_eigen <= 1+1e-8
              and max_yee_eigen <= 1+1e-8)
    print("GATE_PASSIVE_HARMONIC_MATERIAL " + ("PASS" if passed else "FAIL"))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
