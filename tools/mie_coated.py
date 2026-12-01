#!/usr/bin/env python3
"""mie_coated.py -- analytic reference for a coated sphere (core radius a, shell radius b) in a homogeneous background.

Aden & Kerker coefficients in the notation of Bohren & Huffman section 8.1 (eqs. 8.2), evaluated directly with
spherical Bessel functions of complex argument (scipy.special); exp(-i w t) convention, Im eps > 0 for loss. It calls
no femtowave code (a reference that shares code with the solver cannot catch a solver error); from tools/mie.py it
uses only drude_eps, eps_from_json and the homogeneous-sphere routine for the self-test limits.
Direct evaluation (no logarithmic-derivative recursion) is adequate for the small, moderately absorbing particles of
the examples (x = k b of order 1); selftest checks it in that range.

Command line:
    mie_coated.py selftest                               # the four checks below; exit 0 if all pass
    mie_coated.py spectrum --a-nm 25 --b-nm 40 CORE SHELL --lmin 300 --lmax 900 --n 50     > coated.dat
    mie_coated.py compare FDTD_SPECTRA.dat --a-nm 25 --b-nm 40 CORE SHELL [--tol-rel T [--tol-sca S]] [--must-exceed]
      CORE / SHELL: --core-eps E | --core-drude EPS_INF WP GAMMA | --core-material-json F, and the same with --shell-.
      Efficiencies are cross-section / (pi b^2), the open-space scene's convention with radius = b.
      compare: as tools/mie.py compare (max|dEXT|/max(Qext), max|dSCA|/max(Qsca) on the FDTD's own wavelengths, EXT peak
      positions; exit 0 within tolerance, 1 if not, 2 if it cannot judge). Always quote nfreq with these numbers.
"""
import os, sys
import numpy as np
from scipy.special import spherical_jn, spherical_yn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mie import C0, drude_eps, eps_from_json, mie  # noqa: E402


def _psi(n, z):  # Riccati-Bessel psi_n(z) = z j_n(z) and its derivative
    j = spherical_jn(n, z); jp = spherical_jn(n, z, derivative=True)
    return z * j, j + z * jp


def _chi(n, z):  # chi_n(z) = -z y_n(z) (Bohren & Huffman) and its derivative
    y = spherical_yn(n, z); yp = spherical_yn(n, z, derivative=True)
    return -z * y, -(y + z * yp)


def coated(m1, m2, x, y, nmax=None):
    """m1 core, m2 shell refractive index relative to the background; x = k a, y = k b (k in the background).
    Returns Qext, Qsca, Qabs (cross-section / (pi b^2))."""
    if nmax is None:
        nmax = int(np.ceil(y + 4 * y ** (1 / 3) + 2)) + 15
    Qext = 0.0; Qsca = 0.0
    for n in range(1, nmax + 1):
        p1, p1p = _psi(n, m1 * x)
        p2, p2p = _psi(n, m2 * x); c2, c2p = _chi(n, m2 * x)
        A = (m2 * p2 * p1p - m1 * p2p * p1) / (m2 * c2 * p1p - m1 * c2p * p1)
        B = (m2 * p1 * p2p - m1 * p2 * p1p) / (m2 * c2p * p1 - m1 * p1p * c2)
        py, pyp = _psi(n, y); cy, cyp = _chi(n, y)
        xi, xip = py - 1j * cy, pyp - 1j * cyp
        q, qp = _psi(n, m2 * y); r, rp = _chi(n, m2 * y)
        a = (py * (qp - A * rp) - m2 * pyp * (q - A * r)) / (xi * (qp - A * rp) - m2 * xip * (q - A * r))
        b = (m2 * py * (qp - B * rp) - pyp * (q - B * r)) / (m2 * xi * (qp - B * rp) - xip * (q - B * r))
        Qext += (2 * n + 1) * np.real(a + b)
        Qsca += (2 * n + 1) * (abs(a) ** 2 + abs(b) ** 2)
    Qext *= 2 / y ** 2; Qsca *= 2 / y ** 2
    return Qext, Qsca, Qext - Qsca


def coated_spectrum(lam_nm, a_nm, b_nm, eps_core, eps_shell, eps_bg=1.0):
    lam_nm = np.asarray(lam_nm, dtype=float)
    ec = np.broadcast_to(np.asarray(eps_core, dtype=complex), lam_nm.shape)
    es = np.broadcast_to(np.asarray(eps_shell, dtype=complex), lam_nm.shape)
    nb = np.sqrt(eps_bg + 0j); out = np.empty((len(lam_nm), 3))
    for i, lam in enumerate(lam_nm):
        k = 2 * np.pi * nb.real / lam
        out[i] = coated(np.sqrt(ec[i] + 0j) / nb, np.sqrt(es[i] + 0j) / nb, k * a_nm, k * b_nm)
    return out[:, 0], out[:, 1], out[:, 2]


def selftest():
    ok = True
    rel = lambda u, v: max(abs(p - q) / abs(q) for p, q in zip(u[:2], v[:2]))   # Qext, Qsca (Qabs = their difference)
    cases = [(1.5 + 0j, 0.84), (0.3 + 3.0j, 0.84), (2.9 + 0.05j, 1.6)]   # dielectric, metal-like, high index
    # 1. core = shell material: the homogeneous sphere of radius b (tools/mie.py)
    e1 = max(rel(coated(m, m, 0.6 * y, y), mie(m, y)) for m, y in cases)
    t = e1 < 1e-9; ok &= t; print('  [%s] core = shell: max rel. difference to mie.py %.1e (< 1e-9)' % ('OK' if t else 'FAIL', e1))
    # 2. vanishing core: the homogeneous shell-material sphere
    e2 = max(rel(coated(1.5 + 0j, m, 1e-6 * y, y), mie(m, y)) for m, y in cases)
    t = e2 < 1e-9; ok &= t; print('  [%s] core radius -> 0: max rel. difference to mie.py %.1e (< 1e-9)' % ('OK' if t else 'FAIL', e2))
    # 3. vanishing shell: the homogeneous core-material sphere
    e3 = max(rel(coated(m, 1.5 + 0j, y, y), mie(m, y)) for m, y in cases)
    t = e3 < 1e-9; ok &= t; print('  [%s] shell thickness -> 0: max rel. difference to mie.py %.1e (< 1e-9)' % ('OK' if t else 'FAIL', e3))
    # 4. quasistatic limit: polarizability of a coated sphere (Bohren & Huffman eq. 5.36), f = (a/b)^3
    ec, es, y, f = 2.25 + 0j, -2.0 + 0.4j, 0.01, (25 / 40) ** 3
    al = ((es - 1) * (ec + 2 * es) + f * (ec - es) * (1 + 2 * es)) / ((es + 2) * (ec + 2 * es) + 2 * f * (es - 1) * (ec - es))
    Qe, Qs, Qa = coated(np.sqrt(ec), np.sqrt(es), (25 / 40) * y, y)
    e4 = max(abs(Qs / (8 / 3 * y ** 4 * abs(al) ** 2) - 1), abs(Qa / (4 * y * al.imag) - 1))
    t = e4 < 1e-3; ok &= t; print('  [%s] quasistatic coated sphere y=0.01: Qsca, Qabs vs eq. 5.36, max rel. %.1e (< 1e-3)' % ('OK' if t else 'FAIL', e4))
    return ok


def _eps(args, p, w):
    if f'--{p}-eps' in args:
        return np.full(w.shape, complex(args[args.index(f'--{p}-eps') + 1]))
    if f'--{p}-drude' in args:
        i = args.index(f'--{p}-drude'); ei, wp, g = (float(s) for s in args[i + 1:i + 4]); return drude_eps(w, ei, wp, g)
    if f'--{p}-material-json' in args:
        return eps_from_json(args[args.index(f'--{p}-material-json') + 1], w)
    raise ValueError(f'give --{p}-eps, --{p}-drude or --{p}-material-json')


def _opt(args, k, d):
    return type(d)(args[args.index(k) + 1]) if k in args else d


def main(a):
    if not a or a[0] in ('-h', '--help'):
        print(__doc__); return 0
    if a[0] == 'selftest':
        return 0 if selftest() else 1
    ra, rb = _opt(a, '--a-nm', 25.0), _opt(a, '--b-nm', 40.0)
    mat = lambda lam: [_eps(a, p, 2 * np.pi * C0 / (np.asarray(lam, dtype=float) * 1e-9)) for p in ('core', 'shell')]
    if a[0] == 'spectrum':
        lam = np.linspace(_opt(a, '--lmin', 300.0), _opt(a, '--lmax', 900.0), _opt(a, '--n', 50))
        Qe, Qs, Qa = coated_spectrum(lam, ra, rb, *mat(lam))
        print('# lambda_nm  Qext  Qabs  Qsca   (coated sphere, a = %g nm, b = %g nm)' % (ra, rb))
        for row in zip(lam, Qe, Qa, Qs):
            print('%.10e %.10e %.10e %.10e' % row)
        return 0
    if a[0] == 'compare':
        try:
            d = np.loadtxt(a[1], comments='#')
            lam = d[:, 0]; Qe, Qs, Qa = coated_spectrum(lam, ra, rb, *mat(lam))
            eE = np.max(np.abs(d[:, 1] - Qe)) / np.max(Qe); eS = np.max(np.abs(d[:, 3] - Qs)) / np.max(Qs)
            if not (np.isfinite(eE) and np.isfinite(eS)):
                raise ValueError('non-finite')
        except Exception as e:
            print('CANNOT JUDGE:', e); return 2
        print('nfreq %d  max|dEXT|/max(Qext) = %.4f %%  max|dSCA|/max(Qsca) = %.4f %%  EXT peak: FDTD %.2f nm, coated Mie %.2f nm'
              % (len(lam), 100 * eE, 100 * eS, lam[np.argmax(d[:, 1])], lam[np.argmax(Qe)]))
        if '--tol-rel' in a:
            tol = float(a[a.index('--tol-rel') + 1])
            tolS = float(a[a.index('--tol-sca') + 1]) if '--tol-sca' in a else tol
            if '--must-exceed' in a:
                return 0 if (eE > tol or eS > tolS) else 1
            return 0 if (eE <= tol and eS <= tolS) else 1
        return 0
    print(__doc__); return 2


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
