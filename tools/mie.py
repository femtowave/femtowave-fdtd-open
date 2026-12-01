#!/usr/bin/env python3
"""mie.py -- analytic reference for a homogeneous sphere (Bohren & Huffman recursion).

Written from the textbook formulas; it calls no femtowave code (a reference that shares code with the solver
cannot catch a solver error). Origin: _validation/analytic/analytic.py (doc 66), which was checked against the
Bohren-Huffman textbook value and against scattnlay (peak values agree to 1e-14).

Library use:
    from mie import mie, mie_spectrum, drude_eps
    Qext, Qsca, Qabs = mie(m, x)                     # m: relative complex index, x = 2 pi n_bg r / lambda
    Qe, Qs, Qa = mie_spectrum(lam_nm, r_nm, eps)     # eps: complex permittivity per wavelength

Command line:
    mie.py selftest                                  # the three checks below; exit 0 if all pass
    mie.py spectrum --r-nm 40 --eps 2.25 --lmin 300 --lmax 900 --n 50      > mie.dat
    mie.py spectrum --r-nm 40 --drude EPS_INF WP GAMMA (rad/s) ...          > mie.dat
    mie.py spectrum --r-nm 40 --material-json materials/Ag_SCP_M3.json ...  > mie.dat
    mie.py compare  FDTD_SPECTRA.dat --r-nm 40 (--eps E | --drude ... | --material-json F) [--tol-rel 0.03 [--tol-sca 0.05]] [--must-exceed]
        FDTD file columns: lambda_nm EXT ABS SCA (the open-space scene's fdtd_spectra*.dat).
        Prints max|dEXT|/max(Qext) and max|dSCA|/max(Qsca) on the FDTD's own wavelength samples, and the EXT peak
        positions. Exit 0 if EXT <= --tol-rel and SCA <= --tol-sca (default: the same), 1 if not, 2 if it cannot judge.
        --must-exceed turns it into a reverse test: exit 0 only if EXT or SCA exceeds its tolerance.
        These "max over samples" numbers depend on the sampling density: always quote nfreq with them (doc 66 s5).
"""
import json, sys
import numpy as np

C0 = 2.99792458e8


def drude_eps(w, eps_inf, wp, gamma):
    """eps(w) = eps_inf - wp^2 / (w (w + i gamma)), angular frequency in rad/s (exp(-i w t) convention)."""
    return eps_inf - wp ** 2 / (w * (w + 1j * gamma))


def mie(m, x, nmax=None):
    """Bohren & Huffman. m = complex refractive index relative to the background, x = size parameter.
    Returns Qext, Qsca, Qabs (efficiencies = cross-section / (pi r^2))."""
    if nmax is None:
        nmax = int(np.ceil(x + 4 * x ** (1 / 3) + 2)) + 15
    mx = m * x
    nmx = int(max(nmax, abs(mx))) + 16
    D = np.zeros(nmx + 1, dtype=complex)            # logarithmic derivative, downward recursion
    for n in range(nmx, 0, -1):
        D[n - 1] = n / mx - 1.0 / (D[n] + n / mx)
    psi = np.zeros(nmax + 1); chi = np.zeros(nmax + 1)   # Riccati-Bessel, upward recursion
    psi[0] = np.sin(x); chi[0] = np.cos(x)
    psi_m1 = np.cos(x); chi_m1 = -np.sin(x)
    psi[1] = psi[0] / x - psi_m1
    chi[1] = chi[0] / x - chi_m1
    for n in range(1, nmax):
        psi[n + 1] = (2 * n + 1) / x * psi[n] - psi[n - 1]
        chi[n + 1] = (2 * n + 1) / x * chi[n] - chi[n - 1]
    xi = psi - 1j * chi
    Qext = 0.0; Qsca = 0.0
    for n in range(1, nmax + 1):
        Dn = D[n]
        a = ((Dn / m + n / x) * psi[n] - psi[n - 1]) / ((Dn / m + n / x) * xi[n] - xi[n - 1])
        b = ((Dn * m + n / x) * psi[n] - psi[n - 1]) / ((Dn * m + n / x) * xi[n] - xi[n - 1])
        Qext += (2 * n + 1) * np.real(a + b)
        Qsca += (2 * n + 1) * (abs(a) ** 2 + abs(b) ** 2)
    Qext *= 2 / x ** 2; Qsca *= 2 / x ** 2
    return Qext, Qsca, Qext - Qsca


def mie_spectrum(lam_nm, radius_nm, eps_sphere, eps_bg=1.0):
    lam_nm = np.asarray(lam_nm, dtype=float)
    eps_sphere = np.broadcast_to(np.asarray(eps_sphere, dtype=complex), lam_nm.shape)
    out = np.empty((len(lam_nm), 3))
    nb = np.sqrt(eps_bg + 0j)
    for i, lam in enumerate(lam_nm):
        m = np.sqrt(eps_sphere[i] + 0j) / nb
        x = 2 * np.pi * nb.real * radius_nm / lam
        out[i] = mie(m, x)
    return out[:, 0], out[:, 1], out[:, 2]


def eps_from_json(path, w):
    """eps(w) from a femtowave material JSON, written from the formula (same form as tools/tmm_gate.py; Im eps > 0):
       drude: eps_inf - wp^2/(w (w + i gamma));
       pole_residue: eps_inf - sum_p [ c/(i w + a) + conj(c)/(i w + conj(a)) ], tidy3d convention -> conj(a), conj(c) first."""
    J = json.load(open(path)); w = np.asarray(w, dtype=float)
    if J['model'] == 'drude':
        return drude_eps(w, J['eps_inf'], J['omega_p_rad_s'], J['gamma_rad_s'])
    if J['model'] != 'pole_residue' or J.get('convention') not in ('project', 'tidy3d'):
        raise ValueError('unsupported material file %s' % path)
    e = np.full(w.shape, complex(J['eps_inf']))
    for q in J['poles']:
        a = complex(*q['a']); c = complex(*q['c'])
        if J['convention'] == 'tidy3d':
            a, c = a.conjugate(), c.conjugate()
        e -= c / (1j * w + a) + np.conj(c) / (1j * w + np.conj(a))
    return e


def selftest():
    ok = True
    Qe, Qs, Qa = mie(1.55 + 0j, 5.213)                       # Bohren & Huffman textbook example
    t1 = abs(Qs - 3.1050) < 5e-5
    print('  [%s] B&H example m=1.55 x=5.213: Qsca = %.5f (textbook 3.1050)' % ('OK' if t1 else 'FAIL', Qs)); ok &= t1
    t2 = abs(Qa) < 1e-12
    print('  [%s] lossless sphere: Qabs = %.2e (must be 0)' % ('OK' if t2 else 'FAIL', Qa)); ok &= t2
    x = 0.01; m = 1.5 + 0j
    ray = 8 / 3 * x ** 4 * abs((m ** 2 - 1) / (m ** 2 + 2)) ** 2
    Qe, Qs, Qa = mie(m, x); t3 = abs(Qs / ray - 1) < 1e-3
    print('  [%s] Rayleigh limit x=0.01: Qsca/Rayleigh = %.6f' % ('OK' if t3 else 'FAIL', Qs / ray)); ok &= t3
    return ok


def _material_w(args, w):
    """eps at angular frequencies w (rad/s) from --eps E | --drude EPS_INF WP GAMMA | --material-json FILE."""
    w = np.asarray(w, dtype=float)
    if '--eps' in args:
        return np.full(w.shape, complex(args[args.index('--eps') + 1]))
    if '--drude' in args:
        i = args.index('--drude'); ei, wp, g = (float(s) for s in args[i + 1:i + 4]); return drude_eps(w, ei, wp, g)
    if '--material-json' in args:
        return eps_from_json(args[args.index('--material-json') + 1], w)
    raise ValueError('give --eps, --drude or --material-json')


def _material(args, lam_nm):
    return _material_w(args, 2 * np.pi * C0 / (np.asarray(lam_nm, dtype=float) * 1e-9))


def _opt(args, k, d):
    return type(d)(args[args.index(k) + 1]) if k in args else d


def main(a):
    if not a or a[0] in ('-h', '--help'):
        print(__doc__); return 0
    if a[0] == 'selftest':
        return 0 if selftest() else 1
    r = _opt(a, '--r-nm', 40.0)
    if a[0] == 'spectrum':
        lam = np.linspace(_opt(a, '--lmin', 300.0), _opt(a, '--lmax', 900.0), _opt(a, '--n', 50))
        Qe, Qs, Qa = mie_spectrum(lam, r, _material(a, lam))
        print('# lambda_nm  Qext  Qabs  Qsca   (Mie, r = %g nm)' % r)
        for row in zip(lam, Qe, Qa, Qs):
            print('%.10e %.10e %.10e %.10e' % row)
        return 0
    if a[0] == 'compare':
        try:
            d = np.loadtxt(a[1], comments='#')
            lam = d[:, 0]; Qe, Qs, Qa = mie_spectrum(lam, r, _material(a, lam))
            eE = np.max(np.abs(d[:, 1] - Qe)) / np.max(Qe); eS = np.max(np.abs(d[:, 3] - Qs)) / np.max(Qs)
            if not (np.isfinite(eE) and np.isfinite(eS)):
                raise ValueError('non-finite')
        except Exception as e:
            print('CANNOT JUDGE:', e); return 2
        print('nfreq %d  max|dEXT|/max(Qext) = %.4f %%  max|dSCA|/max(Qsca) = %.4f %%  EXT peak: FDTD %.2f nm, Mie %.2f nm'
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
