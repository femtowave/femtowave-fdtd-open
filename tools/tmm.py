#!/usr/bin/env python3
"""tmm.py -- analytic reference for a single film at normal incidence: air | film (thickness d) | air (Airy / TMM).

The formula lives in tools/analytic_tmm.py (doc 66, written from the textbook, calls no femtowave code).
The material's eps(w) comes from the same place the Mie tool takes it (tools/mie.py: --eps, --drude, --material-json).

    tmm.py spectrum --d-um 2.4 (--eps E | --drude EPS_INF WP GAMMA | --material-json F) --fmin 20 --fmax 40 --n 500 > tmm.dat
    tmm.py compare SPECTRA.dat --d-um 2.4 (material) [--tol 2e-3] [--must-exceed]
        SPECTRA.dat: the periodic scene's spectra file (columns freq_THz R T A ...). Normal incidence only: a
        pbc-oblique output (each row at its own angle) is refused (exit 2); its reference is tools/o4gate.py dtmm.
        Prints max|dR|, max|dT| over the file's own frequencies. With --tol: exit 0 if both <= tol, 1 otherwise;
        with --must-exceed as well: exit 0 only if max(|dR|,|dT|) > tol (a reverse test). Exit 2: cannot judge.

Note: the periodic scene reports A = 1 - R - T, so comparing A adds nothing that R and T have not already said
(doc 66 section 2). The tool therefore judges R and T only and reports A for the plot.
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analytic_tmm import tmm_slab
from mie import _material_w, _opt


def main(a):
    if not a or a[0] in ('-h', '--help'):
        print(__doc__); return 0
    d_m = _opt(a, '--d-um', 1.0) * 1e-6
    if a[0] == 'spectrum':
        f = np.linspace(_opt(a, '--fmin', 20.0), _opt(a, '--fmax', 40.0), _opt(a, '--n', 500)) * 1e12
        with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
            R, T, A = tmm_slab(f, _material_w(a, 2 * np.pi * f), d_m)
        if not np.isfinite((f, R, T, A)).all():
            print('CANNOT JUDGE: non-finite spectrum reference', file=sys.stderr)
            return 2
        print('# freq_THz  R  T  A   (TMM, air | film %g um | air, normal incidence)' % (d_m * 1e6))
        for row in zip(f / 1e12, R, T, A):
            print('%.10e %.10e %.10e %.10e' % row)
        return 0
    if a[0] == 'compare':
        try:
            with open(a[1]) as fh:
                if 'pbc-oblique' in fh.readline():   # columns omega ... theta_vac_deg R T: a per-row angle, not normal incidence
                    raise ValueError('a pbc-oblique file (per-row angle): use tools/o4gate.py dtmm')
            d = np.loadtxt(a[1], comments='#')
            f = d[:, 0] * 1e12
            R, T, A = tmm_slab(f, _material_w(a, 2 * np.pi * f), d_m)
            dR = np.max(np.abs(d[:, 1] - R)); dT = np.max(np.abs(d[:, 2] - T))
            if not (np.isfinite(dR) and np.isfinite(dT)):
                raise ValueError('non-finite')
        except Exception as e:
            print('CANNOT JUDGE:', e); return 2
        print('nfreq %d  %.3f-%.3f THz  max|dR| = %.3e  max|dT| = %.3e  (max A: FDTD %.4f, TMM %.4f)'
              % (len(f), f[0] / 1e12, f[-1] / 1e12, dR, dT, np.max(d[:, 3]) if d.shape[1] > 3 else np.nan, np.max(A)))
        if '--tol' in a:
            tol = float(a[a.index('--tol') + 1]); worst = max(dR, dT)
            if '--must-exceed' in a:
                return 0 if worst > tol else 1
            return 0 if worst <= tol else 1
        return 0
    print(__doc__); return 2


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
