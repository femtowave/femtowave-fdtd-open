#!/usr/bin/env python3
"""compare.py -- example 15: T_total and R_total of the substrate layout against RCWA (tools/rcwa2d.py, 11 harmonics per
axis, --n-sub 1.45), computed at the FDTD wavelengths.

    compare.py FLUX_DX5 FLUX_DX10 FLUX_REVERSE RCWA_TOOL OUT_RCWA

Gates (fixed before the first FDTD run of this example; never loosened):
  C1  dx 5 nm: max over the band of |T_total - T_RCWA| and |R_total - R_RCWA| <= 1e-2
  C2  the C1 quantity at dx 5 nm is smaller than at dx 10 nm
  C3  reverse run (eps 5.76 instead of 6.25) must FAIL C1
The files are read by their header names (lambda_nm T_total R_total); a missing name or value is VOID (exit 2).
"""
import subprocess, sys
import numpy as np

TOL = 1e-2
C = 2.99792458e8


def load(fn):
    with open(fn) as fh:
        lines = [l for l in fh if l.strip() and not l.startswith('#')]
    head = lines[0].split()
    for k in ('lambda_nm', 'T_total', 'R_total'):
        if k not in head:
            raise ValueError('%s: no column %s (header: %s)' % (fn, k, ' '.join(head)))
    d = np.array([[float(x) for x in l.split()] for l in lines[1:]])
    lam = d[:, head.index('lambda_nm')]
    if not np.all(np.isfinite(lam)):
        raise ValueError('%s: non-finite wavelength grid (nm)' % fn)
    return lam, d[:, head.index('T_total')], d[:, head.index('R_total')]


def rcwa(tool, lam, out):
    rows = []
    for l in lam:
        f = C / (l * 1e-9) / 1e12
        r = subprocess.run([sys.executable, tool, 'spectrum', '--period-um', '0.40', '--radius-um', '0.12', '--height-um', '0.25',
                            '--eps', '6.25', '--n-sub', '1.45', '--fmin-thz', repr(float(f)), '--fmax-thz', repr(float(f)), '--n', '1',
                            '--orders', '11', '--rule', 'nv'], capture_output=True, text=True, check=True)
        v = [x for x in r.stdout.splitlines() if x.strip() and not x.startswith('#')][-1].split()
        rows.append([l] + [float(x) for x in v])
    a = np.array(rows)
    np.savetxt(out, a, header='lambda_nm freq_THz R T A R0 T0  (tools/rcwa2d.py, 11 harmonics, nv rule, n_sub 1.45)')
    return a


def main(a):
    if len(a) != 5:
        print(__doc__); return 2
    try:
        runs = [load(f) for f in a[:3]]
        lam = runs[0][0]
        for r in runs[1:]:
            if len(r[0]) != len(lam) or np.max(np.abs(r[0] - lam)) > 1e-6:
                raise ValueError('wavelength grids differ between runs')
        ref = rcwa(a[3], lam, a[4])
        Rr, Tr = ref[:, 2], ref[:, 3]
        err = [max(np.max(np.abs(T - Tr)), np.max(np.abs(R - Rr))) for _, T, R in runs]
        if not all(np.isfinite(err)):
            raise ValueError('non-finite')
    except Exception as e:
        print('CANNOT JUDGE:', e); return 2
    rc = 0
    print('  worst |dT|,|dR|: dx 5 nm %.3e, dx 10 nm %.3e, reverse %.3e' % tuple(err))
    ok = err[0] <= TOL; rc |= 0 if ok else 1; print('%s C1 dx 5 nm %.3e (tol %g)' % ('[OK]  ' if ok else '[FAIL]', err[0], TOL))
    ok = err[0] < err[1]; rc |= 0 if ok else 1; print('%s C2 converges: %.3e < %.3e' % ('[OK]  ' if ok else '[FAIL]', err[0], err[1]))
    ok = err[2] > TOL; rc |= 0 if ok else 1; print('%s C3 reverse (eps 5.76) fails C1: %.3e' % ('[OK]  ' if ok else '[FAIL]', err[2]))
    return rc


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
