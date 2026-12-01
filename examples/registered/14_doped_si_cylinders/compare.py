#!/usr/bin/env python3
"""compare.py -- example 14: the periodic scene's R, T of a doped-Si cylinder array against the RCWA reference.

    compare.py SPECTRA_DX20 SPECTRA_DX40 REFERENCE [--long SPECTRA_DX40_TWICE] [--tooth SPECTRA_TOOTH]
    compare.py --tooth-only SPECTRA_TOOTH REFERENCE
    compare.py --quick SPECTRA_DX40 REFERENCE                                    # run.sh (quick setting): Q1 only

Gates (fixed before the first FDTD run of this example; never loosened):
  C1  dx 20 nm: max over the band of |R_FDTD - R_RCWA| and |T_FDTD - T_RCWA| <= 1e-2
  C2  convergence: the C1 quantity at dx 20 nm is smaller than at dx 40 nm
  C3  reverse test (with --tooth): the run with twice the Drude damping must FAIL C1 (worst > 1e-2)
  C4  (registration v4, with --long) run length: dx 40 nm, max over the band of |R(N) - R(2N)| and |T(N) - T(2N)|
      <= 1e-3, fixed 2026-11-21 before any v4 run
Reported: the same numbers for A, and the reference's own truncation spread (column R_M13 - R_M15 if present).
Quick setting (registered 2026-11-21 after job MDX3 measured 4.1 % at dx 40 nm for every PML thickness and run length):
  Q1  dx 40 nm, the default run: max over the band of |dR|, |dT| against RCWA <= 5e-2 (a sanity bound on the quick
      setting, which is known to be about 4 % off the reference; it is not an accuracy claim; C1 is the accuracy gate)
The FDTD frequencies must equal the reference's to 1e-6 THz (else VOID: no interpolation).
Exit 0 all gates pass, 1 a gate fails, 2 cannot judge.
"""
import sys
import numpy as np

TOL = 1e-2
TOL_LONG = 1e-3
QUICK_TOL = 5e-2


def load(fn):
    d = np.loadtxt(fn, comments='#')
    f = d[:, 0]
    if not np.all(np.isfinite(f)):
        raise ValueError('%s: non-finite frequency grid (THz)' % fn)
    return f, d[:, 1], d[:, 2], d[:, 3]


def err(f, R, T, A, ref):
    fr, Rr, Tr, Ar = ref
    if len(f) != len(fr) or np.max(np.abs(f - fr)) > 1e-6:
        raise ValueError('frequency grids differ (FDTD %d points %.3f-%.3f THz, reference %d points)' % (len(f), f[0], f[-1], len(fr)))
    e = dict(R=np.max(np.abs(R - Rr)), T=np.max(np.abs(T - Tr)), A=np.max(np.abs(A - Ar)))
    if not all(np.isfinite(v) for v in e.values()):
        raise ValueError('non-finite')
    return e


def main(a):
    if len(a) == 3 and a[0] == '--quick':
        try:
            e = err(*load(a[1]), load(a[2]))
        except Exception as ex:
            print('CANNOT JUDGE:', ex); return 2
        w = max(e['R'], e['T'])
        print('  dx 40 nm  max|dR| %.3e  max|dT| %.3e  max|dA| %.3e (A reported) against RCWA' % (e['R'], e['T'], e['A']))
        ok = w <= QUICK_TOL
        print('%s Q1 quick setting worst %.3e (sanity bound %g; about 4 %% is the known discretisation error at dx 40 nm, see README)' % ('[OK]  ' if ok else '[FAIL]', w, QUICK_TOL))
        return 0 if ok else 1
    if a[:1] == ['--tooth-only']:
        try:
            et = err(*load(a[1]), load(a[2]))
        except Exception as ex:
            print('CANNOT JUDGE:', ex); return 2
        wt = max(et['R'], et['T']); ok = wt > TOL
        print('%s C3 tooth (gamma x 2) must fail C1: worst %.3e' % ('[OK]  ' if ok else '[FAIL]', wt))
        return 0 if ok else 1
    if len(a) < 3:
        print(__doc__); return 2
    try:
        ref = load(a[2])
        fine, coarse = load(a[0]), load(a[1])
        tooth = load(a[a.index('--tooth') + 1]) if '--tooth' in a else None
        long = load(a[a.index('--long') + 1]) if '--long' in a else None
        e20 = err(*fine, ref); e40 = err(*coarse, ref)
        et = err(*tooth, ref) if tooth is not None else None
    except Exception as ex:
        print('CANNOT JUDGE:', ex); return 2
    rc = 0
    for name, e in (('dx 20 nm', e20), ('dx 40 nm', e40)):
        print('  %-9s max|dR| %.3e  max|dT| %.3e  max|dA| %.3e (A reported)' % (name, e['R'], e['T'], e['A']))
    w20, w40 = max(e20['R'], e20['T']), max(e40['R'], e40['T'])
    ok = w20 <= TOL; rc |= 0 if ok else 1
    print('%s C1 dx 20 nm worst %.3e (tol %g)' % ('[OK]  ' if ok else '[FAIL]', w20, TOL))
    ok = w20 < w40; rc |= 0 if ok else 1
    print('%s C2 converges: dx 20 %.3e < dx 40 %.3e' % ('[OK]  ' if ok else '[FAIL]', w20, w40))
    if long is not None:
        try:
            f1, R1, T1, _ = coarse; f2, R2, T2, _ = long
            if len(f1) != len(f2) or np.max(np.abs(f1 - f2)) > 1e-9: raise ValueError('frequency grids differ')
            dl = max(np.max(np.abs(R1 - R2)), np.max(np.abs(T1 - T2)))
            if not np.isfinite(dl): raise ValueError('non-finite')
        except Exception as ex:
            print('CANNOT JUDGE C4:', ex); return 2
        ok = dl <= TOL_LONG; rc |= 0 if ok else 1
        print('%s C4 run length: dx 40 nm, N vs 2N max|dR|,|dT| %.3e (tol %g)' % ('[OK]  ' if ok else '[FAIL]', dl, TOL_LONG))
    if et is not None:
        wt = max(et['R'], et['T']); ok = wt > TOL; rc |= 0 if ok else 1
        print('%s C3 tooth (gamma x 2) must fail C1: worst %.3e' % ('[OK]  ' if ok else '[FAIL]', wt))
    return rc


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
