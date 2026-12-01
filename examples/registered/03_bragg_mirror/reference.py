#!/usr/bin/env python3
"""Reference spectra for example 3 (quarter-wave Bragg mirror, normal incidence, cell units).

    reference.py layers                     the --layer arguments of the stack (one 'z0 z1 eps' triple per line)
    reference.py layers-wrong               the same stack with the first H layer one cell thicker (10 cells, starting
                                            at 114.5): the reverse test in run.sh judges the run against it and must fail
    reference.py spectrum [FILE]            R, T of the discrete-lattice TMM (tools/o4gate.py rt, the gate's reference)
                                            and of the continuous TMM (characteristic matrices, textbook); at the
                                            omegas of FILE (a pbc-oblique output) or on a fine grid over 40-100 cells
    reference.py stopband                   stop-band centre and width of both references, and the peak R

The stack, in cells (dx = 1, c = 1): vacuum | (H L)^8 | vacuum, n_H = 2.0 (eps 4), n_L = 1.5 (eps 2.25), quarter-wave
at LAMBDA0 = 72 cells: d_H = 9, d_L = 12 cells. Boundaries on half-integers, as in example 2, so each layer is a whole
number of E samples. The gate itself is tools/o4gate.py dtmm (run.sh); this file only produces curves and numbers.
"""
import os, sys
import warnings
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'tools'))
from o4gate import rt

N_PAIRS, LAMBDA0, N_H, N_L, Z0 = 8, 72, 2.0, 1.5, 115.5
D_H, D_L = LAMBDA0 / (4 * N_H), LAMBDA0 / (4 * N_L)          # 9 and 12 cells
DT = 0.5                                                       # pbc-oblique default Courant number (time step, cell units)


def stack():
    L, z = [], Z0
    for _ in range(N_PAIRS):
        L.append((z, z + D_H, N_H ** 2)); z += D_H
        L.append((z, z + D_L, N_L ** 2)); z += D_L
    return L


def continuous(w):
    """Normal-incidence TMM of vacuum | stack | vacuum (Born & Wolf characteristic matrices); w in rad per unit time, c = 1."""
    R = np.empty(len(w)); T = np.empty(len(w))
    for i, wi in enumerate(w):
        M = np.eye(2, dtype=complex)
        for (a, b, e) in stack():
            n = np.sqrt(e); dl = wi * n * (b - a)
            M = M @ np.array([[np.cos(dl), 1j * np.sin(dl) / n], [1j * n * np.sin(dl), np.cos(dl)]])
        den = M[0, 0] + M[0, 1] + M[1, 0] + M[1, 1]
        r = (M[0, 0] + M[0, 1] - M[1, 0] - M[1, 1]) / den
        R[i] = abs(r) ** 2; T[i] = abs(2 / den) ** 2
    return R, T


def discrete(w):
    RT = np.array([rt('s', stack(), wi, 0.0, DT) for wi in w])
    return RT[:, 0], RT[:, 1]


def band(lam, R, level=0.5):
    """Stop band around LAMBDA0: the contiguous range of lam where R >= level * max R, its centre (in omega) and width."""
    w = 2 * np.pi / lam; i0 = np.argmax(np.where(np.abs(lam - LAMBDA0) < 15, R, -1)); thr = level * R[i0]
    lo = i0
    while lo > 0 and R[lo - 1] >= thr: lo -= 1
    hi = i0
    while hi < len(R) - 1 and R[hi + 1] >= thr: hi += 1
    wc = 0.5 * (w[lo] + w[hi])
    return R[i0], lam[i0], 2 * np.pi / wc, lam[hi], lam[lo], (w[hi] - w[lo]) / wc


def main(a):
    m = a[0] if a else ''
    if m in ('layers', 'layers-wrong'):
        L = stack()
        if m == 'layers-wrong': L[0] = (L[0][0] - 1, L[0][1], L[0][2])
        for (z0, z1, e) in L: print('%g %g %g' % (z0, z1, e))
        return 0
    if m == 'spectrum':
        if len(a) > 1:
            try:
                with warnings.catch_warnings():
                    warnings.filterwarnings('ignore', message='loadtxt: input contained no data', category=UserWarning)
                    w = np.loadtxt(a[1], comments='#', ndmin=2)[:, :1].ravel()
            except (OSError, ValueError) as exc:
                print(f'reference.py: cannot read spectrum: {exc}', file=sys.stderr)
                return 1
            if not w.size or not np.all(np.isfinite(w) & (w > 0)):
                print('reference.py: spectrum must contain finite, positive frequencies in the first column',
                      file=sys.stderr)
                return 1
        else:
            w = np.sort(2 * np.pi / np.linspace(40, 100, 2401))
        Rd, Td = discrete(w); Rc, Tc = continuous(w)
        print('# omega lambda_cells R_discrete T_discrete R_continuous T_continuous   (vacuum | (H L)^%d | vacuum, normal incidence)' % N_PAIRS)
        for row in zip(w, 2 * np.pi / w, Rd, Td, Rc, Tc): print('%.10e %.10e %.10e %.10e %.10e %.10e' % row)
        return 0
    if m == 'stopband':
        lam = np.linspace(40, 100, 60001)[::-1]; w = 2 * np.pi / lam      # ascending omega
        Rc, _ = continuous(w); Rd, _ = discrete(w)
        e = np.sqrt(N_H ** 2 / N_L ** 2)
        print('quarter-wave formula (infinite stack): centre %g cells, full width d(omega)/omega0 = (4/pi) asin((nH-nL)/(nH+nL)) = %.4f'
              % (LAMBDA0, 4 / np.pi * np.arcsin((N_H - N_L) / (N_H + N_L))))
        for tag, R in (('continuous TMM', Rc), ('discrete TMM  ', Rd)):
            pk, lpk, lc, l1, l2, dw = band(lam, R)
            print('%s: peak R %.4f at %.2f cells; R >= half peak from %.2f to %.2f cells, centre %.2f cells, d(omega)/omega_c %.4f'
                  % (tag, pk, lpk, l1, l2, lc, dw))
        return 0
    print(__doc__); return 2


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
