#!/usr/bin/env python3
"""tmm_gate_m2.py -- job 407 (doc 86 M2); = tmm_gate.py (406) + TMM_JSON (eps(w) from a material JSON) comparison tool for the PBC doped-Si slab against the analytic TMM.

The reference is analytic_tmm.py, a verbatim copy of _validation/analytic/analytic.py (doc 66); it does not
call any project code.  Slab: air | Drude (eps_inf 11.68, wp 8.569993e13, gamma 1.887530e13) 2.4 um | air.

  tmm   <spectra> <tol>              max|dR|, max|dT| vs TMM; rc 0 if both <= tol, 1 otherwise
  rev   <spectra> <tol>              reverse test: rc 0 if max(max|dR|, max|dT|) > tol (the gate has teeth)
  pair  <spectraA> <spectraB> <tol>  max|dR|, max|dT| between two FDTD runs; rc 0 if both <= tol
  ratio <spec_coarse> <spec_fine> <lo> <hi>   err(coarse)/err(fine) for R and T; rc 0 if both in [lo, hi]
rc 2 = no valid verdict (missing file, wrong frequency grid, NaN or inf in any column).
"""
import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analytic_tmm import drude_eps, tmm_slab

def load(p):
    try:
        d = np.loadtxt(p, comments='#')
    except Exception as e:
        print('cannot read %s: %s' % (p, e)); sys.exit(2)
    # every column must be finite, not only the three the gates read: a NaN anywhere means the run is broken
    if d.ndim != 2 or d.shape[1] < 3 or not np.all(np.isfinite(d)):
        print('bad data in %s' % p); sys.exit(2)
    return d

def err(p):
    d = load(p)
    f = d[:, 0] * 1e12
    # the whole grid, not only its ends (a shifted row inside passed before); 1e9 Hz = 1e-3 THz as for the ends,
    # far above the 6-significant-digit print rounding (<= 5e-5 THz here) and far below the 0.04 THz spacing
    if len(f) != 500 or np.abs(f - np.linspace(20e12, 40e12, 500)).max() > 1e9:
        print('unexpected frequency grid in %s: %d pts %.4g..%.4g THz' % (p, len(f), f[0] / 1e12, f[-1] / 1e12)); sys.exit(2)
    R, T, _ = tmm_slab(f, eps_of(f), 2.4e-6)
    return np.abs(d[:, 1] - R).max(), np.abs(d[:, 2] - T).max()

import json
def eps_of(f):
    """TMM_JSON unset: the doc 66 Drude slab.  Set: eps(w) from the JSON, written from the formula, not from project code:
       drude: eps_inf - wp^2/(w (w + i gamma));  pole_residue (project convention, Im eps > 0):
       eps_inf - sum_p [ c/(i w + a) + conj(c)/(i w + conj(a)) ];  tidy3d convention -> conj(a), conj(c) first."""
    p = os.environ.get('TMM_JSON')
    if not p:
        return drude_eps(f, 11.68, 8.569993e13, 1.887530e13)
    J = json.load(open(p)); w = 2 * np.pi * f
    if J['model'] == 'drude':
        return drude_eps(f, J['eps_inf'], J['omega_p_rad_s'], J['gamma_rad_s'])
    assert J['model'] == 'pole_residue' and J['convention'] in ('project', 'tidy3d')
    e = np.full(len(f), complex(J['eps_inf']))
    for q in J['poles']:
        a = complex(*q['a']); c = complex(*q['c'])
        if J['convention'] == 'tidy3d': a, c = a.conjugate(), c.conjugate()
        e -= c / (1j * w + a) + np.conj(c) / (1j * w + np.conj(a))
    return e

m = sys.argv[1]
if m == 'tmm':
    dR, dT = err(sys.argv[2]); tol = float(sys.argv[3])
    ok = max(dR, dT) <= tol
    print('max|dR| %.3e  max|dT| %.3e  (tol %.1e, nfreq 500, 20-40 THz)' % (dR, dT, tol) + ('' if ok else '  -> FAIL')); sys.exit(0 if ok else 1)
if m == 'rev':
    dR, dT = err(sys.argv[2]); tol = float(sys.argv[3])
    ok = max(dR, dT) > tol
    print('max|dR| %.3e  max|dT| %.3e  must exceed %.1e' % (dR, dT, tol) + ('' if ok else '  -> FAIL (does not exceed)')); sys.exit(0 if ok else 1)
if m == 'pair':
    a, b = load(sys.argv[2]), load(sys.argv[3]); tol = float(sys.argv[4])
    if a.shape != b.shape or np.abs(a[:, 0] - b[:, 0]).max() > 1e-3:   # 407: spectra print 6 significant digits (406 P-x VOID came from 1e-6 here)
        print('grids differ'); sys.exit(2)
    dR = np.abs(a[:, 1] - b[:, 1]).max(); dT = np.abs(a[:, 2] - b[:, 2]).max()
    ok = max(dR, dT) <= tol
    print('max|dR| %.3e  max|dT| %.3e  (tol %.1e)' % (dR, dT, tol) + ('' if ok else '  -> FAIL')); sys.exit(0 if ok else 1)
if m == 'ratio':
    c, f = err(sys.argv[2]), err(sys.argv[3]); lo, hi = float(sys.argv[4]), float(sys.argv[5])
    r = (c[0] / f[0], c[1] / f[1])
    ok = all(lo <= x <= hi for x in r)
    print('coarse %.3e/%.3e  fine %.3e/%.3e  ratio R %.2f T %.2f  (window [%g, %g])' % (c[0], c[1], f[0], f[1], r[0], r[1], lo, hi) + ('' if ok else '  -> FAIL'))
    sys.exit(0 if ok else 1)
print(__doc__); sys.exit(2)
