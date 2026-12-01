#!/usr/bin/env python3
"""graded_lattice.py -- exact discrete reference for the periodic scene (--scene pbc) on a graded z axis.

A laterally uniform film at normal incidence makes the periodic scene one-dimensional: Ex(k), Hy(k) on the z
lattice. This tool solves that lattice in the frequency domain, exactly as the scene discretises it (steps NU1/NU2):

  H update  -iW mu0 Hy[k] = -(Ex[k+1] - Ex[k]) / dH[k]           (den_hz[k] = 1/dH[k], primal spacing)
  E update  -iW eps0 eps_d[k] Ex[k] = -(Hy[k] - Hy[k-1]) / dE[k]  (den_ez[k] = 1/dE[k], dual spacing)
  W = (2/dt) sin(w dt / 2) (leapfrog in time), eps_d(w) = eps_c(w^), w^ = (2/dt) tan(w dt / 2) (the centered-Q /
  Tustin update of the dispersive E field, tests/unit/ade_dispersion_test.cc), exp(-i w t) convention.

It builds the z axis INDEPENDENTLY of the solver (same rules as src/grid_axis.hpp + derive_geometry in
src/scene_pbc.cu, re-typed here, not shared), places the film on the E nodes with |z - zc| <= height/2, and
evaluates R and T the way the scene does: the 1-D incident line is the SAME graded vacuum lattice, so
    R = |r - r_g|^2 / (1 - |r_g|^2)        T = |t|^2 / |t_g|^2
with r, t the lattice amplitudes of the film on the graded axis at the monitor planes and r_g, t_g those of the
empty graded axis (the incident line). On a uniform axis r_g = 0, |t_g| = 1 and this is the uniform lattice TMM
(tools/o4gate.py rt). --line uniform gives the amplitudes of the graded axis against a uniform line (R = |r|^2,
T = |t|^2): the physical reflection of the grading itself.

Arguments are the scene's own flags (same names, same defaults), plus the tool's options:
  graded_lattice.py predict  [scene flags] [--line graded|uniform] [--bug-dual]
        prints the axis (Nz, cells, dt) and max(|dR|,|dT|) of the lattice against the continuous TMM (eps_c)
  graded_lattice.py compare SPECTRA [scene flags] [--tol T] [--must-exceed] [--line ...] [--bug-dual]
        max(|dR|,|dT|) of the scene's spectra file against the lattice reference; exit 0 within --tol, 1 not,
        2 cannot judge; --must-exceed: exit 0 only if it exceeds --tol (a reverse test)
  graded_lattice.py tmm SPECTRA [scene flags] [--tol T]
        max(|dR|,|dT|) against the continuous TMM (tools/analytic_tmm.py) of the film thickness --height-um
  graded_lattice.py vacuum SPECTRA [scene flags] [--line ...]
        an empty (vacuum) run: measured max R, max |1 - T|, the lattice's max R and their ratio, R(f) correlation
  graded_lattice.py axis [scene flags]           the primal / dual spacings (nm), one line per k (compare z_axis.txt)
  graded_lattice.py axischeck Z_AXIS.txt [scene flags]   the solver's z_axis.txt equals this tool's axis (1e-12 rel)
  graded_lattice.py selftest
Material: --material-json F | --wp WP --gamma G [--eps-inf E] (built-in Drude; without --wp/--gamma the scene derives
them from --n-cm3, as here). Film: --radius-um >= the half diagonal of the period (covers the cell); vacuum: a radius
below every lateral sample distance (e.g. 0.0001). --bug-dual models the reverse-test hook FDTD_NU_BUG_DUAL=1 of the
solver (primal spacing where the dual belongs in the E update of the 3-D grid; the incident line stays right).
"""
import sys, os, math, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analytic_tmm import tmm_slab
from mie import eps_from_json, drude_eps

C0 = 2.99792458e8
EPSO = 8.854187817e-12
MUO = 4.0 * math.pi * 1.0e-7
PI = 3.14159265358979323846
MAX_RATIO = 1.2

DEFAULTS = {'--radius-um': 1.6, '--height-um': 2.4, '--period-um': 7.0, '--n-cm3': 6e17, '--eps-inf': 11.68,
            '--wp': 0.0, '--gamma': 0.0, '--fmin-thz': 20.0, '--fmax-thz': 40.0, '--nfreq': 500,
            '--dx-nm': 40.0, '--dz-nm': 40.0, '--dy-nm': 40.0, '--nx': 0, '--nz': 0, '--ny': 0,
            '--pml-thickness': 12, '--src-from-pml': 4, '--src-to-mon': 3, '--mon-to-obj': 4,
            '--dz-fine-nm': 0.0, '--z-grading-ratio': 1.2, '--z-fine-pad': 2}


def opts(a):
    """the scene's flags; like the scene (get_flag), the FIRST occurrence of a flag counts"""
    o = dict(DEFAULTS)
    for k in list(o):
        if k in a:
            o[k] = type(DEFAULTS[k])(float(a[a.index(k) + 1])) if isinstance(DEFAULTS[k], int) else float(a[a.index(k) + 1])
    o['json'] = a[a.index('--material-json') + 1] if '--material-json' in a else None
    o['line'] = a[a.index('--line') + 1] if '--line' in a else 'graded'
    o['bug_dual'] = '--bug-dual' in a
    return o


# ---------------------------------------------------------------- axis (re-typed from the solver's rules)
def ramp(fine, coarse, ratio):
    if not (0 < fine < coarse): raise ValueError('the fine spacing must be positive and smaller than --dz-nm')
    if not (ratio > 1.0): raise ValueError('grading ratio must be > 1')
    if ratio > MAX_RATIO * (1 + 1e-12): raise ValueError('grading ratio %g exceeds the limit 1.2' % ratio)
    s = []; j = 1
    while True:
        v = fine * ratio ** j
        if not (v < coarse * (1 - 1e-9)): break
        s.append(v); j += 1
    return s


def layout(o):
    """dict: Nz, dH[0..Nz+1], dE[0..Nz+1], zE, zH (m), k_src, k_ref, k_trn, k_obj_lo, k_obj_hi, zc, graded."""
    dz = o['--dz-nm'] * 1e-9; P = o['--pml-thickness']; hh = 0.5 * o['--height-um'] * 1e-6
    sfp, stm, mto = o['--src-from-pml'], o['--src-to-mon'], o['--mon-to-obj']
    k_src = P + sfp; k_ref = k_src + stm
    h = o['--dz-fine-nm'] * 1e-9
    if h <= 0:   # uniform: derive_geometry of the scene, unchanged
        obj = max(1, int(math.ceil((2.0 * hh) / dz)))
        nz_req = 2 * P + sfp + stm + mto + obj + mto + stm + 8
        Nz = max(o['--nz'], nz_req) if o['--nz'] > 0 else nz_req
        lo = k_ref + mto + 1; hi = lo + obj - 1; trn = hi + mto
        dH = np.full(Nz + 2, dz); dE = np.full(Nz + 2, dz)
        k = np.arange(Nz + 2, dtype=float)
        z0 = 0.5 * (lo + hi - 1)
        return dict(Nz=Nz, dH=dH, dE=dE, zE=(k - 0.5) * dz, zH=k * dz, k_src=k_src, k_ref=k_ref, k_trn=trn,
                    k_obj_lo=lo, k_obj_hi=hi, zc=z0 * dz, graded=False, obj=obj, coarse=dz, P=P)
    s = ramp(h, dz, o['--z-grading-ratio']); m = len(s); p = o['--z-fine-pad']
    obj = max(1, int(math.ceil((2.0 * hh) / h)))
    a = k_ref + mto
    F = 2 * p + obj
    lo = a + m + 1 + p; hi = lo + obj - 1
    e = a + 2 * m + F + 1
    trn = e + mto
    nz_req = trn + stm + 8 + P
    Nz = max(o['--nz'], nz_req) if o['--nz'] > 0 else nz_req
    dH = np.full(Nz + 2, dz)
    dH[a:a + m] = s[::-1]
    dH[a + m:a + m + F + 1] = h
    dH[a + m + F + 1:a + m + F + 1 + m] = s
    dE = np.full(Nz + 2, dz); dE[1:] = 0.5 * (dH[:-1] + dH[1:])
    zE = np.zeros(Nz + 2); zE[1] = 0.5 * dz; zE[0] = zE[1] - dH[0]
    for k in range(1, Nz + 1): zE[k + 1] = zE[k] + dH[k]
    zH = np.zeros(Nz + 2); zH[:Nz + 1] = 0.5 * (zE[:Nz + 1] + zE[1:]); zH[Nz + 1] = zE[Nz + 1] + 0.5 * dH[Nz + 1]
    zc = 0.5 * (zH[lo - 1] + zH[hi])
    return dict(Nz=Nz, dH=dH, dE=dE, zE=zE, zH=zH, k_src=k_src, k_ref=k_ref, k_trn=trn, k_obj_lo=lo, k_obj_hi=hi,
                zc=zc, graded=True, obj=obj, coarse=dz, P=P, ramp=m)


def dt_of(o, L):
    dx, dy = o['--dx-nm'] * 1e-9, o['--dy-nm'] * 1e-9
    dzm = min(L['dH'].min(), L['dE'].min()) if L['graded'] else L['coarse']
    return 0.99 / (C0 * math.sqrt(1.0 / (dx * dx) + 1.0 / (dzm * dzm) + 1.0 / (dy * dy)))


def film_nodes(o, L):
    """E nodes inside the film: the scene tests |z - zc| <= height/2 at the Ex sample; the film must cover the cell."""
    per = o['--period-um'] * 1e-6
    nx = o['--nx'] if o['--nx'] > 0 else max(8, int(round(per / (o['--dx-nm'] * 1e-9))))
    ny = o['--ny'] if o['--ny'] > 0 else max(8, int(round(per / (o['--dy-nm'] * 1e-9))))
    r = o['--radius-um'] * 1e-6; hx = 0.5 * nx * o['--dx-nm'] * 1e-9; hy = 0.5 * ny * o['--dy-nm'] * 1e-9
    if r * r >= hx * hx + hy * hy: full = True
    elif r < 0.5 * min(o['--dx-nm'], o['--dy-nm']) * 1e-9: full = False
    else: raise ValueError('the cylinder neither covers the cell nor misses every sample: not a 1-D problem')
    hh = 0.5 * o['--height-um'] * 1e-6
    k = np.arange(L['Nz'] + 2)
    if L['graded']: z = L['zE'] - L['zc']
    else: z = (k - 0.5 - L['zc'] / L['coarse']) * L['coarse']
    ins = (np.abs(z) <= hh) & (k >= 1) & (k <= L['Nz'] + 1)
    return ins if full else np.zeros_like(ins)


def eps_c(o, w):
    if o['json']: return eps_from_json(o['json'], w)
    wp, g = o['--wp'], o['--gamma']
    if wp <= 0 or g <= 0:   # scene: derive_drude_from_density (silicon mobility, m* = 0.26 m_e)
        qe = 1.602176634e-19; me = 9.1093837015e-31; ms = 0.26 * me; n = o['--n-cm3'] * 1e6
        mu = 52.2 + (1417.0 - 52.2) / (1.0 + (max(o['--n-cm3'], 1.0) / 9.68e16) ** 0.68)
        tau = mu * 1e-4 * ms / qe; g = 1.0 / max(tau, 1e-30); wp = math.sqrt(n * qe * qe / (EPSO * ms))
    return drude_eps(w, o['--eps-inf'], wp, g)


def freqs(o):
    n = o['--nfreq']
    return (o['--fmin-thz'] + (o['--fmax-thz'] - o['--fmin-thz']) * np.arange(n) / max(n - 1, 1)) * 1e12


def amplitudes(L, epsk, W, dE_used):
    """lattice r (at k_ref) and t (at k_trn) per frequency; epsk[k] per E node (array over frequency or scalar)."""
    dH = L['dH']; dz = L['coarse']; kr, kt = L['k_ref'], L['k_trn']
    K2 = (W / C0) ** 2
    q = np.arccos(1 - 0.5 * K2 * dz * dz + 0j); q = np.where(q.imag < 0, np.conj(q), q)
    Ep = np.exp(1j * q) * np.ones_like(W, dtype=complex); Ec = np.ones_like(W, dtype=complex)   # Ex[kt+1], Ex[kt]
    for k in range(kt, kr - 1, -1):
        Em = Ec - dH[k - 1] * ((Ep - Ec) / dH[k] + K2 * epsk[k] * dE_used[k] * Ec)
        Ep, Ec = Ec, Em
    # Ep = Ex[k_ref], Ec = Ex[k_ref - 1]; Ex[k] = A e^{iq(k-kr)} + B e^{-iq(k-kr)}
    em = np.exp(-1j * q); ep = np.exp(1j * q)
    A = (Ec - Ep * ep) / (em - ep); B = Ep - A
    return B / A, 1.0 / A


def lattice_rt(o, f=None):
    L = layout(o); dt = dt_of(o, L)
    f = freqs(o) if f is None else f
    w = 2 * PI * f; W = (2.0 / dt) * np.sin(0.5 * w * dt); wh = (2.0 / dt) * np.tan(0.5 * w * dt)
    ins = film_nodes(o, L)
    ed = eps_c(o, wh)
    epsk = [ed if ins[k] else 1.0 for k in range(L['Nz'] + 2)]
    dE3 = L['dH'] if o['bug_dual'] else L['dE']       # FDTD_NU_BUG_DUAL: primal spacing in the 3-D E update
    r, t = amplitudes(L, epsk, W, dE3)
    if o['line'] == 'uniform':
        return np.abs(r) ** 2, np.abs(t) ** 2, L, dt, ins
    rg, tg = amplitudes(L, [1.0] * (L['Nz'] + 2), W, L['dE'])   # the incident line (uniform axis: rg ~ 0, |tg| ~ 1)
    return np.abs(r - rg) ** 2 / (1 - np.abs(rg) ** 2), np.abs(t) ** 2 / np.abs(tg) ** 2, L, dt, ins


def film_thickness(o):
    return o['--height-um'] * 1e-6


def tmm_rt(o, f=None):
    f = freqs(o) if f is None else f
    L = layout(o)
    if not film_nodes(o, L).any(): return np.zeros(len(f)), np.ones(len(f))
    R, T, _ = tmm_slab(f, eps_c(o, 2 * PI * f), film_thickness(o))
    return R, T


def describe(o):
    L = layout(o); dt = dt_of(o, L)
    try: ins = film_nodes(o, L)
    except ValueError: ins = None   # a real 3-D object: the axis is still defined, the 1-D reference is not
    Lz = float(np.sum(L['dH'][1:L['Nz'] + 1]))
    s = 'Nz %d (%s) dt %.6e s  film E nodes %d  k_ref %d k_trn %d  z length %.4f um  min spacing %.4f nm' % (
        L['Nz'], 'graded, ramp %d cells each side' % L['ramp'] if L['graded'] else 'uniform', dt, -1 if ins is None else int(ins.sum()),
        L['k_ref'], L['k_trn'], Lz * 1e6, min(L['dH'].min(), L['dE'].min()) * 1e9)
    return s, L, dt


def load_spectra(p, f):
    d = np.loadtxt(p, comments='#')
    if d.ndim != 2 or d.shape[0] != len(f) or d.shape[1] < 3 or not np.all(np.isfinite(d[:, :3])):
        raise ValueError('bad spectra file %s' % p)
    if np.abs(d[:, 0] * 1e12 - f).max() > 1e9:
        raise ValueError('frequency grid of %s differs from the flags' % p)
    return d[:, 1], d[:, 2]


def verdict(e, a):
    if '--tol' not in a: return 0
    tol = float(a[a.index('--tol') + 1])
    if '--must-exceed' in a: return 0 if e > tol else 1
    return 0 if e <= tol else 1


def main(a):
    if not a or a[0] in ('-h', '--help'): print(__doc__); return 2
    cmd = a[0]
    if cmd == 'selftest': return 0 if selftest() else 1
    try:
        if cmd in ('predict', 'axis'):
            o = opts(a[1:])
        elif cmd in ('compare', 'tmm', 'axischeck', 'vacuum'):
            o = opts(a[2:])
        else:
            print(__doc__); return 2
        s, L, dt = describe(o)
    except Exception as e:
        print('CANNOT JUDGE:', e); return 2
    if cmd == 'axis':
        print('# %s' % s); print('# k  dH_nm  dE_nm  zE_nm  zH_nm')
        for k in range(L['Nz'] + 2):
            print('%d %.12e %.12e %.12e %.12e' % (k, L['dH'][k] * 1e9, L['dE'][k] * 1e9, L['zE'][k] * 1e9, L['zH'][k] * 1e9))
        return 0
    if cmd == 'axischeck':
        try:
            z = np.loadtxt(a[1], comments='#')
            if z.shape != (L['Nz'] + 2, 5): raise ValueError('shape %s, expected (%d, 5)' % (z.shape, L['Nz'] + 2))
            ref = np.stack([np.arange(L['Nz'] + 2), L['dH'] * 1e9, L['dE'] * 1e9, L['zE'] * 1e9, L['zH'] * 1e9], 1)
            d = np.abs(z[:, 1:] - ref[:, 1:]).max() / np.abs(ref[:, 1:]).max()
            meta = {}
            for l in open(a[1]):
                t = l[1:].split()
                if l.startswith('# Nz'): meta.update({t[i]: int(t[i + 1]) for i in range(0, len(t), 2)})
                if l.startswith('# dt'): meta['dt'] = float(t[1])
                if l.startswith('# drude_Ex_k'): meta['film'] = [int(x) for x in t[1:]]
            if 'dt' not in meta or 'Nz' not in meta: raise ValueError('no # Nz / # dt lines')
        except Exception as e:
            print('CANNOT JUDGE:', e); return 2
        try: film = [int(k) for k in np.nonzero(film_nodes(o, L))[0]]
        except ValueError: film = meta.get('film')    # a 3-D object: the column i = j = 1 is not predicted here
        ok = d <= 1e-12
        idx = all(meta.get(k) == L[k] for k in ('Nz', 'k_src', 'k_ref', 'k_trn', 'k_obj_lo', 'k_obj_hi'))
        ddt = abs(meta['dt'] / dt - 1)
        fm = ('film' not in meta) or meta['film'] == film
        print('solver z_axis.txt vs this tool: spacings/positions max rel %.3e over %d rows; indices %s; dt rel %.1e; '
              'Drude Ex nodes %s (%d nodes)' % (d, len(z), 'equal' if idx else 'DIFFER', ddt,
              'equal' if fm else 'DIFFER %s vs %s' % (meta.get('film'), film), len(film)))
        return 0 if (ok and idx and ddt <= 1e-14 and fm) else 1
    print('  ' + s)
    R, T, _, _, ins = lattice_rt(o)
    if cmd == 'predict':
        Rt, Tt = tmm_rt(o)
        print('  lattice (%s%s) vs continuous TMM: max|dR| %.3e  max|dT| %.3e  (max R %.4f, min T %.4f)'
              % ('uniform line' if o['line'] == 'uniform' else 'line on the same lattice', ', bug-dual' if o['bug_dual'] else '', np.abs(R - Rt).max(), np.abs(T - Tt).max(), R.max(), T.min()))
        print('RES err_tmm=%.6e maxR=%.6e maxdT1=%.6e Nz=%d dt=%.9e' % (max(np.abs(R - Rt).max(), np.abs(T - Tt).max()),
              R.max(), np.abs(1 - T).max(), L['Nz'], dt))
        return 0
    try:
        Rf, Tf = load_spectra(a[1], freqs(o))
    except Exception as e:
        print('CANNOT JUDGE:', e); return 2
    if cmd == 'vacuum':
        mr, mt, pr = Rf.max(), np.abs(1 - Tf).max(), R.max()
        cc = float(np.corrcoef(Rf, R)[0, 1]) if R.std() > 0 and Rf.std() > 0 else float('nan')
        print('  measured max R %.4e  max|1-T| %.4e ; lattice (%s line) max R %.4e ; measured/lattice %.4f ; R(f) correlation %.4f'
              % (mr, mt, o['line'], pr, mr / pr if pr > 0 else float('nan'), cc))
        print('RES maxR=%.6e maxdT1=%.6e predR=%.6e ratio=%.6e corr=%.6f' % (mr, mt, pr, mr / pr if pr > 0 else float('nan'), cc))
        return 0
    if cmd == 'compare':
        e = max(np.abs(Rf - R).max(), np.abs(Tf - T).max())
        print('  FDTD vs lattice (%s%s): max|dR| %.3e  max|dT| %.3e' % ('uniform line' if o['line'] == 'uniform' else 'line on the same lattice', ', bug-dual' if o['bug_dual'] else '',
              np.abs(Rf - R).max(), np.abs(Tf - T).max()))
    else:
        Rt, Tt = tmm_rt(o)
        e = max(np.abs(Rf - Rt).max(), np.abs(Tf - Tt).max())
        print('  FDTD vs continuous TMM: max|dR| %.3e  max|dT| %.3e' % (np.abs(Rf - Rt).max(), np.abs(Tf - Tt).max()))
    print('RES err=%.6e' % e)
    return verdict(e, a)


# ---------------------------------------------------------------- self-test (no FDTD data)
def selftest():
    ok = True
    def chk(name, c, v):
        nonlocal ok; ok &= bool(c); print('  [%s] %s: %s' % ('OK' if c else 'FAIL', name, v))
    base = ['--radius-um', '100', '--height-um', '0.02', '--nx', '8', '--ny', '8', '--pml-thickness', '24',
            '--src-from-pml', '4', '--src-to-mon', '20', '--mon-to-obj', '20', '--fmin-thz', '330', '--fmax-thz', '1000',
            '--nfreq', '40', '--eps-inf', '1', '--wp', '1.37e16', '--gamma', '1e14']
    # 1. uniform axis: this lattice == tools/o4gate.py rt (independent uniform lattice TMM), s pol, k_par = 0
    from o4gate import rt
    o = opts(base + ['--dx-nm', '2', '--dy-nm', '2', '--dz-nm', '2'])
    R, T, L, dt, ins = lattice_rt(o)
    f = freqs(o); w = 2 * PI * f; wh = (2 / dt) * np.tan(0.5 * w * dt); ed = eps_c(o, wh)
    z0 = int(np.argmax(ins)); n = int(ins.sum())
    d = 0.0
    for i in range(len(f)):
        Rr, Tr = rt('s', [(0, n, complex(ed[i]))], w[i] * 2e-9 / C0, 0.0, C0 * dt / 2e-9)
        d = max(d, abs(Rr - R[i]), abs(Tr - T[i]))
    chk('uniform axis == o4gate.rt (s, k_par 0), 10-node film', d < 1e-10, '%.2e' % d)
    # 2. graded axis: sum of spacings, dual = average of neighbouring primal, ratio limit, fine region exact
    g = base + ['--dx-nm', '16', '--dy-nm', '16', '--dz-nm', '16', '--dz-fine-nm', '2', '--z-grading-ratio', repr(2 ** 0.25)]
    L = layout(opts(g)); dH, dE = L['dH'], L['dE']
    Lz = L['zE'][L['Nz'] + 1] - L['zE'][1]
    chk('sum of primal spacings == z length', abs(dH[1:L['Nz'] + 1].sum() - Lz) < 1e-12 * Lz, '%.3e' % abs(dH[1:L['Nz'] + 1].sum() - Lz))
    chk('dual == mean of neighbouring primal', np.abs(dE[1:] - 0.5 * (dH[1:] + dH[:-1])).max() == 0, 'exact')
    chk('dual == H-node distance', np.abs(dE[1:] - np.diff(L['zH'])).max() < 1e-12 * dH.max(), '%.2e' % np.abs(dE[1:] - np.diff(L['zH'])).max())
    rat = max((np.maximum(dH[1:] / dH[:-1], dH[:-1] / dH[1:])).max(), 1.0)
    chk('neighbour ratio <= 2^(1/4) (1e-9)', rat <= 2 ** 0.25 * (1 + 1e-9), '%.9f, ramp %d cells' % (rat, L['ramp']))
    lo, hi = L['k_obj_lo'], L['k_obj_hi']
    fe = np.abs(dE[lo:hi + 1] - 2e-9).max(); fz = np.abs(L['zH'][hi] - L['zH'][lo - 1] - 20e-9)
    chk('film on fine uniform cells, thickness exact', fe < 1e-20 and fz < 1e-18, 'dual %.1e, thickness %.1e m' % (fe, fz))
    try: ramp(2e-9, 16e-9, 1.21); chk('ratio 1.21 refused', False, 'accepted')
    except ValueError: chk('ratio 1.21 refused', True, 'refused')
    # 3. empty graded axis with the graded line: R = 0, T = 1 exactly; lossless film, uniform line: R + T = 1
    ov = opts(['--radius-um', '0.0001'] + g)
    R, T, *_ = lattice_rt(ov); chk('vacuum, graded line: R = 0, T = 1', R.max() == 0 and np.abs(T - 1).max() < 1e-14, '%.1e %.1e' % (R.max(), np.abs(T - 1).max()))
    ol = opts(['--eps-inf', '4', '--wp', '1', '--gamma', '1e30', '--line', 'uniform'] + g)
    R, T, *_ = lattice_rt(ol); chk('lossless film, uniform line: R + T = 1', np.abs(R + T - 1).max() < 1e-12, '%.1e' % np.abs(R + T - 1).max())
    # 4. second-order convergence of the graded lattice to the continuous TMM (smooth mapping, 3 levels)
    es = []
    for lev in range(3):
        s = 2 ** lev
        oo = opts(base + ['--dx-nm', str(32 / s), '--dy-nm', str(32 / s), '--dz-nm', str(32 / s), '--dz-fine-nm', str(4 / s),
                          '--z-grading-ratio', repr(2 ** (0.25 / s)), '--z-fine-pad', str(2 * s)])
        R, T, *_ = lattice_rt(oo); Rt, Tt = tmm_rt(oo); es.append(max(np.abs(R - Rt).max(), np.abs(T - Tt).max()))
    q1, q2 = es[0] / es[1], es[1] / es[2]
    chk('graded lattice -> TMM at second order', 3.3 < q1 < 4.7 and 3.3 < q2 < 4.7, 'errors %.3e %.3e %.3e, ratios %.3f %.3f' % (*es, q1, q2))
    return ok


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
