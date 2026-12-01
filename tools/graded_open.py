#!/usr/bin/env python3
"""graded_open.py -- independent rebuild and checks of the open-space graded grid (FDTD_NU_FINE_NM, step NU3).

The open-space scene (--scene openspace) grades x, y and z alike (src/graded_open.hpp): per axis
    C coarse | m ramp cells (coarse -> fine) | 2q fine | m ramp cells | C coarse,   N = 2 (C + m + q)
    q = ceil(radius / fine) + pad,  ramp: fine * r^j (j = 1..m) while < coarse,  centre E node c = N/2 + 1
with positions summed outward from the centre. This tool re-types those rules (it shares no code with the solver) and

  layout  N DX_NM FINE_NM RADIUS_NM [--ratio R] [--pad P] [--pml P] [--nfreq F] [--time-fs T | --steps S] [--fp32] [--outer]
        (default: the inner layout, TF/SF and flux box inside the fine block, pad 8; --outer: the legacy layout, pad 2)
        the axis (cells, fine / ramp / coarse), distances from the sphere surface to the flux box / TF-SF box / CPML,
        dt, steps, cells and a memory estimate; and two uniform fine grids for comparison: UFp (spacing FINE_NM, the
        flux box at the same distance from the centre, rounded up to a whole cell) and UFm (the smallest gridN the
        uniform scene accepts at FINE_NM: margin >= 2 cells, even). One RES line.
  axischeck AUDIT.json    the solver's node tables (FDTD_GEOM_AUDIT with FDTD_NU_FINE_NM) == this rebuild (1e-12 of the
        coarse spacing, and the count of bit-identical entries), the layout numbers and dt
  fillcheck AUDIT.json    the solver's material points (Ex, Ez, Ey) == this tool's own fill (its own positions, the
        sphere test sqrt(x^2 + z^2 + y^2) - r <= 0 of src/geometry.hpp, scenes 1-4), exactly
  ramp    N DX_NM FINE_NM RADIUS_NM [--ratio R] [--pad P] [--pml P] [--nfreq F] [--bug-dual]
        the exact 1-D lattice reflectance of the graded incident line (the ramps' own reflection) at the scene's
        wavelengths (300..900 nm, F samples), between the low and the high flux-box faces; --bug-dual: the reflectance
        of the 3-D lattice with FDTD_NU_BUG_DUAL=z (primal width in the E update) against the correct line, and the
        leak it implies for a vacuum run (|dr|^2 x TF/SF box face area / (pi r^2), an order-of-magnitude estimate)
  rampcheck FILE N DX_NM FINE_NM RADIUS_NM [...]   nu_ramp_reflection.dat of a graded run against `ramp`: measured
        max R (low face), predicted max R, their ratio, the R(lambda) correlation, the floor (high face). RES line.
  selftest

Exit codes: 0 ok, 1 a check failed, 2 cannot judge. Wavelength grid: the scene's default (300 + 600 (i-1)/(F-1) nm).
"""
import json
import math
import sys

import numpy as np

C0 = 2.99792458e8          # the scene's c (Simulation::c)
PI_S = 3.14159265358979    # the scene's pi
EPSO = 8.8541878128e-12
MUO = 4.0 * PI_S * 1.0e-7
MAX_RATIO = 1.2


# ------------------------------------------------------------------ axis (re-typed rules, metres)
def ramp_cells(fine, coarse, ratio):
    if not (0 < fine < coarse): raise ValueError('the fine spacing must be positive and below the coarse one')
    if not (ratio > 1.0): raise ValueError('the grading ratio must be > 1')
    if ratio > MAX_RATIO * (1 + 1e-12): raise ValueError('grading ratio %g exceeds the limit 1.2' % ratio)
    s, j = [], 1
    while True:
        v = fine * math.pow(ratio, float(j))
        if not (v < coarse * (1 - 1e-9)): break
        s.append(v); j += 1
    return s


def axis(N, coarse, fine, ratio, pad, radius):
    """dict: N, c, q, m, C, dH[0..N+1], dE, pE, pH (metres, positions relative to the centre E node)"""
    if N % 2: raise ValueError('odd gridN')
    s = ramp_cells(fine, coarse, ratio); m = len(s)
    q = int(math.ceil(radius / fine - 1e-9)) + pad
    C = N // 2 - q - m
    if C < 1: raise ValueError('gridN too small')
    dH = [coarse] * (N + 2)
    a = C + 1
    for j in range(m):
        dH[a + j] = s[m - 1 - j]; dH[a + m + 2 * q + j] = s[j]
    for k in range(a + m, a + m + 2 * q): dH[k] = fine
    dE = [coarse] + [0.5 * (dH[k - 1] + dH[k]) for k in range(1, N + 2)]
    c = N // 2 + 1
    pE = [0.0] * (N + 2); pH = [0.0] * (N + 2)
    j = 1
    while c + j <= N + 1:
        pE[c + j] = pE[c + j - 1] + dH[c + j - 1]; pE[c - j] = -pE[c + j]; j += 1
    pE[0] = pE[1] - dH[0]
    for k in range(N + 1): pH[k] = 0.5 * (pE[k] + pE[k + 1])
    pH[N + 1] = pE[N + 1] + 0.5 * dH[N + 1]
    return dict(N=N, c=c, q=q, m=m, C=C, dH=dH, dE=dE, pE=pE, pH=pH, coarse=coarse, fine=fine)


def opt(a, k, d):
    return type(d)(a[a.index(k) + 1]) if k in a else d


def args_axis(a):
    N = int(a[0]); dx = float(a[1]) * 1e-9; h = float(a[2]) * 1e-9; r = float(a[3]) * 1e-9
    ratio = opt(a, '--ratio', 1.2); pad = opt(a, '--pad', 2 if '--outer' in a else 8)   # the scene's defaults
    return axis(N, dx, h, ratio, pad, r), r, ratio, pad


# ------------------------------------------------------------------ 1-D lattice of the incident line
def lattice_r(dH, dE_used, coarse, kr, kt, lam_m, dt):
    """reflection amplitude at node kr of the z lattice, a pure forward wave at kt (both in a coarse region)"""
    w = 2 * math.pi * C0 / lam_m
    W = (2.0 / dt) * np.sin(0.5 * w * dt)
    K2 = (W / C0) ** 2
    q = np.arccos(1 - 0.5 * K2 * coarse * coarse + 0j); q = np.where(q.imag < 0, np.conj(q), q)
    Ep = np.exp(1j * q); Ec = np.ones_like(Ep)
    for k in range(kt, kr - 1, -1):
        Em = Ec - dH[k - 1] * ((Ep - Ec) / dH[k] + K2 * dE_used[k] * Ec)
        Ep, Ec = Ec, Em
    em = np.exp(-1j * q); ep = np.exp(1j * q)
    A = (Ec - Ep * ep) / (em - ep); B = Ep - A
    return B / A


def lams(nf):
    return np.array([300.0e-9 + (i - 1) * 600.0e-9 / (nf - 1) for i in range(1, nf + 1)])


def ramp_pred(L, pml, nf, bug_dual=False):
    ntff = pml + 6; N = L['N']
    dt = L['fine'] / (2.0 * C0)
    lam = lams(nf)
    r = lattice_r(L['dH'], L['dE'], L['coarse'], ntff, N + 2 - ntff, lam, dt)
    if not bug_dual:
        return lam, np.abs(r) ** 2
    rb = lattice_r(L['dH'], L['dH'], L['coarse'], ntff, N + 2 - ntff, lam, dt)
    return lam, np.abs(rb - r) ** 2


# ------------------------------------------------------------------ commands
def cmd_layout(a):
    L, r, ratio, pad = args_axis(a)
    P = opt(a, '--pml', 12); nf = opt(a, '--nfreq', 50)
    N = L['N']; outer = '--outer' in a
    if outer:   # legacy layout (FDTD_NU_OUTER=1): TF/SF and flux box on the coarse cells
        tfsf, ntff = P + 3, P + 6
        ok = L['C'] >= ntff + 1; why = 'C < ntff + 1 = %d' % (ntff + 1)
    else:       # inner layout (default): TF/SF at C + m + 3, flux box 3 cells further in; CPML and QSCA2 (P+2) coarse
        tfsf = L['C'] + L['m'] + 3; ntff = tfsf + 3
        gap = (L['c'] - ntff) - int(math.ceil(r / L['fine'] - 1e-9))
        ok = L['C'] >= P + 3 and gap >= 2; why = 'C %d < P + 3 = %d' % (L['C'], P + 3) if L['C'] < P + 3 else 'flux box %d fine cells outside the sphere (pad >= 7)' % gap
    dt = L['fine'] / (2.0 * C0)
    steps = int(math.ceil(opt(a, '--time-fs', 0.0) * 1e-15 / dt - 1e-9)) if '--time-fs' in a else opt(a, '--steps', 0)
    pE = L['pE']
    d_flux = pE[N + 2 - ntff]; d_tf = pE[N + 2 - tfsf]; d_pml = pE[N + 2 - P]
    b = 4 if '--fp32' in a else 8
    def mem(n):   # fields + CPML psi (24 slabs of P cells) + material maps + flux-box accumulators (24 faces, complex fp64)
        nf_ = (n - 2 * ntff + 3)
        return (6 * (n + 2) ** 3 * b + 24 * P * (n + 2) ** 2 * b + 3 * (n + 2) ** 3 + 24 * nf_ * nf_ * (nf + 1) * 16) / 2 ** 20
    h = L['fine']
    nu_ = P + 6                                                         # the uniform scene's flux-box offset
    nup = 2 * (int(math.ceil(d_flux / h - 1e-9)) + nu_) - 2           # UFp: (N+2)/2 - ntff = ceil(d_flux / h)
    num = int(math.ceil(2.0 * (r / h + nu_ + 2.0) - 2.0)); num += num % 2   # UFm: the scene's check_geometry minimum
    print('graded: N %d  fine %.4g nm x %d cells, ramp %d cells each side (ratio %.6g), coarse %.4g nm x %d cells per end; '
          'edge %.3f nm; %s' % (N, h * 1e9, 2 * L['q'], L['m'], ratio, L['coarse'] * 1e9, L['C'], (pE[N + 1] - pE[1]) * 1e9,
                                ('layout accepted (%s)' % ('legacy layout' if outer else 'inner layout')) if ok else 'REFUSED: ' + why))
    print('  from the sphere surface (r %.4g nm): flux box %.3f nm, TF/SF box %.3f nm, CPML inner edge %.3f nm'
          % (r * 1e9, (d_flux - r) * 1e9, (d_tf - r) * 1e9, (d_pml - r) * 1e9))
    print('  dt %.9e s, steps %d (%.2f fs); cells %.4g M; memory estimate %.0f MB (fp%d fields, fp64 DFT faces)'
          % (dt, steps, steps * dt * 1e15, N ** 3 / 1e6, mem(N), 8 * b))
    print('  UFp (uniform %.4g nm, flux box at >= the same distance): gridN %d, cells %.4g M (graded / UFp = %.3f), memory %.0f MB'
          % (h * 1e9, nup, nup ** 3 / 1e6, N ** 3 / nup ** 3, mem(nup)))
    print('  UFm (uniform %.4g nm, the smallest layout the scene accepts): gridN %d, cells %.4g M (graded / UFm = %.3f)'
          % (h * 1e9, num, num ** 3 / 1e6, N ** 3 / num ** 3))
    nuc = 2 * (int(math.ceil(d_pml / h - 1e-9)) + P) - 2                # UFc: (N+2)/2 - P = ceil(d_pml / h)
    print('  UFc (uniform %.4g nm, the CPML as far from the centre, what grading buys): gridN %d, cells %.4g M (graded / UFc = %.3f)'
          % (h * 1e9, nuc, nuc ** 3 / 1e6, N ** 3 / nuc ** 3))
    print('RES N=%d cells=%d dt=%.9e steps=%d ufp=%d ufm=%d ufc=%d ratio_ufp=%.4f mem=%.0f mem_ufp=%.0f d_flux_nm=%.4f ok=%d'
          % (N, N ** 3, dt, steps, nup, num, nuc, N ** 3 / nup ** 3, mem(N), mem(nup), d_flux * 1e9, int(ok)))
    return 0 if ok else 1


def load_audit(p):
    d = json.load(open(p))
    if 'graded' not in d or 'axes' not in d: raise ValueError('%s is not the audit of a graded run' % p)
    g = d['graded']
    L = axis(int(d['gridN']), g['coarse_m'], g['fine_m'], g['ratio'], int(g['pad']), g['radius_m'])
    return d, g, L


def cmd_axischeck(p):
    d, g, L = load_audit(p)
    worst, nsame, ntot = 0.0, 0, 0
    for a in ('x', 'y', 'z'):
        for fam, ref in (('E', L['pE']), ('H', L['pH'])):
            t = d['axes'][a][fam]
            if len(t) != len(ref): print('table %s.%s has %d entries, expected %d' % (a, fam, len(t), len(ref))); return 1
            for u, v in zip(t, ref):
                worst = max(worst, abs(u - v * 1e9)); ntot += 1; nsame += (u == float('%.17g' % (v * 1e9)))
    dt = g['fine_m'] / (2.0 * C0)
    lay = all(int(g[k]) == L[k] for k in ('q', 'm', 'C', 'c'))
    ddt = abs(g['dt'] / dt - 1)
    rel = worst / (g['coarse_m'] * 1e9)
    print('solver node tables vs this rebuild: max |d| %.3e nm (%.1e of the coarse spacing), %d of %d entries bit-identical; '
          'layout q m C c %s; dt rel %.1e' % (worst, rel, nsame, ntot, 'equal' if lay else 'DIFFER', ddt))
    return 0 if (rel <= 1e-12 and lay and ddt <= 1e-14) else 1


def cmd_fillcheck(p):
    d, g, L = load_audit(p)
    N = L['N']; r = g['radius_m']; rc = g['core_radius_m']; sc = int(g['scene'])
    shapes = {1: [(r, 2)], 2: [(r, 2), (rc, 1)], 3: [(r, 1)], 4: []}[sc]
    pE, pH = L['pE'], L['pH']
    def mat(x, z, y):
        m = 0
        for rr, mm in shapes:
            if math.sqrt(x * x + z * z + y * y) - rr <= 0.0: m = mm
        return m
    comps = {'Ex': (pH, pE, pE, (1, N), (1, N + 1), (1, N + 1)),   # (x table, y table, z table, i, j, k ranges)
             'Ez': (pE, pE, pH, (1, N + 1), (1, N + 1), (1, N)),
             'Ey': (pE, pH, pE, (1, N + 1), (1, N), (1, N + 1))}
    got = {q['comp']: set(tuple(t) for t in q['points']) for q in d['points'] if q['name'].startswith('scatterer.')}
    bad = 0; tot = 0
    for cn, (X, Y, Z, ri, rj, rk) in comps.items():
        # only the sphere's bounding box can hold points (every other sample is vacuum: checked through the counts)
        R = max([s[0] for s in shapes] + [0.0])
        ii = [i for i in range(ri[0], ri[1] + 1) if abs(X[i]) <= R]
        jj = [j for j in range(rj[0], rj[1] + 1) if abs(Y[j]) <= R]
        kk = [k for k in range(rk[0], rk[1] + 1) if abs(Z[k]) <= R]
        mine = set()
        for i in ii:
            for j in jj:
                for k in kk:
                    m = mat(X[i], Z[k], Y[j])
                    if m: mine.add((i, j, k, m))
        g_ = got.get(cn, set())
        bad += len(mine ^ g_); tot += len(mine)
        print('  %s: solver %d points, this tool %d, symmetric difference %d' % (cn, len(g_), len(mine), len(mine ^ g_)))
    print('material maps vs this tool\'s own fill (scene %d): %d points, %d differ' % (sc, tot, bad))
    return 0 if bad == 0 else 1


def cmd_ramp(a):
    L, r, ratio, pad = args_axis(a)
    P = opt(a, '--pml', 12); nf = opt(a, '--nfreq', 50)
    bug = '--bug-dual' in a
    lam, R = ramp_pred(L, P, nf, bug)
    if bug:
        tf = P + 3; W = L['pE'][L['N'] + 2 - tf] - L['pE'][tf]
        est = R.max() * W * W / (math.pi * r * r)
        print('FDTD_NU_BUG_DUAL=z: |r_bug - r_line|^2 max %.4e (at %.1f nm); vacuum leak estimate max |Q| ~ %.2e '
              '(x TF/SF face %.1f nm square / pi r^2)' % (R.max(), lam[np.argmax(R)] * 1e9, est, W * 1e9))
        print('RES bugR=%.6e leakQ=%.6e' % (R.max(), est))
        return 0
    print('ramps\' own reflection of the graded line (exact lattice, between the flux faces): max R %.4e at %.1f nm, '
          'min %.4e' % (R.max(), lam[np.argmax(R)] * 1e9, R.min()))
    print('RES predR=%.6e' % R.max())
    return 0


def cmd_rampcheck(a):
    try:
        f = np.loadtxt(a[0], comments='#')
        L, r, ratio, pad = args_axis(a[1:])
        P = opt(a, '--pml', 12)
        lam, R = ramp_pred(L, P, len(f))
        if np.abs(f[:, 0] * 1e-9 - lam).max() > 1e-15: raise ValueError('wavelength grid differs')
    except Exception as e:
        print('CANNOT JUDGE:', e); return 2
    mr, fl, pr = f[:, 1].max(), f[:, 2].max(), R.max()
    cc = float(np.corrcoef(f[:, 1], R)[0, 1]) if R.std() > 0 and f[:, 1].std() > 0 else float('nan')
    print('measured max R (low face) %.4e, floor (high face) %.4e; lattice max R %.4e; measured/lattice %.4f; correlation %.4f'
          % (mr, fl, pr, mr / pr, cc))
    print('RES maxR=%.6e floor=%.6e predR=%.6e ratio=%.6f corr=%.6f' % (mr, fl, pr, mr / pr, cc))
    return 0


# ------------------------------------------------------------------ self-test
def selftest():
    ok = True
    def chk(name, c, v):
        nonlocal ok; ok &= bool(c); print('  [%s] %s: %s' % ('OK' if c else 'FAIL', name, v))
    L = axis(160, 4e-9, 1e-9, 2 ** 0.25, 2, 40e-9)
    dH = L['dH']; N = 160; c = L['c']
    chk('layout N = 2 (C + m + q)', N == 2 * (L['C'] + L['m'] + L['q']) and (L['q'], L['m'], L['C']) == (42, 7, 31), (L['q'], L['m'], L['C']))
    chk('mirror-symmetric spacings', all(dH[c - 1 - j] == dH[c + j] for j in range(c)), 'exact')
    chk('exact mirror positions', all(L['pE'][c + j] == -L['pE'][c - j] for j in range(1, c)), 'exact')
    chk('neighbour ratio <= 2^(1/4)', max(max(dH[k] / dH[k - 1], dH[k - 1] / dH[k]) for k in range(1, N + 2)) <= 2 ** 0.25 * (1 + 1e-9), 'ok')
    # a uniform line reflects nothing; the ramps reflect at order (k dz)^4 in power: halving both spacings -> ~1/16
    U = dict(L); U['dH'] = [4e-9] * (N + 2); U['dE'] = [4e-9] * (N + 2); U['fine'] = 1e-9
    _, R0 = ramp_pred(U, 12, 11)
    chk('uniform line: R = 0 (roundoff)', R0.max() < 1e-24, '%.1e' % R0.max())
    _, R1 = ramp_pred(L, 12, 11)
    L2 = axis(2 * 160, 2e-9, 0.5e-9, 2 ** 0.25, 4, 40e-9)
    _, R2 = ramp_pred(L2, 12, 11)
    chk('ramp reflection > 0 and ~ (k dz)^4 (halved spacings: ratio in [1/30, 1/8])', R1.max() > 0 and 1 / 30 < R2.max() / R1.max() < 1 / 8,
        '%.3e -> %.3e (%.4f)' % (R1.max(), R2.max(), R2.max() / R1.max()))
    Ls = axis(220, 4e-9, 1e-9, 1.05, 2, 40e-9)   # 28 ramp cells: C = 40 >= ntff + 1
    _, Rs = ramp_pred(Ls, 12, 11)
    chk('a gentler ramp (ratio 1.05) reflects less than 2^(1/4)', Rs.max() < R1.max(), '%.3e < %.3e' % (Rs.max(), R1.max()))
    _, Rb = ramp_pred(L, 12, 11, bug_dual=True)
    chk('FDTD_NU_BUG_DUAL=z model reflects far more than the ramps', Rb.max() > 100 * R1.max(), '%.3e vs %.3e' % (Rb.max(), R1.max()))
    for bad in ((161, 4e-9, 1e-9, 1.2, 2, 40e-9), (96, 4e-9, 1e-9, 1.2, 2, 40e-9), (160, 4e-9, 1e-9, 1.25, 2, 40e-9), (160, 4e-9, 4e-9, 1.2, 2, 40e-9)):
        try: axis(*bad); chk('refused %s' % (bad,), False, 'accepted')
        except ValueError as e: chk('refused (%s)' % e, True, 'ok')
    return ok


def main(a):
    if not a or a[0] in ('-h', '--help'): print(__doc__); return 2
    cmd = a[0]
    try:
        if cmd == 'selftest': return 0 if selftest() else 1
        if cmd == 'layout': return cmd_layout(a[1:])
        if cmd == 'axischeck': return cmd_axischeck(a[1])
        if cmd == 'fillcheck': return cmd_fillcheck(a[1])
        if cmd == 'ramp': return cmd_ramp(a[1:])
        if cmd == 'rampcheck': return cmd_rampcheck(a[1:])
    except (ValueError, IndexError, KeyError, OSError) as e:
        print('CANNOT JUDGE:', e); return 2
    print(__doc__); return 2


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
