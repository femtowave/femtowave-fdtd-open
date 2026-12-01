#!/usr/bin/env python3
"""rcwa1d.py -- reference for a 1-D periodic (lamellar) grating stack: RCWA, s and p, at a fixed in-plane wavevector.

The grating reference of the example in #70 (H3). Written from the textbook (Moharam et al. 1995 for the modal method,
Li 1996 for the factorization of the p case); the only project code it calls is tools/tmm_oblique.py, for the material
reader and the uniform-medium wavevector branch.

Geometry: lines along y, period L along x, plane of incidence x-z (phi = 0), light from the ambient towards +z.
Stack: ambient | layer 1 | ... | layer N | substrate. A layer is uniform (one eps) or a list of segments
(x0, x1, eps) covering [0, L). s: E along y (TE); p: H along y (TM).

Conventions: the same as tools/tmm_oblique.py (e^{-iwt}, Im eps > 0 = loss, r_s an E_y ratio, r_p an H_y ratio in the
Azzam-Bashara sign, rho = r_p/r_s = tan Psi e^{i Delta}). The zeroth-order r of a stack with no grating therefore equals
tmm_oblique's r, which the selftest checks.

Method: Fourier harmonics m = -M..M. s: kz^2 = eig([[eps]] - Kx^2) (Laurent rule). p: kz^2 = eig([[1/eps]]^-1 (I - Kx
[[eps]]^-1 Kx)) (Li's inverse rule), tangential partner E_x = [[1/eps]] dHy/dz. Layers are joined by a reflection-matrix
recursion from the substrate up, which only multiplies by decaying phase factors, so thick or absorbing layers are
stable.

Usage:
  rcwa1d.py spectrum --period NM --deg THETA --orders M [--ambient MAT] --substrate MAT
                     [--grating H_NM FILL MAT_LINE MAT_GAP]... [--layer D_NM MAT]...   (layers in the order given)
                     --lmin NM --lmax NM [--n N]
      FILL = line width / period, line centred in the cell. MAT: a number or a materials/*.json file.
      Columns: lambda_nm theta_deg R0s R0p Rs Rp Ts Tp Psi_deg Delta_deg Re_r0s Im_r0s Re_r0p Im_r0p
      (R0 = zeroth order; R = all propagating reflected orders; T = power into the substrate: all propagating
      orders for a lossless substrate, and for an absorbing one the Re(kz/eps)-weighted |t|^2 summed over every
      order, i.e. the power entering it)
  rcwa1d.py selftest
Python: grating(layers, eps_amb, eps_sub, lam_m, k_par, period_m, M) -> dict per polarisation.
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tmm_oblique as TM

C0 = 299792458.0


def _toeplitz(segments, period, M):
    """[[f]]_{mn} = f_{m-n} for a piecewise-constant f given as (x0, x1, value) segments covering [0, period)."""
    n = np.arange(-2 * M, 2 * M + 1); c = np.zeros(len(n), dtype=complex)
    for x0, x1, v in segments:
        nz = n != 0
        c[~nz] += v * (x1 - x0) / period
        g = 2 * np.pi * n[nz] / period
        c[nz] += v * (np.exp(-1j * g * x1) - np.exp(-1j * g * x0)) / (-1j * g * period)
    idx = np.arange(2 * M + 1)
    return c[(idx[:, None] - idx[None, :]) + 2 * M]


def _branch(kz):
    flip = (kz.imag < 0) | ((np.abs(kz.imag) <= 1e-12 * np.abs(kz)) & (kz.real < 0))
    return np.where(flip, -kz, kz)


def _modes(layer, pol, Kx, period, M):
    """(W, V, kz) of a layer in units of k0. Uniform layers are diagonal and exact."""
    if not isinstance(layer, (list, tuple)):
        e = complex(layer); kz = TM._kz(e, 1.0, Kx); I = np.eye(len(Kx), dtype=complex)
        return I, np.diag(kz if pol == "s" else kz / e), kz
    E = _toeplitz(layer, period, M); K = np.diag(Kx)
    if pol == "s":
        lam2, W = np.linalg.eig(E - K @ K); kz = _branch(np.sqrt(lam2 + 0j)); return W, W @ np.diag(kz), kz
    A = _toeplitz([(x0, x1, 1.0 / v) for x0, x1, v in layer], period, M)
    lam2, W = np.linalg.eig(np.linalg.solve(A, np.eye(len(Kx)) - K @ np.linalg.solve(E, K)))
    kz = _branch(np.sqrt(lam2 + 0j)); return W, A @ W @ np.diag(kz), kz


def grating(layers, eps_amb, eps_sub, lam_m, k_par, period_m, M):
    """layers: list of (thickness_m, layer) with layer = eps or [(x0_m, x1_m, eps), ...]. Returns, per polarisation,
    the complex zeroth-order r and t vectors over orders, the power R summed over propagating reflected orders, and the
    power T into the substrate (propagating orders; every order when the substrate absorbs, see the usage line)."""
    k0 = 2 * np.pi / lam_m; m = np.arange(-M, M + 1)
    Kx = (k_par + 2 * np.pi * m / period_m) / k0
    seg = lambda L: L if not isinstance(L, (list, tuple)) else [(x0 / period_m, x1 / period_m, v) for x0, x1, v in L]
    med = [eps_amb] + [seg(L) for _, L in layers] + [eps_sub]
    thick = [d * k0 for d, _ in layers]
    out = {}
    for pol in ("s", "p"):
        modes = [_modes(L, pol, Kx, 1.0, M) for L in med]
        n = len(Kx); I = np.eye(n, dtype=complex)
        R = np.zeros((n, n), dtype=complex); Ts = []           # R: reflection seen at the top of the medium below
        for j in range(len(med) - 2, -1, -1):
            Wa, Va, _ = modes[j]; Wb, Vb, _ = modes[j + 1]
            X = np.linalg.solve(Wa, Wb @ (I + R)); Y = np.linalg.solve(Va, Vb @ (I - R))
            S = np.linalg.inv(X + Y); Rb = (X - Y) @ S; Tj = 2 * S
            Ts.append(Tj)
            if j > 0:
                ph = np.diag(np.exp(1j * modes[j][2] * thick[j - 1])); R = ph @ Rb @ ph
            else:
                R = Rb
        Ts = Ts[::-1]
        inc = np.zeros(n, dtype=complex); inc[M] = 1.0
        r = R @ inc
        a = Ts[0] @ inc
        for j in range(1, len(med) - 1):
            a = Ts[j] @ (np.exp(1j * modes[j][2] * thick[j - 1]) * a)
        t = a
        kza = TM._kz(complex(eps_amb), 1.0, Kx); kzs = TM._kz(complex(eps_sub), 1.0, Kx)
        if pol == "s":
            fr, ft, f0 = kza, kzs, kza[M]
        else:
            fr, ft, f0 = kza / eps_amb, kzs / eps_sub, kza[M] / eps_amb
        prop_r = (np.abs(kza.imag) < 1e-12) & (kza.real > 0); prop_t = (np.abs(kzs.imag) < 1e-12) & (kzs.real > 0) if np.isreal(eps_sub) else np.ones(n, bool)
        Rp = np.sum(np.where(prop_r, np.real(fr) / np.real(f0) * np.abs(r) ** 2, 0.0))
        Tp = np.sum(np.where(prop_t, np.real(ft) / np.real(f0) * np.abs(t) ** 2, 0.0))
        out[pol] = {"r": r, "t": t, "r0": r[M], "R0": abs(r[M]) ** 2, "R": Rp, "T": Tp}
    return out


def _line(period, fill, e_line, e_gap):
    w = fill * period; x0 = 0.5 * (period - w); x1 = x0 + w
    if fill <= 0: return e_gap
    if fill >= 1: return e_line
    return [(0.0, x0, e_gap), (x0, x1, e_line), (x1, period, e_gap)]


def selftest():
    nbad = 0
    def chk(name, ok, detail):
        nonlocal nbad
        nbad += 0 if ok else 1
        print("  %s %-60s %s" % ("ok  " if ok else "FAIL", name, detail))
    lam = 633e-9; k0 = 2 * np.pi / lam; P = 400e-9
    eSi = 15.1 + 0.15j; eOx = 2.13
    # 1. fill 0 and fill 1 reduce to the flat stack: r0 equals tmm_oblique, every other order is zero
    worst = 0.0
    for fill, el in ((0.0, eSi), (1.0, eSi)):
        for thd in (0.0, 30.0, 65.0):
            kp = k0 * np.sin(np.radians(thd))
            g = grating([(120e-9, _line(P, fill, el, 1.0)), (80e-9, eOx)], 1.0, eSi, lam, kp, P, 7)
            e_layer = el if fill >= 1 else 1.0
            t = TM.stack([1.0, e_layer, eOx, eSi], [120e-9, 80e-9], 2 * np.pi * C0 / lam, kp)
            for pol in ("s", "p"):
                worst = max(worst, abs(g[pol]["r0"] - t["r_" + pol]), np.max(np.abs(np.delete(g[pol]["r"], 7))))
    chk("fill 0 and 1, 0/30/65 deg, s and p: r0 vs tmm_oblique, other orders 0", worst < 1e-12, "max %.1e" % worst)
    # 1b. a 'grating' made of segments that all have the same eps is the same flat stack
    seg_same = [(0.0, 100e-9, eSi), (100e-9, 300e-9, eSi), (300e-9, P, eSi)]
    g = grating([(120e-9, seg_same)], 1.0, eOx, lam, k0 * np.sin(np.radians(40)), P, 9)
    t = TM.stack([1.0, eSi, eOx], [120e-9], 2 * np.pi * C0 / lam, k0 * np.sin(np.radians(40)))
    e1b = max(abs(g["s"]["r0"] - t["r_s"]), abs(g["p"]["r0"] - t["r_p"]))
    chk("segmented layer with equal eps (eigen path) vs tmm_oblique", e1b < 1e-10, "%.1e" % e1b)
    # 2. lossless grating: R + T = 1 summed over propagating orders
    worst = 0.0
    for thd in (0.0, 20.0, 50.0):
        for M in (5, 15):
            g = grating([(150e-9, _line(P, 0.4, 12.0, 1.0)), (60e-9, 2.1)], 1.0, 2.25, lam, k0 * np.sin(np.radians(thd)), P, M)
            for pol in ("s", "p"):
                worst = max(worst, abs(g[pol]["R"] + g[pol]["T"] - 1))
    chk("lossless grating, 0/20/50 deg, M 5 and 15: R + T = 1", worst < 1e-10, "max %.1e" % worst)
    # 3. convergence in the number of orders (p converges with Li's rule)
    ref = grating([(120e-9, _line(P, 0.35, eSi, 1.0))], 1.0, eSi, lam, k0 * np.sin(np.radians(40)), P, 60)
    conv = []
    for M in (10, 20, 40):
        g = grating([(120e-9, _line(P, 0.35, eSi, 1.0))], 1.0, eSi, lam, k0 * np.sin(np.radians(40)), P, M)
        conv.append(max(abs(g["s"]["r0"] - ref["s"]["r0"]), abs(g["p"]["r0"] - ref["p"]["r0"])))
    chk("Si lines on Si, 40 deg: |r0(M) - r0(60)| decreases, M=40 < 1e-3", conv[0] > conv[1] > conv[2] and conv[2] < 1e-3,
        "M 10/20/40: %.1e %.1e %.1e" % tuple(conv))
    # 4. reverse: the Laurent rule for p converges more slowly (the reason Li's rule is used); a swapped s/p is caught
    def laurent_p(M):
        global _modes
        good = _modes
        def bad(layer, pol, Kx, period, M_):
            if pol == "p" and isinstance(layer, (list, tuple)):
                E = _toeplitz(layer, period, M_); K = np.diag(Kx)
                lam2, W = np.linalg.eig(E @ (np.eye(len(Kx)) - K @ np.linalg.solve(E, K)))
                kz = _branch(np.sqrt(lam2 + 0j)); return W, np.linalg.solve(E, W @ np.diag(kz)), kz
            return good(layer, pol, Kx, period, M_)
        _modes = bad
        try:
            return grating([(120e-9, _line(P, 0.35, eSi, 1.0))], 1.0, eSi, lam, k0 * np.sin(np.radians(40)), P, M)["p"]["r0"]
        finally:
            _modes = good
    el = abs(laurent_p(20) - ref["p"]["r0"]); eli = conv[1]
    chk("reverse: Laurent rule for p at M=20 is worse than Li's rule", el > 3 * eli, "Laurent %.1e vs Li %.1e" % (el, eli))
    g = grating([(120e-9, _line(P, 0.35, eSi, 1.0))], 1.0, eSi, lam, k0 * np.sin(np.radians(40)), P, 20)
    chk("reverse: s and p differ on a grating (a swap would be visible)", abs(g["s"]["r0"] - g["p"]["r0"]) > 1e-2,
        "|r0s - r0p| %.2f" % abs(g["s"]["r0"] - g["p"]["r0"]))
    # 5. translation (#71 review): shifting the cell by d multiplies order m by exp(-i m G d); the opposite sign must
    # fail. Exact at any M, and it pins the sign and phase of the Fourier coefficients, which the flat limits cannot see.
    # Asymmetric, lossy two-line cell on a layer on Si.
    Pa = 900e-9; G = 2 * np.pi / Pa; ea = 2.25 + 0.3j; kp = k0 * np.sin(np.radians(20)); Ma = 25
    cell = [(0.0, 100e-9, 1.0), (100e-9, 250e-9, eSi), (250e-9, 400e-9, 1.0), (400e-9, 700e-9, ea), (700e-9, Pa, 1.0)]
    def shifted(c, d):
        out = []
        for x0, x1, v in c:
            a, b = (x0 + d) % Pa, (x1 + d) % Pa
            if b <= a and x1 - x0 > 0:
                out += [(a, Pa, v)] + ([(0.0, b, v)] if b > 0 else [])
            else:
                out.append((a, b, v))
        return sorted(out)
    run = lambda c, k: grating([(150e-9, c), (60e-9, eOx)], 1.0, eSi, lam, k, Pa, Ma)
    g0 = run(cell, kp); d = 137e-9; g1 = run(shifted(cell, d), kp)
    m = np.arange(-Ma, Ma + 1); sel = np.abs(m) <= 2
    good = max(np.max(np.abs(g1[q]["r"][sel] - g0[q]["r"][sel] * np.exp(-1j * m[sel] * G * d))) for q in "sp")
    wrong = min(np.max(np.abs(g1[q]["r"][sel] - g0[q]["r"][sel] * np.exp(+1j * m[sel] * G * d))) for q in "sp")
    chk("translation by 137 nm: r_m -> r_m exp(-i m G d), |m| <= 2, s and p", good < 1e-10, "max %.1e" % good)
    chk("reverse: the opposite phase sign is far off", wrong > 1e-2, "min %.1e" % wrong)
    # 6. reciprocity of the specular order on the same asymmetric cell: r0(k_par) = r0(-k_par), exact at any M
    gm = run(cell, -kp)
    rec = max(abs(gm[q]["r0"] - g0[q]["r0"]) for q in "sp")
    chk("reciprocity, asymmetric lossy cell: r0(k_par) = r0(-k_par), s and p", rec < 1e-10, "max %.1e" % rec)
    print("rcwa1d selftest %s (%d failures)" % ("passed" if nbad == 0 else "FAILED", nbad))
    return nbad == 0


def main(a):
    if not a or a[0] in ("-h", "--help"):
        print(__doc__); return 0
    if a[0] == "selftest":
        return 0 if selftest() else 1
    if a[0] != "spectrum":
        print(__doc__); return 2
    o = lambda k, d=None: a[a.index(k) + 1] if k in a else d
    P = float(o("--period")) * 1e-9; thd = float(o("--deg", 0)); M = int(o("--orders", 20))
    lam = np.linspace(float(o("--lmin")), float(o("--lmax")), int(o("--n", 51)))
    spec = []
    for i, x in enumerate(a):
        if x == "--grating": spec.append(("g", float(a[i + 1]) * 1e-9, float(a[i + 2]), a[i + 3], a[i + 4]))
        if x == "--layer": spec.append(("l", float(a[i + 1]) * 1e-9, a[i + 2]))
    print("# rcwa1d  period=%g nm  deg=%g  orders=+-%d  (conventions of tmm_oblique.py)" % (P * 1e9, thd, M))
    print("# lambda_nm theta_deg R0s R0p Rs Rp Ts Tp Psi_deg Delta_deg Re_r0s Im_r0s Re_r0p Im_r0p")
    for l in lam:
        ea = TM._material(o("--ambient", "1"), l)[0] if np.ndim(TM._material(o("--ambient", "1"), l)) else TM._material(o("--ambient", "1"), l)
        es = np.atleast_1d(TM._material(o("--substrate"), l))[0]; ea = np.atleast_1d(ea)[0]
        layers = []
        for s in spec:
            if s[0] == "g":
                layers.append((s[1], _line(P, s[2], np.atleast_1d(TM._material(s[3], l))[0], np.atleast_1d(TM._material(s[4], l))[0])))
            else:
                layers.append((s[1], np.atleast_1d(TM._material(s[2], l))[0]))
        kp = np.real(np.sqrt(ea)) * 2 * np.pi / (l * 1e-9) * np.sin(np.radians(thd))
        g = grating(layers, ea, es, l * 1e-9, kp, P, M)
        ps, de = TM.psi_delta(g["s"]["r0"], g["p"]["r0"])
        print(" ".join("%.10e" % v for v in (l, thd, g["s"]["R0"], g["p"]["R0"], g["s"]["R"], g["p"]["R"], g["s"]["T"], g["p"]["T"],
                                            ps, de, g["s"]["r0"].real, g["s"]["r0"].imag, g["p"]["r0"].real, g["p"]["r0"].imag)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
