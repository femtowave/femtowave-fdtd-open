#!/usr/bin/env python3
"""flux_edge_check.py -- CPU check that the open-space flux box is an exact discrete Poynting balance (doc g4).

The flux box of scene_openspace.cu (finalize_flux_and_c4: EXT / ABS; ScatteredFluxBox::report: QSCA2) sums, per face,
Re(E_t x conj(H_t)) with E on the face plane and H averaged over the two half cells on either side (k_accum_*).
A tangential E component that sits on integer nodes along a tangential axis has its first and last sample on a box
edge. This tool evaluates the solver's face sums on fields that are exact source-free solutions of the frequency-domain
Yee equations (superpositions of discrete plane waves, half-step corrected), for which any exactly conservative
discrete box must return 0 to rounding:

    edge weight 0.5 (FDTD_FLUX_EDGE_W=0.5)  -> |sum| ~ 1e-14 for every box       (must pass)
    edge weight 1.0 (legacy default)        -> |sum| ~ 1e-3 .. 1                  (reverse test: must fail)

Part 2 (doc ff): the near-to-far-field transform on the outer box (ScatteredFluxBox::report, ff_NL_half / ff_NL,
FDTD_FARFIELD cuts and FDTD_FARFIELD_QUAD) uses the same samples: each sub-lattice pairs the tangential E on the face
with the two-cell H average, J = n x H and M = -n x E get the sample area, and the integer-node tangential index ends
on the box edges. The far field of an analytic point dipole (continuum fields sampled at the solver's positions) is
compared with the exact dipole far field:

    edge weight 0.5  -> amplitude error second order in 1/L (trapezoid rule on the integer-node index)  (must pass)
    edge weight 1.0  -> amplitude error ~ 0.27 / L_cells, first order (L = half-width of the box)       (reverse test)

The legacy coefficient reproduces the recorded "1/L law" of the far field (analytic dipole |F| / exact = 1.004702 at
gridN 140, n2 13; dielectric sphere Q_NTFF / Q_outer - 1 = +0.47 % at the same box). A third check: with the x PEC and
the y PMC symmetry planes, the half / quarter surface plus the solver's mirror-image rule equals the full surface,
with the edge weight on the true edges only (a sample on a symmetry plane is not an edge; reverse: weighting it too
must be caught).

Usage: flux_edge_check.py           exit 0 if the conservative rules pass and the legacy rules bite, 1 otherwise.
Units: dx = dy = dz = 1, c = 1, eps = mu = 1, Courant 0.5 (dt = 0.5), as the solver's default.
"""
import sys
import numpy as np

DT = 0.5
OFF = {'Ex': (.5, 0, 0), 'Ey': (0, .5, 0), 'Ez': (0, 0, .5), 'Hx': (0, .5, .5), 'Hy': (.5, 0, .5), 'Hz': (.5, .5, 0)}


def wt(w):
    return 2.0 / DT * np.sin(w * DT / 2.0)


class PlaneWave:
    """Exact discrete Yee plane wave: i wt H = -curl_e E, i wt E = curl_h H, with K = 2 sin(k/2) per axis."""

    def __init__(self, w, d, pol, amp):
        d = np.asarray(d, float); d /= np.linalg.norm(d)
        lo, hi, W = 0.0, 3.0, wt(w)
        for _ in range(200):                      # |K(k d)| = wt
            m = 0.5 * (lo + hi)
            lo, hi = (m, hi) if np.sum((2 * np.sin(m * d / 2)) ** 2) < W * W else (lo, m)
        self.k = 0.5 * (lo + hi) * d
        K = 2 * np.sin(self.k / 2)
        e = np.cross(np.cross(K, pol), K); e /= np.linalg.norm(e)
        self.E = amp * e
        self.H = np.cross(K, self.E) / W

    def f(self, comp, x, y, z):
        o = OFF[comp]
        ph = np.exp(-1j * (self.k[0] * (x + o[0]) + self.k[1] * (y + o[1]) + self.k[2] * (z + o[2])))
        return (self.E if comp[0] == 'E' else self.H)['xyz'.index(comp[1])] * ph


def box_sum(F, a, b, edge_w):
    """sum over the six faces of 0.5 Re(E x H*) . n, box E planes at a and b on every axis, exactly as the solver
    (face ranges of k_accum_*, H averaged over index f and f-1), integer-node tangential samples on the edges
    weighted edge_w. Returns the net outflow."""
    xh = np.arange(a, b); xi = np.arange(a, b + 1)
    wi = np.ones(len(xi)); wi[0] = wi[-1] = edge_w
    A, B = np.meshgrid(xh, xi, indexing='ij'); W = np.broadcast_to(wi[None, :], A.shape)

    def Hav(c, x, y, z, ax):
        d = [0, 0, 0]; d[ax] = 1
        return 0.5 * (F(c, x, y, z) + F(c, x - d[0], y - d[1], z - d[2]))
    s = 0.0
    for f, sg in ((b, 1), (a, -1)):
        s += sg * np.sum(W * (F('Ex', A, B, f) * np.conj(Hav('Hy', A, B, f, 2))).real)   # z faces
        s -= sg * np.sum(W * (F('Ey', B, A, f) * np.conj(Hav('Hx', B, A, f, 2))).real)
        s -= sg * np.sum(W * (F('Ez', f, B, A) * np.conj(Hav('Hy', f, B, A, 0))).real)   # x faces
        s += sg * np.sum(W * (F('Ey', f, A, B) * np.conj(Hav('Hz', f, A, B, 0))).real)
        s -= sg * np.sum(W * (F('Ex', A, f, B) * np.conj(Hav('Hz', A, f, B, 1))).real)   # y faces
        s += sg * np.sum(W * (F('Ez', B, f, A) * np.conj(Hav('Hx', B, f, A, 1))).real)
    return 0.5 * s


# ---------------------------------------------------------------------------------------------------------------
# Part 2: near-to-far-field transform (doc ff)
# ---------------------------------------------------------------------------------------------------------------
def dipoles(k, p, m):
    """continuum fields of an electric dipole p and a magnetic dipole m at the origin (exp(-i w t), eta = 1)."""
    p = np.asarray(p, complex); m = np.asarray(m, complex)

    def one(P, R):
        rr = np.linalg.norm(R, axis=-1)[..., None]; n = R / rr; g = np.exp(1j * k * rr) / (4 * np.pi)
        nP = np.cross(n, P)
        E = g * (k ** 2 * np.cross(nP, n) / rr + (3 * n * np.sum(n * P, -1)[..., None] - P) * (1 / rr ** 3 - 1j * k / rr ** 2))
        return E, g * k ** 2 * nP / rr * (1 - 1 / (1j * k * rr))

    def f(R):
        Ee, He = one(p, R); Hm, Em = one(m, R)       # magnetic dipole by duality: H has the E form, E = -(H form)
        return Ee - Em, He + Hm
    return f


def far_exact(k, p, rh):
    return k ** 2 / (4 * np.pi) * np.cross(np.cross(rh, np.asarray(p, complex)), rh)


def ntff_surface(f, L, ew, sym_x=False, sym_y=False, plane_as_edge=False):
    """samples of the outer box with E planes at +-L around the centre node (a node, as the solver's (N+2)/2):
    per face (normal axis a, tangential b, c) sub-lattice 1 = (E_b, H_c) at (b half node, c integer node) and
    sub-lattice 2 = (E_c, H_b) at (b integer node, c half node), H = two-cell average along the normal; integer-node
    samples on a box edge weighted ew (flux_edge_factor). sym_x / sym_y: only x >= 0 / y >= 0 is simulated, no low
    face on the plane, the samples on the y PMC plane weighted 1/2 (the image adds the other half). Returns
    positions, J = n x H, M = -n x E, weights."""
    lo = (0 if sym_x else -L, 0 if sym_y else -L, -L)
    P, J, M, W = [], [], [], []
    for a in range(3):
        b, c = [q for q in range(3) if q != a]
        for side in (1, -1):
            if side < 0 and ((a == 0 and sym_x) or (a == 1 and sym_y)):
                continue
            nrm = np.zeros(3); nrm[a] = side
            for e_ax, i_ax in ((b, c), (c, b)):         # E component along the half-node axis, H along the other
                hv = np.arange(lo[e_ax], L) + 0.5; iv = np.arange(lo[i_ax], L + 1).astype(float)
                A, B = np.meshgrid(hv, iv, indexing='ij')
                R = np.zeros(A.shape + (3,)); R[..., a] = side * L; R[..., e_ax] = A; R[..., i_ax] = B
                wt = np.ones(len(iv)); wt[-1] = ew
                if lo[i_ax] == -L:
                    wt[0] = ew
                elif i_ax == 1:                           # sample on the y PMC plane
                    wt[0] = 0.5 * (ew if plane_as_edge else 1.0)
                elif plane_as_edge:
                    wt[0] = ew
                d = np.zeros(3); d[a] = 0.5
                E = f(R)[0]; H = 0.5 * (f(R + d)[1] + f(R - d)[1])
                Et = np.zeros_like(E); Ht = np.zeros_like(H)
                Et[..., e_ax] = E[..., e_ax]; Ht[..., i_ax] = H[..., i_ax]
                P.append(R.reshape(-1, 3)); J.append(np.cross(nrm, Ht).reshape(-1, 3))
                M.append(-np.cross(nrm, Et).reshape(-1, 3)); W.append(np.broadcast_to(wt[None, :], A.shape).reshape(-1))
    return np.concatenate(P), np.concatenate(J), np.concatenate(M), np.concatenate(W)


def ntff_far(k, S, rh, sym_x=False, sym_y=False):
    """far-field amplitude F (E ~ F e^{ikr} / r): N = sum J dA e^{-ik r.r'}, L = sum M dA e^{-ik r.r'},
    F_theta = (ik/4pi)(L_phi + eta N_theta), F_phi = -(ik/4pi)(L_theta - eta N_phi); with symmetry planes the
    solver's image rule of ff_NL: x PEC plane N_img = -R N(R r), L_img = +R L(R r); y PMC plane N_img = +R N(R r),
    L_img = -R L(R r) (R = the reflection)."""
    Pp, Jj, Mm, Ww = S
    Nt = np.zeros((len(rh), 3), complex); Lt = np.zeros((len(rh), 3), complex)
    for sx in range(2 if sym_x else 1):
        for sy in range(2 if sym_y else 1):
            refl = np.array([-1.0 if sx else 1.0, -1.0 if sy else 1.0, 1.0])
            ph = np.exp(-1j * k * ((rh * refl) @ Pp.T))
            Nt += (-1.0 if sx else 1.0) * refl * (ph @ (Jj * Ww[:, None]))
            Lt += (-1.0 if sy else 1.0) * refl * (ph @ (Mm * Ww[:, None]))
    z = np.array([0, 0, 1.0]); phh = np.cross(z, rh); nn = np.linalg.norm(phh, axis=1)
    phh[nn < 1e-12] = [0, 1.0, 0]; phh /= np.linalg.norm(phh, axis=1)[:, None]; thh = np.cross(phh, rh)
    dot = lambda V, U: np.sum(V * U, 1)
    c = 1j * k / (4 * np.pi)
    Fth = c * (dot(Lt, phh) + dot(Nt, thh)); Fph = -c * (dot(Lt, thh) - dot(Nt, phh))
    return Fth[:, None] * thh + Fph[:, None] * phh


def ntff_checks():
    ok = True
    k = 2 * np.pi / 200.0                             # 400 nm at dx = 2 nm
    p = [1.0, 0, 0]; f = dipoles(k, p, [0, 0, 0])
    rh = np.array([[0, 1.0, 0], [0, 0, 1.0], [0, -0.6, 0.8], [0.6, 0.8, 0], [0.48, 0.6, 0.64]])
    Fa = np.linalg.norm(far_exact(k, p, rh), axis=1)
    err = {}
    for ew in (0.5, 1.0):
        for L in (12, 24):
            F = np.linalg.norm(ntff_far(k, ntff_surface(f, L, ew), rh), axis=1)
            err[ew, L] = np.max(np.abs(F / Fa - 1))
    t1 = err[0.5, 24] < 2e-4 and err[0.5, 12] / err[0.5, 24] > 3.0
    c1, c2 = err[1.0, 12] * 12, err[1.0, 24] * 24
    t2 = 0.2 < c1 < 0.35 and 0.2 < c2 < 0.35
    print('  [%s] NTFF edge weight 0.5: max ||F|/|F_exact| - 1| = %.2e (L 12), %.2e (L 24); ratio %.2f '
          '(must be < 2e-4 at L 24 and ratio > 3: second order)' % ('OK' if t1 else 'FAIL', err[0.5, 12], err[0.5, 24],
                                                                   err[0.5, 12] / err[0.5, 24]))
    print('  [%s] NTFF edge weight 1.0 (legacy): error x L = %.3f (L 12), %.3f (L 24) (reverse test: first order, '
          'must be in (0.2, 0.35))' % ('OK' if t2 else 'FAIL', c1, c2))
    # symmetry planes: x PEC and y PMC are symmetries of an x electric + y magnetic dipole (the Mie dipole pair)
    g = dipoles(k, [1.0, 0, 0], [0, 0.4 + 0.3j, 0])
    x, wg = np.polynomial.legendre.leggauss(6); phv = 2 * np.pi * (np.arange(12) + 0.5) / 12
    CT, PH = np.meshgrid(x, phv, indexing='ij'); ST = np.sqrt(1 - CT ** 2)
    rq = np.stack([ST * np.cos(PH), ST * np.sin(PH), CT], -1).reshape(-1, 3)
    worst, rev = 0.0, 1e300
    for ew in (0.5, 1.0):
        Ff = ntff_far(k, ntff_surface(g, 10, ew), rq); sc = np.abs(Ff).max()
        for sx, sy in ((True, False), (False, True), (True, True)):
            Fs = ntff_far(k, ntff_surface(g, 10, ew, sx, sy), rq, sx, sy)
            worst = max(worst, np.abs(Fs - Ff).max() / sc)
            if ew == 0.5 and sy:
                Fb = ntff_far(k, ntff_surface(g, 10, ew, sx, sy, plane_as_edge=True), rq, sx, sy)
                rev = min(rev, np.abs(Fb - Ff).max() / sc)
    t3 = worst < 1e-12 and rev > 1e-4
    print('  [%s] NTFF symmetry planes: half / quarter surface + images vs full surface %.1e (must be < 1e-12); '
          'plane samples weighted as edges %.1e (reverse test: must be > 1e-4)' % ('OK' if t3 else 'FAIL', worst, rev))
    return t1 and t2 and t3


def main():
    rng = np.random.default_rng(7)
    ok = True
    worst = {0.5: 0.0, 1.0: 0.0}
    for lam in (150.0, 40.0):                     # 300 nm at dx = 2 nm; a coarse 20-cells-per-wavelength case
        w = 2 * np.pi / lam
        for trial in range(3):
            pws = [PlaneWave(w, rng.normal(size=3), rng.normal(size=3), 0.05 * (rng.normal() + 1j * rng.normal()))
                   for _ in range(10)]
            F = lambda c, x, y, z: sum(p.f(c, x, y, z) for p in pws)
            for (a, b) in ((10, 40), (7, 61)):
                for ew in (0.5, 1.0):
                    worst[ew] = max(worst[ew], abs(box_sum(F, a, b, ew)))
    t1 = worst[0.5] < 1e-10
    t2 = worst[1.0] > 1e-6
    print('  [%s] edge weight 0.5: max |net flux of source-free fields| = %.2e (must be < 1e-10)'
          % ('OK' if t1 else 'FAIL', worst[0.5]))
    print('  [%s] edge weight 1.0 (legacy): max |net flux| = %.2e (reverse test: must be > 1e-6)'
          % ('OK' if t2 else 'FAIL', worst[1.0]))
    ok = t1 and t2
    ok = ntff_checks() and ok
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
