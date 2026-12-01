"""The flux objective of M1-c (docs/inverse_design_m1c.md): time-averaged power through a planar patch, computed on
the host from the E region DFT of M1-a, and its gradient dJ/dE (E* held fixed) for the adjoint run.

Arrays are the region file's: (ex, ez, ey), each (ni, nk, nj, K) complex, indices (i, k, j) = (x, z, y), 0-based
inside the region box. Yee positions (src/scene_openspace.cu, doubled coordinates, i j k = x y z cell indices):

    Ex (2i+1, 2j, 2k)   Ey (2i, 2j+1, 2k)   Ez (2i, 2j, 2k+1)   Hx (2i, 2j+1, 2k+1)   Hy (2i+1, 2j, 2k+1)

H from E (docstring of adjoint.py): with the running DFT of every per-step signal, i w~ mu0 H = -curl_h E at the
numerical frequency w~ = (2/dt) sin(omega dt/2), H taken at the time of E. So H = alpha curl_h E with
alpha = i / (w~ mu0); curl_h is the Yee difference operator:

    (curl E)_x at Hx(i, j, k) = [Ez(i, j+1, k) - Ez(i, j, k)] / dy - [Ey(i, j, k+1) - Ey(i, j, k)] / dz
    (curl E)_y at Hy(i, j, k) = [Ex(i, j, k+1) - Ex(i, j, k)] / dz - [Ez(i+1, j, k) - Ez(i, j, k)] / dx

The patch is the H plane between the E planes k and k+1 of the region (local index `k`). There Hy sits at the (x, y)
of Ex and Hx at the (x, y) of Ey, so the tangential E is the mean of its two planes (the averaging that puts E on the
H plane). For a plane wave along z the reconstructed H is E0 / eta0 exactly (the lattice dispersion cancels) and the
patch flux is the incident intensity times the area times cos(k~ dz / 2), k~ the lattice wavenumber; the host test
checks both to round-off.

    P_k = (normal / 2) dx dy Re sum_patch [ Ex_avg conj(Hy) - Ey_avg conj(Hx) ],     J = sum_k w_k P_k.

The gradient is exact (J is a quadratic form in E): writing u = R_u E, v = R_v E for the real linear maps of the
averaging and the curl, d/dE Re[u conj(alpha v)] = (1/2) [R_u^T (conj(alpha) conj(v)) + R_v^T (alpha conj(u))].
The finite-run term (the running DFT of H differs from the DFT of curl E by the field left at the last step) is not
modelled; gate H0 measures it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

MU0 = 4.0 * np.pi * 1.0e-7
C0 = 299792458.0


def omega_tilde(omega, dt):
    return (2.0 / dt) * np.sin(np.asarray(omega, dtype=float) * dt / 2.0)


@dataclass(frozen=True)
class Patch:
    """An H plane between the E planes k and k+1 of the region (0-based, local), over i in [i0, i1], j in [j0, j1]
    (inclusive, local), normal +1 (power towards +z counts positive) or -1."""
    k: int
    i0: int; i1: int; j0: int; j1: int
    normal: float = 1.0

    def check(self, shape: Tuple[int, int, int]) -> None:
        ni, nk, nj = shape
        if not (0 <= self.k and self.k + 1 < nk):
            raise ValueError(f"patch plane k={self.k} needs E planes k and k+1 inside nk={nk}")
        if not (0 <= self.i0 <= self.i1 and self.i1 + 1 < ni):
            raise ValueError(f"patch i range [{self.i0}, {self.i1}] needs i1 + 1 < ni={ni} (the curl uses Ez at i+1)")
        if not (0 <= self.j0 <= self.j1 and self.j1 + 1 < nj):
            raise ValueError(f"patch j range [{self.j0}, {self.j1}] needs j1 + 1 < nj={nj} (the curl uses Ez at j+1)")
        if self.normal not in (1.0, -1.0):
            raise ValueError("normal must be +1 or -1")


def _parts(ex, ez, ey, p: Patch, dx, dy, dz):
    """u1 = Ex_avg, v1 = (curl E)_y, u2 = Ey_avg, v2 = (curl E)_x on the patch, each (ni_p, nj_p, K)."""
    I = slice(p.i0, p.i1 + 1); I1 = slice(p.i0 + 1, p.i1 + 2)
    J = slice(p.j0, p.j1 + 1); J1 = slice(p.j0 + 1, p.j1 + 2)
    a = p.k
    u1 = 0.5 * (ex[I, a, J] + ex[I, a + 1, J])
    v1 = (ex[I, a + 1, J] - ex[I, a, J]) / dz - (ez[I1, a, J] - ez[I, a, J]) / dx
    u2 = 0.5 * (ey[I, a, J] + ey[I, a + 1, J])
    v2 = (ez[I, a, J1] - ez[I, a, J]) / dy - (ey[I, a + 1, J] - ey[I, a, J]) / dz
    return u1, v1, u2, v2


def h_on_patch(ex, ez, ey, p: Patch, omega, dt, dx, dy, dz, curl_sign: float = 1.0):
    """(Hx, Hy) on the patch, each (ni_p, nj_p, K). curl_sign = -1 is tooth (a) of G9."""
    p.check(ex.shape[:3])
    alpha = curl_sign * 1j / (omega_tilde(omega, dt) * MU0)
    _, v1, _, v2 = _parts(ex, ez, ey, p, dx, dy, dz)
    return alpha * v2, alpha * v1


def flux(ex, ez, ey, p: Patch, omega, dt, dx, dy, dz, curl_sign: float = 1.0, conj: bool = True) -> np.ndarray:
    """P_k for every frequency (array of K). conj=False is tooth (c) of G9."""
    p.check(ex.shape[:3])
    alpha = curl_sign * 1j / (omega_tilde(omega, dt) * MU0)
    u1, v1, u2, v2 = _parts(ex, ez, ey, p, dx, dy, dz)
    hy, hx = alpha * v1, alpha * v2
    if conj:
        s = u1 * np.conj(hy) - u2 * np.conj(hx)
    else:
        s = u1 * hy - u2 * hx
    return 0.5 * p.normal * dx * dy * np.real(s.sum(axis=(0, 1)))


def objective(ex, ez, ey, p: Patch, omega, dt, dx, dy, dz, weights: Optional[Sequence[float]] = None, **kw) -> float:
    P = flux(ex, ez, ey, p, omega, dt, dx, dy, dz, **kw)
    w = np.ones_like(P) if weights is None else np.asarray(weights, dtype=float)
    return float(np.dot(w, P))


def objective_grad(ex, ez, ey, p: Patch, omega, dt, dx, dy, dz, weights: Optional[Sequence[float]] = None,
                   curl_sign: float = 1.0, conj: bool = True, normal_override: Optional[float] = None):
    """dJ/dE (E* held fixed) for J = sum_k w_k P_k: arrays (gx, gz, gy) of the region's shape. For a real J the
    first-order change is dJ = 2 Re sum g dE. normal_override flips the normal in the gradient only (tooth (b))."""
    p.check(ex.shape[:3])
    K = ex.shape[3]
    w = np.ones(K) if weights is None else np.asarray(weights, dtype=float)
    alpha = curl_sign * 1j / (omega_tilde(omega, dt) * MU0)
    normal = p.normal if normal_override is None else normal_override
    s = 0.5 * normal * dx * dy * w                           # (K,)
    u1, v1, u2, v2 = _parts(ex, ez, ey, p, dx, dy, dz)
    if conj:   # d/dE Re[u conj(alpha v)] = 1/2 [R_u^T(conj(alpha) conj(v)) + R_v^T(alpha conj(u))]
        zu1, zv1 = np.conj(alpha) * np.conj(v1), alpha * np.conj(u1)
        zu2, zv2 = np.conj(alpha) * np.conj(v2), alpha * np.conj(u2)
    else:      # d/dE Re[u alpha v] = 1/2 [R_u^T(alpha v) + R_v^T(alpha u)]
        zu1, zv1 = alpha * v1, alpha * u1
        zu2, zv2 = alpha * v2, alpha * u2
    zu1, zv1 = 0.5 * s * zu1, 0.5 * s * zv1
    zu2, zv2 = -0.5 * s * zu2, -0.5 * s * zv2
    gx = np.zeros_like(ex); gz = np.zeros_like(ez); gy = np.zeros_like(ey)
    I = slice(p.i0, p.i1 + 1); I1 = slice(p.i0 + 1, p.i1 + 2)
    J = slice(p.j0, p.j1 + 1); J1 = slice(p.j0 + 1, p.j1 + 2)
    a = p.k
    # A_x^T (Ex average) and C_y^T (curl_y)
    gx[I, a, J] += 0.5 * zu1; gx[I, a + 1, J] += 0.5 * zu1
    gx[I, a + 1, J] += zv1 / dz; gx[I, a, J] -= zv1 / dz
    gz[I1, a, J] -= zv1 / dx; gz[I, a, J] += zv1 / dx
    # A_y^T (Ey average) and C_x^T (curl_x)
    gy[I, a, J] += 0.5 * zu2; gy[I, a + 1, J] += 0.5 * zu2
    gz[I, a, J1] += zv2 / dy; gz[I, a, J] -= zv2 / dy
    gy[I, a + 1, J] -= zv2 / dz; gy[I, a, J] += zv2 / dz
    return gx, gz, gy


def patch_area(p: Patch, dx: float, dy: float) -> float:
    """The area the flux sums over: one dx dy per H sample of the patch."""
    return (p.i1 - p.i0 + 1) * (p.j1 - p.j0 + 1) * dx * dy


@dataclass(frozen=True)
class FluxObjective:
    """J = sum_k w_k P_k through `patch`, as the objective of python/femtowave/adjoint.py: called with the region
    arrays (ex, ez, ey), the snapped design frequencies, dt and the spacing (dx, dy, dz); returns (J, g) with
    g = dJ/dE (E* held fixed). curl_sign, conj and normal_override are the G9 tooth hooks (production: 1, True, None);
    normal_override acts on g only, so J stays the true one."""
    patch: Patch
    weights: Optional[Tuple[float, ...]] = None
    curl_sign: float = 1.0
    conj: bool = True
    normal_override: Optional[float] = None

    def __call__(self, e, omega, dt, spacing):
        ex, ez, ey = e
        dx, dy, dz = spacing
        J = objective(ex, ez, ey, self.patch, omega, dt, dx, dy, dz, self.weights, curl_sign=self.curl_sign, conj=self.conj)
        g = objective_grad(ex, ez, ey, self.patch, omega, dt, dx, dy, dz, self.weights, curl_sign=self.curl_sign,
                           conj=self.conj, normal_override=self.normal_override)
        return J, g


def incident_intensity(omega, dt: float, nmax: int, tau: float, fp32: bool, eta: float = None) -> np.ndarray:
    """The incident intensity the open-space solver divides its cross-sections by (gate H0 of M1-c), per frequency:

        I_inc = eta |snc|^2 / 2,   snc = sum_{n=1}^{nmax} pulse[n] exp(-i omega n dt)

    (src/scene_openspace.cu: k_phase_step accumulates snc, the reports divide by eta |snc|^2 / 2). The solver writes
    snc to no file, so it is rebuilt here from the solver's definition of the pulse table (Source::build_pulse_table):

        pulse[n] = exp(-((n dt - 4 tau) / tau)^2) sin(w_c (n dt - 4 tau)),   rounded to the field type,

    with w_c = (w_max + w_min) / 2, w_max = 2 pi c / 300 nm, w_min = 2 pi c / 900 nm and tau = 4 / (w_max - w_min),
    hence w_c = 4 / tau exactly: dt, tau and nmax come from the run's [DESIGN] time line, so no constant of the
    solver is copied. pulse is the incident H on the 1-D line (Hyinc[4]); |E| = eta |H| on the lattice for a wave
    along an axis, so I_inc = |E_inc|^2 / (2 eta). eta: vacuum by default (the M1 cases have eps_bg = 1)."""
    if eta is None:
        eta = float(np.sqrt(MU0 / 8.8541878128e-12))
    n = np.arange(1, int(nmax) + 1, dtype=float)
    t = n * dt - 4.0 * tau
    pulse = np.exp(-(t / tau) ** 2) * np.sin((4.0 / tau) * t)
    if fp32:
        pulse = pulse.astype(np.float32).astype(np.float64)
    om = np.atleast_1d(np.asarray(omega, dtype=float))
    snc = np.exp(-1j * om[:, None] * (n * dt)[None, :]) @ pulse
    return eta * np.abs(snc) ** 2 / 2.0
