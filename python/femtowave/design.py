"""Design regions, region DFT files and current sources of the open-space scene (docs/inverse_design_m1.md).

    import femtowave.design as fd
    g = fd.GridInfo(grid_n=100, dx_nm=1.0)          # the grid of the run (uniform; centre index (N + 2) / 2)
    box = g.box_nm(center=(0, 0, 0), size=(20, 20, 10))   # index box (i, k, j) of a nm box
    d = fd.Design(wavelengths_nm=[500, 600])
    d.region("design", box, dft_out="design_dft.bin")
    d.region("probe", g.box_nm((0, 120, 0), (3, 3, 3)), dft_out="probe_dft.bin")
    d.design_map("design", eps, eps_bounds=(1.0, 2.25))     # eps: (ex, ez, ey) arrays of shape (ni, nk, nj)
    d.sources(samples, amplitudes, pulse)                 # the adjoint run's currents (see write_sources)
    d.write("run/design.json")                            # + eps.bin, sources.bin next to it
    ... bin/femtowave --scene openspace ... --design run/design.json
    r = fd.read_region("run/design_dft.bin")             # r.ex[ni, nk, nj, K] complex128, r.lambda_nm, ...

Index conventions are the solver's: component sample (i, k, j) is the Yee sample of that component at those indices
(Ex half a cell off along x, Ez along z, Ey along y), 1-based; arrays here are (i, k, j) = (x, z, y) C-ordered, the
order of the files. The solver's running DFT is sum_{n=1}^{nmax} x[n] exp(-i omega n dt) (design_region.hpp); the
source basis below is built for exactly that definition, so the DFT of an injected signal equals the requested
amplitudes to rounding (checked by tests/host/test_design_files.py).
"""
from __future__ import annotations

import json
import os
import struct
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

EPS_MAGIC = b"FWEPSMAP"
SRC_MAGIC = b"FWSRCLST"
REG_MAGIC = b"FWDFTREG"


class DesignError(ValueError):
    """A design file, map or source list that the solver would refuse."""


@dataclass(frozen=True)
class Box:
    """An inclusive index box (i0..i1, k0..k1, j0..j1), 1-based solver indices."""
    i0: int; i1: int; k0: int; k1: int; j0: int; j1: int

    @property
    def shape(self) -> Tuple[int, int, int]:
        return (self.i1 - self.i0 + 1, self.k1 - self.k0 + 1, self.j1 - self.j0 + 1)

    def as_json(self) -> Dict[str, List[int]]:
        return {"i": [self.i0, self.i1], "k": [self.k0, self.k1], "j": [self.j0, self.j1]}


@dataclass(frozen=True)
class GridInfo:
    """The uniform grid of a run: gridN cells per axis, spacing dx_nm; the scatterer centre is at index (N + 2) / 2."""
    grid_n: int
    dx_nm: float

    @property
    def centre(self) -> float:
        return (self.grid_n + 2.0) / 2.0

    def box_nm(self, center: Sequence[float], size: Sequence[float]) -> Box:
        """The index box of an axis-aligned nm box (x, y, z): every index whose integer-node position lies inside.
        The three components share the box; each component's samples sit at their own Yee positions in it."""
        cx, cy, cz = (float(v) for v in center)
        sx, sy, sz = (float(v) for v in size)
        c = self.centre
        def rng(c0: float, s: float) -> Tuple[int, int]:
            lo = int(np.ceil(c + (c0 - s / 2.0) / self.dx_nm - 1e-9))
            hi = int(np.floor(c + (c0 + s / 2.0) / self.dx_nm + 1e-9))
            return lo, hi
        i0, i1 = rng(cx, sx); j0, j1 = rng(cy, sy); k0, k1 = rng(cz, sz)
        return Box(i0, i1, k0, k1, j0, j1)

    def positions(self, box: Box, component: str) -> np.ndarray:
        """Physical positions (m) of the component's samples in the box: array (ni, nk, nj, 3) as (x, y, z)."""
        ni, nk, nj = box.shape
        i = np.arange(box.i0, box.i1 + 1, dtype=float)[:, None, None]
        k = np.arange(box.k0, box.k1 + 1, dtype=float)[None, :, None]
        j = np.arange(box.j0, box.j1 + 1, dtype=float)[None, None, :]
        ox = 0.5 if component == "ex" else 0.0
        oz = 0.5 if component == "ez" else 0.0
        oy = 0.5 if component == "ey" else 0.0
        c = self.centre; d = self.dx_nm * 1e-9
        x = np.broadcast_to((i - c + ox) * d, (ni, nk, nj))
        z = np.broadcast_to((k - c + oz) * d, (ni, nk, nj))
        y = np.broadcast_to((j - c + oy) * d, (ni, nk, nj))
        return np.stack([x, y, z], axis=-1)


# ---- files ----------------------------------------------------------------------------------------------------------

def write_eps_map(path: str, ex: np.ndarray, ez: np.ndarray, ey: np.ndarray) -> None:
    """Three float64 arrays (ni, nk, nj) of relative permittivity, one per component, (i, k, j) C order."""
    ex = np.ascontiguousarray(ex, dtype=np.float64); ez = np.ascontiguousarray(ez, dtype=np.float64); ey = np.ascontiguousarray(ey, dtype=np.float64)
    if not (ex.shape == ez.shape == ey.shape) or ex.ndim != 3:
        raise DesignError("the three eps maps must share one (ni, nk, nj) shape")
    for a in (ex, ez, ey):
        if not np.all(np.isfinite(a)):
            raise DesignError("an eps map holds NaN or inf")
    ni, nk, nj = ex.shape
    with open(path, "wb") as f:
        f.write(EPS_MAGIC); f.write(struct.pack("<5i", 1, ni, nk, nj, 0))
        f.write(ex.tobytes()); f.write(ez.tobytes()); f.write(ey.tobytes())


def read_eps_map(path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    with open(path, "rb") as f:
        if f.read(8) != EPS_MAGIC:
            raise DesignError(f"{path}: not an eps map")
        ver, ni, nk, nj, _ = struct.unpack("<5i", f.read(20))
        if ver != 1:
            raise DesignError(f"{path}: version {ver}")
        n = ni * nk * nj
        a = np.frombuffer(f.read(3 * 8 * n), dtype=np.float64)
    if a.size != 3 * n:
        raise DesignError(f"{path}: short file")
    return tuple(a[q * n:(q + 1) * n].reshape(ni, nk, nj).copy() for q in range(3))  # type: ignore[return-value]


COMP = {"ex": 0, "ez": 1, "ey": 2}


def source_basis(omega: np.ndarray, dt: float, nmax: int, t0: float, tau: float, dc_free: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """The basis signals of a source: phi_k[n] = w[n] exp(+i omega_k n dt) for the K design frequencies, preceded (dc_free,
    the default) by the window itself, phi_0[n] = w[n]; n = 0..nmax (n = 0 unused), w[n] = exp(-((n dt - t0) / tau)^2).
    Returns (phi, (M, N)) with M[j, k] = DFT_j(phi_k) under the solver's running DFT and N[j, k] = DFT_j(conj(phi_k)),
    where j runs over the K design frequencies and, with dc_free, a last row for omega = 0 (the time sum).

    Why the window term: a current whose time sum is not zero leaves a net charge on its Yee edge, and the Yee update
    keeps that charge for ever (nothing conducts it away and the CPML does not absorb a static field). The static field
    left behind is small, but its running DFT over a finite window is not: the first M1-b run (RTX 3070, 2026-11-05)
    saw the adjoint run's energy settle at a constant 3.8e-25 instead of decaying and the gradient 0.4-1.5 % low. The
    extra real weight on w[n] lets the solve impose sum_n s[n] = 0 together with the K prescribed amplitudes."""
    omega = np.asarray(omega, dtype=float)
    n = np.arange(nmax + 1, dtype=float)
    t = n * dt
    w = np.exp(-((t - t0) / tau) ** 2)
    w[0] = 0.0
    om_b = np.concatenate([[0.0], omega]) if dc_free else omega                # basis frequencies (0 = the window)
    om_r = om_b                                                                 # DFT rows: the same set
    phi = w[None, :] * np.exp(1j * om_b[:, None] * t[None, :])                 # (Kb, nmax + 1); row 0 real with dc_free
    e = np.exp(-1j * om_r[:, None] * t[None, :])                               # the DFT kernel (Kr, nmax + 1)
    M = e @ phi.T                                                               # M[j, k] = sum_n phi_k[n] e_j[n]
    N = e @ np.conj(phi).T
    return phi, (M, N)


def solve_source_weights(A: np.ndarray, M: np.ndarray, N: np.ndarray, dc_free: bool = True) -> np.ndarray:
    """Complex weights B (nsrc, Kb) such that the real signal s_p[n] = Re sum_k B_pk phi_k[n] has DFT A_pk at omega_k
    (k = 1..K) and, with dc_free, DFT 0 at omega = 0 (B_p0 real: the window's weight).
    Re(B phi) = (B phi + conj(B) conj(phi)) / 2, so DFT_j = (sum_k B_k M_jk + conj(B_k) N_jk) / 2: a real square system."""
    A = np.asarray(A, dtype=complex)
    Kb = M.shape[1]
    P = 0.5 * (M + N); Q = 0.5j * (M - N)       # DFT_j = sum_k P_jk Br_k + Q_jk Bi_k (complex rows)
    if dc_free:
        # unknowns: Br_0 (the window, real), Br_1..K, Bi_1..K: 2K + 1; equations: Re/Im of the K amplitudes + the real DC
        K = Kb - 1
        S = np.zeros((2 * K + 1, 2 * K + 1))
        S[:K, :K + 1] = P[1:, :].real; S[:K, K + 1:] = Q[1:, 1:].real
        S[K:2 * K, :K + 1] = P[1:, :].imag; S[K:2 * K, K + 1:] = Q[1:, 1:].imag
        S[2 * K, :K + 1] = P[0, :].real; S[2 * K, K + 1:] = Q[0, 1:].real     # DC row (real)
        out = np.zeros((A.shape[0], Kb), dtype=complex)
        for p in range(A.shape[0]):
            rhs = np.concatenate([A[p].real, A[p].imag, [0.0]])
            x = np.linalg.solve(S, rhs)
            out[p, 0] = x[0]
            out[p, 1:] = x[1:K + 1] + 1j * x[K + 1:]
        return out
    K = Kb
    S = np.zeros((2 * K, 2 * K))
    S[:K, :K] = P.real; S[:K, K:] = Q.real
    S[K:, :K] = P.imag; S[K:, K:] = Q.imag
    out = np.zeros(A.shape, dtype=complex)
    for p in range(A.shape[0]):
        rhs = np.concatenate([A[p].real, A[p].imag])
        x = np.linalg.solve(S, rhs)
        out[p] = x[:K] + 1j * x[K:]
    return out


def write_sources(path: str, samples: Sequence[Tuple[str, int, int, int]], amplitudes: np.ndarray, omega: np.ndarray,
                  dt: float, nmax: int, t0: float, tau: float, dc_free: bool = True) -> Dict[str, float]:
    """Current sources: samples [(component, i, k, j)], amplitudes (nsrc, K) complex = the running DFT the injected
    signal of each source must have at the K design frequencies omega (rad/s), over a run of nmax steps of dt (s),
    with a Gaussian window centred at t0 of width tau (the forward pulse's). dc_free (default): the time sum of every
    signal is zero as well (see source_basis). Returns the worst relative error of the DFT of the written signals
    against the amplitudes and the worst |time sum| relative to the signal's max (self-checks of the solve)."""
    amplitudes = np.asarray(amplitudes, dtype=complex)
    omega = np.asarray(omega, dtype=float)
    nsrc, K = amplitudes.shape
    if len(samples) != nsrc or K != omega.size:
        raise DesignError("amplitudes must be (number of samples, number of frequencies)")
    if len(set(tuple(s) for s in samples)) != len(samples):
        raise DesignError("a source sample is listed twice (the solver refuses it: two updates of one sample would race)")
    phi, (M, N) = source_basis(omega, dt, nmax, t0, tau, dc_free)
    B = solve_source_weights(amplitudes, M, N, dc_free)
    Kb = phi.shape[0]
    # self-check
    sig = np.real(B @ phi)                                           # (nsrc, nmax + 1)
    e = np.exp(-1j * omega[:, None] * (np.arange(nmax + 1) * dt)[None, :])
    dft = sig @ e.T                                                  # (nsrc, K)
    scale = max(np.max(np.abs(amplitudes)), 1e-300)
    worst = float(np.max(np.abs(dft - amplitudes)) / scale)
    dc = float(np.max(np.abs(sig.sum(axis=1))) / max(np.max(np.abs(sig)), 1e-300))
    with open(path, "wb") as f:
        f.write(SRC_MAGIC); f.write(struct.pack("<4i", 1, nsrc, Kb, nmax + 1))
        smp = np.array([[COMP[c], i, k, j] for (c, i, k, j) in samples], dtype=np.int32)
        f.write(smp.tobytes())
        bb = np.empty((nsrc, Kb, 2)); bb[..., 0] = B.real; bb[..., 1] = B.imag
        f.write(np.ascontiguousarray(bb, dtype=np.float64).tobytes())
        pp = np.empty((Kb, nmax + 1, 2)); pp[..., 0] = phi.real; pp[..., 1] = phi.imag
        f.write(np.ascontiguousarray(pp, dtype=np.float64).tobytes())
    return {"dft_rel_error": worst, "dc_rel": dc, "max_signal": float(np.max(np.abs(sig)))}


def read_sources(path: str):
    """(samples int32 (nsrc, 4), B complex (nsrc, K), phi complex (K, nsteps))."""
    with open(path, "rb") as f:
        if f.read(8) != SRC_MAGIC:
            raise DesignError(f"{path}: not a source file")
        ver, nsrc, K, nsteps = struct.unpack("<4i", f.read(16))
        if ver != 1:
            raise DesignError(f"{path}: version {ver}")
        smp = np.frombuffer(f.read(16 * nsrc), dtype=np.int32).reshape(nsrc, 4)
        bb = np.frombuffer(f.read(16 * nsrc * K), dtype=np.float64).reshape(nsrc, K, 2)
        pp = np.frombuffer(f.read(16 * K * nsteps), dtype=np.float64).reshape(K, nsteps, 2)
    return smp.copy(), bb[..., 0] + 1j * bb[..., 1], pp[..., 0] + 1j * pp[..., 1]


def source_signal(B: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """s_p[n] = Re sum_k B_pk phi_k[n], the signal the solver's kernel injects (nsrc, nsteps)."""
    return np.real(B @ phi)


def running_dft(x: np.ndarray, omega: np.ndarray, dt: float) -> np.ndarray:
    """The solver's DFT of per-step values x[..., n] (n = 0 unused): sum_{n>=1} x[n] exp(-i omega n dt)."""
    n = np.arange(x.shape[-1], dtype=float)
    e = np.exp(-1j * np.asarray(omega, dtype=float)[:, None] * (n * dt)[None, :])
    e[:, 0] = 0.0
    return x @ e.T


@dataclass
class RegionData:
    box: Box
    lambda_nm: np.ndarray
    omega: np.ndarray
    nf_index: np.ndarray
    nsteps_run: int
    dx: float; dy: float; dz: float; dt: float
    centre: Tuple[float, float, float]      # (ic, kc, jc)
    ex: np.ndarray; ez: np.ndarray; ey: np.ndarray   # (ni, nk, nj, K) complex128

    def component(self, name: str) -> np.ndarray:
        return {"ex": self.ex, "ez": self.ez, "ey": self.ey}[name]


def read_region(path: str) -> RegionData:
    with open(path, "rb") as f:
        if f.read(8) != REG_MAGIC:
            raise DesignError(f"{path}: not a region file")
        (ver,) = struct.unpack("<i", f.read(4))
        if ver != 1:
            raise DesignError(f"{path}: version {ver}")
        ni, nk, nj, K, nrun, i0, k0, j0, _ = struct.unpack("<9i", f.read(36))
        dx, dy, dz, dt, ic, kc, jc = struct.unpack("<7d", f.read(56))
        lam = np.frombuffer(f.read(8 * K), dtype=np.float64).copy()
        om = np.frombuffer(f.read(8 * K), dtype=np.float64).copy()
        nf = np.frombuffer(f.read(4 * K), dtype=np.int32).copy()
        n = ni * nk * nj * K
        arr = [np.frombuffer(f.read(16 * n), dtype=np.complex128).reshape(ni, nk, nj, K).copy() for _ in range(3)]
    if arr[2].size != n:
        raise DesignError(f"{path}: short file")
    box = Box(i0, i0 + ni - 1, k0, k0 + nk - 1, j0, j0 + nj - 1)
    return RegionData(box, lam, om, nf, nrun, dx, dy, dz, dt, (ic, kc, jc), arr[0], arr[1], arr[2])


# ---- the design file ------------------------------------------------------------------------------------------------

@dataclass
class Design:
    wavelengths_nm: List[float]
    regions: List[Dict] = field(default_factory=list)
    design: Optional[Dict] = None
    sources_file: Optional[str] = None
    plane_wave: bool = True
    _eps: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None

    def region(self, name: str, box: Box, dft_out: Optional[str] = None) -> "Design":
        if any(r["name"] == name for r in self.regions):
            raise DesignError(f"region {name!r} given twice")
        r = {"name": name, **box.as_json()}
        if dft_out:
            r["dft_out"] = dft_out
        self.regions.append(r)
        return self

    def design_map(self, region: str, eps: Tuple[np.ndarray, np.ndarray, np.ndarray], eps_bounds: Tuple[float, float],
                   file: str = "eps.bin") -> "Design":
        box = next((r for r in self.regions if r["name"] == region), None)
        if box is None:
            raise DesignError(f"region {region!r} is not defined")
        shape = (box["i"][1] - box["i"][0] + 1, box["k"][1] - box["k"][0] + 1, box["j"][1] - box["j"][0] + 1)
        for a in eps:
            if tuple(a.shape) != shape:
                raise DesignError(f"eps map shape {a.shape} differs from the region's {shape}")
            if np.any(a < eps_bounds[0]) or np.any(a > eps_bounds[1]):
                raise DesignError("an eps value is outside eps_bounds")
        self.design = {"region": region, "eps_map": file, "eps_bounds": [float(eps_bounds[0]), float(eps_bounds[1])]}
        self._eps = eps
        return self

    def as_dict(self) -> Dict:
        d: Dict = {"version": 1, "frequencies_nm": [float(w) for w in self.wavelengths_nm], "regions": self.regions}
        if self.design:
            d["design"] = self.design
        if self.sources_file:
            d["sources"] = self.sources_file
        if not self.plane_wave:
            d["plane_wave"] = False
        return d

    def write(self, path: str) -> str:
        d = os.path.dirname(os.path.abspath(path))
        os.makedirs(d, exist_ok=True)
        if self.design and self._eps is not None:
            write_eps_map(os.path.join(d, self.design["eps_map"]), *self._eps)
        with open(path, "w") as f:
            json.dump(self.as_dict(), f, indent=2)
            f.write("\n")
        return path
