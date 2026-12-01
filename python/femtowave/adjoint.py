"""The adjoint gradient of a frequency-domain objective with respect to the permittivity of the design samples
(docs/inverse_design_m1.md, section 5; M1-b). One forward run and one adjoint run per gradient, whatever the number of
samples. Everything here is host side; the solver only runs with the files `femtowave.design` writes.

The discrete system (derived from the solver's update equations, section "Constant" below; checked by gate G4):

    E^(n) = E^(n-1) + cb_c [ (curl H)^(n-1/2) - s_c[n] ],   H^(n+1/2) = H^(n-1/2) - (dt / mu0) curl E^(n),

    cb_c = dt / (eps0 eps_c). With the running DFT X(omega) = sum_n x[n] exp(-i omega n dt) of every per-step signal
    (H at half steps), the equations become Maxwell's equations in the e^{+i omega t} convention at the numerical
    frequency w~ = (2 / dt) sin(omega dt / 2):

        i w~ eps0 eps_c E_c = (curl H)_c - J_c,     i w~ mu0 H = -curl E,     J_c = exp(+i omega dt / 2) S_c,

    so   A(eps) E = b,  A = curlcurl - w~^2 mu0 eps0 diag(eps),  b = -i w~ mu0 J + (the incident-wave terms).
    A is symmetric on a uniform grid (reciprocity, gate G3). For a real objective J(E, E*):

        dJ/d eps_c = 2 w~^2 mu0 eps0 Re[ lambda_c E_c ],   A lambda = g,  g_p = dJ/dE_p (E* held fixed),

    and lambda is the field of a run without the plane wave whose sources have the running-DFT amplitudes

        S_p = exp(-i omega dt / 2) * i g_p / (w~ mu0)        (b_adj = -i w~ mu0 exp(+i omega dt/2) S = g).

    Summed over the design frequencies. The constant is the discrete one: w~, not omega, and the half-step phase of
    the source; nothing in it is fitted.

Objectives. The objective is a callable obj(e_probe, omega, dt, spacing) -> (J, g), g = dJ/dE with E* held fixed,
evaluated on the probe region's E DFT. The default (Case.objective None) is M1-b's sum of |E|^2 over the probe region
(`probe_energy`); M1-c passes femtowave.flux.FluxObjective, whose probe region is the slab around the flux patch.
Probe samples where g is exactly zero at every frequency get no adjoint source (for |E|^2 there are none, so M1-b's
runs are unchanged).
"""
from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import design as fd

C0 = 299792458.0
EPS0 = 8.8541878128e-12
MU0 = 4.0 * np.pi * 1.0e-7


def eps_from_rho(rho: np.ndarray, eps_bg: float, eps_fill: float) -> np.ndarray:
    """Linear interpolation of the permittivity: eps = eps_bg + rho (eps_fill - eps_bg), rho in [0, 1]."""
    rho = np.asarray(rho, dtype=float)
    if np.any(rho < 0) or np.any(rho > 1):
        raise ValueError("rho must lie in [0, 1]")
    return eps_bg + rho * (eps_fill - eps_bg)


def omega_tilde(omega: np.ndarray, dt: float) -> np.ndarray:
    """The numerical frequency of the leap-frog step, (2 / dt) sin(omega dt / 2)."""
    return (2.0 / dt) * np.sin(np.asarray(omega) * dt / 2.0)


@dataclass
class Case:
    """One gradient problem: the run, the design region, the probe region, the objective."""
    binary: str
    args: List[str]                  # the positional open-space arguments (nmax scene gridN nfreq radius core dx)
    wavelengths_nm: Sequence[float]
    design_box: fd.Box
    probe_box: fd.Box
    eps_bounds: Tuple[float, float]
    workdir: str
    env: Optional[Dict[str, str]] = None
    adjoint_nmax: Optional[int] = None   # steps of the adjoint run (None: the forward run's). Each run must have decayed
                                         # (section 7); the DFT of a decayed run does not depend on its length.
    objective: Optional[Callable] = None     # obj(e_probe, omega, dt, spacing) -> (J, g); None: probe_energy (M1-b)
    adjoint_window_scale: float = 1.0        # the adjoint sources' Gaussian window: width scale * tau, centre scale * t0.
                                             # Only the DFT at the design frequencies is prescribed; a wider window puts
                                             # less of the signal at low frequencies (1.0: the forward pulse's, M1-b)
    adjoint_normalize: bool = False          # scale the adjoint sources by the power of two that brings max |amp| near 1
                                             # (exact in fp64; keeps the fp32 run out of underflow). False: M1-b's path


@dataclass
class Forward:
    J: float
    e_design: Tuple[np.ndarray, np.ndarray, np.ndarray]   # (ex, ez, ey) of the design region, (ni, nk, nj, K)
    e_probe: Tuple[np.ndarray, np.ndarray, np.ndarray]
    dt: float
    tau: float
    t0: float
    nmax: int
    omega: np.ndarray                                    # the snapped design frequencies (rad/s)
    decay: float                                         # sumE2 at the last probe sample / its peak (probe_timeseries.csv)
    log: str
    spacing: Tuple[float, float, float] = (0.0, 0.0, 0.0)  # (dx, dy, dz) of the run, from the region file


def _run(binary: str, args: Sequence[str], design_json: str, cwd: str, env: Optional[Dict[str, str]] = None) -> str:
    os.makedirs(cwd, exist_ok=True)
    e = dict(os.environ)
    # Fixed-length runs: the adjoint method needs the forward and adjoint DFTs over the same, fully decayed window
    # (section 7), so the automatic shutoff (on by default since PR #122, level 1e-6) is switched off here unless the
    # caller sets FDTD_AUTO_SHUTOFF itself. With the shutoff on, a run stops at 1e-6 of its peak and the driver's
    # 1e-8 decay rule reports VOID (job EX4M, 2026-11-22: 26 runs did not decay below 1e-8).
    e.setdefault("FDTD_AUTO_SHUTOFF", "0")
    e.update(env or {})
    cmd = [binary, "--scene", "openspace"] + [str(a) for a in args] + ["--design", design_json]
    with open(os.path.join(cwd, "log.txt"), "w") as f:
        rc = subprocess.call(cmd, cwd=cwd, stdout=f, stderr=subprocess.STDOUT, env=e)
    log = open(os.path.join(cwd, "log.txt"), errors="replace").read()
    if rc != 0:
        raise RuntimeError(f"solver failed (rc {rc}) in {cwd}: " + "\n".join(l for l in log.splitlines() if "FATAL" in l)[:500])
    return log


def _time_params(log: str) -> Tuple[float, float, float, int]:
    import re
    m = re.search(r"\[DESIGN\] time: dt=([0-9.eE+-]+) s  pulse tau=([0-9.eE+-]+) s  t0=([0-9.eE+-]+) s  nmax=(\d+)", log)
    if not m:
        raise RuntimeError("no [DESIGN] time line in the solver log")
    return float(m.group(1)), float(m.group(2)), float(m.group(3)), int(m.group(4))


def _decay(cwd: str) -> float:
    p = os.path.join(cwd, "probe_timeseries.csv")
    if not os.path.exists(p):
        return float("nan")
    rows = [l.split(",") for l in open(p).read().strip().splitlines() if l and not l.startswith("#") and l[0].isdigit()]
    if len(rows) < 2:
        return float("nan")
    e2 = np.array([float(r[1]) for r in rows])
    return float(e2[-1] / max(e2.max(), 1e-300))


def objective(e_probe: Tuple[np.ndarray, np.ndarray, np.ndarray]) -> Tuple[float, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """J = sum over components, probe samples and frequencies of |E|^2; g = dJ/dE (E* fixed) = conj(E)."""
    J = float(sum(np.sum(np.abs(a) ** 2) for a in e_probe))
    return J, tuple(np.conj(a) for a in e_probe)  # type: ignore[return-value]


def probe_energy(e_probe, omega, dt, spacing):
    """The M1-b objective in the objective-callable form (the default of Case.objective)."""
    return objective(e_probe)


def _objective_of(case: "Case", override: Optional[Callable] = None) -> Callable:
    if override is not None:
        return override
    return case.objective if case.objective is not None else probe_energy


def forward(case: Case, eps: Tuple[np.ndarray, np.ndarray, np.ndarray], tag: str = "fwd") -> Forward:
    """The forward run with the design map; returns J, the fields of both regions and the run's time parameters."""
    d = os.path.join(case.workdir, tag)
    os.makedirs(d, exist_ok=True)
    D = fd.Design(list(case.wavelengths_nm))
    D.region("design", case.design_box, "design_dft.bin")
    D.region("probe", case.probe_box, "probe_dft.bin")
    D.design_map("design", eps, case.eps_bounds)
    D.write(os.path.join(d, "design.json"))
    log = _run(case.binary, case.args, os.path.join(d, "design.json"), os.path.join(d, "run"), case.env)
    R = fd.read_region(os.path.join(d, "design_dft.bin"))
    P = fd.read_region(os.path.join(d, "probe_dft.bin"))
    dt, tau, t0, nmax = _time_params(log)
    spacing = (P.dx, P.dy, P.dz)
    J, _ = _objective_of(case)((P.ex, P.ez, P.ey), P.omega, dt, spacing)
    return Forward(J, (R.ex, R.ez, R.ey), (P.ex, P.ez, P.ey), dt, tau, t0, nmax, P.omega, _decay(os.path.join(d, "run")), log,
                   spacing)


def adjoint_sources(case: Case, fw: Forward, g: Tuple[np.ndarray, np.ndarray, np.ndarray], sign: float = 1.0,
                    half_step_phase: float = 1.0) -> Tuple[List[Tuple[str, int, int, int]], np.ndarray]:
    """The source list and amplitudes of the adjoint run: S_p = exp(-i omega dt/2) i g_p / (w~ mu0) at every probe sample
    and component. sign / half_step_phase are the reverse-test hooks of gate G6 (1.0 in production)."""
    wt = omega_tilde(fw.omega, fw.dt)
    phase = np.exp(-1j * half_step_phase * fw.omega * fw.dt / 2.0)
    samples: List[Tuple[str, int, int, int]] = []
    amps: List[np.ndarray] = []
    b = case.probe_box
    for comp, gc in zip(("ex", "ez", "ey"), g):
        for ii in range(b.i1 - b.i0 + 1):
            for kk in range(b.k1 - b.k0 + 1):
                for jj in range(b.j1 - b.j0 + 1):
                    if not np.any(gc[ii, kk, jj, :] != 0):
                        continue                      # g is zero here at every frequency: no source
                    samples.append((comp, b.i0 + ii, b.k0 + kk, b.j0 + jj))
                    amps.append(sign * phase * 1j * gc[ii, kk, jj, :] / (wt * MU0))
    return samples, np.array(amps)


def adjoint(case: Case, fw: Forward, eps: Tuple[np.ndarray, np.ndarray, np.ndarray], tag: str = "adj", sign: float = 1.0,
            half_step_phase: float = 1.0, objective_override: Optional[Callable] = None,
            amp_scale: float = 1.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The adjoint run: no plane wave, the sources of adjoint_sources(); returns lambda over the design region.
    objective_override replaces the case's objective for the adjoint amplitudes only (the tooth hooks of M1-c G9).
    amp_scale multiplies the source amplitudes and divides lambda (the run is linear): a power of two keeps it exact in
    fp64 and moves tiny amplitudes out of the fp32 underflow range (1.0: no scaling)."""
    d = os.path.join(case.workdir, tag)
    os.makedirs(d, exist_ok=True)
    _, g = _objective_of(case, objective_override)(fw.e_probe, fw.omega, fw.dt, fw.spacing)
    samples, amps = adjoint_sources(case, fw, g, sign, half_step_phase)
    if case.adjoint_normalize and amp_scale == 1.0:
        amax = float(np.max(np.abs(amps))) if len(amps) else 0.0
        if amax > 0:
            amp_scale = 2.0 ** int(np.round(-np.log2(amax)))
    n_adj = int(case.adjoint_nmax or fw.nmax)
    ws = float(case.adjoint_window_scale)
    if not ws > 0:
        raise ValueError("adjoint_window_scale must be positive")
    info = fd.write_sources(os.path.join(d, "src.bin"), samples, amps * amp_scale, fw.omega, fw.dt, n_adj, ws * fw.t0, ws * fw.tau)
    if info["dft_rel_error"] > 1e-10:
        raise RuntimeError(f"adjoint source basis solve: DFT error {info['dft_rel_error']:.2e}")
    D = fd.Design(list(case.wavelengths_nm))
    D.region("design", case.design_box, "design_dft.bin")
    D.region("probe", case.probe_box, "probe_dft.bin")
    D.design_map("design", eps, case.eps_bounds)
    D.sources_file = "src.bin"
    D.plane_wave = False
    D.write(os.path.join(d, "design.json"))
    args = list(case.args)
    args[0] = n_adj
    _run(case.binary, args, os.path.join(d, "design.json"), os.path.join(d, "run"), case.env)
    R = fd.read_region(os.path.join(d, "design_dft.bin"))
    if amp_scale != 1.0:
        return R.ex / amp_scale, R.ez / amp_scale, R.ey / amp_scale
    return R.ex, R.ez, R.ey


def gradient(fw: Forward, lam: Tuple[np.ndarray, np.ndarray, np.ndarray], use_omega_tilde: bool = True,
             swap_xy: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """dJ/d eps_c = sum_k 2 w~_k^2 mu0 eps0 Re[lambda_c,k E_c,k] per component map. use_omega_tilde / swap_xy are the
    reverse-test hooks of gate G6 (True / False in production)."""
    w = omega_tilde(fw.omega, fw.dt) if use_omega_tilde else np.asarray(fw.omega)
    c = 2.0 * (w ** 2) * MU0 * EPS0                                       # (K,)
    e = list(fw.e_design)
    if swap_xy:
        e[0], e[2] = e[2], e[0]
    return tuple(np.sum(c * np.real(l * ec), axis=-1) for l, ec in zip(lam, e))  # type: ignore[return-value]
