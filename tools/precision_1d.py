#!/usr/bin/env python3
"""Storage-precision experiment on a 1-D Yee grid (report only; the mixed-precision handout, technique 3).

The fields are STORED in fp16 / bf16 / fp32 and every update is COMPUTED in fp32 (or everything in fp64 for the
reference). After each step the stored arrays are rounded to the storage format. Variant "fp16/T": the fields are
kept in fp32 for T steps and rounded to fp16 only every T-th step, the way a temporally blocked kernel would write
global memory once per pass.

Cases (S = 1 in vacuum, where the 1-D update is exact and the first-order Mur boundary absorbs exactly):
  A  dielectric slab eps 4, 200 cells thick, 40000 steps (the length of the periodic TMM acceptance runs)
  B  high-contrast slab eps 12, 400 cells thick, 150000 steps (a resonant slab that rings, the open-space run length)
Monitors: R from the reflected field (total minus a vacuum run of the same storage), T after the slab; running DFT in
fp64 at 50 frequencies. Reported: max |dR|, max |dT| against the fp64 run of the same case, and the fp64 run against
the transfer matrix of the slab (the discretisation error, for scale).

    precision_1d.py [--quick]
"""
import sys
import numpy as np

C0 = 299792458.0


def to_bf16(x):
    """Round a float32 array to bfloat16 (round to nearest even), returned as float32."""
    b = np.asarray(x, dtype=np.float32).view(np.uint32)
    lsb = (b >> 16) & 1
    r = (b + 0x7FFF + lsb) & 0xFFFF0000
    return r.astype(np.uint32).view(np.float32)


def store(x, mode):
    if mode == "fp64":
        return x
    if mode == "fp32":
        return x.astype(np.float32)
    if mode.startswith("fp16"):
        return x.astype(np.float16).astype(np.float32)
    if mode == "bf16":
        return to_bf16(x)
    raise ValueError(mode)


FREQS = np.linspace(0.002, 0.02, 50)     # cycles per step: at 0.02 a wave in eps 12 has 14 cells per wavelength, in eps 4 25


def run(case, mode, T=1, slab=True):
    """Normalised 1-D Yee, S = 1 in vacuum: H[k] += E[k+1] - E[k]; E[k] += (1/eps[k]) (H[k] - H[k-1])."""
    N, k0, thick, eps_s, nsteps = case
    dt_f = np.float64 if mode == "fp64" else np.float32
    eps = np.ones(N)
    if slab:
        eps[k0:k0 + thick] = eps_s
    ce = (1.0 / eps).astype(dt_f)
    ex = np.zeros(N, dt_f); hy = np.zeros(N, dt_f)
    ks, kr, kt = 50, 100, k0 + thick + 50
    ph_r = np.zeros(FREQS.size, complex); ph_t = np.zeros(FREQS.size, complex)
    t0, w = 40.0, 6.0                       # differentiated Gaussian: no DC, broadband up to about 0.06 cycles/step
    for n in range(1, nsteps + 1):
        hy[:-1] += ex[1:] - ex[:-1]
        e1, eN = ex[1], ex[-2]
        ex[1:] += ce[1:] * (hy[1:] - hy[:-1])
        x = (n - t0) / w
        ex[ks] += dt_f(-2.0 * x * np.exp(-x * x))
        ex[0] = e1; ex[-1] = eN             # first-order Mur, exact at S = 1 in vacuum
        if mode != "fp64" and (n % T == 0):
            ex = store(ex, mode).astype(dt_f); hy = store(hy, mode).astype(dt_f)
        e = np.exp(-2j * np.pi * FREQS * n)
        ph_r += float(ex[kr]) * e
        ph_t += float(ex[kt]) * e
    return ph_r, ph_t


def spectra(case, mode, T=1):
    r_tot, t_tot = run(case, mode, T, True)
    r_inc, t_inc = run(case, mode, T, False)
    R = np.abs(r_tot - r_inc) ** 2 / np.abs(r_inc) ** 2
    Tt = np.abs(t_tot) ** 2 / np.abs(t_inc) ** 2
    return R, Tt


def tmm(eps_s, thick, freqs):
    n = np.sqrt(eps_s); d = thick
    k = 2 * np.pi * freqs
    r12 = (1 - n) / (1 + n)
    ph = np.exp(-2j * n * k * d)
    r = (r12 * (1 - ph)) / (1 - r12 ** 2 * ph)
    t = ((1 - r12 ** 2) * np.exp(-1j * n * k * d)) / (1 - r12 ** 2 * ph)
    return np.abs(r) ** 2, np.abs(t) ** 2


def main():
    quick = "--quick" in sys.argv
    cases = {"A": (1400, 500, 200, 4.0, 4000 if quick else 40000),
             "B": (2000, 600, 400, 12.0, 15000 if quick else 150000)}
    for name, case in cases.items():
        R64, T64 = spectra(case, "fp64")
        Rt, Tt = tmm(case[3], case[2], FREQS)
        print(f"case {name}: eps {case[3]}, {case[2]} cells, {case[4]} steps")
        print(f"  fp64 vs transfer matrix (discretisation, for scale): max|dR| {np.max(np.abs(R64 - Rt)):.3e}  max|dT| {np.max(np.abs(T64 - Tt)):.3e}")
        for mode, T in (("fp32", 1), ("fp16", 1), ("bf16", 1), ("fp16/T", 2), ("fp16/T", 4)):
            R, Tr = spectra(case, mode, T)
            lab = mode if T == 1 else f"fp16 every {T} steps"
            print(f"  {lab:20s} vs fp64: max|dR| {np.max(np.abs(R - R64)):.3e}  max|dT| {np.max(np.abs(Tr - T64)):.3e}")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
