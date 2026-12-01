#!/usr/bin/env python3
"""M1-c host checks of python/femtowave/flux.py (docs/inverse_design_m1c.md). One [OK]/[FAIL] line per check.

F1 plane wave on the Yee lattice (exact discrete solution): H = E0 / eta0, and the patch flux equals
   |E0|^2 / (2 eta0) * area * cos(k~ dz / 2), both to 1e-12 relative.
F2 the gradient is exact: for random fields and a random direction, 2 Re sum g dE equals the central difference of J
   (exact for a quadratic form) to 1e-10 relative; also for the conj-dropped variant used by tooth (c).
F3 teeth on the plane wave: curl sign flipped (a), normal flipped (b) and conj dropped (c) change the flux by more than
   1e-3 relative.
R  reverse checks (the checks must be able to fail): a gradient with one averaging transpose wrong fails F2; omega
   in place of omega~ fails F1.
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "python"))
from femtowave import flux as fx   # noqa: E402

nbad = 0
def report(name, ok, detail):
    global nbad
    nbad += 0 if ok else 1
    print(f"[{'OK' if ok else 'FAIL'}] {name} ({detail})")

dx = dy = dz = 4e-9
dt = 0.5 * dx / fx.C0
lam = np.array([500e-9, 600e-9])
omega = 2 * np.pi * fx.C0 / lam
ni, nk, nj = 9, 4, 8
p = fx.Patch(k=1, i0=1, i1=6, j0=1, j1=5)
area = (p.i1 - p.i0 + 1) * (p.j1 - p.j0 + 1) * dx * dy
eta0 = fx.MU0 * fx.C0

# F1: x-polarised plane wave along +z on the lattice. Lattice wavenumber from the discrete dispersion.
kt = (2 / dz) * np.arcsin(dz / (fx.C0 * dt) * np.sin(omega * dt / 2))
E0 = np.exp(0.7j) * np.array([1.3, 0.8])
zk = np.arange(nk) * dz                                       # Ex at z = k dz (k local; any offset is a common phase)
ex = np.zeros((ni, nk, nj, 2), complex); ez = np.zeros_like(ex); ey = np.zeros_like(ex)
ex[:] = (E0[None, :] * np.exp(-1j * kt[None, :] * zk[:, None]))[None, :, None, :]
hx, hy = fx.h_on_patch(ex, ez, ey, p, omega, dt, dx, dy, dz)
z_h = (p.k + 0.5) * dz
hy_ref = E0 / eta0 * np.exp(-1j * kt * z_h)
eH = float(np.max(np.abs(hy - hy_ref[None, None, :]) / np.abs(hy_ref)[None, None, :]))
report("F1-H", eH <= 1e-12 and float(np.max(np.abs(hx))) == 0.0, f"max rel |Hy - E0/eta0| = {eH:.2e}, max |Hx| = {np.max(np.abs(hx)):.1e}")
P = fx.flux(ex, ez, ey, p, omega, dt, dx, dy, dz)
P_ref = np.abs(E0) ** 2 / (2 * eta0) * area * np.cos(kt * dz / 2)
eP = float(np.max(np.abs(P - P_ref) / P_ref))
report("F1-P", eP <= 1e-12 and np.all(P > 0), f"max rel |P - I A cos(k~dz/2)| = {eP:.2e}; cos(k~dz/2) - 1 = {np.cos(kt * dz / 2) - 1}")

# F2: exact gradient on random fields
rng = np.random.default_rng(20261108)
def rnd():
    return rng.standard_normal((ni, nk, nj, 2)) + 1j * rng.standard_normal((ni, nk, nj, 2))
E = [rnd(), rnd(), rnd()]; D = [rnd(), rnd(), rnd()]
w = [1.0, 0.6]
def fd_check(grad_fn, **kw):
    h = 1e-3
    Jp = fx.objective(*[e + h * d for e, d in zip(E, D)], p, omega, dt, dx, dy, dz, weights=w, **kw)
    Jm = fx.objective(*[e - h * d for e, d in zip(E, D)], p, omega, dt, dx, dy, dz, weights=w, **kw)
    g = grad_fn(*E, p, omega, dt, dx, dy, dz, weights=w, **kw)
    lin = 2 * sum(np.real(np.sum(gc * dc)) for gc, dc in zip(g, D))
    fd = (Jp - Jm) / (2 * h)
    return abs(lin - fd) / abs(fd), lin, fd
for conj in (True, False):
    r, lin, fd = fd_check(fx.objective_grad, conj=conj)
    report(f"F2-grad conj={conj}", r <= 1e-10 and abs(fd) > 0, f"2 Re sum g dE = {lin:.12e}, central difference {fd:.12e}, rel {r:.2e}")

# F3: teeth change the plane-wave flux by order 1
for name, kw, Pn in (("(a) curl sign", dict(curl_sign=-1.0), None), ("(c) conj dropped", dict(conj=False), None),
                     ("(b) normal", {}, fx.flux(ex, ez, ey, fx.Patch(p.k, p.i0, p.i1, p.j0, p.j1, -1.0), omega, dt, dx, dy, dz))):
    Pt = Pn if Pn is not None else fx.flux(ex, ez, ey, p, omega, dt, dx, dy, dz, **kw)
    d = float(np.max(np.abs(Pt - P) / np.abs(P)))
    report(f"F3-tooth {name}", d > 1e-3, f"relative change of the flux {d:.3e} (must exceed 1e-3)")

# R: reverse checks
def bad_grad(*a, **kw):
    gx, gz, gy = fx.objective_grad(*a, **kw)
    pp = a[3]
    gx[pp.i0:pp.i1 + 1, pp.k + 1, pp.j0:pp.j1 + 1] *= 0.5          # break the Ex averaging transpose
    return gx, gz, gy
r, _, _ = fd_check(bad_grad)
report("R-grad (broken transpose must fail F2)", r > 1e-10, f"rel {r:.2e}")
# omega instead of omega~ in alpha must fail F1 (the lattice constant is what F1 tests). Note: dropping the E averaging
# would NOT be caught here: for a plane wave Re(E(k) conj(Hy)) and Re(E_avg conj(Hy)) are both cos(k~ dz/2) |E0|^2/eta0.
P_om = P * fx.omega_tilde(omega, dt) / omega            # alpha scales as 1 / w~, P as 1 / w~
e_om = float(np.max(np.abs(P_om - P_ref) / P_ref))
report("R-omega (omega for omega~ must fail F1)", e_om > 1e-12, f"rel {e_om:.2e}")

print(f"summary: {nbad} failed")
sys.exit(1 if nbad else 0)
