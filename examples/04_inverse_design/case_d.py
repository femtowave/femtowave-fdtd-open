#!/usr/bin/env python3
"""Example 4, quick setting: the one-parameter adjoint optimisation of case D (issue #128, v9a).

A lossless dielectric box about 0.5 lambda across in vacuum, plane wave at lambda = 500 nm, one uniform permittivity
s in [1, 4]; J = +z power through the patch behind the box / the same power with the box empty (s = 1). The reference
is the 61-point sweep G10' (HPC job X5, fp64): s* = 3.027087, J(s*) = 3.326053. The quick run starts the
L-BFGS-B optimiser from one s0 and must land there with |s - s*| <= 0.02 and rel |J - J*| <= 1e-3 in <= 30
forward/adjoint pairs; every run must have final sampled sumE2 / peak sampled sumE2 <= 1e-8, else VOID.
This dimensionless electric-field squared-norm ratio comes from probe_timeseries.csv; it does not establish
total electromagnetic stored energy or independent energy conservation. The run lengths are the
N0 results of job X5 (forward 12000, adjoint 6000 steps): they are fixed here, not searched.

    python3 examples/04_inverse_design/case_d.py OUTDIR TREE [--start S0]

Exit 0 pass, 1 a rule failed (also: the pair budget used up away from s*), 2 VOID (a run did not decay, a binary is
missing, or the script crashed). fp64 only: G10' is registered on the fp64 build.
"""
import os
import sys
import time

import numpy as np

a = sys.argv[1:]
if len(a) < 2:
    print(__doc__); sys.exit(2)
OUT, TREE = (os.path.abspath(x) for x in a[:2])
# default start: the first of the three starts of G10' (the same draw, not its rounded printout 3.4352)
S0 = float(a[a.index("--start") + 1]) if "--start" in a else float(np.random.default_rng(20261108).uniform(1.0, 4.0, 3)[0])
sys.path.insert(0, os.path.join(TREE, "python"))
import femtowave.design as fd      # noqa: E402
import femtowave.adjoint as adj    # noqa: E402
import femtowave.flux as fx        # noqa: E402
import femtowave.optimize as opt   # noqa: E402

# registered reference and rules (issue #128; PR #89 G10')
S_STAR, J_STAR = 3.027087, 3.326053338
TOL_S, TOL_J, MAX_PAIRS, DECAY = 0.02, 1e-3, 30, 1e-8
NMAX_FWD, NMAX_ADJ = 12000, 6000
# case D geometry (validation stage g10p): the same positional arguments, grid 100 cells of 4 nm, lambda 500 nm only
ARGS = [NMAX_FWD, 4, 100, 50, 20.0, 12.0, 4.0]
DES_D = fd.Box(20, 81, 17, 74, 20, 81)
SLAB_D = fd.Box(40, 61, 84, 85, 40, 61)
PATCH = fx.Patch(k=0, i0=0, i1=20, j0=0, j1=20, normal=1.0)
BOUNDS = (1.0, 4.0)
BIN = os.path.join(TREE, "bin", "femtowave_fp64")
if not os.access(BIN, os.X_OK):
    print(f"VOID: binary missing: {BIN} (tools/build_v1.sh)"); sys.exit(2)
os.makedirs(OUT, exist_ok=True)


def unif(s):
    return tuple(np.full(DES_D.shape, float(s)) for _ in range(3))


def case(tag, objective, normalize=False, window=1.0):
    return adj.Case(BIN, ARGS, [500.0], DES_D, SLAB_D, BOUNDS, os.path.join(OUT, tag), adjoint_nmax=NMAX_ADJ,
                    objective=objective, adjoint_window_scale=window, adjoint_normalize=normalize)


t_all = time.time()
times = []
undecayed = []


def _crash(exc_type, exc, tb):
    """A solver error, a missing time line or a missing package is not a failed rule: exit 2 (VOID), not 1."""
    import traceback
    traceback.print_exception(exc_type, exc, tb)
    print(f"[VOID] Example 4 quick setting: the script crashed ({exc_type.__name__}: {exc})")
    sys.exit(2)


sys.excepthook = _crash

# 1. the normalisation: the patch power with the box empty (s = 1)
t = time.time()
vac = adj.forward(case("vacuum", fx.FluxObjective(PATCH)), unif(1.0), "s1")
times.append(("forward s=1", time.time() - t))
if not vac.decay <= DECAY:
    undecayed.append(("vacuum", vac.decay))
P_inc = float(vac.J)
print(f"   vacuum patch power {P_inc:.9e}, decay {vac.decay:.3e}, {times[-1][1]:.1f} s")

# 2. the optimisation from one start
c = case("loop", fx.FluxObjective(PATCH, (1.0 / P_inc,)), normalize=True, window=4.0)
n_call = [0]


def fun_grad(x):
    n_call[0] += 1
    e = unif(x[0])
    t0 = time.time()
    fw = adj.forward(c, e, f"it{n_call[0]}_fwd")
    t1 = time.time()
    lam = adj.adjoint(c, fw, e, f"it{n_call[0]}_adj")
    t2 = time.time()
    d = adj._decay(os.path.join(c.workdir, f"it{n_call[0]}_adj", "run"))
    times.append((f"pair {n_call[0]}", t2 - t0))
    if not fw.decay <= DECAY:
        undecayed.append((f"it{n_call[0]}_fwd", fw.decay))
    if not d <= DECAY:
        undecayed.append((f"it{n_call[0]}_adj", d))
    dJds = float(sum(np.sum(g) for g in adj.gradient(fw, lam)))
    print(f"   pair {n_call[0]:2d}: s {x[0]:.6f}  J {fw.J:.9f}  dJ/ds {dJds:+.6e}  "
          f"(forward {t1 - t0:.1f} s, adjoint {t2 - t1:.1f} s; decay {fw.decay:.1e} / {d:.1e})")
    sys.stdout.flush()
    return fw.J, np.array([dJds])


r = opt.lbfgsb(fun_grad, [S0], [BOUNDS], MAX_PAIRS, maximize=True)
s_end, J_end = float(r.x[0]), float(r.J)
ds, dJ = abs(s_end - S_STAR), abs(J_end - J_STAR) / abs(J_STAR)
print(f"   start s0 {S0:.4f}: s {s_end:.6f}  J {J_end:.9f}  pairs {r.pairs}  status {r.status}")
print(f"   reference (G10', fp64): s* {S_STAR}  J* {J_STAR}   |s - s*| {ds:.2e} (tol {TOL_S})   rel |J - J*| {dJ:.2e} (tol {TOL_J})")
print(f"   wall {time.time() - t_all:.0f} s: " + ", ".join(f"{n} {w:.1f}" for n, w in times))
if undecayed:
    print(f"[VOID] Example 4 quick setting: {len(undecayed)} individual solves did not decay below {DECAY:.0e}: {undecayed[:3]}"); sys.exit(2)
# the budget stop (status "budget", pairs = 30) is judged on the numbers like every other stop: red stays red
ok = ds <= TOL_S and dJ <= TOL_J and r.pairs <= MAX_PAIRS
print(f"[{'OK' if ok else 'FAIL'}] Example 4 quick setting (|s - s*| {ds:.2e} <= {TOL_S}, rel |J - J*| {dJ:.2e} <= {TOL_J}, "
      f"{r.pairs} pairs <= {MAX_PAIRS}, optimiser status {r.status!r})")
sys.exit(0 if ok else 1)
