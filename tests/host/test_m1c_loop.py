#!/usr/bin/env python3
"""Host checks of the M1-c plumbing (docs/inverse_design_m1c.md): no GPU, no solver run.

L1  flux.incident_intensity against the closed-form transform of the solver's pulse (Gaussian times sine): the sum
    over steps equals (1/dt) times the continuous transform within the bound of the pulse's start at -4 tau (the
    solver truncates the same way). Reverse: w_c = 2 / tau.
L2  fp32 rounding of the pulse table changes I_inc by less than 1e-6 (relative).
L3  FluxObjective returns flux.objective / flux.objective_grad; normal_override changes g only.
L4  adjoint_sources: samples with g == 0 at every frequency get no source; with |E|^2 (M1-b) every sample keeps one.
L5  Case.objective is used by forward's J and by adjoint's amplitudes (a stub binary is not needed: checked through
    _objective_of).
L6  optimize.lbfgsb on a smooth 1-D test objective with a known interior maximum, three starts (seed 20261108):
    |s - s*| <= 0.02 within 30 evaluations; the cache answers a repeated point; the budget stops at max_pairs.
    Reverse: the gradient with the wrong sign must not meet the criteria. Needs SciPy (reported, not skipped silently).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "python"))
import femtowave.flux as fx       # noqa: E402
import femtowave.adjoint as adj   # noqa: E402
import femtowave.design as fd     # noqa: E402

fails = 0


def check(name, ok, detail):
    global fails
    print(f"  {'ok  ' if ok else 'FAIL'} {name}  {detail}")
    if not ok:
        fails += 1


C0 = 299792458.0
wmax, wmin = 2 * np.pi * C0 / 300e-9, 2 * np.pi * C0 / 900e-9
tau = 4.0 / (wmax - wmin)
dt = 4e-9 / (C0 * np.sqrt(3)) * 0.99          # a Courant-limited step of the 4 nm grid (only the sampling matters)
nmax = 3000
lam = np.array([500e-9, 600e-9])
om = 2 * np.pi * C0 / lam
eta = np.sqrt(fx.MU0 / 8.8541878128e-12)


def closed_form(om, wc):
    # FT of exp(-(t/tau)^2) sin(wc t) with the shift t -> t - 4 tau (phase only): (sqrt(pi) tau / 2i)(G(w-wc) - G(w+wc))
    G = lambda w: np.exp(-(w * tau) ** 2 / 4.0)
    return np.abs(np.sqrt(np.pi) * tau / 2.0 * (G(om - wc) - G(om + wc))) / dt


print("== L1/L2 incident intensity")
I = fx.incident_intensity(om, dt, nmax, tau, fp32=False)
Iref = eta * closed_form(om, 4.0 / tau) ** 2 / 2.0
e1 = float(np.max(np.abs(I / Iref - 1)))
# The pulse starts 4 tau before its peak (as in the solver), the closed form integrates from -inf: the missing tail of
# the envelope is at most (sqrt(pi)/2) tau erfc(4) / dt in |snc|, so I_inc may differ by twice that relative bound.
# (The first version of this check used 1e-9 and failed at 1.30e-8 for this reason; the bound is derived, not fitted.)
from math import erfc  # noqa: E402
tail = (np.sqrt(np.pi) / 2.0) * tau * erfc(4.0) / dt
r1 = np.abs(I / Iref - 1)
tol1 = 2.0 * tail / closed_form(om, 4.0 / tau) + 1e-12          # per frequency
check("L1 sum vs closed form", bool(np.all(r1 <= tol1)),
      "rel " + ", ".join(f"{a:.2e} (tol {b:.2e})" for a, b in zip(r1, tol1)) + " at 500 / 600 nm: the truncation bound at -4 tau")
Ibad = eta * closed_form(om, 2.0 / tau) ** 2 / 2.0
check("L1 reverse: w_c = 2 / tau is caught", float(np.max(np.abs(I / Ibad - 1))) > 1e-3, f"rel {float(np.max(np.abs(I / Ibad - 1))):.2e}")
I32 = fx.incident_intensity(om, dt, nmax, tau, fp32=True)
e2 = float(np.max(np.abs(I32 / I - 1)))
check("L2 fp32 pulse table", e2 <= 1e-6, f"max rel {e2:.2e} (tol 1e-6)")

print("== L3 FluxObjective")
rng = np.random.default_rng(1)
shape = (22, 2, 22, 2)
E = tuple(rng.standard_normal(shape) + 1j * rng.standard_normal(shape) for _ in range(3))
P = fx.Patch(0, 0, 20, 0, 20, 1.0)
sp = (4e-9, 4e-9, 4e-9)
obj = fx.FluxObjective(P, (1.0, 0.5))
J, g = obj(E, om, dt, sp)
J0 = fx.objective(*E, P, om, dt, *sp, weights=(1.0, 0.5))
g0 = fx.objective_grad(*E, P, om, dt, *sp, weights=(1.0, 0.5))
check("L3 J and g", J == J0 and all(np.array_equal(a, b) for a, b in zip(g, g0)), f"J {J:.6e}")
Jn, gn = fx.FluxObjective(P, (1.0, 0.5), normal_override=-1.0)(E, om, dt, sp)
check("L3 normal_override: J unchanged, g flipped", Jn == J and all(np.allclose(a, -b) for a, b in zip(gn, g)), "")

print("== L4 adjoint source filtering")
box = fd.Box(40, 61, 65, 66, 40, 61)
case = adj.Case("unused", [3000], [500.0, 600.0], fd.Box(41, 60, 46, 55, 41, 60), box, (1.0, 2.25), "/tmp/unused", objective=obj)
fw = adj.Forward(J, E, E, dt, tau, 4 * tau, nmax, om, 0.0, "", sp)
s_flux, a_flux = adj.adjoint_sources(case, fw, g)
nz = sum(int(np.count_nonzero(np.any(gc != 0, axis=-1))) for gc in g)
total = 3 * int(np.prod(shape[:3]))
check("L4 flux: only samples with g != 0", len(s_flux) == nz and nz < total, f"{len(s_flux)} sources of {total} samples")
_, g_e = adj.objective(E)
s_e, _ = adj.adjoint_sources(case, fw, g_e)
check("L4 |E|^2: every sample keeps its source", len(s_e) == total, f"{len(s_e)} of {total}")
check("L4 amplitudes of kept samples are non-zero", bool(np.all(np.any(a_flux != 0, axis=1))), "")

print("== L5 objective selection")
check("L5 case objective used", adj._objective_of(case) is obj, "")
case_b = adj.Case("unused", [3000], [500.0], case.design_box, box, (1.0, 2.25), "/tmp/unused")
check("L5 default is the M1-b probe energy", adj._objective_of(case_b) is adj.probe_energy, "")
ov = fx.FluxObjective(P, curl_sign=-1.0)
check("L5 override wins (G9 teeth)", adj._objective_of(case, ov) is ov, "")

print("== L6 optimize.lbfgsb")
try:
    import scipy  # noqa: F401
    have_scipy = True
except ImportError:
    have_scipy = False
if not have_scipy:
    check("L6 SciPy available", False, "SciPy is not installed: the design loop cannot run here")
else:
    import femtowave.optimize as opt
    s_star = 2.3713

    def Jf(s):   # a smooth interior maximum with a curvature like a transmission resonance
        return 0.8 + 0.15 * np.exp(-((s - s_star) / 0.6) ** 2) + 0.02 * np.cos(1.3 * s)

    def dJ(s):
        return -0.15 * 2 * (s - s_star) / 0.36 * np.exp(-((s - s_star) / 0.6) ** 2) - 0.026 * np.sin(1.3 * s)

    ss = np.linspace(1, 4, 300001)
    s_ref = float(ss[np.argmax(Jf(ss))])
    starts = np.random.default_rng(20261108).uniform(1.0, 4.0, 3)
    worst, maxp = 0.0, 0
    for x0 in starts:
        r = opt.lbfgsb(lambda x: (float(Jf(x[0])), np.array([dJ(x[0])])), [x0], [(1.0, 4.0)], 30)
        worst = max(worst, abs(float(r.x[0]) - s_ref)); maxp = max(maxp, r.pairs)
        print(f"     start {x0:.4f} -> s {float(r.x[0]):.6f}  pairs {r.pairs}  status {r.status}")
    check("L6 three starts reach s*", worst <= 0.02 and maxp <= 30, f"max |s - s*| {worst:.2e} (s* {s_ref:.5f}), max pairs {maxp}")
    calls = []

    def counted(x):
        calls.append(float(x[0])); return float(Jf(x[0])), np.array([dJ(x[0])])
    Bq = opt.Budget(counted, 5)
    Bq(np.array([2.0])); Bq(np.array([2.0]))
    check("L6 cache: a repeated point costs no run", len(calls) == 1 and Bq.pairs == 1, f"runs {len(calls)}")
    r = opt.lbfgsb(lambda x: (float(Jf(x[0])), np.array([dJ(x[0])])), [1.2], [(1.0, 4.0)], 3)
    check("L6 budget is a hard limit", r.pairs <= 3, f"pairs {r.pairs}, status {r.status}")
    bad = [opt.lbfgsb(lambda x: (float(Jf(x[0])), np.array([-dJ(x[0])])), [x0], [(1.0, 4.0)], 30) for x0 in starts]
    wb = max(abs(float(b.x[0]) - s_ref) for b in bad)
    check("L6 reverse: wrong-sign gradient misses s*", wb > 0.02, f"max |s - s*| {wb:.2e}")

# ---- L7..: accepted iterates of optimize.lbfgsb ----

def _l7_quadratic(x):
    weights = np.arange(1.0, 7.0)
    target = np.linspace(-0.5, 0.5, 6)
    delta = x - target
    return float(0.5 * np.sum(weights * delta**2)), weights * delta


def _l7_rosenbrock(x):
    residual = x[1:] - x[:-1]**2
    J = np.sum(100.0 * residual**2 + (1.0 - x[:-1])**2)
    g = np.zeros_like(x)
    g[:-1] += -400.0 * x[:-1] * residual + 2.0 * (x[:-1] - 1.0)
    g[1:] += 200.0 * residual
    return float(J), g


def _l7_nonincreasing(values):
    values = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(values)):
        return False
    tolerance = 1e-12 * np.maximum(
        1.0, np.maximum(np.abs(values[:-1]), np.abs(values[1:]))
    )
    return bool(np.all(np.diff(values) <= tolerance))


def _l7_legacy_lbfgsb(fun_grad, x0, bounds, max_pairs, maximize):
    """The supplied pre-change algorithm, for evaluation-sequence regression."""
    from scipy.optimize import minimize
    import femtowave.optimize as opt

    sgn = -1.0 if maximize else 1.0
    budget = opt.Budget(fun_grad, max_pairs)

    def f(x):
        J, g = budget(x)
        return sgn * J, sgn * g

    x0 = np.clip(
        np.asarray(x0, dtype=float),
        [b[0] for b in bounds],
        [b[1] for b in bounds],
    )
    try:
        result = minimize(
            f, x0, jac=True, method="L-BFGS-B", bounds=list(bounds),
            options={
                "ftol": opt.FTOL,
                "gtol": opt.GTOL,
                "maxfun": max_pairs + 1,
                "maxiter": max_pairs + 1,
            },
        )
        status = "converged" if result.success else str(result.message)
    except opt.BudgetExceeded:
        status = "budget"

    if not budget.history:
        raise RuntimeError("the loop made no evaluation")
    best = (
        max(budget.history, key=lambda h: h[1])
        if maximize
        else min(budget.history, key=lambda h: h[1])
    )
    return opt.Result(best[0], best[1], budget.pairs, status, budget.history)


def _l7_check_trace(name, result, fun_grad, maximize):
    import femtowave.optimize as opt

    check(
        name + " nonempty accepted trace",
        bool(result.accepted),
        f"{len(result.accepted)} accepted, {result.pairs} evaluations",
    )
    if not result.accepted:
        return

    # Include the initial evaluated point to check the first accepted step.
    values = [result.history[0][1]] + [entry[1] for entry in result.accepted]
    signed = -np.asarray(values) if maximize else np.asarray(values)
    check(
        name + " accepted monotonicity",
        _l7_nonincreasing(signed),
        "original J increases for maximize=True, decreases otherwise",
    )

    _, last_J, last_x, _ = result.accepted[-1]
    check(
        name + " accepted endpoint",
        result.J_accepted == last_J
        and np.array_equal(result.x_accepted, last_x),
        f"J_accepted={result.J_accepted}",
    )

    mapped = True
    independent = True
    for expected_iteration, (iteration, J, x, index) in enumerate(
        result.accepted, start=1
    ):
        if not 0 <= index < len(result.history):
            mapped = False
            continue
        xh, Jh, gh = result.history[index]
        analytic_J, analytic_g = fun_grad(x)
        mapped = mapped and (
            iteration == expected_iteration
            and np.array_equal(x, xh)
            and J == Jh == analytic_J
            and np.array_equal(gh, analytic_g)
        )
        independent = independent and not np.shares_memory(x, xh)

    check(
        name + " every accepted point was evaluated",
        mapped,
        "indices, original J, x and analytic gradient match cached records",
    )
    check(
        name + " accepted arrays are independent copies",
        independent
        and not np.shares_memory(result.x_accepted, last_x)
        and all(
            not np.shares_memory(result.x_accepted, h[0])
            for h in result.history
        ),
        "",
    )

    legacy_constructed = opt.Result(
        result.x, result.J, result.pairs, result.status, result.history
    )
    check(
        name + " five-field Result construction",
        legacy_constructed.accepted == []
        and legacy_constructed.x_accepted is None
        and legacy_constructed.J_accepted is None,
        "",
    )


def test_l7_accepted_iterates():
    import femtowave.optimize as opt

    bounds = [(-2.0, 2.0)] * 6

    def negative_quadratic(x):
        J, g = _l7_quadratic(x)
        return -J, -g

    cases = [
        ("L7 quadratic min", _l7_quadratic, np.full(6, 1.5), False),
        ("L7 quadratic max", negative_quadratic, np.full(6, 1.5), True),
        ("L7 Rosenbrock min", _l7_rosenbrock, np.zeros(6), False),
    ]
    for name, fun_grad, x0, maximize in cases:
        result = opt.lbfgsb(fun_grad, x0, bounds, 1000, maximize=maximize)
        _l7_check_trace(name, result, fun_grad, maximize)
        check(
            name + " converged near analytic optimum",
            result.status == "converged"
            and result.J_accepted is not None
            and abs(result.J_accepted) < 1e-8,
            f"status={result.status}, J_accepted={result.J_accepted}",
        )
        if fun_grad is _l7_rosenbrock:
            check(
                "L7 reverse: evaluation history fails monotonicity",
                not _l7_nonincreasing([h[1] for h in result.history]),
                "rejected line-search trials must not be treated as iterates",
            )


def test_l8_legacy_sequence_and_budget():
    import femtowave.optimize as opt

    bounds = [(-2.0, 2.0)] * 6
    # A one-pair budget stops during the first line search. Two pairs also
    # exercise a cached rejected trial before any accepted iteration.
    for max_pairs in (1, 2, 20, 1000):
        calls = []

        def counted(x):
            calls.append(x.copy())
            return _l7_rosenbrock(x)

        result = opt.lbfgsb(
            counted, np.zeros(6), bounds, max_pairs, maximize=False
        )
        reference = _l7_legacy_lbfgsb(
            _l7_rosenbrock, np.zeros(6), bounds, max_pairs, False
        )
        same_history = len(result.history) == len(reference.history) and all(
            np.array_equal(a[0], b[0])
            and a[1] == b[1]
            and np.array_equal(a[2], b[2])
            for a, b in zip(result.history, reference.history)
        )
        check(
            f"L8 unchanged legacy result, budget={max_pairs}",
            same_history
            and np.array_equal(result.x, reference.x)
            and result.J == reference.J
            and result.pairs == reference.pairs
            and result.status == reference.status,
            f"pairs={result.pairs}, status={result.status}",
        )
        check(
            f"L8 hard budget and no callback evaluations, budget={max_pairs}",
            len(calls) == result.pairs == len(result.history)
            and result.pairs <= max_pairs
            and all(
                np.array_equal(x, record[0])
                for x, record in zip(calls, result.history)
            ),
            f"objective calls={len(calls)}",
        )
        if result.accepted:
            _l7_check_trace(
                f"L8 budget={max_pairs}", result, _l7_rosenbrock, False
            )
        else:
            check(
                f"L8 no fabricated endpoint, budget={max_pairs}",
                result.x_accepted is None and result.J_accepted is None,
                "",
            )
        if max_pairs in (1, 2):
            check(
                f"L8 interrupted first line search, budget={max_pairs}",
                result.status == "budget" and not result.accepted,
                "",
            )

    # Stopping at an already stationary initial point creates no callback.
    target = np.linspace(-0.5, 0.5, 6)
    stationary = opt.lbfgsb(
        _l7_quadratic, target, bounds, 10, maximize=False
    )
    check(
        "L8 stationary initial point has no accepted iteration",
        stationary.status == "converged"
        and stationary.pairs == 1
        and stationary.accepted == []
        and stationary.x_accepted is None
        and stationary.J_accepted is None,
        "",
    )

    # Preserve the original no-evaluation failure for a zero pair budget.
    calls = []

    def counted_zero(x):
        calls.append(x.copy())
        return _l7_quadratic(x)

    raised = False
    try:
        opt.lbfgsb(counted_zero, target, bounds, 0, maximize=False)
    except RuntimeError as exc:
        raised = str(exc) == "the loop made no evaluation"
    check("L8 zero budget unchanged", raised and not calls, "")


def run_accepted_iterate_checks():
    print("== L7/L8 accepted iterates and compatibility")
    try:
        import scipy  # noqa: F401
    except ImportError:
        check(
            "L7/L8 SciPy available",
            False,
            "SciPy is not installed: accepted-iterate checks cannot run",
        )
        return
    test_l7_accepted_iterates()
    test_l8_legacy_sequence_and_budget()


run_accepted_iterate_checks()

print(f"m1c loop checks: {fails} failures")
sys.exit(1 if fails else 0)
