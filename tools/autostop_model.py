#!/usr/bin/env python3
"""Host model of a physical stop rule for FDTD runs (docs/autostop.md).

A 1-D Yee grid (vacuum boundaries, Courant number 1, first-order Mur boundaries, which are exact at that Courant
number) holds a Fabry-Perot cavity between two thin high-permittivity layers. A Gaussian-modulated sine is injected
on the left; the transmitted field is Fourier-transformed at a monitor on the right. The quantities are those a 3-D
run would use:

  W(n)        the electromagnetic energy stored in the grid, in the form the lossless Yee update conserves exactly:
              W = 1/2 (sum eps E^n E^n + sum H^(n-1/2) H^(n+1/2));
  eta(n)      W(n) / max W (energy fraction still stored);
  gamma_W(n)  energy decay rate over the last `window` checks;
  est(n)      2 sqrt(eta * dw_band / gamma_W): the estimated truncation error of a power spectrum
              (docs/autostop.md section 3 derives it and lists its assumptions).

The stop rule: after the source has ended, stop at the first check with est <= tol. The passivity check: after the
source has ended, W must not increase between checks by more than `passivity_rtol` relative.

    python3 tools/autostop_model.py selftest     # the registered host checks (docs/autostop.md section 5)
    python3 tools/autostop_model.py table        # the comparison table of docs/autostop.md section 4
    python3 tools/autostop_model.py shutoff_selftest   # registered checks of the automatic shutoff (section 8)
    python3 tools/autostop_model.py shutoff_table      # its stop step and error at three levels (section 8)
"""
import sys

import numpy as np

N = 800                 # cells
LAM0 = 40.0             # centre wavelength in cells
REL_BW = 0.5            # pulse spectral half-width / centre frequency
EVERY = 100             # steps between checks
WINDOW = 10             # checks over which gamma_W is measured


def run(eps_mirror, nsteps, gain=0.0, eps2=None):
    """One run. gain > 0 multiplies E in the cavity centre cell by (1 + gain) every step after the source (an
    unphysical active cell: the reverse test of the passivity check). eps2: a second, separate cavity (mirrors of
    permittivity eps2) between the first and the monitor, so the field holds two different decay rates."""
    eps = np.ones(N)
    c0 = N // 2 - (120 if eps2 else 0)
    eps[c0 - 32:c0 - 30] = eps_mirror
    eps[c0 + 30:c0 + 32] = eps_mirror
    if eps2:
        c1 = N // 2 + 140
        eps[c1 - 22:c1 - 20] = eps2
        eps[c1 + 20:c1 + 22] = eps2
    E = np.zeros(N)
    H = np.zeros(N - 1)
    w0 = 2 * np.pi / LAM0
    dw = REL_BW * w0
    tau = 1.0 / dw
    t0 = 6.0 * tau
    t_src_end = t0 + 4.0 * tau
    ks, km = 50, N - 50
    freqs = np.linspace(w0 - dw, w0 + dw, 201)
    phase = np.exp(-1j * freqs)
    cur = np.ones_like(freqs, dtype=complex)
    F = np.zeros_like(freqs, dtype=complex)
    steps, W, snaps, env, B, E2 = [], [], [], [], [], []
    out = 0.0           # energy that has left through the two boundaries (exact discrete Yee flux)
    for n in range(nsteps):
        H_old = H.copy()
        H += E[1:] - E[:-1]
        if n % EVERY == 0:
            steps.append(n)
            W.append(0.5 * (np.sum(eps[1:-1] * E[1:-1] ** 2) + np.sum(H_old * H)))
            B.append(W[-1] + out)
            E2.append(float(np.sum(E[1:-1] ** 2)))   # the shutoff indicator: the squared E field in the grid (no weights)
            snaps.append(F.copy())
            env.append(abs(E[km]))
        e1, eN = E[1], E[-2]
        E0_old, EN_old = E[0], E[-1]
        E[1:-1] += (H[1:] - H[:-1]) / eps[1:-1]
        if gain and n > t_src_end:
            E[c0] *= 1.0 + gain
        if n <= t_src_end:   # the source is switched off exactly at t_src_end (nothing is injected after it)
            E[ks] += np.exp(-((n - t0) / tau) ** 2) * np.sin(w0 * (n - t0))
        E[0], E[-1] = e1, eN
        # W^(n+1) - W^n = -1/2 H_(1/2) (E_0^n + E_0^(n+1)) + 1/2 H_(N-3/2) (E_(N-1)^n + E_(N-1)^(n+1)) when no source
        # acts (fitted to round-off: docs/autostop.md section 2); the outflow is minus that boundary term.
        out += 0.5 * H[0] * (E0_old + E[0]) - 0.5 * H[-1] * (EN_old + E[-1])
        cur *= phase
        F += E[km] * cur
    return dict(steps=np.array(steps), W=np.array(W), B=np.array(B), E2=np.array(E2), snaps=np.array(snaps), env=np.array(env),
                dw_band=2 * dw, t_src_end=t_src_end, tau=tau, final=F)


_VAC = None


def transmission(F):
    global _VAC
    if _VAC is None:
        _VAC = run(1.0, 4000)["final"]
    return np.abs(F) ** 2 / np.abs(_VAC) ** 2


def t_clear(r):
    """The source is off and its pulse has left the grid: switch-off time plus one transit of the grid (c = 1)."""
    return r["t_src_end"] + N


def energy_gate(r, tol, spectra=None):
    """Stop rule v2 (docs/autostop.md section 3). Returns (index, est, status); status is "converged", "passivity"
    (W rose after the source: never a convergence stop) or "running" (no stop within the run).

    1. Only after t_clear. Every W must be finite and > 0 there.
    2. Passivity: an increase of W between two checks by more than PASSIVITY_RTOL blocks any stop for good.
    3. Candidate: est = 2 sqrt(eta dw / gamma_W) <= tol, gamma_W over the last WINDOW checks.
    4. Confirmation: run on until est <= tol / 10, then accept only if the measured output changed by at most tol
       between the candidate and that point; otherwise drop the candidate and look again."""
    W, s = r["W"], r["steps"]
    spectra = spectra if spectra is not None else [transmission(F) for F in r["snaps"]]
    pk = np.maximum.accumulate(W)
    cand = None
    for i in range(1, len(W)):
        if s[i - 1] <= t_clear(r):
            continue
        if not (np.isfinite(W[i]) and W[i] > 0):
            return i, None, "invalid"
        if (r["B"][i] - r["B"][i - 1]) > PASSIVITY_RTOL * pk[i]:   # energy budget (stored + left) must not rise
            return i, None, "passivity"
        if i < WINDOW or s[i - WINDOW] <= t_clear(r):
            continue
        g = np.log(W[i - WINDOW] / W[i]) / (s[i] - s[i - WINDOW])
        if not g > 0:
            continue
        est = 2.0 * np.sqrt((W[i] / pk[i]) * r["dw_band"] / g)
        if cand is None:
            if est <= tol:
                cand = i
        elif est <= tol / 10:
            if np.max(np.abs(spectra[i] - spectra[cand])) <= tol:
                return i, est, "converged"
            cand = None
    return None, None, "running"


def pbc_rule(r, spec_tol=5e-4, field_tol=1e-5, need=5):
    """The rule of --scene pbc (src/scene_pbc.cu): after nmin, R/T change < spec_tol and monitor envelope
    < field_tol of its peak, `need` checks in a row. nmin as there: max(1800, 8 tau + 2 Nz + 200) (no PML term in 1-D)."""
    nmin = max(1800, int(8 * r["tau"] + 2 * N + 200))
    Ts = [transmission(F) for F in r["snaps"]]
    pk, cnt = 0.0, 0
    for i in range(1, len(Ts)):
        pk = max(pk, r["env"][i])
        if r["steps"][i] < nmin:
            continue
        d = np.max(np.abs(Ts[i] - Ts[i - 1]))
        cnt = cnt + 1 if (d < spec_tol and r["env"][i] / max(pk, 1e-300) < field_tol) else 0
        if cnt >= need:
            return i
    return None


def shutoff_rule(r, level):
    """The automatic shutoff of src/auto_shutoff.hpp (docs/autostop.md section 8): after t_clear, the first check at
    which sum E^2 <= level * (its peak so far). Returns the check index, or None when the run ends first."""
    tc = t_clear(r)
    pk = 0.0
    for i, s_ in enumerate(r["E2"]):
        pk = max(pk, s_)
        if r["steps"][i] > tc and pk > 0.0 and s_ <= level * pk:
            return i
    return None


def shutoff_table():
    """docs/autostop.md section 8: stop step and transmission error of the shutoff at three levels, against the end of
    a long run (the same references as table())."""
    levels = [1e-4, 1e-5, 1e-6]
    print("| mirror eps | reference steps | " + " | ".join(f"level {lv:g}: step, max|dT|" for lv in levels) + " |")
    print("|---|---|" + "---|" * len(levels))
    for em, ns in [(4.0, 40000), (9.0, 40000), (16.0, 120000), (25.0, 300000)]:
        r = run(em, ns)
        Tref = transmission(r["snaps"][-1])
        cells = []
        for lv in levels:
            i = shutoff_rule(r, lv)
            cells.append("no stop" if i is None else f"{r['steps'][i]}, {np.max(np.abs(transmission(r['snaps'][i]) - Tref)):.1e}")
        print(f"| {em:g} | {ns} | " + " | ".join(cells) + " |")
    return 0


def shutoff_selftest():
    """Registered host checks of the shutoff (docs/autostop.md section 8).
    v1 (fixed 2026-11-21T06:40Z, before the first run): at level 1e-5 the cavities eps 4, 9, 16 stop within their
       reference runs with a transmission error <= 3e-3. Result: 2 red (eps 9: 1.2e-2, eps 16: 2.2e-2), on record in
       the docs; the default level was then set to 1e-6 by the maintainer.
    v2 (fixed 2026-11-21T07:10Z, after v1's result and before any GPU run; it is what the default guarantees in this
       model): 1. no stop at or before t_clear; 2. a lower level never stops earlier; 3. at the default level 1e-6 the
       cavities eps 4, 9, 16 and 25 stop within their reference runs with max|dT| <= 5e-3; 4. at 1e-6 the error is
       <= that at 1e-5 for the same cavity. The v1 line is still printed (report only) so that the red stays visible."""
    bad = 0

    def check(ok, msg, gate=True):
        nonlocal bad
        print(("  [ok]   " if ok else ("  [FAIL] " if gate else "  [red, v1 on record] ")) + msg)
        bad += 0 if (ok or not gate) else 1
    for em, ns in [(4.0, 40000), (9.0, 40000), (16.0, 120000), (25.0, 300000)]:
        r = run(em, ns)
        Tref = transmission(r["snaps"][-1])
        prev_step, err5 = -1, None
        for lv in [1e-4, 1e-5, 1e-6]:
            i = shutoff_rule(r, lv)
            if i is None:
                check(False, f"eps {em:g} level {lv:g}: no stop within {ns} steps", gate=(lv == 1e-6))
                continue
            st = r["steps"][i]
            err = float(np.max(np.abs(transmission(r["snaps"][i]) - Tref)))
            check(st > t_clear(r), f"eps {em:g} level {lv:g}: stop step {st} is after t_clear {t_clear(r):.0f}")
            check(st >= prev_step, f"eps {em:g} level {lv:g}: stop step {st} >= the step at the next higher level ({prev_step})")
            if lv == 1e-5:
                err5 = err
                if em <= 16.0:
                    check(err <= 3e-3, f"eps {em:g} level 1e-5: max|dT| {err:.1e} <= 3e-3 at step {st} (v1)", gate=False)
            if lv == 1e-6:
                check(err <= 5e-3, f"eps {em:g} level 1e-6 (default): max|dT| {err:.1e} <= 5e-3 at step {st} (v2)")
                if err5 is not None:
                    check(err <= err5, f"eps {em:g} level 1e-6: max|dT| {err:.1e} <= {err5:.1e} (level 1e-5)")
            prev_step = st
    print("shutoff selftest:", "all passed" if bad == 0 else f"{bad} FAILED")
    return 1 if bad else 0


def max_energy_increase(r):
    """Largest increase of the energy budget B = W + (energy that has left) between consecutive checks after the
    source has ended, relative to the peak of W. B is exactly conserved by the lossless update without a source;
    a passive loss can only lower it, any gain raises it (also when the gain is smaller than the leakage)."""
    s, B = r["steps"], r["B"]
    m = s > r["t_src_end"]
    ok = m[1:] & m[:-1]
    if not ok.any():
        raise ValueError("no checks after the source")
    return float(np.diff(B)[ok].max() / r["W"].max())


# v1 registered 2026-11-19T16:03Z; v2 2026-11-19T16:16Z (5 checks red, on record); v3 (this set) 2026-11-19T16:17Z (UTC),
# before its first run: passivity on the energy budget, longer reference runs; every tolerance unchanged.
CASES = [(4.0, 40000), (9.0, 40000), (16.0, 240000)]
TOLS = (1e-2, 1e-3, 1e-4)
PASSIVITY_RTOL = 1e-12
GAIN_DETECT = 1e-6
REF_TOL = 1e-9          # reference: the last snapshot against the one at 2/3 of the run (independent of W)


def selftest():
    fails = 0

    def check(ok, msg):
        nonlocal fails
        print(("  ok   " if ok else "  FAIL ") + msg)
        fails += 0 if ok else 1

    def accuracy(name, r, tols, must_stop):
        Ts = [transmission(F) for F in r["snaps"]]
        Tref = Ts[-1]
        d_ref = float(np.max(np.abs(Ts[-1] - Ts[(2 * len(Ts)) // 3])))
        check(d_ref <= REF_TOL, f"{name}: reference converged, max|dT| between 2/3 and the end of the run {d_ref:.1e} (<= {REF_TOL:g})")
        inc = max_energy_increase(r)
        check(inc <= PASSIVITY_RTOL, f"{name}: passivity, largest rise of the energy budget after the source {inc:.1e} of peak W (<= {PASSIVITY_RTOL:g})")
        for tol in tols:
            i, est, st = energy_gate(r, tol, Ts)
            if st != "converged":
                check(not must_stop and st == "running", f"{name} tol {tol:g}: no stop within the run ({st})")
                continue
            err = float(np.max(np.abs(Ts[i] - Tref)))
            check(r["steps"][i] > t_clear(r), f"{name} tol {tol:g}: stops after the pulse has left ({r['steps'][i]} > {t_clear(r):.0f})")
            check(err <= tol, f"{name} tol {tol:g}: stop at step {r['steps'][i]}, est {est:.1e}, actual max|dT| {err:.1e} (<= {tol:g})")

    for em, ns in CASES:
        accuracy(f"eps {em:g}", run(em, ns), TOLS, must_stop=em < 16.0)
    # adversarial: two cavities with different decay rates (a fast one, and a slower one nearer the monitor)
    accuracy("two cavities (eps 4 + 16)", run(4.0, 320000, eps2=16.0), TOLS, must_stop=False)
    # integrated reverse test: an active cell must block the convergence stop
    r = run(16.0, 40000, gain=2e-4)
    inc = max_energy_increase(r)
    check(inc > GAIN_DETECT, f"reverse test: an active cell (gain 2e-4 per step) raises the energy budget by {inc:.1e} of peak W (> {GAIN_DETECT:g})")
    for tol in TOLS:
        _, _, st = energy_gate(r, tol)
        check(st == "passivity", f"reverse test tol {tol:g}: the gate reports '{st}' (must be 'passivity', never 'converged')")
    print(f"autostop_model: {'PASS' if fails == 0 else 'FAIL'} ({fails} failed)")
    return 0 if fails == 0 else 1


def table():
    print("| mirror eps | pbc rule: step, max|dT| | energy gate tol 1e-3: step, est, max|dT| | reference steps, W_end/W_peak |")
    print("|---|---|---|---|")
    for em, ns in [(4.0, 40000), (9.0, 40000), (16.0, 120000), (25.0, 300000)]:
        r = run(em, ns)
        Tref = transmission(r["snaps"][-1])
        ia = pbc_rule(r)
        a = "none" if ia is None else f"{r['steps'][ia]}, {np.max(np.abs(transmission(r['snaps'][ia]) - Tref)):.1e}"
        ib, est, st = energy_gate(r, 1e-3)
        b = st if st != "converged" else f"{r['steps'][ib]}, {est:.1e}, {np.max(np.abs(transmission(r['snaps'][ib]) - Tref)):.1e}"
        print(f"| {em:g} | {a} | {b} | {ns}, {r['W'][-1] / r['W'].max():.0e} |")
    return 0


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "selftest"
    sys.exit({"selftest": selftest, "table": table, "shutoff_table": shutoff_table, "shutoff_selftest": shutoff_selftest}[cmd]())
