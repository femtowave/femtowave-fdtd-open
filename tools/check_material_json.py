#!/usr/bin/env python3
"""Validate a material JSON file before it is ever fed to the solver.

Five checks, all on the host, no GPU:

  1. CONVENTION   Im(eps) > 0 across the band. This project stores accumulators as
                  e^{+i w t} phasors, so a passive material has POSITIVE Im(eps).
                  A file written under the opposite convention will look physical
                  and give quietly wrong absorption -- hence check 1 comes first.
  2. PASSIVITY    Re(a) <= 0 for every pole (causal, decaying).
  3. CFL          S <= sqrt(eps_inf / 3) in 3-D for the centered-Q scheme, and the
                  solver already FATALs on this. eps_inf < 1 (which happens in
                  pole-residue fits -- eps_inf there is a FIT PARAMETER, not the
                  physical high-frequency limit) makes the limit STRICTER THAN VACUUM.
  4. ANCHORS      Reproduce numbers recorded elsewhere in the project, so that this
                  checker is shown to work before it is trusted to judge anything.
  5. SPECTRUM     Im(eps) >= 0 from 0.1 to 20 um, not only in the band: a fit can be
                  non-passive (an amplifier) outside the band it was fitted to. Reported
                  as a WARNING (the band-limited check 1 is what fails); --strict makes it fail.

"""
import argparse
import sys, json, math, cmath

C0 = 299792458.0

def eps_of(model, lam_nm):
    """eps(lambda) IN THIS PROJECT'S CONVENTION (Im eps > 0 for a passive material).

    The stored pole-residue pairs are evaluated as

        E(w) = eps_inf + sum_i [ c_i/(jw - a_i) + conj(c_i)/(jw - conj(a_i)) ]

    which, for a passive file, has Im E < 0 (the e^{-iwt} form). This project stores its DFT accumulators as
    e^{+iwt} phasors, so the returned value is conj(E), with Im eps > 0.

    The conjugate is taken for BOTH values of "convention" ("tidy3d", "project"). The field only says whether the
    file stores a_i, c_i or their conjugates, and conjugating a_i and c_i swaps the two terms of each conjugate pair:
    E is the same either way. Before issue #84 this function conjugated only for "tidy3d" and so returned the
    complex conjugate (an amplifying material) for every "project" file. tools/mie.py eps_from_json,
    tools/tmm_gate.py, python/femtowave/dispersion.py and the solver's pole reader all use the form above;
    .github/ci/tool_checks.sh compares this function with tools/mie.py on every file in materials/, and the
    old form must fail that comparison on every "project" file.
    """
    w = 2.0 * math.pi * C0 / (lam_nm * 1e-9)
    if model.get("model") == "drude":
        wp = model["omega_p_rad_s"]; g = model["gamma_rad_s"]
        return model["eps_inf"] - wp * wp / (w * w + 1j * g * w)
    e = complex(model["eps_inf"], 0.0)
    for p in model["poles"]:
        a = complex(p["a"][0], p["a"][1]); c = complex(p["c"][0], p["c"][1])
        e += c / (1j * w - a) + c.conjugate() / (1j * w - a.conjugate())
    conv = model.get("convention", "tidy3d")
    if conv not in ("tidy3d", "project"):
        raise SystemExit(f'unknown "convention": {conv!r} (expected "tidy3d" or "project")')
    return e.conjugate()              # both conventions: the pair sum is the same (docstring)

def lam_re_eps(model, target, lo=200.0, hi=1200.0):
    """Shortest lambda in [lo,hi] where Re(eps) crosses `target`, by bisection on a scan."""
    prev_l, prev_v = None, None
    l = lo
    while l <= hi:
        v = eps_of(model, l).real - target
        if prev_v is not None and prev_v * v < 0:
            a, b = prev_l, l
            for _ in range(80):
                mid = 0.5 * (a + b)
                if (eps_of(model, a).real - target) * (eps_of(model, mid).real - target) <= 0: b = mid
                else: a = mid
            return 0.5 * (a + b)
        prev_l, prev_v = l, v
        l += 0.05
    return None

def nonpassive_range(m, lo_nm=100.0, hi_nm=20000.0, n=20000):
    """(first, last, min Im eps, lambda at min) of the wavelengths in [lo, hi] (log grid) where Im(eps) < 0,
    or None when the fit is passive over the whole range."""
    bad = []; worst = (float("inf"), None)
    for k in range(n + 1):
        lam = lo_nm * (hi_nm / lo_nm) ** (k / n); v = eps_of(m, lam).imag
        if v < worst[0]: worst = (v, lam)
        if v < 0.0: bad.append(lam)
    return (min(bad), max(bad), worst[0], worst[1]) if bad else None

def check(path, band, courant, strict=False):
    with open(path, encoding="utf-8") as handle:
        m = json.load(handle)
    name = m.get("name", path)
    print(f"\n=== {name}  ({path}) ===")
    ok = True

    # 1 convention
    lo, hi = band
    worst_l, worst_v = None, float("inf")
    l = lo
    while l <= hi:
        v = eps_of(m, l).imag
        if v < worst_v: worst_v, worst_l = v, l
        l += 0.5
    c1 = worst_v > 0.0
    ok &= c1
    print(f"  [1] convention  min Im(eps) over {lo:.0f}-{hi:.0f} nm = {worst_v:+.6e} at {worst_l:.1f} nm"
          f"   {'OK (> 0, passive in this project convention)' if c1 else '**FAIL** (<= 0: wrong sign convention or active medium)'}")

    # 2 passivity of poles
    if m.get("model") != "drude":
        bad = [i for i, p in enumerate(m["poles"]) if p["a"][0] > 0.0]
        c2 = not bad
        ok &= c2
        print(f"  [2] passivity   Re(a) <= 0 for all {len(m['poles'])} poles"
              f"   {'OK' if c2 else '**FAIL** at pole index ' + str(bad)}")
    else:
        c2 = m["gamma_rad_s"] >= 0.0
        ok &= c2
        print(f"  [3] passivity   gamma = {m['gamma_rad_s']:.4e} >= 0   {'OK' if c2 else '**FAIL**'}")

    # 3 CFL
    einf = m["eps_inf"]
    smax = math.sqrt(einf / 3.0)
    c3 = courant <= 0.98 * smax
    ok &= c3
    print(f"  [3] CFL         eps_inf = {einf:.10g}  ->  Smax = sqrt(eps_inf/3) = {smax:.7f}"
          f"   0.98*Smax = {0.98*smax:.7f}")
    print(f"                  requested Courant = {courant:.4f}   "
          f"{'OK' if c3 else '**FAIL** -- lower the Courant number; the solver will FATAL on this'}")

    # 4 anchor
    lr = lam_re_eps(m, -2.0)
    print(f"  [4] anchor      lambda at Re(eps) = -2 : "
          f"{('%.2f nm' % lr) if lr else 'no crossing in 200-1200 nm'}")
    for lam in (400.0, 500.0, 600.0):
        e = eps_of(m, lam); n = cmath.sqrt(e)
        print(f"                  lambda={lam:.0f} nm  eps = {e.real:+.5f} {e.imag:+.5f}j"
              f"   n = {n.real:.4f}  k = {n.imag:.4f}")
    # 5 spectrum-wide passivity
    npr = nonpassive_range(m)
    if npr is None:
        print("  [5] spectrum    Im(eps) >= 0 from 0.1 to 20 um   OK")
    else:
        print(f"  [5] spectrum    **WARNING** non-passive (Im eps < 0, the fit amplifies) from {npr[0]:.1f} to {npr[1]:.1f} nm;"
              f" minimum Im(eps) {npr[2]:+.4f} at {npr[3]:.1f} nm -- outside the band a long or broadband run can gain energy")
        if strict: ok = False
    print(f"  ==> {'PASS' if ok else '**FAIL**'}")
    return ok

# --- registered anchors: numbers recorded elsewhere in the project ---------------
# R15: a checker must first reproduce an answer that is already known, from an
# independent record. These come from doc 46 section 3 / section 10.
ANCHORS = {
    "Ag_JC1972_5P": {"lam_re_eps_-2": 353.36},
    "Ag_SCP_M3":    {"lam_re_eps_-2": 354.24, "n@400": 0.0506, "k@400": 2.1010, "nonpassive_from": 1126.1},
    "Au_RP_M3":     {"lam_re_eps_-2": 464.74, "n@400": 1.5031, "k@400": 1.9569},
    "Ag_Drude_1P":  {"lam_re_eps_-2": 396.78},
}

def selftest(d):
    import glob, os
    print("=== self-test: reproduce numbers recorded in doc 46 (R15: known answer first) ===")
    allok = True
    for path in sorted(glob.glob(os.path.join(d, "*.json"))):
        m = json.load(open(path)); name = m.get("name")
        exp = ANCHORS.get(name)
        if not exp:
            print(f"  {name:16s} no registered anchor -- SKIPPED (not counted as a pass)"); continue
        lr = lam_re_eps(m, -2.0)
        tol = 0.05
        good = lr is not None and abs(lr - exp["lam_re_eps_-2"]) <= tol
        allok &= good
        print(f"  {name:16s} lambda(Re eps=-2): got {lr:.2f} nm, recorded {exp['lam_re_eps_-2']:.2f} nm"
              f"  (tol {tol} nm)  {'OK' if good else '**MISMATCH**'}")
        if "n@400" in exp:
            e = eps_of(m, 400.0); nn = cmath.sqrt(e)
            gn = abs(nn.real - exp["n@400"]) <= 5e-3 and abs(nn.imag - exp["k@400"]) <= 5e-3
            allok &= gn
            print(f"  {'':16s} n,k @400nm:        got {nn.real:.4f},{nn.imag:.4f}, "
                  f"recorded {exp['n@400']:.4f},{exp['k@400']:.4f}  {'OK' if gn else '**MISMATCH**'}")
        # check 5 must find the recorded non-passive band of Ag_SCP_M3 (a reverse test for the scan) and nothing
        # in the other registered fits (recorded 2026-09-30, doc 105 section 6; tolerance 2 nm)
        npr = nonpassive_range(m)
        if "nonpassive_from" in exp:
            g5 = npr is not None and abs(npr[0] - exp["nonpassive_from"]) <= 2.0
            print(f"  {'':16s} [5] non-passive from: got {('%.1f nm' % npr[0]) if npr else 'none'}, recorded "
                  f"{exp['nonpassive_from']:.1f} nm  {'OK' if g5 else '**MISMATCH**'}")
        else:
            g5 = npr is None or m.get("model") == "drude"
            print(f"  {'':16s} [5] passive 0.1-20 um: {'yes' if npr is None else 'NO'}  {'OK' if g5 else '**MISMATCH**'}")
        allok &= g5
    print(f"\n  self-test {'PASSED' if allok else '**FAILED** -- do not trust this checker until it does'}")
    return allok

def main():
    parser = argparse.ArgumentParser(description="Check dispersion, passivity and stability of material JSON files.")
    parser.add_argument("files", nargs="*", metavar="FILE", help="material JSON files to validate")
    parser.add_argument("--band", nargs=2, metavar=("MIN_NM", "MAX_NM"), type=float, default=(300.0, 900.0),
                        help="wavelength interval in nm (default: 300 900)")
    parser.add_argument("--courant", type=float, default=0.5, help="Courant number (default: 0.5)")
    parser.add_argument("--strict", action="store_true", help="fail on non-passivity outside the selected band")
    parser.add_argument("--selftest", nargs="?", const="materials", metavar="DIRECTORY",
                        help="check the registered anchors (default directory: materials)")
    args = parser.parse_intermixed_args()
    if args.selftest is not None:
        if args.files:
            parser.error("--selftest takes a material directory instead of material files")
        return 0 if selftest(args.selftest) else 1
    if not args.files:
        parser.error("provide at least one material JSON file")
    lo, hi = args.band
    if not (0 < lo <= hi and math.isfinite(hi)):
        parser.error("--band needs finite, positive wavelengths in ascending order")
    ok = True
    input_error = False
    for path in args.files:
        try:
            ok &= check(path, args.band, args.courant, args.strict)
        except (OSError, ValueError) as exc:
            detail = exc.strerror if isinstance(exc, OSError) else str(exc)
            print(f"{parser.prog}: {path}: {detail}", file=sys.stderr)
            input_error = True
    return 2 if input_error else int(not ok)


if __name__ == "__main__":
    sys.exit(main())
