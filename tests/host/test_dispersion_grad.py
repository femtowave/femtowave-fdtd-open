#!/usr/bin/env python3
"""Rung 1 of the inverse-design verification ladder: closed-form d eps / d p against complex-step.

For every material file in materials/ and frequencies from 0.1 to 20 um:
  A. eps() of python/femtowave/dispersion.py equals eps_from_json() of tools/mie.py, relative 1e-12. mie.py is the
     form behind the solver's TMM gate (tools/tmm_gate.py, job 407) and agrees with the solver's pole reader.
     (Not tools/check_material_json.py eps_of(): for "project"-convention files it returns conj(eps), #69 review.)
  B. eps_grad() equals the complex-step derivative of a third implementation written here in real arithmetic only
     (no conj, no abs, so the complex step is exact): relative 1e-10 of the largest entry of each row.
  C. Teeth: the same comparison with a broken gradient must fail. A sign error, a missing conjugate pair, a dropped
     factor 2 and an all-zero gradient each have to be caught, or the test exits 1.
  D. Passivity: Im eps >= 0 from 0.1 to 20 um for every file except those listed in KNOWN_ACTIVE (which must show
     Im eps < 0 somewhere, so the list cannot go stale). Tooth: the old form (no conjugate for "project" files) must
     fail D on every "project" pole-residue file.
Exit 0 only if A, B, C and D all hold.
"""
import glob, json, math, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "python")); sys.path.insert(0, os.path.join(ROOT, "tools"))
from femtowave import dispersion as D          # noqa: E402
import mie                                     # noqa: E402

C0 = 299792458.0
LAM_NM = np.geomspace(100.0, 20000.0, 61)
LAM_PASSIVE_NM = np.geomspace(100.0, 20000.0, 2001)
KNOWN_ACTIVE = {"Ag_SCP_M3.json": "non-passive from 1126 nm (docs/materials.md, CHANGELOG #62 item 2)"}
OMEGA = 2 * np.pi * C0 / (LAM_NM * 1e-9)


def eps_real_arith(model, x, w):
    """(Re eps, Im eps) in the project convention from real parameters x, using + - * / only."""
    kind = model["model"]
    if kind == "drude":
        ei, wp, g = x
        return ei - wp * wp / (w * w + g * g), wp * wp * g / (w * (w * w + g * g))
    re, im = x[0] + 0 * w, 0 * w
    for k in range(len(model["poles"])):
        ar, ai, cr, ci = x[1 + 4 * k: 5 + 4 * k]
        d1 = ar * ar + (w - ai) * (w - ai); d2 = ar * ar + (w + ai) * (w + ai)
        re = re + (-cr * ar + ci * (w - ai)) / d1 + (-cr * ar - ci * (w + ai)) / d2
        im = im + (-cr * (w - ai) - ci * ar) / d1 + (-cr * (w + ai) + ci * ar) / d2
    return re, -im                                  # eps = conj(E) for both conventions


def complex_step_grad(model, w):
    x0 = D.params(model)
    rows = []
    for j in range(len(x0)):
        h = 1e-30 * max(abs(x0[j]), 1.0)
        x = x0.astype(complex); x[j] += 1j * h
        re, im = eps_real_arith(model, x, w)
        rows.append(np.imag(re) / h + 1j * (np.imag(im) / h))
    return np.array(rows)


def max_rel_row_err(g, ref):
    err = 0.0
    for a, b in zip(g, ref):
        s = np.max(np.abs(b))
        if s == 0.0:
            if np.max(np.abs(a)) != 0.0: return math.inf
            continue
        err = max(err, np.max(np.abs(a - b)) / s)
    return err


def main():
    files = sorted(glob.glob(os.path.join(ROOT, "materials", "*.json")))
    nfail = 0; nmodel = 0; checked = []
    for f in files:
        m = json.load(open(f)); name = os.path.basename(f)
        if m.get("model") not in ("drude", "pole_residue"):
            print("  FAIL %s: unknown model %r" % (name, m.get("model"))); nfail += 1; continue
        nmodel += 1
        e = D.eps(m, OMEGA)
        e_ref = mie.eps_from_json(f, OMEGA)
        ea = np.max(np.abs(e - e_ref) / np.abs(e_ref))
        re, im = eps_real_arith(m, D.params(m), OMEGA)
        eb = np.max(np.abs(e - (re + 1j * im)) / np.abs(e_ref))
        g = D.eps_grad(m, OMEGA); ref = complex_step_grad(m, OMEGA)
        gb = max_rel_row_err(g, ref)
        rt = D.with_params(m, D.params(m)); rtok = np.array_equal(D.params(rt), D.params(m))
        ok = ea <= 1e-12 and eb <= 1e-12 and gb <= 1e-10 and rtok and g.shape == (len(D.param_names(m)), len(OMEGA))
        nfail += 0 if ok else 1
        print("  %s %-22s %-12s %2d params  A eps vs mie.py %.1e  eps vs real-arith %.1e  B grad vs complex-step %.1e%s"
              % ("ok  " if ok else "FAIL", name, m["model"], len(D.param_names(m)), ea, eb, gb,
                 "" if rtok else "  params round trip FAILED"))
        checked.append(m)

    # C. teeth: a broken gradient must fail the same comparison
    print("  teeth (each must FAIL the comparison):")
    def flip_ai(m, w):   # sign error in the largest pole-parameter row (a row that is identically zero cannot bite)
        g = D.eps_grad(m, w); j = 1 + int(np.argmax(np.max(np.abs(g[1:]), axis=1))); g[j] *= -1; return g
    def no_pair(m, w):
        if m["model"] != "pole_residue": return D.eps_grad(m, w) * 0.5
        g = D.eps_grad(m, w)
        for k, p in enumerate(m["poles"]):
            a = complex(*p["a"]); c = complex(*p["c"]); u = 1.0 / (1j * w - a)
            g[3 + 4 * k] = D._conj_pr(m, u)              # d/dc.re without the conjugate partner
        return g
    def half_wp(m, w):
        g = D.eps_grad(m, w)
        if m["model"] == "drude": g[1] *= 0.5
        else: g[1::4] *= 0.5                            # d/da.re halved
        return g
    def zeros(m, w): return np.zeros_like(D.eps_grad(m, w))
    teeth = [("sign error, largest row", flip_ai), ("conjugate pair dropped", no_pair),
             ("factor 2 / half derivative", half_wp), ("all-zero gradient", zeros)]
    for tname, fn in teeth:
        caught = sum(1 for m in checked if max_rel_row_err(fn(m, OMEGA), complex_step_grad(m, OMEGA)) > 1e-10)
        bites = caught == len(checked)
        nfail += 0 if bites else 1
        print("    %s %-32s caught in %d / %d models" % ("ok  " if bites else "FAIL", tname, caught, len(checked)))

    # D. passivity, with the files that are known to be active listed by name
    print("  passivity, Im eps >= 0 from 0.1 to 20 um:")
    wp_ = 2 * np.pi * C0 / (LAM_PASSIVE_NM * 1e-9)
    for f in files:
        m = json.load(open(f)); name = os.path.basename(f)
        if m.get("model") not in ("drude", "pole_residue"): continue
        e = D.eps(m, wp_); bad = e.imag < -1e-12 * np.abs(e)
        if name in KNOWN_ACTIVE:
            ok = bool(bad.any()); what = "known active (%s): %s" % (KNOWN_ACTIVE[name], "Im eps < 0 seen" if ok else "NOT seen, list is stale")
        else:
            ok = not bad.any(); what = "min Im eps %.2e" % e.imag.min() if ok else "Im eps < 0 at %.0f nm" % LAM_PASSIVE_NM[np.argmax(bad)]
        nfail += 0 if ok else 1
        print("    %s %-22s %s" % ("ok  " if ok else "FAIL", name, what))
    old = [m for m in checked if m["model"] == "pole_residue" and m.get("convention") == "project"]
    caught = sum(1 for m in old if (np.conj(D.eps(m, wp_)).imag < -1e-12 * np.abs(D.eps(m, wp_))).any())
    bites = len(old) > 0 and caught == len(old)
    nfail += 0 if bites else 1
    print("    %s tooth: the old form (no conjugate for project files) fails in %d / %d project pole-residue files"
          % ("ok  " if bites else "FAIL", caught, len(old)))

    if nmodel == 0:
        print("  FAIL no material files found"); nfail += 1
    print("%d models, %d failures -> %s" % (nmodel, nfail, "dispersion gradient checks passed" if nfail == 0 else "FAILED"))
    return 0 if nfail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
