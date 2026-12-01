#!/usr/bin/env python3
"""Issue #84: tools/check_material_json.py eps_of against tools/mie.py eps_from_json for every material file.

A: every file in materials/, 2001 wavelengths 0.1-20 um, max |eps_of - mie| / |mie| <= 1e-12.
B (tooth): the pre-#84 form (conjugate for "tidy3d" only) must fail A on every "project" pole-residue file,
   and there must be at least one such file, so the tooth cannot pass vacuously.
Exit 0 only if A passes and the tooth bites.
"""
import glob, json, math, os, sys
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import check_material_json as cmj   # noqa: E402
import mie                          # noqa: E402

C0 = 299792458.0
LAM = np.linspace(100.0, 20000.0, 2001)
W = 2 * math.pi * C0 / (LAM * 1e-9)


def old_eps_of(model, lam_nm):
    e = cmj.eps_of(model, lam_nm)
    if model.get("model") == "pole_residue" and model.get("convention", "tidy3d") == "project":
        return e.conjugate()   # the pre-#84 result for project files: no conjugate
    return e


def rel(fn, model, path):
    ref = mie.eps_from_json(path, W)
    got = np.array([fn(model, l) for l in LAM])
    return float(np.max(np.abs(got - ref) / np.abs(ref)))


bad = 0
project = 0
bites = 0
for path in sorted(glob.glob(os.path.join(ROOT, "materials", "*.json"))):
    m = json.load(open(path))
    if m.get("model") not in ("drude", "pole_residue"):
        continue
    r = rel(cmj.eps_of, m, path)
    ok = r <= 1e-12
    bad += not ok
    line = f"  {'ok ' if ok else 'BAD'} {os.path.basename(path):24s} {m.get('model'):12s} {m.get('convention', '-'):8s} max rel {r:.2e}"
    if m.get("model") == "pole_residue" and m.get("convention") == "project":
        project += 1
        ro = rel(old_eps_of, m, path)
        bites += ro > 1e-12
        line += f"   tooth (old form) {ro:.2e} {'fails as it must' if ro > 1e-12 else 'DOES NOT FAIL'}"
    print(line)
print(f"A: {bad} file(s) above 1e-12; tooth: {bites}/{project} project files fail with the old form")
sys.exit(0 if bad == 0 and project > 0 and bites == project else 1)
