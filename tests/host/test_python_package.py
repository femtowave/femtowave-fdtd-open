#!/usr/bin/env python3
"""Host test of the Python package (python/femtowave). No GPU: the solver is replaced by a fake executable that checks
the command line and environment it receives and writes a spectra file. Run by .github/ci/python_checks.sh; exit 0
when every check passes, 1 otherwise.
  1. Structure: the example files of examples/07_structure_file rebuilt in Python give the same JSON content; save()
     rewrites relative material paths; load() round-trips; reach; every refusal.
  2. The C++ reader (load tool built by the CI script, argv[1]) reads the Python-written files with the same reach.
  3. OpenSpace: the command line and environment for a structure, a structure file and a built-in scene code; the
     result arrays and sigma = Q pi r^2; a refusal of the solver becomes FemtowaveError with the FATAL text.
"""
import json
import math
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "python"))
import femtowave as fw  # noqa: E402

LOADER = sys.argv[1] if len(sys.argv) > 1 else None
EX = os.path.join(ROOT, "examples", "07_structure_file", "structures")
AG = os.path.join(ROOT, "materials", "Ag_SCP_M3.json")
fails = 0
passes = 0


def check(cond, msg):
    global fails, passes
    if cond:
        passes += 1
    else:
        fails += 1
        print(f"  FAIL {msg}")


def raises(fn, text, msg):
    try:
        fn()
    except (fw.StructureError, fw.FemtowaveError) as e:
        check(text in str(e), f"{msg} (message: {e})")
        return
    check(False, f"{msg} (not refused)")


def drude_builtin(s):
    return s.material_drude("metal", 9.04603, 1.5779137936666154e16, 5.0e13)


def build(name):
    s = fw.Structure()
    if name == "s1_drude_sphere":
        s.sphere("sphere", drude_builtin(s), (0, 0, 0), 40.0)
    elif name == "s2_core_shell":
        m = drude_builtin(s); g = s.material_eps("glass", 2.25)
        s.sphere("shell", m, (0, 0, 0), 40.0); s.sphere("core", g, (0, 0, 0), 25.0)
    elif name == "s3_dielectric_sphere":
        s.sphere("sphere", s.material_eps("glass", 2.25), (0, 0, 0), 40.0)
    elif name == "s4_vacuum":
        pass
    elif name == "ag_dimer":
        s.sphere("particle", s.material_file("silver", AG), (-22, 0, 0), 20, repeat=(2, (44, 0, 0)))
    elif name == "ag_nanorod":
        s.cylinder("rod", s.material_file("silver", AG), (0, 0, 0), 10, 60, "x")
    elif name == "glass_cube_on_pillar":
        g = s.material_eps("glass", 2.25); h = s.material_eps("high", 4.0)
        s.box("pillar", g, (0, 0, -15), (20, 20, 30)); s.ellipsoid("cap", h, (0, 0, 8), (18, 18, 10))
    return s


def normalised(d, base):
    """JSON content with numbers as floats and material files as absolute paths (the file's own directory)."""
    d = json.loads(json.dumps(d))
    for spec in d["materials"].values():
        if "file" in spec:
            spec["file"] = os.path.normpath(os.path.join(base, spec["file"]))
    def fl(x):
        if isinstance(x, list):
            return [fl(v) for v in x]
        if isinstance(x, dict):
            return {k: fl(v) for k, v in x.items()}
        return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else x
    return fl(d)


tmp = tempfile.mkdtemp(prefix="fwpy_")
names = ["s1_drude_sphere", "s2_core_shell", "s3_dielectric_sphere", "s4_vacuum", "ag_dimer", "ag_nanorod", "glass_cube_on_pillar"]
# ---- 1. structures ----
for n in names:
    ref = json.load(open(os.path.join(EX, n + ".json")))
    s = build(n)
    out = os.path.join(tmp, "sub", n + ".json"); os.makedirs(os.path.dirname(out), exist_ok=True)
    s.save(out)
    got = json.load(open(out))
    check(normalised(got, os.path.dirname(out)) == normalised(ref, EX), f"{n}: same content as the example file")
    back = fw.Structure.load(out)
    check(normalised(back.to_dict(), os.getcwd()) == normalised(s.to_dict(), os.getcwd()), f"{n}: load round trip")
check(build("ag_dimer").reach() == 42.0 and build("s2_core_shell").reach() == 40.0 and build("s4_vacuum").reach() == 0.0, "reach")
check(abs(build("glass_cube_on_pillar").reach() - math.sqrt(10 ** 2 + 10 ** 2 + 30 ** 2)) < 1e-12, "box reach")
s = fw.Structure(); g = s.material_eps("g", 2.0)
raises(lambda: s.material_eps("g", 3.0), "defined twice", "material defined twice")
raises(lambda: s.material_eps("v", 0.5), "must be >= 1", "eps < 1")
raises(lambda: s.material_eps("vacuum", 2.0), "predefined", "vacuum redefined")
raises(lambda: s.sphere("a", "gold", (0, 0, 0), 1), "is not defined", "undefined material")
s.sphere("a", g, (0, 0, 0), 1)
raises(lambda: s.sphere("a", g, (0, 0, 0), 1), "used twice", "duplicate object")
raises(lambda: s.sphere("b", g, (0, 0), 1), "three numbers", "center of two")
raises(lambda: s.sphere("b", g, (0, 0, 0), -1), "must be > 0", "negative radius")
raises(lambda: s.cylinder("c", g, (0, 0, 0), 1, 2, "w"), "axis", "bad axis")
raises(lambda: s.sphere("d", g, (0, 0, 0), float("nan")), "finite", "NaN radius")
raises(lambda: s.box("e", g, (0, 0, 0), (1, 1, 1), repeat=(1.5, (0, 0, 0))), "whole number", "fractional count")
check("NaN" not in s.to_json(), "no NaN in JSON")
# shortest round trip: the C++ strtod of what Python writes is the Python double
s = fw.Structure(); s.sphere("x", s.material_eps("g", 2.25), (0.1, 1 / 3, -2e-5), 40.000000000000007)
d = json.loads(s.to_json())
check(d["objects"][0]["center"][1] == 1 / 3 and d["objects"][0]["radius"] == 40.000000000000007, "floats round-trip")

# ---- 2. the C++ reader reads what Python writes ----
if LOADER:
    for n in names:
        out = os.path.join(tmp, "sub", n + ".json")
        p = subprocess.run([LOADER, out], capture_output=True, text=True)
        want = build(n).reach_nm()
        ok = p.returncode == 0 and f"reach {want:.6g} nm" in p.stdout
        check(ok, f"{n}: the C++ reader loads the Python file (reach {want:.6g}): {p.stdout.strip()} {p.stderr.strip()}")
    # a material path relative to the current directory: save() must rewrite it for the file's own directory
    cwd = os.getcwd(); os.chdir(ROOT)
    s = fw.Structure(); s.sphere("p", s.material_file("silver", os.path.join("materials", "Ag_SCP_M3.json")), (0, 0, 0), 10)
    out = s.save(os.path.join(tmp, "deep", "dir", "rel.json")) if os.makedirs(os.path.join(tmp, "deep", "dir"), exist_ok=True) is None else None
    os.chdir(cwd)
    p = subprocess.run([LOADER, out], capture_output=True, text=True)
    check(p.returncode == 0, f"relative material path rewritten by save(): {p.stdout.strip()}")
else:
    print("  (no C++ loader given: section 2 skipped)")

# ---- 3. OpenSpace with a fake solver ----
fake = os.path.join(tmp, "fake_femtowave")
with open(fake, "w") as f:
    f.write(r'''#!/usr/bin/env python3
import os, sys, json
a = sys.argv[1:]
open("argv.json", "w").write(json.dumps({"argv": a, "env": {k: v for k, v in os.environ.items() if k.startswith("FDTD_")}}))
if "--structure" in a and not os.path.exists(a[a.index("--structure") + 1]):
    print("FATAL: structure file missing"); sys.exit(1)
if a[0:2] != ["--scene", "openspace"]:
    print("FATAL: wrong scene"); sys.exit(2)
if float(a[6]) < 30:
    print("FATAL: the structure reaches 40 nm from the centre, beyond radius_nm"); sys.exit(1)
with open("fdtd_spectra_opt20_baselinecli_structure.dat", "w") as g:
    g.write("# lambda_nm   EXT   ABS   SCA\n")
    for i in range(int(a[5])):
        g.write(f" {300 + 10 * i:.17e} {1.0 + i:.17e} {0.25 * i:.17e} {1.0 + 0.75 * i:.17e}\n")
print("[WALLTIME] loop 1.5 s (1000 steps, 1500.0 us/step, 2.345 GCUPS)")
''')
os.chmod(fake, 0o755)
r = fw.OpenSpace(build("s2_core_shell"), grid_n=140, nfreq=5, steps=1000, binary=fake).run(os.path.join(tmp, "run1"))
seen = json.load(open(os.path.join(tmp, "run1", "argv.json")))
check(seen["argv"][:7] == ["--scene", "openspace", "1000", "5", "140", "5", "40.0"] and seen["argv"][7] == "--structure", f"argv for a structure: {seen['argv']}")
check(seen["env"].get("FDTD_OPEN_WALLTIME") == "1" and "FDTD_TIME_FS" not in seen["env"], "env for a structure")
check(os.path.exists(os.path.join(tmp, "run1", "structure.json")), "structure written into the run directory")
check(list(r.lambda_nm) == [300, 310, 320, 330, 340] and list(r.q_ext) == [1, 2, 3, 4, 5], "result arrays")
check(abs(r.sigma_ext_nm2[0] - math.pi * 1600.0) < 1e-9 and r.us_per_step == 1500.0 and r.gcups == 2.345, "sigma = Q pi r^2, speed")
check("FDTD_OPEN_WALLTIME=1" in r.shell_command() and "--structure" in r.shell_command(), "shell command")
r = fw.OpenSpace(3, grid_n=140, nfreq=4, radius_nm=40.0, time_fs=50, dx_nm=2.0, lambda_nm=(400, 800), pml_cells=16,
                 fine_nm=1.0, env={"FDTD_OPEN_FUSED": 2}, binary=fake).run(os.path.join(tmp, "run2"))
seen = json.load(open(os.path.join(tmp, "run2", "argv.json")))
check(seen["argv"] == ["--scene", "openspace", "1", "3", "140", "4", "40.0", "20.0", "2.0"], f"argv for scene code 3: {seen['argv']}")
e = seen["env"]
check(e.get("FDTD_TIME_FS") == "50.0" and e.get("FDTD_LAMBDA_MIN_NM") == "400.0" and e.get("FDTD_LAMBDA_MAX_NM") == "800.0" and
      e.get("FDTD_PML_CELLS") == "16" and e.get("FDTD_NU_FINE_NM") == "1.0" and e.get("FDTD_OPEN_FUSED") == "2", f"env options: {e}")
r = fw.OpenSpace(os.path.join(EX, "s3_dielectric_sphere.json"), grid_n=140, nfreq=3, steps=10, binary=fake).run(os.path.join(tmp, "run3"))
seen = json.load(open(os.path.join(tmp, "run3", "argv.json")))
check(seen["argv"][6] == "40.0" and seen["argv"][8] == os.path.join(EX, "s3_dielectric_sphere.json"), "structure file path and its reach")
raises(lambda: fw.OpenSpace(build("s1_drude_sphere"), 140, 3, radius_nm=20.0, steps=10, binary=fake).run(os.path.join(tmp, "run4")),
       "beyond radius_nm", "solver refusal -> FemtowaveError with the FATAL text")
raises(lambda: fw.OpenSpace(3, 140, 3, steps=10, binary=fake).run(os.path.join(tmp, "run5")), "radius_nm is required", "scene code without radius")
raises(lambda: fw.OpenSpace(build("s4_vacuum"), 140, 3, steps=10, binary=fake).run(os.path.join(tmp, "run6")), "empty", "empty structure without radius")
raises(lambda: fw.OpenSpace(3, 140, 3, radius_nm=40, binary=fake).run(os.path.join(tmp, "run7")), "exactly one of steps", "no run length")


# ---- 4. package shapes: layers, polygon, via, um ----
s = fw.Structure(units="um")
m1, d1, m2 = s.stack(0.0, [("M1", 0.5), ("D1", 1.5), ("M2", 0.5)])
cu = s.material_eps("cu_proxy", 1.0); pi_ = s.material_eps("pi", 3.5)
s.polygon("diel", pi_, [(-3, -3), (3, -3), (3, 3), (-3, 3)], layer=d1)
s.polygon("trace", cu, [(-2, -0.25), (2, -0.25), (2, 0.25), (-2, 0.25)], layer=m1)
s.polygon("ell", cu, [(0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2)], z=(2.0, 2.5))
s.via("v", cu, (1.5, 0), 0.2, from_layer=m1, to_layer=m2, repeat=(2, (-3, 0, 0)))
check(s.layers == {"M1": (0.0, 0.5), "D1": (0.5, 2.0), "M2": (2.0, 2.5)}, "stack builds consecutive layers")
check(abs(s.reach() - math.sqrt(18.0 + 4.0)) < 1e-12 and abs(s.reach_nm() - 1000 * s.reach()) < 1e-9, "package reach (um, nm)")
d = json.loads(s.to_json())
check(d["units"] == "um" and d["layers"]["D1"] == [0.5, 2.0] and "center" not in d["objects"][0] and d["objects"][3]["from"] == "M1",
      "package JSON form")
pkg = os.path.join(tmp, "sub", "package.json"); s.save(pkg)
back = fw.Structure.load(pkg)
check(back.to_dict() == s.to_dict(), "package load round trip")
if LOADER:
    p = subprocess.run([LOADER, pkg], capture_output=True, text=True)
    check(p.returncode == 0 and f"reach {s.reach_nm():.6g} nm" in p.stdout, f"C++ reader loads the package file: {p.stdout.strip()} {p.stderr.strip()}")
raises(lambda: s.polygon("bad", cu, [(0, 0), (1, 0)], layer=m1), "at least 3", "polygon with two vertices")
raises(lambda: s.polygon("bad2", cu, [(0, 0), (1, 1), (2, 2)], layer=m1), "zero area", "collinear polygon")
raises(lambda: s.polygon("bad3", cu, [(0, 0), (1, 0), (0, 1)], layer="M9"), "not defined", "unknown layer")
raises(lambda: s.polygon("bad4", cu, [(0, 0), (1, 0), (0, 1)], layer=m1, z=(0, 1)), "one of the two", "layer and z")
raises(lambda: s.via("bad5", cu, (0, 0, 0), 0.1, z=(0, 1)), "[x, y]", "via 3-D center")
raises(lambda: fw.Structure(units="mm"), "units", "units mm refused")

print(f"test_python_package: {passes} passed, {fails} failed")
sys.exit(1 if fails else 0)
