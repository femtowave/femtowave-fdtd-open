#!/usr/bin/env python3
"""Host test of tools/gds_to_structure.py: a GDS written here with gdstk (a trace, an L-shaped pad, a path, a square via,
an unmapped layer) is converted with a layer map; the structure is checked object by object, the C++ reader
(argv[1], built by the CI script) loads it with the same reach, and the refusals name their cause. Skips (exit 0 with a
note) when gdstk is not installed. Exit 1 on any failure."""
import json, math, os, subprocess, sys, tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools")); sys.path.insert(0, os.path.join(ROOT, "python"))
try:
    import gdstk
except ImportError:
    print("test_gds_to_structure: gdstk not installed, skipped"); sys.exit(0)
import gds_to_structure as g
from femtowave.structure import StructureError
LOADER = sys.argv[1] if len(sys.argv) > 1 else None
fails = passes = 0
def check(c, m):
    global fails, passes
    if c: passes += 1
    else: fails += 1; print("  FAIL", m)
tmp = tempfile.mkdtemp(prefix="fwgds_")
lib = gdstk.Library(unit=1e-6, precision=1e-9)
top = lib.new_cell("TOP")
top.add(gdstk.rectangle((-2, -0.25), (2, 0.25), layer=1))                       # trace on M1
top.add(gdstk.Polygon([(0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2)], layer=3))  # L-shaped pad on M2
top.add(gdstk.FlexPath([(-2, 1.5), (-1, 1.5)], 0.2, layer=3))                  # a path on M2 (outline polygon)
top.add(gdstk.rectangle((1.4, -0.1), (1.6, 0.1), layer=2))                       # square via M1..M2
top.add(gdstk.rectangle((5, 5), (6, 6), layer=9))                                # unmapped layer
gds = os.path.join(tmp, "t.gds"); lib.write_gds(gds)
lm = {"units": "um", "materials": {"metal": {"eps": 1.0}, "pi": {"eps": 3.5}},
      "stack": [["M1", 0.5], ["D1", 1.5], ["M2", 0.5]], "fill": {"D1": "pi"},
      "map": {"1/0": {"layer": "M1", "material": "metal"}, "3/0": {"layer": "M2", "material": "metal"},
              "2/0": {"from": "M1", "to": "M2", "material": "metal"}}}
logs = []
s = g.convert(gds, lm, log=logs.append)
d = s.to_dict()
names = [o["name"] for o in d["objects"]]
check(names[0] == "fill_D1" and len(names) == 1 + 1 + 2 + 1, f"objects: fill, trace, pad + path, via ({names})")
check(any("9/0" in l and "skipped" in l for l in logs), "unmapped layer reported")
check(s.layers["M1"] == (-1.25, -0.75) and s.layers["M2"] == (0.75, 1.25), "stack centred on z = 0")
# the mapped layers' bounding box is x -2..2, y -0.25..2 -> centre (0, 0.875)
tr = [o for o in s.objects if o.name.startswith("L1_0")][0]
check(sorted(tr.params["vertices"]) == sorted([[-2.0, -1.125], [2.0, -1.125], [2.0, -0.625], [-2.0, -0.625]]), f"trace shifted to the centre: {tr.params['vertices']}")
via = [o for o in s.objects if o.name.startswith("L2_0")][0]
check(via.shape == "polygon" and via.zr == (-1.25, 1.25), "via layer as a polygon through M1..M2")
check(abs(s.reach() - max(math.sqrt(x * x + y * y + 1.25 ** 2) for o in s.objects for x, y in o.params["vertices"])) < 1e-12, "reach")
lm2 = json.loads(json.dumps(lm)); lm2["map"]["2/0"]["as"] = "via"
s2 = g.convert(gds, lm2, log=lambda m: None)
v2 = [o for o in s2.objects if o.shape == "via"][0]
check(abs(v2.params["radius"] - math.sqrt(0.04 / math.pi)) < 1e-12 and abs(v2.params["center"][0] - 1.5) < 1e-12, "via as an equal-area cylinder")
out = os.path.join(tmp, "s.json"); s.save(out)
if LOADER:
    p = subprocess.run([LOADER, out], capture_output=True, text=True)
    check(p.returncode == 0 and f"reach {s.reach_nm():.6g} nm" in p.stdout, f"C++ reader loads it: {p.stdout.strip()} {p.stderr.strip()}")
def refuses(lmx, text, what, cell=None):
    try: g.convert(gds, lmx, cell=cell, log=lambda m: None)
    except StructureError as e: check(text in str(e), f"{what}: {e}"); return
    check(False, f"{what}: not refused")
bad = json.loads(json.dumps(lm)); bad["map"]["2/0"].pop("to"); refuses(bad, "needs both from and to", "via layer without to")
bad = json.loads(json.dumps(lm)); bad["map"]["1/0"]["layer"] = "M7"; refuses(bad, "not defined", "unknown stack layer")
refuses(lm, 'cell "NOPE" not in the GDS', "missing cell", cell="NOPE")
bad = json.loads(json.dumps(lm)); bad["units"] = "mm"; refuses(bad, "units", "bad units")
print(f"test_gds_to_structure: {passes} passed, {fails} failed")
sys.exit(1 if fails else 0)
