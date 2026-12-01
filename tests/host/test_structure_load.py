#!/usr/bin/env python3
"""Host test of Structure.load (python/femtowave/structure.py) against the solver's reader (src/structure.hpp, #43).
Run by .github/ci/python_checks.sh with the reader tool built there (argv[1]: prints "OK" and the reader's [STRUCT]
lines, or "ERR <message>" and exits 1). Exit 0 when every check passes, 1 otherwise.
  1. Every example structure file loads in both; the file Python writes back (save()) gives the same [STRUCT] lines
     in the reader as the original, so the doubles, names, layers and the repeat expansion are the same.
  2. Refusal parity: hand-written broken files and mutations of every example file (each key deleted, each value
     replaced by another type or an out-of-range number, an unknown key added to each object). Each file must get the
     same verdict from both; when refused, the same message (key path and text). JSON syntax errors only need the
     same verdict, since the two parsers word them differently.
"""
import copy
import glob
import json
import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "python"))
import femtowave as fw  # noqa: E402

READER = sys.argv[1]
EX = os.path.join(ROOT, "examples", "07_structure_file", "structures")
fails = passes = 0
stats = {"same message": 0, "same verdict (syntax)": 0, "both accept": 0}


def check(cond, msg):
    global fails, passes
    if cond:
        passes += 1
    else:
        fails += 1
        print(f"  FAIL {msg}")


def reader(path):
    p = subprocess.run([READER, path], capture_output=True, text=True)
    out = p.stdout.strip()
    if p.returncode == 0 and out.startswith("OK"):
        return True, out
    return False, out[4:] if out.startswith("ERR ") else out + p.stderr.strip()


def python(path):
    try:
        fw.Structure.load(path)
        return True, ""
    except fw.StructureError as e:
        return False, str(e)


def struct_lines(out):
    """The reader's [STRUCT] lines, the header without path and hash, material files as real paths."""
    lines = [re.sub(r"^\[STRUCT\] .*\(fnv1a64 [0-9a-f]+\)", "[STRUCT] header", ln) for ln in out.splitlines()
             if ln.startswith("[STRUCT]")]
    return [re.sub(r"file (\S+)", lambda m: "file " + os.path.realpath(m.group(1)), ln) for ln in lines]


tmp = tempfile.mkdtemp(prefix="fw_load_")
files = sorted(glob.glob(os.path.join(EX, "*.json")))
check(len(files) >= 9, f"example structure files found ({len(files)})")

# ---- 1. example files: both accept; the Python round trip is the same structure for the reader ----
for f in files:
    n = os.path.basename(f)
    ok_c, out_c = reader(f)
    ok_p, msg_p = python(f)
    check(ok_c and ok_p, f"{n}: both accept (reader: {out_c[:80]}; python: {msg_p})")
    if not (ok_c and ok_p):
        continue
    back = os.path.join(tmp, "rt", n)
    os.makedirs(os.path.dirname(back), exist_ok=True)
    fw.Structure.load(f).save(back)
    ok_b, out_b = reader(back)
    check(ok_b and struct_lines(out_b) == struct_lines(out_c) and struct_lines(out_c)[0].startswith("[STRUCT] header:"),
          f"{n}: the written-back file gives the same [STRUCT] lines in the reader")


# ---- 2. refusal parity ----
def compare(text, label):
    path = os.path.join(tmp, "case.json")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
    ok_c, m_c = reader(path)
    ok_p, m_p = python(path)
    if ok_c != ok_p:
        check(False, f"{label}: reader {'accepts' if ok_c else 'refuses'} ({m_c}), python {'accepts' if ok_p else 'refuses'} ({m_p})")
        return
    if ok_c:
        stats["both accept"] += 1
    elif m_c.startswith(path + ":") and m_p.startswith(path + ":"):
        stats["same verdict (syntax)"] += 1
    else:
        check(m_c == m_p, f"{label}: messages differ\n         reader: {m_c}\n         python: {m_p}")
        if m_c == m_p:
            stats["same message"] += 1
    check(True, label)


H = '{"femtowave_structure": 1, "units": "nm", '
S = '"objects": [{"name": "a", "shape": "sphere", "material": "vacuum", "center": [0, 0, 0], "radius": 1}]}'
hand = {
    "duplicate key": '{"femtowave_structure": 1, "units": "nm", "units": "um", "materials": {}, "objects": []}',
    "NaN": H + '"materials": {"g": {"eps": NaN}}, "objects": []}',
    "Infinity": H + '"materials": {"g": {"eps": Infinity}}, "objects": []}',
    "1e999": H + '"materials": {"g": {"eps": 1e999}}, "objects": []}',
    "trailing comma": H + '"materials": {}, "objects": [],}',
    "comment": '{// c\n"femtowave_structure": 1, "units": "nm", "materials": {}, "objects": []}',
    "u escape": H + '"materials": {"\\u0067": {"eps": 2}}, "objects": []}',
    "escaped backslash then u": H + '"materials": {"a\\\\u": {"eps": 2}}, "objects": []}',
    "leading zero": H + '"materials": {"g": {"eps": 02}}, "objects": []}',
    "version 1.0": '{"femtowave_structure": 1.0, "units": "nm", "materials": {}, "objects": []}',
    "version 1e0": '{"femtowave_structure": 1e0, "units": "nm", "materials": {}, "objects": []}',
    "version 2": '{"femtowave_structure": 2, "units": "nm", "materials": {}, "objects": []}',
    "version string": '{"femtowave_structure": "1", "units": "nm", "materials": {}, "objects": []}',
    "top level array": "[]",
    "empty file": "",
    "units mm": '{"femtowave_structure": 1, "units": "mm", "materials": {}, "objects": []}',
    "bool as eps": H + '"materials": {"g": {"eps": true}}, "objects": []}',
    "eps 0.5": H + '"materials": {"g": {"eps": 0.5}}, "objects": []}',
    "eps -0": H + '"materials": {"g": {"eps": -0}}, "objects": []}',
    "two material forms": H + '"materials": {"g": {"eps": 2, "file": "x"}}, "objects": []}',
    "empty material": H + '"materials": {"g": {}}, "objects": []}',
    "unknown material form": H + '"materials": {"g": {"lorentz": 1}}, "objects": []}',
    "missing file": H + '"materials": {"g": {"file": "no/such.json"}}, "objects": []}',
    "empty file path": H + '"materials": {"g": {"file": ""}}, "objects": []}',
    "vacuum redefined": H + '"materials": {"vacuum": {"eps": 1}}, "objects": []}',
    "empty material name": H + '"materials": {"": {"eps": 2}}, "objects": []}',
    "drude unknown key": H + '"materials": {"m": {"drude": {"eps_inf": 1, "omega_p_rad_s": 1, "gamma_rad_s": 1, "x": 1}}}, "objects": []}',
    "drude missing gamma": H + '"materials": {"m": {"drude": {"eps_inf": 1, "omega_p_rad_s": 1}}}, "objects": []}',
    "materials missing": H + '"objects": []}',
    "objects not array": H + '"materials": {}, "objects": {}}',
    "object not object": H + '"materials": {}, "objects": [1]}',
    "empty object name": H + '"materials": {}, "objects": [{"name": "", "shape": "sphere"}]}',
    "duplicate object name": H + '"materials": {}, "objects": [{"name": "a", "shape": "sphere", "material": "vacuum", '
                             '"center": [0, 0, 0], "radius": 1}, {"name": "a", "shape": "box"}]}',
    "unknown shape": H + '"materials": {}, "objects": [{"name": "a", "shape": "cone", "material": "vacuum"}]}',
    "key of another shape": H + '"materials": {}, "objects": [{"name": "a", "shape": "sphere", "material": "vacuum", '
                            '"center": [0, 0, 0], "radius": 1, "size": [1, 1, 1]}]}',
    "undefined material": H + '"materials": {}, "objects": [{"name": "a", "shape": "sphere", "material": "gold", '
                          '"center": [0, 0, 0], "radius": 1}]}',
    "center of two": H + '"materials": {}, "objects": [{"name": "a", "shape": "sphere", "material": "vacuum", '
                     '"center": [0, 0], "radius": 1}]}',
    "center with a string": H + '"materials": {}, "objects": [{"name": "a", "shape": "sphere", "material": "vacuum", '
                            '"center": [0, "0", 0], "radius": 1}]}',
    "negative radius": H + '"materials": {}, "objects": [{"name": "a", "shape": "sphere", "material": "vacuum", '
                       '"center": [0, 0, 0], "radius": -1}]}',
    "zero size": H + '"materials": {}, "objects": [{"name": "a", "shape": "box", "material": "vacuum", '
                 '"center": [0, 0, 0], "size": [1, 0, 1]}]}',
    "cylinder axis w": H + '"materials": {}, "objects": [{"name": "a", "shape": "cylinder", "material": "vacuum", '
                       '"center": [0, 0, 0], "radius": 1, "height": 2, "axis": "w"}]}',
    "cylinder without axis": H + '"materials": {}, "objects": [{"name": "a", "shape": "cylinder", "material": "vacuum", '
                             '"center": [0, 0, 0], "radius": 1, "height": 2}]}',
    "repeat count 1.5": H + '"materials": {}, "objects": [{"name": "a", "shape": "sphere", "material": "vacuum", '
                        '"center": [0, 0, 0], "radius": 1, "repeat": {"count": 1.5, "step": [0, 0, 0]}}]}',
    "repeat count 100001": H + '"materials": {}, "objects": [{"name": "a", "shape": "sphere", "material": "vacuum", '
                           '"center": [0, 0, 0], "radius": 1, "repeat": {"count": 100001, "step": [0, 0, 0]}}]}',
    "repeat unknown key": H + '"materials": {}, "objects": [{"name": "a", "shape": "sphere", "material": "vacuum", '
                          '"center": [0, 0, 0], "radius": 1, "repeat": {"count": 2, "step": [1, 0, 0], "n": 1}}]}',
    "repeat not object": H + '"materials": {}, "objects": [{"name": "a", "shape": "sphere", "material": "vacuum", '
                         '"center": [0, 0, 0], "radius": 1, "repeat": 2}]}',
    "layers not object": H + '"layers": [], "materials": {}, ' + S,
    "inverted layer": H + '"layers": {"M1": [3, 1]}, "materials": {}, ' + S,
    "layer of three": H + '"layers": {"M1": [0, 1, 2]}, "materials": {}, ' + S,
    "empty layer name": H + '"layers": {"": [0, 1]}, "materials": {}, ' + S,
}
LP = H + '"layers": {"M1": [0, 10], "M2": [20, 30]}, "materials": {"c": {"eps": 2}}, "objects": ['
poly = {
    "unknown layer": '{"name": "p", "shape": "polygon", "material": "c", "layer": "M9", "vertices": [[0,0],[1,0],[0,1]]}',
    "layer and z both": '{"name": "p", "shape": "polygon", "material": "c", "layer": "M1", "z": [0, 1], "vertices": [[0,0],[1,0],[0,1]]}',
    "neither layer nor z": '{"name": "p", "shape": "polygon", "material": "c", "vertices": [[0,0],[1,0],[0,1]]}',
    "two vertices": '{"name": "p", "shape": "polygon", "material": "c", "layer": "M1", "vertices": [[0,0],[1,0]]}',
    "vertex of three": '{"name": "p", "shape": "polygon", "material": "c", "layer": "M1", "vertices": [[0,0],[1,0,0],[0,1]]}',
    "collinear polygon": '{"name": "p", "shape": "polygon", "material": "c", "layer": "M1", "vertices": [[0,0],[1,1],[2,2]]}',
    "repeated vertex": '{"name": "p", "shape": "polygon", "material": "c", "layer": "M1", "vertices": [[0,0],[1,0],[1,0],[0,1]]}',
    "first equals last": '{"name": "p", "shape": "polygon", "material": "c", "layer": "M1", "vertices": [[0,0],[1,0],[0,1],[0,0]]}',
    "empty z range": '{"name": "p", "shape": "polygon", "material": "c", "z": [5, 5], "vertices": [[0,0],[1,0],[0,1]]}',
    "z with a string": '{"name": "p", "shape": "polygon", "material": "c", "z": [0, "5"], "vertices": [[0,0],[1,0],[0,1]]}',
    "layer not a string": '{"name": "p", "shape": "polygon", "material": "c", "layer": 1, "vertices": [[0,0],[1,0],[0,1]]}',
    "via 3-D center": '{"name": "v", "shape": "via", "material": "c", "center": [0, 0, 0], "radius": 1, "z": [0, 1]}',
    "via without to": '{"name": "v", "shape": "via", "material": "c", "center": [0, 0], "radius": 1, "from": "M1"}',
    "via from and z": '{"name": "v", "shape": "via", "material": "c", "center": [0, 0], "radius": 1, "from": "M1", "to": "M2", "z": [0, 1]}',
    "via unknown to": '{"name": "v", "shape": "via", "material": "c", "center": [0, 0], "radius": 1, "from": "M1", "to": "M7"}',
    "via zero radius": '{"name": "v", "shape": "via", "material": "c", "center": [0, 0], "radius": 0, "from": "M1", "to": "M2"}',
    "via top to bottom (accepted)": '{"name": "v", "shape": "via", "material": "c", "center": [0, 0], "radius": 1, "from": "M2", "to": "M1"}',
    "polygon with center": '{"name": "p", "shape": "polygon", "material": "c", "layer": "M1", "center": [0,0,0], "vertices": [[0,0],[1,0],[0,1]]}',
}
for k, v in hand.items():
    compare(v, f"hand: {k}")
for k, v in poly.items():
    compare(LP + v + "]}", f"hand: {k}")


def absolute_files(d, base):
    for spec in d.get("materials", {}).values():
        if isinstance(spec, dict) and isinstance(spec.get("file"), str) and not spec["file"].startswith("/"):
            spec["file"] = os.path.normpath(os.path.join(base, spec["file"]))


def nodes(v, path=()):
    """Every (container path, key) of the parsed file."""
    if isinstance(v, dict):
        for k in v:
            yield path, k
            yield from nodes(v[k], path + (k,))
    elif isinstance(v, list):
        for i in range(len(v)):
            yield path, i
            yield from nodes(v[i], path + (i,))


def at(d, path):
    for p in path:
        d = d[p]
    return d


MARK = "__REPLACE__"
REPLACEMENTS = ['"x"', "true", "null", "[]", "{}", "0", "-1", "0.5", "1e999", "[0, 0]"]
n_mut = 0
for f in files:
    n = os.path.basename(f)
    base = json.load(open(f, encoding="utf-8"))
    absolute_files(base, os.path.dirname(f))
    compare(json.dumps(base, indent=1), f"{n}: absolute material paths (unmutated)")
    for path, key in list(nodes(base)):
        d = copy.deepcopy(base)
        c = at(d, path)
        if isinstance(c, dict):
            del c[key]
            compare(json.dumps(d), f"{n}: delete {'/'.join(map(str, path + (key,)))}"); n_mut += 1
        for rep in REPLACEMENTS:
            d = copy.deepcopy(base)
            at(d, path)[key] = MARK
            compare(json.dumps(d).replace(json.dumps(MARK), rep), f"{n}: {'/'.join(map(str, path + (key,)))} = {rep}"); n_mut += 1
    for path, key in [((), None)] + list(nodes(base)):
        d = copy.deepcopy(base)
        c = d if key is None else at(d, path + (key,))
        if isinstance(c, dict):
            c["zz_unknown"] = 1
            compare(json.dumps(d), f"{n}: unknown key in {'/'.join(map(str, path + ((key,) if key is not None else ())))}"); n_mut += 1

print(f"  cases: {len(hand) + len(poly)} hand-written, {n_mut} mutations of {len(files)} example files")
print("  " + ", ".join(f"{k} {v}" for k, v in stats.items()))
print(f"test_structure_load: {passes} passed, {fails} failed")
sys.exit(1 if fails else 0)
