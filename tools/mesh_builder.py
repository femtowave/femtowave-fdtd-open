#!/usr/bin/env python3
"""Python twin of src/mesh_builder.hpp (NU-G, docs/mesh.md): the same mesh lines, bit for bit.

The algorithm, the order of every floating-point operation and the refusal codes are those of the C++ header; the
two are compared on random region sets by .github/ci/mesh_checks.sh (gate N0a). Change one, change the other.

Use as a tool, to see a layout before a run:
    python3 tools/mesh_builder.py SPEC            # one line per case: cells, smallest cell, largest ratio
    python3 tools/mesh_builder.py SPEC --hex      # the spacings as hex floats (the format the CI compares)

SPEC is a text file, one case or several:
    case NAME
    axis START END COARSE RATIO
    region LO HI H SNAP NAME          # SNAP 0 or 1; any number of regions
    keep LO HI WHAT                   # ranges that must stay exactly coarse (CPML, TF/SF, flux planes)
    end
Numbers are decimal or hex floats (float.hex() / C99 %a); every length is in the same unit.

FDTD_MESH_TWIN_BUG=1 (test hook of the CI reverse test, never set otherwise): the ramp uses ratio^(j+1).
"""
import math
import os
import sys

TWIN_BUG = os.environ.get("FDTD_MESH_TWIN_BUG", "") == "1"


class MeshError(Exception):
    def __init__(self, code, msg):
        super().__init__(msg)
        self.code = code


def round_half_up(v):
    return math.floor(v + 0.5)


def ramp(h, coarse, r):
    s = []
    j = 1
    while True:
        v = h * math.pow(r, float(j + 1 if TWIN_BUG else j))
        if not (v < coarse * (1.0 - 1e-9)):
            break
        s.append(v)
        if j > 100000:
            raise MeshError("ratio", "mesh: ramp too long")
        j += 1
    return s


def ramp_length(s):
    t = 0.0
    for v in s:
        t += v
    return t


def block(g):
    """(nf, hb, b1) of a region dict g with keys lo, hi, h, snap."""
    nf = int(math.ceil((g["hi"] - g["lo"]) / g["h"] - 1e-9))
    if nf < 1:
        nf = 1
    if g["snap"]:
        return nf, (g["hi"] - g["lo"]) / nf, g["hi"]
    return nf, g["h"], g["lo"] + nf * g["h"]


def build_axis(spec):
    """spec: dict start, end, coarse, ratio, regions [dict lo hi h snap name], keep [dict lo hi what].
    Returns dict dH, dE, x, merged; raises MeshError."""
    r, C = spec["ratio"], spec["coarse"]
    start, end = spec["start"], spec["end"]
    if not (r > 1.0) or r > 1.3 * (1.0 + 1e-12):
        raise MeshError("ratio", "mesh: the ratio must be in (1, 1.3]")
    if not (C > 0.0) or not math.isfinite(C):
        raise MeshError("spacing", "mesh: the coarse spacing must be positive")
    if not (end > start):
        raise MeshError("extent", "mesh: the axis extent is empty")
    rg = []
    for g in spec["regions"]:
        if not (g["hi"] > g["lo"]) or g["lo"] < start or g["hi"] > end:
            raise MeshError("region", "mesh: region %s is empty or outside the axis" % g["name"])
        if not (g["h"] > 0.0) or g["h"] > C * (1.0 + 1e-12):
            raise MeshError("region", "mesh: region %s needs 0 < h <= the coarse spacing" % g["name"])
        for kc in spec["keep"]:
            if g["lo"] < kc["hi"] and g["hi"] > kc["lo"]:
                raise MeshError("keep", "mesh: region %s overlaps the %s, which must stay coarse" % (g["name"], kc["what"]))
        if g["h"] < C * (1.0 - 1e-12):
            rg.append(dict(g))
    rg.sort(key=lambda g: (g["lo"], g["hi"]))   # stable, the order of the C++ comparator
    m = []
    for g in rg:
        if m:
            a = m[-1]
            nf, hb, b1 = block(a)
            Ra, Rb = ramp_length(ramp(a["h"], C, r)), ramp_length(ramp(g["h"], C, r))
            if g["lo"] - Rb < b1 + Ra:
                if a["snap"] or g["snap"]:
                    raise MeshError("region", "mesh: a snapped region collides with another; write them as one region")
                a["hi"] = max(a["hi"], g["hi"])
                a["h"] = min(a["h"], g["h"])
                a["name"] = a["name"] + "+" + g["name"]
                continue
        m.append(g)
    dH = []
    state = {"prev_edge": C}

    def gap(G, right_edge, shrink_left, where):
        if G < -1e-12 * max(abs(G), C):
            raise MeshError("gap", "mesh: no room " + where)
        c = int(round_half_up(G / C))
        if c == 0 and G <= 1e-12 * C:
            return
        if c > 0 and abs(G - c * C) <= 1e-12 * max(G, C):
            cells = [C] * c
        else:
            c = int(math.ceil(G / C))
            rem = G - c * C
            j = int(math.ceil(-rem * r / (C * (r - 1.0)) - 1e-9))
            j = min(max(j, 1), c)
            sh = C + rem / j
            cells = [C] * c
            for k in range(j):
                cells[k if shrink_left else c - 1 - k] = sh
        seq = [state["prev_edge"]] + cells + [right_edge]
        for k in range(1, len(seq)):
            if max(seq[k] / seq[k - 1], seq[k - 1] / seq[k]) > r * (1 + 1e-9):
                raise MeshError("gap", "mesh: the gap %s (%g) cannot be filled with coarse cells within the ratio limit"
                                % (where, G))
        dH.extend(cells)
        state["prev_edge"] = cells[-1]

    pos = start
    for g in m:
        nf, hb, b1 = block(g)
        sr = ramp(hb, C, r)
        R = ramp_length(sr)
        edge = sr[-1] if sr else hb
        gap((g["lo"] - R) - pos, edge, False, "before region " + g["name"])
        dH.extend(reversed(sr))
        dH.extend([hb] * nf)
        dH.extend(sr)
        pos = b1 + R
        state["prev_edge"] = edge
    gap(end - pos, C, True, "at the end of the axis")
    if not dH:
        raise MeshError("extent", "mesh: no cells")
    n = len(dH)
    x = [start]
    for k in range(n):
        x.append(x[k] + dH[k])
    dE = [0.0] + [0.5 * (dH[k - 1] + dH[k]) for k in range(1, n)]
    tol = 1e-9 * C
    for kc in spec["keep"]:
        for k in range(n):
            if x[k] < kc["hi"] - tol and x[k + 1] > kc["lo"] + tol and dH[k] != C:
                raise MeshError("keep", "mesh: the %s must lie on coarse cells (cell %d has %g)" % (kc["what"], k, dH[k]))
    return {"dH": dH, "dE": dE, "x": x, "merged": m}


def _num(t):
    return float.fromhex(t) if "0x" in t.lower() else float(t)


def parse_spec(text):
    """List of (name, spec) from the SPEC text format above."""
    cases, cur, name = [], None, None
    for raw in text.splitlines():
        w = raw.split("#", 1)[0].split()
        if not w:
            continue
        if w[0] == "case":
            name, cur = w[1], {"regions": [], "keep": []}
        elif w[0] == "axis":
            cur.update(start=_num(w[1]), end=_num(w[2]), coarse=_num(w[3]), ratio=_num(w[4]))
        elif w[0] == "region":
            cur["regions"].append({"lo": _num(w[1]), "hi": _num(w[2]), "h": _num(w[3]), "snap": w[4] == "1",
                                   "name": w[5] if len(w) > 5 else "r%d" % len(cur["regions"])})
        elif w[0] == "keep":
            cur["keep"].append({"lo": _num(w[1]), "hi": _num(w[2]), "what": w[3] if len(w) > 3 else "range"})
        elif w[0] == "end":
            cases.append((name, cur))
            cur = None
        else:
            raise SystemExit("mesh_builder.py: unknown line: " + raw)
    return cases


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 2
    hexout = "--hex" in argv[2:]
    for name, spec in parse_spec(open(argv[1]).read()):
        try:
            a = build_axis(spec)
        except MeshError as e:
            print("case %s err %s %s" % (name, e.code, e) if hexout else "%s: refused (%s): %s" % (name, e.code, e))
            continue
        dH = a["dH"]
        if hexout:
            print("case %s ok %d" % (name, len(dH)))
            print("dH " + " ".join(v.hex() for v in dH))
            print("dE " + " ".join(v.hex() for v in a["dE"][1:]))
        else:
            C = spec["coarse"]
            ratios = [max(C / dH[0], dH[0] / C), max(C / dH[-1], dH[-1] / C)]
            ratios += [max(dH[k] / dH[k - 1], dH[k - 1] / dH[k]) for k in range(1, len(dH))]
            L = a["x"][-1] - a["x"][0]
            print("%s: %d cells over %g, smallest %g, largest ratio %.6g, %d refined block(s); a uniform grid of the "
                  "smallest cell needs %d cells" % (name, len(dH), L, min(dH), max(ratios), len(a["merged"]),
                                                    math.ceil(L / min(dH) - 1e-9)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
