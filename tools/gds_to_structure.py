#!/usr/bin/env python3
"""gds_to_structure.py: turn a GDS layout and a layer map into a femtowave structure file (docs/structure_file.md).

    python3 tools/gds_to_structure.py layout.gds layermap.json -o structure.json [--cell TOP] [--no-center]

Every polygon of a mapped GDS layer becomes a `polygon` object, extruded over the z range of its layer; GDS paths are
converted to their outline polygons first (gdstk). A via layer either keeps its polygons, extruded over the layers it
connects (default), or turns each polygon into a `via` (a z cylinder) of the same area at its centroid ("as": "via").
Unmapped GDS layers are listed and skipped, never guessed.

The layer map (JSON; lengths in its "units", which become the structure's units; GDS coordinates are converted with
the library's user unit, so a GDS in um with "units": "um" maps 1:1):

    {
      "units": "um",
      "materials": { "metal": { "eps": 1.0 }, "polyimide": { "eps": 3.5 } },
      "stack": [ ["M1", 0.5], ["D1", 1.5], ["M2", 0.5] ],          // consecutive layers from z = stack_z0 (default 0)
      "stack_z0": 0,
      "fill": { "D1": "polyimide" },                                // optional: a layer filled over the layout's bounding box
      "map": {
        "1/0": { "layer": "M1", "material": "metal" },
        "3/0": { "layer": "M2", "material": "metal" },
        "2/0": { "from": "M1", "to": "M2", "material": "metal", "as": "polygon" }   // a via layer
      }
    }

Objects are written in the order: fills, then the map's entries in file order (later objects win where they overlap,
so list vias after the metal they cut through if they must override it). By default the layout's x-y bounding-box
centre and the stack's z middle are moved to the origin (open space puts its objects about the domain centre);
--no-center keeps the GDS coordinates.

Needs gdstk (pip install gdstk; Boost Software License).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))
from femtowave.structure import Structure, StructureError  # noqa: E402


def _area_centroid(pts):
    a = cx = cy = 0.0
    n = len(pts)
    for i in range(n):
        x0, y0 = pts[i - 1]; x1, y1 = pts[i]
        c = x0 * y1 - x1 * y0
        a += c; cx += (x0 + x1) * c; cy += (y0 + y1) * c
    a *= 0.5
    if a == 0:
        raise StructureError("a GDS polygon has zero area")
    return abs(a), (cx / (6 * a), cy / (6 * a))


def convert(gds_path: str, layermap: dict, cell: str | None = None, center: bool = True, log=print) -> Structure:
    import gdstk
    lib = gdstk.read_gds(gds_path)
    units = layermap.get("units", "um")
    if units not in ("nm", "um"):
        raise StructureError('layer map "units" must be "nm" or "um"')
    to_unit = lib.unit / (1e-6 if units == "um" else 1e-9)      # GDS user unit (m) -> structure unit
    tops = lib.top_level()
    if cell is None:
        if len(tops) != 1:
            raise StructureError(f"the GDS has {len(tops)} top cells ({', '.join(c.name for c in tops)}): give --cell")
        c = tops[0]
    else:
        cs = [x for x in lib.cells if x.name == cell]
        if not cs:
            raise StructureError(f'cell "{cell}" not in the GDS')
        c = cs[0]
    polys = c.get_polygons(apply_repetitions=True, include_paths=True, depth=None)
    by_layer = {}
    for p in polys:
        by_layer.setdefault(f"{p.layer}/{p.datatype}", []).append([(float(x) * to_unit, float(y) * to_unit) for x, y in p.points])
    mp = layermap.get("map", {})
    for key in sorted(by_layer):
        if key not in mp:
            log(f"[gds] layer {key}: {len(by_layer[key])} polygons, not in the layer map: skipped")
    s = Structure(units=units)
    for name, spec in layermap.get("materials", {}).items():
        if "eps" in spec: s.material_eps(name, spec["eps"])
        elif "file" in spec: s.material_file(name, spec["file"])
        elif "drude" in spec:
            q = spec["drude"]; s.material_drude(name, q["eps_inf"], q["omega_p_rad_s"], q["gamma_rad_s"])
        else:
            raise StructureError(f"layer map materials.{name}: unknown form")
    used = [k for k in mp if k in by_layer]
    pts_all = [pt for k in used for poly in by_layer[k] for pt in poly]
    if not pts_all:
        raise StructureError("no polygon of a mapped layer in the cell")
    xs = [p[0] for p in pts_all]; ys = [p[1] for p in pts_all]
    ox, oy = ((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2) if center else (0.0, 0.0)
    stack = layermap.get("stack", [])
    z0 = float(layermap.get("stack_z0", 0.0))
    total = sum(float(t) for _, t in stack)
    if center and stack:
        z0 = -total / 2   # the stack's middle at z = 0
    s.stack(z0, [(n, t) for n, t in stack])
    bx0, bx1, by0, by1 = min(xs) - ox, max(xs) - ox, min(ys) - oy, max(ys) - oy
    for lname, mat in layermap.get("fill", {}).items():
        s.polygon(f"fill_{lname}", mat, [(bx0, by0), (bx1, by0), (bx1, by1), (bx0, by1)], layer=lname)
    n_obj = 0
    for key, spec in mp.items():
        polys_k = by_layer.get(key, [])
        if not polys_k:
            log(f"[gds] layer map entry {key}: no polygon in the cell")
            continue
        mat = spec["material"]
        as_via = spec.get("as", "polygon") == "via"
        is_via_layer = "from" in spec or "to" in spec
        if is_via_layer and ("from" not in spec or "to" not in spec):
            raise StructureError(f"layer map {key}: a via layer needs both from and to")
        if not is_via_layer and "layer" not in spec:
            raise StructureError(f"layer map {key}: needs \"layer\" (or \"from\" + \"to\" for a via layer)")
        tag = key.replace("/", "_")
        for q, poly in enumerate(polys_k):
            pts = [(x - ox, y - oy) for x, y in poly]
            nm = f"L{tag}_{q}"
            if is_via_layer and as_via:
                a, (cx, cy) = _area_centroid(pts)
                s.via(nm, mat, (cx, cy), math.sqrt(a / math.pi), from_layer=spec["from"], to_layer=spec["to"])
            elif is_via_layer:
                za = min(s.layers[spec["from"]][0], s.layers[spec["to"]][0]); zb = max(s.layers[spec["from"]][1], s.layers[spec["to"]][1])
                s.polygon(nm, mat, pts, z=(za, zb))
            else:
                s.polygon(nm, mat, pts, layer=spec["layer"])
            n_obj += 1
        log(f"[gds] layer {key} -> {'via ' + spec['from'] + '..' + spec['to'] if is_via_layer else spec['layer']}: {len(polys_k)} polygons"
            f"{' as vias' if is_via_layer and as_via else ''}")
    log(f"[gds] {n_obj} objects; bounding box {bx1 - bx0:.6g} x {by1 - by0:.6g} {units}; reach {s.reach():.6g} {units}"
        f" ({s.reach_nm():.6g} nm)")
    return s


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("gds"); ap.add_argument("layermap")
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--cell", default=None)
    ap.add_argument("--no-center", action="store_true")
    a = ap.parse_args(argv)
    try:
        lm = json.load(open(a.layermap))
        s = convert(a.gds, lm, a.cell, not a.no_center)
    except (StructureError, KeyError, ValueError) as e:
        print(f"FATAL: {e}", file=sys.stderr); return 2
    s.save(a.output)
    print(f"[gds] wrote {a.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
