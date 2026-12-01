"""Build a structure file (docs/structure_file.md) from Python.

The JSON written here is read by the solver's strict reader (src/structure.hpp). Numbers are written with Python's
shortest round-trip repr, so the solver reads exactly the doubles given here: a structure built in Python is the same
structure as the hand-written file with the same values, bit for bit.

    s = Structure()
    ag = s.material_file("silver", "materials/Ag_SCP_M3.json")
    s.sphere("particle", ag, center=(-22, 0, 0), radius=20, repeat=(2, (44, 0, 0)))
    s.save("dimer.json")
"""
from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass, field
from typing import Optional, Sequence, Tuple

from ._pole_residue import normalize_pole_residue

Vec3 = Tuple[float, float, float]

VACUUM = "vacuum"


class StructureError(ValueError):
    """An invalid structure (the same rules the solver's reader applies)."""


def _num(x, what: str, positive: bool = False) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        raise StructureError(f"{what}: not a number ({x!r})") from None
    if not math.isfinite(v):
        raise StructureError(f"{what}: not a finite number")
    if positive and not v > 0.0:
        raise StructureError(f"{what}: must be > 0 (got {v!r})")
    return v


def _vec(x, what: str, positive: bool = False) -> Vec3:
    if not isinstance(x, (list, tuple)) or len(x) != 3:
        raise StructureError(f"{what}: must be three numbers (x, y, z)")
    return tuple(_num(c, f"{what}[{i}]", positive) for i, c in enumerate(x))  # type: ignore[return-value]


# ---- strict reading: the rules of the solver's reader (src/structure.hpp load_text), in the same order, so a file is
# refused for the same first reason and the message names the same key path ----

class _Num(float):
    """A JSON number that keeps its text (the reader's messages quote the text, and the version must be "1")."""
    text = ""


def _json_num(s: str) -> _Num:
    v = _Num(s)
    v.text = s
    return v


def _json_const(s: str):
    raise ValueError(f"{s} is not accepted")


def _json_pairs(pairs):
    seen = set()
    for k, _ in pairs:
        if k in seen:
            raise ValueError(f'duplicate key "{k}"')
        seen.add(k)
    return dict(pairs)


def _kind(v) -> str:
    if v is None: return "null"
    if isinstance(v, bool): return "boolean"
    if isinstance(v, _Num): return "number"
    if isinstance(v, str): return "string"
    if isinstance(v, list): return "array"
    return "object"


def _strict(text: str, path: str) -> None:
    """Raise StructureError for every file the solver's reader refuses ("key.path: message")."""
    def fail(p, msg):
        raise StructureError(f"{p}: {msg}")

    def only_keys(v, p, allowed):
        for k in v:
            if k not in allowed:
                fail(f"{p}.{k}", f"unknown key (allowed here: {', '.join(allowed)})")

    def need(v, k, kind, p):
        if k not in v:
            fail(p, f'missing key "{k}"')
        if _kind(v[k]) != kind:
            fail(f"{p}.{k}", f"must be a {kind}, not a {_kind(v[k])}")
        return v[k]

    def num(v, k, p, positive):
        x = need(v, k, "number", p)
        if not math.isfinite(x):
            fail(f"{p}.{k}", "not a finite number")
        if positive and not x > 0.0:
            fail(f"{p}.{k}", f"must be > 0 (got {x.text})")
        return x

    def finite_pair(z):
        return isinstance(z, list) and len(z) == 2 and all(_kind(e) == "number" and math.isfinite(e) for e in z)

    def vec3(v, k, p, positive):
        x = need(v, k, "array", p)
        if len(x) != 3:
            fail(f"{p}.{k}", "must be a list of three numbers [x, y, z]")
        for a, e in enumerate(x):
            if _kind(e) != "number" or not math.isfinite(e):
                fail(f"{p}.{k}[{a}]", "not a finite number")
            if positive and not e > 0.0:
                fail(f"{p}.{k}[{a}]", f"must be > 0 (got {e.text})")

    if re.search(r'(?<!\\)(?:\\\\)*\\u', text):
        fail(path, "\\u escapes are not accepted")
    try:
        root = json.loads(text, parse_float=_json_num, parse_int=_json_num, parse_constant=_json_const,
                          object_pairs_hook=_json_pairs)
    except ValueError as e:
        fail(path, str(e))
    T = "(top level)"
    if not isinstance(root, dict):
        fail(T, "must be an object")
    only_keys(root, T, ("femtowave_structure", "units", "layers", "materials", "objects"))
    v = need(root, "femtowave_structure", "number", T)
    if v.text != "1":
        fail("femtowave_structure", f"version {v.text} is not known to this build (1 is)")
    u = need(root, "units", "string", T)
    if u not in ("nm", "um"):
        fail("units", f'"{u}" is not accepted ("nm" or "um")')
    layers = {}
    if "layers" in root:
        L = root["layers"]
        if not isinstance(L, dict):
            fail("layers", 'must be an object of "name": [z0, z1]')
        for name, z in L.items():
            lp = f"layers.{name}"
            if not name:
                fail(lp, "empty name")
            if not finite_pair(z):
                fail(lp, "must be [z0, z1] (two finite numbers)")
            if not z[1] > z[0]:
                fail(lp, "z1 must be > z0")
            layers[name] = (z[0], z[1])
    mats = need(root, "materials", "object", T)
    for name, m in mats.items():
        mp = f"materials.{name}"
        if name == VACUUM:
            fail(mp, '"vacuum" is predefined and cannot be redefined')
        if not name:
            fail(mp, "empty name")
        if not isinstance(m, dict):
            fail(mp, "must be an object")
        if len(m) != 1:
            fail(mp, "must have exactly one of the keys eps, file, drude")
        if "eps" in m:
            e = num(m, "eps", mp, True)
            if not e >= 1.0:
                fail(f"{mp}.eps", f"must be >= 1 in this version (got {e.text})")
        elif "file" in m:
            f = need(m, "file", "string", mp)
            if not f:
                fail(f"{mp}.file", "empty path")
            full = f if f.startswith("/") else path[:path.rfind("/") + 1] + f
            if not (os.path.exists(full) and os.access(full, os.R_OK)):
                fail(f"{mp}.file", f"cannot open {full}")
        elif "drude" in m:
            d = need(m, "drude", "object", mp)
            dp = f"{mp}.drude"
            only_keys(d, dp, ("eps_inf", "omega_p_rad_s", "gamma_rad_s"))
            for k in ("eps_inf", "omega_p_rad_s", "gamma_rad_s"):
                num(d, k, dp, True)
        else:
            fail(f"{mp}.{next(iter(m))}", "unknown key (allowed here: eps, file, drude)")
    shape_keys = {"sphere": ("center", "radius"), "ellipsoid": ("center", "semi_axes"), "box": ("center", "size"),
                  "cylinder": ("center", "radius", "height", "axis"), "polygon": ("vertices", "layer", "z"),
                  "via": ("center", "radius", "from", "to", "z")}
    objs = need(root, "objects", "array", T)
    names = set()
    for n, o in enumerate(objs):
        op = f"objects[{n}]"
        if not isinstance(o, dict):
            fail(op, "must be an object")
        name = need(o, "name", "string", op)
        if not name:
            fail(f"{op}.name", "empty name")
        if name in names:
            fail(f"{op}.name", f'"{name}" is used twice')
        names.add(name)
        op += f' ("{name}")'
        shape = need(o, "shape", "string", op)
        if shape not in shape_keys:
            fail(f"{op}.shape", f'"{shape}" is not a shape of this version (sphere, ellipsoid, box, cylinder, polygon, via)')
        only_keys(o, op, ("name", "shape", "material", "repeat") + shape_keys[shape])
        mat = need(o, "material", "string", op)
        if mat != VACUUM and mat not in mats:
            fail(f"{op}.material", f'"{mat}" is not defined under "materials" (nor is it "vacuum")')

        def layer_z(key):
            q = need(o, key, "string", op)
            if q not in layers:
                fail(f"{op}.{key}", f'"{q}" is not defined under "layers"')
            return layers[q]

        def zrange(via):
            hz = "z" in o
            hl = ("from" in o or "to" in o) if via else ("layer" in o)
            if hz == hl:
                fail(op, 'give either "z": [z0, z1] or "from" and "to" layers (one of the two)' if via
                     else 'give either "z": [z0, z1] or "layer" (one of the two)')
            if hz:
                if not finite_pair(o["z"]):
                    fail(f"{op}.z", "must be [z0, z1] (two finite numbers)")
                z0, z1 = o["z"]
            elif not via:
                z0, z1 = layer_z("layer")
            else:
                a, b = layer_z("from"), layer_z("to")
                z0, z1 = min(a[0], b[0]), max(a[1], b[1])
            if not z1 > z0:
                fail(f"{op}.z", "z1 must be > z0")

        if shape == "polygon":
            vs = need(o, "vertices", "array", op)
            if len(vs) < 3:
                fail(f"{op}.vertices", "needs at least 3 vertices [x, y]")
            for q, e in enumerate(vs):
                if not finite_pair(e):
                    fail(f"{op}.vertices[{q}]", "must be [x, y] (two finite numbers)")
            area2 = 0.0
            for a in range(len(vs)):
                b = a - 1 if a else len(vs) - 1
                area2 += vs[b][0] * vs[a][1] - vs[a][0] * vs[b][1]
                if vs[a][0] == vs[b][0] and vs[a][1] == vs[b][1]:
                    fail(f"{op}.vertices[{a}]", "repeats the previous vertex")
            if not abs(area2) > 0.0:
                fail(f"{op}.vertices", "the polygon has zero area")
            zrange(False)
        elif shape == "via":
            c = need(o, "center", "array", op)
            if not finite_pair(c):
                fail(f"{op}.center", "a via's center is [x, y] (two finite numbers)")
            num(o, "radius", op, True)
            zrange(True)
        else:
            vec3(o, "center", op, False)
        if shape == "sphere":
            num(o, "radius", op, True)
        elif shape == "ellipsoid":
            vec3(o, "semi_axes", op, True)
        elif shape == "box":
            vec3(o, "size", op, True)
        elif shape == "cylinder":
            num(o, "radius", op, True)
            num(o, "height", op, True)
            if need(o, "axis", "string", op) not in ("x", "y", "z"):
                fail(f"{op}.axis", 'must be "x", "y" or "z"')
        if "repeat" in o:
            r, rp = o["repeat"], f"{op}.repeat"
            if not isinstance(r, dict):
                fail(rp, "must be an object")
            only_keys(r, rp, ("count", "step"))
            cnt = num(r, "count", rp, True)
            if cnt != math.floor(cnt) or cnt > 100000:
                fail(f"{rp}.count", "must be a whole number from 1 to 100000")
            vec3(r, "step", rp, False)


@dataclass
class _Object:
    name: str
    shape: str
    material: str
    center: Vec3
    params: dict
    repeat: Optional[Tuple[int, Vec3]] = None
    zr: Optional[Tuple[float, float]] = None     # polygon / via: the resolved z range (file units)

    def copies(self):
        n, step = self.repeat if self.repeat else (1, (0.0, 0.0, 0.0))
        for c in range(n):
            yield tuple(self.center[a] if c == 0 else self.center[a] + c * step[a] for a in range(3))

    def reach(self) -> float:
        """Largest distance of the object (all copies) from the origin, nm: the solver's rule (Object::reach)."""
        best = 0.0
        n, step = self.repeat if self.repeat else (1, (0.0, 0.0, 0.0))
        if self.shape in ("polygon", "via"):
            for c in range(n):
                sx, sy, sz = (c * step[0], c * step[1], c * step[2]) if c else (0.0, 0.0, 0.0)
                z0, z1 = (self.zr[0] + sz, self.zr[1] + sz) if c else self.zr
                zm = max(abs(z0), abs(z1))
                if self.shape == "polygon":
                    r = max(math.sqrt((vx + sx) ** 2 + (vy + sy) ** 2 + zm * zm) for vx, vy in self.params["vertices"])
                else:
                    cx, cy = self.params["center"]; rr = self.params["radius"]
                    r = math.sqrt((abs(cx + sx) + rr) ** 2 + (abs(cy + sy) + rr) ** 2 + zm * zm)
                best = max(best, r)
            return best
        for c in self.copies():
            d = math.sqrt(c[0] * c[0] + c[1] * c[1] + c[2] * c[2])
            if self.shape == "sphere":
                r = d + self.params["radius"]
            elif self.shape == "ellipsoid":
                r = d + max(self.params["semi_axes"])
            else:
                if self.shape == "box":
                    h = [0.5 * v for v in self.params["size"]]
                else:
                    h = [self.params["radius"]] * 3
                    h["xyz".index(self.params["axis"])] = 0.5 * self.params["height"]
                r = math.sqrt(sum((abs(c[a]) + h[a]) ** 2 for a in range(3)))
            best = max(best, r)
        return best


@dataclass
class Structure:
    """Named materials and an ordered list of objects (later objects win where they overlap); lengths in nm,
    positions as offsets from the centre of the domain, axes of the default frame (light along +z, E along x)."""
    materials: dict = field(default_factory=dict)
    objects: list = field(default_factory=list)
    units: str = "nm"                               # "nm" or "um": every length of the file
    layers: dict = field(default_factory=dict)      # name -> (z0, z1): a package stack

    def __post_init__(self):
        if self.units not in ("nm", "um"):
            raise StructureError(f'units: "{self.units}" is not accepted ("nm" or "um")')

    # ---- layers ----
    def layer(self, name: str, z0: float, z1: float) -> str:
        """A named z interval [z0, z1] that polygons and vias can refer to (returns the name)."""
        if not name:
            raise StructureError("layer: empty name")
        if name in self.layers:
            raise StructureError(f'layer "{name}" is defined twice')
        a, b = _num(z0, f"layers.{name}[0]"), _num(z1, f"layers.{name}[1]")
        if not b > a:
            raise StructureError(f"layers.{name}: z1 must be > z0")
        self.layers[name] = (a, b)
        return name

    def stack(self, z0: float, layers):
        """Consecutive layers from z0 upward: stack(0, [("M1", 0.5), ("D1", 1.5), ...]) -> names (thicknesses)."""
        z = _num(z0, "stack.z0")
        out = []
        for name, t in layers:
            t = _num(t, f"stack.{name}.thickness", positive=True)
            out.append(self.layer(name, z, z + t)); z = z + t
        return out

    def _zrange(self, name, layer=None, z=None, frm=None, to=None, via=False):
        if via:
            if (z is None) == (frm is None and to is None):
                raise StructureError(f'{name}: give either z=(z0, z1) or from_layer and to_layer (one of the two)')
            if z is None:
                for L in (frm, to):
                    if L not in self.layers:
                        raise StructureError(f'{name}: layer "{L}" is not defined')
                return min(self.layers[frm][0], self.layers[to][0]), max(self.layers[frm][1], self.layers[to][1])
        else:
            if (z is None) == (layer is None):
                raise StructureError(f'{name}: give either z=(z0, z1) or layer (one of the two)')
            if layer is not None:
                if layer not in self.layers:
                    raise StructureError(f'{name}.layer: "{layer}" is not defined under layers')
                return self.layers[layer]
        a, b = _num(z[0], f"{name}.z[0]"), _num(z[1], f"{name}.z[1]")
        if not b > a:
            raise StructureError(f"{name}.z: z1 must be > z0")
        return a, b

    # ---- materials: each returns its name, to be passed to the shapes ----
    def material_eps(self, name: str, eps: float) -> str:
        e = _num(eps, f"materials.{name}.eps", positive=True)
        if e < 1.0:
            raise StructureError(f"materials.{name}.eps: must be >= 1 in this version (got {e!r})")
        return self._add_material(name, {"eps": e})

    def material_file(self, name: str, path: str) -> str:
        """A material file in the solver's schema (materials/*.json). `path` is written as given; the solver resolves
        a relative path against the directory of the structure file, so pass an absolute path or save the structure
        next to the path's base (see save())."""
        if not path:
            raise StructureError(f"materials.{name}.file: empty path")
        return self._add_material(name, {"file": str(path)})

    def material_drude(self, name: str, eps_inf: float, omega_p_rad_s: float, gamma_rad_s: float) -> str:
        d = {"eps_inf": _num(eps_inf, f"materials.{name}.drude.eps_inf", True),
             "omega_p_rad_s": _num(omega_p_rad_s, f"materials.{name}.drude.omega_p_rad_s", True),
             "gamma_rad_s": _num(gamma_rad_s, f"materials.{name}.drude.gamma_rad_s", True)}
        return self._add_material(name, {"drude": d})

    def material_pole_residue(self, name: str, model_or_eps_inf, poles=None, convention="tidy3d") -> str:
        """Register CCPR coefficients from a material dict, a pole object, or explicit (a, c) pairs."""
        try:
            spec = normalize_pole_residue(model_or_eps_inf, poles, convention)
        except ValueError as exc:
            raise StructureError(f"materials.{name}.pole_residue: {exc}") from exc
        return self._add_material(name, {"pole_residue": spec})

    def _add_material(self, name: str, spec: dict) -> str:
        if not name:
            raise StructureError("material: empty name")
        if name == VACUUM:
            raise StructureError('"vacuum" is predefined and cannot be redefined')
        if name in self.materials:
            raise StructureError(f'material "{name}" is defined twice')
        self.materials[name] = spec
        return name

    # ---- shapes ----
    def sphere(self, name, material, center: Sequence[float], radius: float, repeat=None):
        return self._add(name, "sphere", material, center, {"radius": _num(radius, f"{name}.radius", True)}, repeat)

    def ellipsoid(self, name, material, center, semi_axes, repeat=None):
        return self._add(name, "ellipsoid", material, center, {"semi_axes": _vec(semi_axes, f"{name}.semi_axes", True)}, repeat)

    def box(self, name, material, center, size, repeat=None):
        return self._add(name, "box", material, center, {"size": _vec(size, f"{name}.size", True)}, repeat)

    def cylinder(self, name, material, center, radius, height, axis: str, repeat=None):
        if axis not in ("x", "y", "z"):
            raise StructureError(f'{name}.axis: must be "x", "y" or "z"')
        return self._add(name, "cylinder", material, center,
                         {"radius": _num(radius, f"{name}.radius", True), "height": _num(height, f"{name}.height", True),
                          "axis": axis}, repeat)

    def polygon(self, name, material, vertices, layer=None, z=None, repeat=None):
        """A polygon in the x-y plane, extruded along z over a layer or z=(z0, z1)."""
        vs = []
        for q, v in enumerate(vertices):
            if not isinstance(v, (list, tuple)) or len(v) != 2:
                raise StructureError(f"{name}.vertices[{q}]: must be [x, y]")
            vs.append((_num(v[0], f"{name}.vertices[{q}][0]"), _num(v[1], f"{name}.vertices[{q}][1]")))
        if len(vs) < 3:
            raise StructureError(f"{name}.vertices: needs at least 3 vertices [x, y]")
        area2 = sum(vs[b][0] * vs[a][1] - vs[a][0] * vs[b][1] for a, b in ((a, a - 1) for a in range(len(vs))))
        if any(vs[a] == vs[a - 1] for a in range(len(vs))):
            raise StructureError(f"{name}.vertices: a vertex repeats the previous one")
        if not abs(area2) > 0.0:
            raise StructureError(f"{name}.vertices: the polygon has zero area")
        zr = self._zrange(name, layer=layer, z=z)
        params = {"vertices": [list(v) for v in vs]}
        if layer is not None: params["layer"] = layer
        else: params["z"] = list(zr)
        o = self._add(name, "polygon", material, (0.0, 0.0, 0.0), params, repeat)
        o.zr = zr
        return o

    def via(self, name, material, center, radius, from_layer=None, to_layer=None, z=None, repeat=None):
        """A z cylinder of the given radius through the layers from_layer .. to_layer (or z=(z0, z1)); center = (x, y)."""
        if not isinstance(center, (list, tuple)) or len(center) != 2:
            raise StructureError(f"{name}.center: a via's center is [x, y]")
        c = (_num(center[0], f"{name}.center[0]"), _num(center[1], f"{name}.center[1]"))
        zr = self._zrange(name, z=z, frm=from_layer, to=to_layer, via=True)
        params = {"center": list(c), "radius": _num(radius, f"{name}.radius", True)}
        if z is None: params["from"] = from_layer; params["to"] = to_layer
        else: params["z"] = list(zr)
        o = self._add(name, "via", material, (0.0, 0.0, 0.0), params, repeat)
        o.zr = zr
        return o

    def _add(self, name, shape, material, center, params, repeat):
        if not name:
            raise StructureError("object: empty name")
        if any(o.name == name for o in self.objects):
            raise StructureError(f'object name "{name}" is used twice')
        if material != VACUUM and material not in self.materials:
            raise StructureError(f'{name}.material: "{material}" is not defined (nor is it "vacuum")')
        rep = None
        if repeat is not None:
            n, step = repeat
            if int(n) != n or not 1 <= n <= 100000:
                raise StructureError(f"{name}.repeat.count: must be a whole number from 1 to 100000")
            rep = (int(n), _vec(step, f"{name}.repeat.step"))
        o = _Object(name, shape, material, _vec(center, f"{name}.center"), params, rep)
        self.objects.append(o)
        return o

    # ---- output ----
    def reach(self) -> float:
        """Largest distance of any object from the centre, in the file's units."""
        return max((o.reach() for o in self.objects), default=0.0)

    def reach_nm(self) -> float:
        """reach() in nm; radius_nm of an open-space run must be at least this."""
        return self.reach() * (1000.0 if self.units == "um" else 1.0)

    def to_dict(self) -> dict:
        objs = []
        for o in self.objects:
            d = {"name": o.name, "shape": o.shape, "material": o.material}
            if o.shape not in ("polygon", "via"):
                d["center"] = list(o.center)
            for k, v in o.params.items():
                d[k] = list(v) if isinstance(v, tuple) else v
            if o.repeat:
                d["repeat"] = {"count": o.repeat[0], "step": list(o.repeat[1])}
            objs.append(d)
        out = {"femtowave_structure": 1, "units": self.units}
        if self.layers:
            out["layers"] = {k: list(v) for k, v in self.layers.items()}
        out["materials"] = self.materials; out["objects"] = objs
        return out

    def to_json(self) -> str:
        # json.dumps writes floats with repr (shortest round trip) and refuses NaN with allow_nan=False
        return json.dumps(self.to_dict(), indent=2, allow_nan=False) + "\n"

    def save(self, path: str) -> str:
        """Write the file. Relative material-file paths are rewritten relative to the new file's directory, so they
        keep pointing at the same file wherever the structure is saved."""
        d = self.to_dict()
        base = os.path.dirname(os.path.abspath(path))
        for spec in d["materials"].values():
            if "file" in spec and not os.path.isabs(spec["file"]):
                spec["file"] = os.path.relpath(os.path.abspath(spec["file"]), base)
        with open(path, "w") as f:
            f.write(json.dumps(d, indent=2, allow_nan=False) + "\n")
        return path

    @classmethod
    def load(cls, path: str) -> "Structure":
        """Read a structure file with the solver's rules: a file the solver refuses raises StructureError naming the key
        path, as the solver does (unknown or missing key, wrong type, undefined layer or material, duplicate name, ...).
        Material-file paths become relative to the current directory."""
        with open(path, encoding="utf-8") as f:
            text = f.read()
        _strict(text, path)
        d = json.loads(text)
        s = cls(units=d["units"])
        for name, zz in d.get("layers", {}).items():
            s.layer(name, zz[0], zz[1])
        base = os.path.dirname(path)
        for name, spec in d["materials"].items():
            if "eps" in spec:
                s.material_eps(name, spec["eps"])
            elif "file" in spec:
                p = spec["file"]
                s.material_file(name, p if os.path.isabs(p) else os.path.normpath(os.path.join(base, p)))
            elif "drude" in spec:
                q = spec["drude"]
                s.material_drude(name, q["eps_inf"], q["omega_p_rad_s"], q["gamma_rad_s"])
            else:
                raise StructureError(f"materials.{name}: unknown form")
        for o in d["objects"]:
            rep = (o["repeat"]["count"], o["repeat"]["step"]) if "repeat" in o else None
            sh = o["shape"]
            if sh == "sphere":
                s.sphere(o["name"], o["material"], o["center"], o["radius"], rep)
            elif sh == "ellipsoid":
                s.ellipsoid(o["name"], o["material"], o["center"], o["semi_axes"], rep)
            elif sh == "box":
                s.box(o["name"], o["material"], o["center"], o["size"], rep)
            elif sh == "cylinder":
                s.cylinder(o["name"], o["material"], o["center"], o["radius"], o["height"], o["axis"], rep)
            elif sh == "polygon":
                s.polygon(o["name"], o["material"], o["vertices"], layer=o.get("layer"), z=o.get("z"), repeat=rep)
            elif sh == "via":
                s.via(o["name"], o["material"], o["center"], o["radius"], from_layer=o.get("from"), to_layer=o.get("to"),
                      z=o.get("z"), repeat=rep)
            else:
                raise StructureError(f'{o["name"]}: unknown shape "{sh}"')
        return s
