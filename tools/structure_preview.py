#!/usr/bin/env python3
# Selftests pass (2026-11-18). A preview: cell centres, not Yee positions.
"""Geometry preview, sampled at cell centres, not solver Yee positions.

File lengths: nm or um. CLI lengths: nm, except --height-um.
Scenes: openspace, pbc, pbc-substrate.
For pbc-substrate, preview z increases towards the source; glass occupies z < 0.
Only immediate lateral periodic images are tested, matching the supplied spec.
No sub-cell averaging. Named layers alone place no geometry.

This does not validate solver flags, environment conflicts, enclosing radius,
default-pbc object-region height, or referenced material-file contents.
"""
import argparse
import copy
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np


class PreviewError(ValueError):
    pass


def fail(path, message):
    raise PreviewError(f"{path}: {message}")


def keys(value, required, optional, path):
    if not isinstance(value, dict):
        fail(path, "expected an object")
    missing = set(required) - value.keys()
    unknown = value.keys() - set(required) - set(optional)
    if missing:
        fail(path, f"missing keys: {', '.join(sorted(missing))}")
    if unknown:
        fail(path, f"unknown keys: {', '.join(sorted(unknown))}")


def number(value, path, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        fail(path, "expected a finite number")
    try:
        value = float(value)
    except (ValueError, OverflowError):
        fail(path, "expected a finite number")
    if not math.isfinite(value) or (positive and value <= 0):
        fail(path, "expected a finite positive number" if positive
             else "expected a finite number")
    return value


def string(value, path):
    if not isinstance(value, str) or not value.strip():
        fail(path, "expected a nonempty string")
    return value


def vector(value, length, path, scale=1.0, positive=False):
    if not isinstance(value, list) or len(value) != length:
        fail(path, f"expected {length} numbers")
    result = np.array([
        number(v, f"{path}[{i}]", positive) * scale
        for i, v in enumerate(value)
    ])
    if not np.isfinite(result).all():
        fail(path, "conversion overflow")
    return result


def interval(value, path, scale=1.0):
    result = vector(value, 2, path, scale)
    if result[0] >= result[1]:
        fail(path, "expected lower < upper")
    return result


def no_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            fail("JSON", f"duplicate key {key!r}")
        result[key] = value
    return result


def bad_constant(value):
    fail("JSON", f"non-finite constant {value!r}")


def polygon_contains(x, y, vertices):
    inside = np.zeros(np.broadcast(x, y).shape, dtype=bool)
    previous = vertices[-1]
    for current in vertices:
        ax, ay = previous
        bx, by = current
        if ay != by:
            crossing = (ay > y) != (by > y)
            x_cross = ax + (y - ay) * (bx - ax) / (by - ay)
            inside ^= crossing & (x < x_cross)
        previous = current
    return inside


class Structure:
    SHAPES = {"sphere", "ellipsoid", "box", "cylinder", "polygon", "via"}
    MAX_EXPANDED = 100000

    def __init__(self, data, scene="openspace", base=None,
                 n_glass=None, height_um=None):
        if scene not in {"openspace", "pbc", "pbc-substrate"}:
            fail("--scene", "expected openspace, pbc or pbc-substrate")
        self.scene = scene
        self.base = Path(".") if base is None else Path(base)
        self.objects = []
        self.names = ["vacuum"]
        self.labels = ["vacuum: eps=1"]
        self.material_ids = {"vacuum": 0}
        self.material_eps = {0: 1.0}
        self.material_files = {}
        self.glass_id = None
        self.height_nm = None

        if scene == "pbc-substrate":
            self.n_glass = number(n_glass, "--n-glass", positive=True)
            self.height_nm = number(height_um, "--height-um", positive=True) * 1000
            if not math.isfinite(self.height_nm):
                fail("--height-um", "conversion overflow")
            if not math.isfinite(self.n_glass ** 2):
                fail("--n-glass", "permittivity overflow")
        elif n_glass is not None or height_um is not None:
            fail("--scene", "--n-glass/--height-um require pbc-substrate")

        keys(data, {"femtowave_structure", "units", "materials", "objects"},
             {"layers"}, "$")
        if type(data["femtowave_structure"]) is not int or data["femtowave_structure"] != 1:
            fail("$.femtowave_structure", "expected integer version 1")
        if data["units"] not in ("nm", "um"):
            fail("$.units", "implemented scenes require nm or um")
        self.scale = 1 if data["units"] == "nm" else 1000
        self.read_materials(data["materials"])

        raw_layers = data.get("layers", {})
        if not isinstance(raw_layers, dict):
            fail("$.layers", "expected an object")
        self.layers = {}
        for name, bounds in raw_layers.items():
            string(name, "$.layers key")
            self.layers[name] = interval(bounds, f"$.layers.{name}", self.scale)

        if not isinstance(data["objects"], list):
            fail("$.objects", "expected an array")
        names = set()
        for i, obj in enumerate(data["objects"]):
            path = f"$.objects[{i}]"
            if not isinstance(obj, dict):
                fail(path, "expected an object")
            name = string(obj.get("name"), path + ".name")
            if name in names:
                fail(path + ".name", f"duplicate name {name!r}")
            names.add(name)
            self.read_object(obj, path)

        if scene == "pbc-substrate":
            # Count values actually used by objects, including predefined vacuum.
            used = {self.material_eps[g["material"]] for g, _ in self.objects}
            if len(used) > 1:
                fail("$.objects", f"substrate permits one distinct eps; found {sorted(used)}")
            for g, translation in self.objects:
                lo = g["bounds"][0][2] + translation[2]
                hi = g["bounds"][1][2] + translation[2]
                if lo < 0 or hi > self.height_nm:
                    fail(g["name"],
                         f"requires 0 <= z_lo <= z_hi <= H; "
                         f"z_lo={lo:.17g} nm, z_hi={hi:.17g} nm, "
                         f"H={self.height_nm:.17g} nm")
            self.glass_id = len(self.names)
            self.names.append("<substrate glass>")
            self.labels.append(
                f"substrate glass: n={self.n_glass:g}, eps={self.n_glass**2:g}")

    def read_materials(self, materials):
        if not isinstance(materials, dict):
            fail("$.materials", "expected an object")
        constants, dispersive = set(), 0
        for name, material in materials.items():
            string(name, "$.materials key")
            path = f"$.materials.{name}"
            if name == "vacuum":
                fail(path, "vacuum is predefined")
            keys(material, set(), {"eps", "file", "drude"}, path)
            if len(material) != 1:
                fail(path, "expected exactly one of eps, file, drude")
            eps = None
            if "eps" in material:
                eps = number(material["eps"], path + ".eps")
                if eps < 1:
                    fail(path + ".eps", "must be >= 1")
                constants.add(eps)
                label = f"{name}: eps={eps:g}"
            else:
                if self.scene == "pbc-substrate":
                    fail(path, "substrate structure requires constant eps; file/Drude refused")
                dispersive += 1
                if "file" in material:
                    filename = string(material["file"], path + ".file")
                    self.material_files[name] = self.base / filename
                    label = f"{name}: file"
                else:
                    drude = material["drude"]
                    keys(drude, {"eps_inf", "omega_p_rad_s", "gamma_rad_s"},
                         set(), path + ".drude")
                    for key, value in drude.items():
                        number(value, path + ".drude." + key)
                    label = f"{name}: Drude"
            mid = len(self.names)
            self.material_ids[name] = mid
            self.material_eps[mid] = eps
            self.names.append(name)
            self.labels.append(label)

        if self.scene != "pbc-substrate":
            limit = 2 if self.scene == "pbc" else 3
            if len(constants) > limit:
                fail("$.materials", f"at most {limit} distinct declared eps values")
            if dispersive > 1:
                fail("$.materials", "at most one dispersive material")

    def z_interval(self, obj, path, via=False):
        if via:
            direct, layered = "z" in obj, "from" in obj or "to" in obj
            if direct == layered:
                fail(path, "specify z or both from and to")
            if direct:
                return interval(obj["z"], path + ".z", self.scale)
            if "from" not in obj or "to" not in obj:
                fail(path, "both from and to required")
            bounds = []
            for key in ("from", "to"):
                name = string(obj[key], path + "." + key)
                if name not in self.layers:
                    fail(path + "." + key, f"undefined layer {name!r}")
                bounds.append(self.layers[name])
            return np.array([min(v[0] for v in bounds),
                             max(v[1] for v in bounds)])
        if ("z" in obj) == ("layer" in obj):
            fail(path, "specify exactly one of z or layer")
        if "z" in obj:
            return interval(obj["z"], path + ".z", self.scale)
        name = string(obj["layer"], path + ".layer")
        if name not in self.layers:
            fail(path + ".layer", f"undefined layer {name!r}")
        return self.layers[name].copy()

    def read_object(self, obj, path):
        shape = string(obj.get("shape"), path + ".shape")
        if shape not in self.SHAPES:
            fail(path + ".shape", f"unsupported shape {shape!r}; proposal-only shapes refused")
        fields = {
            "sphere": ({"center", "radius"}, set()),
            "ellipsoid": ({"center", "semi_axes"}, set()),
            "box": ({"center", "size"}, set()),
            "cylinder": ({"center", "radius", "height", "axis"}, set()),
            "polygon": ({"vertices"}, {"z", "layer"}),
            "via": ({"center", "radius"}, {"z", "from", "to"}),
        }
        required, optional = fields[shape]
        keys(obj, {"name", "shape", "material"} | required,
             {"repeat"} | optional, path)
        material = string(obj["material"], path + ".material")
        if material not in self.material_ids:
            fail(path + ".material", f"undefined material {material!r}")
        g = dict(name=obj["name"], shape=shape,
                 material=self.material_ids[material])
        if shape in {"sphere", "ellipsoid", "box", "cylinder"}:
            g["center"] = vector(obj["center"], 3, path + ".center", self.scale)
        if shape in {"sphere", "cylinder", "via"}:
            g["radius"] = number(obj["radius"], path + ".radius", True) * self.scale
        if shape == "sphere":
            half = np.full(3, g["radius"])
        elif shape == "ellipsoid":
            half = vector(obj["semi_axes"], 3, path + ".semi_axes", self.scale, True)
            g["semi_axes"] = half
        elif shape == "box":
            half = vector(obj["size"], 3, path + ".size", self.scale, True) / 2
            g["half"] = half
        elif shape == "cylinder":
            if obj["axis"] not in ("x", "y", "z"):
                fail(path + ".axis", "expected x, y or z")
            g["axis"] = "xyz".index(obj["axis"])
            g["height"] = number(obj["height"], path + ".height", True) * self.scale
            half = np.full(3, g["radius"])
            half[g["axis"]] = g["height"] / 2
        elif shape == "via":
            xy = vector(obj["center"], 2, path + ".center", self.scale)
            z = self.z_interval(obj, path, True)
            g.update(center=np.r_[xy, z.mean()], axis=2, height=z[1] - z[0])
            half = np.array([g["radius"], g["radius"], g["height"] / 2])
        else:
            vertices = obj["vertices"]
            if not isinstance(vertices, list) or len(vertices) < 3:
                fail(path + ".vertices", "expected at least three vertices")
            g["vertices"] = np.array([
                vector(v, 2, f"{path}.vertices[{i}]", self.scale)
                for i, v in enumerate(vertices)
            ])
            g["z"] = self.z_interval(obj, path)
            lo = np.r_[g["vertices"].min(axis=0), g["z"][0]]
            hi = np.r_[g["vertices"].max(axis=0), g["z"][1]]
        if shape != "polygon":
            lo, hi = g["center"] - half, g["center"] + half
        if not np.isfinite(np.r_[lo, hi]).all():
            fail(path, "geometry overflow")
        g["bounds"] = lo, hi
        count, step = 1, np.zeros(3)
        if "repeat" in obj:
            repeat = obj["repeat"]
            keys(repeat, {"count", "step"}, set(), path + ".repeat")
            count = repeat["count"]
            if type(count) is not int or count < 1:
                fail(path + ".repeat.count", "expected positive integer")
            step = vector(repeat["step"], 3, path + ".repeat.step", self.scale)
        if len(self.objects) + count > self.MAX_EXPANDED:
            fail(path, "expanded-object resource limit exceeded")
        for i in range(count):
            shift = i * step
            if not np.isfinite(np.r_[lo + shift, hi + shift]).all():
                fail(path, "repeat overflow")
            self.objects.append((g, shift))

    @staticmethod
    def contains(g, points):
        shape = g["shape"]
        if shape == "polygon":
            return (polygon_contains(points[..., 0], points[..., 1], g["vertices"])
                    & (points[..., 2] >= g["z"][0])
                    & (points[..., 2] < g["z"][1]))
        delta = points - g["center"]
        if shape == "sphere":
            return np.sum((delta / g["radius"]) ** 2, axis=-1) <= 1
        if shape == "ellipsoid":
            return np.sum((delta / g["semi_axes"]) ** 2, axis=-1) <= 1
        if shape == "box":
            return np.all(np.abs(delta) <= g["half"], axis=-1)
        axis = g["axis"]
        radial = [i for i in range(3) if i != axis]
        return ((np.sum((delta[..., radial] / g["radius"]) ** 2, axis=-1) <= 1)
                & (np.abs(delta[..., axis]) <= g["height"] / 2))

    def raster(self, points, cell, fold=True, reverse=False):
        result = np.zeros(points.shape[:-1], dtype=np.int32)
        if self.glass_id is not None:
            result[points[..., 2] < 0] = self.glass_id
        objects = reversed(self.objects) if reverse else self.objects
        for g, translation in objects:
            shifts = [[0.0], [0.0]]
            if self.scene in {"pbc", "pbc-substrate"} and fold:
                lo, hi = (bound + translation for bound in g["bounds"])
                for axis, length in enumerate(cell):
                    if lo[axis] <= -length / 2 or hi[axis] >= length / 2:
                        shifts[axis] = [-length, 0, length]
            occupied = np.zeros(result.shape, dtype=bool)
            for sx, sy in itertools.product(*shifts):
                occupied |= self.contains(
                    g, points - translation - np.array([sx, sy, 0]))
            if self.glass_id is not None:
                occupied &= points[..., 2] >= 0
            result[occupied] = g["material"]
        return result

    def z_bounds(self):
        if not self.objects:
            return None
        return (min(g["bounds"][0][2] + t[2] for g, t in self.objects),
                max(g["bounds"][1][2] + t[2] for g, t in self.objects))


def grid(lo, hi, pitch):
    count = max(0, int(math.ceil((hi - lo) / pitch - 0.5)))
    if not 1 <= count <= 4_000_000:
        fail("grid", "empty grid or resource limit exceeded")
    return (lo + (np.arange(count) + 0.5) * pitch,
            lo + np.arange(count + 1) * pitch)


def slice_points(plane, position, limits, pitch):
    a, b, fixed = {"xy": (0, 1, 2), "xz": (0, 2, 1), "yz": (1, 2, 0)}[plane]
    u, ue = grid(*limits[a], pitch)
    v, ve = grid(*limits[b], pitch)
    if len(u) * len(v) > 4_000_000:
        fail("grid", "slice resource limit exceeded")
    uu, vv = np.meshgrid(u, v)
    points = np.empty(uu.shape + (3,))
    points[..., a], points[..., b], points[..., fixed] = uu, vv, position
    return points, ue, ve, a, b, fixed


def parse_slice(value):
    try:
        plane, raw = value.split(":")
        position = float(raw)
    except (ValueError, TypeError):
        raise argparse.ArgumentTypeError("expected xy:Z, xz:Y or yz:X")
    if plane not in {"xy", "xz", "yz"} or not math.isfinite(position):
        raise argparse.ArgumentTypeError("invalid slice")
    return plane, position


def render(structure, args, *, check_figure=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Patch

    pitch = number(args.dx_nm, "--dx-nm", True)
    cell = [number(v, "--cell", True) for v in args.cell]
    if args.z is not None:
        z = interval(args.z, "--z")
    elif structure.scene == "pbc-substrate":
        z = np.array([-max(pitch, structure.height_nm / 4),
                      structure.height_nm + pitch])
    else:
        bounds = structure.z_bounds()
        z = np.array(bounds if bounds is not None else (-pitch, pitch), dtype=float)
        z += [-pitch, pitch]
    if args.z is None:
        for plane, position in args.slices:
            if plane == "xy":
                z[0], z[1] = min(z[0], position - pitch), max(z[1], position + pitch)
    limits = [(-cell[0] / 2, cell[0] / 2),
              (-cell[1] / 2, cell[1] / 2), tuple(z)]
    colors = ["white"] + [
        plt.get_cmap("turbo")((i + 0.5) / max(1, len(structure.names) - 1))
        for i in range(len(structure.names) - 1)
    ]
    if structure.glass_id is not None:
        colors[structure.glass_id] = "#b6c9d6"
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(np.arange(len(colors) + 1) - 0.5, len(colors))
    columns = min(3, len(args.slices))
    rows = math.ceil(len(args.slices) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(5 * columns, 4.8 * rows),
                             squeeze=False)
    try:
        for ax, (plane, position) in zip(axes.flat, args.slices):
            points, ue, ve, a, b, fixed = slice_points(plane, position, limits, pitch)
            if not limits[fixed][0] <= position <= limits[fixed][1]:
                fail("--slice", "slice lies outside preview window")
            ax.pcolormesh(ue, ve, structure.raster(points, cell),
                          cmap=cmap, norm=norm, shading="flat")
            ax.set(xlim=limits[a], ylim=limits[b], aspect="equal",
                   xlabel=f"{'xyz'[a]} (nm)", ylabel=f"{'xyz'[b]} (nm)",
                   title=f"{plane}: {'xyz'[fixed]}={position:g} nm")
            if structure.scene in {"pbc", "pbc-substrate"}:
                for boundary in limits[a]:
                    ax.axvline(boundary, color="black", linestyle="--")
                if plane == "xy":
                    for boundary in limits[b]:
                        ax.axhline(boundary, color="black", linestyle="--")
            if structure.glass_id is not None and plane != "xy":
                ax.axhline(0, color="black", linewidth=1)
                ax.set_ylabel("height above glass (nm); towards source ↑")
        for ax in list(axes.flat)[len(args.slices):]:
            ax.set_visible(False)
        title = (f"Geometry preview: cell centres, pitch {pitch:g} nm\n"
                 "Solver uses Yee positions; edge pixels can differ")
        if args.origin_label:
            title += f"\n{args.origin_label}"
        heading = fig.suptitle(title)
        handles = [Patch(facecolor=c, edgecolor="gray", label=label)
                   for c, label in zip(colors, structure.labels)]
        legend = fig.legend(handles=handles, loc="lower center", ncol=min(3, len(handles)))
        bottom = min(0.4, (0.4 + 0.23 * math.ceil(len(handles) / 3)) / (4.8 * rows))
        top = 0.83 if args.origin_label else 0.88
        fig.tight_layout(rect=(0, bottom, 1, top))
        metadata = None
        if check_figure is not None:
            fig.set_dpi(180)
            check_figure(fig, heading, legend)
            metadata = {"Software": None}
        fig.savefig(args.out, dpi=180, metadata=metadata)
    finally:
        plt.close(fig)


def selftest():
    def doc(objects, units="nm"):
        return dict(femtowave_structure=1, units=units,
                    materials={"a": {"eps": 2}, "b": {"eps": 3}}, objects=objects)

    def sphere(name, center, radius, material="a"):
        return dict(name=name, shape="sphere", material=material,
                    center=center, radius=radius)

    def check(condition, message):
        if not condition:
            raise AssertionError(message)
        print("PASS:", message)

    def rejects(data, scene, message, **kwargs):
        try:
            Structure(data, scene, **kwargs)
        except PreviewError:
            print("PASS:", message)
        else:
            raise AssertionError(message)

    limits = [(-100, 100)] * 3
    points = slice_points("xy", 0, limits, 1)[0]
    s = Structure(doc([sphere("ball", [0, 0, 0], 40)]))
    check(abs(np.count_nonzero(s.raster(points, (200, 200))) /
              (math.pi * 40**2) - 1) < 0.02, "sphere area")

    box = dict(name="box", shape="box", material="a",
               center=[0, 0, 0], size=[20, 30, 10])
    mask = Structure(doc([box])).raster(points, (200, 200)) != 0
    expected = (abs(points[..., 0]) <= 10) & (abs(points[..., 1]) <= 15)
    check(np.array_equal(mask, expected) and mask.sum() == 600, "box area")

    left = dict(name="left", shape="polygon", material="a",
                vertices=[[0, 0], [1, 0], [1, 1], [0, 1]], z=[-1, 1])
    right = dict(name="right", shape="polygon", material="b",
                 vertices=[[1, 0], [2, 0], [2, 1], [1, 1]], z=[-1, 1])
    probes = np.array([[1, .25, 0], [1, .5, 0], [1, .75, 0]])
    for reverse in (False, True):
        l, r = copy.deepcopy(left), copy.deepcopy(right)
        if reverse:
            l["vertices"].reverse()
            r["vertices"].reverse()
        lm = Structure(doc([l])).raster(probes, (4, 4)) != 0
        rm = Structure(doc([r])).raster(probes, (4, 4)) != 0
        check(np.all(lm.astype(int) + rm.astype(int) == 1),
              f"polygon shared edge, reversed={reverse}")

    s = Structure(doc([sphere("outer", [0, 0, 0], 30),
                       sphere("inner", [0, 0, 0], 10, "b")]))
    origin = np.zeros((1, 3))
    check(s.raster(origin, (200, 200))[0] == 2, "later object wins")
    check(s.raster(origin, (200, 200), reverse=True)[0] != 2,
          "reverse order control")

    cylinder = dict(name="c", shape="cylinder", material="a",
                    center=[0, 0, 0], radius=12, height=10, axis="z")
    corner = dict(cylinder, center=[-50, -50, 0])
    p = slice_points("xy", 0, [(-50, 50), (-50, 50), (-10, 10)], 1)[0]
    s, c = Structure(doc([cylinder]), "pbc"), Structure(doc([corner]), "pbc")
    target = s.raster(p, (100, 100))
    check(np.array_equal(target, np.roll(c.raster(p, (100, 100)),
                                         (50, 50), axis=(0, 1))), "periodic folding")
    check(not np.array_equal(target, np.roll(c.raster(p, (100, 100), fold=False),
                                             (50, 50), axis=(0, 1))),
          "disabled folding reverse control")

    repeated = sphere("row", [-20, 0, 0], 3)
    repeated["repeat"] = {"count": 4, "step": [10, 0, 0]}
    s = Structure(doc([repeated]))
    check(len(s.objects) == 4 and np.all(s.raster(
        np.array([[-20, 0, 0], [-10, 0, 0], [0, 0, 0], [10, 0, 0]]),
        (100, 100)) == 1), "repeat expansion")
    check(np.array_equal(
        Structure(doc([sphere("um", [0, 0, 0], .04)], "um")).raster(points, (200, 200)),
        Structure(doc([sphere("nm", [0, 0, 0], 40)])).raster(points, (200, 200))),
        "unit conversion")
    layered = doc([dict(name="via", shape="via", material="a",
                        center=[0, 0], radius=2, **{"from": "L1", "to": "L2"})])
    layered["layers"] = {"L1": [-10, -5], "L2": [5, 10]}
    check(np.all(Structure(layered).raster(
        np.array([[0, 0, -9], [0, 0, 0], [0, 0, 9]]), (100, 100)) == 1),
        "via spans layers and gap")
    rejects(doc([dict(box, mystery=1)]), "openspace", "unknown key")
    for shape in ("slab", "halfspace", "stack"):
        rejects(doc([dict(name="proposal", shape=shape, material="a")]),
                "pbc", f"refused {shape}")
    invalid = doc([])
    invalid["materials"]["c"] = {"eps": 4}
    rejects(invalid, "pbc", "third declared eps")

    kw = dict(n_glass=1.45, height_um=.25)
    pillar = dict(name="pillar", shape="cylinder", material="a",
                  center=[0, 0, .125], radius=.12, height=.25, axis="z")
    data = doc([pillar], "um")
    data["materials"] = {"a": {"eps": 6.25}}
    s = Structure(data, "pbc-substrate", **kw)
    p = slice_points("xz", 0, [(-200, 200), (-200, 200), (-100, 300)], 1)[0]
    raster = s.raster(p, (400, 400))
    check(np.count_nonzero(raster == s.material_ids["a"]) == 240 * 250,
          "surface cylinder xz area is diameter times height")
    check(np.all(raster[p[..., 2] < 0] == s.glass_id),
          "glass below surface is never overwritten")
    check(np.all(raster[p[..., 2] > 250] == 0), "air above pillar")
    # Deliberate wrong z orientation must fail the analytic pillar mask.
    reflected = p.copy()
    reflected[..., 2] *= -1
    check(not np.array_equal(raster == s.material_ids["a"],
                             s.raster(reflected, (400, 400)) == s.material_ids["a"]),
          "reverse control: reflected z fails pillar placement")

    invalid = copy.deepcopy(data)
    invalid["objects"][0]["center"][2] = .124
    rejects(invalid, "pbc-substrate", "below-surface object refused", **kw)
    invalid = copy.deepcopy(data)
    invalid["objects"][0]["center"][2] = .126
    rejects(invalid, "pbc-substrate", "object above H refused", **kw)
    invalid = copy.deepcopy(data)
    invalid["materials"]["b"] = {"eps": 5.76}
    invalid["objects"].append(dict(pillar, name="second", material="b"))
    rejects(invalid, "pbc-substrate", "second used eps refused", **kw)
    for material in ({"file": "unused.json"},
                     {"drude": {"eps_inf": 1, "omega_p_rad_s": 1, "gamma_rad_s": 0}}):
        invalid = copy.deepcopy(data)
        invalid["materials"]["a"] = material
        rejects(invalid, "pbc-substrate", "dispersive material refused", **kw)
    invalid = copy.deepcopy(data)
    invalid["objects"][0]["repeat"] = {"count": 2, "step": [0, 0, .01]}
    rejects(invalid, "pbc-substrate", "expanded copy above H refused", **kw)
    print("All selftests passed.")
    return 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv == ["selftest"]:
        try:
            return selftest()
        except (AssertionError, PreviewError) as exc:
            print(f"selftest FAILED: {exc}", file=sys.stderr)
            return 1
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--scene", choices=("openspace", "pbc", "pbc-substrate"),
                        default="openspace")
    parser.add_argument("--cell", nargs=2, type=float, required=True)
    parser.add_argument("--z", nargs=2, type=float)
    parser.add_argument("--height-um", type=float)
    parser.add_argument("--n-glass", type=float)
    parser.add_argument("--dx-nm", type=float, default=5)
    parser.add_argument("--slice", dest="slices", type=parse_slice,
                        action="append", required=True)
    parser.add_argument("--origin-label", help="describe the coordinate origin shared by the slices")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        with args.file.open(encoding="utf-8") as stream:
            data = json.load(stream, object_pairs_hook=no_duplicate_keys,
                             parse_constant=bad_constant)
        structure = Structure(data, args.scene, args.file.parent,
                              args.n_glass, args.height_um)
        render(structure, args)
    except (PreviewError, OSError, ValueError, OverflowError, RecursionError,
            MemoryError, ImportError) as exc:
        print(f"structure_preview: {exc}", file=sys.stderr)
        return 2
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
