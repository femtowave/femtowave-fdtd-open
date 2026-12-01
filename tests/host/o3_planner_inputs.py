"""Build versioned O3 host inputs without changing any acceptance fixtures."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tarfile
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from gds_to_structure import convert
from femtowave.structure import Structure


def save(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def stage2(archive):
    if archive is None:
        return (ROOT / "examples/registered/05_solar_absorber/data/step3/cv_dx5/structure.json").read_bytes()
    raw = archive.read_bytes()
    hashes = (hashlib.md5(raw).hexdigest(), hashlib.sha256(raw).hexdigest())
    if hashes != ("0d43f49d90de0d076c7bfeed62825263",
                  "ed8eb4c27dcf154599f2764a325824885b4ced643204492d579518e36984b2c3"):
        raise ValueError("corrected Stage 2 archive checksum mismatch")
    with tarfile.open(archive) as source:
        return source.extractfile("structure.json").read()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--stage2-archive", type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    path = ROOT / "examples/05_solar_absorber/planar.json"
    planar = json.loads(path.read_text(encoding="utf-8"))
    for material in planar["materials"].values():
        if "file" in material:
            material["file"] = Path(os.path.relpath(path.parent / material["file"], out)).as_posix()
    planar["layers"] = {"spacer": [-30, 0], "mirror": [0, 150]}
    save(out / "stage1.json", planar)
    graded = json.loads(stage2(args.stage2_archive))
    # Preserve the Stage 2 material relative to the generated fixture.
    stage2_gold = ROOT / "materials/Au_JC1972_4P.json"
    graded["materials"]["gold"]["file"] = Path(os.path.relpath(stage2_gold, out)).as_posix()
    graded["layers"] = {"antenna": [-50, -10], "spacer": [-10, 0], "mirror": [0, 150]}
    save(out / "stage2.json", graded)

    # Replicate tests/host/graded_structure_axis.py's dyadic #282 fixture.
    h = 2.0**-29 * 1e9
    s = Structure(units="nm")
    s.layer("lower", -6*h, -h)
    s.layer("upper", -h, 6*h)
    for name, eps in (("lower", 2), ("upper", 3)):
        s.material_eps(name, eps)
        s.polygon(name, name, [(-8, -8), (8, -8), (8, 8), (-8, 8)], layer=name)
    s.save(out / "issue282.json")

    # Exercise the converter's real layer/map/centering code with a fixed
    # in-memory response from the GDS reader, avoiding an optional dependency.
    points = [(-0.01, -0.01), (0.01, -0.01), (0.01, 0.01), (-0.01, 0.01)]
    polygons = [SimpleNamespace(layer=i, datatype=0, points=points) for i in (1, 2)]
    cell = SimpleNamespace(get_polygons=lambda **_: polygons)
    lib = SimpleNamespace(unit=1e-6, top_level=lambda: [cell])
    reader = SimpleNamespace(read_gds=lambda _: lib)
    common = {"units": "nm", "materials": {"dielectric": {"eps": 2}},
              "map": {"1/0": {"layer": "lower", "material": "dielectric"},
                      "2/0": {"layer": "upper", "material": "dielectric"}}}
    with patch.dict(sys.modules, {"gdstk": reader}):
        for name, stack, start in [
            ("converted_aligned", [("lower", 10), ("upper", 10)], -10),
            ("converted_offgrid", [("lower", 10), ("upper", 10)], -9),
            ("converted_unused", [("lower", 10), ("upper", 10), ("unused", 5)], -10),
            ("converted_above", [("lower", 10), ("upper", 10), ("above", 15)], -10),
            ("converted_below", [("below", 15), ("lower", 10), ("upper", 10)], -25),
        ]:
            convert("fixture.gds", dict(common, stack=stack, stack_z0=start),
                    center=False, log=lambda _: None).save(out / f"{name}.json")

    stack = Structure(units="um")
    stack.stack(-0.01, [("lower", 0.01), ("upper", 0.01)])
    stack.material_eps("dielectric", 2)
    for name in ("lower", "upper"):
        stack.polygon(name, "dielectric", points, layer=name)
    stack.save(out / "python_stack_um.json")


if __name__ == "__main__":
    main()
