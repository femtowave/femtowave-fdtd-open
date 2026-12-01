#!/usr/bin/env python3
"""Run O3 film controls and then the registered negative and anchored runs."""
import argparse
import json
import math
import os
import re
from pathlib import Path
import subprocess
import sys

from o3_film_tmm_crosscheck import EPS_INF, WP, GAMMA
from o3_thin_film_compare import CONTROLS, SPECTRUM


ROOT = Path(__file__).resolve().parents[1]


def structure(out, lo, hi):
    out.write_text(json.dumps({
        "femtowave_structure": 1, "units": "nm",
        "layers": {"film": [lo, hi]},
        "materials": {"silver": {"drude": {
            "eps_inf": EPS_INF, "omega_p_rad_s": WP, "gamma_rad_s": GAMMA,
        }}},
        "objects": [{"name": "film", "shape": "polygon", "material": "silver", "layer": "film",
                     "vertices": [[-64, -64], [64, -64], [64, 64], [-64, 64]]}],
    }) + "\n", encoding="ascii")
    return out


def run(binary, output, options, *, steps, axis_only=False, reverse=False):
    output.mkdir()
    env = os.environ.copy()
    if axis_only:
        env.update(FDTD_NU_AXIS_ONLY="1", CUDA_VISIBLE_DEVICES="-1")
        env.pop("FDTD_O3_BUG_NO_FACE_SNAP", None)
        if reverse:
            env["FDTD_O3_BUG_NO_FACE_SNAP"] = "1"
    with (output / "solver.log").open("w", encoding="utf-8") as log:
        subprocess.run([binary, "--scene", "pbc", *options, "--nmax", str(steps),
                        "--output-dir", str(output)], cwd=output, env=env, stdout=log,
                       stderr=subprocess.STDOUT, check=True)


def inspect(output, thickness):
    lines = (output / "z_axis.txt").read_text().splitlines()
    dt, = (float(row.split()[2]) for row in lines if row.startswith("# dt "))
    primal = {int(row.split()[0]): float(row.split()[1]) for row in lines if not row.startswith("#")}
    columns = [list(map(int, row.split())) for row in
               (output / "structure_material_column.txt").read_text().splitlines()
               if not row.startswith("#")]
    # Ex/Ey sit at E planes and sample a full dual interval. For these film
    # cases the occupied E planes are bounded by the two adjacent H planes.
    dual_width = {int(row.split()[0]): float(row.split()[2]) for row in lines if not row.startswith("#")}
    if not (dt > 0 and math.isfinite(dt)):
        raise ValueError(f"{output.name}: invalid dt")
    filled = [k for k, ex, ey, _ in columns if ex == 1 and ey == 1]
    if (not filled or filled != list(range(filled[0], filled[-1] + 1)) or
            any(ex != ey for _, ex, ey, _ in columns)):
        raise ValueError(f"{output.name}: unexpected Ex/Ey material column")
    sampled = math.fsum(dual_width[k] for k in filled)
    if not math.isclose(sampled, thickness, abs_tol=1e-8, rel_tol=0):
        raise ValueError(f"{output.name}: Ex/Ey thickness {sampled:.17g} nm, expected {thickness} nm")
    layout, = (row.split()[1:] for row in lines if row.startswith("# Nz "))
    indices = dict(zip(layout[::2], map(int, layout[1::2])))
    z_h = {int(row.split()[0]): float(row.split()[4]) for row in lines if not row.startswith("#")}
    low_plane, high_plane = z_h[filled[0] - 1], z_h[filled[-1]]
    print(f"{output.name}: source/reflection clearances to sampled low face "
          f"{low_plane - z_h[indices['k_src']]:.9g}/{low_plane - z_h[indices['k_ref']]:.9g} nm, "
          f"transmission clearance to sampled high face {z_h[indices['k_trn']] - high_plane:.9g} nm",
          flush=True)
    print(f"{output.name}: dt={dt:.17g} s, {len(filled)} Ex/Ey samples, "
          f"sampled thickness={sampled:.17g} nm, primal range={min(primal.values()):.17g}"
          f"..{max(primal.values()):.17g} nm", flush=True)
    return dt


def check_face_snap(snapped, reverse):
    def read_faces(output):
        log = (output / "solver.log").read_text()
        faces = re.findall(r'^\[z-interface-axis\] layer="film" face_nm=([^ ]+) zH=(\d+) ',
                           log, flags=re.MULTILINE)
        columns = [list(map(int, row.split())) for row in
                   (output / "structure_material_column.txt").read_text().splitlines()
                   if not row.startswith("#")]
        ez = {k: mat for k, _, _, mat in columns}
        indices = [int(k) for _, k in faces]
        if ("[z-interface-axis] anchored rebuilt" not in log or
                [round(float(z), 12) for z, _ in faces] != [-9.625, 9.625] or
                any(k not in ez for k in indices)):
            raise AssertionError(f"{output.name}: missing the two reconstructed film faces")
        return indices, [ez[k] for k in indices], [row[:3] for row in columns]

    planes, materials, transverse = read_faces(snapped)
    reverse_planes, reverse_materials, reverse_transverse = read_faces(reverse)
    if (planes != reverse_planes or transverse != reverse_transverse or
            (snapped / "z_axis.txt").read_bytes() != (reverse / "z_axis.txt").read_bytes()):
        raise AssertionError("film face snap changed the reconstruction or Ex/Ey materials")
    print(f"film Ez at low/high zH planes {planes}: snapped={materials}, "
          f"reverse={reverse_materials}", flush=True)
    if materials != [1, 1] or reverse_materials != [0, 1]:
        raise AssertionError("expected inclusive silver on both faces and air/silver in reverse")
    print("[OK] O3 film Ez face snap and asymmetric reverse", flush=True)


def options(path, width, *, graded, anchored=False):
    height = ".08" if graded else ".0804"
    args = ["--structure", str(path), "--height-um", height,
            "--nx", "8", "--ny", "8", "--dx-nm", "8", "--dy-nm", "8", "--dz-nm", str(width),
            "--fmin-thz", "272.54", "--fmax-thz", "999.31", "--nfreq", "101",
            "--z-interface-axis", "anchored" if anchored else "legacy",
            "--require-z-interface-alignment", "1" if anchored else "0",
            "--auto-stop-enabled", "0", "--map-enabled", "0"]
    if graded:
        args += ["--dz-fine-nm", "2", "--z-grading-ratio", "1.189207115", "--z-fine-pad", "2"]
    for flag, nm in (("pml-thickness", 512), ("src-from-pml", 32),
                     ("src-to-mon", 160), ("mon-to-obj", 320)):
        cells = math.ceil(nm / width)
        args += [f"--{flag}", str(cells)]
        print(f"{path.stem} dz={width}: {flag}={cells * width:.9g} nm", flush=True)
    return args


def same_outputs(root, actual, expected, names):
    for name in names:
        reference = (root / expected / name).read_bytes()
        if not reference or (root / actual / name).read_bytes() != reference:
            raise AssertionError(f"{actual} vs {expected}: differs in {name}")


def without_axis_flag(options):
    index = options.index("--z-interface-axis")
    return options[:index] + options[index + 2:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--axis-only", action="store_true")
    parser.add_argument("--default-replay", action="store_true")
    parser.add_argument("--base", type=Path, help="pinned main for the legacy negative byte check")
    args = parser.parse_args()
    binary, root = args.binary.resolve(), args.output.resolve()
    root.mkdir(parents=True)
    aligned = structure(root / "aligned20.json", -10, 10)
    film = structure(root / "film19.json", -9.625, 9.625)
    shifted = structure(root / "shifted19.json", -8.5, 10.75)
    specs = ((aligned, 8, True), (film, .9625, False), (film, .48125, False),
             (shifted, .9625, False), (shifted, .48125, False))
    settings = {name: options(path, width, graded=graded) for name, (path, width, graded)
                in zip(CONTROLS, specs)}
    settings["legacy-negative"] = options(film, 8, graded=True)
    settings["anchored"] = options(film, 8, graded=True, anchored=True)
    if args.default_replay:
        settings["default"] = without_axis_flag(settings["anchored"])

    def judge(phase):
        return subprocess.run([sys.executable, ROOT / "tools/o3_thin_film_compare.py", phase, root],
                              check=False).returncode

    try:
        subprocess.run([sys.executable, ROOT / "tools/o3_film_tmm_crosscheck.py", root / "stack20.dat"],
                       check=True)
        dt = {}
        for name, command in settings.items():
            axis = root / f"{name}-axis"
            run(binary, axis, command, steps=1, axis_only=True)
            dt[name] = inspect(axis, 20 if name in ("graded20", "legacy-negative") else 19.25)
        reverse = root / "anchored-unsnapped-axis"
        run(binary, reverse, settings["anchored"], steps=1, axis_only=True, reverse=True)
        check_face_snap(root / "anchored-axis", reverse)
        if args.default_replay:
            same_outputs(root, "default-axis", "anchored-axis",
                         ("z_axis.txt", "structure_material_column.txt"))
        if args.axis_only:
            return 0
        duration = 40000 * dt["graded20"]
        for name in CONTROLS:
            for label, target in (("initial", duration), ("double", 2 * duration)):
                steps = round(target / dt[name])
                run(binary, root / f"{name}-{label}", settings[name], steps=steps)
        rc = judge("freeze")
        if rc:
            return rc
        results = []
        for name in ("legacy-negative", "anchored"):
            run(binary, root / name, settings[name], steps=round(2 * duration / dt[name]))
            results.append(judge(name))
        artifacts = ("z_axis.txt", SPECTRUM, "adm_unitcell_monitors_complex.dat")
        if args.base:
            run(args.base.resolve(), root / "legacy-main", without_axis_flag(settings["legacy-negative"]),
                steps=round(2 * duration / dt["legacy-negative"]))
            same_outputs(root, "legacy-negative", "legacy-main", artifacts)
            print("[OK] O3 film legacy bytes equal main")
        if args.default_replay:
            run(binary, root / "default", settings["default"], steps=round(2 * duration / dt["default"]))
            same_outputs(root, "default", "anchored", artifacts)
            print("[OK] O3 film default matches explicit anchored replay")
        return 1 if 1 in results else max(results)
    except AssertionError as error:
        print(f"[FAIL] film geometry or bytes: {error}", file=sys.stderr)
        return 1
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"[VOID] film execution: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
