#!/usr/bin/env python3
"""Run O3 host CLI and matched-build periodic byte comparisons."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
AXIS = {"FDTD_NU_AXIS_ONLY": "1", "CUDA_VISIBLE_DEVICES": "-1"}
FILES = ("adm_unitcell_spectra_complex.dat", "adm_unitcell_monitors_complex.dat")
ANCHOR = ["--z-interface-axis", "anchored"]
LEGACY = ["--z-interface-axis", "legacy"]
GRADED_STACK = "--dz-fine-nm 1 --z-grading-ratio 1.125".split()


def simulate(root, tag, binary, command, *, env=None, expected=()):
    output = root / tag
    output.mkdir()
    result = subprocess.run([binary, *command, "--output-dir", str(output)], cwd=output,
                            env={**os.environ, **(env or {})}, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (output / "solver.log").write_text(result.stdout, encoding="utf-8")
    if expected:
        if not result.returncode or not any(all(token.casefold() in line.casefold() for token in expected)
                                            for line in result.stdout.splitlines()):
            raise AssertionError(f"{tag}: missing refusal {expected}")
    elif result.returncode:
        raise RuntimeError(f"{tag}: solver exited {result.returncode}")
    return output, result.stdout


def equal(a, b, files):
    for name in files:
        if not (a / name).stat().st_size or (a / name).read_bytes() != (b / name).read_bytes():
            raise AssertionError(f"{a.name} vs {b.name}: differs in {name}")


def layered_cases(fixtures):
    count = 2 ** -29
    common = "--nmax 500 --nfreq 101 --map-enabled 0".split()
    stack = "--height-um .04 --nx 16 --ny 16 --dx-nm 2 --dy-nm 2 --dz-nm 2".split()
    dyadic = ["--height-um", str(16 * count * 1e6), "--nx", "8", "--ny", "12",
                         "--dx-nm", "5", "--dy-nm", "10", "--dz-nm", str(count * 1e9 * (9/8)**2),
                         "--pml-thickness", "24", "--src-from-pml", "4", "--src-to-mon", "20",
                         "--mon-to-obj", "20", "--dz-fine-nm", str(count * 1e9),
                         "--z-grading-ratio", "1.125", "--z-fine-pad", "2"]
    ex05 = ("--height-um .3 --fmin-thz 299.792458 --fmax-thz 749.481145 --nfreq 1201 "
            "--nmax 100000 --nmin-auto 100001 --auto-stop-enabled 1 --map-enabled 0 "
            "--checkpoint-every 100000").split()
    yield "ex07", ROOT / "examples/07_structure_file/structures/pbc_metasurface.json", (
        "--height-um .12 --nx 20 --ny 20 --dx-nm 20 --dy-nm 20 --dz-nm 5 "
        "--pml-thickness 24 --src-from-pml 4 --src-to-mon 20 --mon-to-obj 56 "
        "--fmin-thz 272.54 --fmax-thz 999.31".split() + common), True, {}
    yield "stage1", fixtures / "stage1.json", ex05 + (
        "--nx 120 --ny 120 --dx-nm 2.5 --dy-nm 2.5 --dz-nm 2.5 "
        "--pml-thickness 96 --src-from-pml 16 --src-to-mon 40 --mon-to-obj 80").split(), True, {
            "FDTD_AUTO_SHUTOFF": "1e-8"}
    for dx in (10, 5, 2.5, 1.25):
        n = int(300 / dx)
        yield f"stage2-{dx}", fixtures / "stage2.json", ex05 + (
            f"--nx {n} --ny {n} --dx-nm {dx} --dy-nm {dx} "
            "--dz-nm 5 --dz-fine-nm 1.25 --z-fine-pad 2 --z-grading-ratio 1.2 "
            "--pml-thickness 48 --src-from-pml 8 --src-to-mon 20 --mon-to-obj 40").split(), True, {
                "FDTD_AUTO_SHUTOFF": "1e-8"}
    yield "issue282", fixtures / "issue282.json", dyadic + common, True, {}
    for name in ("converted_aligned", "python_stack_um", "converted_offgrid"):
        yield name, fixtures / f"{name}.json", stack + common, name != "converted_offgrid", {}


def pbc(path, command):
    return ["--scene", "pbc", "--structure", str(path), *command]


def check_faces(log, path, reused):
    required = sum(len(pair) for pair in json.loads(path.read_text())["layers"].values())
    lines = [line for line in log.splitlines() if line.startswith('[z-interface-axis] layer=')]
    if len(lines) != required or f"[z-interface-axis] anchored {reused}" not in log:
        raise AssertionError(f"{path.name}: missing {reused} transcript or faces")
    return [int(re.search(r" zH=(\d+)", line)[1]) for line in lines]


def host(root, binary, base, fixtures):
    columns = ("z_axis.txt", "structure_material_column.txt")
    anchor = ["--z-interface-axis", "anchored", "--require-z-interface-alignment", "1"]
    legacy = LEGACY
    for name, path, options, reuse, env in layered_cases(fixtures):
        command = pbc(path, options)
        no_flag, default_log = simulate(root, name + "-default", binary, command, env={**env, **AXIS})
        explicit, _ = simulate(root, name + "-legacy", binary, command + legacy, env={**env, **AXIS})
        if "--dz-fine-nm" not in command:
            equal(no_flag, explicit, columns)
        if base is not None:
            baseline, _ = simulate(root, name + "-baseline", base, command, env={**env, **AXIS})
            equal(baseline, explicit, columns)
        resolved, log = simulate(root, name + "-anchored", binary, command + anchor, env={**env, **AXIS})
        faces = check_faces(log, path, "reused" if reuse else "rebuilt")
        if "--dz-fine-nm" in command:
            check_faces(default_log, path, "reused" if reuse else "rebuilt")
            equal(no_flag, resolved, columns)
        if reuse:
            equal(explicit, resolved, columns)
        if name == "issue282":
            forced, forced_log = simulate(root, "issue282-forced", binary, command + anchor,
                                          env={**AXIS, "FDTD_O3_FORCE_CONSTRUCTION": "1"})
            forced_faces = check_faces(forced_log, path, "rebuilt")
            for output, indices in ((resolved, faces), (forced, forced_faces)):
                data = [row.split() for row in (output / columns[1]).read_text().splitlines()
                        if not row.startswith("#")]
                ez = {int(row[0]): int(row[3]) for row in data}
                if [ez[k] for k in sorted(set(indices))] != [2, 3, 3]:
                    raise AssertionError("issue282: wrong Ez values at the three interfaces")
            equal(resolved, forced, columns)
            for hook, message in (("ORIGIN", "misses assigned zH plane"),
                                  ("SPACING", "primal interval")):
                simulate(root, "reverse-" + hook, binary, command + anchor,
                         env={**AXIS, f"FDTD_O3_BUG_{hook}": "1"}, expected=("FATAL:", message))
    stack_options = "--height-um .04 --nx 16 --ny 16 --dx-nm 2 --dy-nm 2 --dz-nm 2".split()
    for name, reason in (("unused", "unused"), ("above", "above simulated height"),
                         ("below", "below simulated height")):
        command = pbc(fixtures / f"converted_{name}.json", stack_options)
        command += ["--require-z-interface-alignment", "0"]
        for mode, flag in (("default", []), ("anchored", ANCHOR), ("legacy", LEGACY)):
            simulate(root, f"c4-{name}-{mode}-graded", binary, command + GRADED_STACK + flag,
                     env=AXIS, expected=("FATAL:", f'layer "{name}"', reason))
            if flag:
                simulate(root, f"c4-{name}-{mode}-uniform", binary, command + flag,
                         env=AXIS, expected=("FATAL:", f'layer "{name}"', reason))
    simulate(root, "offgrid-legacy-strict", binary,
             pbc(fixtures / "converted_offgrid.json",
                 "--height-um .04 --nx 16 --ny 16 --dx-nm 2 --dy-nm 2 --dz-nm 2".split() +
                 legacy + ["--require-z-interface-alignment", "1"]), env=AXIS,
             expected=("FATAL:", "not representable on a zH plane"))
    layered = pbc(fixtures / "converted_aligned.json",
                  "--height-um .016 --nx 16 --ny 16 --dx-nm 2 --dy-nm 2 --dz-nm 2".split())
    simulate(root, "reduced-height", binary, layered + legacy, env=AXIS,
             expected=("FATAL:", 'layer "lower"', "below simulated height"))

    for scene in ("openspace", "pbc-oblique"):
        simulate(root, f"unknown-{scene}", binary, ["--scene", scene, *anchor[:2]],
                 env=AXIS, expected=("unknown", "--z-interface-axis"))
    simulate(root, "invalid-mode", binary, ["--scene", "pbc", "--z-interface-axis", "other"],
             env=AXIS, expected=("FATAL:", "--z-interface-axis accepts"))
    substrate = json.loads((fixtures / "converted_aligned.json").read_text())
    substrate["layers"] = {"lower": [0, 10], "upper": [10, 20]}
    path = root / "substrate.json"
    path.write_text(json.dumps(substrate))
    for mode in ("anchored", "legacy"):
        _, log = simulate(root, f"substrate-{mode}", binary, pbc(path, (
            "--layout substrate --height-um .04 --nx 16 --ny 16 --dx-nm 2 --dy-nm 2 --dz-nm 2".split() +
            ["--z-interface-axis", mode])), env=AXIS)
        if "z-interface-axis: anchoring was not applied (--layout substrate)" not in log:
            raise AssertionError("layered substrate notice missing")
    plain = "--scene pbc --height-um .04 --nx 16 --ny 16 --dx-nm 2 --dy-nm 2 --dz-nm 2".split()
    disk = ROOT / "examples/07_structure_file/structures/pbc_disk.json"
    for tag, command, expected in (
            ("plain", plain, columns[:1]),
            ("layerless", pbc(disk, plain[2:]), columns)):
        reference, _ = simulate(root, tag + "-default", binary, command, env=AXIS)
        for mode in ("anchored", "legacy"):
            result, _ = simulate(root, f"{tag}-{mode}", binary, command +
                                 ["--z-interface-axis", mode], env=AXIS)
            equal(reference, result, expected)
    print("[OK] O3 host faces, reuse, input refusals and reverse controls")


def byte_runs(root, binary, base, fixtures):
    def compare(tag, command, env, anchored=False, files=FILES):
        candidate, _ = simulate(root, tag + "-default", binary, command, env=env)
        baseline, _ = simulate(root, tag + "-main", base, command, env=env)
        equal(baseline, candidate, files)
        if "--structure" in command:
            explicit, _ = simulate(root, tag + "-legacy", binary,
                                   command + ["--z-interface-axis", "legacy"], env=env)
            equal(baseline, explicit, files)
        if anchored:
            rebuilt, _ = simulate(root, tag + "-anchored", binary,
                                  command + ["--z-interface-axis", "anchored"], env=env)
            equal(baseline, rebuilt, files)
        print(f"[OK] O3 bytes {tag}", flush=True)

    for name, path, options, reuse, env in layered_cases(fixtures):
        # Stage 2 has its own per-grid acceptance and byte jobs.
        if not name.startswith("stage2-"):
            compare(name, pbc(path, options), env, anchored=reuse)
    defaults = ("--scene pbc --dx-nm 20 --dy-nm 20 --dz-nm 20 --pml-thickness 24 "
                "--src-from-pml 4 --src-to-mon 20 --mon-to-obj 56 --nfreq 500 --nmax 500").split()
    for tag, options in (("periodic", []), ("plrc", ["--disp", "plrc"])):
        compare(tag, defaults + options, {})
    disk = ROOT / "examples/07_structure_file/structures/pbc_disk.json"
    compare("layerless", pbc(disk, defaults[2:]), {})
    graded = ["--dz-fine-nm", "10"]
    compare("plain-graded", defaults + graded, {})
    compare("layerless-graded", pbc(disk, defaults[2:] + graded), {})
    compare("substrate", defaults + ["--layout", "substrate"], {},
            files=(*FILES, "substrate_flux.dat", "substrate_E2map.csv"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("host", "bytes"))
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--stage2-archive", type=Path)
    args = parser.parse_args()
    if args.mode == "bytes" and not args.base:
        parser.error("--base is required in bytes mode")
    output = args.output.resolve()
    output.mkdir(parents=True)
    fixtures = output / "fixtures"
    generator = [sys.executable, ROOT / "tests/host/o3_planner_inputs.py", fixtures]
    if args.stage2_archive:
        generator += ["--stage2-archive", args.stage2_archive.resolve()]
    try:
        subprocess.run(generator, check=True)
        runner = host if args.mode == "host" else byte_runs
        runner(output, args.binary.resolve(), args.base.resolve() if args.base else None, fixtures)
        return 0
    except AssertionError as error:
        print(f"[FAIL] {args.mode}: {error}", file=sys.stderr)
        return 1
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"[VOID] {args.mode}: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
