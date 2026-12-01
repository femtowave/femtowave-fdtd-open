#!/usr/bin/env python3
"""Run the unchanged Example 5 Stage 2 judge and matched-build byte checks."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests/host"))
from o3_scene_gate import ANCHOR, AXIS, FILES, LEGACY, equal, layered_cases, pbc, simulate

GRIDS = {"X5G10": 10, "X5G5": 5, "X5G25": 2.5, "X5G125": 1.25}


def replay(root, job, candidate, baseline, fixtures, inputs, controls):
    dx = GRIDS[job]
    _, path, options, _, env = next(
        entry for entry in layered_cases(fixtures) if entry[0] == f"stage2-{dx}")
    command = pbc(path, options)
    axis_env = {**env, **AXIS}
    preflight, log = simulate(root, "preflight", candidate, command, env=axis_env)
    if "[z-interface-axis] anchored reused" not in log:
        raise AssertionError(f"{job}: default did not reuse the registered axis")
    explicit, _ = simulate(root, "explicit-axis", candidate, command + ANCHOR, env=axis_env)
    equal(preflight, explicit, ("z_axis.txt", "structure_material_column.txt"))
    if controls("axis", preflight / "z_axis.txt"):
        return 2

    main, _ = simulate(root, "main", baseline, command, env=env)
    legacy, _ = simulate(root, "legacy", candidate, command + LEGACY, env=env)
    result, log = simulate(root, "result", candidate, command, env=env)
    (root / "solver.log").write_text(log, encoding="utf-8")
    verdict = controls("point", root, inputs / "spectra.dat", job, str(dx), str(int(300 / dx)))

    layerless_args = pbc(fixtures / "stage2-original.json", options)
    old, _ = simulate(root, "layerless-main", baseline, layerless_args, env=env)
    new, _ = simulate(root, "layerless-default", candidate, layerless_args, env=env)
    files = (*FILES, "z_axis.txt")
    comparisons = (
        ("layered legacy", main, legacy),
        ("layered default", main, result),
        ("original layerless default", old, new),
    )
    for label, reference, observed in comparisons:
        try:
            equal(reference, observed, files)
            print(f"[OK] {job} {label} bytes equal main", flush=True)
        except AssertionError as error:
            print(f"[FAIL] {job} {label} bytes: {error}", file=sys.stderr)
            verdict = 1
    return verdict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grid", choices=(*GRIDS, "all"))
    for name in ("candidate", "baseline", "output", "archive", "inputs"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    root = args.output.resolve()
    inputs = args.inputs.resolve()
    fixtures = root / "fixtures"

    def controls(*command):
        rc = subprocess.run([sys.executable, inputs / "ex05_stage2_measure.py", *command]).returncode
        return rc if rc in (0, 1) else 2

    statuses = []
    try:
        subprocess.run([sys.executable, ROOT / "tests/host/o3_planner_inputs.py",
                        fixtures, "--stage2-archive", args.archive.resolve()], check=True)
        original = json.loads((inputs / "structure.json").read_bytes())
        material = ROOT / "materials/Au_JC1972_4P.json"
        original["materials"]["gold"]["file"] = Path(os.path.relpath(material, fixtures)).as_posix()
        (fixtures / "stage2-original.json").write_text(json.dumps(original), encoding="utf-8")
        jobs = GRIDS if args.grid == "all" else (args.grid,)
        for job in jobs:
            folder = root / job
            folder.mkdir()
            try:
                statuses.append(replay(folder, job, args.candidate.resolve(), args.baseline.resolve(),
                                       fixtures, inputs, controls))
            except AssertionError as error:
                print(f"[FAIL] {job}: {error}", file=sys.stderr)
                statuses.append(1)
            except (OSError, RuntimeError) as error:
                print(f"[VOID] {job}: {error}", file=sys.stderr)
                statuses.append(2)
        if args.grid == "all":
            if all((root / job / "metrics.json").is_file() for job in jobs):
                statuses.append(controls("sweep", root))
            else:
                print("[VOID] G2 requires all four fresh point metrics", file=sys.stderr)
                statuses.append(2)
        return 1 if 1 in statuses else max(statuses)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        print(f"[VOID] O3 Stage 2 setup: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
