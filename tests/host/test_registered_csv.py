"""Check host example CSV errors and their original numerical gates."""

import argparse
import csv
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

EXAMPLES = Path(__file__).resolve().parents[2] / "examples" / "registered"
FULL_DEVICE = Path("/dev/full")
PLOT_SKIPPED = "(plot skipped: needs python3, numpy and matplotlib)"


def require(condition, message):
    if not condition:
        raise SystemExit(f"[FAIL] {message}")


def check_error(result, path, operation):
    require(result.returncode == 2, f"{path.name}: expected exit 2, got {result.returncode}\n"
            f"{result.stdout}{result.stderr}")
    require(f"Cannot {operation} {path}" in result.stderr,
            f"{path.name}: missing {operation} diagnostic in stderr\n{result.stderr}")


def check_csv(path, rows_expected, columns):
    try:
        with path.open(newline="") as stream:
            require(stream.readline().startswith("# "), f"{path.name}: missing header")
            rows = list(csv.reader(stream, strict=True))
        require(len(rows) == rows_expected, f"{path.name}: expected {rows_expected} rows, got {len(rows)}")
        for row in rows:
            require(len(row) == columns, f"{path.name}: expected {columns} columns")
            if path.name == "sweep.csv":
                require(row[1] in {"TE0", "TM0"}, f"{path.name}: invalid mode")
                row = row[:1] + row[2:]
            require(all(math.isfinite(float(value)) for value in row), f"{path.name}: nonfinite data")
    except (OSError, csv.Error, ValueError):
        require(False, f"{path.name}: unreadable or invalid CSV")
    print(f"[OK] {path.name}: {len(rows)} parseable rows")


def exercise(root, example, program, prefix, outputs, png):
    runner = EXAMPLES / example / "run.sh"
    env = dict(os.environ, PATH=f"{root}{os.pathsep}{os.environ['PATH']}")
    for name, _, _ in outputs:
        blocked = root / f"blocked-{name}"
        path = blocked / name
        path.mkdir(parents=True)
        result = subprocess.run(["bash", runner], env=dict(env, OUT=str(blocked)),
                                capture_output=True, text=True)
        check_error(result, path, "open")
        require(not (blocked / "plot-called").exists(), f"{name}: runner invoked plotting after failure")
        result = subprocess.run([blocked / program, blocked], capture_output=True, text=True)
        check_error(result, path, "open")
        print(f"[OK] {name}: directory collision, executable and runner exit 2, plotting skipped")

        # The CSV opens successfully, but a write or buffered flush fails with ENOSPC.
        failing = root / f"write-failure-{name}"
        failing.mkdir()
        path = failing / name
        path.symlink_to(FULL_DEVICE)
        result = subprocess.run([blocked / program, failing], capture_output=True, text=True)
        check_error(result, path, "write")
        print(f"[OK] {name}: write failure, executable exits 2")

    fresh = root / program
    result = subprocess.run(["bash", runner], env=dict(os.environ, OUT=str(fresh)),
                            capture_output=True, text=True)
    require(result.returncode == 0, f"{program}: expected exit 0, got {result.returncode}\n"
            f"{result.stdout}{result.stderr}")
    require((fresh / png).is_file(), f"{program}: runner did not write {png}")
    checks = re.findall(r"^\s*ok\s+(" + prefix + r"[1-5])\b.*$", result.stdout, re.MULTILINE)
    require(sorted(checks) == [f"{prefix}{i}" for i in range(1, 6)],
            f"{program}: expected five passing numerical checks, got {checks}")
    for line in result.stdout.splitlines():
        if line.lstrip().startswith("ok "):
            print(f"[OK] {line.split(maxsplit=1)[1]}")
    for name, rows, columns in outputs:
        check_csv(fresh / name, rows, columns)


def check_plotting(root):
    fixtures = root / "fixtures"
    fixtures.mkdir()
    solver = root / "fixture-solver"
    solver.write_text('#!/usr/bin/env bash\ncp -R "$CSV_FIXTURES/." "$1" || exit 2\nexit "$SOLVER_EXIT"\n')
    compiler = root / "fixture-compiler"
    compiler.write_text('#!/usr/bin/env bash\ncp "$FIXTURE_SOLVER" "${@: -1}" && chmod +x "${@: -1}"\n')
    compiler.chmod(0o755)

    def run(example, dest, solver_exit, unreadable, png, **overrides):
        out = root / dest
        env = dict(os.environ, OUT=str(out), CXX=str(compiler),
                   FIXTURE_SOLVER=str(solver), CSV_FIXTURES=str(fixtures),
                   SOLVER_EXIT=str(solver_exit), LC_ALL="C")
        env.update(overrides)
        result = subprocess.run(["bash", EXAMPLES / example / "run.sh"], env=env,
                                capture_output=True, text=True)
        skipped = bool(overrides)
        expected = solver_exit if skipped else 1
        require(result.returncode == expected, f"{dest}: expected exit {expected}, got {result.returncode}\n"
                f"{result.stdout}{result.stderr}")
        skip_messages = [line.strip() for line in result.stdout.splitlines() if line.strip() == PLOT_SKIPPED]
        require(len(skip_messages) == int(skipped), f"{dest}: unexpected skip message count\n{result.stdout}")
        failures = [line for line in result.stderr.splitlines() if line.startswith("[FAIL]")]
        require(len(failures) == len(unreadable), f"{dest}: unexpected diagnostics: {result.stderr}")
        for name, reason in unreadable:
            prefix = f"[FAIL] {out / name} "
            require(any(line.startswith(prefix) and reason in line[len(prefix):] for line in failures),
                    f"{dest}: missing CSV diagnostic for {name}: {result.stderr}")
        if png is None:
            require(not list(out.glob("*.png")), f"{dest}: unexpectedly wrote a plot")
            return 0
        plot = out / png
        require(plot.is_file(), f"{dest}: missing plot {png}: {result.stderr}")
        png_header = plot.read_bytes()[:24]
        require(png_header[:8] == b"\x89PNG\r\n\x1a\n", f"{dest}: expected PNG data")
        return int.from_bytes(png_header[16:20], "big")

    phase = "09_thermo_optic_phase_shifter"
    bend = "11_waveguide_bend"
    phase_sweep = fixtures / "sweep.csv"
    phase_sweep.write_text("# sweep\n0.40,TE0,2.4,1e-4,0,0,0.6,7750\n"
                           "0.40,TM0,1.8,5e-5,0,0,0.3,15500\n")
    sweep = fixtures / "bend_sweep.csv"
    fields = fixtures / "fields_R5.csv"
    sweep_csv = "# sweep\n3,2.4,0.04,0.05,0,0\n5,2.4,0.01,0.02,0,0\n"
    fields_csv = "# fields\n0,0,0.1,0.2\n1,0,0.2,0.3\n"
    sweep.write_text(sweep_csv)
    fields.write_text(fields_csv)
    run(phase, "phase-failed-numerical-check", 1, [], "phase_shifter_example.png")
    full_width = run(bend, "bend-failed-numerical-check", 1, [], "bend_example.png")
    print("[OK] plotting: both examples write a PNG after a failed numerical check and exit 1")

    # Keep just the commands the runners and fixture scripts need, so python3 is absent.
    shell_only = root / "shell-only"
    shell_only.mkdir()
    for command in ("bash", "chmod", "cp", "dirname", "mkdir"):
        executable = shutil.which(command)
        require(executable is not None, f"missing fixture command: {command}")
        (shell_only / command).symlink_to(executable)

    # Block one import at a time in the real plotter subprocess.
    dependency_envs = {"python3": {"PATH": str(shell_only)}}
    pythonpath = os.environ.get("PYTHONPATH")
    for module in ("numpy", "matplotlib"):
        imports = root / f"without-{module}"
        imports.mkdir()
        (imports / "sitecustomize.py").write_text(
            "import sys\n"
            "class MissingDependency:\n"
            "    def find_spec(self, fullname, path=None, target=None):\n"
            f"        if fullname == {module!r}:\n"
            "            raise ModuleNotFoundError(fullname, name=fullname)\n"
            "sys.meta_path.insert(0, MissingDependency())\n", encoding="ascii")
        dependency_envs[module] = {
            "PYTHONPATH": os.pathsep.join((str(imports), pythonpath)) if pythonpath else str(imports),
        }

    for dependency, overrides in dependency_envs.items():
        for example in (phase, bend):
            for status in (0, 1):
                run(example, f"{example}-without-{dependency}-{status}", status, [], None, **overrides)
        print(f"[OK] plotting: missing {dependency} skips plotting and preserves exits 0 and 1 in both examples")

    sweep.unlink()
    sweep.mkdir()
    fields_width = run(bend, "unreadable-sweep", 0, [(sweep.name, "Is a directory")], "bend_example.png")
    sweep.rmdir()
    sweep.write_text(sweep_csv)
    fields.write_text("invalid,data\n")
    sweep_width = run(bend, "invalid-fields", 0, [(fields.name, "could not convert")], "bend_example.png")
    require(abs(2 * fields_width - full_width) <= 1 and fields_width == sweep_width,
            "bend: expected only the readable panel in each partial plot")
    sweep.unlink()
    sweep.mkdir()
    run(bend, "both-bend-inputs-invalid", 0,
        [(sweep.name, "Is a directory"), (fields.name, "could not convert")], None)

    phase_sweep.unlink()
    phase_sweep.mkdir()
    run(phase, "unreadable-phase-sweep", 0,
        [("sweep.csv", "Is a directory")], None)
    print("[OK] plotting: partial CSV failures keep the readable panel, unreadable inputs report [FAIL] and exit 1")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plotting-only", action="store_true",
                        help="run the plot regressions with stubbed solver output")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="registered-csv-") as tmp:
        root = Path(tmp)
        check_plotting(root)
        if args.plotting_only:
            raise SystemExit(0)
        require(FULL_DEVICE.is_char_device(), "write-failure checks require the /dev/full character device")
        # Record plotting requests without importing optional plot dependencies.
        plot_stub = root / "python3"
        plot_stub.write_text('#!/bin/sh\n: > "$2/plot-called"\n')
        plot_stub.chmod(0o755)
        exercise(root, "09_thermo_optic_phase_shifter", "phase_shifter", "T",
                 [("sweep.csv", 10, 8)], "phase_shifter_example.png")
        exercise(root, "11_waveguide_bend", "bend_modes", "B",
                 [("bend_sweep.csv", 5, 6), ("fields_R5.csv", 200 * 120, 4)], "bend_example.png")
