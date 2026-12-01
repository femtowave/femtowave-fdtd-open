"""Check the registered thin-film runner with synthetic spectra and no solver."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUNNER = "examples/registered/02_thin_film_RTA/run.sh"
BASH = shutil.which("bash")

STUB = """#!/usr/bin/env bash
set -eu
while [ "$#" -gt 0 ] && [ "$1" != --dx-nm ]; do shift; done
[ "$#" -ge 2 ] || exit 2
case "$2" in
  20) cp "$FIXTURES/$FINE.dat" result_spectra.dat ;;
  40) if [ "$MISSING_COARSE" = 0 ]; then
        cp "$FIXTURES/shifted.dat" result_spectra.dat
      fi ;;
  *) exit 2 ;;
esac
"""

COARSE_REPORT = "dx = 40 nm: nfreq 500  20.000-40.000 THz  max|dR| = 4.000e-03"
FINE_REPORT = "dx = 20 nm: nfreq 500  20.000-40.000 THz  max|dR| = 4.000e-03"


def main():
    failed = False
    with tempfile.TemporaryDirectory(prefix="thin-film-") as tmp:
        fixtures = Path(tmp)
        reference = subprocess.check_output(
            [sys.executable, "tools/tmm.py", "spectrum", "--d-um", "2.4",
             "--drude", "11.68", "8.569993e13", "1.887530e13", "--n", "500"],
            cwd=ROOT,
        )
        (fixtures / "reference.dat").write_bytes(reference)
        shifted = np.loadtxt(fixtures / "reference.dat")
        shifted[:, 1] += 0.004
        shifted[:, 3] -= 0.004
        np.savetxt(fixtures / "shifted.dat", shifted, fmt="%.10e")
        stub = fixtures / "solver-stub"
        stub.write_text(STUB, encoding="ascii", newline="\n")
        stub.chmod(0o700)

        cases = (
            ("thin_film_missing_coarse", "a", "reference", "1", 2,
             "dx = 40 nm: CANNOT JUDGE:"),
            ("thin_film_invalid_selector", "z", "reference", "0", 2,
             "invalid part selector"),
            ("thin_film_coarse_report", "a", "reference", "0", 0, COARSE_REPORT),
            ("thin_film_fine_tolerance", "a", "shifted", "0", 1, FINE_REPORT),
        )
        for name, selector, fine, missing, expected, diagnostic in cases:
            env = dict(os.environ, FW=stub.as_posix(), PYTHON=Path(sys.executable).as_posix(),
                       OUT=name, FIXTURES=fixtures.as_posix(),
                       FINE=fine, MISSING_COARSE=missing)
            run = subprocess.run(
                [BASH, (ROOT / RUNNER).as_posix(), selector], cwd=fixtures,
                env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            )
            ok = run.returncode == expected and diagnostic in run.stdout
            if selector == "z":
                ok = ok and not (fixtures / name).exists()
            verdict = "OK" if ok else "FAIL"
            print(f"[{verdict}] {name} exit={run.returncode} expected={expected}")
            if not ok:
                print(run.stdout, end="")
                failed = True

        # Inject a single interpreter for the numerical checks and plot. Its plot
        # diagnostic must reach the user without changing a passing gate verdict.
        shim = fixtures / "python override"
        shim.write_text("""#!/bin/bash
printf '%s\\n' "${1##*/}" >> "$CALLS"
if [[ $1 == */plot.py ]]; then
    echo 'fixture plot error: bad input file' >&2
    exit 1
fi
exec "$REAL_PYTHON" "$@"
""", encoding="ascii", newline="\n")
        shim.chmod(0o700)
        calls = fixtures / "calls"
        env = dict(env, PYTHON=shim.as_posix(), REAL_PYTHON=Path(sys.executable).as_posix(),
                   CALLS=calls.as_posix(), OUT="plot-override", FINE="reference", MISSING_COARSE="0")
        run = subprocess.run([BASH, (ROOT / RUNNER).as_posix(), "a"], cwd=fixtures, env=env,
                             capture_output=True, text=True)
        ok = (run.returncode == 0 and "fixture plot error: bad input file" in run.stderr
              and "plot failed:" in run.stderr and COARSE_REPORT in run.stdout and calls.is_file()
              and calls.read_text().splitlines() == ["tmm.py", "tmm.py", "tmm.py", "plot.py"])
        print(f"[{'OK' if ok else 'FAIL'}] thin-film PYTHON override and optional plot diagnostic")
        if not ok:
            print(run.stdout + run.stderr, end="")
            failed = True

        env.update(PYTHON=(fixtures / "missing-python").as_posix(), OUT="missing-python-out")
        run = subprocess.run([BASH, (ROOT / RUNNER).as_posix(), "b"], cwd=fixtures, env=env,
                             capture_output=True, text=True)
        ok = (run.returncode == 2 and "Python interpreter unavailable:" in run.stderr
              and not (fixtures / "missing-python-out").exists())
        print(f"[{'OK' if ok else 'FAIL'}] thin-film missing interpreter creates no output")
        if not ok:
            print(run.stdout + run.stderr, end="")
            failed = True

        missing_driver = (fixtures / "missing CPU driver").as_posix()
        env.update(FW=missing_driver, OUT="missing-driver-out")
        run = subprocess.run([BASH, (ROOT / RUNNER).as_posix(), "b"], cwd=fixtures, env=env,
                             capture_output=True, text=True)
        ok = (run.returncode == 2 and missing_driver in run.stderr and "g++" in run.stderr
              and "docs/install.md#start-without-an-nvidia-gpu" in run.stderr
              and "tools/build_v1.sh" not in run.stdout + run.stderr
              and not (fixtures / "missing-driver-out").exists())
        print(f"[{'OK' if ok else 'FAIL'}] thin-film missing CPU driver gives CPU build instructions")
        if not ok:
            print(run.stdout + run.stderr, end="")
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
