"""CLI regression for the registered spectra comparisons in Examples 14 and 15."""

from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "examples" / "registered"
EX14 = EXAMPLES / "14_doped_si_cylinders" / "compare.py"
EX15 = EXAMPLES / "15_pillars_on_glass" / "compare.py"
RCWA = ROOT / "tools" / "rcwa2d.py"


def check_mode(directory, label, comparator, args, header, grid, powers,
               over_tol, grid_name, offset_input, offsets):
    guard = directory / "reference_guard.py"
    guard.write_text("from pathlib import Path\nPath('reference_started').touch()\n",
                     encoding="ascii")
    reference_started = directory / "reference_started"
    reference_out = directory / "rcwa.dat"

    def check(label_suffix, expected, slot=None, changed_grid=grid,
              power_override=None, diagnostic=None):
        reference_started.unlink(missing_ok=True)
        reference_out.unlink(missing_ok=True)
        for name, rows in powers.items():
            coords = changed_grid if name == slot else grid
            values = power_override if name == slot and power_override is not None else rows
            contents = header + "".join(
                " ".join(map(str, (coordinate, *row))) + "\n"
                for coordinate, row in zip(coords, values)
            )
            (directory / name).write_text(contents, encoding="ascii")

        command = [sys.executable, str(comparator), *args]
        if comparator == EX15:
            command.extend([str(guard if expected == 2 else RCWA), reference_out.name])
        result = subprocess.run(command, cwd=directory, capture_output=True,
                                text=True, timeout=60)
        output = result.stdout + result.stderr
        marker = "CANNOT JUDGE" if expected == 2 else "[FAIL]" if expected == 1 else "[OK]"
        ok = (result.returncode == expected and marker in output
              and (diagnostic is None or diagnostic in output)
              and not reference_started.exists())
        status = "[OK]" if ok else "[FAIL]"
        print(f"{status} {label} {label_suffix}: exit {result.returncode} (expected {expected})")
        if not ok:
            print(output)
        return ok

    results = [check("clean", 0)]
    fail_slot, fail_values = over_tol
    results.append(check("power gate fails", 1, fail_slot, power_override=fail_values))
    for slot in powers:
        for bad in ("nan", "+inf", "-inf"):
            results.append(check(f"{slot} {bad}", 2, slot, (bad, 999),
                                 diagnostic=f"{slot}: non-finite {grid_name} grid"))
        results.append(check(f"{slot} finite mismatch", 2, slot, (grid[0], 999),
                             diagnostic=f"{grid_name} grids differ"))
    for offset, expected in zip(offsets, (0, 2)):
        results.append(check(f"{offset_input} offset {offset:g}", expected, offset_input,
                             (grid[0], grid[1] + offset),
                             diagnostic=f"{grid_name} grids differ" if expected == 2 else None))
    return results


def main():
    ref = ((.2, .7, .1),) * 2
    fine = ((.201, .7, .099),) * 2
    coarse = ((.21, .7, .09),) * 2
    tooth = ((.22, .7, .08),) * 2
    spectrum = ((.928380168165, .0716198318349), (.394802742008, .605197257992))

    def flux_shift(delta):
        return tuple((t - delta, r + delta) for t, r in spectrum)

    with TemporaryDirectory() as temp:
        work = Path(temp)
        results = check_mode(
            work, "Example 14 quick", EX14, ["--quick", "quick.dat", "ref.dat"],
            "", (20, 30), {"quick.dat": coarse, "ref.dat": ref},
            ("quick.dat", ((.26, .7, .04),) * 2), "frequency", "quick.dat", (5e-7, 2e-6),
        )
        results += check_mode(
            work, "Example 14 tooth-only", EX14, ["--tooth-only", "tooth.dat", "ref.dat"],
            "", (20, 30), {"tooth.dat": tooth, "ref.dat": ref},
            ("tooth.dat", fine), "frequency", "tooth.dat", (5e-7, 2e-6),
        )
        results += check_mode(
            work, "Example 14 full", EX14,
            ["fine.dat", "coarse.dat", "ref.dat", "--long", "long.dat", "--tooth", "tooth.dat"],
            "", (20, 30), {"fine.dat": fine, "coarse.dat": coarse, "ref.dat": ref,
                           "long.dat": coarse, "tooth.dat": tooth},
            ("long.dat", ((.212, .7, .088),) * 2), "frequency", "long.dat", (5e-10, 2e-9),
        )
        results += check_mode(
            work, "Example 15", EX15, ["fine.dat", "coarse.dat", "reverse.dat"],
            "lambda_nm T_total R_total\n", (500, 600),
            {"fine.dat": spectrum, "coarse.dat": flux_shift(.005), "reverse.dat": flux_shift(.02)},
            ("fine.dat", flux_shift(.02)), "wavelength", "coarse.dat", (5e-7, 2e-6),
        )
    ok = all(results)
    print(f"{'[OK]' if ok else '[FAIL]'} Example 14 and 15 spectral grid CLI: "
          f"{sum(results)}/{len(results)} cases passed")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
