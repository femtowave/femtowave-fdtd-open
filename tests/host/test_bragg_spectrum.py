"""Exercise the Bragg mirror reference CLI with host-only spectrum fixtures."""
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

REFERENCE = Path(__file__).resolve().parents[2] / "examples/registered/03_bragg_mirror/reference.py"
GATE = "bragg_single_frequency_spectrum"
TOLERANCE = 1e-9
HEADER = "# femtowave pbc-oblique\n"
ROW = "0.08726646259971647 72 72 0 0.96 0.04 1 1\n"
SECOND_ROW = "0.1 62.83185307179586 62.83185307179586 0 0.96 0.04 1 1\n"


def spectrum(directory, label, rows):
    fixture = directory / f"{label}.dat"
    fixture.write_text(HEADER + rows, encoding="utf-8", newline="\n")
    return subprocess.run(
        [sys.executable, "-B", str(REFERENCE), "spectrum", fixture.name],
        cwd=directory, capture_output=True, text=True,
    )


def data_lines(output):
    return [line for line in output.splitlines() if line.strip() and not line.startswith("#")]


def check(directory):
    single = spectrum(directory, "single", ROW)
    assert single.returncode == 0, f"single row exited {single.returncode}: {single.stderr.strip().splitlines()[-1:]}"
    control = spectrum(directory, "control", ROW + SECOND_ROW)
    assert control.returncode == 0, f"two-row control exited {control.returncode}"
    single_rows, control_rows = data_lines(single.stdout), data_lines(control.stdout)
    assert len(single_rows) == 1 and len(control_rows) == 2, "unexpected output row counts"
    assert single_rows[0] == control_rows[0], "single row differs from the first control row"
    values = tuple(map(float, single_rows[0].split()))
    assert len(values) == 6 and all(map(math.isfinite, values)), "expected six finite columns"
    discrete_sum, continuous_sum = sum(values[2:4]), sum(values[4:6])
    assert abs(discrete_sum - 1) <= TOLERANCE, f"discrete R+T = {discrete_sum:.12f}"
    assert abs(continuous_sum - 1) <= TOLERANCE, f"continuous R+T = {continuous_sum:.12f}"

    invalid_statuses = []
    for label, omega in (("empty", None), ("nan", "nan"), ("infinite", "inf"), ("zero", "0"), ("negative", "-0.1")):
        rows = "" if omega is None else ROW.replace(ROW.split()[0], omega, 1)
        result = spectrum(directory, label, rows)
        assert result.returncode != 0, f"{label}: invalid input succeeded"
        assert not result.stdout, f"{label}: invalid input produced a spectrum"
        assert "Traceback" not in result.stderr, f"{label}: unexpected traceback"
        assert "finite, positive frequencies" in result.stderr, f"{label}: missing frequency diagnostic"
        invalid_statuses.append(f"{label}={result.returncode}")

    print(f"[OK] {GATE}")
    print(f"  1 data row equals first of 2 control rows: {single_rows[0]}")
    print(f"  R+T at output precision: discrete={discrete_sum:.12f}, continuous={continuous_sum:.12f}")
    print(f"  Invalid fixture exit statuses (diagnostic, no traceback): {', '.join(invalid_statuses)}")


if __name__ == "__main__":
    try:
        with TemporaryDirectory() as directory:
            check(Path(directory))
    except (AssertionError, ValueError) as exc:
        print(f"[FAIL] {GATE}: {exc}")
        sys.exit(1)
