#!/usr/bin/env python3
"""Issue #285 regression for an oblique finite layer at its internal critical angle."""
from io import StringIO
from pathlib import Path
import subprocess
import sys

import numpy as np

TOOLS = Path(__file__).resolve().parents[2] / "tools"
sys.path.insert(0, str(TOOLS))
from tmm_oblique import C0, stack


def main():
    tolerance = 1e-12
    powers = ("R_s", "R_p", "T_s", "T_p")
    reflection = np.array([3 / 7, 3 / 67])
    exact = np.concatenate((reflection, 1 - reflection))
    maximum_error = 0.0
    maximum_imbalance = 0.0
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        for kp, critical_index in ((1.0, None), ([0.999999, 1.0, 1.000001, 0.5], 1)):
            result = stack([4, 1, 4], [1], C0, kp)
            values = np.array([result[key] for key in powers])
            assert np.isfinite(values).all(), values
            at_limit = values if critical_index is None else values[:, critical_index]
            error = np.max(np.abs(at_limit - exact))
            imbalance = np.max(np.abs(values[:2] + values[2:] - 1))
            assert error <= tolerance, (at_limit, exact, error)
            assert imbalance <= tolerance, imbalance
            maximum_error = max(maximum_error, error)
            maximum_imbalance = max(maximum_imbalance, imbalance)
    print(f"  API maximum exact-limit error {maximum_error:.3e}; maximum |R+T-1| {maximum_imbalance:.3e}")

    cli = [sys.executable, str(TOOLS / "tmm_oblique.py"), "spectrum"]
    wavelength = ["--lmin", "1000", "--lmax", "1000", "--n", "1"]
    result = subprocess.run(
        cli + ["--deg", "30.000000000000004", "--ambient", "4",
               "--layer", "100", "1", "--substrate", "4"] + wavelength,
        capture_output=True, text=True,
    )
    assert result.returncode == 0 and not result.stderr, (result.returncode, result.stderr)
    row = np.loadtxt(StringIO(result.stdout), ndmin=2)
    assert row.shape == (1, 12) and np.isfinite(row[:, 2:6]).all(), row
    print("  CLI power columns (Rs Rp Ts Tp): " + " ".join(f"{v:.10e}" for v in row[0, 2:6]))

    result = subprocess.run(
        cli + ["--deg", "90", "--ambient", "1", "--substrate", "4"] + wavelength,
        capture_output=True, text=True,
    )
    assert result.returncode == 1 and not result.stdout, (result.returncode, result.stdout)
    assert "undefined reflected or transmitted power at wavelength 1000 nm" in result.stderr, result.stderr
    print("  CLI zero incident normal flux: status 1, diagnostic, no spectrum")
    print("oblique TMM critical-angle checks passed")


if __name__ == "__main__":
    main()
