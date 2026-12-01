"""Normal-incidence spectrum checks for a 2.4 um film at 20, 30 and 40 THz."""
from io import StringIO
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from analytic_tmm import tmm_slab


def spectrum(eps):
    return subprocess.run(
        [sys.executable, "tools/tmm.py", "spectrum", "--d-um", "2.4", "--eps", eps, "--n", "3"],
        capture_output=True, text=True,
    )


def zero_permittivity():
    result = spectrum("0")
    if result.returncode != 0:
        print(f"[FAIL] Zero-permittivity film: exit {result.returncode}, {result.stderr.strip()}")
        return False

    data = np.loadtxt(StringIO(result.stdout))
    frequencies = np.array([20, 30, 40])
    if data.shape != (3, 4) or not np.array_equal(data[:, 0], frequencies):
        print("[FAIL] Zero-permittivity film: expected three rows at 20, 30 and 40 THz")
        return False

    x = 2 * np.pi * frequencies * 1e12 * 2.4e-6 / 299792458.0
    expected_r = x**2 / (4 + x**2)
    expected_t = 4 / (4 + x**2)
    r, t = data[:, 1], data[:, 2]
    dr = np.max(np.abs(r - expected_r))
    dt = np.max(np.abs(t - expected_t))
    balance = np.max(np.abs(r + t - 1))
    ok = np.isfinite(data).all() and dr <= 1e-9 and dt <= 1e-9 and balance <= 1e-12
    status = "[OK]" if ok else "[FAIL]"
    print(f"{status} Zero-permittivity film: max |dR| {dr:.2e}, |dT| {dt:.2e}, |R+T-1| {balance:.2e}")
    return ok


def scalar_near_zero():
    f_hz = 30e12
    d_m = 2.4e-6
    x = 2 * np.pi * f_hz * d_m / 299792458.0
    expected_r = x**2 / (4 + x**2)
    expected_t = 4 / (4 + x**2)
    permittivities = (0, 1e-12, -1e-12, 1e-12j)
    scalar_results = []
    ok = True
    for eps in permittivities:
        r, t, a = tmm_slab(f_hz, eps, d_m)
        scalar_results.append((r, t, a))
        dr, dt = abs(r - expected_r), abs(t - expected_t)
        passed = np.isfinite((r, t, a)).all() and dr <= 2e-12 and dt <= 2e-12
        status = "[OK]" if passed else "[FAIL]"
        print(f"{status} Scalar eps={eps}: |dR| {dr:.2e}, |dT| {dt:.2e}")
        ok &= passed

    # A material sweep can use both formulas in one call.
    ordinary_eps = 2.25 + 0j
    scalar_results.append(tmm_slab(f_hz, ordinary_eps, d_m))
    mixed = tmm_slab(f_hz, np.array((*permittivities, ordinary_eps)), d_m)
    # Scalar and array complex exponentials can round differently.
    passed = np.allclose(mixed, np.transpose(scalar_results), rtol=0, atol=1e-14)
    print(f"{'[OK]' if passed else '[FAIL]'} Mixed-permittivity sweep agrees with scalar calls")
    return ok and passed


def nonfinite_spectrum():
    result = spectrum("nan")
    ok = result.returncode == 2 and not result.stdout and "non-finite" in result.stderr
    status = "[OK]" if ok else "[FAIL]"
    print(f"{status} Nonfinite spectrum rejection: exit {result.returncode}, "
          f"stdout bytes {len(result.stdout)}, {result.stderr.strip()}")
    return ok


if __name__ == "__main__":
    zero_ok = zero_permittivity()
    scalar_ok = scalar_near_zero()
    nonfinite_ok = nonfinite_spectrum()
    sys.exit(0 if zero_ok and scalar_ok and nonfinite_ok else 1)
