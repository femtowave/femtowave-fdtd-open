#!/usr/bin/env python3
"""Cross-check the two O3 film references on the Example 18 frequency grid."""
import argparse
from pathlib import Path
import sys

import numpy as np

import analytic_tmm
import tmm
import tmm_oblique


EPS_INF = 9.04603
WP = 1.5779137936666154e16
GAMMA = 5.0e13
TOL = 1e-12


def slab(f_hz, thickness_nm):
    omega = 2 * np.pi * f_hz
    eps = EPS_INF - WP**2 / (omega * (omega + 1j * GAMMA))
    return np.asarray(analytic_tmm.tmm_slab(f_hz, eps, thickness_nm * 1e-9))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stack_table", type=Path, help="write independent reference rows here")
    parser.add_argument("--estimate", nargs=2, type=float, metavar=("TRUE_NM", "FILLED_NM"))
    args = parser.parse_args()
    f_hz = np.linspace(272.54, 999.31, 101) * 1e12
    omega = 2 * np.pi * f_hz
    eps = EPS_INF - WP**2 / (omega * (omega + 1j * GAMMA))
    if not np.all(eps.imag > 0):
        print("CANNOT JUDGE: nonpassive reference", file=sys.stderr)
        return 2
    try:
        ref = tmm_oblique.stack([1, eps, 1], [20e-9], omega, 0, include_absorption=True)
        stack = np.asarray([ref[field + "_s"] for field in "RTA"])
        normal = slab(f_hz, 20)
        if stack.shape != (3, 101) or normal.shape != stack.shape:
            raise ValueError("reference shape differs from 3 x 101")
        if not (np.isfinite(stack).all() and np.isfinite(normal).all()):
            raise ValueError("nonfinite reference")
        np.savetxt(args.stack_table, np.column_stack([f_hz / 1e12, stack.T]), fmt="%.17g",
                   header="freq_THz R T A")
        cli = tmm.main(["compare", str(args.stack_table), "--d-um", "0.02", "--drude",
                        str(EPS_INF), str(WP), str(GAMMA), "--tol", str(TOL)])
        errors = np.max(np.abs(stack - normal), axis=1)
        print("raw max absolute R/T/A differences:", *(f"{d:.9e}" for d in errors))
        if args.estimate:
            true, filled = args.estimate
            if not (np.isfinite(args.estimate).all() and true > 0 and filled > 0):
                raise ValueError("invalid true or filled thickness")
            diff = np.abs(slab(f_hz, filled) - slab(f_hz, true))
            if not np.isfinite(diff).all():
                raise ValueError("nonfinite thickness estimate")
            peak = np.argmax(diff, axis=1)
            for i, field in enumerate("RTA"):
                print(f"{true:.17g} -> {filled:.17g} nm max |delta {field}| "
                      f"{diff[i, peak[i]]:.9e} at {f_hz[peak[i]] / 1e12:.9g} THz")
        if cli == 2:
            return 2
        return int(cli != 0 or np.any(errors > TOL))
    except (OSError, ValueError, FloatingPointError) as error:
        print("CANNOT JUDGE:", error, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
