#!/usr/bin/env python3
"""Assess retained raw-pulse normalization, independently of Mie accuracy.

Registered method: direct exp(-i*omega*n*dt), extended-precision trig and
summation, versus actual GPU snc. kappa=sum(abs(p))/abs(DFT(p)). Compare the
pre-narrowing waveform, actual device samples and their worst-case absolute
quantization bound. This measures finite-history source normalization only;
it is not a spatial convergence or propagated incident-field accuracy test.
"""
import argparse
import json
from pathlib import Path
import re
import numpy as np

# Fixed BEFORE I193V1: each relative amplitude/power/error budget <= 0.001.
# This source-only allocation is smaller than the unchanged 0.009 Mie gates.
BUDGET = 0.001


def measure(source, pulse, dt, real_bytes):
    source = np.atleast_2d(source)
    pulse = np.atleast_2d(pulse)
    if source.shape[1] != 7 or pulse.shape[1] != 3:
        raise ValueError("wrong diagnostic columns")
    if not np.isfinite(source).all() or not np.isfinite(pulse).all():
        raise ValueError("nonfinite diagnostic")
    if not (dt > 0 and np.isfinite(dt)) or real_bytes not in (4, 8):
        raise ValueError("invalid source metadata")
    if not np.array_equal(pulse[:, 0], np.arange(1, len(pulse) + 1)):
        raise ValueError("incomplete pulse history")
    if (source[:, :2] <= 0).any() or np.any(np.diff(source[:, 0]) <= 0):
        raise ValueError("invalid wavelength/frequency table")
    ld = np.longdouble
    n = pulse[:, 0].astype(ld)
    actual = pulse[:, 1].astype(ld)
    ideal = pulse[:, 2].astype(ld)
    # Exact zero samples contribute nothing; avoiding their trig evaluation
    # speeds the check without truncating any nonzero tail.
    active = (actual != 0) | (ideal != 0)
    n, actual, ideal = n[active], actual[active], ideal[active]
    l1 = np.sum(np.abs(actual), dtype=ld)
    qbound = np.sum(np.abs(actual - ideal), dtype=ld)
    eps = np.finfo(np.float32 if real_bytes == 4 else np.float64).eps
    rows = []
    for lam, omega, re, im, power, wr, wi in source:
        theta = -ld(omega) * ld(dt) * n
        cs, sn = np.cos(theta), np.sin(theta)
        ar = np.sum(actual * cs, dtype=ld)
        ai = np.sum(actual * sn, dtype=ld)
        ir = np.sum(ideal * cs, dtype=ld)
        ii = np.sum(ideal * sn, dtype=ld)
        amag, imag = np.hypot(ar, ai), np.hypot(ir, ii)
        if amag == 0 or imag == 0 or power <= np.finfo(float).tiny:
            raise ValueError("zero, cancelled or clamped normalization")
        gpu_error = np.hypot(ld(re) - ar, ld(im) - ai) / amag
        quant_error = np.hypot(ar - ir, ai - ii) / imag
        power_error = abs(ld(power) / (ar*ar + ai*ai) - 1)
        expected_step = complex(float(np.cos(-ld(omega)*ld(dt))),
                                float(np.sin(-ld(omega)*ld(dt))))
        step_error = abs(complex(wr, wi) - expected_step)
        rows.append([lam, float(amag), float(imag), float(l1/amag),
                     float(eps*l1/amag), float(qbound/imag), float(quant_error),
                     float(gpu_error), float(power_error), float(step_error)])
    rows = np.asarray(rows)
    if not np.isfinite(rows).all():
        raise ValueError("nonfinite conditioning metric")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directory", type=Path)
    args = ap.parse_args()
    d = args.directory
    try:
        header = (d/"incident_source.dat").read_text().splitlines()[0]
        meta = dict(re.findall(r"(\w+)=([^ ]+)", header))
        src = np.loadtxt(d/"incident_source.dat")
        pulse = np.loadtxt(d/"incident_pulse.dat")
        if src.shape != (401, 7) or not np.array_equal(src[:, 0], np.linspace(4400, 8000, 401)):
            # Solver wavelength arithmetic can differ by a few ulps in nm.
            if src.shape != (401, 7) or not np.allclose(src[:, 0], np.linspace(4400, 8000, 401), rtol=0, atol=1e-9):
                raise ValueError("registered 4400..8000 nm / 401-row band missing")
        if len(pulse) != int(meta["steps"]):
            raise ValueError("step metadata mismatch")
        rows = measure(src, pulse, float(meta["dt_s"]), int(meta["real_bytes"]))
        np.savetxt(d/"incident_conditioning.dat", rows, fmt="%.17e",
                   header="lambda_nm abs_actual_ref abs_ideal_ref kappa eps_kappa quant_bound_rel quant_error_rel gpu_error_rel power_error_rel wstep_error_abs")
        maxima = dict(zip(["eps_kappa", "quant_bound_rel", "quant_error_rel", "gpu_error_rel", "power_error_rel"],
                          map(float, np.max(rows[:, 4:9], axis=0))))
        # wstep is a unit rotation, a separate absolute coefficient check.
        ok = all(x <= BUDGET for x in maxima.values()) and np.max(rows[:, 9]) <= BUDGET
        summary = dict(budget=BUDGET, frequencies=len(rows), steps=len(pulse),
                       abs_snc_min=float(rows[:, 1].min()), abs_snc_max=float(rows[:, 1].max()),
                       kappa_max=float(rows[:, 3].max()), **maxima,
                       longdouble_eps=float(np.finfo(np.longdouble).eps), passed=bool(ok))
        (d/"incident_conditioning.json").write_text(json.dumps(summary, indent=2)+"\n")
        print(json.dumps(summary, sort_keys=True))
        print(("[OK]" if ok else "[FAIL]") + " incident conditioning: retained per-frequency normalization, fixed 0.001 budgets")
        return 0 if ok else 1
    except (ValueError, OSError, KeyError) as exc:
        print("[VOID] incident conditioning: " + str(exc))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
