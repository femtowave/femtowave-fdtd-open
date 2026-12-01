#!/usr/bin/env python3
"""Compare two broadband sphere spectra against the same-material Mie solution.

The files use open-space columns: wavelength_nm, Qext, Qabs, Qsca. The
baseline and candidate must have identical wavelength samples. Choose the
gate before a solver experiment; the example thresholds reproduce the
registered U21 refinement trial and are not a general accuracy guarantee.

Two profiles:
  rms-only (default)  RMS, tail and optional symmetry gates. Peak heights and
                      FWHMs are printed but do not take part in the verdict.
  resonance           adds, for EXT and SCA, the peak-height error and the FWHM
                      error against the same-material Mie reference: each must be
                      strictly smaller for the candidate than for the baseline and
                      at most --max-peak-error-ratio / --max-fwhm-error-ratio times
                      the baseline error. Optional absolute limits
                      (--max-peak-error, --max-fwhm-error, both fractions of the
                      Mie value) are separate gates. A nonfinite or unbracketed
                      FWHM in the band gives CANNOT JUDGE.

Exit codes: 0 PASS, 1 FAIL, 2 CANNOT JUDGE (invalid input or unmeasurable width).

Example:
  python3 tools/mie_band_metrics.py coarse.dat fine.dat --radius-nm 20 \
    --drude 9.04603 1.5779137936666154e16 5.0e13 \
    --band 350 470 --tail 700 900 --max-rms-ratio 0.8 \
    --max-tail-regression 0.01
  add --profile resonance --max-peak-error-ratio R --max-fwhm-error-ratio R
"""

import argparse
import pathlib
import sys

import numpy as np

from mie import C0, drude_eps, eps_from_json, mie_spectrum


def load_spectrum(path):
    data = np.loadtxt(path, comments="#", ndmin=2)
    if data.ndim != 2 or data.shape[1] != 4 or data.shape[0] < 3:
        raise ValueError(f"{path}: expected at least three rows and four columns")
    if not np.isfinite(data).all() or np.any(data[:, 0] <= 0):
        raise ValueError(f"{path}: non-finite values or nonpositive wavelength")
    if not np.all(np.diff(data[:, 0]) > 0):
        raise ValueError(f"{path}: wavelengths must increase strictly")
    return data


def fwhm(x, y):
    """Interpolated width around the global band maximum, or NaN if unbracketed."""
    k = int(np.argmax(y))
    half = y[k] / 2.0
    left = np.flatnonzero(y[:k] < half)
    right = np.flatnonzero(y[k + 1:] < half)
    if not len(left) or not len(right):
        return float("nan")
    i, j = int(left[-1]), int(k + 1 + right[0])
    l = x[i] + (half - y[i]) * (x[i + 1] - x[i]) / (y[i + 1] - y[i])
    r = x[j - 1] + (half - y[j - 1]) * (x[j] - x[j - 1]) / (y[j] - y[j - 1])
    return float(r - l)


def compare(baseline, candidate, reference, band, tail, max_rms_ratio,
            max_tail_regression, symmetry=None, max_symmetry_error=None,
            resonance=None):
    """Return channel metrics and gate results; all errors scale by Mie band peak.

    resonance=None is the RMS-only profile. Otherwise it is a dict with the
    required keys max_peak_error_ratio and max_fwhm_error_ratio and the optional
    keys max_peak_error and max_fwhm_error; the peak and FWHM gates are then
    added. A gate that cannot be evaluated (nonfinite FWHM) is None.
    """
    if baseline.shape != candidate.shape or not np.array_equal(baseline[:, 0], candidate[:, 0]):
        raise ValueError("baseline and candidate wavelength grids differ")
    if symmetry is not None and (symmetry.shape != baseline.shape or
                                 not np.array_equal(symmetry[:, 0], baseline[:, 0])):
        raise ValueError("symmetry and baseline wavelength grids differ")
    if np.count_nonzero(band) < 3 or np.count_nonzero(tail) < 3:
        raise ValueError("band and tail each need at least three samples")
    if not (0 <= max_rms_ratio < 1 and max_tail_regression >= 0):
        raise ValueError("invalid gate parameters")
    if symmetry is not None and (max_symmetry_error is None or max_symmetry_error < 0):
        raise ValueError("symmetry gate is required when a symmetry file is provided")
    if resonance is not None:
        resonance = dict(resonance)
        for key in ("max_peak_error_ratio", "max_fwhm_error_ratio"):
            value = resonance.get(key)
            if value is None or not 0 <= value <= 1:
                raise ValueError(f"resonance profile needs {key} in [0, 1]")
        for key in ("max_peak_error", "max_fwhm_error"):
            value = resonance.get(key)
            if value is not None and not value >= 0:
                raise ValueError(f"{key} must be nonnegative")

    results = {}
    gate_rms = gate_tail = gate_symmetry = True
    for name, col, exact in (("EXT", 1, reference[0]), ("SCA", 3, reference[1])):
        scale = float(np.max(exact[band]))
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(f"{name}: Mie band peak must be finite and positive")
        b, c = baseline[:, col], candidate[:, col]
        rms_b = float(np.sqrt(np.mean((b[band] - exact[band]) ** 2)) / scale)
        rms_c = float(np.sqrt(np.mean((c[band] - exact[band]) ** 2)) / scale)
        tail_b = float(np.max(np.abs(b[tail] - exact[tail])) / scale)
        tail_c = float(np.max(np.abs(c[tail] - exact[tail])) / scale)
        sym_err = (float(np.max(np.abs(symmetry[:, col] - b)) / scale)
                   if symmetry is not None else None)
        gate_rms &= rms_b > 0 and rms_c <= max_rms_ratio * rms_b
        gate_tail &= tail_c <= tail_b + max_tail_regression
        if sym_err is not None:
            gate_symmetry &= sym_err <= max_symmetry_error
        results[name] = {
            "rms_baseline": rms_b, "rms_candidate": rms_c,
            "rms_ratio": rms_c / rms_b if rms_b else float("nan"),
            "tail_baseline": tail_b, "tail_candidate": tail_c,
            "symmetry_error": sym_err,
            "peak_mie": float(np.max(exact[band])),
            "peak_baseline": float(np.max(b[band])),
            "peak_candidate": float(np.max(c[band])),
            "fwhm_mie_nm": fwhm(baseline[band, 0], exact[band]),
            "fwhm_baseline_nm": fwhm(baseline[band, 0], b[band]),
            "fwhm_candidate_nm": fwhm(baseline[band, 0], c[band]),
        }
    gates = {"RMS_IMPROVEMENT": gate_rms, "TAIL": gate_tail,
             "SYMMETRY": gate_symmetry}
    if resonance is not None:
        gates.update(resonance_gates(results, resonance))
    return results, gates


def _improves(err_b, err_c, ratio):
    return bool(err_c < err_b and err_c <= ratio * err_b)


def resonance_gates(results, limits):
    """Peak-height and FWHM gates for EXT and SCA; None where width is unmeasurable."""
    gates = {"PEAK_IMPROVEMENT": True, "FWHM_IMPROVEMENT": True}
    if limits.get("max_peak_error") is not None:
        gates["PEAK_ABSOLUTE"] = True
    if limits.get("max_fwhm_error") is not None:
        gates["FWHM_ABSOLUTE"] = True
    for m in results.values():
        mie = m["peak_mie"]
        m["peak_error_baseline"] = abs(m["peak_baseline"] - mie) / mie
        m["peak_error_candidate"] = abs(m["peak_candidate"] - mie) / mie
        gates["PEAK_IMPROVEMENT"] &= _improves(m["peak_error_baseline"],
                                               m["peak_error_candidate"],
                                               limits["max_peak_error_ratio"])
        if "PEAK_ABSOLUTE" in gates:
            gates["PEAK_ABSOLUTE"] &= m["peak_error_candidate"] <= limits["max_peak_error"]
        widths = (m["fwhm_mie_nm"], m["fwhm_baseline_nm"], m["fwhm_candidate_nm"])
        if not all(np.isfinite(w) for w in widths) or widths[0] <= 0:
            m["fwhm_error_baseline"] = m["fwhm_error_candidate"] = float("nan")
            for key in ("FWHM_IMPROVEMENT", "FWHM_ABSOLUTE"):
                if key in gates:
                    gates[key] = None
            continue
        m["fwhm_error_baseline"] = abs(widths[1] - widths[0]) / widths[0]
        m["fwhm_error_candidate"] = abs(widths[2] - widths[0]) / widths[0]
        if gates["FWHM_IMPROVEMENT"] is not None:
            gates["FWHM_IMPROVEMENT"] &= _improves(m["fwhm_error_baseline"],
                                                   m["fwhm_error_candidate"],
                                                   limits["max_fwhm_error_ratio"])
        if gates.get("FWHM_ABSOLUTE") is not None:
            gates["FWHM_ABSOLUTE"] &= m["fwhm_error_candidate"] <= limits["max_fwhm_error"]
    return {k: (v if v is None else bool(v)) for k, v in gates.items()}


def verdict(gates):
    """PASS, FAIL or CANNOT JUDGE; an unevaluable gate makes the comparison invalid."""
    if any(v is None for v in gates.values()):
        return "CANNOT JUDGE"
    return "PASS" if all(gates.values()) else "FAIL"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=pathlib.Path)
    parser.add_argument("candidate", type=pathlib.Path)
    parser.add_argument("--radius-nm", type=float, required=True)
    material = parser.add_mutually_exclusive_group(required=True)
    material.add_argument("--drude", nargs=3, type=float, metavar=("EPS_INF", "WP", "GAMMA"))
    material.add_argument("--eps", type=complex)
    material.add_argument("--material-json", type=pathlib.Path)
    parser.add_argument("--band", nargs=2, type=float, required=True, metavar=("LOW", "HIGH"))
    parser.add_argument("--tail", nargs=2, type=float, required=True, metavar=("LOW", "HIGH"))
    parser.add_argument("--max-rms-ratio", type=float, required=True)
    parser.add_argument("--max-tail-regression", type=float, required=True)
    parser.add_argument("--symmetry", type=pathlib.Path)
    parser.add_argument("--max-symmetry-error", type=float)
    parser.add_argument("--profile", choices=("rms-only", "resonance"), default="rms-only")
    parser.add_argument("--max-peak-error-ratio", type=float,
                        help="resonance: candidate/baseline peak-height error ratio limit")
    parser.add_argument("--max-fwhm-error-ratio", type=float,
                        help="resonance: candidate/baseline FWHM error ratio limit")
    parser.add_argument("--max-peak-error", type=float,
                        help="resonance, optional: absolute candidate peak error / Mie peak")
    parser.add_argument("--max-fwhm-error", type=float,
                        help="resonance, optional: absolute candidate FWHM error / Mie FWHM")
    args = parser.parse_args(argv)
    names = ("max_peak_error_ratio", "max_fwhm_error_ratio", "max_peak_error", "max_fwhm_error")
    resonance = None
    if args.profile == "resonance":
        resonance = {k: getattr(args, k) for k in names}
        if args.max_peak_error_ratio is None or args.max_fwhm_error_ratio is None:
            parser.error("--profile resonance needs --max-peak-error-ratio and --max-fwhm-error-ratio")
    elif any(getattr(args, k) is not None for k in names):
        parser.error("peak and FWHM limits are only judged with --profile resonance")
    try:
        if args.radius_nm <= 0:
            raise ValueError("radius must be positive")
        base = load_spectrum(args.baseline)
        cand = load_spectrum(args.candidate)
        sym = load_spectrum(args.symmetry) if args.symmetry else None
        lam = base[:, 0]
        omega = 2 * np.pi * C0 / (lam * 1e-9)
        if args.drude is not None:
            eps = drude_eps(omega, *args.drude)
        elif args.material_json is not None:
            eps = eps_from_json(args.material_json, omega)
        else:
            eps = np.full(lam.shape, args.eps)
        ref = mie_spectrum(lam, args.radius_nm, eps)
        band = (lam >= args.band[0]) & (lam <= args.band[1])
        tail = (lam >= args.tail[0]) & (lam <= args.tail[1])
        results, gates = compare(base, cand, ref, band, tail, args.max_rms_ratio,
                                 args.max_tail_regression, sym, args.max_symmetry_error,
                                 resonance)
    except (OSError, ValueError, TypeError, IndexError) as exc:
        print(f"CANNOT JUDGE: {exc}", file=sys.stderr)
        return 2
    if resonance is None:
        print("PROFILE rms-only: peak and FWHM are reported only, not judged")
    else:
        print("PROFILE resonance: RMS, tail, peak-height and FWHM gates")
    for channel, m in results.items():
        print(f"{channel}: RMS {m['rms_baseline']:.8g} -> {m['rms_candidate']:.8g}; "
              f"ratio {m['rms_ratio']:.8g}; tail {m['tail_baseline']:.8g} -> {m['tail_candidate']:.8g}; "
              f"symmetry {m['symmetry_error']}")
        print(f"{channel}: peak Mie/base/candidate "
              f"{m['peak_mie']:.8g}/{m['peak_baseline']:.8g}/{m['peak_candidate']:.8g}; "
              f"FWHM nm {m['fwhm_mie_nm']:.8g}/{m['fwhm_baseline_nm']:.8g}/{m['fwhm_candidate_nm']:.8g}")
        if resonance is not None:
            print(f"{channel}: relative peak error {m['peak_error_baseline']:.8g} -> "
                  f"{m['peak_error_candidate']:.8g}; relative FWHM error "
                  f"{m['fwhm_error_baseline']:.8g} -> {m['fwhm_error_candidate']:.8g}")
    if sym is None:
        del gates["SYMMETRY"]
    for name, passed in gates.items():
        print(f"GATE_{name} {'CANNOT JUDGE' if passed is None else 'PASS' if passed else 'FAIL'}")
    result = verdict(gates)
    print(f"VERDICT {result} ({args.profile})")
    return {"PASS": 0, "FAIL": 1, "CANNOT JUDGE": 2}[result]


if __name__ == "__main__":
    sys.exit(main())
