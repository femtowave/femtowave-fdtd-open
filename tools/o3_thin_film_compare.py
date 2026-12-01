#!/usr/bin/env python3
"""Freeze and judge the O3 thin-film R/T gate using all registered frequencies."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from o3_film_tmm_crosscheck import slab


FREQUENCIES = np.linspace(272.54, 999.31, 101)
CONTROLS = ("graded20", "fine19", "finer19", "fine_shifted19", "finer_shifted19")
SPECTRUM = "adm_unitcell_spectra_complex.dat"
FLOOR_MAX = 0.0105


def load(root, name):
    path = root / name / SPECTRUM
    raw = path.read_bytes()
    table = np.loadtxt(path)
    if table.shape != (101, 10) or not np.isfinite(table).all():
        raise ValueError(f"{name}: expected 101 complete finite spectrum rows")
    freq, values = table[:, 0], table[:, 1:4]
    # Six significant digits in the existing fp32 writer at 272-999 THz.
    if np.any(np.abs(freq - FREQUENCIES) > 0.00054):
        raise ValueError(f"{name}: incorrect frequency rows")
    if np.any(values < -0.001) or np.any(values > 1.001):
        raise ValueError(f"{name}: R/T/A outside the registered range")
    print(f"{name}: max |1-R-T-A| = {np.max(np.abs(1 - values.sum(axis=1))):.9g}", flush=True)
    return freq, values, hashlib.sha256(raw).hexdigest()


def error(left, right):
    return np.max(np.abs(left - right), axis=0)


def describe(name, values):
    print(f"{name} (R T A):", *(f"{x:.9g}" for x in values), flush=True)


def preflight(root):
    spectra, hashes = {}, {}
    for control in CONTROLS:
        for duration in ("initial", "double"):
            name = f"{control}-{duration}"
            freq, spectra[name], hashes[name] = load(root, name)
            if name == "graded20-initial":
                frequency_rows = freq
            if not np.array_equal(freq, frequency_rows):
                raise ValueError(f"{name}: frequency rows differ from graded20-initial")
    reference20 = slab(FREQUENCIES * 1e12, 20).T
    reference19 = slab(FREQUENCIES * 1e12, 19.25).T
    doubled = {name: spectra[f"{name}-double"] for name in CONTROLS}
    g = error(doubled["graded20"], reference20)
    floor_terms = [error(doubled[name], reference19) for name in CONTROLS[1:]]
    pairs = (("fine19", "finer19"), ("fine_shifted19", "finer_shifted19"),
             ("fine19", "fine_shifted19"), ("finer19", "finer_shifted19"))
    floor_terms.extend(error(doubled[a], doubled[b]) for a, b in pairs)
    f = np.max(floor_terms, axis=0)
    repeats = []
    for name in CONTROLS:
        repeat = error(spectra[f"{name}-initial"], doubled[name])
        describe(f"{name} duration repeat", repeat)
        repeats.append(repeat)
    describe("G", g)
    describe("F", f)
    limits_tmm, limits_fine = g + 2 * f, g + 3 * f
    describe("TMM limits G+2F", limits_tmm)
    describe("fine-reference limits G+3F", limits_fine)
    if np.any(f[:2] > g[:2] / 2) or np.any(np.asarray(repeats)[:, :2] > f[:2]):
        raise ValueError("film floor violates F <= G/2 or a duration repeat exceeds F")
    if np.any(limits_tmm[:2] > FLOOR_MAX) or np.any(limits_fine[:2] > FLOOR_MAX):
        raise ValueError("frozen R/T limit would exceed 0.0105")
    return {
        "G": g.tolist(), "F": f.tolist(),
        "limits_tmm": limits_tmm.tolist(), "limits_fine": limits_fine.tolist(),
        "controls_sha256": hashes,
        "judge_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def judge(root, freeze, name):
    current_judge = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if freeze["judge_sha256"] != current_judge:
        raise ValueError("the judge changed since the freeze")
    g, f = (np.asarray(freeze[key], dtype=float) for key in ("G", "F"))
    if (g.shape != (3,) or f.shape != (3,) or not np.isfinite([g, f]).all() or
            np.any(g < 0) or np.any(f < 0) or np.any(f[:2] > g[:2] / 2) or
            not np.array_equal(g + 2 * f, freeze["limits_tmm"]) or
            not np.array_equal(g + 3 * f, freeze["limits_fine"]) or
            np.any((g + 3 * f)[:2] > FLOOR_MAX)):
        raise ValueError("frozen limits fail the registered rule")
    expected_names = {f"{control}-{duration}" for control in CONTROLS
                      for duration in ("initial", "double")}
    if set(freeze["controls_sha256"]) != expected_names:
        raise ValueError("freeze lacks a full set of control digests")
    for control, expected in freeze["controls_sha256"].items():
        if hashlib.sha256((root / control / SPECTRUM).read_bytes()).hexdigest() != expected:
            raise ValueError(f"{control}: frozen preflight input changed")
    freq, values, _ = load(root, name)
    fine_freq, fine, _ = load(root, "fine19-double")
    if not np.array_equal(freq, fine_freq):
        raise ValueError(f"{name}: frequency rows differ from the frozen control")
    tmm_err = error(values, slab(FREQUENCIES * 1e12, 19.25).T)
    fine_err = error(values, fine)
    describe(f"{name} vs TMM", tmm_err)
    describe(f"{name} vs uniform fine", fine_err)
    exceeds = (np.any(tmm_err[:2] > freeze["limits_tmm"][:2]) or
               np.any(fine_err[:2] > freeze["limits_fine"][:2]))
    passed = exceeds == (name == "legacy-negative")
    print(f"[{'OK' if passed else 'FAIL'}] film {name}")
    return 0 if passed else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "legacy-negative", "anchored"))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    path = args.directory / "frozen.json"
    try:
        if args.phase == "freeze":
            limits = preflight(args.directory)
            with path.open("x", encoding="utf-8") as stream:
                json.dump(limits, stream, indent=2)
                stream.write("\n")
            print("[OK] film floor frozen before acceptance")
            return 0
        return judge(args.directory, json.loads(path.read_text(encoding="utf-8")), args.phase)
    except (OSError, ValueError, KeyError) as error:
        print(f"[VOID] film {args.phase}: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
