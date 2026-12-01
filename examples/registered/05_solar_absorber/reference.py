#!/usr/bin/env python3
"""Stage 1 air-side silica/gold reference using the repository TMM (ruling R3).

Frequencies are read from FDTD output, or sampled uniformly in
frequency over 400--1000 nm. Output: frequency_THz R T A.
"""
import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'tools'))
from tmm_oblique import C0, _material, stack


def reference(f_thz, geometry="no-disk", incidence="disk-side"):
    f_thz = np.asarray(f_thz, dtype=float)
    if not np.all(np.isfinite(f_thz)) or np.any(f_thz <= 0):
        raise ValueError('frequencies must be positive and finite')
    lam = C0 / (f_thz * 1e12) * 1e9
    gold = _material(str(ROOT / 'materials/Au_JC1972_4P.json'), lam)
    if geometry != 'no-disk' or incidence != 'disk-side':
        raise ValueError('R3 requires no disk and air-side incidence')
    eps, thickness = [2.10, gold], [30e-9, 150e-9]
    rt = stack([1.0, *eps, 1.0], thickness, 2 * np.pi * f_thz * 1e12, 0.0)
    r, t = rt['R_s'], rt['T_s']
    return np.column_stack((f_thz, r, t, 1 - r - t))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--geometry', choices=['no-disk'], default='no-disk')
    ap.add_argument('--incidence', choices=['disk-side'], default='disk-side')
    ap.add_argument('--spectra', type=Path)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    f = (np.loadtxt(a.spectra, ndmin=2)[:, 0] if a.spectra else
         np.linspace(C0 / 1000e-9 / 1e12, C0 / 400e-9 / 1e12, 1201))
    data = reference(f, a.geometry, a.incidence)
    if not np.all(np.isfinite(data)):
        raise ValueError('non-finite reference')
    np.savetxt(a.out, data, header=f'freq_THz R T A; {a.geometry}; {a.incidence}')


if __name__ == '__main__':
    main()
