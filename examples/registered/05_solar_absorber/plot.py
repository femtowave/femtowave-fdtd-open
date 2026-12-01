#!/usr/bin/env python3
"""Plot measured Example 5 spectra; optionally integrate an offline ASTM G-173 table."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from reference import reference, ROOT, _material, stack

HERE = Path(__file__).resolve().parent


def spectrum(path):
    d = np.loadtxt(path, ndmin=2)
    if d.shape[1] < 4 or not np.isfinite(d).all():
        raise ValueError('invalid spectrum')
    lam = 299792.458 / d[:, 0]
    order = np.argsort(lam)
    return lam[order], d[order]


def solar_average(lam, absorption, table):
    """Two whitespace-separated columns: nm, global tilted W m^-2 nm^-1."""
    s = np.loadtxt(table, ndmin=2)
    if s.shape[1] != 2 or not np.isfinite(s).all():
        raise ValueError('solar table must contain two finite columns')
    if np.any(np.diff(s[:, 0]) <= 0) or np.any(s[:, 1] < 0):
        raise ValueError('solar wavelengths must increase, irradiance must be nonnegative')
    if s[0, 0] > 400 or s[-1, 0] < 1000 or lam[0] > 400.002 or lam[-1] < 999.998:
        raise ValueError('both spectra must cover 400--1000 nm')
    # Union grid preserves both solar features and FDTD samples, including endpoints.
    grid = np.unique(np.r_[400., 1000., s[(s[:, 0] > 400) & (s[:, 0] < 1000), 0],
                           lam[(lam > 400) & (lam < 1000)]])
    irradiance = np.interp(grid, s[:, 0], s[:, 1])
    denominator = np.trapezoid(irradiance, grid)
    if denominator <= 0:
        raise ValueError('zero solar irradiance integral')
    return float(np.trapezoid(np.interp(grid, lam, absorption)*irradiance, grid)/denominator)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('data', nargs='?', type=Path, default=HERE/'data')
    ap.add_argument('--out', type=Path, default=HERE.parent.parent/'05_solar_absorber/absorption.png')
    ap.add_argument('--selected', action='store_true', help='selected 10 nm spacer: A and dashed no-disk TMM')
    ap.add_argument('--single', action='store_true', help='one case containing spectra.dat')
    ap.add_argument('--solar-spectrum', type=Path, default=HERE/'am15g_global_tilt.dat')
    a = ap.parse_args()
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':11,
                         'figure.facecolor':'white', 'axes.facecolor':'white',
                         'axes.spines.top':False, 'axes.spines.right':False})
    if a.single:
        fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
        lam, d = spectrum(a.data/'spectra.dat')
        if a.selected:
            eps_gold = _material(str(ROOT/'materials/Au_JC1972_4P.json'), lam)
            rt = stack([1., 2.10, eps_gold, 1.], [10e-9, 150e-9],
                       2*np.pi*d[:, 0]*1e12, 0.)
            ax.plot(lam, d[:, 3], label='FDTD, chosen design', lw=1.8)
            ax.plot(lam, 1-rt['R_s']-rt['T_s'], 'k--', label='TMM, no disk', lw=1.5)
        else:
            for col, name in ((1,'R'), (2,'T'), (3,'A')):
                ax.plot(lam, d[:, col], label=name, lw=1.8)
        axes = [ax]
    else:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), constrained_layout=True)
        lam1, d1 = spectrum(a.data/'s1_fp32/spectra.dat')
        ref = reference(d1[:, 0])
        axes[0].plot(lam1, d1[:, 3], label='FDTD, 2.5 nm', lw=2)
        axes[0].plot(lam1, ref[:, 3], 'k--', label='TMM, air side', lw=1.5)
        axes[0].set_title('Stage 1: silica on gold')
        for dx, color in (('10','#8e7cc3'), ('5','#d18f26'), ('2.5','#157b83')):
            lam, d = spectrum(a.data/('s2_dx'+dx)/'spectra.dat')
            axes[1].plot(lam, d[:, 3], color=color, label=f'FDTD, {dx} nm', lw=1.8)
        axes[1].set_title('Stage 2: gold disk / silica / gold')
    for ax in axes:
        ax.set(xlabel='Wavelength (nm)', ylabel='Power fraction' if a.single else 'Absorptance, A',
               xlim=(400,1000), ylim=(0,1.02))
        ax.legend(frameon=False, fontsize=10)
        ax.grid(alpha=.15, lw=.6)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=200, facecolor='white')
    plt.close(fig)
    result = {'solar_absorption_400_1000_nm': None,
              'status': 'TODO: offline ASTM G-173 global tilted spectrum unavailable'}
    if a.solar_spectrum.is_file():
        result = {'solar_absorption_400_1000_nm': solar_average(lam, d[:, 3], a.solar_spectrum),
                  'status':'computed', 'spectrum_file':a.solar_spectrum.name}
    a.out.with_suffix('.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
