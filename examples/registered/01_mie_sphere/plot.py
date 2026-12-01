#!/usr/bin/env python3
"""Plot example 1: FDTD (solid) against Mie (dotted) for every case that has been run.

Usage: plot.py OUT_DIR [--tol-d EXT SCA] [--show]

For a wrapper run, pass its output directory (for example, sim_out) or its results subdirectory.
The PNG is written beside the spectrum. The recorded comparison is printed even if plotting is unavailable.
The recorded EXT and SCA tolerances are drawn unless --tol-d overrides them for the figure.
For legacy runs, pass the OUT directory from run.sh.

Cases a, b, c (40 nm spheres, 300-900 nm): OUT_DIR/mie_example.png, one panel per finished case (layout unchanged).
Case d (ZnS-like sphere, r 1300 nm, 4400-8000 nm): OUT_DIR/mie_midir_zns.png. Upper panel: Q_ext and Q_sca, FDTD
solid, Mie dotted. Lower panel: (Q_FDTD - Q_Mie) / max Q_Mie in percent for EXT and SCA, the quantity that
tools/mie.py compare judges (its maximum over the samples is the verdict number), with the registered tolerance as
dashed lines when --tol-d is given (run.sh passes its registered values).

Prints the path of each PNG it writes. Without --show no window is ever opened (Agg backend), so the script works over
ssh and in CI. With --show the figures are also shown after they have been saved.
ssh users: there is usually no display on the remote machine. Copy the PNG to your own machine with scp, e.g.
    scp <remote>:<path printed by this script> .
"""
import argparse
import glob
import json
import os
from pathlib import Path
import sys

import numpy as np

ap = argparse.ArgumentParser(description='Plot example 1: FDTD (solid) against Mie (dotted).')
ap.add_argument('out', help='wrapper output or results directory, or the legacy OUT directory from run.sh')
ap.add_argument('--tol-d', nargs=2, type=float, metavar=('EXT', 'SCA'),
                help='registered tolerance of case d in percent; drawn as dashed lines in the lower panel')
ap.add_argument('--show', action='store_true', help='after saving the PNGs, also open them in a window (plt.show())')
args = ap.parse_args()
out = args.out


def spectra(c):
    return glob.glob(os.path.join(out, c, '**', 'fdtd_spectra*.dat'), recursive=True)


def finished(c):
    return bool(spectra(c)) and os.path.exists(os.path.join(out, c, 'mie.dat'))


def wrapper_case(folder):
    paths = sorted(path for path in folder.glob('fdtd_spectra*.dat') if path.is_file())
    if len(paths) != 1:
        raise ValueError(f'expected one spectrum matching {folder / "fdtd_spectra*.dat"} (found {len(paths)})')
    log = folder / 'reference.log'
    comparison = next((line for line in log.read_text(encoding='utf-8').splitlines()
                       if line.startswith('nfreq ') and 'max|dEXT|' in line and 'max|dSCA|' in line), None)
    if comparison is None:
        raise ValueError(f'no numeric Mie comparison in {log}')
    print(comparison, flush=True)

    resolved = folder / 'resolved.json'
    try:
        ref = json.loads(resolved.read_text(encoding='utf-8'))['reference']
        if ref['type'] != 'mie_sphere':
            raise ValueError('expected a sphere reference')
        r = float(ref['radius_nm'])
        eps = float(ref['eps'])
        tol = [100 * float(ref[key]) for key in ('tolerance_ext', 'tolerance_sca')]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f'invalid Mie reference in {resolved}: {exc}') from exc

    f = np.loadtxt(paths[0], ndmin=2)
    if f.size == 0 or f.shape[1] != 4 or not np.isfinite(f).all() or np.any(f[:, 0] <= 0):
        raise ValueError(f'invalid wavelength or efficiency data in {paths[0]}')
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'tools'))
    from mie import mie_spectrum

    lam = f[:, 0]
    qe, qs, qa = mie_spectrum(lam, r, eps)
    return f, np.column_stack((lam, qe, qa, qs)), r, tol


folder = Path(out)
wrapper = folder / 'results'
if folder.name == 'results' or (folder / 'reference.log').is_file():
    wrapper = folder
is_wrapper = wrapper.is_dir()
cases = [] if is_wrapper else [c for c in 'abc' if finished(c)]
case_d = is_wrapper or finished('d')
tol_d = args.tol_d
png_dir = out
title = ('d) ZnS-like sphere, n = 2.25, r = 1300 nm; 64 nm cells, shutoff level 1e-3\n'
         r'lossless: $Q_{\rm ext}$ and $Q_{\rm sca}$ overlap')

try:
    if is_wrapper:
        f, m, radius, recorded_tol = wrapper_case(wrapper)
        tol_d = tol_d or recorded_tol
        png_dir = wrapper
        title = f'd) Sphere from wrapper run, r = {radius:g} nm'
    elif case_d:
        f = np.loadtxt(spectra('d')[0], comments='#', ndmin=2)
        m = np.loadtxt(os.path.join(out, 'd', 'mie.dat'), comments='#', ndmin=2)
    elif not cases:
        raise ValueError(f'no finished case in {folder} (expected {folder / "[a-d]" / "**" / "fdtd_spectra*.dat"} '
                         f'and mie.dat in its case directory, or wrapper data in {wrapper})')
except (OSError, ValueError) as exc:
    sys.exit(f'plot.py: {exc}')

if case_d:
    m = m[np.argsort(m[:, 0])]
    lam = f[:, 0]
    ext_m = np.interp(lam, m[:, 0], m[:, 1])
    sca_m = np.interp(lam, m[:, 0], m[:, 3])
    d_ext = 100 * (f[:, 1] - ext_m) / ext_m.max()
    d_sca = 100 * (f[:, 3] - sca_m) / sca_m.max()
    summary = (f'max |ΔQ_ext| / max Q_ext = {np.abs(d_ext).max():.3f} %,  '
               f'max |ΔQ_sca| / max Q_sca = {np.abs(d_sca).max():.3f} %  (nfreq {lam.size})')

try:
    import matplotlib

    if not args.show:
        matplotlib.use('Agg')      # never open a window unless --show was given
    import matplotlib.pyplot as plt
except ImportError:
    if case_d and not is_wrapper:
        print(f'nfreq {lam.size}  max|dEXT|/max(Qext) = {np.abs(d_ext).max():.4f} %  '
              f'max|dSCA|/max(Qsca) = {np.abs(d_sca).max():.4f} %', flush=True)
    sys.exit('plot.py: Matplotlib is required to write the PNG. Install it and rerun this command.')


# ---- cases a, b, c: unchanged figure ----
titles = {'a': 'a) dielectric, eps = 2.25', 'b': 'b) built-in Drude', 'c': 'c) Ag_SCP_M3.json'}
if cases:
    fig, axs = plt.subplots(1, len(cases), figsize=(4.6 * len(cases), 3.6), squeeze=False)
    for ax, c in zip(axs[0], cases):
        f = np.loadtxt(spectra(c)[0], comments='#')
        m = np.loadtxt(os.path.join(out, c, 'mie.dat'), comments='#')
        for col_f, col_m, lab, colr in ((1, 1, 'EXT', 'tab:blue'), (3, 3, 'SCA', 'tab:red'), (2, 2, 'ABS', 'tab:green')):
            ax.plot(f[:, 0], f[:, col_f], '-', color=colr, lw=1.4, label=lab + ' FDTD')
            ax.plot(m[:, 0], m[:, col_m], ':', color='k', lw=1.6, label='Mie (dotted)' if col_f == 1 else None)
        ax.set_title(titles[c] + ', r = 40 nm', fontsize=9); ax.set_xlabel('wavelength (nm)'); ax.set_ylabel('efficiency Q')
        ax.grid(alpha=0.3); ax.legend(fontsize=7)
    plt.tight_layout()
    png = os.path.abspath(os.path.join(out, 'mie_example.png'))
    fig.savefig(png, dpi=150)
    print(f'plot: {png}', flush=True)

# ---- case d: spectrum with the Mie curve, relative difference below ----
if case_d:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.0, 5.4), sharex=True, gridspec_kw={'height_ratios': [2, 1]})
    um, um_m = lam / 1000, m[:, 0] / 1000
    ax1.plot(um, f[:, 1], '-', color='tab:blue', lw=2.0, label=r'$Q_{\rm ext}$ FDTD')
    ax1.plot(um, f[:, 3], '--', color='tab:red', lw=1.2, label=r'$Q_{\rm sca}$ FDTD')
    ax1.plot(um_m, m[:, 1], ':', color='k', lw=1.6, label='Mie (dotted)')
    ax1.plot(um_m, m[:, 3], ':', color='k', lw=1.6)
    ax1.set_ylabel('efficiency Q')
    ax1.set_title(title, fontsize=9)
    ax1.grid(alpha=0.3); ax1.legend(fontsize=8)
    ax2.axhline(0, color='0.6', lw=0.8)
    ax2.plot(um, d_ext, '-', color='tab:blue', lw=1.4, label='EXT')
    ax2.plot(um, d_sca, '--', color='tab:red', lw=1.0, label='SCA')
    if tol_d:
        label = 'plot tolerance' if is_wrapper and args.tol_d else 'registered tolerance'
        for i, level in enumerate(sorted(set(tol_d))):
            ax2.axhline(level, color='0.35', lw=1.0, ls=(0, (4, 3)),
                        label=f'{label}: ±{tol_d[0]:g} % EXT / ±{tol_d[1]:g} % SCA' if i == 0 else None)
            ax2.axhline(-level, color='0.35', lw=1.0, ls=(0, (4, 3)))
    ax2.set_ylabel('(Q$_{\\rm FDTD}$ − Q$_{\\rm Mie}$) /\nmax Q$_{\\rm Mie}$ (%)', fontsize=8)
    ax2.set_xlabel(f'wavelength (µm)\nMie comparison samples: {um.min():g}–{um.max():g} µm')
    ax2.set_title(summary, fontsize=8)
    ax2.grid(alpha=0.3)
    fig.legend(*ax2.get_legend_handles_labels(), fontsize=7, loc='lower center',
               bbox_to_anchor=(0.5, 0.02), ncol=3)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    png = os.path.abspath(os.path.join(png_dir, 'mie_midir_zns.png'))
    fig.savefig(png, dpi=150)
    print(f'plot: {png}', flush=True)

if args.show:
    if matplotlib.get_backend().lower() == 'agg':
        print('plot.py: no interactive display available; open the PNGs above (over ssh: copy them with scp)', file=sys.stderr)
    plt.show()
