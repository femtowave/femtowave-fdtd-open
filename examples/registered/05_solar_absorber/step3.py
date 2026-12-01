#!/usr/bin/env python3
"""Registered interior-resonance sweep and convergence; see STEP3_PROTOCOL.md."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
PAGE = HERE.parents[1] / '05_solar_absorber'


def geometry(thickness, radius):
    g = json.loads((PAGE / 'structure.json').read_text())
    g['materials']['gold']['file'] = str((HERE.parents[2] / 'materials/Au_JC1972_4P.json').resolve())
    for obj in g['objects']:
        if obj['name'] == 'spacer':
            obj['center'][2] = -thickness / 2
            obj['size'][2] = thickness
        if obj['name'] == 'disk':
            obj['center'][2] = -thickness - 20
            obj['radius'] = radius
    return g


def measure(folder):
    folder = Path(folder)
    if (folder / 'exit.txt').read_text().strip() != '0':
        raise ValueError('unsuccessful solver exit')
    d = np.loadtxt(folder / 'spectra.dat', ndmin=2)
    if d.shape[0] != 1201 or d.shape[1] < 4 or not np.isfinite(d).all():
        raise ValueError('incomplete or nonfinite spectrum')
    if np.any(np.diff(d[:, 0]) <= 0):
        raise ValueError('frequencies must increase')
    lam = 299792.458 / d[:, 0]
    if abs(lam.min()-400) > .002 or abs(lam.max()-1000) > .002:
        raise ValueError('wrong wavelength window')
    y = d[:, 3]
    peaks = np.where((y[1:-1] > y[:-2]) & (y[1:-1] >= y[2:]))[0]+1
    peaks = peaks[(lam[peaks] >= 500) & (lam[peaks] <= 1000)]
    if not len(peaks):
        raise ValueError('no interior resonance in 500--1000 nm')
    i = peaks[np.argmax(y[peaks])]
    return dict(peak_nm=float(lam[i]), peak_A=float(y[i]),
                cons=float(np.max(np.abs(1-d[:, 1]-d[:, 2]-d[:, 3]))),
                shutoff='[SHUTOFF] stopped at step ' in (folder/'log.txt').read_text())


def judge(folder, prefix):
    try:
        m = measure(folder)
        for gate, ok, detail in (
                ('cons', m['cons'] <= .001, f"max_residual={m['cons']:.9g} limit=0.001"),
                ('shutoff', m['shutoff'], f"explicit_stopped={m['shutoff']}"),
                ('resonance', True, f"wavelength_nm={m['peak_nm']:.9g} A={m['peak_A']:.9g}")):
            print(f"[{'OK' if ok else 'FAIL'}] {prefix}_{gate} {detail}")
        (folder/'metrics.json').write_text(json.dumps(m, indent=2)+'\n')
        return m
    except (OSError, ValueError) as e:
        for gate in ('cons', 'shutoff', 'resonance'):
            print(f'[VOID] {prefix}_{gate} {e}')
        return None


def select(data):
    rows = []
    for t in (10, 15, 20, 30):
        for r in (60, 75, 90, 105):
            folder = data/f'sw_t{t}_r{r}'
            m = measure(folder)
            if m['cons'] > .001 or not m['shutoff']:
                raise ValueError(f'failed point t={t} r={r}')
            rows.append(dict(spacer_nm=t, radius_nm=r, dx_nm=5, **m,
                             job=(folder/'job.txt').read_text().strip(),
                             gpu=(folder/'gpu.txt').read_text().strip()))
    with (HERE/'sweep_dx5.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    eligible = [m for m in rows if 600 <= m['peak_nm'] <= 900]
    if not eligible:
        raise ValueError('no eligible design')
    chosen = sorted(eligible, key=lambda m: (-m['peak_A'], m['spacer_nm'], m['radius_nm']))[0]
    (HERE/'selected.json').write_text(json.dumps(chosen, indent=2)+'\n')
    print('[OK] SW_selection '+json.dumps(chosen))
    return rows, chosen


def convergence(data):
    rows = []
    for dx in ('10', '5', '2.5', '1.25'):
        folder = data/f'cv_dx{dx}'
        try:
            m = measure(folder)
            m.update(dx_nm=float(dx), job=(folder/'job.txt').read_text().strip(),
                     gpu=(folder/'gpu.txt').read_text().strip())
            if rows:
                m['shift_nm'] = abs(rows[-1]['peak_nm']-m['peak_nm'])
                m['change_A'] = abs(rows[-1]['peak_A']-m['peak_A'])
                print(f"[INFO] CV_pair {rows[-1]['dx_nm']:g}->{float(dx):g} nm shift_nm={m['shift_nm']:.9g} change_A={m['change_A']:.9g}")
            rows.append(m)
        except (OSError, ValueError) as e:
            print(f'[VOID] CV_mesh dx={dx} {type(e).__name__}')
            (HERE/'convergence.json').write_text(json.dumps(rows, indent=2)+'\n')
            return rows
    passed = (rows[-1]['shift_nm'] <= 5 and rows[-1]['change_A'] <= .02
              and all(m['cons'] <= .001 and m['shutoff'] for m in rows))
    print(f"[{'OK' if passed else 'FAIL'}] CV_mesh shift_nm={rows[-1]['shift_nm']:.9g} limit_nm=5 change_A={rows[-1]['change_A']:.9g} limit_A=0.02")
    (HERE/'convergence.json').write_text(json.dumps(rows, indent=2)+'\n')
    return rows


def plot(data):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from reference import ROOT, _material, stack
    rows = list(csv.DictReader((HERE/'sweep_dx5.csv').open()))
    chosen = json.loads((HERE/'selected.json').read_text())
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':10,
                         'axes.spines.top':False, 'axes.spines.right':False})
    fig, ax = plt.subplots(figsize=(6.7, 4.5), constrained_layout=True)
    values = np.array([float(m['peak_A']) if m['peak_A'] else np.nan for m in rows]).reshape(4,4)
    im = ax.imshow(values, origin='lower', vmin=0, vmax=1, cmap='viridis', aspect='auto')
    for k, m in enumerate(rows):
        if not m['peak_nm']:
            ax.text(k%4,k//4,'No interior\npeak in band',ha='center',va='center',fontsize=8)
            continue
        eligible = 600 <= float(m['peak_nm']) <= 900
        ax.text(k%4, k//4, f"{float(m['peak_A']):.3f}\n{float(m['peak_nm']):.1f} nm"+('' if eligible else '\nexcluded'),
                ha='center', va='center', fontsize=8, color='white' if float(m['peak_A']) < .6 else 'black')
    ax.set(xticks=range(4), xticklabels=[60,75,90,105], yticks=range(4),
           yticklabels=[10,15,20,30], xlabel='Disk radius (nm)', ylabel='Silica spacer (nm)',
           title='Interior resonance: 5 nm cubic cells')
    selected_x=[60,75,90,105].index(chosen['radius_nm'])
    selected_y=[10,15,20,30].index(chosen['spacer_nm'])
    ax.add_patch(Rectangle((selected_x-.48,selected_y-.48),.96,.96,
                           fill=False,edgecolor='#d54b25',linewidth=2))
    fig.colorbar(im, ax=ax, label='Peak absorptance, A')
    fig.savefig(PAGE/'sweep.png', dpi=240); plt.close(fig)
    meshes = json.loads((HERE/'convergence.json').read_text())
    if not meshes:
        return
    finest = meshes[-1]
    dx = f"{finest['dx_nm']:g}"
    d = np.loadtxt(data/f'cv_dx{dx}'/'spectra.dat')
    lam = 299792.458/d[:,0]; order = np.argsort(lam)
    eps_gold = _material(str(ROOT/'materials/Au_JC1972_4P.json'), lam)
    rt = stack([1.,2.10,eps_gold,1.], [chosen['spacer_nm']*1e-9,150e-9], 2*np.pi*d[:,0]*1e12, 0.)
    passed = len(meshes)==4 and finest['shift_nm']<=5 and finest['change_A']<=.02 and all(m['cons']<=.001 and m['shutoff'] for m in meshes)
    fig, ax = plt.subplots(figsize=(6.7,4.2), constrained_layout=True)
    status='mesh pair passes' if passed else 'finest mesh pending' if len(meshes)<4 else 'mesh pair fails'
    ax.plot(lam[order],d[order,3],color='#176b87',label=f'FDTD, {dx} nm ({status})')
    ax.plot(lam[order],(1-rt['R_s']-rt['T_s'])[order],'k--',label='TMM, same spacer, no disk')
    ax.set(xlabel='Wavelength (nm)',ylabel='Absorptance, A',xlim=(400,1000),ylim=(0,1.02))
    ax.legend(frameon=False); ax.grid(alpha=.15)
    fig.savefig(PAGE/'chosen_absorption.png',dpi=240); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action', choices=['geometry','judge','select','convergence','plot'])
    ap.add_argument('folder', type=Path)
    ap.add_argument('--thickness', type=float)
    ap.add_argument('--radius', type=float)
    ap.add_argument('--prefix', choices=['SW','CV'], default='SW')
    a = ap.parse_args()
    if a.action=='geometry':
        a.folder.write_text(json.dumps(geometry(a.thickness,a.radius),indent=2)+'\n')
    elif a.action=='judge':
        m=judge(a.folder,a.prefix)
        raise SystemExit(0 if m and m['cons']<=.001 and m['shutoff'] else 1)
    elif a.action=='select': select(a.folder)
    elif a.action=='convergence': convergence(a.folder)
    else: plot(a.folder)


if __name__=='__main__': main()
