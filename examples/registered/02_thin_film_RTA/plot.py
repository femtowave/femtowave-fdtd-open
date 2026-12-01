#!/usr/bin/env python3
"""Plot example 2: R, T, A of the absorbing film and R, T of the lossless film with judged rows marked."""
import os, sys
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
out = sys.argv[1]; panels = []
if os.path.exists(os.path.join(out, 'a_dx20', 'spectra.dat')) and os.path.exists(os.path.join(out, 'a_tmm.dat')):
    panels.append('a')
if os.path.exists(os.path.join(out, 'b_s30.dat')):
    panels.append('b')
if not panels:
    sys.exit(f'plot.py: no finished thin-film spectra in {out}; expected a_dx20/spectra.dat with a_tmm.dat or b_s30.dat')
fig, axs = plt.subplots(1, len(panels), figsize=(5.4 * len(panels), 3.8), squeeze=False)
for ax, p in zip(axs[0], panels):
    if p == 'a':
        f = np.loadtxt(os.path.join(out, 'a_dx20', 'spectra.dat'), comments='#'); t = np.loadtxt(os.path.join(out, 'a_tmm.dat'), comments='#')
        for j, lab, c in ((1, 'R', 'tab:blue'), (2, 'T', 'tab:red'), (3, 'A', 'tab:green')):
            ax.plot(f[:, 0], f[:, j], '-', color=c, lw=1.3, label=lab + ' FDTD (dx 20 nm)')
            ax.plot(t[:, 0], t[:, j], ':', color='k', lw=1.5, label='TMM' if j == 1 else None)
        ax.set_xlabel('frequency (THz)'); ax.set_title('a) doped-Si film 2.4 um, normal incidence', fontsize=9)
    else:
        for tag, ls, cap in (('n0', '-', 90), ('s30', '--', 50), ('p30', ':', 50)):
            fn = os.path.join(out, 'b_%s.dat' % tag)
            if not os.path.exists(fn):
                continue
            d = np.loadtxt(fn, comments='#', ndmin=2)
            judged = d[(d[:, 3] >= 0) & (d[:, 3] <= cap)]
            ax.plot(d[:, 1], d[:, 4], ls, color='tab:blue', lw=1.3, label='R ' + tag)
            ax.plot(d[:, 1], d[:, 5], ls, color='tab:red', lw=1.3, label='T ' + tag)
            ax.scatter(judged[:, 1], judged[:, 4], color='tab:blue', s=5)
            ax.scatter(judged[:, 1], judged[:, 5], color='tab:red', s=5)
        ax.set_xlabel('wavelength (cells)\nDots: angle-selected rows (n0 ≤ 90°, s30/p30 ≤ 50°)')
        ax.set_title('b) lossless film eps 2.25, 25 cells, oblique', fontsize=9)
    ax.set_ylabel('R / T / A'); ax.set_ylim(0, 1); ax.grid(alpha=0.3); ax.legend(fontsize=7, ncol=2)
plt.tight_layout(); plt.savefig(os.path.join(out, 'thin_film_example.png'), dpi=150)
