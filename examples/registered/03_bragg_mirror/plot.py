#!/usr/bin/env python3
"""Plot example 3: R and T of the Bragg mirror, femtowave (markers) against the discrete and the continuous TMM (lines)."""
import os, sys
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
out = sys.argv[1]
fine = os.path.join(out, 'tmm_fine.dat'); run = os.path.join(out, 'dbr.dat')
if not os.path.exists(fine):
    sys.exit(1)
t = np.loadtxt(fine, comments='#')
fig, ax = plt.subplots(figsize=(6.4, 4.6))
ax.plot(t[:, 1], t[:, 2], '-', color='tab:blue', lw=1.2, label='R discrete TMM (gate reference)')
ax.plot(t[:, 1], t[:, 3], '-', color='tab:red', lw=1.2, label='T discrete TMM')
ax.plot(t[:, 1], t[:, 4], ':', color='k', lw=1.2, label='R, T continuous TMM')
ax.plot(t[:, 1], t[:, 5], ':', color='k', lw=1.2)
if os.path.exists(run):
    d = np.loadtxt(run, comments='#')
    ax.plot(d[:, 1], d[:, 4], 'o', ms=2.5, color='tab:blue', label='R femtowave')
    ax.plot(d[:, 1], d[:, 5], 'o', ms=2.5, color='tab:red', label='T femtowave')
ax.axvline(72, color='0.6', lw=0.8, ls='--')
ax.set_xlabel('wavelength (cells)'); ax.set_ylabel('R / T'); ax.set_xlim(40, 100); ax.set_ylim(0, 1.02)
ax.set_title('Bragg mirror (H L)^8, n_H 2.0 / n_L 1.5, quarter-wave at 72 cells, normal incidence', fontsize=8)
ax.grid(alpha=0.3); ax.legend(fontsize=7, ncol=3, loc='upper center', bbox_to_anchor=(0.5, -0.16))
plt.tight_layout(); plt.savefig(os.path.join(out, 'bragg_mirror_example.png'), dpi=150)
