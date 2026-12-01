#!/usr/bin/env python3
"""plot.py -- example 14: R, T, A of the FDTD run(s) and the RCWA reference against frequency.
    plot.py SPECTRA_DX20 SPECTRA_DX40 REFERENCE OUT.png     # validate: both grids
    plot.py SPECTRA_DX40 REFERENCE OUT.png                  # quick setting: one grid"""
import sys
import numpy as np

def main(a):
    if len(a) not in (3, 4):
        print(__doc__); return 2
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    d20 = np.loadtxt(a[0], comments='#') if len(a) == 4 else None
    d40, ref = (np.loadtxt(x, comments='#') for x in a[-3:-1])
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for c, name in ((1, 'R'), (2, 'T'), (3, 'A')):
        l, = ax.plot(ref[:, 0], ref[:, c], '-', lw=2, label=name + ' RCWA')
        if d20 is not None: ax.plot(d20[:, 0], d20[:, c], 'o', ms=4, color=l.get_color(), label=name + ' FDTD 20 nm')
        ax.plot(d40[:, 0], d40[:, c], 'x', ms=4, color=l.get_color(), alpha=0.6, label=name + ' FDTD 40 nm')
    ax.set_xlabel('frequency (THz)'); ax.set_ylabel('R, T, A'); ax.legend(fontsize=7, ncol=3); ax.grid(alpha=0.3)
    ax.set_title('doped-Si cylinders, r 1.6 um, h 2.4 um, period 7 um')
    fig.tight_layout(); fig.savefig(a[-1], dpi=130); print('plot:', a[-1]); return 0

if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
