#!/usr/bin/env python3
"""plot.py -- example 15: T and R of the two FDTD grids and RCWA against wavelength.
    plot.py FLUX_DX5 FLUX_DX10 RCWA OUT.png"""
import sys
import numpy as np
sys.path.insert(0, __import__('os').path.dirname(__file__))
from compare import load

def main(a):
    if len(a) != 4:
        print(__doc__); return 2
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    l5, T5, R5 = load(a[0]); l10, T10, R10 = load(a[1]); r = np.loadtxt(a[2])
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(r[:, 0], r[:, 3], '-', lw=2, label='T RCWA'); ax.plot(r[:, 0], r[:, 2], '-', lw=2, label='R RCWA')
    ax.plot(l5, T5, 'o', ms=4, label='T FDTD 5 nm'); ax.plot(l5, R5, 's', ms=4, label='R FDTD 5 nm')
    ax.plot(l10, T10, 'x', ms=4, alpha=0.6, label='T FDTD 10 nm'); ax.plot(l10, R10, '+', ms=5, alpha=0.6, label='R FDTD 10 nm')
    ax.set_xlabel('wavelength (nm)'); ax.set_ylabel('T, R'); ax.legend(fontsize=7, ncol=3); ax.grid(alpha=0.3)
    ax.set_title('pillars eps 6.25, r 120 nm, h 250 nm, period 400 nm, on glass n 1.45')
    fig.tight_layout(); fig.savefig(a[3], dpi=130); print('plot:', a[3]); return 0

if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
