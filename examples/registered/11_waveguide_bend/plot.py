#!/usr/bin/env python3
"""Plot example 11: junction loss against bend radius (both overlap estimators), and Ex of the straight and the bend mode."""
from pathlib import Path
import sys

try:
    import numpy as np
    import matplotlib
except ModuleNotFoundError as exc:
    if exc.name not in {"numpy", "matplotlib"}:
        raise
    sys.exit(3)  # Optional plotting dependencies are absent.

matplotlib.use('Agg')
import matplotlib.pyplot as plt

out = Path(sys.argv[1])


def plot_sweep(ax, b):
    ax.loglog(b[:, 0], b[:, 2], 'o-', color='tab:blue', ms=4, label='E-field overlap (gated)')
    ax.loglog(b[:, 0], b[:, 3], 's--', color='tab:orange', ms=4, label='E x H overlap (reported)')
    ax.set_xlabel('bend radius R (um)'); ax.set_ylabel('straight-to-bend junction loss (dB, per junction)')
    ax.set_xticks(b[:, 0]); ax.set_xticklabels(['%g' % r for r in b[:, 0]]); ax.minorticks_off()
    ax.grid(alpha=0.3, which='both'); ax.legend(fontsize=7)
    ax.set_title('0.50 x 0.22 um Si strip in SiO2, TE0, 1.55 um', fontsize=9)


def plot_fields(ax, data):
    x, straight, bend = data
    ax.plot(x, straight, '-', color='k', lw=1.2, label='straight')
    ax.plot(x, bend, '-', color='tab:red', lw=1.2, label='bend, R = 5 um')
    for e in (-0.25, 0.25):
        ax.axvline(e, color='0.6', lw=0.7)
    ax.set_xlim(-0.8, 0.8); ax.set_xlabel('x (um) from the strip centre; + = outside of the bend'); ax.set_ylabel('Ex (unit power)')
    ax.grid(alpha=0.3); ax.legend(fontsize=7); ax.set_title('TE0 through the strip mid-plane', fontsize=9)


def read_csv(path, columns):
    with path.open(encoding='utf-8') as stream:
        data = np.loadtxt(stream, delimiter=',', ndmin=2)
    if not data.size or data.shape[1] != columns or not np.isfinite(data).all():
        raise ValueError(f'expected nonempty data with {columns} finite columns')
    return data


def read_fields(path):
    data = read_csv(path, 4)
    nx, ny = int(data[:, 0].max()) + 1, int(data[:, 1].max()) + 1
    if nx <= 0 or ny <= 0 or nx * ny != len(data):
        raise ValueError('field samples do not fill a rectangular grid')
    x = (np.arange(nx) + 0.5) * 0.01 - nx * 0.01 / 2
    return x, data[:, 2].reshape(nx, ny)[:, ny // 2], data[:, 3].reshape(nx, ny)[:, ny // 2]


panels = []
failed = False
for name, read, plot in (
    ('bend_sweep.csv', lambda path: read_csv(path, 6), plot_sweep),
    ('fields_R5.csv', read_fields, plot_fields),
):
    path = out / name
    try:
        data = read(path)
    except (OSError, ValueError) as exc:
        print(f'[FAIL] {path} {exc}', file=sys.stderr)
        failed = True
        continue
    panels.append((plot, data))

if panels:
    fig, axes = plt.subplots(1, len(panels), figsize=(5.25 * len(panels), 3.9), squeeze=False)
    for ax, (plot, data) in zip(axes[0], panels):
        plot(ax, data)
    fig.tight_layout()
    fig.savefig(out / 'bend_example.png', dpi=150)

sys.exit(int(failed))
