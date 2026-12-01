#!/usr/bin/env python3
"""Plot example 9: dn_eff/dT against width for TE0 and TM0, and the pi-phase budget L_pi * dT_pi."""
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
path = out / 'sweep.csv'
try:
    with path.open(encoding='utf-8') as stream:
        rows = [line.strip().split(',') for line in stream if not line.startswith('#')]
    modes = {}
    for mode in ('TE0', 'TM0'):
        data = np.array([[float(row[i]) for i in (0, 3, 7)] for row in rows if row[1] == mode])
        if not data.size or not np.isfinite(data).all():
            raise ValueError(f'missing or nonfinite {mode} data')
        modes[mode] = data.T
except (OSError, ValueError, IndexError) as exc:
    print(f'[FAIL] {path} {exc}', file=sys.stderr)
    sys.exit(1)

fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.9))
for mode, col, mk in (('TE0', 'tab:blue', 'o'), ('TM0', 'tab:red', 's')):
    W, d, L = modes[mode]
    axs[0].plot(W, d * 1e4, mk + '-', color=col, ms=4, label=mode)
    axs[1].plot(W, L / 1000, mk + '-', color=col, ms=4, label=mode)
axs[0].axhline(1.8, color='0.5', lw=0.8, ls=':'); axs[0].text(0.41, 1.83, 'Si dn/dT (model input)', fontsize=7, color='0.4')
axs[0].set_ylabel('dn_eff/dT (1e-4 per K)'); axs[1].set_ylabel('L_pi x dT_pi (mm K)')
for ax in axs:
    ax.set_xlabel('strip width W (um), 0.22 um thick, SiO2 clad'); ax.grid(alpha=0.3); ax.legend(fontsize=7)
axs[0].set_title('thermo-optic response of the guided mode, 1.55 um', fontsize=9)
axs[1].set_title('pi phase: heater length x temperature rise', fontsize=9)
plt.tight_layout(); plt.savefig(out / 'phase_shifter_example.png', dpi=150)
