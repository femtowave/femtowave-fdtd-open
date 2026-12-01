#!/usr/bin/env python3
"""plot.py OUT -- Example 18 figure: left, R / T / A against wavelength (FDTD points on the TMM curves); right, the
largest difference from TMM for every run present in OUT (the example run and, if run, the evidence runs)."""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = sys.argv[1]
C = 299792.458  # nm * THz
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e6e3"
S1, S2, S3 = "#2a78d6", "#eb6834", "#1baf7a"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
tmm = np.loadtxt(os.path.join(out, "tmm.dat"), comments="#")
runs = [("uni2", "uniform 2 nm\n(the example)"), ("g8", "graded\n8 → 2 nm"), ("g16", "graded\n16 → 2 nm"),
        ("uni8", "uniform 8 nm\n(film 3 cells)")]
have = [(t, l) for t, l in runs if os.path.exists(os.path.join(out, t, "spectra.dat"))]
fd = np.loadtxt(os.path.join(out, "uni2", "spectra.dat"), comments="#")

fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.4), dpi=150, gridspec_kw={"width_ratios": [1.6, 1]})
lt, lf = C / tmm[:, 0], C / fd[:, 0]
from matplotlib.lines import Line2D
for k, (name, col, wl, dy) in enumerate((("R reflected", S1, 900, 0.05), ("T transmitted", S2, 600, 0.04), ("A absorbed", S3, 450, 0.035)), start=1):
    a.plot(lt, tmm[:, k], color=col, lw=2)
    a.plot(lf[::3], fd[::3, k], ls="none", marker="o", ms=5.5, mfc="#fcfcfb", mec=col, mew=1.6)
    j = np.argmin(abs(lt - wl)); a.text(lt[j], tmm[j, k] + dy, name, color=INK, fontsize=9.5, ha="left")
a.set_xlabel("wavelength (nm)"); a.set_ylabel("fraction of the incident power"); a.set_ylim(-0.02, 1.02)
a.grid(True, color=GRID, lw=0.8); a.set_axisbelow(True)
a.set_title("20 nm silver film in air, normal incidence", loc="left", fontsize=10.5, color=INK)
a.legend(handles=[Line2D([], [], color=MUTED, lw=2, label="TMM (exact)"), Line2D([], [], ls="none", marker="o", mfc="#fcfcfb", mec=MUTED, mew=1.6, label="femtowave (every 3rd point)")], frameon=False, fontsize=8.5, loc="center right")

def err(t):
    d = np.loadtxt(os.path.join(out, t, "spectra.dat"), comments="#")
    r = np.interp(d[:, 0], tmm[:, 0], tmm[:, 1]); tt = np.interp(d[:, 0], tmm[:, 0], tmm[:, 2])
    return max(abs(d[:, 1] - r).max(), abs(d[:, 2] - tt).max())
e = [err(t) for t, _ in have]
x = np.arange(len(have))
b.bar(x, e, width=0.55, color=[S1 if t == "uni2" else "#9b9a95" for t, _ in have])
for xi, v in zip(x, e): b.text(xi, v * 1.15, f"{v:.1e}", ha="center", fontsize=8.5, color=INK)
b.axhline(2e-3, color=MUTED, lw=1, ls=(0, (4, 3))); b.text(0.02, 2.25e-3, "tolerance 2e-3", transform=b.get_yaxis_transform(), ha="left", fontsize=8.5, color=MUTED)
b.set_yscale("log"); b.set_xticks(x); b.set_xticklabels([l for _, l in have], fontsize=8.5)
b.set_ylabel("largest |ΔR|, |ΔT| from TMM"); b.grid(True, axis="y", color=GRID, lw=0.8); b.set_axisbelow(True)
b.set_ylim(min(e) / 3, max(max(e), 2e-3) * 4)
b.set_title("error by grid setting", loc="left", fontsize=10.5, color=INK)
fig.tight_layout(); fig.savefig(os.path.join(out, "silver_film.png"))
