#!/usr/bin/env python3
"""Example 5, Python part: extinction of a silver dimer (two r = 20 nm spheres along E) for several gaps.

    python3 examples/07_structure_file/gap_scan.py            # gaps 2, 4, 8, 16 nm, 60000 steps each
    python3 examples/07_structure_file/gap_scan.py 4 8        # chosen gaps

Prints the wavelength of the largest extinction for each gap and writes gap_scan.dat (lambda, Q_ext per gap) next to
the runs. Expectation from the physics (not a measured result): the coupled-plasmon peak moves to longer wavelengths
as the gap closes. Measured values: TODO(gpu).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "python"))
import numpy as np  # noqa: E402
import femtowave as fw  # noqa: E402

gaps = [float(g) for g in sys.argv[1:]] or [2.0, 4.0, 8.0, 16.0]
R = 20.0
out = os.path.join(HERE, "out", "gap_scan"); os.makedirs(out, exist_ok=True)
cols, lam = [], None
for g in gaps:
    s = fw.Structure()
    ag = s.material_file("silver", os.path.join(ROOT, "materials", "Ag_SCP_M3.json"))
    d = R + g / 2                                    # centre offset of each sphere
    s.sphere("particle", ag, center=(-d, 0, 0), radius=R, repeat=(2, (2 * d, 0, 0)))
    reach = s.reach()
    grid_n = 2 * int(np.ceil(reach)) + 60            # the same margins as 140 cells around r = 40 nm
    r = fw.OpenSpace(s, grid_n=grid_n, nfreq=50, steps=60000).run(os.path.join(out, f"gap{g:g}"))
    lam = r.lambda_nm; cols.append(r.q_ext)
    print(f"gap {g:5.1f} nm: grid {grid_n}, EXT peak {r.lambda_nm[r.q_ext.argmax()]:6.1f} nm, "
          f"sigma_ext max {r.sigma_ext_nm2.max():9.1f} nm^2  ({r.us_per_step or float('nan'):.0f} us/step)")
np.savetxt(os.path.join(out, "gap_scan.dat"), np.column_stack([lam] + cols),
           header="lambda_nm " + " ".join(f"Qext_gap{g:g}nm" for g in gaps))
