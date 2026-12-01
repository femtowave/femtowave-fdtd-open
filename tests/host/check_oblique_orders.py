#!/usr/bin/env python3
"""Host check of the order-resolved monitor of --scene pbc-oblique (--monitor orders | order0).

Usage: check_oblique_orders.py FEMTOWAVE_BINARY WORKDIR

Runs one small diffracting sphere-on-slab lattice (12 x 10 x 120 cells, 20 deg p at lref 15, azimuth 30 deg, band
10-20 cells: three orders propagate at the band edge) with the full-plane monitor and the order monitor, and judges
the gates registered here before the first run:

  O1  --orders-all (every bin) vs --monitor plane: max |dR|, |dT| <= 1e-10    (discrete Parseval is exact)
  O2  --monitor orders (bins propagating at the band edge) vs plane: max |dR|, |dT| <= 1e-4
      (1e-4 is the ruler this scene is validated with against the discrete TMM, docs/pbc_oblique.md; the monitor must
      not add an error of that size)
  O3  reverse: FDTD_BLOCH_BUG_ORDERS=1 (Bloch phase removed with -kx) must break O2: max |dR|, |dT| > 1e-4
  O4  the per-order file sums back to the main file: max |sum_mn R_mn - R|, |sum_mn T_mn - T| <= 1e-10
  O5  the default monitor writes no order file and no monitor comment (the plane output keeps its form)

Exit 0 if all pass, 1 if a gate fails, 2 if a run fails.
"""
import os
import subprocess
import sys

import numpy as np

CASE = ["--scene", "pbc-oblique", "--nx", "12", "--ny", "10", "--nz", "120", "--pml", "20",
        "--sphere", "6", "5", "60", "3", "4", "--layer", "64", "70", "2.25", "--deg", "20", "--lref", "15",
        "--phi", "30", "--pol", "p", "--lmin", "10", "--lmax", "20", "--nf", "21", "--taper", "0.5", "--steps", "3000"]


def run(fw, work, tag, extra, env_extra=None):
    out = os.path.join(work, tag + ".dat")
    env = dict(os.environ)
    env.pop("FDTD_BLOCH_BUG_ORDERS", None)
    if env_extra:
        env.update(env_extra)
    r = subprocess.run([fw, *CASE, *extra, "--out", out], capture_output=True, text=True, env=env, timeout=600)
    if r.returncode != 0:
        print(f"[VOID] {tag}: exit {r.returncode}\n{r.stdout}{r.stderr}")
        sys.exit(2)
    return out


def rt(path):
    a = np.loadtxt(path)
    return a[:, 0], a[:, 4], a[:, 5]


def main():
    fw, work = sys.argv[1], sys.argv[2]
    os.makedirs(work, exist_ok=True)
    ok = True
    p = run(fw, work, "plane", [])
    a = run(fw, work, "all", ["--monitor", "orders", "--orders-all"])
    o = run(fw, work, "orders", ["--monitor", "orders"])
    b = run(fw, work, "reverse", ["--monitor", "orders"], {"FDTD_BLOCH_BUG_ORDERS": "1"})
    _, Rp, Tp = rt(p)

    def diff(path):
        _, R, T = rt(path)
        return max(np.abs(R - Rp).max(), np.abs(T - Tp).max())

    for gate, path, tol, must_exceed in (("O1 every bin vs plane", a, 1e-10, False),
                                         ("O2 propagating orders vs plane", o, 1e-4, False),
                                         ("O3 reverse (-kx) breaks O2", b, 1e-4, True)):
        d = diff(path)
        good = d > tol if must_exceed else d <= tol
        ok &= good
        print(f"{'[OK]' if good else '[FAIL]'} {gate}: max |dR|,|dT| = {d:.3e} ({'>' if must_exceed else '<='} {tol:g})")
    for tag, path in (("orders", o), ("every bin", a)):
        om, R, T = rt(path)
        O = np.loadtxt(path[:-4] + "_orders.dat")
        Rs = np.array([O[O[:, 0] == w, 4].sum() for w in om])
        Ts = np.array([O[O[:, 0] == w, 5].sum() for w in om])
        d = max(np.abs(Rs - R).max(), np.abs(Ts - T).max())
        good = d <= 1e-10
        ok &= good
        print(f"{'[OK]' if good else '[FAIL]'} O4 per-order sums ({tag}): max deviation {d:.3e} (<= 1e-10)")
    with open(p) as f:
        head = [line for line in f if line.startswith("#")]
    good = not os.path.exists(p[:-4] + "_orders.dat") and not any("monitor=" in line for line in head)
    ok &= good
    print(f"{'[OK]' if good else '[FAIL]'} O5 default monitor: no order file, no monitor comment")
    print("oblique order monitor checks " + ("passed" if ok else "FAILED"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
