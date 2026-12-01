#!/usr/bin/env python3
"""Host prototype of sphere subcell fractions at the three Yee E locations.

This is an interface-geometry diagnostic, not a material update. It does not
change femtowave's staircase solver. Fractions use stratified midpoint samples
only for cells that intersect the analytic sphere surface; whole cells are
classified by exact distance bounds. The result is useful for sizing a sparse
interface list before implementing a corrective-current method.
"""

import argparse

import numpy as np


def axis(radius_nm, dx_nm, offset):
    """Symmetric lattice with enough margin to contain each intersected cube."""
    n = int(np.ceil(radius_nm / dx_nm)) + 2
    if offset == 0.0:
        return np.arange(-n, n + 1, dtype=float) * dx_nm
    if offset == 0.5:
        return (np.arange(-n, n, dtype=float) + 0.5) * dx_nm
    raise ValueError("Yee offset must be 0 or 0.5")


def classify_centres(centres, radius_nm, dx_nm):
    """Return definite interior, definite exterior, and interface masks."""
    half = dx_nm / 2.0
    closest = np.maximum(np.abs(centres) - half, 0.0)
    farthest = np.abs(centres) + half
    inside = np.sum(farthest * farthest, axis=1) <= radius_nm ** 2
    outside = np.sum(closest * closest, axis=1) >= radius_nm ** 2
    return inside, outside, ~(inside | outside)


def subcell_fractions(centres, radius_nm, dx_nm, subdivisions=8, chunk=256):
    """Metal volume fraction for a batch of interface-centred cubes."""
    if subdivisions < 1 or chunk < 1:
        raise ValueError("subdivisions and chunk must be positive")
    offsets_1d = ((np.arange(subdivisions, dtype=float) + 0.5) /
                  subdivisions - 0.5) * dx_nm
    offsets = np.stack(np.meshgrid(offsets_1d, offsets_1d, offsets_1d,
                                   indexing="ij"), axis=-1).reshape(-1, 3)
    result = np.empty(len(centres), dtype=float)
    for start in range(0, len(centres), chunk):
        batch = centres[start:start + chunk, None, :] + offsets[None, :, :]
        result[start:start + chunk] = np.mean(
            np.sum(batch * batch, axis=2) <= radius_nm ** 2, axis=1)
    return result


def yee_map(radius_nm, dx_nm, component="Ex", subdivisions=8):
    """Return positions, metal fractions, and outward normals at the interface."""
    if radius_nm <= 0 or dx_nm <= 0:
        raise ValueError("radius and spacing must be positive")
    offsets = {"Ex": (0.5, 0.0, 0.0),
               "Ey": (0.0, 0.5, 0.0),
               "Ez": (0.0, 0.0, 0.5)}
    if component not in offsets:
        raise ValueError("component must be Ex, Ey, or Ez")
    axes = [axis(radius_nm, dx_nm, o) for o in offsets[component]]
    centres = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    inside, _, interface = classify_centres(centres, radius_nm, dx_nm)
    fractions = np.zeros(len(centres), dtype=float)
    fractions[inside] = 1.0
    positions = centres[interface]
    fractions[interface] = subcell_fractions(positions, radius_nm, dx_nm,
                                             subdivisions)
    norms = np.linalg.norm(positions, axis=1)
    if np.any(norms == 0):
        raise ValueError("interface normal undefined at sphere centre")
    normals = positions / norms[:, None]
    return centres, fractions, positions, normals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--radius-nm", type=float, required=True)
    parser.add_argument("--dx-nm", type=float, required=True)
    parser.add_argument("--subdivisions", type=int, default=8)
    args = parser.parse_args()
    exact = 4 * np.pi * args.radius_nm ** 3 / 3
    for component in ("Ex", "Ey", "Ez"):
        centres, f, p, n = yee_map(args.radius_nm, args.dx_nm, component,
                                  args.subdivisions)
        staircase = np.count_nonzero(np.sum(centres * centres, axis=1) <=
                                     args.radius_nm ** 2) * args.dx_nm ** 3
        averaged = np.sum(f) * args.dx_nm ** 3
        print(f"{component}: interface cells {len(p)}; "
              f"staircase volume error {(staircase / exact - 1):+.8g}; "
              f"subcell volume error {(averaged / exact - 1):+.8g}; "
              f"max normal norm error {np.max(np.abs(np.linalg.norm(n, axis=1) - 1)):.3g}")


if __name__ == "__main__":
    main()
