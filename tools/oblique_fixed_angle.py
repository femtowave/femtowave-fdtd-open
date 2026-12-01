#!/usr/bin/env python3
"""Plan fixed-k_par pbc-oblique runs and reconstruct fixed-angle power spectra."""
import argparse
from dataclasses import dataclass
from itertools import chain
import math
import os
from pathlib import Path
import re
import shlex
import sys

import numpy as np

from o4gate import check_angles

# The solver prints kx and ky to ten places after the decimal point.
KP_TOL = 8e-11
MANAGED = {"--scene", "--deg", "--lref", "--lmin", "--lmax", "--pol", "--phi", "--nf", "--out"}


@dataclass(frozen=True)
class PlannedRun:
    kp: float
    deg: float
    lref: float


def plan_runs(angles, lmin, lmax, max_dsin):
    angles = tuple(angles)
    if not angles or not all(math.isfinite(a) and 0 <= a < 90 for a in angles):
        raise ValueError("target angles must be finite and in [0, 90) degrees")
    if not (0 < lmin < lmax < math.inf and 0 < max_dsin <= 1):
        raise ValueError("require finite 0 < lmin < lmax and 0 < max-dsin <= 1")
    wmin, wmax = 2 * math.pi / lmax, 2 * math.pi / lmin
    if not 0 < wmin < wmax < math.inf:
        raise ValueError("wavelength band must give a finite, increasing omega grid")
    smax = math.sin(math.radians(max(angles)))
    if smax == 0:
        return [PlannedRun(0, 0, lmin)]
    # Set the spacing at the long-wave edge, where a given dk spans the most
    # sin(theta). Keep the upper bracket below vacuum grazing on every row.
    step = wmin * min(max_dsin, (1 - smax) / 2)
    span = wmax * smax
    if not math.isfinite(span) or step <= 2 * KP_TOL or span / step > 9999:
        raise ValueError("sweep is too fine or large for the wavevector header precision and 10000-run limit")
    intervals = math.ceil(span / step)
    if span / intervals <= 2 * KP_TOL:
        raise ValueError("planned wavevectors are indistinguishable at solver header precision")
    return [PlannedRun(k, math.degrees(math.asin(k / wmax)), lmin)
            for k in np.linspace(0, span, intervals + 1)]


def number(value):
    return str(int(value)) if int(value) == value else repr(float(value))


def solver_command(exe, run, lmin, lmax, nf, pol, phi, output, extra):
    return [str(exe), "--scene", "pbc-oblique", *extra, "--deg", number(run.deg),
            "--lref", number(run.lref), "--lmin", number(lmin), "--lmax", number(lmax),
            "--nf", str(nf), "--pol", pol, "--phi", number(phi), "--out", str(output)]


@dataclass(frozen=True)
class SampleRun:
    path: Path
    kx: float
    ky: float
    pol: str
    phi: float
    lref: float
    settings: tuple
    rows: np.ndarray
    usable: np.ndarray

    @property
    def kp(self):
        return math.hypot(self.kx, self.ky)


def read_run(path):
    path = Path(path)
    with path.open(encoding="utf-8") as stream:
        first = stream.readline()
        meta = stream.readline()
        if not first.startswith("# femtowave pbc-oblique  kx="):
            raise ValueError(f"{path}: expected a pbc-oblique power spectrum")
        fields = dict(re.findall(r"(\w+)=([^\s]+)", first))
        setup = re.search(r"\bgrid (\d+x\d+x\d+)  steps (\d+)\b", first)
        phi_field = re.search(r"\bphi=([^ ]+) deg", meta)
        lref_field = re.search(r"\blref=([^ ]+) cells", meta)
        if setup is None or phi_field is None or lref_field is None:
            raise ValueError(f"{path}: missing pbc-oblique setup or wavevector metadata")
        try:
            kx, ky, dt, dx_nm = (float(fields[k]) for k in ("kx", "ky", "S", "dx_nm"))
            pol = fields["pol"]
            phi = float(phi_field[1])
            lref = float(lref_field[1])
        except (KeyError, ValueError) as exc:
            raise ValueError(f"{path}: invalid pbc-oblique run header") from exc
        monitor, replay = "plane", ()
        for line in stream:
            if line.startswith("# monitor="):
                monitor = line.split()[1].split("=")[1].rstrip(":")
            if line.startswith("# dt_code="):
                replay = tuple(line.split()[1:])
                field_dt = re.search(r"\bdt_field_code=([^\s]+)", line)
                if field_dt is None:
                    raise ValueError(f"{path}: missing field time step in replay header")
                dt = float(field_dt[1])
            if not line.lstrip().startswith("#") and line.strip():
                rows = np.loadtxt(chain((line,), stream), ndmin=2)
                break
        else:
            raise ValueError(f"{path}: empty spectrum")

    if not (pol in ("s", "p") and math.isfinite(phi) and 0 < dt < 1 and
            0 < dx_nm < math.inf and 0 < lref < math.inf):
        raise ValueError(f"{path}: invalid polarization, azimuth, Courant number, cell size or reference wavelength")
    if rows.shape[1] != 8:
        raise ValueError(f"{path}: expected eight pbc-oblique columns")
    w = rows[:, 0]
    if not np.all(np.isfinite(rows[:, :3]) & (rows[:, :3] > 0)) or np.any(np.diff(w) <= 0):
        raise ValueError(f"{path}: expected positive wavelengths and strictly increasing positive omega")
    kp = math.hypot(kx, ky)
    try:
        check_angles(rows, kp)
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc
    phi = (phi + 180) % 360 - 180
    az = math.radians(phi)
    if math.hypot(kx - kp * math.cos(az), ky - kp * math.sin(az)) > KP_TOL * 2 + kp * 1e-5:
        raise ValueError(f"{path}: azimuth disagrees with signed kx, ky")
    # The vacuum angle column can be real even when the Yee normal wavevector is not.
    transverse = (2 * math.sin(kx / 2))**2 + (2 * math.sin(ky / 2))**2
    normal = (2 / dt * np.sin(w * dt / 2))**2 - transverse
    usable = ((rows[:, 3] >= 0) & (rows[:, 3] < 90) & (kp < w) &
              (normal > 0) & (normal < 4) &
              np.isfinite(rows[:, 4:]).all(axis=1) & (rows[:, 7] > 0))
    settings = (*setup.groups(), dt, dx_nm, monitor, replay)
    return SampleRun(path, kx, ky, pol, phi, lref, settings, rows, usable)


def sweep(paths):
    runs = sorted((read_run(path) for path in paths), key=lambda run: run.kp)
    if not runs:
        raise ValueError("supply at least one run")
    first = runs[0]
    for previous, run in zip(runs, runs[1:]):
        if run.kp - previous.kp <= 2 * KP_TOL:
            raise ValueError(f"{run.path}: duplicate or unresolved k_par")
        if (run.pol, run.phi, run.settings) != (first.pol, first.phi, first.settings):
            raise ValueError(f"{run.path}: sweep settings differ (polarization, azimuth, grid, steps, dt, cell size or monitor)")
        if not np.array_equal(run.rows[:, :3], first.rows[:, :3]):
            raise ValueError(f"{run.path}: sweep needs identical frequency and wavelength grids")
    return runs


def interpolate(runs, angle):
    """Linearly interpolate R, T and R+T between adjacent usable nodes at each omega."""
    if not math.isfinite(angle) or not 0 <= angle < 90:
        raise ValueError("target angle must be finite and in [0, 90) degrees")
    grid = runs[0].rows[:, :3]
    target = grid[:, 0] * math.sin(math.radians(angle))
    ks = np.array([run.kp for run in runs])
    powers = np.full((len(grid), 3), np.nan)
    used = np.zeros(len(runs), dtype=int)
    for row, (k, right) in enumerate(zip(target, np.searchsorted(ks, target))):
        left = right - 1
        # Snap to a sampled node within the output header's rounding error.
        for index in (right, left):
            if 0 <= index < len(ks) and abs(k - ks[index]) <= KP_TOL:
                if runs[index].usable[row]:
                    powers[row] = runs[index].rows[row, 4:7]
                    used[index] += 1
                break
        else:
            if left >= 0 and right < len(ks) and runs[left].usable[row] and runs[right].usable[row]:
                t = (k - ks[left]) / (ks[right] - ks[left])
                powers[row] = (1 - t) * runs[left].rows[row, 4:7] + t * runs[right].rows[row, 4:7]
                used[[left, right]] += 1
    return np.column_stack((grid, np.full(len(grid), angle), powers)), used


def write_curve(runs, angle, output):
    curve, used = interpolate(runs, angle)
    covered = np.count_nonzero(np.isfinite(curve[:, 4]))
    header = [
        f"femtowave fixed-angle spectrum: theta_vac_deg={number(angle)} pol={runs[0].pol} phi={runs[0].phi:g}",
        "interpolation_order=1 (linear in k_par at each omega; k_target=omega*sin(theta), c=1)",
        f"coverage={covered}/{len(curve)} rows; nan=missing; no extrapolation or bridging unusable nodes",
        f"omega_range=[{curve[0, 0]:.12e}, {curve[-1, 0]:.12e}] (cell units)",
    ]
    for run, count in zip(runs, used):
        try:
            source = os.path.relpath(run.path, Path(output).parent)
        except ValueError:  # Windows paths on different drives
            source = str(run.path)
        header.append(f"input={source!r} kx={run.kx:.10f} ky={run.ky:.10f} used_rows={count}")
    header.append("omega lambda_cells lambda_nm theta_vac_deg R T R+T")
    np.savetxt(output, curve, fmt="%.12e", header="\n".join(header))
    return covered, len(curve)


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    extra = []
    if args[:1] == ["plan"] and "--" in args:
        split = args.index("--")
        args, extra = args[:split], args[split + 1:]
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    plan = modes.add_parser("plan", help="print POSIX shell commands; arguments after -- go to the solver")
    plan.add_argument("--angles", type=float, nargs="+", required=True)
    plan.add_argument("--lmin", type=float, required=True, help="shortest wavelength in cells")
    plan.add_argument("--lmax", type=float, required=True, help="longest wavelength in cells")
    plan.add_argument("--max-dsin", type=float, default=0.05, help="maximum sin(theta) spacing at the long-wave edge")
    plan.add_argument("--nf", type=int, default=61)
    plan.add_argument("--pol", choices=("s", "p"), required=True)
    plan.add_argument("--phi", type=float, default=0, help="azimuth in degrees")
    plan.add_argument("--solver", default="bin/femtowave")
    plan.add_argument("--out-dir", type=Path, default=Path("oblique_sweep"))
    collect = modes.add_parser("collect", help="interpolate fixed-angle spectra from a sweep")
    collect.add_argument("files", type=Path, nargs="+")
    collect.add_argument("--angles", type=float, nargs="+", required=True)
    collect.add_argument("--out-dir", type=Path, default=Path("."))
    opt = parser.parse_args(args)
    try:
        if opt.action == "plan":
            conflict = MANAGED.intersection(extra)
            if conflict:
                raise ValueError(f"solver arguments cannot override {', '.join(sorted(conflict))}")
            if opt.nf < 2 or not math.isfinite(opt.phi):
                raise ValueError("a broadband sweep needs nf >= 2 and a finite azimuth")
            runs = plan_runs(opt.angles, opt.lmin, opt.lmax, opt.max_dsin)
            phi = (opt.phi + 180) % 360 - 180
            print(f"# {len(runs)} fixed-k_par runs; max delta sin(theta) <= {opt.max_dsin:g} at lmax")
            for i, run in enumerate(runs):
                directory = opt.out_dir / f"k_{i:04d}"
                print(shlex.join(["mkdir", "-p", "--", directory.as_posix()]))
                cmd = solver_command(opt.solver, run, opt.lmin, opt.lmax, opt.nf, opt.pol,
                                     phi, (directory / "bloch_rt.dat").as_posix(), extra)
                print(shlex.join(cmd))
        else:
            if not all(math.isfinite(a) and 0 <= a < 90 for a in opt.angles):
                raise ValueError("target angles must be finite and in [0, 90) degrees")
            runs = sweep(opt.files)
            targets = {angle: opt.out_dir / f"fixed_angle_{number(angle)}.dat" for angle in opt.angles}
            if {p.resolve() for p in opt.files} & {p.resolve() for p in targets.values()}:
                raise ValueError("output would overwrite an input spectrum")
            opt.out_dir.mkdir(parents=True, exist_ok=True)
            for angle, output in targets.items():
                covered, total = write_curve(runs, angle, output)
                print(f"{output}: {covered}/{total} rows covered")
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
