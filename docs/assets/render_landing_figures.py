#!/usr/bin/env python3
"""Render the landing page figures from registered example data.

See FIGURES_PROVENANCE.md for archive inputs and reproduction commands.
"""
import argparse
import json
from pathlib import Path
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patheffects import withStroke
from matplotlib.patches import Circle, Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools")]
from femtowave import adjoint, design, flux, optimize
from wg_gate import load as load_waveguide

DPI = 200
HERO_WAVELENGTH_NM = 6083
COLORS = ("#0072b2", "#d55e00", "#009e73")
MODEL_FILL = "#e1edf3"


def fields(log, pattern):
    match = re.search(pattern, log, re.MULTILINE)
    if match is None:
        raise ValueError(f"Missing run metadata matching {pattern}")
    return match.groups()


def table(path, columns):
    values = np.loadtxt(path, usecols=columns, ndmin=2)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError(f"Missing finite samples in {path.name}")
    return values


def model_axes(ax, xlim, ylim, xlabel, ylabel):
    ax.set(xlim=xlim, ylim=ylim, xlabel=xlabel, ylabel=ylabel, aspect="equal")
    ax.spines[["top", "right"]].set_visible(True)


def result_axes(ax, xlabel, ylabel, title):
    ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
    ax.grid(alpha=0.23, linewidth=0.4)
    ax.set_axisbelow(True)


def save(fig, out, name, facecolor="white"):
    fig.savefig(out / name, dpi=DPI, facecolor=facecolor)
    plt.close(fig)


def thumb():
    return plt.subplots(1, 2, figsize=(4.8, 2.4), layout="constrained")


def sphere_geometry(path):
    log = (path / "log.txt").read_text(encoding="utf-8")
    dx, = map(float, fields(log, r"Grid: grid\.dx=(?:grid\.dy=grid\.dz=)?([\d.]+) nm"))
    nx, nz, ny = map(int, fields(log, r"grid\.Nx=(\d+), grid\.Nz=(\d+), grid\.Ny=(\d+)"))
    pml, = map(int, fields(log, r"\[GEOM\] FDTD_PML_NM=\S+ -> (\d+) cells"))
    centre, = map(float, fields(log, r"centre cell ([\d.]+)"))
    structure = json.loads((path / "zns_r1300.json").read_text(encoding="utf-8"))
    sphere, = structure["objects"]
    if structure["units"] != "nm" or sphere["shape"] != "sphere" or sphere["center"] != [0, 0, 0]:
        raise ValueError("Expected the registered centered sphere")
    return (nx, nz, ny), dx / 1000, pml, centre, sphere["radius"] / 1000


def sphere_model(ax, shape, dx, pml, radius):
    nx, nz, _ = shape
    w, h = nx * dx, nz * dx
    depth = pml * dx
    ax.set_facecolor("#dadce0")
    ax.add_patch(Rectangle((-w / 2 + depth, -h / 2 + depth), w - 2 * depth, h - 2 * depth,
                           facecolor="white", edgecolor="black", linewidth=0.65))
    ax.add_patch(Circle((0, 0), radius, facecolor=MODEL_FILL, edgecolor="black", linewidth=0.7))
    ax.text(0, 0, "Sphere", ha="center", va="center", fontsize=6.5)
    ax.text(0, h / 2 - depth / 2, "CPML", ha="center", va="center", fontsize=6.5)
    model_axes(ax, (-w / 2, w / 2), (-h / 2, h / 2), "x (µm)", "z (µm)")
    ax.set_title("Sphere and domain")


def sphere_thumbnail(out, archive):
    geometry = sphere_geometry(archive)
    fig, (ax, plot) = thumb()
    shape, dx, pml, _, radius = geometry
    sphere_model(ax, shape, dx, pml, radius)

    for name, style in (("mie.dat", "--"), ("fdtd_spectra_opt20_baselinecli_structure.dat", "-")):
        data = table(archive / name, (0, 1, 3))
        for col, color, label in zip((1, 2), COLORS, ("Extinction", "Scattering")):
            plot.plot(data[:, 0] / 1000, data[:, col], style, color=color, lw=0.95,
                      label=label if style == "-" else None)
    result_axes(plot, "Wavelength (µm)", "Efficiency", "Scattering spectrum")
    plot.legend(loc="best", title="FDTD —   Mie – –", title_fontsize=6, fontsize=6, frameon=False)
    save(fig, out, "ex1_thumb.png")


def sphere_snapshot(archive, step, shape, dx, centre):
    nx, nz, ny = shape
    # Snapshot has six consecutive blocks of owned x planes, with y fastest
    # and a different padded (z, y) shape for each Yee component.
    yz = [(nz + 2, ny + 2), (nz + 2, ny + 1), (nz + 1, ny + 2),
          (nz + 1, ny + 1), (nz + 2, ny + 1), (nz + 1, ny + 2)]
    data = np.memmap(archive / f"dump_{step}.bin", dtype="<f4", mode="r")
    sizes = [nx * a * b for a, b in yz]
    if data.size != sum(sizes):
        raise ValueError("Snapshot length differs from the fp32 dump layout")
    ex, ey, ez = [data[offset:offset + size].reshape(nx, *shape)
                  for offset, size, shape in zip(np.cumsum([0, *sizes]), sizes[:3], yz[:3])]

    # x plane 0 in the dump is solver index 1. Average the adjacent
    # half-cell samples onto integer Yee nodes at y = 0 before taking |E|.
    j = int(centre)
    x = (np.arange(2, nx + 1) - centre) * dx
    z = (np.arange(2, nz + 1) - centre) * dx
    ex_plane = 0.5 * (ex[:-1, 2:nz + 1, j] + ex[1:, 2:nz + 1, j])
    ey_plane = 0.5 * (ey[1:, 2:nz + 1, j - 1] + ey[1:, 2:nz + 1, j])
    ez_plane = 0.5 * (ez[1:, 1:nz, j] + ez[1:, 2:nz + 1, j])
    return x, z, np.sqrt(ex_plane**2 + ey_plane**2 + ez_plane**2)


def sphere_dft_plane(region, dx, centre):
    if (region.lambda_nm.size != 1 or region.nsteps_run <= 0
            or not np.allclose([region.dx, region.dy, region.dz], dx * 1e-6, atol=0)
            or region.centre != (centre, centre, centre)):
        raise ValueError("Expected a single-frequency region on the registered sphere grid")
    box = region.box
    j = int(centre) - box.j0
    if not 0 < j < region.ex.shape[2]:
        raise ValueError("The region needs both Yee samples adjacent to y = 0")
    x = (np.arange(box.i0 + 1, box.i1 + 1) - centre) * dx
    z = (np.arange(box.k0 + 1, box.k1 + 1) - centre) * dx
    ex = 0.5 * (region.ex[:-1, 1:, j, 0] + region.ex[1:, 1:, j, 0])
    ey = 0.5 * (region.ey[1:, 1:, j - 1, 0] + region.ey[1:, 1:, j, 0])
    ez = 0.5 * (region.ez[1:, :-1, j, 0] + region.ez[1:, 1:, j, 0])
    return x, z, np.sqrt(abs(ex)**2 + abs(ey)**2 + abs(ez)**2)


def incident_amplitude(region, reference, dx, centre):
    if (reference.box != region.box or reference.nsteps_run != region.nsteps_run
            or reference.dt != region.dt or not np.array_equal(reference.omega, region.omega)
            or not np.array_equal(reference.lambda_nm, region.lambda_nm)):
        raise ValueError("The sphere and incident DFTs must share a grid, frequency and time window")
    x, z, incident = sphere_dft_plane(reference, dx, centre)
    centre_sample = incident[np.ix_(x == 0, z == 0)]
    if centre_sample.size != 1:
        raise ValueError("The incident DFT must contain the sphere centre")
    amplitude = centre_sample.item()
    if not np.isfinite(amplitude) or amplitude <= 0:
        raise ValueError("The incident amplitude at the sphere centre must be finite and positive")
    return amplitude


def sphere_hero(out, archive, step, incident_file):
    shape, dx, pml, centre, radius = sphere_geometry(archive)
    nx, nz, _ = shape
    if step is None:
        region = design.read_region(str(archive / "sphere_plane.bin"))
        x, z, magnitude = sphere_dft_plane(region, dx, centre)
        if not np.isclose(region.lambda_nm[0], HERO_WAVELENGTH_NM, rtol=0, atol=1e-6):
            raise ValueError("Expected the registered 6083 nm hero capture")
        reference = design.read_region(str(incident_file))
        magnitude /= incident_amplitude(region, reference, dx, centre)
        # Centre the plot within the co-located samples inside the TF/SF box.
        half_x, half_z = min(-x[0], x[-1]), min(-z[0], z[-1])
        title = f"Frequency-domain electric field at {HERO_WAVELENGTH_NM / 1000:.3f} µm"
        scale = r"$|E| / |E_{\mathrm{inc}}|$"
    else:
        x, z, magnitude = sphere_snapshot(archive, step, shape, dx, centre)
        half_x, half_z = (nx / 2 - pml) * dx, (nz / 2 - pml) * dx
        title = f"Electric field after step {step}"
        scale = "|E| (V/m)"
    keep_x = abs(x) <= half_x
    keep_z = abs(z) <= half_z
    plane = magnitude[np.ix_(keep_x, keep_z)]
    if not plane.size or not np.isfinite(plane).all() or plane.max() <= 0:
        raise ValueError("The plotted plane must have finite, nonzero field")
    zs, xs = z[keep_z], x[keep_x]
    ink = "#0f1419"
    fig = plt.figure(figsize=(8, 5), facecolor=ink)
    ax = fig.add_axes([0.0, 0.0, 0.84, 1.0])
    ax.set_facecolor(ink)
    # bicubic display of the co-located samples (the data are not resampled; only the screen rendering is smooth)
    im = ax.imshow(plane, origin="lower", cmap="magma", vmin=0, interpolation="bicubic",
                   extent=(zs[0], zs[-1], xs[0], xs[-1]))
    ax.add_patch(Circle((0, 0), radius, fill=False, edgecolor="white", linewidth=0.9, linestyle=(0, (4, 3)), alpha=0.85))
    ax.annotate("", xy=(zs[0] + 0.30 * (zs[-1] - zs[0]), xs[-1] * 0.80), xytext=(zs[0] + 0.06 * (zs[-1] - zs[0]), xs[-1] * 0.80),
                arrowprops=dict(arrowstyle="-|>", color="white", lw=1.3, mutation_scale=12))
    ax.text(zs[0] + 0.06 * (zs[-1] - zs[0]), xs[-1] * 0.70, "incident light", color="white", size=9, alpha=0.9)
    bar_z0 = zs[-1] - 0.06 * (zs[-1] - zs[0]) - 1.0
    ax.plot([bar_z0, bar_z0 + 1.0], [xs[0] * 0.86] * 2, color="white", lw=2, solid_capstyle="butt")
    ax.text(bar_z0 + 0.5, xs[0] * 0.80, "1 µm", color="white", size=9, ha="center", va="bottom")
    ax.text(zs[0] + 0.06 * (zs[-1] - zs[0]), xs[0] * 0.86, f"λ = {HERO_WAVELENGTH_NM / 1000:.2f} µm", color="white", size=9, va="center", alpha=0.9)
    ax.set_xlim(zs[0], zs[-1]); ax.set_ylim(xs[0], xs[-1]); ax.set_aspect("equal"); ax.axis("off")
    cax = fig.add_axes([0.875, 0.18, 0.02, 0.64])
    bar = fig.colorbar(im, cax=cax)
    bar.outline.set_visible(False)
    bar.set_label(scale, size=10, color="white")
    bar.ax.tick_params(labelsize=9, colors="white", length=0)
    save(fig, out, "hero_fdtd.png", facecolor=ink)


def cylinder_thumbnail(out, archive):
    log = (archive / "log.txt").read_text(encoding="utf-8")
    r, h, period = map(float, fields(log, r"^Geometry: r=([\d.]+) um, h=([\d.]+) um, p=([\d.]+) um"))
    fig, (ax, plot) = thumb()
    extent = (-period / 2, period / 2)
    ax.add_patch(Circle((0, 0), r, facecolor=MODEL_FILL, edgecolor="black", linewidth=0.7))
    model_axes(ax, extent, extent, "x (µm)", "y (µm)")
    ax.set(xticks=[-3, 0, 3], yticks=[-3, 0, 3], title="Periodic unit cell")
    ax.text(0, 0, "Doped Si", ha="center", va="center", fontsize=6)
    ax.text(0, -0.79 * period / 2, f"Height {h:g} µm along z", ha="center", va="center", fontsize=6)

    data = table(archive / "spectra.dat", (0, 1, 2, 3))
    ref = table(ROOT / "examples/registered/14_doped_si_cylinders/reference_rcwa_M15.dat", (0, 1, 2, 3))
    for col, color, label in zip((1, 2, 3), COLORS, ("R", "T", "A")):
        plot.plot(ref[:, 0], ref[:, col], "-", color=color, lw=0.7)
        plot.plot(data[:, 0], data[:, col], "+", color=color, ms=3, mew=0.65, label=label)
    result_axes(plot, "Frequency (THz)", "Power fraction", "Reflection, transmission & loss")
    plot.set(ylim=(-0.04, 1.18), yticks=np.arange(0, 1.01, 0.2))
    plot.legend(loc="upper center", ncols=3, title="FDTD +   RCWA line", title_fontsize=6,
                fontsize=6, frameon=False, handletextpad=0.15, columnspacing=0.9)
    save(fig, out, "ex2_thumb.png")


def waveguide_thumbnail(out, archive, mode_file):
    head, inc, planes = load_waveguide(archive / "w0.50_fp32.dat")
    last = max(planes)
    relative = np.array(sorted(planes[last]))
    if len(relative) != 5 or set(relative) != set(inc) or 0.0 not in inc or inc[0.0] == 0:
        raise ValueError("Expected five registered waveguide frequencies")
    power = np.array([abs(planes[last][f]["ap"] / inc[0.0])**2 for f in relative])
    if not np.isfinite(power).all():
        raise ValueError("Non-finite forward mode power")
    log = (archive / "w0.50_fp32.dat.log").read_text(encoding="utf-8")
    nx, ny, nz, pml = map(int, fields(log, r"\[WG\] grid (\d+) x (\d+) x (\d+), CPML (\d+)"))
    width_cells, height_cells = map(float, fields(log, r"strip ([\d.]+) x ([\d.]+) cells"))
    w = 0.50
    dx = w / width_cells
    h = height_cells * dx
    length = nz * dx
    f0 = 299.792458 / (float(head["lambda0_cells"]) * dx)
    frequency = f0 * (1 + relative)

    with mode_file.open(encoding="utf-8") as stream:
        k2 = float(stream.readline().removeprefix("# K2="))
        mode = np.loadtxt(stream)
    if not np.isclose(k2, float(head["K2"]), rtol=1e-9, atol=0):
        raise ValueError("TE0 eigenvalue differs from the archived FDTD mode")
    if mode.shape != (nx, ny) or not np.isfinite(mode).all() or mode.max() <= 0:
        raise ValueError("Unexpected TE0 array")
    # Ex is an existing, staggered mode component. Use sample-center extents.
    x = (np.arange(nx) + 0.5 - nx / 2) * dx
    y = (np.arange(ny) - ny / 2) * dx
    fig = plt.figure(figsize=(4.8, 2.4), layout="constrained")
    layout = fig.add_gridspec(1, 2)
    left = layout[0].subgridspec(2, 1, height_ratios=[3.2, 1])
    ax = fig.add_subplot(left[0])
    profile = ax.pcolormesh(x, y, mode.T / mode.max(), cmap="viridis", shading="nearest",
                            vmin=0, vmax=1)
    bar = fig.colorbar(profile, ax=ax, ticks=[0, 1], pad=0.025, shrink=0.8)
    bar.set_label("|Eₓ| / max", fontsize=6)
    bar.ax.tick_params(labelsize=5.5, length=2)
    ax.add_patch(Rectangle((-w / 2, -h / 2), w, h, fill=False, edgecolor="black", linewidth=0.7))
    model_axes(ax, (-0.65, 0.65), (-0.49, 0.49), "x (µm)", "y (µm)")
    ax.set(title="Mode-solver eigenmode\n(not an FDTD field)", xticks=[-0.5, 0, 0.5],
           yticks=[-0.4, 0, 0.4])
    guide = fig.add_subplot(left[1])
    guide.add_patch(Rectangle((0, -w / 2), length, w, facecolor=MODEL_FILL,
                              edgecolor="black", linewidth=0.6))
    for start in (0, length - pml * dx):
        guide.add_patch(Rectangle((start, -w / 2), pml * dx, w, facecolor="#aeb5bd",
                                  edgecolor="black", linewidth=0.5))
    guide.set(xlim=(0, length), ylim=(-w / 2, w / 2), yticks=[],
              xticks=[0, 2, length], xlabel="Guide length z (µm)", aspect="equal")
    guide.tick_params(axis="x", length=2)

    plot = fig.add_subplot(layout[1])
    plot.plot(frequency, power, "o-", color=COLORS[0], lw=0.9, ms=3)
    plot.set(ylim=(0, 1.09), xticks=np.round(frequency, 1))
    plot.tick_params(axis="x", labelsize=5.8)
    result_axes(plot, "Frequency (THz)", f"Power / incident at {f0:.1f} THz",
                f"Forward TE₀ spectrum\nz = {last * dx:g} µm")
    save(fig, out, "ex3_thumb.png")


def electric_arrays(region):
    return region.ex, region.ez, region.ey


CASE_D_PATCH = flux.Patch(k=0, i0=0, i1=20, j0=0, j1=20, normal=1.0)


def replay_case_d(run, log):
    """Recover accepted iterations from the saved forward and adjoint DFTs."""
    pairs = re.findall(
        r"^\s+pair\s+(\d+): s ([\d.]+)\s+J ([\d.]+)\s+dJ/ds ([+-][\d.e+-]+)",
        log, re.MULTILINE)
    s_end, j_end, count = fields(log, r"start s0 [\d.]+: s ([\d.]+)\s+J ([\d.]+)\s+pairs (\d+)")
    if [int(row[0]) for row in pairs] != list(range(1, int(count) + 1)):
        raise ValueError("Objective evaluation history is incomplete")

    vac = design.read_region(str(run / "vacuum/s1/probe_dft.bin"))
    normalisation, _ = flux.FluxObjective(CASE_D_PATCH)(
        electric_arrays(vac), vac.omega, vac.dt, (vac.dx, vac.dy, vac.dz))
    objective = flux.FluxObjective(CASE_D_PATCH, (1 / normalisation,))

    source_case = adjoint.Case("", [], [500.0], design.Box(20, 81, 17, 74, 20, 81),
                               design.Box(40, 61, 84, 85, 40, 61), (1, 4), "")
    evaluations = []
    for idx, s_printed, j_printed, grad_printed in pairs:
        fwd = run / "loop" / f"it{idx}_fwd"
        adj = run / "loop" / f"it{idx}_adj"
        region = design.read_region(str(fwd / "design_dft.bin"))
        probe = design.read_region(str(fwd / "probe_dft.bin"))
        lam = design.read_region(str(adj / "design_dft.bin"))
        material = float(design.read_eps_map(str(fwd / "eps.bin"))[0].flat[0])
        spacing = probe.dx, probe.dy, probe.dz
        j, dJdE = objective(electric_arrays(probe), probe.omega, probe.dt, spacing)
        log_fwd = (fwd / "run/log.txt").read_text(encoding="utf-8")
        dt, tau, t0, nmax = adjoint._time_params(log_fwd)
        state = adjoint.Forward(j, electric_arrays(region), electric_arrays(probe), dt, tau, t0,
                                nmax, probe.omega, 0, log_fwd, spacing)
        _, amps = adjoint.adjoint_sources(source_case, state, dJdE)
        scale = 2.0 ** int(np.round(-np.log2(np.max(np.abs(amps)))))
        gradient = sum(np.sum(a) for a in adjoint.gradient(
            state, tuple(a / scale for a in electric_arrays(lam))))
        if (f"{material:.6f}" != s_printed or f"{j:.9f}" != j_printed or
                f"{gradient:+.6e}" != grad_printed):
            raise ValueError(f"Reconstructed evaluation {idx} differs from the archived log")
        evaluations.append((material, j, gradient))

    indexed_evaluations = iter(evaluations)

    def lookup(x):
        s, j, gradient = next(indexed_evaluations)
        if not np.isclose(x[0], s, rtol=0, atol=1e-12):
            raise ValueError("Optimiser replay departed from the archived evaluation sequence")
        return j, np.array([gradient])

    result = optimize.lbfgsb(lookup, [evaluations[0][0]], [(1, 4)], 30, maximize=True)
    if (result.status != "converged" or result.pairs != len(evaluations) or not result.accepted or
            f"{result.x_accepted[0]:.6f}" != s_end or f"{result.J_accepted:.9f}" != j_end):
        raise ValueError("Optimiser replay did not recover the reported endpoint")
    accepted = [evaluation + 1 for _, _, _, evaluation in result.accepted]
    trace = np.array([(int(i), float(j)) for i, _, j, _ in pairs])
    endpoint = run / "loop" / f"it{result.accepted[-1][3] + 1}_fwd"
    return trace, accepted, float(result.x_accepted[0]), endpoint, vac


def case_d_geometry(ax, regions, epsilon, endpoint, probe):
    log = (endpoint / "run/log.txt").read_text(encoding="utf-8")
    nx, nz = map(int, fields(log, r"grid\.Nx=(\d+), grid\.Nz=(\d+)"))
    pml, = map(int, fields(log, r"absorbing layer is (\d+) cells"))
    dx, dz = probe.dx * 1e9, probe.dz * 1e9
    ic, kc, _ = probe.centre
    x_span, z_span = nx * dx / 2, nz * dz / 2
    x_inner, z_inner = x_span - pml * dx, z_span - pml * dz
    ax.set_facecolor("#dadce0")
    ax.add_patch(Rectangle((-z_inner, -x_inner), 2 * z_inner, 2 * x_inner,
                           facecolor="white", edgecolor="0.4", linewidth=0.55))
    ax.text(0, (x_span + x_inner) / 2, "CPML", ha="center", va="center", fontsize=6)

    source_z = (pml + 3 - kc) * dz
    source_x = (pml + 3 - ic) * dx
    ax.vlines(source_z, source_x, -source_x, colors=COLORS[2], lw=1)
    ax.annotate("Source +z", (source_z, 136), xytext=(-108, 136), ha="left", va="center",
                fontsize=5.7, color=COLORS[2], arrowprops=dict(arrowstyle="<-", color=COLORS[2], lw=0.65))

    (i0, i1), (k0, k1) = regions["design"]["i"], regions["design"]["k"]
    z0, x0 = (k0 - kc) * dz, (i0 - ic) * dx
    box_w, box_h = (k1 - k0 + 1) * dz, (i1 - i0 + 1) * dx
    ax.add_patch(Rectangle((z0, x0), box_w, box_h, facecolor=MODEL_FILL,
                           edgecolor="black", linewidth=0.65))
    ax.text(z0 + box_w / 2, x0 + box_h / 2, f"Uniform box\nεᵣ = {epsilon:.4f}",
            ha="center", va="center", fontsize=6.5)

    patch = CASE_D_PATCH
    z_patch = (regions["probe"]["k"][0] + patch.k + 0.5 - kc) * dz
    i_probe = regions["probe"]["i"][0]
    x_low = (i_probe + patch.i0 - ic) * dx
    x_high = (i_probe + patch.i1 + 1 - ic) * dx
    ax.vlines(z_patch, x_low, x_high, colors=COLORS[1], lw=1.6)
    ax.text(z_patch, x_high + 9, "+z patch", ha="center", va="bottom",
            color=COLORS[1], fontsize=5.7)
    model_axes(ax, (-z_span, z_span), (-x_span, x_span), "z (nm)", "x (nm)")
    ax.set(title="Design geometry", xticks=[-200, 0, 200], yticks=[-200, 0, 200])


def inverse_thumbnail(out, log_file, run):
    trace, accepted, s_end, endpoint, probe = replay_case_d(run, log_file.read_text(encoding="utf-8"))
    cfg = json.loads((endpoint / "design.json").read_text(encoding="utf-8"))
    regions = {r["name"]: r for r in cfg["regions"]}
    region = regions[cfg["design"]["region"]]
    eps = design.read_eps_map(str(endpoint / cfg["design"]["eps_map"]))
    shape = tuple(region[axis][1] - region[axis][0] + 1 for axis in ("i", "k", "j"))
    if any(a.shape != shape or not np.allclose(a, s_end, rtol=0, atol=1e-12) for a in eps):
        raise ValueError("Saved permittivity differs from the reported uniform endpoint")
    fig, (ax, plot) = thumb()
    case_d_geometry(ax, regions, s_end, endpoint, probe)
    plot.plot(*trace.T, lw=0.8, color=COLORS[0])
    is_accepted = np.isin(trace[:, 0], accepted)
    for rows, marker, fill, label in (
            (trace[:1], "s", COLORS[0], "Initial"),
            (trace[is_accepted], "o", COLORS[0], "Accepted"),
            (trace[~is_accepted & (trace[:, 0] > 1)], "o", "white", "Trial")):
        plot.plot(*rows.T, marker=marker, ls="", ms=3.4, color=COLORS[0], mfc=fill, label=label)
    plot.legend(loc="lower right", frameon=False, fontsize=5.6)
    plot.set(xticks=trace[:, 0], ylim=(1.65, 3.6))
    result_axes(plot, "Evaluation", "Normalised patch power", "Focusing objective")
    for i, label, alignment in [(0, "Start", "left"), (-1, "End", "right")]:
        x0, j0 = trace[i]
        plot.annotate(f"{label} {j0:.4f}", (x0, j0), xytext=(0, 5),
                      textcoords="offset points", ha=alignment, fontsize=6.2)
    save(fig, out, "ex4_thumb.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hero", type=Path, required=True, help="Case d field and log directory")
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--step", type=int, help="Render a native dump after this time step")
    source.add_argument("--incident", type=Path, help="Matched vacuum region DFT for the 6083 nm capture")
    ap.add_argument("--hero-only", action="store_true", help="Render only the landing hero")
    ap.add_argument("--ex1", type=Path, help="Case d sphere spectrum directory")
    ap.add_argument("--ex2", type=Path, help="Periodic run dx40 directory")
    ap.add_argument("--ex3", type=Path, help="Waveguide validation run directory")
    ap.add_argument("--wg-mode", type=Path, help="Replayed transverse TE0 |Ex| array")
    ap.add_argument("--ex4-log", type=Path, help="Case D evaluation log")
    ap.add_argument("--ex4-run", type=Path, help="Case D run directory with loop/ and vacuum/")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    args = ap.parse_args()
    if not args.hero_only:
        for name in ("ex1", "ex2", "ex3", "wg_mode", "ex4_log", "ex4_run"):
            if getattr(args, name) is None:
                ap.error(f"--{name.replace('_', '-')} is required unless using --hero-only")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7,
                         "axes.titlesize": 7.5, "axes.linewidth": 0.55,
                         "figure.facecolor": "white", "axes.facecolor": "white",
                         "axes.spines.top": False, "axes.spines.right": False,
                         "xtick.major.width": 0.55, "ytick.major.width": 0.55})
    args.out.mkdir(parents=True, exist_ok=True)
    sphere_hero(args.out, args.hero, args.step, args.incident)
    if args.hero_only:
        print("Rendered one 1600 × 1000 hero at 200 dpi.")
        return
    sphere_thumbnail(args.out, args.ex1)
    cylinder_thumbnail(args.out, args.ex2)
    waveguide_thumbnail(args.out, args.ex3, args.wg_mode)
    inverse_thumbnail(args.out, args.ex4_log, args.ex4_run)
    print("Rendered four 960 × 480 thumbnails and one 1600 × 1000 hero at 200 dpi.")


if __name__ == "__main__":
    main()
