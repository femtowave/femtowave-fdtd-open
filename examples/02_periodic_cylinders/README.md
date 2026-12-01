# Example 2 — Reflection and transmission by a periodic doped-silicon cylinder array

## What you will build

![Top view of the periodic array and scaled side view of the registered quick cell, with the CPML, source and monitors located relative to the cylinder centre](figures/quick_geometry.svg)

In the side view, z = 0 is at the cylinder centre. The shaded regions show the nominal CPML thickness of 192 cells (7.68 µm) at each end. Source and monitor positions are shown at their transverse electric-field planes.

Illuminate a square array of doped-silicon cylinders at normal incidence and read its reflection, transmission and absorption spectra.

## Choose the scene

Does the geometry repeat across the illuminated plane? Yes, the same cylinder repeats in x and y. Do you want the reflected and transmitted power of that repeating array? Yes, so choose `--scene pbc` and simulate one cell with periodic sides. It represents an infinite array under coherent illumination. The sphere in [Example 1](../01_mie_sphere/README.md) is a finite particle in free space, so it uses `--scene openspace` to measure the particle’s cross-sections.

## Draw the geometry

Set `--period-um 7.0 --height-um 2.4 --radius-um 1.6` for the built-in cylinder. Its axis is z. The origin is at the centre of the unit cell in x and y and at the centre of the object region in z. The script sets the Drude material to ε∞ = 11.68, ωp = 8.569993e13 rad/s and γ = 1.887530e13 rad/s.

Set `--dx-nm 40 --dy-nm 40 --dz-nm 40`. The period sets the lateral cell size. The scene sizes the z domain to fit the object region, source, monitor planes, gaps and absorbing layers.

To draw your own cell, use `--structure FILE` and remove `--radius-um`. Keep `--period-um` for the repeat distance and `--height-um` large enough to contain all objects about the centre of the object region. Give a JSON cylinder a `center`, `radius`, `height` and `axis`, and assign its `material` from `materials`. Set `units` to `"um"` or `"nm"`. If you define the dispersive material in the structure file, remove the explicit Drude settings from the command.

## Set the boundaries

The x and y sides are periodic, and CPML absorbs outgoing waves at both z ends. The rule used in this example is `--pml-thickness 192`, giving 7.68 µm of CPML at each end on the 40 nm grid. Use `--src-from-pml 4 --src-to-mon 20 --mon-to-obj 112` for the layout. These are cell counts from the input CPML to the source, source to the first monitor, and monitor to the object region, respectively. When changing the grid spacing, rescale the counts to preserve the physical thickness and gaps.

## Set the source

The scene launches a plane-wave pulse along +z at normal incidence, with the electric field along x. Set `--fmin-thz 20 --fmax-thz 40` to define the pulse band. The pulse is centred on that band.

## Set the frequencies

The same endpoints define the output band. Use `--nfreq 41` for evenly spaced samples from 20 to 40 THz. Increase the count to put more samples across a narrow spectral feature, and allow a longer run if the field takes longer to decay.

## Set the monitors

The scene places reflection and transmission planes on opposite sides of the cylinder region. `--mon-to-obj` sets their clearance from that region. The planes give reflected and transmitted power fractions R and T, and the solver computes A = 1 − R − T. The wavelengths in the band are 7.5–15 µm, longer than the 7.0 µm period, so only the straight-back and straight-through orders carry power in air.

## Run

From the project root, after building with `tools/build_v1.sh` ([installation guide](../../docs/install.md)), run the quick setting.

```sh
examples/02_periodic_cylinders/run.sh
```

The console prints the grid spacing, CPML thickness, step cap, elapsed time and final `[SHUTOFF]` status. The results go to `examples/02_periodic_cylinders/out/`; the solver log is `out/dx40/log.txt` there. The script uses `--nmax 160000 --auto-stop-enabled 1 --spec-tol 0 --field-tol 0`, so the default field-decay shutoff can end the run before the cap.

## Read the results

The script ends with the comparison against the RCWA reference: a line with the largest differences in R, T and A over the band, then `[OK]` or `[FAIL]` against the registered sanity bound (Q1, 5e-2). Open `examples/02_periodic_cylinders/out/dx40/spectra.dat`: its header is `freq_thz R_P T_P A_P r_re r_im t_re t_im phi_r_rad phi_t_rad`, that is the frequency, the reflected, transmitted and absorbed power fractions, then the complex reflection and transmission coefficients and their phases. The figure shows where to look for a reflection peak, a transmission window and an absorption peak.

![Doped-silicon optical constants and reference reflection, transmission and absorption spectra](figures/material_and_spectrum.png)

The script plots your R, T and A samples with the reference in `examples/02_periodic_cylinders/out/cylinders.png` (it needs Matplotlib; without it the script says so and skips the plot). To regenerate the plot from the project root:

```sh
python3 examples/registered/14_doped_si_cylinders/plot.py \
  examples/02_periodic_cylinders/out/dx40/spectra.dat \
  examples/registered/14_doped_si_cylinders/reference_rcwa_M15.dat \
  examples/02_periodic_cylinders/out/cylinders.png
```

[Copy saved data and plot on a separate machine](../../docs/install.md#5-plot-saved-data-on-a-separate-machine).

## Make it yours

The script runs registered settings and takes no solver flags. To change the setup, run the solver directly with the quick setting's own command (the values are those of the registered `run.sh`) in a folder of your own, and edit it from there:

```sh
(
mkdir -p examples/02_periodic_cylinders/out/custom &&
cd examples/02_periodic_cylinders/out/custom &&
../../../../bin/femtowave --scene pbc --radius-um 1.6 --height-um 2.4 --period-um 7.0 \
  --eps-inf 11.68 --wp 8.569993e13 --gamma 1.887530e13 \
  --dx-nm 40 --dy-nm 40 --dz-nm 40 --pml-thickness 192 --src-from-pml 4 --src-to-mon 20 --mon-to-obj 112 \
  --fmin-thz 20 --fmax-thz 40 --nfreq 41 --nmax 160000 --auto-stop-enabled 1 --spec-tol 0 --field-tol 0 > log.txt 2>&1
)
```

The subshell returns control to the repository root. The custom spectrum is
`examples/02_periodic_cylinders/out/custom/output/adm_case/adm_unitcell_spectra_complex.dat`
(the default case name is `adm_case`), and its solver log is
`examples/02_periodic_cylinders/out/custom/log.txt`. The registered `run.sh` copies
the raw spectrum to `spectra.dat`; this direct command does not. This raw solver invocation
does not run the registered Q1 checker or create the comparison plot.

- **Sample the peaks more densely.** Replace `--nfreq 41` with `--nfreq 500` and keep the band endpoints. Read the spectra file directly: the supplied comparison script only accepts the reference's 41-point grid.
- **Use a fixed run length.** Replace `--auto-stop-enabled 1` with `--auto-stop-enabled 0` and keep `--nmax 160000`.
- **Use a finer grid at the same physical layout.** Starting from the fixed-length variant, set `--dx-nm 20 --dy-nm 20 --dz-nm 20 --pml-thickness 384 --nmax 320000` and double the `--src-from-pml`, `--src-to-mon` and `--mon-to-obj` counts. Inference: this keeps the physical gaps and the simulated time of the fixed-length run. This configuration has not been measured yet.

## Verified

Checked against RCWA: the quick setting's largest absolute difference in R or T over the band was 4.1 % (job MDX3); the `[OK]` the script prints is the Q1 sanity bound of 5e-2, which catches a broken run and is not an accuracy claim. The accuracy gate (dx 20 nm against dx 40 nm and RCWA) is in the [verification details](../registered/14_doped_si_cylinders/README.md).

## Limits

- This setup uses normal incidence and a Drude model for doped silicon.
- On the Yee grid, the cylinder’s curved edge is represented as a staircase. The resulting geometry error is a known limitation of the method. **Inference** — Staircasing contributes to the remaining spectral error. Body-fitted finite element and discontinuous Galerkin methods represent the curved surface directly. See [limitations §13](../../docs/limitations.md#13-plasmonic-resonance-heights-linewidths-and-channel-balance-are-sensitive-to-the-grid).
- The field-decay stop measures the decaying field. The spectrum can still change with run length, especially near the upper end of the band. On the recorded quick setting the S3 run-length gate failed: stopping at the decay level changed R and T by up to
  2.32e-3 and 2.19e-3 against the 160000-step run, above the registered 1e-3 (job MDS2, [shutoff record](../../docs/autostop.md)).
