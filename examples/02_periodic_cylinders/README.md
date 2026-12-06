# Example 2 — Reflection and transmission by a periodic doped-silicon cylinder array

Compute reflection, transmission and absorption spectra for an array of doped-silicon cylinders in air. The quick run saves the spectra and compares them with a rigorous coupled-wave analysis (RCWA) reference.

On a GeForce RTX 3060, the quick case took 526 s end to end and exited with code 0. A separate quick run on an RTX 3060 took 528 s. See the [cylinder comparison](../registered/14_doped_si_cylinders/README.md).

## Input

```sh
../../../../bin/femtowave --scene pbc --radius-um 1.6 --height-um 2.4 --period-um 7.0 \
  --eps-inf 11.68 --wp 8.569993e13 --gamma 1.887530e13 \
  --dx-nm 40 --dy-nm 40 --dz-nm 40 --pml-thickness 192 \
  --src-from-pml 4 --src-to-mon 20 --mon-to-obj 112 \
  --fmin-thz 20 --fmax-thz 40 --nfreq 41 --nmax 160000 \
  --auto-stop-enabled 1 --spec-tol 0 --field-tol 0 > log.txt 2>&1
```

For the default quick run, follow [Run](#run) from the repository root. Use the command above for a manual invocation from an existing, fresh `examples/02_periodic_cylinders/out/custom/` directory.

| Flag | Meaning | Value |
| --- | --- | --- |
| `--scene` | Periodic cell at normal incidence | `pbc` |
| `--radius-um` | Cylinder radius | 1.6 µm |
| `--height-um` | Cylinder height and object region height | 2.4 µm |
| `--period-um` | Repeat distance in x and y | 7.0 µm |
| `--eps-inf` | Drude high-frequency relative permittivity | 11.68 |
| `--wp` | Drude plasma angular frequency | 8.569993e13 rad/s |
| `--gamma` | Drude damping rate | 1.887530e13 rad/s |
| `--dx-nm`, `--dy-nm`, `--dz-nm` | Grid spacing along each axis | 40 nm each |
| `--pml-thickness` | Absorbing layer (CPML) at each z end | 192 cells |
| `--src-from-pml` | Gap from input CPML to source | 4 cells |
| `--src-to-mon` | Gap from source to reflection monitor | 20 cells |
| `--mon-to-obj` | Gap between each monitor and the object region | 112 cells |
| `--fmin-thz`, `--fmax-thz` | Pulse and output band endpoints | 20 and 40 THz |
| `--nfreq` | Number of evenly spaced frequency samples | 41 |
| `--nmax` | Step cap | 160000 |
| `--auto-stop-enabled` | Enable automatic shutoff | `1` |
| `--spec-tol`, `--field-tol` | Disable the spectral stability rule so the default field-decay rule can stop the run | `0` each |

The quick case uses solver flags. The simulation input (schema version 1) cannot reproduce the specified source and monitor gaps or enable the quick run’s decay stop.

## Run

From the root of a Git clone, use Bash and Python 3 with NumPy after building the solver with `tools/build_v1.sh`. [Installation guide](../../docs/install.md)

Each quick run deletes and recreates `examples/02_periodic_cylinders/out/dx40/` by default. To keep earlier results, archive that directory first or select another output directory with `OUT=/path/to/dir examples/02_periodic_cylinders/run.sh quick`.

```sh
examples/02_periodic_cylinders/run.sh quick
```

| Step | Look for |
| --- | --- |
| Start | `== dx40: dx = dy = dz = 40 nm, CPML 192 cells, nmax 160000, auto-stop 1` |
| Solver finishes | The solver reported `525 s; [SHUTOFF] stopped at step 78300 of 160000: E^2 in the region fell to 9.45e-07 of its peak (level 1e-06)`. |
| Compare and plot | `max\|dR\|`, `max\|dT\|` and `max\|dA\|` against RCWA, followed by `worst` (the larger of the R and T differences) and the 0.05 bound. Then expect `plot:` and the output path, or `(plot skipped: needs matplotlib)`. |

The script exits with code 0 when the largest R or T difference is at most 0.05, code 1 when it exceeds 0.05, and code 2 when the run or comparison cannot complete. If it prints `build first: tools/build_v1.sh`, build the solver. If it prints `run dx40 failed (see …/dx40/log.txt)`, open the indicated log. The comparison also reports data problems such as mismatched frequency grids.

## Results

Find these files under `examples/02_periodic_cylinders/out/`.

| File | What it holds |
| --- | --- |
| `dx40/spectra.dat` | One row per frequency. `freq_thz` is in THz. `R_P T_P A_P` are dimensionless power fractions. `r_re r_im t_re t_im` are the real and imaginary parts of the complex reflection and transmission coefficients. `phi_r_rad phi_t_rad` are their phases in radians. |
| `dx40/log.txt` | Solver setup and shutoff details. |
| `dx40/output/adm_case/` | Raw solver output. `adm_unitcell_spectra_complex.dat` is copied to `dx40/spectra.dat`. The `auto_shutoff:` line in `build_info.txt` gives the stop reason, step and field level. |
| `cylinders.png` | Your FDTD samples overlaid on the RCWA curves, when plotting is available. |

![Doped-silicon optical constants and reference reflection, transmission and absorption spectra](figures/material_and_spectrum.png)

The figure shows the RCWA reference. The [field-map panel](figures/field_maps.png) is available separately.

In `cylinders.png`, the 40 nm FDTD points (×) should follow the RCWA curves. In the 40 nm grid study, the largest gap was near 33.5 THz. [Verification record](../registered/14_doped_si_cylinders/README.md)

If you set `OUT`, use that directory in place of `examples/02_periodic_cylinders/out` in the plot and comparison commands. To regenerate the overlay from the repository root, install the [plotting dependencies](../../docs/install.md#5-plot-saved-data-on-a-separate-machine) and run:

```sh
python3 examples/registered/14_doped_si_cylinders/plot.py \
  examples/02_periodic_cylinders/out/dx40/spectra.dat \
  examples/registered/14_doped_si_cylinders/reference_rcwa_M15.dat \
  examples/02_periodic_cylinders/out/cylinders.png
```

[Copy saved data and plot on a separate machine](../../docs/install.md#5-plot-saved-data-on-a-separate-machine).

### Is it right?

The run script performs this check. To repeat it on the saved data, run:

```sh
python3 examples/registered/14_doped_si_cylinders/compare.py --quick \
  examples/02_periodic_cylinders/out/dx40/spectra.dat \
  examples/registered/14_doped_si_cylinders/reference_rcwa_M15.dat
```

The script compares corresponding samples directly. The two frequency grids must match within 1e-6 THz. Read the larger of the maximum absolute differences in R and T. The script also prints the maximum absolute difference in A.

| Metric | Bound for the quick run | Recorded value |
| --- | ---: | ---: |
| Largest absolute difference in R or T over the band | 0.05 (5 percentage points) | 4.161e-02 (about 4.16 percentage points) |

The 0.05 bound catches a broken run. At 40 nm the recorded spectrum differs from RCWA by about four percentage points. The tested CPML thicknesses and run lengths suggest spatial discretisation contributes. Use `quick` to inspect the spectrum’s shape. On a GeForce RTX 3060, the 40 nm quick run gave the 4.161e-02 difference above. In the fixed-length 20 nm validation on a Tesla V100, the largest difference was 9.2e-3. [Validation record](../registered/14_doped_si_cylinders/README.md#2-validation-settings-runsh-validate-runsh-validate-v4)

## Change something

For a custom run, start in a fresh `examples/02_periodic_cylinders/out/custom/` directory. Use the command in [Input](#input), including its relative solver path. Read the raw spectrum in `output/adm_case/adm_unitcell_spectra_complex.dat`.

| Setting | Try this |
| --- | --- |
| `--nfreq` | Change 41 to 500 to sample peaks more densely. Read the spectrum directly. The supplied comparison requires the reference's 41-point grid. |
| `--auto-stop-enabled` | Set to `0` and keep `--nmax 160000` for a fixed-length run. |
| Grid and layout | Starting from the fixed-length run, set each grid spacing to 20 nm, `--pml-thickness 384` and `--nmax 320000`. Double the three gap counts to preserve the physical distances. Doubling the step count is intended to preserve the simulated time. |

For a custom geometry, use `--structure FILE` in place of `--radius-um`. Keep `--period-um` for the repeat distance and set `--height-um` to enclose all objects about the centre of the object region. A cylinder in the structure file has `center`, `radius`, `height`, `axis` and a `material` from `materials`. Use `"um"` or `"nm"` for `units`. Remove the three Drude flags if the structure file defines the material. [Structure format](../../docs/structure_file.md)

## The model and the physics

The `pbc` scene models one cylinder in a square cell. Periodic boundaries in x and y represent an infinite array under coherent illumination. The z ends have absorbing layers. The isolated-sphere case uses open boundaries. [Example 1](../01_mie_sphere/README.md)

![Top view of the periodic array and scaled side view of the quick cell, with the CPML, source and monitors located relative to the cylinder centre](figures/quick_geometry.svg)

The cylinder axis is z and the cylinder centre is the origin. On the 40 nm grid, the quick cell has 175 × 175 × 720 cells. The shaded regions show 7.68 µm of CPML at each z end. The source and monitors are shown at their transverse electric-field planes.

A plane-wave pulse travels along +z with the electric field along x. The two monitor planes sit on opposite sides of the cylinder region. The 20–40 THz samples correspond to vacuum wavelengths of about 15–7.5 µm, all longer than the 7.0 µm period. Only the straight-back and straight-through diffraction orders carry power in air. The solver reports reflected and transmitted power fractions R and T, and derives the dimensionless cell absorptance as A = 1 − R − T.

## Limits and notes

- This setup uses normal incidence and a Drude model for doped silicon.
- The Yee grid represents the curved cylinder boundary as a staircase. [Grid and resonance limitations](../../docs/limitations.md#13-plasmonic-resonance-heights-linewidths-and-channel-balance-are-sensitive-to-the-grid).
- The field-decay rule measures the field remaining in the domain. In a recorded comparison against the 160000-step run, automatic shutoff changed R by up to 2.32e-3 and T by up to 2.19e-3. [Shutoff record](../../docs/autostop.md).
- The reference's Fourier truncation sensitivity was checked at 30 THz. Full-band reference convergence has yet to be measured. [Verification record](../registered/14_doped_si_cylinders/README.md).
