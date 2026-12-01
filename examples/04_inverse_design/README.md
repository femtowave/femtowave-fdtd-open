# Example 4 — Adjoint inverse design in open space

## What you will build

```text
Runnable case D (schematic; not to scale)
Plane wave (+z) --> uniform dielectric box --> one target patch
```

| Case D input | Runnable geometry |
|---|---|
| Objective wavelength | 500 nm |
| Grid | 100 cells per axis, 4 nm spacing |
| Design region | 62 × 58 × 62 cells in x, z, y order; `DES_D = fd.Box(20, 81, 17, 74, 20, 81)` |
| Relative permittivity | One uniform scalar, `BOUNDS = (1.0, 4.0)` |
| Target | One patch of 21 × 21 field samples; `SLAB_D = fd.Box(40, 61, 84, 85, 40, 61)` |

Illuminate a lossless dielectric box in vacuum with a plane wave. Use adjoint optimisation to choose the uniform permittivity that maximises forward power through a small patch behind the box. The runnable example uses case D.

## 1. Choose the scene

Use the open-space design scene for the isolated box. The driver configures the solver’s `--design` path through `adj.Case`.

## 2. Draw the geometry

Case D is a lossless dielectric box in vacuum, about 0.5 λ across and 0.46 λ thick. In `case_d.py`, `fd.Box(i0, i1, k0, k1, j0, j1)` takes inclusive, one-based global solver indices. The index pairs follow x, z, y order, with `i` along x, `k` along z and `j` along y. `DES_D = fd.Box(20, 81, 17, 74, 20, 81)` spans x indices 20–81, z indices 17–74 and y indices 20–81 on the 4 nm grid. Each permittivity array has shape `(ni, nk, nj)` in C order, with y varying fastest.

The design variable `s` is the uniform relative permittivity of the box. `unif(s)` fills each of the three permittivity component arrays with that value. `BOUNDS = (1.0, 4.0)` constrains the optimiser, and `s = 1` makes the box vacuum for the reference run.

## 3. Set the boundaries

The open-space scene uses absorbing CPML on every face. Keep the case D grid and boundary settings together in `ARGS` when reproducing the run. The CPML thickness and clearances are the open-space scene defaults for this grid (see `ARGS` in `case_d.py` and the scene section of the [manual](../../docs/manual.md)). If you resize the scene, check that the design box and target patch fit inside the physical domain with room for the source and absorbing layers.

## 4. Set the source

The forward run illuminates the box with a plane-wave pulse travelling along +z. The fixed source band is 300–900 nm. The polarisation and injection plane are the scene defaults (see the [manual](../../docs/manual.md)).

The adjoint run uses a source at the target patch. Its excitation depends on the flux objective and the forward fields. The driver sets `adjoint_window_scale=4.0` and enables adjoint normalisation for the optimisation loop.

## 5. Set the frequencies and objective

The `adj.Case` wavelength list is `[500.0]`, so case D evaluates the objective at 500 nm. It integrates the +z Poynting flux through a patch of 21 × 21 field samples, about 0.08 µm square, placed 0.08 λ behind the box.

The driver first measures the patch power with the box empty. It then gives `fx.FluxObjective` the reciprocal of that power as a weight. This makes `J` the dimensionless ratio of the current patch power to the empty-box patch power.

## 6. Set the monitors

`SLAB_D = fd.Box(40, 61, 84, 85, 40, 61)` spans global x and y indices 40–61 and z indices 84–85. Each region DFT field array has shape `(ni, nk, nj, K)` in C order, with wavelength as the last axis.

`PATCH = fx.Patch(k=0, i0=0, i1=20, j0=0, j1=20, normal=1.0)` uses zero-based offsets from the lower bounds of `SLAB_D`: add `SLAB_D.i0`, `SLAB_D.k0` and `SLAB_D.j0` to the local `i`, `k` and `j` indices, respectively, to get the global indices. Local `k=0` selects the magnetic-field plane halfway between the electric-field planes at global z indices 84 and 85. The inclusive local `i` and `j` ranges 0–20 select global x and y indices 40–60, giving 21 × 21 flux samples. The slab includes index 61 along x and y to supply the neighbouring `Ez` samples for the curl. With `normal=1.0`, flux toward +z counts positive.

The region DFTs accumulate the fields at the requested wavelength during the run. The target-region fields supply the patch flux and the data for the adjoint source. The forward and adjoint fields in the design region supply the cellwise permittivity derivatives. Because the same `s` fills every cell and component, `fun_grad` sums those derivatives to obtain `dJ/ds` for the bounded L-BFGS-B optimiser.

## 7. Run

Follow the [installation guide](../../docs/install.md) and build `bin/femtowave_fp64` with `tools/build_v1.sh`. Install the optimiser dependencies listed in the installation guide. From the project root, run:

```sh
examples/04_inverse_design/run.sh
```

The script prints `Results:` with the path to a fresh `case_d.XXXXXXXX` directory under `examples/04_inverse_design/out/`. Set `OUT` to put that directory elsewhere. The driver saves the empty-box reference under `vacuum/s1/` and each optimisation evaluation under `loop/`, in paired `it…_fwd` and `it…_adj` directories. Each solve saves region field DFTs (`design_dft.bin` and `probe_dft.bin`), a solver log (`run/log.txt`) and decay samples (`run/probe_timeseries.csv`). The console prints the scalar objective, gradient and optimiser summary. Run this block in Bash to save the output and retain the script's exit status.

```sh
set -o pipefail
examples/04_inverse_design/run.sh 2>&1 | tee case_d.log
```

With `pipefail`, the pipeline preserves a nonzero script exit status when `tee` succeeds.

Each evaluation runs a forward solve, then an adjoint solve, and returns `J` and `dJ/ds` to the optimiser. Case D uses fixed lengths of 12000 forward steps and 6000 adjoint steps. The fixed lengths give the DFTs a known integration interval. The driver reports the ratio of the final sampled `sumE2` to its sampled peak using `probe_timeseries.csv`. This ratio tracks the electric field. A total electromagnetic energy budget also requires the magnetic field. The optimiser stops according to its own criteria or at the budget of 30 forward/adjoint pairs.

The pixel-design entry point is:

```sh
examples/04_inverse_design/run.sh validate
```

This command is reserved for the pixel design and currently exits before launching a simulation.

## 8. Read the output

- `vacuum patch power` gives the reference patch flux from the running DFT (an unnormalised spectral value that only sets the scale of the dimensionless ratio `J`), the final/peak `sumE2` electric-field squared-norm ratio and the elapsed time for the empty-box solve.
- Each `pair` line gives the current permittivity `s`, the normalised patch power `J`, the signed derivative `dJ/ds`, and the forward and adjoint timings and final/peak `sumE2` electric-field squared-norm ratios. Follow `J` across the lines to see how the optimiser updates the design.
- `start` summarises the initial and final parameters, the final objective, the pair count and the optimiser status. `reference` compares that endpoint with the sweep using absolute error in `s` and relative error in `J`. `wall` gives the total elapsed time and the time spent on the vacuum solve and each pair.

In job M04Q, the two RTX 3060 runs took 393 s and 392 s. The vacuum run took 24.8 s, followed by 10 pairs at 36.3–38.6 s each, with about 25 s forward and about 12 s adjoint per pair. From the default start `s₀ ≈ 3.4352`, `J` rose from 3.2618 to 3.326053527. Both runs ended at `s = 3.026563` with `J = 3.326053527`. Compared with the reference, the reported absolute difference in `s` was 5.24e-04 and the relative difference in `J` was 5.68e-08.

The measured patch power was about 3.3× the empty-box value in M04Q. Inference: the finite dielectric block redistributes transmitted light towards the axis. Patch power by itself leaves the location of the intensity maximum undetermined.

## 9. Make it yours

For a first variation, try a different starting permittivity within the same bounds. Keep `quick` before `--start` so the wrapper forwards the option to `case_d.py`.

```sh
examples/04_inverse_design/run.sh quick --start 4.0
```

The recorded run from `--start 4.0` stopped after one evaluation. See the measured endpoint and slope in [Limits](#limits).

- **Change the objective.** To measure flux through a different window, edit `PATCH` and expand or move `SLAB_D` as needed to cover the selected samples. Use the same patch for the empty-box reference and the optimisation loop. For a different observable, update both the forward measurement and its adjoint excitation, then check the resulting gradient against central finite differences. Inference: changing only the reported forward quantity can leave the optimiser following the derivative of the old objective.
- **Change the design region.** Edit `DES_D`, then check that `SLAB_D` and `PATCH` still sit downstream where you want to collect power. Update `ARGS` if the new layout needs a different grid. `unif(s)` already takes its array shape from `DES_D`. To assign a variable to each cell, replace `unif(s)` and the scalar gradient sum with a mapping from optimiser variables to the permittivity arrays and return the corresponding gradient components.
- **Change the material range.** Edit `BOUNDS` and choose a compatible `--start`. If you change the permittivity mapping in `unif`, apply its chain rule when forming the optimiser gradient. Keep the empty-box reference at `s = 1` if the quantity you want is gain over vacuum. Give a changed problem its own reference and stopping checks, since `S_STAR` and `J_STAR` belong to case D.

Use wavelengths within the fixed 300–900 nm source band. In an earlier out-of-band setup, the calculated source amplitude at the target was 5.2e-22 of the band-centre amplitude and the largest measured final-to-peak field-square ratio was 2.2e-7. Inspect the objective and final-to-peak `sumE2` when choosing run lengths.

The pixel design is a separate problem. It uses a box 3 λ across, or 1350 nm. At thickness 1 λ, it has 820 125 cells on a 135 × 45 × 135 grid with 10 nm spacing. The 140 nm patch rewards power near the axis. For the target at 1.4 λ, or 630 nm, the geometry gives NA ≈ 0.73 and an estimated diffraction-limited spot radius of about 375 nm. The phase-lens witnesses are starting points for comparing forward fields. The quick driver only varies a uniform scalar, and `run.sh validate` is reserved for the pixel design.

The geometry diagram shows the earlier per-cell setup. The intensity maps show the empty box and two phase-lens designs from the recorded forward runs.

![Historical per-cell design geometry](figures/geometry.png)

![Intensity maps for the empty box and the analytic phase-lens witnesses](figures/field_maps.png)

Job X15 used fp64, v6 geometry and 24000 steps at 450 nm. With intensity normalised to the empty-box value of 1, the two witness designs for 1.4 λ and 2.2 λ gave peak target-plane intensities of 16.3 and 8.4. Their brightest points reached 19.7 and 10.0 at 420 nm and 590 nm behind the box, respectively. Their target planes were at 630 nm and 990 nm.

Earlier per-cell runs measured finite-difference gradient errors of 1.3e-8 to 4.2e-6 and 1.4e-5 in a separate comparison. The measured gain over the start was 2.29 % (rounded to 2.3 % in the run history). With ε up to 16, the best sampled uniform design was 3.4 % above the half-density slab.

Jobs X3s0/X3s1 ran 48 forward solves on a V100. The best phase-lens design reached `J/J_empty = 14.65`. The uniform slab gave 3.6 to 6.5 times the empty-box patch power across the tested configurations. At `N = 24000`, the uniform `ρ = 0.5` slab gave final-to-peak field-square ratios of 1.4e-7 to 5.3e-7. Jobs X26/X27 ran 48 fp32 solves at `N = 48000`. The 1 λ half slab gave a ratio of 1.33e-8. A lens design in the 0.75 λ configurations reached 1.2e-6. The recorded fp32 and earlier fp64 values of `J` agreed at 1.0443e-7.

## Reference comparison

The driver stores `s* = 3.027087` and `J* = 3.326053338` as `S_STAR` and `J_STAR` in `case_d.py`. They come from a 61-point fp64 sweep on a Tesla V100 (job X5). The recorded replay EX4R ended at `s = 3.026562879` and `J = 3.326053527`.

## Limits

- Case D runs one search from the supplied start. In fp64, the default start `s0 = 3.4352` reached `s = 3.026563`, `J = 3.326053527` in 10 pairs. `quick --start 4.0` evaluated only `s = 4.000000`, returned `J = 3.222706630` after one pair. The sweep summary gives `J = 3.213068459`, `3.214378466`, `3.217568506` and `3.222706630` at `s = 3.85`, `3.90`, `3.95` and `4.00`, respectively. At `s = 4.0`, the adjoint slope was `dJ/ds = +0.1226961` and the one-sided finite-difference slope was `+0.1226902`. The positive slope means a small feasible move toward lower permittivity decreases the objective. This explains the local stop even though the interior reference has a higher objective (I180V2A, RTX 3060).
- `J` measures +z power through one small patch at 500 nm relative to the empty-box power through the same patch. Focal position, spot size and total transmitted power require separate measurements.
- Use the documented fp64 grid, source, material range, monitor and step counts to reproduce the case D endpoint comparison.

[Case D replay record](../../docs/assets/FIGURES_PROVENANCE.md)
