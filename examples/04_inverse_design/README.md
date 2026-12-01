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

The historical pixel geometry is shown separately below, and pixel-design validation remains pending. One earlier case D
reproduction returned VOID on its decay check; the replayed case D run passed (both are listed in the
[figure provenance](../../docs/assets/FIGURES_PROVENANCE.md)).

Illuminate a lossless dielectric box in vacuum with a plane wave and use adjoint optimisation to find the uniform permittivity that maximises forward power through a small patch behind the box. The runnable tutorial uses case D. The pixel design uses the same idea with a separate permittivity in every design cell, and its validation is pending.

## 1. Choose the scene

Does the structure repeat across the illuminated plane? Case D uses an isolated box. What should the run measure? It should measure the power crossing a patch behind the box. Use the open-space design scene. The Python driver configures the solver’s `--design` path through `adj.Case`.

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

The region DFTs accumulate the fields at the requested wavelength during the run. The target-region fields supply the patch flux and the data for the adjoint source. The forward and adjoint fields in the design region supply the cellwise permittivity derivatives. Because the same `s` fills every cell and component, `fun_grad` sums those derivatives to obtain `dJ/ds` for SciPy’s bounded L-BFGS-B optimiser.

## 7. Run

Follow the [installation guide](../../docs/install.md) and build `bin/femtowave_fp64` with `tools/build_v1.sh`. The script also needs Python, NumPy and SciPy. From the project root, run:

```sh
examples/04_inverse_design/run.sh
```

The script prints `Results:` with the path to a fresh `case_d.XXXXXXXX` directory under `examples/04_inverse_design/out/`. Set `OUT` to put that directory elsewhere. The driver saves the empty-box reference under `vacuum/s1/` and each optimisation evaluation under `loop/`, in paired `it…_fwd` and `it…_adj` directories. Each solve saves region field DFTs (`design_dft.bin` and `probe_dft.bin`), a solver log (`run/log.txt`) and decay samples (`run/probe_timeseries.csv`). The scalar objective, gradient, optimiser summary and verdict are printed to the console. To save that console output, including error messages, and keep the script's exit status (0 pass, 1 a rule failed, 2 VOID), run it in Bash with `pipefail`:

```sh
set -o pipefail
examples/04_inverse_design/run.sh 2>&1 | tee case_d.log
```

Without `pipefail` the pipeline returns the exit status of `tee`, which is 0 even when the script fails.

Each evaluation runs a forward solve, then an adjoint solve, and returns `J` and `dJ/ds` to the optimiser. Case D uses fixed lengths of 12000 forward steps and 6000 adjoint steps, as established by the N0 rule in job X5. The fixed lengths give the DFTs a known integration interval. The driver requires the electric-field squared-norm ratio, final sampled `sumE2` divided by peak sampled `sumE2` in `probe_timeseries.csv`, to be at most 1e-8 and reports `VOID` if any run exceeds it. This dimensionless decay diagnostic does not establish total electromagnetic stored energy or independent energy conservation. The optimiser stops according to its own criteria or at the budget of 30 forward/adjoint pairs.

The pixel-design entry point is:

```sh
examples/04_inverse_design/run.sh validate
```

It currently returns exit `2` (`VOID`) without launching a simulation. Pixel-design validation is TODO(gpu).

## 8. Read the output

- `vacuum patch power` gives the reference patch flux from the running DFT (an unnormalised spectral value that only sets the scale of the dimensionless ratio `J`), the final/peak `sumE2` electric-field squared-norm ratio and the elapsed time for the empty-box solve.
- Each `pair` line gives the current permittivity `s`, the normalised patch power `J`, the signed derivative `dJ/ds`, and the forward and adjoint timings and final/peak `sumE2` electric-field squared-norm ratios. Follow `J` across the lines to see how the optimiser updates the design.
- `start` summarises the initial and final parameters, the final objective, the pair count and the optimiser status. `reference` compares that endpoint with the sweep using absolute error in `s` and relative error in `J`. `wall` gives the total elapsed time and the time spent on the vacuum solve and each pair.
- `[OK]` means the run met the decay requirement and the reference and pair-count tolerances. `[FAIL]` means the numerical comparison or budget requirement failed. `[VOID]` marks a run that could not be evaluated under the tutorial’s rules, for example because a solve exceeded the decay threshold.

In job M04Q, the two RTX 3060 runs took 393 s and 392 s. The vacuum run took 24.8 s, followed by 10 pairs at 36.3–38.6 s each, with about 25 s forward and about 12 s adjoint per pair. From the default start `s₀ ≈ 3.4352`, `J` rose from 3.2618 to 3.326053527. Both runs ended at `s = 3.026563` with `J = 3.326053527`. The final line reported:

```text
[OK] Example 4 quick setting (|s - s*| 5.24e-04 <= 0.02, rel |J - J*| 5.68e-08 <= 0.001, 10 pairs <= 30, optimiser status 'converged')
```

The measured patch power was about 3.3× the empty-box value in M04Q. Inference: the finite dielectric block redistributes transmitted light towards the axis. Patch power by itself leaves the location of the intensity maximum undetermined.

## 9. Make it yours

For a first variation, try a different starting permittivity within the same bounds. Keep `quick` before `--start` so the wrapper forwards the option to `case_d.py`.

```sh
examples/04_inverse_design/run.sh quick --start 4.0
```

Expect `[FAIL]` and exit 1: the recorded run from `--start 4.0` stopped after one evaluation and missed both endpoint
tolerances (see Limits). It shows how the verdict reports a search that did not reach the maximum.

- **Change the objective.** To measure flux through a different window, edit `PATCH` and expand or move `SLAB_D` as needed to cover the selected samples. Use the same patch for the empty-box reference and the optimisation loop. For a different observable, update both the forward measurement and its adjoint excitation, then check the resulting gradient against central finite differences. Inference: changing only the reported forward quantity can leave the optimiser following the derivative of the old objective.
- **Change the design region.** Edit `DES_D`, then check that `SLAB_D` and `PATCH` still sit downstream where you want to collect power. Update `ARGS` if the new layout needs a different grid. `unif(s)` already takes its array shape from `DES_D`. To assign a variable to each cell, replace `unif(s)` and the scalar gradient sum with a mapping from optimiser variables to the permittivity arrays and return the corresponding gradient components.
- **Change the material range.** Edit `BOUNDS` and choose a compatible `--start`. If you change the permittivity mapping in `unif`, apply its chain rule when forming the optimiser gradient. Keep the empty-box reference at `s = 1` if the quantity you want is gain over vacuum. Give a changed problem its own reference and stopping checks, since `S_STAR` and `J_STAR` belong to case D.

Use wavelengths within the fixed 300–900 nm source band. In v4/v5, the calculated source amplitude at the out-of-band target was 5.2e-22 of the band-centre amplitude, and the worst measured residual was 2.2e-7 against 1e-8. Inference: the objective at that target was dominated by numerical background. Patch flux can settle while the electric-field squared-norm ratio remains above the decay threshold. Register fixed run lengths and tolerances before running, and inspect both the objective and final/peak `sumE2`. Keep the existing failed residuals and verdicts; any convergence study requires a separate registration.

The pixel design is a separate problem. It uses a box 3 λ across, or 1350 nm. At thickness 1 λ, it has 820 125 cells on a 135 × 45 × 135 grid with 10 nm spacing. The 140 nm patch rewards power near the axis. For the target at 1.4 λ, or 630 nm, the geometry gives NA ≈ 0.73 and an estimated diffraction-limited spot radius of about 375 nm. The phase-lens witnesses are starting points for comparing forward fields. The quick driver only varies a uniform scalar, and `run.sh validate` has yet to run the pixel optimiser.

**Historical pixel illustrations — validation pending.** The geometry diagram depicts the earlier per-cell design setup. The intensity maps show the empty-box and analytic phase-lens witness fields from the historical forward runs described below. These are checked-in figures. The scalar case D runner leaves them as they are and produces no plots.

![Historical per-cell design geometry](figures/geometry.png)

![Intensity maps for the empty box and the analytic phase-lens witnesses](figures/field_maps.png)

HPC job X15 used fp64, v6 geometry and 24000 steps at 450 nm. With intensity normalised to the empty-box value of 1, the two witness designs for 1.4 λ and 2.2 λ gave peak target-plane intensities of 16.3 and 8.4. Their brightest points reached 19.7 and 10.0 at 420 nm and 590 nm behind the box, respectively. Their target planes were at 630 nm and 990 nm. Inference: the phase profile for a thin lens places the intensity maximum too close to these finite-thickness witnesses.

Use the recorded pixel runs to choose what to check in a custom setup. Version labels identify records where the summary gives no job ID.

| What to check | Recorded result |
|---|---|
| Gradient agreement and gain over the start | v1 measured finite-difference errors of 1.3e-8 to 4.2e-6 against 1e-3; the G4 gate measured 1.4e-5. The v1/v2 gain was 2.29 % (rounded to 2.3 % in the history) against the 50 % target. |
| Headroom at higher permittivity | In internal iteration v3, with ε up to 16, the best uniform design was 3.4 % above the half-density slab against the 50 % target. |
| Patch power versus electric-field squared-norm decay | In internal iteration v6, jobs X3s0/X3s1 ran 48 forward solves on V100. The best witness reached `J/J_empty = 14.65`, and the uniform slab gave 3.6 to 6.5 times the empty-box patch power across the candidate configurations. At `N = 24000`, the uniform `ρ = 0.5` slab accounted for most of the excessive residuals, with values of 1.4e-7 to 5.3e-7 against 1e-8. |
| Decay with a longer run | In internal iteration v7, jobs X26/X27 ran 48 fp32 solves at `N = 48000`. The 1 λ half slab reached 1.33e-8 against 1e-8. The predicted margin was about 2×, and the run missed the decay target by 1.3×. In the 0.75 λ configurations a lens witness exceeded the decay target, with residuals up to 1.2e-6. The recorded fp32 and earlier fp64 values of `J` agreed at 1.0443e-7. |

## Verification

The driver pins the case D reference `s* = 3.027087`, `J* = 3.326053338` (`S_STAR`, `J_STAR` in `case_d.py`), taken from the 61-point sweep G10′ (HPC job X5, Tesla V100, fp64); the sweep record itself is not in this repository. A run passes when `|s - s*| <= 0.02` and the relative `J` error is at most 1e-3 within 30 pairs. The replayed default-start run in the [figure provenance](../../docs/assets/FIGURES_PROVENANCE.md) (EX4R) ended at `s = 3.026562879`, `J = 3.326053527`, inside both tolerances. Inference: this checks that the case D gradient can drive the optimiser to the pinned maximum; it does not re-establish the sweep. Accepted pixel-design result is TODO(gpu).

## Limits

- Case D runs one search from the supplied start. In fp64, the default start `s0 = 3.4352` reached `s = 3.026563`, `J = 3.326053527` in 10 pairs and passed. `quick --start 4.0` evaluated only `s = 4.000000`, returned `J = 3.222706630` after one pair and failed both endpoint tolerances. The independent sweep measured `J = 3.213068459`, `3.214378466`, `3.217568506` and `3.222706630` at `s = 3.85`, `3.90`, `3.95` and `4.00`, respectively. At `s = 4.0`, the adjoint slope was `dJ/ds = +0.1226961` and the one-sided finite-difference slope was `+0.1226902`. The positive slope means a small feasible move toward lower permittivity decreases the objective. This explains the local stop even though the interior reference has a higher objective (I180V2A, RTX 3060).
- Case D optimises one uniform relative permittivity. The historical pixel setup assigns a permittivity to each design cell. Its validation entry point currently returns `VOID` before simulation, and pixel optimisation acceptance remains TODO(gpu).
- `J` measures +z power through one small patch at 500 nm relative to the empty-box power through the same patch. It leaves the focal position, spot size and total transmitted power undetermined.
- The sweep comparison, pair budget and decay check apply to the documented fp64 case D configuration. Changes to the grid, source, material range, monitor or run lengths need their own reference and checks. The sweep varies permittivity on one grid, so it provides no mesh or time-window convergence evidence.
