# Example 4 — Adjoint inverse design in open space

Find the uniform relative permittivity of a dielectric box that sends the most forward power through a small patch behind it. The run saves every tested design's fields and compares the result with a reference sweep.

The measured quick run took 393 s on a GeForce RTX 3060.

## Input

This example has no `sim.json`. The input is the block of constants near the top of `examples/04_inverse_design/case_d.py`; the objective wavelength (500 nm) is set in its `case()` function. These are the lines to edit for a different box, patch or material range. The default search starts at approximately 3.4352. To change just the start, pass `--start` as shown in [Change something](#change-something).

```python
NMAX_FWD, NMAX_ADJ = 12000, 6000
ARGS = [NMAX_FWD, 4, 100, 50, 20.0, 12.0, 4.0]
DES_D = fd.Box(20, 81, 17, 74, 20, 81)
SLAB_D = fd.Box(40, 61, 84, 85, 40, 61)
PATCH = fx.Patch(k=0, i0=0, i1=20, j0=0, j1=20, normal=1.0)
BOUNDS = (1.0, 4.0)
```

| Field | Meaning |
| --- | --- |
| `NMAX_FWD`, `NMAX_ADJ` | Fixed step counts for the forward and adjoint solves. |
| `ARGS` | Solver settings, including a grid of 100 cells per axis at 4 nm spacing. |
| `DES_D`, `SLAB_D` | Design box and field monitor slab: inclusive, one-based global indices in x, z, y order (`i0, i1, k0, k1, j0, j1`). `DES_D` is 62 × 58 × 62 cells. |
| `PATCH` | Target: zero-based `i`, `k`, `j` offsets from the lower corner of `SLAB_D`, giving 21 × 21 flux samples at global x, y 40–60. Power along +z counts positive. |
| `BOUNDS` | Inclusive bounds on the single, dimensionless relative permittivity `s`. |

## Run

Use Bash from the repository root with Python, NumPy, SciPy and `bin/femtowave_fp64` built with `tools/build_v1.sh`. [Installation guide](../../docs/install.md)

```sh
set -o pipefail
examples/04_inverse_design/run.sh 2>&1 | tee case_d.log
```

| Look for | What it tells you |
| --- | --- |
| `Results:` | Path to a fresh `case_d.XXXXXXXX` directory. |
| `vacuum patch power` | Empty-box spectral patch power, electric-field decay ratio and solve time. |
| `pair` | One forward and adjoint evaluation. Shows `s`, normalised patch power `J`, signed slope `dJ/ds`, timings and decay ratios. |
| `start`, `reference`, `wall` | Starting value `s0`, final `s` and `J`, pair count and optimiser status; the comparison with the reference sweep; total and per-solve elapsed time in seconds. |

On an RTX 3060 with the current code the first lines read:

```
   vacuum patch power 1.999159717e-08, decay 5.556e-21, 24.3 s
   pair  1: s 3.435201  J 3.261762448  dJ/ds -2.069154e-01  (forward 24.2 s, adjoint 12.6 s; decay 1.3e-10 / 3.2e-12)
```

The script exits 0 when the result is within tolerance, 1 when it is outside, and 2 when a solve did not decay, when Python, NumPy, SciPy or `bin/femtowave_fp64` is missing (it prints a line saying which; if the message contains `executable unavailable`, build `bin/femtowave_fp64` per the installation guide), or when the driver handled a runtime error. `set -o pipefail` keeps that exit code through `tee`.

## Results

Use the directory printed after `Results:`. It is under `examples/04_inverse_design/out/` by default. Set `OUT` to use a different parent directory. The empty-box solve is in `vacuum/s1/`. For evaluation `N`, look in `loop/itN_fwd/` and `loop/itN_adj/`.

| File | What it holds |
| --- | --- |
| `design.json`, `eps.bin` | Solver input and three relative-permittivity arrays for that solve. Match the final `s` and `J` on the `start` line to the `pair` line with the same values to find its design. Read the arrays with `femtowave.design.read_eps_map`. |
| `design_dft.bin`, `probe_dft.bin` | Both solve directories hold `design.json`, `eps.bin`, `design_dft.bin` and `probe_dft.bin` beside `run/`; the adjoint directory also holds `src.bin`. From the repository root, put `python/` on `PYTHONPATH` to import the readers. Complex electric-field maps at 500 nm for the design and probe regions. Read them with `femtowave.design.read_region`. Arrays use x, z, y, wavelength order and hold raw DFT amplitudes. |
| `run/log.txt`, `run/probe_timeseries.csv` | Solver messages and sampled field diagnostics. The driver divides the last sampled `sumE2` by its sampled peak to report decay. |
| `case_d.log` | Console log saved by the command above. Read the `pair` lines in order for the objective history. These include trial evaluations. |

![Central cross-section of the Case D geometry and normalised patch power by evaluation](../../docs/assets/ex4_thumb.png)

The recorded objective rose from 3.2618 to 3.326053527. The best design sends about 3.3 times the empty-box power through the patch. To plot this run's own objective history: `awk '$1 == "pair" {gsub(/:/,"",$2); print $2,$6}' case_d.log` gives evaluation and `J` pairs.

### Is it right?

Read the `start` and `reference` lines in `case_d.log`. The default run reported `s = 3.026563` and `J = 3.326053527`. The 61-point fp64 reference sweep gave `s* = 3.027087` and `J* = 3.326053338`.

| Metric | Tolerance | Recorded value |
| --- | ---: | ---: |
| Absolute difference in `s` | 0.02 | 5.24e-04 |
| Relative difference in `J` | 1e-3 | 5.68e-08 |
| Forward/adjoint pairs | At most 30 | 10 |

Check that the decay ratio on the `vacuum patch power` line and both ratios on every `pair` line are at or below 1e-8 (sampled electric field). When every solve decayed and all three numerical comparisons are within tolerance, the final line names `Example 4 quick setting` with its result and the script exits 0. The optimiser status is reported for context.

## Change something

Try a different starting permittivity. Keep `quick` before `--start` so the wrapper forwards it to the driver.

```sh
examples/04_inverse_design/run.sh quick --start 4.0
```

| Field | What to change |
| --- | --- |
| `--start` | Choose a value from 1.0 to 4.0. The start can affect the result. [Limits](#limits) |
| `PATCH`, `SLAB_D` | Move or resize the target. Keep the patch and its neighbouring field samples inside the slab, and use the same patch for the empty-box and design solves. |
| `DES_D`, `BOUNDS` | Change the uniform box or the allowed material range. Check the clearances and choose a compatible start. Use a new reference for the changed problem. |

For a different objective, update its measurement and adjoint excitation together. Check the new gradient against central finite differences.

## The model and the physics

A plane-wave pulse with electric field along x travels along +z toward a lossless dielectric box in vacuum. The open-space scene uses convolutional perfectly matched layers (CPML) on all faces. The pulse uses the fixed 300–900 nm source band. Case D samples the fields at 500 nm. [Manual](../../docs/manual.md), [Open-space adjoint capabilities](../../docs/capabilities.md#open-space-adjoint)

The target lies behind the box. In `PATCH`, `k=0` selects the magnetic-field plane halfway between the electric-field planes at global z indices 84 and 85. The slab includes neighbouring electric-field samples for the curl used in the flux calculation. The driver integrates the forward component of the Poynting flux over the patch. It divides that power by the power through the same patch with `s = 1`, making `J` dimensionless.

The adjoint source uses the forward fields at the patch and the flux objective. The driver enables adjoint normalisation and uses `adjoint_window_scale=4.0`. The forward and adjoint fields in the box give the permittivity derivatives. Since the same `s` fills every cell and component, the driver sums those derivatives to get the slope for the bounded L-BFGS-B search.

<a id="limits"></a>

## Limits and notes

- The search starts from one value. From `--start 4.0`, the recorded run used one pair and returned `J = 3.222706630`. At that bound, the positive slope means a small move toward lower permittivity lowers the objective, even though the sweep found a higher value in the interior.
- Patch power alone leaves focal position, spot size and total transmitted power undetermined. The sampled `sumE2` ratio measures electric-field decay. Energy conservation and convergence with grid spacing or run length require separate checks. [Limitations](../../docs/limitations.md)
- Reproduce the reference with the documented fp64 grid, source, bounds, target and step counts. Use monitor wavelengths within the fixed source band.
- The [per-cell geometry](figures/geometry.png) and [phase-lens field maps](figures/field_maps.png) show earlier forward runs at 450 nm. Their target-plane intensity peaks were 16.3 and 8.4 times the empty-box intensity for the two lenses. The runnable example varies a uniform scalar. The reserved `validate` mode exits before launching the per-cell simulation.
