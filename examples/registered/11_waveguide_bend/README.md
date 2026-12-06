# Example 11 — waveguide bend: bend mode and straight-to-bend junction loss

Where a straight silicon strip enters a bend, the mode has to reshape: in the bend it leans towards the outside. The
mismatch between the two modes is a loss at every straight–bend junction (two per bend: in and out). This example
computes, for a 0.50 × 0.22 µm strip at 1.55 µm and radii from 3 to 50 µm:
- the bend mode (effective index and outward shift);
- the junction loss, with two overlap estimators.

It uses the host-side mode solver `src/mode_solver.hpp` ([`docs/mode_solver.md`](../../../docs/mode_solver.md)) with
the conformal transformation of a bend into a straight guide.

From the repository root, run the host solve with a C++17 compiler.

```sh
examples/registered/11_waveguide_bend/run.sh
```

Set `OUT` to select the output directory. It defaults to `examples/registered/11_waveguide_bend/out/`.
The solve writes `bend_sweep.csv` and `fields_R5.csv` directly there. Plotting is optional and uses `python3` with
`numpy` and `matplotlib`. If plotting is skipped because those dependencies are absent, the launcher still returns the solve's status. To plot the saved
CSV data later, pass the selected output directory to `plot.py`.

```sh
python3 examples/registered/11_waveguide_bend/plot.py "examples/registered/11_waveguide_bend/out"
```

This writes `bend_example.png` directly in that directory.

The plotter reads the two CSVs independently. If it cannot read or parse one, it reports
the file and error on stderr, skips that panel, and continues with the other CSV.
It saves `bend_example.png` if at least one panel is readable. If reading a CSV fails or a numerical check fails, `run.sh` exits 1 after attempting to plot the output. A build or solver output error exits 2 before plotting.

![Example 11: junction loss against radius; TE0 of the straight guide and of the R = 5 um bend](bend_example.png)

## Method and model inputs

| | value |
|---|---|
| wavelength | 1.55 µm |
| silicon, oxide | n = 3.48 and n = 1.444, constants: model inputs, not optical-constant data |
| strip | 0.50 × 0.22 µm, oxide on every side |
| bend | radius R = 3, 5, 10, 20, 50 µm (at the strip centre), bend centre on the −x side |
| grid | dx = dy = 10 nm, domain 2.0 × 1.2 µm, PEC walls; mirror-symmetric sampling, mean permittivity on edges |

**Conformal transformation.** A bend of radius R maps onto a straight guide whose permittivity is tilted:
ε_eq(x, y) = ε(x, y) (1 + x/R)², with x measured from the strip centre. The mode solver then finds the bend mode as a
straight-guide mode of ε_eq. Its n_eff refers to the centre radius R.

**Junction loss.** The loss is the overlap of the straight mode with the bend mode at the junction, centred,
η = (Σ E₁·E₂)² / (Σ|E₁|² Σ|E₂|²) over the transverse E samples, and loss = −10 log₁₀ η.

The E × H power overlap is also reported for comparison. The map used here scales ε only, so the bend mode's H
belongs to the transformed frame. The resulting E × H overlap can exceed 1.

**Not modelled.**
- Radiation loss of the bend itself: this solver is real-valued, and the PEC walls stop the outward radiation.
- Leakage into a substrate.
- Sidewall roughness.

At R = 3 µm, widening the PEC domain from 2.0 to 3.0 µm at a fixed 1.2 µm height and 10 nm grid spacing
changed n_eff by 8.9e-7. This reports sensitivity to those two domain widths for that radius. Quantifying bend
radiation requires an open-boundary model.

## Checks, tolerances fixed before the run

| check | tolerance | measured |
|---|---|---|
| every eigen-residual | 1e-8 | 7.4e-12 |
| R = 10⁶ µm against the straight guide: \|Δn\|; \|1 − η\| | 1e-6; 1e-6 | 1.5e-13; 9.3e-14 |
| junction loss scales as R^p between R = 20 and 50 µm | p in [−2.2, −1.8] | −2.000 |
| the bend mode stays even in y (the bend keeps the up/down mirror) | 1e-8 | 3.9e-14 |
| domain 2.0 vs 3.0 µm wide at R = 5 µm: \|Δn\| | 1e-4 | 4.8e-7 |
| reverse: the overlap of the straight mode with itself shifted by one cell (10 nm) must be < 1 − 1e-6 | > 1e-6 | 1.48e-2 |

In the run shown here, every numerical check passed and `run.sh` exited 0.

The launcher takes 133 s (about 2 min on one CPU core) in the recorded measurement and reproduces the direct solve.

The example reports centred loss from both estimators. The centred and offset comparisons use the
same numerical checks and tolerances. An offset comparison using E × H meets the numerical tolerances
but gives an unphysical negative loss at R = 3 µm (η > 1) because H is in the transformed frame.
The E-only overlap is bounded by 1 and peaks at zero offset for every tested radius even though the
centroid shifts outwards. A 10 nm shift reduces the straight mode's self-overlap by 1.5 % in the reverse
test. The E-only result suggests that the Ex discontinuities at the sidewalls dominate the overlap.
An optimal offset remains unverified with either estimator.

## What you should see (measured)

| R (µm) | n_eff (at R) | junction loss, E overlap (dB) | junction loss, E × H (dB) | mode centroid shift (outwards) |
|---|---|---|---|---|
| straight | 2.449096 | — | — | — |
| 3 | 2.463690 | 0.0431 | 0.0540 | 28.0 nm |
| 5 | 2.454356 | 0.0155 | 0.0195 | 16.8 nm |
| 10 | 2.450412 | 0.0039 | 0.0049 | 8.4 nm |
| 20 | 2.449425 | 0.0010 | 0.0012 | 4.2 nm |
| 50 | 2.449149 | 0.0002 | 0.0002 | 1.7 nm |

* **The radius comparison measures a log–log slope of −2.000 between R = 20 and 50 µm** for the centred transverse E-field mismatch
  (1 − η) in the 2.0 × 1.2 µm PEC domain. The table gives the per-junction losses for the five tested radii.
  Doubling the tabulated losses to estimate both junctions of a 90° bend gives about 0.09–0.11 dB at R = 3 µm and
  0.03–0.04 dB at R = 5 µm across the two estimators, before any radiation loss.
* **The mode's outward centroid shift increases as the tested radius shrinks**, from 1.7 nm at R = 50 µm to
  28.0 nm at R = 3 µm in this model.
* **n_eff at the centre radius rises** across the modeled sweep as R shrinks.

## Files

* `bend_modes.cc`: the sweep and the checks; built by `run.sh` against `src/mode_solver.hpp`.
* `run.sh`: builds, runs, plots; exit 0 if all checks pass and plotting succeeds or is skipped because the optional dependencies are absent.
* `plot.py`: junction loss against R (both estimators), Ex of the straight and the R = 5 µm bend mode.
* `bend_example.png`: the plot from the run above.
