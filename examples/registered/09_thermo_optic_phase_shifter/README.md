# Example 9 — thermo-optic phase shifter: dn_eff/dT and the π-phase budget

Heating a silicon waveguide raises its index, and with it the phase of the light. This is how almost every tunable
silicon-photonic circuit (switches, ring tuning, phase arrays) is driven. The number a designer needs is dn_eff/dT of
the guided mode, and from it the π-phase budget **L_π · ΔT_π = λ / (2 dn_eff/dT)**: a heater of length L must raise
the waveguide temperature by ΔT_π = (L_π·ΔT_π) / L for a π phase shift.

This example computes both for a 0.22 µm thick silicon strip in oxide, widths 0.40 to 0.80 µm, TE0 and TM0, at
1.55 µm, with the host-side mode solver `src/mode_solver.hpp` ([`docs/mode_solver.md`](../../../docs/mode_solver.md)).

From the repository root, run the host solve with a C++17 compiler.

```sh
examples/registered/09_thermo_optic_phase_shifter/run.sh
```

Set `OUT` to select the output directory. It defaults to `examples/registered/09_thermo_optic_phase_shifter/out/`.
The solve writes `sweep.csv` directly there. Plotting is optional and uses `python3` with `numpy` and
`matplotlib`. If plotting is skipped because those dependencies are absent, the launcher still returns the solve's status. To plot the saved CSV data later,
pass the selected output directory to `plot.py`.

```sh
python3 examples/registered/09_thermo_optic_phase_shifter/plot.py "examples/registered/09_thermo_optic_phase_shifter/out"
```

This writes `phase_shifter_example.png` directly in that directory.

If the plotter cannot read or parse `sweep.csv`, it reports `[FAIL] <file> <reason>` on stderr,
writes no new plot for that input, and `run.sh` exits 1.
A failed numerical check also exits 1 after attempting to plot the CSV output. A build or
solver output error exits 2 before plotting.

![Example 9: dn_eff/dT and L_pi x dT_pi against width](phase_shifter_example.png)

## Model inputs

| | value |
|---|---|
| wavelength | 1.55 µm |
| silicon, oxide | n = 3.48 and n = 1.444 at the reference temperature: model inputs, not optical-constant data |
| dn/dT | silicon 1.8e-4 /K, oxide 1.0e-5 /K: **illustrative model inputs. Replace them with the values for your material and temperature**; the results scale with them |
| strip | 0.22 µm thick, widths 0.40 … 0.80 µm in steps of 0.10; oxide on every side; the whole cross-section is heated uniformly |
| grid | dx = dy = 10 nm, domain 2.0 × 2.6 µm (PEC walls); mirror-symmetric sampling, mean permittivity on edges |

## Three routes to dn_eff/dT

1. **Re-solve.** The mode is solved at ΔT = +1 K and −1 K; the derivative is the central difference.
2. **Discrete Hellmann–Feynman.** dK²/dT = wᵀ (dA/dT) x / (wᵀ x). Here x is the mode, A the solver's operator, and
   w = R Q x its left eigenvector: the operator is not symmetric, but P R⁻¹ and R Q are. No second eigenproblem is
   solved.
3. **Perturbation integral.** The textbook first-order formula dn_eff/dT = ¼ Σ (dε/dT) |E|² dA, with the mode
   normalised to unit power. It is evaluated on the grid, each field component (including Ez) at its own position
   with its own ε.

## Checks, tolerances fixed before the run

| check | tolerance | measured |
|---|---|---|
| T1 every eigen-residual | 1e-8 | 2.8e-12 |
| T2 Hellmann–Feynman vs central difference (TE0 and TM0, every width) | 1e-5 relative | 1.2e-8 |
| T3 perturbation integral vs central difference | 2 % | < 0.001 % (1.1e-8) |
| T4 linearity: central difference with ±20 K vs ±1 K (W = 0.50, TE0) | 1e-3 relative | 8.5e-7 |
| T5 grid: dx 20 vs 10 nm (W = 0.50, TE0, 2.0 × 1.2 µm domain) | 2 % | 0.097 % |
| reverse: route 2 with the *right* eigenvector used as the left one must fail T2 | > 1e-5 | 5.3e-2 |

In the run shown here, every numerical check passed and `run.sh` exited 0.

**Routes 2 and 3 are not independent of each other.** The perturbation integral agrees with the re-solved
derivative to about 1e-8, much closer than its 2 % tolerance expected of a "continuum" formula. *Inference, not
proven here:* evaluated on the Yee samples with each component's own ε, that formula is the exact first-order
derivative of this discretisation, i.e. the same quantity as route 2. So the example has two independent routes
(re-solving and the derivative), not three.

The passing four-mode run took 3283 s (about 55 min on one CPU core). The first run's elapsed time and the raw
logs are pending provenance. PR #22 records the passing time, gate results and registration.

**The first run (recorded).** The reported numerical checks were within tolerance, but the run was red because TM0
was missing at W = 0.70 and 0.80 µm. The driver asked for only two modes per solve, and from W ≈ 0.70 µm TE1
overtakes TM0. The second run asks for four with the same tolerances.

## What you should see (measured)

For the electric energy share, each staggered sample uses the same field for both constituents. At silicon weight w,
the contributions are w n_Si² |E|² for silicon and (1 − w) n_oxide² |E|² for oxide. Their sum uses the same mixed
permittivity as the mode solver. The reported fraction divides the summed silicon contribution by the summed
electric energy.

| W (µm) | mode | n_eff | dn_eff/dT (1/K) | share of electric energy in Si | L_π · ΔT_π (µm·K) |
|---|---|---|---|---|---|
| 0.40 | TE0 | 2.23125 | 1.940e-4 | 0.864 | 3995 |
| 0.50 | TE0 | 2.44929 | 1.944e-4 | 0.915 | 3987 |
| 0.60 | TE0 | 2.57070 | 1.914e-4 | 0.935 | 4050 |
| 0.80 | TE0 | 2.69244 | 1.868e-4 | 0.951 | 4148 |
| 0.40 | TM0 | 1.69391 | 1.012e-4 | 0.513 | 7655 |
| 0.50 | TM0 | 1.77412 | 1.191e-4 | 0.569 | 6506 |
| 0.80 | TM0 | 1.91104 | 1.387e-4 | 0.635 | 5588 |

(`out/sweep.csv` has all five widths and all three routes.)

* **TE0's dn_eff/dT exceeds silicon's own dn/dT.** It is 1.94e-4 /K against the input 1.8e-4 /K, even though only
  86–95 % of the electric energy is in the silicon. *Inference:* in a high-contrast guide a change of the core index
  also changes how tightly the mode is confined, and that adds to the mode's index change. This is often written with
  the group index (≈ (n_g/n_eff)·Γ·dn/dT); the example does not test that formula.
* **TE0's π-phase budget is 3987–4148 µm·K across the five modeled widths** (0.40, 0.50, 0.60, 0.70 and
  0.80 µm), using uniform cross-section heating and the stated PEC domain. For a uniformly heated 100 µm section
  this corresponds to about 40 K, and for a 500 µm section about 8 K.
* **TM0's π-phase budget is 5588–7655 µm·K** in the same sweep, or 1.35 to 1.92 times the TE0 budget at the
  corresponding widths. The table shows TM0 has a smaller share of electric energy in the silicon.
* The optical model takes a uniform temperature change as input. Heater geometry, heat sinking and temperature
  profiles are outside the model. Route 3 gives the local permittivity derivative used in the perturbation integral.

## Files

* `phase_shifter.cc`: the sweep, the three routes and the checks; built by `run.sh` against `src/mode_solver.hpp`.
* `run.sh`: builds, runs, plots; exit 0 if all checks pass and plotting succeeds or is skipped because the optional dependencies are absent.
* `plot.py`: dn_eff/dT and L_π·ΔT_π against width.
* `phase_shifter_example.png`: the plot from the run above.
