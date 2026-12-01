# Example 15 — dielectric pillars on a glass substrate: T, R against RCWA

A square array of dielectric cylinders standing on glass, lit at normal incidence from the air side. Pillar: radius
0.12 µm, height 0.25 µm, constant ε = 6.25 (n = 2.5); period 0.40 µm; glass n = 1.45. Wavelengths 600–1000 nm. The
shortest wavelength is longer than n_glass × period = 580 nm, so only the zeroth diffraction order propagates, in
the air and in the glass.

This example shows the **substrate structure path** (`--layout substrate --structure FILE`): the objects come from a
structure file (`pillars.json`), the glass half-space from the layout (`--n-glass`). In the file, x and y are measured
from the centre of the unit cell and z is the **height above the glass surface** (the pillar's base at z = 0, its
centre at z = 0.125 µm). See `docs/structure_tutorial.md` for the coordinate frames of every scene.

## Run

```sh
examples/registered/15_pillars_on_glass/run.sh       # three runs, then the RCWA comparison; exit 0 = every gate passed
python3 tools/structure_preview.py examples/registered/15_pillars_on_glass/pillars.json --scene pbc-substrate --n-glass 1.45 \
    --height-um 0.25 --cell 400 400 --dx-nm 5 --slice xz:0 --slice xy:125 --out pillars_preview.png   # look first
```

Runs: dx = 10 nm and dx = 5 nm with the same physical lengths (every gap in cells scales with 1/dx: PML 240 nm, glass
monitor 300 nm below the surface) and the same simulated time (2.0 ps), and a reverse run at 5 nm with ε = 5.76. Wall time: 510 s on an RTX 3060
(validation run 44293434105), 284 s on a V100 (HPC job PV17).

## Reference

`tools/rcwa2d.py` with `--n-sub 1.45`, 11 harmonics per axis (23 × 23), the normal-vector rule, evaluated at the FDTD
wavelengths (`out/rcwa.dat`). Its substrate self-checks pass (film on glass against the exact three-medium formula,
1.2e-15; energy conservation with the substrate, 1.6e-14; CPU, run id not recorded here). The truncation spread at 11
harmonics for this case is not measured: C1 measures agreement with this RCWA calculation, not a 1 % bound against a
converged reference.

## Gates (fixed before the first FDTD run of this example)

| gate | what | tolerance |
|---|---|---|
| C1 | dx 5 nm: max over the band of \|T_total − T_RCWA\| and \|R_total − R_RCWA\| | ≤ 1e-2 |
| C2 | the C1 error at 5 nm is smaller than at 10 nm | — |
| C3 | reverse test: ε 5.76 instead of 6.25 must fail C1 | worst > 1e-2 |

`T_total` and `R_total` are the total-flux columns of `substrate_flux.dat` (power through the monitor planes,
normalised to the incident flux). A missing column or value makes the comparison VOID (exit 2). **Registration v1 is red and stays on record** (V100, HPC job PV14): C1 43 (tolerance 0.01). Diagnosis (inference, from the incident-flux column): the run used
the scene's default 20–40 THz source band, so almost no incident power reached 600–1000 nm (incident flux column
`Sinc` 1e-9 – 1e-8). v2 adds `--fmin-thz 290 --fmax-thz 510`; the gates are unchanged. **Measured, registration v2 (RTX, validation run 44293434105, 510 s): every gate passed.** C1 dx 5 nm 8.027e-3
≤ 1e-2; C2 5 nm 8.0e-3 < 10 nm 1.47e-2; C3 the reverse structure (eps 5.76) gives 4.963e-1 and fails C1 as required.
**V100 rerun (HPC job PV17, 284 s): every gate passed with the same numbers** (C1 8.027e-3, C2 8.027e-3 < 1.467e-2,
C3 4.963e-1).

## Limits

* On the Yee grid, the pillar’s curved edge is represented as a staircase. The resulting geometry error is a known limitation of the method. **Inference** — Staircasing contributes to the discrepancy from the reference. Body-fitted finite element and discontinuous Galerkin methods represent the curved surface directly. See [limitations §13](../../../docs/limitations.md#13-plasmonic-resonance-heights-linewidths-and-channel-balance-are-sensitive-to-the-grid).
  C2 checks that the difference from the RCWA reference is smaller at 5 nm than at 10 nm. Two grids leave the convergence rate and the staircase contribution unresolved.
* One constant ε for all objects in this path (the solver refuses a dispersive material or a second ε value).
* Normal incidence only. Objects must stand on or above the surface (0 ≤ z ≤ `--height-um`).

The flags and the comparison in the run/compare scripts were checked against the solver's real options.
