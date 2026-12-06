# Dielectric pillars on glass

Calculate the total transmittance and reflectance of a square array of dielectric cylinders on glass at normal incidence from air. The pillars have radius 0.12 µm, height 0.25 µm and constant relative permittivity 6.25 (n = 2.5). The period is 0.40 µm and the glass index is 1.45. Over 600–1000 nm, the wavelengths exceed the glass index times the period (580 nm). Only the zeroth diffraction order propagates in air and glass.

The periodic substrate layout takes the pillars from [pillars.json](pillars.json) and the glass half-space from the value of `--n-glass`. The structure file measures x and y from the center of the unit cell. Its z coordinate is the height above the glass surface, so the pillars start at z = 0 and their centers are at z = 0.125 µm. See the [structure tutorial](../../../docs/structure_tutorial.md) for the coordinate convention.

## Run

From the repository root, preview the structure or run the three simulations and their RCWA comparison.

```sh
python3 tools/structure_preview.py examples/registered/15_pillars_on_glass/pillars.json --scene pbc-substrate --n-glass 1.45 \
    --height-um 0.25 --cell 400 400 --dx-nm 5 --slice xz:0 --slice xy:125 --out pillars_preview.png
examples/registered/15_pillars_on_glass/run.sh
```

The 10 nm and 5 nm grids use the same physical distances and 2.0 ps of simulated time. The absorbing layer is 240 nm thick and the glass monitor lies 300 nm below the surface. The third run uses the 5 nm grid and changes the pillar permittivity to 5.76 as a control. The script returns 0 when every check meets its requirement. Missing comparison data, including a required column or value, gives exit 2.

## Reference and results

The comparison uses `tools/rcwa2d.py` with `--n-sub 1.45`, 11 harmonics per axis (23 × 23) and the normal-vector rule. The script evaluates RCWA at the FDTD wavelengths and saves it as `out/rcwa.dat`. The CPU reference checks measured 1.2e-15 against the exact three-medium formula for a film on glass and a 1.6e-14 energy-conservation residual with the substrate.

Compare the total-flux columns `T_total` and `R_total` in `substrate_flux.dat`. Both columns give power through their monitor planes normalized to the incident flux. The error below is the largest absolute difference in either column from RCWA across the band.

| Check | Requirement | Measured |
|---|---|---|
| Agreement with RCWA | 5 nm error ≤ 1e-2 | 8.027e-3 |
| Grid refinement | 5 nm error smaller than 10 nm error | 8.027e-3 at 5 nm and 1.467e-2 at 10 nm |
| Changed-permittivity control | Error > 1e-2 with ε = 5.76 | 4.963e-1 |

The first run on a Tesla V100 missed the 1e-2 limit with a worst difference of 43. Its incident-flux column `Sinc` was only 1e-9 to 1e-8. That observation points to the 20–40 THz source band, which supplies little incident power over 600–1000 nm. Repeats with `--fmin-thz 290 --fmax-thz 510` met all three requirements with the values above. The workflow took 510 s on a GeForce RTX 3060 and 284 s on a Tesla V100.

## Limits

- The reference uses a finite set of harmonics. Its truncation error for this structure is unmeasured, so the 1% threshold applies to agreement with the specified RCWA calculation.
- The Yee grid staircases the curved pillar edge. Staircasing likely contributes to the discrepancy. The two grids show a reduction in error and leave the convergence rate and the size of the staircasing contribution unresolved.
- The substrate layout supports only normal incidence and one shared constant permittivity for all objects. Every object must lie within 0 ≤ z ≤ `--height-um`.
