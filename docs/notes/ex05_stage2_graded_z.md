# Solar absorber with graded z

The [Example 5 tutorial](../../examples/05_solar_absorber/README.md) and
[validation page](../../examples/registered/05_solar_absorber/README.md)
summarise the limits of the mesh results. This note retains the full measurement table.

The absorber has a 300 nm square period, a 60 nm radius and 40 nm thick gold disk, a 10 nm silica spacer, and a 150 nm gold mirror. The runs used normal incidence, Ex polarization, and 1,201 frequencies spanning 400–1000 nm. The resonance is the strongest sampled interior absorptance peak in 500–1000 nm.

The four graded runs use identical z coordinates, with 5 nm coarse spacing and 1.25 nm spacing through the stack. The Yee zH planes coincide with the disk, spacer and mirror interfaces at −50, −10, 0 and 150 nm relative to the structure origin. The CPML, source and monitor offsets stayed fixed across the sweep. The Courant time step varies with lateral spacing. Each run reached explicit field shutoff. The maximum residual of 1 − R − T − A checks reported output consistency because A is derived from R and T.

## Measured results

| x/y cell (nm) | z cell (nm) | Grid (cells) | Resonance (nm) | Peak A | Shift per halving (nm) | Max residual | Stop step | GPU |
|---:|---|---|---:|---:|---:|---:|---:|---|
| 10 | 5 to 1.25 graded | 30 × 30 × 491 | 840.336193 | 0.957382 | — | 9.85e-07 | 30100 | GeForce RTX 3060 |
| 5 | 5 to 1.25 graded | 60 × 60 × 491 | 863.930313 | 0.955666 | 23.594120 | 9.85e-07 | 34300 | GeForce RTX 3060 |
| 2.5 | 5 to 1.25 graded | 120 × 120 × 491 | 855.616036 | 0.993113 | 8.314277 | 9.92e-07 | 29100 | GeForce RTX 3060 |
| 1.25 | 5 to 1.25 graded | 240 × 240 × 491 | 849.255984 | 0.990113 | 6.360052 | 9.86e-07 | 36100 | GeForce RTX 3060 |
| 1.25 | 1.25 uniform | 240 × 240 × 1144 | 849.255984 | 0.990069 | — | 9.77e-07 | 37332 | GeForce RTX 3060 |

The 5 nm lateral grid with graded z differed from the 1.25 nm uniform grid by 14.674328930 nm in peak wavelength (limit 2 nm) and 0.034403000 in peak absorptance (limit 0.01). The wavelength shifts per halving were 23.594119859, 8.314277036 and 6.360051894 nm, each above the 5 nm limit.

The grid and geometry checks passed.

## Limits

The 5 nm lateral run exceeded both comparison limits. All three refinement steps exceeded the 5 nm limit per halving, so the sweep leaves lateral convergence unestablished. At 1.25 nm lateral spacing the graded and uniform runs reached the same sampled resonance and differed by 0.000044 in peak A.

On the Yee grid, the disk's curved rim is represented as a staircase. The resulting geometry error is a known limitation of the method.
**Inference** — Staircasing contributes to the measured shifts. Even at fixed graded z, changing lateral spacing changes both the sampled rim and the Courant step.
Body-fitted finite element and discontinuous Galerkin methods represent the curved surface directly. See [limitations §13](../../docs/limitations.md#13-plasmonic-resonance-heights-linewidths-and-channel-balance-are-sensitive-to-the-grid).
