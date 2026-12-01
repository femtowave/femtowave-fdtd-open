# Passive-interface accuracy follow-up

These V100 experiments retain a single 220 fs pulse and 501 wavelengths
over 300–900 nm for the built-in 20 nm Drude sphere. The reference is
analytic Mie with exactly the same Drude parameters. RMS values below
use 350–470 nm and are normalized by that quantity's analytic peak;
they are not pointwise relative errors.

![V100 accuracy comparison across grid spacings](figures/passive_accuracy_progress.png)

The magenta full-tensor curve is a rejected local trial (H25b): EXT/SCA
band RMS 0.0312542/0.0503163 did not satisfy the frozen requirement of
20% improvement over the 1 nm diagonal method; both FWHM errors worsened.
It is shown to retain the negative result and is not included in this PR's
solver implementation.

On the Yee grid, the sphere's curved surface in the baseline is represented as a staircase. The resulting geometry error is a known limitation of the method.
**Inference** — The trial and its controls point to spatial and interface discretization in the remaining discrepancies. They leave each component's share unresolved.
Body-fitted finite element and discontinuous Galerkin methods represent the curved surface directly. See [limitations §13](limitations.md#13-plasmonic-resonance-heights-linewidths-and-channel-balance-are-sensitive-to-the-grid).

## Refinement: H24a, Slurm 10311728

Source archive `phi_5f25fc9_tree.tgz`, MD5
`18cd83eea09e975bab7d857f58f17f11`, matches the implementation tested in
H23b/H23d. H24a uses 400 cells per side, 0.25 nm spacing, 48 PML cells,
and two-plane symmetry. The frozen gate required at least 25% lower
EXT and SCA RMS than H23d's 0.5 nm result, closer peak height and FWHM,
and tail error no worse than the prior error plus 0.01 of Mie peak.

| Quantity | 1 nm interface | 0.5 nm interface | 0.25 nm interface | Mie |
|---|---:|---:|---:|---:|
| EXT normalized RMS | 0.0301902 | 0.0175342 | 0.00852325 | 0 |
| SCA normalized RMS | 0.0589900 | 0.0357027 | 0.0180375 | 0 |
| EXT peak | 18.9849 | 20.0837 | 21.2596 | 22.3632 |
| SCA peak | 5.90277 | 6.60731 | 7.42360 | 8.23538 |
| EXT FWHM (nm) | 7.64977 | 7.46327 | 7.06535 | 6.78513 |
| SCA FWHM (nm) | 7.29972 | 7.60607 | 7.11749 | 6.83732 |

All H24a gates pass; the run exits zero with a finite 501x4 spectrum and
no NaN/Inf log tokens. The 0.25/0.5 nm RMS ratios are 0.486093 (EXT) and
0.505214 (SCA). Tail errors decrease to 0.000967791 and 0.0000207307 of
Mie peak. One wall observation is 2131.62 seconds versus H23d's 170.25
seconds. This is a cost observation, not a repeated timing benchmark.
The remaining peak deficits are about 4.93% (EXT) and 9.86% (SCA), so
small band RMS must not be presented as sub-percent accuracy everywhere.

## Error controls: H24c, Slurm 10311979

At 0.5 nm, change one setting at a time against the same H23d reference.
The frozen screen required each maximum band change to be <=0.001 of
Mie peak; all runs pass with finite complete spectra.

| Change | EXT maximum change / peak | SCA maximum change / peak | Wall (s) |
|---|---:|---:|---:|
| Double field precision | 3.43861e-7 | 4.82283e-7 | 278.24 |
| Halve time step | 6.04577e-5 | 5.48178e-5 | 339.96 |
| Expand domain 200 to 240 cells | 4.43838e-6 | 1.22574e-5 | 255.18 |

The reference wall observation is 170.25 seconds. These controls suggest
that rounding, time discretization and boundary proximity are secondary
to the spatial/interface error in this tested case. They do not isolate
every possible error source or justify a general conclusion for other scenes.

## Fraction sampling: H24b, Slurm 10311951

Increasing the fraction quadrature from 8^3 to 16^3, 32^3 or 64^3
subcells did not pass its preregistered 5% improvement gate. At 16^3,
EXT/SCA RMS ratios were 0.996034/0.994651 relative to 8^3, and the SCA
width error became slightly worse. All variants completed and were finite;
the scientific result is negative. The optional sampling implementation
remains a local experiment and is not recommended as an accuracy fix.

These are Drude-sphere convergence tests, not a reproduction of Fan et al.'s
Ag/Si core-shell figure. Neither the finite runs nor refinement establish
general stability. Default behavior remains opt-out as documented in
`passive_harmonic_interface_trial.md`.
