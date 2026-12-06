# Solar absorber: planar reference and mesh sensitivity

In increasing z, light meets
an optional gold disk (-70 to -30 nm), silica (-30 to 0 nm, eps = 2.10), then
the gold mirror (0 to 150 nm). The square period is 300 nm. The normal-incidence
source travels along +z with E along x; no symmetry planes are used.

[baseline_structure.json](../../05_solar_absorber/baseline_structure.json) is the disk cell;
[planar.json](../../05_solar_absorber/planar.json) removes only the disk.
The planar reference is air / silica 30 nm / gold 150 nm / air, illuminated
from the air side. `reference.py` calls `tools/tmm_oblique.py` at zero angle
with `materials/Au_JC1972_4P.json` and constant silica eps = 2.10.
The periodic structure-file scene accepts one dispersive material.

## Baseline checks and tolerances

The `baseline_run.sh` header gives the complete numerical settings.

| Check | Measurement and threshold |
|---|---|
| Planar absorptance against TMM | Every one of 1201 frequencies across 400--1000 nm: absolute absorption difference <= 0.01, fp32 at 2.5 nm cells |
| Planar output consistency | Maximum absolute (1-R-T-A) <= 1e-3 |
| Planar field shutoff | Explicit `[SHUTOFF] stopped at step` result |
| Disk output consistency | Maximum absolute (1-R-T-A) <= 1e-3 in every 10, 5, 2.5 nm run |
| Disk band-maximum refinement | All three meshes; 5 vs 2.5 nm global sampled peak shift <= 5 nm and absolute peak absorption change <= 0.02 |
| Disk field shutoff | Explicit `[SHUTOFF] stopped at step` result in every mesh run |

The disk comparison requires the fp32 planar run to meet all its limits. An fp32 planar error of up to 0.02 permits a separate fp64 diagnostic. The verdict uses the fp32 result. Sampling is uniform in frequency; the peak is the
global sampled absorption maximum within the requested window, without a
fit or interpolation. All mesh runs retain the same physical clearances.

The conservation check is output consistency: the solver defines A = 1-R-T.
It is not independent evidence of volume dissipation. The E-squared shutoff
level is 1e-8; this indicator does not bound the spectral error. The spectral
autostop check is deferred beyond nmax so the explicit field shutoff decides.

## Reproduce

After building with `tools/build_v1.sh`, run the planar case or the full baseline sequence.

```sh
bash examples/registered/05_solar_absorber/baseline_run.sh stage1
# Full sequence: planar checks followed by the disk checks
bash examples/registered/05_solar_absorber/baseline_run.sh
```

Results are written under `out/`, or `$OUT` when supplied. Each case records
the solver log, exit status, unmodified spectra, metrics and judge output.
The baseline runner reports the check results for these settings.

## Baseline measurements

The planar comparison met its tolerances on an NVIDIA GeForce RTX 3060. At 2.5 nm cells the fp32 maximum pointwise absorption error was
0.000358267307, and the fp64 repeat gave 0.000369050563 on the same GPU. The repeat does not replace the fp32 result.

Both precisions reached explicit shutoff. Their maximum consistency residuals were 9.71e-07 and 9.84e-07, respectively, against 0.001.

| Cell (nm) | Band maximum (nm) | A at band maximum | Interior peak (nm) | A at interior peak | max residual | Shutoff |
|---|---|---|---|---|---|---|
| 10 | 400.000 | 0.974844 | 878.155 | 0.589623 | 9.37e-07 | stopped |
| 5 | 400.000 | 0.973945 | 842.104 | 0.585780 | 9.498e-07 | stopped |
| 2.5 | 400.000 | 0.975771 | 831.602 | 0.578586 | 9.785e-07 | stopped |

These measurements on an NVIDIA GeForce RTX 3060 met the baseline checks. The maximum residuals at 5 and 2.5 nm were 9.4976e-07 and 9.7851e-07 before rounding. The band maximum shifted by 0 nm and its absorptance changed by 0.001826.

### Interior resonance in the baseline disk

The global sampled maximum lies at the 400 nm band edge. A separate diagnostic with `diagnose_peak.py` applies the same 5 nm and 0.02 limits to the strongest strict interior local maximum.

The interior resonance shifts from 842.104184 nm to 831.601825 nm between 5 and 2.5 nm cells. The 10.502359 nm shift exceeded the 5 nm limit. Its absorptance changes by 0.007194, within 0.02. The global-maximum check met both limits. The selected-design study below uses the interior resonance throughout. The `tmm_error` field compares with the planar stack. That reference is exact for the stack without the disk.


AM1.5G-weighted absorption has not been computed. The [baseline tutorial](../../05_solar_absorber/baseline.md) identifies the ASTM G-173 global tilted spectrum. Weight the absorptance by spectral irradiance over 400–1000 nm.

## Interior resonance of the selected disk

The 2.5 to 1.25 nm resonance shift was 25.362873 nm and exceeded the 5 nm limit. Peak A changed by 0.006589, within the 0.02 limit.

| Cell (nm) | Interior resonance (nm) | Peak A | Shift per halving (nm) | Peak A change | max residual | Shutoff | GPU |
|---|---|---|---|---|---|---|---|
| 10 | 709.220472 | 0.952174 | - | - | 9.85e-07 | True | NVIDIA GeForce RTX 3060 |
| 5 | 782.778589 | 0.970808 | 73.558117 | 0.018634 | 9.81e-07 | True | NVIDIA GeForce RTX 3060 |
| 2.5 | 823.893111 | 0.983480 | 41.114522 | 0.012672 | 9.51e-07 | True | NVIDIA GeForce RTX 3060 |
| 1.25 | 849.255984 | 0.990069 | 25.362873 | 0.006589 | 9.77e-07 | True | NVIDIA GeForce RTX 3060 |

[Selected design and sweep](../../05_solar_absorber/README.md).

Repeat with v0 (2026-11-30, RTX 3060): the selected 5 nm design
peaked at 782.778589 nm with A = 0.970808, matching the earlier 5 nm spectrum. The fields reached explicit shutoff, the peak was measurable and the residual was 9.81e-7 against 1e-3.

## Running the selected design

`run.sh quick` runs spacer 10 nm, radius 60 nm, height 40 nm, period 300 nm
at 5 nm uniform cells. `run.sh validate` requests 1.25 nm, the finest
uniform mesh. `plot.py RESULT --single --selected --out FIGURE.png`
draws its absorption with a dashed air-side TMM no-disk control using the
same 10 nm spacer. Plotting runs separately and requires Matplotlib. Use `baseline_run.sh` for the planar stack and baseline disk.

The 1.25 nm uniform fp32 run used a 240 × 240 × 1144 grid (65,894,400 cells) and a 100000-step cap. Field shutoff occurred at step 37332, with a reported E-squared ratio of 6.74e-9. The maximum consistency residual was 9.7658e-07 against 0.001.

At 0.625 nm uniform spacing the grid would have 480 × 480 × 2280 cells (525,312,000). Six fp32 fields and three uint8 material-ID arrays alone require at least 14,183,424,000 bytes (13.209 GiB) before halos, ADE, CPML and monitors, exceeding the 12 GiB device. The 0.625 nm uniform case was not run.

## Graded-z refinement

With the selected geometry at 5 nm lateral spacing and 1.25 nm fine z
spacing, the comparison with the uniform 1.25 nm reference shifted the sampled resonance by 14.674 nm against a 2 nm limit.
The peak A change was 0.034403 against a 0.01 limit.

With graded z fixed, lateral halvings of 10 → 5, 5 → 2.5 and
2.5 → 1.25 nm shifted the resonance by 23.59, 8.31 and 6.36 nm, respectively,
each exceeding 5 nm per halving. See the [graded-z measurements](../../../docs/notes/ex05_stage2_graded_z.md)
for the full table. A repeat with the named-layer input and default interface anchoring reproduced the spectra, complex monitors and z-axis coordinates byte for byte. The 5 nm comparison still exceeded both limits. The shifts per lateral halving were 23.594, 8.314 and 6.360 nm.

On the Yee grid, the disk's curved rim is represented as a staircase. The resulting geometry error is a known limitation of the method.
**Inference** — Staircasing contributes to the baseline, selected uniform-grid and graded-z resonance shifts. These comparisons leave its share of each measured shift unresolved.
Body-fitted finite element and discontinuous Galerkin methods represent the curved surface directly. See [limitations §13](../../../docs/limitations.md#13-plasmonic-resonance-heights-linewidths-and-channel-balance-are-sensitive-to-the-grid).

## Limits

- The fixed graded z axis
  captures the planar interfaces while lateral refinement changes the
  sampled disk edge and the Courant step.
- The comparison of 0.625 nm and 1.25 nm lateral spacing on the same graded z axis remains unmeasured. Its shift limit is 5 nm.
