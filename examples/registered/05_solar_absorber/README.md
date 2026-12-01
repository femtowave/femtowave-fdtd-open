# Solar absorber: registered validation

The graded Stage 2 sweep (10, 5, 2.5 and 1.25 nm) was repeated with the named-layer input under the
interface-anchoring default (validation runs 45932250966, 45940769366, 45946403617 and 45957807455).
Every compared output (spectra, complex monitors and z axis) was byte-identical to main's output in the same job, so the results below stand unchanged.
G1 (5 nm, run 45940769366) is red again. G2 is red again: the unchanged Stage 2 judge, applied to the four runs'
logged peaks and their common z-axis hash, gives halving shifts of 23.594, 8.314 and 6.360 nm (limit 5 nm).

Rulings R2 and R3 fix the baseline geometry and reference. In increasing z, light meets
an optional gold disk (-70 to -30 nm), silica (-30 to 0 nm, eps = 2.10), then
the gold mirror (0 to 150 nm). The square period is 300 nm. The normal-incidence
source travels along +z with E along x; no symmetry planes are used.

[baseline_structure.json](../../05_solar_absorber/baseline_structure.json) is the disk cell;
[planar.json](../../05_solar_absorber/planar.json) removes only the disk.
The planar reference is air / silica 30 nm / gold 150 nm / air, illuminated
from the air side. `reference.py` calls `tools/tmm_oblique.py` at zero angle
with `materials/Au_JC1972_4P.json` and constant silica eps = 2.10.
The periodic structure-file scene accepts one dispersive material.

## Gates fixed before the run

The complete registration and numerical settings are in the `baseline_run.sh` header.
No gate threshold is changed from the assignment.

| Gate | Measurement and threshold |
|---|---|
| S1_tmm | Every one of 1201 frequencies across 400--1000 nm: absolute absorption difference <= 0.01, fp32 at 2.5 nm cells |
| S1_cons | Maximum absolute (1-R-T-A) <= 1e-3 |
| S1_shutoff | Explicit `[SHUTOFF] stopped at step` result |
| S2_cons | Maximum absolute (1-R-T-A) <= 1e-3 in every 10, 5, 2.5 nm run |
| S2_mesh | All three meshes; 5 vs 2.5 nm global sampled peak shift <= 5 nm and absolute peak absorption change <= 0.02 |
| S2_shutoff | Explicit `[SHUTOFF] stopped at step` result in every mesh run |

Stage 2 cannot start unless every fp32 Stage 1 gate passes. If the fp32
Stage 1 error is <= 0.02, run fp64 once as a separate diagnostic. A red
fp32 verdict stays red. Sampling is uniform in frequency; the peak is the
global sampled absorption maximum within the requested window, without a
fit or interpolation. All mesh runs retain the same physical clearances.

The conservation check is output consistency: the solver defines A = 1-R-T.
It is not independent evidence of volume dissipation. The E-squared shutoff
level is 1e-8; this indicator does not bound the spectral error. The spectral
autostop check is deferred beyond nmax so the explicit field shutoff decides.

## Reproduce

After building with `tools/build_v1.sh`, hold the shared GPU lock and run:

```sh
flock /tmp/femtowave_gpu.lock bash examples/registered/05_solar_absorber/baseline_run.sh stage1
# Full sequence; Stage 2 runs only after Stage 1 passes:
flock /tmp/femtowave_gpu.lock bash examples/registered/05_solar_absorber/baseline_run.sh
```

Results are written under `out/`, or `$OUT` when supplied. Each case records
the solver log, exit status, unmodified spectra, metrics and judge output.
The baseline runner reports the registered gates for these settings.

## Run record

Stage 1 passed on NVIDIA GeForce RTX 3060, job EX05S1C, source commit
`8e22ec77`. At 2.5 nm cells the fp32 maximum pointwise absorption error was
0.000358267307; fp64 repeat 0.000369050563. Each number is from EX05S1C on
that GPU. The repeat does not replace the fp32 result.

Runner-printed summary:

```text
  [OK]   S1_tmm                             s1_fp32 max_abs_error=0.000358267307 tolerance=0.01
  [OK]   S1_cons                            s1_fp32 max_residual=9.71e-07 tolerance=0.001
  [OK]   S1_shutoff                         s1_fp32 explicit_SHUTOFF_stopped=True
  [OK]   S1_fp64_tmm                        s1_fp64 max_abs_error=0.000369050563 tolerance=0.01
  [OK]   S1_fp64_cons                       s1_fp64 max_residual=9.84e-07 tolerance=0.001
  [OK]   S1_fp64_shutoff                    s1_fp64 explicit_SHUTOFF_stopped=True
```

The first submission EX05S1B stopped before simulation because an archive
had CRLF shell scripts: infrastructure VOID, no numerical verdict. EX05S1C
uses the same committed source with LF preserved. Stage 2 completed as EX05S2A on NVIDIA GeForce RTX 3060, source `a86f90e5`,
with unchanged numerical settings and gates. Its `stage2` mode first rejudged
saved successful Stage 1 evidence. The solver source and build script matched
before binaries were reused. No HPC run was needed.

| Cell (nm) | Band maximum (nm) | A at band maximum | Interior peak (nm) | A at interior peak | max residual | Shutoff |
|---|---|---|---|---|---|---|
| 10 | 400.000 | 0.974844 | 878.155 | 0.589623 | 9.37e-07 | stopped |
| 5 | 400.000 | 0.973945 | 842.104 | 0.585780 | 9.498e-07 | stopped |
| 2.5 | 400.000 | 0.975771 | 831.602 | 0.578586 | 9.785e-07 | stopped |

All numbers in this table: EX05S2A, NVIDIA GeForce RTX 3060. All registered
gates passed. Runner summary:

```text
  [OK]   S1_tmm                             s1_fp32 max_abs_error=0.000358267307 tolerance=0.01
  [OK]   S1_cons                            s1_fp32 max_residual=9.71e-07 tolerance=0.001
  [OK]   S1_shutoff                         s1_fp32 explicit_SHUTOFF_stopped=True
  [OK]   S2_cons                            s2_dx10 max_residual=9.37e-07 tolerance=0.001
  [OK]   S2_shutoff                         s2_dx10 explicit_SHUTOFF_stopped=True
  [OK]   S2_cons                            s2_dx5 max_residual=9.4976e-07 tolerance=0.001
  [OK]   S2_shutoff                         s2_dx5 explicit_SHUTOFF_stopped=True
  [OK]   S2_cons                            s2_dx2.5 max_residual=9.7851e-07 tolerance=0.001
  [OK]   S2_shutoff                         s2_dx2.5 explicit_SHUTOFF_stopped=True
  [OK]   S2_mesh                            all_meshes peak_shift_nm=0 peak_change=0.001826
```

### Post-hoc method limitation: publication convergence is not established

The pre-registered method chose the global sampled maximum, which is at the
400 nm band edge. The figure reveals a distinct interior resonance.
`diagnose_peak.py` applies the same requested 5 nm / 0.02 thresholds to the
strongest strict interior local maximum as an explicitly post-hoc diagnostic;
it does not replace the registered method or its original green verdict.

```text
[FAIL] POSTHOC_resonance_mesh shift_nm=10.502359 limit_nm=5 peak_change=0.007194 limit_A=0.02
DIAGNOSTIC ONLY: original global-maximum verdict unchanged; publication convergence not established
```

The interior resonance shifts from 842.104184 nm to 831.601825 nm between 5
and 2.5 nm cells, exceeding 5 nm. Its absorption changes by 0.007194, within
0.02. These are EX05S2A measurements. The later selected-design study
uses its own registered interior-resonance method. The original
global-maximum pass remains part of the baseline record. The `tmm_error` field
in disk metrics is an unused comparison with the planar stack, not a disk
accuracy gate; the planar reference is exact only for Stage 1.

The `data/` folder holds unmodified spectra, exit status, metrics, runner
verdicts and logs with private path tokens replaced by `$RUN`. Provenance
manifests retain SHA-256 hashes of the original solver logs and data files.

AM1.5G-weighted absorption: TODO. No offline ASTM G-173 global tilted
spectrum is available in this project. The required integration is the
irradiance-weighted average of A over 400--1000 nm. No spectrum or weighted
number is fabricated.

## Step 3: registered interior-resonance study

**CV_mesh failed.** The 2.5 to 1.25 nm resonance shift was 25.362873 nm
against a 5 nm limit. Peak A changed by 0.006589, within the 0.02 limit.

| Cell (nm) | Interior resonance (nm) | Peak A | Shift per halving (nm) | Peak A change | max residual | Shutoff | Job | GPU |
|---|---|---|---|---|---|---|---|---|
| 10 | 709.220472 | 0.952174 | - | - | 9.85e-07 | True | X5C310 | NVIDIA GeForce RTX 3060 |
| 5 | 782.778589 | 0.970808 | 73.558117 | 0.018634 | 9.81e-07 | True | X5C305 | NVIDIA GeForce RTX 3060 |
| 2.5 | 823.893111 | 0.983480 | 41.114522 | 0.012672 | 9.51e-07 | True | X5C3025 | NVIDIA GeForce RTX 3060 |
| 1.25 | 849.255984 | 0.990069 | 25.362873 | 0.006589 | 9.77e-07 | True | X5C4125 | NVIDIA GeForce RTX 3060 |

[Selected design and sweep](../../05_solar_absorber/README.md).

Open-build repeat (2026-11-30, internal release walk RW80M, RTX 3060, `tools/build_v1.sh`): the selected 5 nm design
peaked at 782.778589 nm with A = 0.970808, the same as X5C305; its consistency, shutoff and resonance lines printed
`[OK]` (residual 9.81e-7 against 1e-3).

## Selected design entry points (Step 4)

`run.sh quick` runs spacer 10 nm, radius 60 nm, height 40 nm, period 300 nm
at 5 nm uniform cells. `run.sh validate` requests 1.25 nm, the finest
registered mesh. `plot.py RESULT --single --selected --out FIGURE.png`
draws its absorption with a dashed air-side TMM no-disk control using the
same 10 nm spacer. Plotting runs separately and requires Matplotlib. The
original Stage 1/2 runner is `baseline_run.sh`;
its gates, raw evidence and historical verdicts are retained.

The [Step 4 registration](STEP4_PROTOCOL.md) records the replacement run
and memory assessment before execution. See [the run record](STEP4_RUN.md)
for the completed uniform run and the `CV_mesh` failure.

## Graded-z refinement

With the selected geometry at 5 nm lateral spacing and 1.25 nm fine z
spacing, **G1 is red**. X5G5 versus the uniform 1.25 nm reference
X5C4125 shifted the sampled resonance by 14.674 nm against a 2 nm limit.
The peak A change was 0.034403 against a 0.01 limit.

With graded z fixed, **G2 is red**. Lateral halvings of 10 → 5, 5 → 2.5 and
2.5 → 1.25 nm shifted the resonance by 23.59, 8.31 and 6.36 nm, respectively,
against 5 nm per halving. See the [graded-z run record](../../../docs/notes/ex05_stage2_graded_z.md)
for the table, job IDs and judge output.

On the Yee grid, the disk's curved rim is represented as a staircase. The resulting geometry error is a known limitation of the method.
**Inference** — Staircasing contributes to the baseline, selected uniform-grid and graded-z resonance shifts. These comparisons leave its share of each measured shift unresolved.
Body-fitted finite element and discontinuous Galerkin methods represent the curved surface directly. See [limitations §13](../../../docs/limitations.md#13-plasmonic-resonance-heights-linewidths-and-channel-balance-are-sensitive-to-the-grid).

## Limits

- The tutorial records both red lateral gates. The fixed graded z axis
  captures the planar interfaces while lateral refinement changes the
  sampled disk edge and the Courant step.
- **TODO(gpu)** — G2b compares the 0.625 nm lateral case with X5G125 on the
  same graded z axis at the registered 5 nm shift limit.
