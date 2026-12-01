# Example 5. Solar absorber

The graded Stage 2 sweep (10, 5, 2.5 and 1.25 nm) was repeated with the named-layer input under the
interface-anchoring default (internal validation runs 45932250966, 45940769366, 45946403617 and 45957807455).
Every compared output (spectra, complex monitors and z axis) was byte-identical to the unchanged reference build in the same job, so the results below stand unchanged.
G1 (5 nm, run 45940769366) is red again. G2 is red again: the unchanged Stage 2 judge, applied to the four runs'
logged peaks and their common z-axis hash, gives halving shifts of 23.594, 8.314 and 6.360 nm (limit 5 nm).

## What you will build

Compute the absorptance spectrum of a periodic gold disk above a silica
spacer and a gold mirror under normal-incidence illumination.

![Absorptance of the disk array and its planar control](chosen_absorption.png)

## Choose the scene

Use `--scene pbc` for the 300 nm square cell, which repeats in x and y.
The periodic scene returns reflected and transmitted power fractions per cell.

## Draw the geometry

The [structure file](structure.json) passed through `--structure` uses the
`femtowave_structure` format and `units: nm`. The origin is the lateral cell
centre at the spacer–mirror interface. The `objects` array puts a gold cylinder
of radius 60 nm and height 40 nm at z = −50 to −10 nm, a silica box at
−10 to 0 nm, and a finite gold mirror at 0 to 150 nm. The `materials` map
assigns silica a relative permittivity of 2.10 and uses the supplied
four-pole fit for gold. The runner sets `--height-um 0.3` and computes
`--nx` and `--ny` from the selected uniform spacing and 300 nm period.

## Set the boundaries

The x/y sides are periodic and both z ends have 240 nm of CPML. No symmetry
planes are used. The runner converts the physical lengths to cell counts
for `--pml-thickness`, `--src-from-pml`, `--src-to-mon` and `--mon-to-obj`.
The source is 40 nm from the incident-side CPML, the reflection monitor
is 100 nm beyond the source, and each monitor is 200 nm from the object region.

## Set the source

The built-in plane wave propagates along +z with E along x. It reaches the
disk first, then the spacer and mirror. The runner sets the pulse band with
`--fmin-thz 299.792458 --fmax-thz 749.481145`.

## Set the frequencies

The 400–1000 nm spectrum uses `--nfreq 1201` uniformly spaced frequencies.
More output samples trace a peak more finely. Resolving the peak also
requires a sufficiently long field record.

## Set the monitors

The reflection and transmission planes measure power fractions R and T.
The finite mirror can transmit power, so absorptance is A = 1 − R − T.
The residual |1 − R − T − A| checks the reported output for consistency.

## Run

Build with `tools/build_v1.sh`, check that the GPU is idle and hold the
shared lock while running the 5 nm uniform case:

```sh
flock /tmp/femtowave_gpu.lock bash examples/05_solar_absorber/run.sh quick
```

The runner prints the per-case consistency, field shutoff and resonance
verdicts and saves the solver log to `out/ex05/quick/log.txt`. Set `FW` and
`OUT` to choose the executable and result directory. It stops at an E²
shutoff level of 1e-8 or at `--nmax 100000`. Spectral autostop is deferred
beyond the step cap. Use `validate` for the 1.25 nm uniform case.

## Read the results

The first four columns of `spectra.dat` are frequency in THz, R, T and A.
Plot a saved quick run alongside the transfer-matrix planar control for
the same spacer and finite mirror:

```sh
python3 examples/05_solar_absorber/plot.py out/ex05/quick --single --selected --out quick.png
```

The spectrum above shows the finest completed uniform run and the
no-disk control. The [5 nm sweep](sweep.png) maps the 16 sampled geometries.
The provisional selection is the largest interior peak A among the points
whose resonance lies in 600–900 nm. The resonance is the strongest sampled
local maximum in 500–1000 nm, excluding the endpoints. The
[sweep table](../registered/05_solar_absorber/sweep_dx5.csv) records missing
interior peaks and the [registered finding](../registered/05_solar_absorber/STEP3_NO_PEAK_FINDING.md)
records why the stricter selection gate is VOID.

## Make it yours

The runner generates its input each time. To vary a case, copy its generated
`structure.json`, apply one of the edits below, and use the copy with
`--structure` in the solver invocation from `step3_point.sh`. Keep material
file references valid relative to the copied file.

- Set the disk `radius` to 75 nm to sample a larger disk.
- Set the spacer z size to 15 nm and its z centre to −7.5 nm, then set the
  disk z centre to −35 nm to keep contact. Use a 15 nm spacer in the planar control.
- Set both boxes' x/y sizes to 400 nm and use `--nx 80 --ny 80` at 5 nm
  lateral spacing to increase the period.

## Verified

The 2.5 nm planar control differed from the transfer-matrix reference by at
most 0.000358267307 in absorptance (EX05S1C, limit 0.01). The selected 5 nm
sweep point peaked at 782.778589 nm with A = 0.970808 (X5S301).
In the uniform refinement, `CV_mesh` failed with a 25.362873 nm shift
against 5 nm and a peak A change of 0.006589 against 0.02. See the
[registered record](../registered/05_solar_absorber/README.md) for all cases
and the [baseline page](baseline.md) for the original design.

On the Yee grid, the disk's curved rim is represented as a staircase. The resulting geometry error is a known limitation of the method.
**Inference** — Staircasing contributes to the uniform and graded-z resonance shifts. These sweeps leave its share of the measured shifts unresolved.
Body-fitted finite element and discontinuous Galerkin methods represent the curved surface directly. See [limitations §13](../../docs/limitations.md#13-plasmonic-resonance-heights-linewidths-and-channel-balance-are-sensitive-to-the-grid).

## Limits

- **G1 and G2 are red.** X5G5 versus X5C4125 shifted by 14.674 nm (2 nm limit)
  and changed peak A by 0.034403 (0.01 limit). With graded z fixed, the 10 → 5,
  5 → 2.5 and 2.5 → 1.25 nm lateral halvings shifted the peak by 23.59, 8.31
  and 6.36 nm (5 nm limit per halving). See the [graded-z measurements](../../docs/notes/ex05_stage2_graded_z.md).
- **TODO(gpu)** — G2b at 0.625 nm lateral spacing on the fixed graded-z axis.
- The recorded runs in `examples/registered/05_solar_absorber/data/` were made with the development build, whose
  logs show time blocking switched on. A repeat with the open v0 build on an RTX 3060 (internal release walk RW80M)
  peaked at 782.778589 nm with A = 0.970808, the same as the recorded run, and passed its consistency, shutoff and
  resonance checks.
- Solar-weighted absorptance over 400–1000 nm requires a cited AM1.5G
  irradiance table. The reported values are sampled spectral peaks.
