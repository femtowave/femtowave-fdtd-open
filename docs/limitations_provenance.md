# Provenance for limitations measurements

Job IDs and record names below identify the producing project archive entries. The
tables transcribe the relevant results and the calculation used to obtain them.
Historical build names identify those builds only. Recorded estimates and timing
noise are report-only. Registered bounds apply to the cases that registered them.

## 1. Default material

The archived comparison with the Johnson–Christy silver data quoted a maximum error,
a peak displacement and a linewidth ratio. The producing dataset selection, wavelength
sampling and comparison command could not be established. Those values are withdrawn
from the limitations page. The material definition is available in
[Ag_Drude_1P.json](../materials/Ag_Drude_1P.json). The
[materials guide](materials.md) documents the fitted alternatives.

## 2 and 13. Sphere resonance and refinement

Jobs 366 and 368 used historical fp32 open-space builds, a built-in Drude sphere of
radius 20 nm in vacuum, Courant 0.5, and 150 uniformly spaced wavelengths from 300 to
900 nm. Job 366 enabled `FDTD_VOLMON=vol` with chunked DFT at gridN 100, dx = 1 nm
and 150,000 steps. The recorded analysis compared FDTD with same-material Mie at the
output wavelengths, using trapezoidal integration over 370–430 nm and finding
the peak and interpolated half-maximum crossings in the same band. The volume monitor integrates
`0.5 ω ε0 Im(ε) |E|²` over the material and uses the same incident-intensity and
sphere-area normalisation as the flux result. In `366_volmon_vs_flux.txt` the
band-integrated volume/flux ratio is 0.991571. At 1 nm the extinction peak
height and width ratios were 0.6360 and 1.7824. The volume and flux integrals exceed
Mie by 12.99% and 13.95% respectively.

Job 368 disabled the volume monitor. Its commands and grid placement are in
`368_r20_dx_series` and its output is `368_r20_dx_series.txt`. See the
[grid and duration table](#14-absorber-thickness). At dx = 2, 1 and 0.5 nm, the
integrated FDTD/Mie ratios were 0.9446, 0.9754 and 0.9833 for extinction, 0.5482,
0.6918 and 0.7839 for scattering, and 1.1740, 1.1395 and 1.0987 for absorption.
The pairwise order is `log2(e_coarse/e_fine)`, where `e` is the magnitude of a
ratio's departure from unity. Applying this to the extinction FWHM excess gave
0.470 and 0.727, averaging 0.599. The archived X3 linewidth condition (average
order ≤ 0.6) passed. Its joint tail condition (average order ≥ 0.8) failed at
0.332. Neither the integrated ratios nor the observed slopes establish a general
convergence order for open space.

## 4. Auxiliary-line endpoint

The archived endpoint analysis alongside jobs 294, 294b and 294c used the periodic
20 nm vacuum auxiliary line with 24 endpoint nodes and fourth-order grading.
[The shared profile](../src/source.hpp) gives the first magnetic sample as a
fraction `(0.5/23)^4` of the peak conductivity. In the historical periodic setup
that term is zeroed. The affected field multiplier is `(1−x)/(1+x)`, where
`x = σ_H dt/(2 μ0)` and `dt = 0.99 dx/(c sqrt(3))` for this grid. The
estimate for the change from unity is of order 5.2e-7, reported as about four fp32
ulps in the original analysis. The archived fractional-integral estimate compares
one omitted sample times the cell length with the integral of a fourth-power
profile over 23 cells, giving `5 (0.5/23)^4/23 ≈ 4.9e-8`. It is a rectangular
sample contribution divided by a continuous integral. Neither calculation is a
reflection-power measurement.

## 6. CCPR and chunked DFT

**CCPR.** In `361_ccpr_vs_mie.txt`, job 361 ran with the shipped
[Ag_SCP_M3 poles](../materials/Ag_SCP_M3.json), chunked DFT, historical fp32
open-space case 1, gridN 140, dx = 1 nm, radius 40 nm, 30,000 and 60,000
steps, and 50 wavelengths uniformly spaced over 300–900 nm. It compared
each channel using `max |Q_FDTD − Q_Mie| / max(Q_Mie)`. The
[material validation record](materials.md#what-was-checked) gives the
permittivity convention and Mie reference. The 30,000/60,000-step convergence
precondition was 1% (observed 0.881% on EXT). At 60,000 steps the registered
EXT ≤ 10.3%, SCA ≤ 20.5%, and one-bin peak bounds passed. The reverse kept
the same FDTD spectrum and used Mie for built-in Drude silver. It gave
80.28% EXT and 77.38% SCA and failed the physical comparison as required.
[Registered Example 1, case c](../examples/registered/01_mie_sphere/README.md)
is a separate production run.

Job 363 (`363_resonance_shift.txt`) used the same material, geometry and band,
with 500 wavelengths and runs of 100,000 and 200,000 steps. The headline fine
metrics use the 200,000-step spectrum. Re-evaluating this spectrum on 50
samples gave 6.67% EXT, 11.86% SCA and 28.92% ABS. This sampling control uses
the same peak-normalised discrepancy. The fine comparison, the subsampling
and the ABS discrepancies are report-only. The all-real forced-branch history
is in jobs 359–359e and 364 and in the
[degenerate gate record](materials.md#the-degenerate-gate-and-why-it-is-recorded-as-inconclusive).
The registered byte-equality exercise ended with no valid verdict. The separate merged-reader verification
is recorded in `364_matjson_merged_verify.txt`.

**Open-space chunked DFT.** The [recorded profiles](validation.md#the-chunked-dft-backends-accuracy-gate)
use an absolute max over wavelength and the EXT, ABS and SCA columns. The
scatterer cases compare against the fp32 running backend at 1e-6. The vacuum
case uses an absolute null limit of 1e-5 on the output itself. Jobs 331
(`331_sgemm_gate_fixed.txt`) and 332 (`332_sgemm_long.txt`) used gridN 140,
dx = 1 nm, radius 40 nm, 50 wavelengths over 300–900 nm, and the 30,000-step
dielectric and Drude cases and 150,000-step Drude case, respectively. Job 331
measured the shifted-backend reverse at matching 30,000 steps: 6.932e-2
absolute, or 69,317 times the bound at full precision. The job 332 reverse
used different run lengths and was voided. In the 30,000-step vacuum of job
338b (`338b_vacuum_null.txt`), the shifted fp32 GEMM run gave 1.355500e-4
against 1.176912e-6 in the clean run, a factor of 115.17. Job 357c
(`357c_merge_v4.txt`) replayed the three scatterer cases and vacuum with
both GEMM precisions and recorded eight passes. Job 434 concerns the
separate periodic backend rollout.

## 8. Historical timing

All values in this section describe the historical configurations, using an RTX 3060.

| Producing record | Build pair and case | Calculation and result |
|---|---|---|
| Job 297b, `297b_u5a.txt` | Historical U5a source-header build, open-space full-layer timing, 30,000-step case | Sum of the serial incident H and E phases, 40.6848 + 34.3793 µs/step, divided by the five timed phases (4383.8 µs/step) gives 1.71%. |
| Job 357c, `357c_merge_v4.txt` | Original open-space source (digest prefix 741f480afc25) vs merged v4 (61cdc10bfd49), fp32 fields and fp32-GEMM chunked DFT, 40 nm Drude sphere, gridN 140, 471 wavelengths | Four rounds at 9000 and 27,000 steps. For each label, compute the difference of the minimum wall times divided by the step difference. The two original slopes were 2199.38 and 2179.62 µs/step, giving 0.90% same-binary spread. The v4 slope was 2133.49 µs/step, a 2.12% reduction relative to the smaller original slope. |
| Job 293, `293_longrun.txt` and `walls.csv` | Guarded v15 vs v16, periodic default geometry at 20 nm, 500 frequencies over 20–40 THz, 3000 steps, auto-stop disabled | Ten interleaved rounds, minimum wall times 38,431 and 39,963 ms. The difference divided by v16 time is 3.83%. The odd/even v16 timing control gave 0.06%. |

The separate byte-equivalence check in job 357c compared the original and v4
spectra for the four 50-wavelength gridN 140 cases in section 6 at both GEMM
precisions and one fp64-field dielectric case. It required byte identity in
all nine comparisons.

## 9. Periodic run length

Job 352 (`352_pbc_convergence.txt`, `n30000.spectra`, `n50000.spectra`)
used the historical periodic fp32 build, default cell geometry, 20 nm spacing
on each axis, a 24-cell PML, source/monitor offsets of 4/20/56 cells and
500 frequencies over 20–40 THz. The fixed-step runs disabled auto-stop. Its
pointwise metric was `|T_30000 − T_50000| / max(|T_50000|, 1e-30)`.
Recomputing the maximum and median from those 500 stored pairs gave 25.6104%
and 0.6304%. The largest error was at 32.9058 THz where the longer run's
transmission was 0.000429306. The median is report-only. The archived
adjacent-run convergence condition required both the maximum pointwise T change
and the peak-normalised R change to be below 1%; that comparison failed. The
archive does not establish the analysis window and fit used in the earlier
field-decay estimate or the producing spectrum and linewidth method for
the legacy resonance-Q estimate. Those estimates were withdrawn.

The Fourier time scale is calculated from the arguments in
[the byte-equivalence verifier](../tools/verify_pbc.sh) and the Courant
step in [the scene source](../src/scene_pbc.cu). The independent TMM
test uses [the slab verifier](../tools/verify_pbc_tmm.sh), with job 464's
release result in `464_release.txt`. The registered fine-grid bound is
2e-3 and the coarse-grid reverse must exceed 2e-3.

## 10. Legacy auto-stop calibration

Job 358 (`358_autostop_i3.txt`) exercised a prototype on the historical
periodic production geometry with 50 frequencies, a cap of 300,000 steps
and a Fourier minimum of 128,478 steps. Its indicator compared the norm
of the difference of the transmitted spectrum at n and near n/2 with
the norm of the later spectrum over the excited band. Thresholds 0.1
and 0.9 both stopped at 129,000 steps. The reverse test did not resolve
threshold sensitivity and had no valid verdict. The job did not produce
the older 1-D contrast calibration. The archive examined did not establish
the original analytic reference, geometry set and sampling for that
calibration; the historical 15× claim is withdrawn.

## 13. Metal sphere and volume monitor in job 437

Job 437 (`437_metal.txt`) used the t22b8 fp64 build for a sphere of radius 20 nm
with [five-pole silver](../materials/Ag_JC1972_5P.json), chunked DFT,
500 wavelengths from 330 to 430 nm, and `FDTD_VOLMON=vol` with
`FDTD_VOLMON_SHELL=1`. At 1 and 2 nm it used gridN 100 and 70 and
150,000 and 75,000 steps respectively. The shell metric is the interface
share of summed electric intensity at the absorption peak. At 1 nm, interface
samples account for 12% of the metal samples and 29% of the intensity.
At 2 nm their share of intensity is 44%. Peak height
and width are relative to Mie on the same sampled band, and the
two-grid peak-height order uses the departure from unity. The recorded
1 nm peak and width ratios are 0.854868 and 1.2243. Trapezoidal
wavelength integration gave a volume-to-flux absorption ratio of 0.9917726
at that resolution.

The separate volume-monitor control used 20,000 steps, a 20 nm sphere,
1 nm cells, gridN 100 and 50 wavelengths, comparing the built-in Drude
with its pole-residue copy. B0a recorded zero difference under its
registered relative bound of 1e-10; B0b detected the old Drude loss
formula when forced on the fitted silver sphere. The periodic film
subset used 500 frequencies from 330 to 1000 THz and a 20 nm film.
At dz = 1 nm and 400,000 steps its fp64 maximum R/T error against
the discrete lattice TMM was 2.444668e-6 (A1).

## 13. Archived 2-D smoothing study

The archived host prototype `s1b_cyl2d.py` and record
`s1b_drude_out.txt` compare absorption per unit cylinder length for a
20 nm-radius Drude cylinder (TE) against the analytic cylinder reference on 51
uniform wavelengths over 340–440 nm. The model uses ε_inf = 9.04603,
ω_p = 1.5779137936666154e16 rad/s and γ = 5e13 rad/s.
The metric is max absolute absorption error over the sampled band divided
by the analytic peak. At dx = 2, 1, 0.5 and 0.25 nm the staircase
sequence was 0.4621, 0.1494, 0.09204, 0.02377 and the full tensor sequence
was 0.01959, 0.005652, 0.002751, 0.0005613. The time-step stability study
was a separate one-step-map eigenvalue calculation, using growth
`|λ| > 1` as the instability diagnostic. The older combined table
included rules whose full sampling and matched stability records could
not be established. Treat the recovered absorption comparison as a
historical 2-D result.

## 13. Owner decision and dielectric sphere records

The closing paragraph of [limitations §13](limitations.md#13-plasmonic-resonance-heights-linewidths-and-channel-balance-are-sensitive-to-the-grid) records the owner decision of
2026-11-25 (PR #305). The Yee grid represents the curved metal surface as a staircase, which introduces a known geometry error. Body-fitted finite element and discontinuous Galerkin methods represent the curved surface directly. The dielectric numbers in that section are quoted from the registered
Example 1 page, [examples/registered/01_mie_sphere/README.md](../examples/registered/01_mie_sphere/README.md):
jobs MIDIR3 and MIDIR4 (silicon sphere, relative permittivity 11.6964, radius
1050 nm, 64 nm cells, 3.9 % from Mie) and registration run EX1D (case d,
refractive index 2.25, radius 1300 nm, 0.4171 % extinction and 0.4085 %
scattering).

## 14. Absorber thickness

Job 368 (`368_r20_dx_series.txt`) used the open-space Drude sphere
configuration in [sections 2 and 13](#2-and-13-sphere-resonance-and-refinement),
with the following grid and run length:

| dx (nm) | gridN | Steps | PML depth (cells / nm) | Clearance (cells / nm) |
|---:|---:|---:|---:|---:|
| 2 | 80 | 75,000 | 12 / 24 | 12 / 24 |
| 1 | 100 | 150,000 | 12 / 12 | 12 / 12 |
| 0.5 | 140 | 300,000 | 12 / 6 | 12 / 6 |

Every run represents 250.2 fs. The tail metric averages the signed
pointwise `(Qext_FDTD − Qext_Mie) / Qext_Mie` across 700–900 nm. Job
369 (`369_pml_cells_knob.txt`) used the same 0.5 nm settings with
gridN 140 and 164 for 12 and 24 PML cells, keeping the logged 12-cell
flux-box clearance. The 24-cell result passed the registered Y4 test
(tail < 6.34%). The FWHM excess is the FDTD/Mie width ratio minus one,
and its Y5 comparison was report-only. The common-depth two-point
tail order is the log base 2 of the ratio of the two errors. The archive
reported 0.994 from the displayed ratio of 1.992.

Jobs 473b and 477 are separate equivalence checks. `473b_rtx_limitations.txt`
records the L14 equivalence failure with two unsuccessful commands and
the successful mutual-exclusion check. `477_rtx_n2_l14.txt` records L14′
on a 1 nm grid using `FDTD_PML_NM=24` and `FDTD_PML_CELLS=24`, with
one spectrum identical byte for byte.

## 18. Graded z lattice

The table in section 18 comes from the host [graded lattice model](../tools/graded_lattice.py)
at the issue baseline. The model compares the frequency-domain Yee lattice with
continuous TMM. It uses the centered-Q permittivity evaluated at the Tustin
frequency on the lattice. At the film, it normalises to an incident line on
the same lattice, using the discrete monitor fluxes. For the empty-axis
calculation, a uniform incident line exposes the peak reflected power
from the two ramps. Use the following commands from the repository root.

```sh
C='--nx 8 --ny 8 --pml-thickness 24 --src-from-pml 4 --src-to-mon 20 --mon-to-obj 20 --nfreq 200'
IR='--height-um 0.04 --fmin-thz 20 --fmax-thz 40 --eps-inf 1 --wp 1.37e16 --gamma 1e14'
VIS='--height-um 0.02 --fmin-thz 330 --fmax-thz 1000 --material-json materials/Ag_JC1972_5P.json'
RAMP='--z-grading-ratio 1.189207115002721 --z-fine-pad 2'
model() {
    xy=$1 z=$2
    shift 2
    python3 -B tools/graded_lattice.py predict $C --dx-nm "$xy" --dy-nm "$xy" --dz-nm "$z" "$@"
}
model 80 80 $IR --radius-um 100 --dz-fine-nm 10 $RAMP
model 10 10 $IR --radius-um 100
model 80 80 $IR --radius-um 100
model 80 80 $IR --radius-um 0.0001 --dz-fine-nm 10 $RAMP --line uniform
for xy in 16 4; do
    model "$xy" "$xy" $VIS --radius-um 100 --dz-fine-nm 2 $RAMP
    model "$xy" 2 $VIS --radius-um 100
    model "$xy" "$xy" $VIS --radius-um 0.0001 --dz-fine-nm 2 $RAMP --line uniform
done
```

Read `err_tmm` from the film cases and `maxR` from the empty cases.
The Drude sweep includes a compact uniform fine case, with 10 nm
lateral spacing. The fitted Ag controls hold lateral spacing fixed when
switching the z axis to uniform 2 nm.

The later `438_nu.txt` records a completed GPU run. N4b compared the
graded 40 nm Drude film with a uniform fine run using scaled gaps and
identical lateral spacing (64 × 64 at 80 nm). At 200 frequencies over
20–40 THz their max R/T errors against continuous TMM were 2.362581e-4
and 2.208786e-4, with 171 and 732 z cells. Its compact fine case used
144 z cells. N3c used the 16 → 2 nm vacuum lattice, grading ratio 1.2,
a uniform incident line, and 200 frequencies from 330 to 1000 THz.
It measured peak reflected power of 3.574490e-5 against the prediction
3.5710e-5 for that ratio. The visible-band film rows above are separate
host predictions.

## Reference records

- Section 6 and Section 13 cross-references refer to the numbered limitations
  sections. Section 19 is the separate open-space grading implementation.
- B8 is the [centered-Q host check](../tests/unit/ade_dispersion_test.cc).
- The issue #81 job series is identified by the archived error-budget entry in
  sections 13 and 14 of the limitations page. The entry records the GPU model,
  build, physical settings, comparison, and results as a series. Individual
  job identifiers were unavailable in the supplied records.
- Section 14 defaults are the open-space layer, source-box and flux-box counts
  documented in the [run-control reference](reference.md).
- NU1/NU2 identifies the periodic grading implementation and its restrictions.
  See the [graded axis implementation](../src/grid_axis.hpp) and the
  [periodic scene](../src/scene_pbc.cu).
- The structure-file z alignment flag (issue #244) is the option
  `--require-z-interface-alignment` of the [periodic scene](../src/scene_pbc.cu), with the
  [graded structure axis host test](../tests/host/graded_structure_axis.py).

## Numeric inventory

The inventory covers sections 1, 2, 4, 6, 8, 9, 10, 13, 14 and 18.
Use digits for quantitative claims in these sections. Each row identifies
one title, paragraph, or table row by its opening words and lists each
standalone numeral once per occurrence. The audit also inventories run
settings, thresholds, formulas, and cross-references so they cannot be
silently changed by classifying a new numeral as context. Numeric
identifiers embedded in words or filenames and Markdown link destinations
are outside this check. Job IDs name the producing archive entries.
Where the source is a host calculation, use its reproducible record.

| Section | Passage starts with | Numbers | Job or record |
|---|---|---|---|
| 1 | Real materials are loaded | 6 | [Section 6 cross-reference](#reference-records) |
| 1 | > Consequence: | 13 | [Section 13 cross-reference](#reference-records) |
| 2 | The job 368 refinement series | 368; 20; 0.599; 13; 14 | [Job 368](#2-and-13-sphere-resonance-and-refinement) |
| 4 | The archived endpoint analysis | 20; 5.2e-7; 4; 4.9e-8 | [Job 294](#4-auxiliary-line-endpoint) |
| 6 | Complex-pole open-space dispersion. | 361; 40; 50; 6.61; 11.97; 10.3; 20.5; 80.28; 500; 363; 12.88; 25.40; 50; 6.67; 11.86; 50; 30.03; 50; 46.61; 500 | [Job 361](#6-ccpr-and-chunked-dft), [Job 363](#6-ccpr-and-chunked-dft), [Job 359](#6-ccpr-and-chunked-dft) |
| 6 | Chunked DFT. | 8; 1e-6; 1e-5; 69,317; 331; 115; 434; 15 | [Job 331](#6-ccpr-and-chunked-dft), [Job 332](#6-ccpr-and-chunked-dft), [Job 338b](#6-ccpr-and-chunked-dft), [Job 357c](#6-ccpr-and-chunked-dft), [Job 434](#6-ccpr-and-chunked-dft) |
| 6 | The merged JSON material reader | 364; 4 | [Job 364](#6-ccpr-and-chunked-dft) |
| 6 | The volume absorption monitor | 437; 21; 2; 2; 1; 0.5; 1e-6; 437 | [Job 437](#13-metal-sphere-and-volume-monitor-in-job-437), [B8 host check](#reference-records) |
| 8 | The open-space auxiliary line | 1.71; 2.12; 0.90; 9 | [Job 297b](#8-historical-timing), [Job 357c](#6-ccpr-and-chunked-dft) |
| 8 | Job 293 found | 293; 3.83; 3000 | [Job 293](#8-historical-timing) |
| 9 | verify_pbc.sh runs | 500; 20; 40; 500; 40; 20; 499; 0.0401; 20; 1; 654,000 | [Section 9 acceptance calculation](#9-periodic-run-length) |
| 9 | The acceptance criterion | 352; 25.61; 30,000; 50,000; 0.63; 4.3e-4 | [Job 352](#9-periodic-run-length) |
| 9 | Where the periodic spectra are checked | 2.4; 500; 40,000; 2e-3; 20; 9.5e-4; 80; 1.5e-2; 464 | [Job 464](#9-periodic-run-length) |
| 10 | The legacy prototype | 2; 358; 0.1; 0.9 | [Job 358](#10-legacy-auto-stop-calibration) |
| 13 | Job 366 used | 366; 20; 1; 370; 430; 150 | [Job 366](#2-and-13-sphere-resonance-and-refinement) |
| 13 | Extinction, integrated | 0.9754 | [Job 366](#2-and-13-sphere-resonance-and-refinement), [Job 368](#2-and-13-sphere-resonance-and-refinement) |
| 13 | Extinction, peak height | 0.6360 | [Job 366](#2-and-13-sphere-resonance-and-refinement) |
| 13 | Extinction, full width | 1.7824 | [Job 366](#2-and-13-sphere-resonance-and-refinement) |
| 13 | Scattering, integrated | 0.6918 | [Job 366](#2-and-13-sphere-resonance-and-refinement), [Job 368](#2-and-13-sphere-resonance-and-refinement) |
| 13 | Flux-derived absorption, integrated | 1.1395 | [Job 366](#2-and-13-sphere-resonance-and-refinement), [Job 368](#2-and-13-sphere-resonance-and-refinement) |
| 13 | The independent volume integral | 0.9916; 368 | [Job 366](#2-and-13-sphere-resonance-and-refinement), [Job 368](#2-and-13-sphere-resonance-and-refinement) |
| 13 | Job 437 found that interface samples on a sphere of radius 20 nm | 437; 20; 1; 12; 29; 2; 44; 1; 0.855; 1.224; 0.9; 14 | [Job 437](#13-metal-sphere-and-volume-monitor-in-job-437) |
| 13 | For quantitative peak heights | 2 | [S1b](#13-archived-2-d-smoothing-study) |
| 13 | Error budget, measured | 81; 3070; 40; 50; 300; 900; 250; 1; 4.98; 10.96; 3.79; 700; 900; 1.81; 0.973; 1.045; 1; 1; 0.01; 0.9; 24; 4e-5; 0.9; 8.8; 3e-4; 99; 1.16; 0.66; 0.99; 2; 1; 0.76; 0.76; 0.85; 1; 0.5 | [Issue #81 job series](#reference-records) |
| 13 | The staircase error depends | 1; 4; 1; 4; 1; 4; 1; 10.06; 0.948; 4.98; 0.973; 1 | [Issue #81 job series](#reference-records) |
| 13 | FDTD_PASSIVE_HARMONIC=1 | 1; 0.973; 0.990; 1; 0.971; 0.995; 0.5; 1.045; 0.966; 75; 1; 39; 0.5; 131; 68 | [Issue #81 job series](#reference-records) |
| 13 | Richardson extrapolation | 1; 0.5; 81; 0.5; 1.1; 4.6; 0.5; 2.9 | [Issue #81 job series](#reference-records) |
| 13 | Project decision | 2026; 11; 25; 11.6964; 1050; 64; 3.9; 1; 2.25; 1300; 0.4171; 0.4085 | [EX1D](#13-owner-decision-and-dielectric-sphere-records), [MIDIR3](#13-owner-decision-and-dielectric-sphere-records) |
| 14 | The absorbing boundary is | 12 | [Section 14 defaults](#reference-records) |
| 14 | The absorbing layer is | 12; 15; 18; 12; 12; 15; 18 | [Section 14 defaults](#reference-records) |
| 14 | Refining dx at a fixed cell count | 20; 368; 2; 1; 0.5; +11.63; +5.30; +7.34; 700; 900 | [Job 368](#2-and-13-sphere-resonance-and-refinement) |
| 14 | Job 369 held | 369; 0.5 | [Job 369](#14-absorber-thickness) |
| 14 | 12 cells (6 nm) | 12; 6; +7.34; +0.4726 | [Job 369](#14-absorber-thickness) |
| 14 | 24 cells (12 nm) | 24; 12; +2.66; +0.4731 | [Job 369](#14-absorber-thickness) |
| 14 | At a common 12 nm PML depth | 12; 368; 369; 0.994 | [Job 368](#2-and-13-sphere-resonance-and-refinement), [Job 369](#14-absorber-thickness) |
| 14 | FDTD_PML_NM sets | 24; 24; 1; 477; 1; 12 | [Job 473b](#14-absorber-thickness), [Job 477](#14-absorber-thickness), [Section 14 defaults](#reference-records) |
| 14 | Measured on the dielectric sphere | 81; 2.25; 40; 50; 1; 12; 24; 4.5; 9.4; 300; 900; 41; 1.20e-3; 7.06e-4; 700; 900; 68; 2.78e-3; 8.84e-4; 0.5; 6; 1; 5.8e-4; 2.2e-4 | [Issue #81 job series](#reference-records) |
| 18 | What exists (steps NU1/NU2). | 5; 1; 1; 1 | [NU1/NU2 implementation](#reference-records) |
| 18 | Kept uniform on purpose | 0.5; 1 | [NU1/NU2 implementation](#reference-records) |
| 18 | 40 nm Drude, | 40; 20; 40; 80; 10; 2.30e-4; 2.19e-4; 6.59e-8 | [Section 18 host predictions](#18-graded-z-lattice) |
| 18 | 20 nm fitted Ag, 330–1000 THz 16 | 20; 330; 1000; 16; 2; 5.30e-3; 9.27e-4; 3.24e-5 | [Section 18 host predictions](#18-graded-z-lattice) |
| 18 | 20 nm fitted Ag, 330–1000 THz 4 | 20; 330; 1000; 4; 2; 7.99e-4; 6.63e-4; 2.41e-7 | [Section 18 host predictions](#18-graded-z-lattice) |
| 18 | The uniform 80 nm Drude control | 80; 9.97e-3; 438 | [Section 18 host predictions](#18-graded-z-lattice), [Job 438](#18-graded-z-lattice) |
| 18 | Cost. The smallest cell | 438; 171; 144; 732 | [Job 438](#18-graded-z-lattice) |
| 18 | Refused with a message: | 1.2 | [NU1/NU2 implementation](#reference-records) |
| 18 | Structure files. | 1 | [Issue #244 alignment flag](#reference-records) |
| 18 | Open space has its own graded grid | 19 | [Section 19 cross-reference](#reference-records) |
