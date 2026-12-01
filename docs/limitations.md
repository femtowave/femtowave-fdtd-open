# Limitations

This file is deliberately blunt. Everything here is either measured or explicitly marked
as unverified. If something you need is not listed as verified, assume it is not.

---

## 1. The built-in default material is a single-pole Drude; use a fitted pole-residue file for real metals

The built-in default (no material file) is a **single-pole Drude** silver used for tests.
The [historical default-material comparison](limitations_provenance.md#1-default-material)
has incomplete provenance. For comparisons with measured spectra, use a fitted material
whose wavelength band and fit errors are documented.

Real materials are loaded as **multi-pole pole-residue JSON files** (real and complex poles), which both scenes run:
see `docs/materials.md` for the shipped fits and their errors against the tabulated data (recommended:
`Ag_JC1972_4P.json`, `Au_JC1972_4P.json`). The dispersive update reproduces the ε(ω) it is given (the Tustin map,
section 6 and `tests/unit/ade_dispersion_test.cc`).

> **Consequence:** a comparison with measured spectra is only as good as the fit of the material file to the data
> (`docs/materials.md`), plus the discretisation errors listed below (section 13: the staircased metal surface
> dominates at a plasmonic resonance).

---

## 2. Extinction and the scattering/absorption split can converge at different rates

The [job 368 refinement series](limitations_provenance.md#2-and-13-sphere-resonance-and-refinement)
for a 20 nm Drude silver sphere tracks the integrated extinction, scattering and
absorption separately against Mie. Integrated extinction stayed closer to Mie than
either part of the split. The same sweep gave an observed order of 0.599 for extinction
linewidth excess and changed the physical PML depth and flux-box clearance as it refined
the grid. These are case-specific results. Section 13 documents which resonance metrics
were compared and section 14 documents the PML control.

---

## 3. The 1-D auxiliary incident line's absorbing terminations (now exercised by a test hook)

Both scenes drive the incident field from a 1-D auxiliary line terminated by graded absorbers at each end.

* The **hard source** (`Hzinc[...] = pulse`, overwritten every step) **isolates everything on its far side**: the
  absorber behind the source cannot influence any result.
* In the periodic scene's 500-step acceptance case the pulse **never reaches either end** (it needs ~528 steps).

So the acceptance cases alone would not catch a defect in the far absorber. `FDTD_LINE1D_BUG=1` (test hook, both
scenes, never set in production) switches the absorbers' conductivity off; a case where the pulse does reach the far
end must then change (job 473b, RTX 3060, registered before the run):

| case | normal run | with the hook |
|---|---|---|
| open space, dielectric r 40 nm, gridN 140, 30 000 steps | max abs(EXT - Mie) / max Mie = 2.2e-4 | differs from the normal run by 2.5e3 of max Qext |
| periodic DEF case, 4 000 steps, auto-stop off | — | differs by 30 x max abs(value) in the spectra |

A change to the line's absorbers is therefore caught by a long case; the 500-step periodic case still does not see
them, and that is expected.

## 4. The two scenes disagree about one PML coefficient, on purpose

The half-cell-staggered conductivity at the first magnetic node of the auxiliary line's
absorber is sampled normally in the open-space scene, and forced to zero in the periodic
scene. The periodic scene's behaviour is a historical artifact of how the loop was
written, not a physical choice; it is preserved to keep outputs bit-identical and is
exposed as an explicit flag (`Line1DPml::pbc_endpoint_zeroing`) rather than hidden.

The [archived endpoint analysis](limitations_provenance.md#4-auxiliary-line-endpoint)
for the 20 nm periodic grid estimates a coefficient change of about 5.2e-7 (roughly 4
fp32 ulps in the historical record) and a fractional change of about 4.9e-8 in the
profile integral. The latter uses a continuous-profile approximation. Both estimates
describe the old configuration and are report-only. Changing the endpoint behavior
would change the periodic recurrence.

---

## 5. The probe time series is reproducible (fixed since v1.1, confirmed in job 473b)

`probe_timeseries.csv` (open space) used to contain global reductions with an unfixed summation order, so the same
binary wrote three different files in three runs. The reduction has a fixed order since v1.1; job 473b ran the same
binary three times (gridN 140, 2000 steps) and the three files have one checksum. With **several GPU slabs** the sum
is assembled from per-slab partials, so its last bits depend on the decomposition: job MG7c (Tesla V100, main 69c1c25,
2026-11-22, Example 1 case a on 1 and 2 GPUs) found `sumE2` differing by at most 6.6e-16 relative in 13 of 14 rows,
with the `Ex_probe` column and every other output file byte-identical. The acceptance tools therefore keep excluding
this file from the multi-GPU bit-identity checks; for one GPU the exclusion remains a convention only.

---

## 6. Paths that were never executed, and where they stand now

* **Complex-pole open-space dispersion.** [Job 361](limitations_provenance.md#6-ccpr-and-chunked-dft)
  used the shipped Ag_SCP_M3 pole set on a 40 nm sphere. On the registered 50-point grid
  the extinction and scattering discrepancies relative to the corresponding Mie peaks were
  6.61% and 11.97%, within the fixed 10.3% and 20.5% bounds. The extinction peak matched
  the sampled Mie peak bin. Comparing the same spectrum with the built-in Drude Mie
  reference failed as required (80.28% in extinction).
  The [500-point study, job 363](limitations_provenance.md#6-ccpr-and-chunked-dft)
  reported 12.88% and 25.40%. Subsampling the fine result to 50 points gave 6.67% and
  11.86%. The 50-point bounds apply to the registered case alone. Absorption
  (30.03% at 50 points and 46.61% at 500 points) is report-only and derived as
  EXT minus SCA. The [all-real forced-branch check](limitations_provenance.md#6-ccpr-and-chunked-dft)
  remains **no valid verdict**. Its observed byte equality required disabled FMA
  contraction.

* **Chunked DFT.** The historical [open-space comparison and reverse runs](limitations_provenance.md#6-ccpr-and-chunked-dft)
  produced 8 passes across both GEMM precisions. The registered scatterer bound was
  an absolute 1e-6 against running DFT. The vacuum used an absolute null bound of 1e-5.
  The recorded reverse factors were 69,317× (job 331, versus the scatterer bound) and
  115× (job 338b, versus its clean vacuum control). Chunked DFT is the periodic scene's
  production default since job 434 (section 15). Select the periodic backend with
  `FDTD_PBC_DFT=running` or `FDTD_PBC_DFT=chunked`. Accuracy gates apply to their own
  registered profiles.

* The merged JSON material reader was [re-verified in job 364](limitations_provenance.md#6-ccpr-and-chunked-dft).
  The build emitted no `extra tokens` warning, all 4 golden cases without a material
  file remained byte-identical, and the merged reader reproduced the earlier gated run
  byte for byte.

A path that no test case walks is not protected by any gate, bit-identical or otherwise.
And a gate no reverse test has made fail is not known to protect anything.

The volume absorption monitor (`FDTD_VOLMON=vol`) used to compute the imaginary permittivity
from a hard-wired single-pole Drude formula, which is meaningless for a pole-residue material;
it was fenced off with a fatal error. It now takes eps'' from the loaded pole set
(`src/dispersion_loss.hpp`, item B8), checked on the host against the independent JSON formula
and, for a Drude pair, against the old formula (`tests/unit/ade_dispersion_test.cc`). Job 437 used
the continuous loss eps''(w). The later discrete-loss default is documented in section 21.
The dispersive update uses the Tustin map eps(w^),
w^ = (2/dt) tan(w dt/2), which at the production step (1 nm, Courant 0.5) changes eps'' of
the five-pole silver fit near its resonance by less than 1e-6 relative ([centered-Q
host check](../tests/unit/ade_dispersion_test.cc)). The
[job 437 GPU checks](limitations_provenance.md#13-metal-sphere-and-volume-monitor-in-job-437)
record exact observed agreement with the built-in Drude for the pole-residue Drude copy
and a detected change with `FDTD_VOLMON_BUG_EPS2`. These checks use the historical build
and configurations listed in the evidence.

---

## 7. Scope

* **One node.** The grid can be cut into slabs along one axis and run on the GPUs of one node (`FDTD_PBC_DEVICES`,
  `FDTD_OPEN_DEVICES`; docs/reference.md section 10, technical notes *Domain decomposition*), bit-identical to the one-GPU run;
  no MPI, no multi-node, and no decomposition for `pbc-oblique`, the periodic `--layout substrate`, the open-space
  discrete plane wave, `FDTD_SYM_X` or `FDTD_RERUN_AT` on several devices.
* Developed and measured on one device (RTX 3060, Ubuntu under WSL2). Numbers quoted
  anywhere in this repository are from that device unless stated otherwise.
* `nvidia-smi` profiling (`ncu`) is unavailable under WSL, so kernel-level attribution in
  this repository comes from microbenchmarks and ablation, not from a profiler.
* No Python bindings yet.

---

## 8. Historical timing measurements

The open-space auxiliary line moved from a single thread to one thread per element.
The dependent Exinc[1] update and pulse injection/step counter remain single-threaded.
[Job 297b](limitations_provenance.md#8-historical-timing) attributed 1.71% of the timed
step to the old serial line. [Job 357c](limitations_provenance.md#8-historical-timing)
recorded a 2.12% reduction in the step-time slope for the combined streaming, parallel
line, fused gather and asynchronous copy changes. Its same-binary control measured
0.90% timing noise. The merge's equivalence check required byte identity in 9 cases.

[Job 293](limitations_provenance.md#8-historical-timing) found that the guarded v15 build
used 3.83% less end-to-end wall time than the v16 build, with v16 as the denominator.
The benchmark used the periodic case with a fixed 3000-step run. These timings are
historical report-only values for the recorded configurations.

---

## 9. The periodic acceptance case asks for a resolution it never pays for

`verify_pbc.sh` runs its case with `--nfreq 500` over 20–40 THz and `--nmax 500`. Those two
numbers serve different purposes. The output spacing is (40 − 20) THz / 499, or about
0.0401 THz. With the [periodic Courant step](../src/scene_pbc.cu) used at 20 nm in the
[acceptance case](../tools/verify_pbc.sh), the Fourier scale 1 / (df × dt) is about
654,000 steps. Using twice that duration is a sampling estimate for finer features.

The acceptance criterion is **byte identity**. The
[longer historical periodic study, job 352](limitations_provenance.md#9-periodic-run-length),
reported a 25.61% maximum pointwise transmission change between 30,000 and 50,000
steps. Reanalysis of the archived spectra gave a median change of 0.63%. The largest
relative change occurred where transmission was about 4.3e-4. The separate accuracy gate below uses the slab reference.

**Where the periodic spectra *are* checked for accuracy:** `tools/verify_pbc_tmm.sh` runs a 2.4 µm Drude slab with the
same 500 frequencies for **40,000 steps** (auto-stop off) and compares R and T with an independent Airy/TMM solution
(`tools/analytic_tmm.py`): max |ΔR|, |ΔT| ≤ 2e-3 for the fp32 and the fp64 build at dx = 20 nm (measured 9.5e-4),
and the same comparison at dx = 80 nm must fail (1.5e-2), so the gate has teeth. It is part of the release
validation (`run_acceptance.sh pbc-tmm`, job 464). So: `verify_pbc.sh` guards bit identity, `verify_pbc_tmm.sh`
guards accuracy; a converged spectrum is the second one's job, not the first one's.

---

## 10. Auto-stop depends on the structure and the stopping rule

The legacy prototype compared transmitted spectra at step n and around n/2 over the
excited band. [Job 358](limitations_provenance.md#10-legacy-auto-stop-calibration)
tested thresholds of 0.1 and 0.9 on a historical periodic build. Both stopped at the
first check allowed by the Fourier minimum. The earlier analytic calibration and its
reported index-contrast range have incomplete provenance. Consult the [run-control
reference](reference.md) for the shipped rules. Slowly decaying resonances can require
longer records. Check the spectrum at multiple run lengths when peak or linewidth
accuracy matters.

---

## 11. Oblique incidence: what exists, and where its limits are

This section used to say that oblique incidence was not in this tree. That is no longer true, and the old text is
replaced rather than kept, because it would now mislead.

* **Open space**: discrete-plane-wave TF/SF injection (`FDTD_INCIDENT_DIR=mx,my,mz`, integer direction vectors,
  `FDTD_INCIDENT_POL`). The incident field is an exact solution of the discrete update equations, which removes the
  continuous-versus-discrete phase-velocity defect of the older branch. Verified in jobs 379b and 384c (scattering
  against normal incidence ≤ 1.3e-4, energy residual ≤ 3.2e-3, far field ≤ 1.5e-4, each with a reverse test).
  Limits: only rational directions (integer vectors); not combinable with the symmetry planes.
* **Periodic structures**: `--scene pbc-oblique` ([`pbc_oblique.md`](pbc_oblique.md)). A separate complex-field
  solver with a fixed in-plane wavevector, so the vacuum angle changes across the band. Real dielectrics only: no
  metals, no loss, no material JSON. Cell units. It is not the same code as `--scene pbc` and does not share its
  input format, monitors or auto-stop.

---

## 12. Absorption of a low-loss dielectric is a small residual (the old "1.1e-3 floor" was the edge weight)

`ABS` is computed as the residual of a six-face flux-box sum whose terms nearly cancel. This section used to
record a floor of about 1.1e-3 in `Qabs` units, "independent of the DFT backend and of fp32 versus fp64, a
conditioning property". It was not: it was the legacy flux-box edge weight (section 20), deterministic and
therefore backend- and precision-independent. With the default edge weight 1/2 the lossless sphere gives
|ABS| <= 1.9e-6 (job 440, r = 40 nm, dx = 2 nm, three box positions, fp32).

What remains is the arithmetic: in fp32 the vacuum null (no scatterer, every output a residual) is about 2e-5 in
`Qext` units, in fp64 5e-12 (job 440b). A criterion on `ABS` of a weakly absorbing material below about 1e-5
needs the fp64 build.

---

## 13. Plasmonic resonance heights, linewidths and channel balance are sensitive to the grid

[Job 366](limitations_provenance.md#2-and-13-sphere-resonance-and-refinement) used a
20 nm built-in Drude silver sphere in vacuum at dx = 1 nm. The 370–430 nm band was
analysed on the historical 150-wavelength grid and compared with same-material Mie.

| Quantity | FDTD / Mie |
|---|---|
| Extinction, integrated | 0.9754 |
| Extinction, peak height | 0.6360 |
| Extinction, full width at half maximum | 1.7824 |
| Scattering, integrated | 0.6918 |
| Flux-derived absorption, integrated | 1.1395 |

The independent volume integral gave 0.9916 times the flux-derived absorption
integral. Both absorption estimates exceeded Mie. This establishes agreement between
the two absorption observables for this case, alongside a discrepancy with the
analytic solution. Job 368 repeated the refinement without the volume monitor.
Its linewidth excess, scattering deficit and absorption excess decreased with
refinement. The table and observed orders describe the historical builds.

[Job 437](limitations_provenance.md#13-metal-sphere-and-volume-monitor-in-job-437)
found that interface samples on a sphere of radius 20 nm (five-pole silver fit, fp64, dx = 1 nm)
made up 12% of the metal samples and carried 29% of the summed |E|² at the absorption
peak. The corresponding share at 2 nm was 44%. At 1 nm the extinction peak height was
0.855 of Mie and the linewidth was 1.224 times Mie. The peak-height error gave a
two-grid order of about 0.9. This concentration at the interface supports the
staircasing explanation, with the PML sensitivity documented separately in section 14.

For quantitative peak heights or linewidths, use a grid series and check the run
length. The [historical 2-D smoothing study](limitations_provenance.md#13-archived-2-d-smoothing-study)
compared frequency-domain accuracy and one-step stability for a Drude cylinder.
Those experiments concern the prototype boundary rules and their tested cases.

**Error budget, measured (issue #81, RTX 3070, `main` 9be0772, built-in Drude sphere r = 40 nm, 50 wavelengths
300-900 nm, 250 fs).** At dx = 1 nm the error against Mie is max|dEXT|/max Qext = 4.98 %, max|dSCA|/max Qsca =
10.96 %, mean relative EXT error 3.79 %, 700-900 nm tail 1.81 %, peak height 0.973, FWHM 1.045x. The share of
each other source, |M(variant) - M(1 nm)| / M(1 nm): doubling the run length 0.01 % (max EXT) to 0.9 % (tail);
doubling the absorbing layer (24 cells, interior unchanged) 4e-5 (max EXT, max SCA), 0.9 % (mean), 8.8 % (tail);
fp64 instead of fp32 below 3e-4. So on this sphere more than 99 % of the max-metric error is the spatial
discretisation, and the measured orders are 1.16 / 0.66 / 0.99 (max EXT / max SCA / mean EXT) from 2 to 1 nm and
0.76 / 0.76 / 0.85 from 1 to 0.5 nm. Two more measurements belong next to that:

* **The staircase error depends on where the sphere sits on the grid.** The same sphere with its centre moved by a
  quarter cell on each axis ((1/4, 1/4, 1/4) nm at dx = 1 nm, structure file) has max|dEXT|/max Qext = **10.06 %**
  and a peak height of 0.948 against 4.98 % and 0.973 at the grid node; a node-centred control with the same
  `radius_nm` reproduces the node numbers to four digits. The built-in spheres and the examples sit at the node,
  which is the **best** case; a sphere placed off the node in a structure file should be expected to carry about
  twice the error at 1 nm. (Averaging mirror-image offsets does not help: they staircase identically.)

* **`FDTD_PASSIVE_HARMONIC=1` is not "more accurate" on this sphere.** It moves the peak height towards Mie (0.973
  to 0.990 at 1 nm, 0.971 to 0.995 at 0.5 nm) and the FWHM ratio (1.045 to 0.966), but its mean relative EXT error
  off resonance is **75 %** (1 nm) and 39 % (0.5 nm), the tail 131 % and 68 %. Judge it on the whole spectrum.

* Richardson extrapolation from the 1 and 0.5 nm runs does not help either (registered rule in #81): the local
  order scatters between 0.5 and 1.1 across the band, and the extrapolated max EXT error (4.6 %) is worse than
  the 0.5 nm run's (2.9 %).

---

**Project decision (2026-11-25): a known limitation, not an open defect.** The staircase error at a curved metal
surface is accepted as a known limitation of the Yee grid; the measurements in this section are its record. No further
work in this solver aims to close it (no metal subpixel scheme, no resolution study aimed at a percent-level gate on
plasmonic peaks). Quantitative peak heights, linewidths or the scattering/absorption split of curved metal particles
belong to a method with a body-fitted mesh (finite elements or discontinuous Galerkin), which represents the curved
surface without a staircase; how close such a method comes is to be measured there, not assumed here. This solver's
role for metals is the off-resonance response, integrated extinction and planar periodic stacks. The staircase also
limits high-index dielectric spheres: a silicon sphere (relative permittivity 11.6964, r 1050 nm) on 64 nm cells was
3.9 % from Mie (jobs MIDIR3/MIDIR4), while Example 1 case d (refractive index 2.25, r 1300 nm) stays within
0.4171 % (extinction) and 0.4085 % (scattering), registration run EX1D; both records are in
`examples/registered/01_mie_sphere/README.md`.

## 14. The absorbing boundary is 12 cells, and that is a count, not a distance

The absorbing layer is **12 cells** on all six faces, and the TF/SF box (15) and flux box
offset (18) are counts too. Nothing scales them with `dx`. All three are now settable
together with `FDTD_PML_CELLS` (default 12, which reproduces the built-in 12/15/18 bit for
bit); the *default* is still a count, which is what the rest of this section is about.

Refining dx at a fixed cell count makes the layer physically thinner. In the historical
[20 nm Drude sphere sweep, job 368](limitations_provenance.md#14-absorber-thickness),
halving dx from 2 to 1 to 0.5 nm gave signed mean extinction tail errors of +11.63%,
+5.30% and +7.34% over 700–900 nm. Both PML thickness and flux-box clearance were
fixed in cells, so both changed in nanometres. Increasing gridN alone leaves the PML
thickness unchanged.

[Job 369](limitations_provenance.md#14-absorber-thickness) held dx at 0.5 nm and
increased gridN to keep the flux-box clearance fixed while doubling the layer depth.

| PML | Signed mean extinction tail error | EXT linewidth excess |
|---|---:|---:|
| 12 cells (6 nm) | +7.34% | +0.4726 |
| 24 cells (12 nm) | +2.66% | +0.4731 |

At a common 12 nm PML depth, the job 368 and 369 tail errors give a two-point
log2 ratio of 0.994. Other physical distances in that cross-job comparison still
differ. To isolate spatial convergence, keep the physical PML thickness and monitor
layout under control.

FDTD_PML_NM sets the layer depth in nanometres, rounded up to a whole number of coarse
cells. Setting it together with FDTD_PML_CELLS is refused (job 473b). The equivalence
criterion is byte identity. The 24 nm versus 24-cell case at dx = 1 nm was red in
job 473b because both commands failed. The registered rerun of that comparison in
[job 477](limitations_provenance.md#14-absorber-thickness) produced 1 byte-identical
spectrum. The default remains 12 cells. The run prints a note when the layer is
shallower than one tenth of the longest monitored wavelength.

**Measured on the dielectric sphere (issue #81, eps 2.25, r = 40 nm, 50 fs, 1 nm cells, 12 vs 24 cells of PML with the
interior unchanged):** the max metrics move by 4.5 % (EXT) and 9.4 % (SCA) of their value, but the mean relative EXT
error over 300-900 nm moves by **41 %** (1.20e-3 to 7.06e-4) and the 700-900 nm tail by **68 %** (2.78e-3 to 8.84e-4).
At that accuracy level the absorbing layer, not the staircase, is the largest source of the off-resonance error, and
it is why the 0.5 nm run of that series (6 nm of PML) is *worse* than the 1 nm run (5.8e-4 vs 2.2e-4 max EXT). A
convergence series of a low-error case must hold the layer in nanometres (`FDTD_PML_NM`), not in cells.

## 15. The periodic scene in fp32 and in fp64: 1.3e-4 in T with the running DFT, 2.4e-5 with the chunked DFT (jobs 406, 407, 434)

On the 2.4 µm Drude slab (dx = 20 nm, 40000 steps, 500 frequencies) `bin/femtowave` and `bin/femtowave_fp64`
agreed to max|ΔR| = 4.6e-5 but max|ΔT| = **1.3e-4** with the running R/T DFT. The line registered for that
comparison was 1e-4; it is recorded as failed in jobs 406 and 407 and has not been moved. The difference sat at
the transmission peaks near 36–37 THz (T ≈ 0.98); the median over all frequencies was 9e-6.

Cause (measured in job 434): the fp32 running DFT, not the fp32 fields. It kept the phase as a product
phase *= exp(-i w dt) and the sums in `complex<float>`; the phase drifts by about 3e-8 per step. The chunked DFT
(production default since job 434: exact phase in double, double accumulators) brings the same comparison to
max|ΔR| = 7e-6, max|ΔT| = **2.4e-5**. `FDTD_PBC_DFT=running` still gives the old numbers. Both precisions remain
within 2e-3 of the analytic solution.

A candidate for most of the remaining 2.4e-5 (**inference, not yet measured**, item B8): the fp32 build stores the
dispersion coefficients (ca, cb, cc, alpha, g) as float. The permittivity these rounded coefficients produce differs
from the fp64 one by 2e-6 to 4e-6 relative for this slab (`tests/unit/ade_dispersion_test.cc`, "q32-offset"), scaled up by
1/(w dt) because alpha is within |a| dt of 1; fed through the exact lattice transfer matrix this moves R and T by up to
**2.6e-5**. Job 437 compares the fp32 runs with both lattice references.

Also new with the merge, and worth knowing:

* the multi-pole / complex-pole path of the periodic scene keeps its extra pole state on the **full grid**
  (every cell, not only dispersive ones). A Drude material needs none of it; a material with P effective
  poles needs about (P − 1) + P (if complex) extra field-sized arrays per E component.
* `--force-mp 1` is a test switch (it forces the multi-pole kernel onto a single-pole material and allocates one
  extra full-grid array per component); it is not meant for production.

## 16. The periodic scene's thread order has a size limit, and its speed claim has a known noise history

* `FDTD_PBC_REMAP` (default) indexes threads with 32-bit arithmetic: the launch must stay below 2^31 threads
  (Nx x Nz x 64 x ceil(Ny / 64)). Larger grids stop at start-up with a message; build with `-DFDTD_PBC_LEGACY_ORDER`.
* The whole-program speed gain was confirmed only with a 2000-step ruler (job 416c); two 500-step attempts were voided
  by their own noise gate. The 0.884 against the older v15 code is one job on one card; v15's own time varied by about
  3 % between jobs.

---

## 17. Oblique incidence on a diffracting periodic lattice needs very long runs

`--scene pbc-oblique` on a sphere lattice that diffracts (job 385's geometry) conserves energy to 1e-3 only after very
long runs: max |R+T−1| was 7.2e-2 / 1.6e-1 (s / p) at 20 000 steps, 1.4e-2 / 4.1e-2 at 80 000, and 7.0e-5 / 1.4e-4 at
640 000 (jobs 385, 386, 419; the 1e-3 tolerance was fixed in 385 and not changed). The misses sit at the Rayleigh
anomalies and guided-mode resonances, which decay slowly; a short run truncates them.

This scene has no auto-stop, so the user chooses the run length. A 40 × 300 × 40 lattice at 640 000 steps takes about
8 minutes per run (two runs: vacuum and structure) on an RTX 3060. A smooth-looking spectrum from a short run is not
evidence that it is converged; R + T on a lossless variant of the structure is.

---

## 18. Graded z (non-uniform grid): what exists, what it costs, what is refused

**What exists (steps NU1/NU2).** `--scene pbc`, default layout, z only: `--dz-fine-nm`, `--z-grading-ratio`,
`--z-fine-pad` (docs/reference.md section 5). It is host code only: the kernels already divide each derivative by one entry of a
per-index array (`den_hz[k]` multiplies E[k+1] - E[k] in the H update, the primal spacing between E nodes;
`den_ez[k]` multiplies H[k] - H[k-1] in the E update, the dual spacing between H nodes; `src/scene_pbc.cu`
k_update_H_all_cpml and k_update_E_all_plrc_cpml), so a graded axis changes only what the host writes into those two
arrays and into the 1-D incident line (`src/grid_axis.hpp`). E nodes are primary; each H node sits half-way between
two E nodes, so a dual spacing is the mean of its two primal neighbours. A uniform axis stores the old scalar itself:
uniform runs are unchanged bit for bit, and the device code is unchanged (per-function SASS).

**Kept uniform on purpose, and enforced.** The CPML psi terms and the TF/SF corrections still use one scalar
`inv_dz`, and the R/T monitors average H with 0.5 (H[k-1] + H[k]); all three are exact only on uniform cells. The
builder puts the grading between the monitors and refuses any axis where the CPML, the TF/SF plane, a monitor plane
or the region outside the monitors would not keep the coarse spacing.

**The ramps reflect in the discrete lattice.** Coarse and fine cells have different
numerical impedances. Normalising the empty grid to the same graded incident line
removes this contribution from the empty-grid observable. A film and the ramps still
interact. The [host predictions](limitations_provenance.md#18-graded-z-lattice) use
the maximum absolute difference in R or T against continuous TMM and a vacuum control
with a uniform incident line to isolate ramp reflection.

| Film and frequency band | Coarse → fine z (nm) | Graded error | Uniform fine error | Empty-grid peak reflected power |
|---|---|---:|---:|---:|
| 40 nm Drude, 20–40 THz | 80 → 10 | 2.30e-4 | 2.19e-4 | 6.59e-8 |
| 20 nm fitted Ag, 330–1000 THz | 16 → 2 | 5.30e-3 | 9.27e-4 | 3.24e-5 |
| 20 nm fitted Ag, 330–1000 THz | 4 → 2 | 7.99e-4 | 6.63e-4 | 2.41e-7 |

The uniform 80 nm Drude control gave 9.97e-3. These values are report-only.
[Job 438](limitations_provenance.md#18-graded-z-lattice) separately ran the Drude film
and a visible-band vacuum comparison with a different grading ratio on the GPU.

**Cost.** The smallest cell enters the global Courant step. At the same lateral spacing,
the job 438 Drude layouts used Nz = 171 graded, 144 uniform fine with compact gaps,
and 732 uniform fine with the gaps scaled to preserve the physical layout. Grading saves
cells when those physical distances must be held fixed.

**Structure files.** The default `pbc` layout accepts `--structure` with graded z. The solver samples
Ex and Ey at zE and Ez at zH, with z measured from the centre of the object region. The axis is
built from the grid options and `--height-um`. Layer interfaces can coincide with grid planes when
the spacings and origin are chosen accordingly. For named layers, `--require-z-interface-alignment 1`
checks zH alignment and refuses off-grid boundaries before stepping.

**Refused with a message:** the substrate layout and `--mirror`, `--scene pbc-oblique` (it assumes unit cells),
`--scene openspace`, a non-default `--direction` / `--polarization`, the geometry audit
(`FDTD_GEOM_AUDIT`, which works in uniform cell units), a ratio above 1.2, a fine spacing not below `--dz-nm`. x or y grading does not exist (no flag).

**Open space** has its own graded grid (x, y and z, `FDTD_NU_FINE_NM`): section 19.

---

## 19. Graded open space (non-uniform grid, steps NU3 / NU3b): what exists, how accurate, what it costs

**What exists.** `--scene openspace` with `FDTD_NU_FINE_NM` (docs/reference.md section 5): x, y and z are graded alike, fine
cells on a cube around the sphere (radius + `FDTD_NU_PAD` cells each side, default 8, at least 7), geometric ramps
(ratio <= 1.2) to the positional `dx_nm`. The TF/SF box and the flux box lie inside the fine block (the default
layout since step NU3b); the CPML and the `FDTD_QSCA2` outer box lie on the coarse cells. `FDTD_NU_OUTER=1` restores the
first layout (TF/SF and flux box on the coarse cells; see "The legacy layout" below). It is host code only
(`src/graded_open.hpp`, `src/grid_axis.hpp`): the per-function SASS of every object and binary is unchanged, and a
uniform run takes exactly the old expressions.

**Which array divides which derivative (`src/scene_openspace.cu`; line numbers of this tree).** Per axis the integer
nodes are Ey, Ez, Hx (x), Ex, Ez, Hy (y), Ex, Ey, Hz (z); the half nodes are the others.
* `den_hx[i]` multiplies E[i+1] - E[i] across the half-node cell i, so it holds 1 / (kappa dH_x[i]) (primal width):
  k_update_Hz_full 674, k_update_Hy_full 761, TF/SF 2248, 2252, 2283, 2287. `den_hy[j]`: Hx 602, Hz 675, TF/SF
  2249, 2253. `den_hz[k]`: Hx 601, Hy 762, TF/SF 2284, 2288.
* `den_ex[i]` multiplies H[i] - H[i-1] across the integer-node cell i: 1 / (kappa dE_x[i]) (dual width): Ez 1026,
  1109, 1540; Ey 1203, 1285, 1660; TF/SF 2393, 2397. `den_ey[j]`: Ex 849, 932, 1420; Ez 1027, 1110, 1541; TF/SF
  2358, 2362, 2394, 2398. `den_ez[k]`: Ex 848, 931, 1419; Ey 1204, 1286, 1661; TF/SF 2357, 2361.
* The host fill is Boundary::build (primal for `den_h?`, dual for `den_e?`); the 1-D incident line uses the same z
  lattice (`cbexinc[k]` with dE_z[k], `dbhyinc[k]` with dH_z[k]), so a plane wave in a graded vacuum is reproduced
  by the line exactly and the TF/SF box stays consistent.

**Kept uniform on purpose, and enforced (guards in graded_finish).** Three things use one scalar spacing: the CPML
psi terms (non-zero only inside the CPML, which must lie on the coarse cells), the incident terms of the TF/SF corrections
(`Exinc[k] / d`, `Hyinc[..] / d`: the host passes the spacing of the planes, the fine spacing in the default layout and
the coarse one in the legacy layout), and the two-cell H average of the flux boxes along their normal. All three are
exact when each of these planes sits on uniform cells of the spacing passed, which the scene enforces (a layout that
would put a ramp there is refused with the name of the structure). The 1-D incident line is the uniform fine lattice in
the default layout (the TF region lies inside the fine block, so the 3-D incident field there is exactly that lattice's
plane wave) and the graded z lattice in the legacy layout. The TF/SF correction of Hz on the y faces divides by the z
spacing where the y spacing belongs; harmless while the spacings of the three axes are equal at the planes (they are:
one fine and one coarse spacing for all axes), to be fixed before per-axis spacings are allowed.

**Flux box, QSCA2 box, far field.** Every face sample is weighted with the widths of its cell along the two tangential
axes (primal width of a half-node coordinate, dual width of an integer-node coordinate), and the far-field phase uses
the node positions; on a uniform grid the products are the old `dx * dy` with the same bits.

**Accuracy: why the layout changed (jobs 439b, 444, 446-449).** Dielectric sphere r = 40 nm, fine 1 nm, coarse 4 nm,
error = max |Qext - Mie| / max Qext; the uniform 1 nm grid with the same physical box: 2.27e-4.
* Legacy layout: 1.8-2.6e-3, depending on the pad. The incident wave crossed the ramps, and three effects of the
  lattice followed (identified with an exact 1-D model of the incident line that reproduces the measured spectra to
  1-4e-4 at 300 nm): the ramps' reflection (6.7e-4 in amplitude at 300 nm) returned to the hard source of the line and
  was re-reflected forward, modulating the intensity at the sphere by about +-2|r|; the forward amplitude in the fine
  block differed from the source's (|t|^2 - 1 = -8.2e-4 at 300 nm) while the normalisation used the source's; and the far
  ramp reflected the transmitted wave back onto the sphere (4.0e-4).
* Default (inner) layout: the incident wave never meets a ramp. Pad 8: 3.0e-4. The scattered power crosses the ramps
  intact (the coarse `FDTD_QSCA2` box beyond them agrees with the inner box to 1.6e-6), and the vacuum null is 2.1e-6
  (fp32) / 7.4e-13 (fp64).
* What remains is an effect of the fine -> coarse transition on the scattered field, LINEAR in the contrast: the change
  of Qext between pads 8 and 32 (rms over 300-500 nm) is 1.0e-4 x (dx_nm / h - 1), measured at contrasts 2, 3, 4 and
  predicted before the run at 2.5 and 6 (0.48 and 1.667 against 0.50 and 1.667). It does not depend on the ramp ratio
  (1.05 moves it, does not shrink it) nor on the CPML (twice as thick or 80 nm further: below 2e-5). Its mechanism is
  not established (inference: the first-order truncation of the non-uniform stencil, integrated over the transition;
  the normal-incidence plane-wave reflection of a ramp is second order, (dx_nm^2 - h^2)).
* Error against Mie at the default pad 8 (h = 1 nm): coarse 2 nm 1.86e-4, 2.5 nm 1.79e-4, 3 nm 2.00e-4, 4 nm 3.02e-4,
  6 nm 7.60e-4. The error grows with the pad (4 nm: 3.0 / 4.8 / 6.1e-4 at pads 8 / 16 / 32; 2 nm: 1.9 / 2.3 / 2.8e-4),
  so the default pad is the smallest that keeps the flux box 3 fine cells off the sphere. Advice: `dx_nm / h <= 3` and
  the default pad for errors at the level of the uniform fine grid; a larger contrast buys cells at a known price.

**The legacy layout (`FDTD_NU_OUTER=1`).** TF/SF box and flux box on the coarse cells (`C >= PML + 7`), the incident
line graded like the z axis, pad default 2; it writes `nu_ramp_reflection.dat` (the ramps' own reflection measured at
the low flux face, predicted exactly by `tools/graded_open.py rampcheck`). It reproduces the first graded version bit
for bit and carries the error above; it is kept for reproducibility only.

**Cost: where grading pays and where it does not (`tools/graded_open.py layout`).** The time step follows the smallest
cell over the whole grid (no local time stepping), so the steps are those of a uniform grid at the fine spacing; the
saving is in cells. For the sphere above (1 nm / 4 nm, pad 8, `gridN` 160: 4.1 M cells) the CPML lies 79.5 nm from
the surface; a uniform 1 nm grid with the CPML as far needs `gridN` 262 (18.0 M cells). But the scene's most compact
uniform 1 nm layout (`gridN` 118, 1.64 M cells) is as accurate for this small sphere: grading pays when the distances
around the object matter (a PML that must stay away from a strong near field, a large object with a small feature, a
convergence study at a fixed physical layout), not for a small isolated sphere.

**Refused with a message:** the symmetry planes (`FDTD_SYM_X` / `FDTD_SYM_Y`), oblique incidence (`FDTD_INCIDENT_DIR`,
the DPW lattice assumes a cubic grid), the volume monitor (`FDTD_VOLMON`), an odd `gridN`, a ratio above 1.2, a fine
spacing not below `dx_nm`, a pad below 7 (default layout), a `gridN` too small for the block (the guards name the
structure). Not implemented (no option): different spacings per axis, several refined blocks or an off-centre block,
grading inside the CPML, subpixel smoothing (the sphere is still staircased, now on the fine cells).

## 20. Flux-box edge weight: the legacy rule was not conservative; 1/2 is the default since job 443 (docs g4, ff)

Every surface integral over a box in the open-space scene uses the same samples: per face, the tangential E on the face
plane and the tangential H averaged over the two half cells on either side (`k_accum_*`). A tangential E component that
sits on integer nodes along a tangential axis has its first and last sample on a box edge, shared with the adjacent
face. The legacy rule gives those edge samples full weight. That is not an exact discrete Poynting balance: for exact
source-free discrete fields (superpositions of Yee plane waves) the legacy box returns a net flux of 3e-3 to 0.58
instead of 0; with weight 1/2 on the edge samples it returns 1e-14 (`tools/flux_edge_check.py`, in CI).

**What it does to the outputs (CPU model: Mie electric + magnetic dipole fields sampled on the Yee lattice, the
solver's face formulas, no fitted parameter; confirmed on the GPU by jobs 440 and 441, see below).**

* EXT and ABS (main box): the error is bilinear, and its incident x scattered part does not decay with the box size,
  so EXT and ABS move with the box position. Dielectric r = 40 nm, dx = 2 nm, margins 16 / 28 / 44 nm: EXT spread
  1.23e-2 of max Qext measured in job 436, 1.29e-2 predicted; the negative ABS of the lossless sphere (about -1e-3)
  and the golden EXT - Mie offset at 300-450 nm are this term.
* QSCA2 (outer box) sees only scattered x scattered terms: relative error about +0.28 / L (L = half-width of the outer
  box in cells), +0.86 % / +0.73 % / +0.60 % at the job 436 boxes.
* **Far field (`FDTD_FARFIELD`, `FDTD_FARFIELD_QUAD`)**: the near-to-far-field transform integrates J = n x H and
  M = -n x E over the same samples with the same area rule, so the equivalent surface is half a cell too large along
  the twelve edges. The far-field amplitude is high by about 0.27 / L and the solid-angle Q_sca by about 0.55 / L,
  for a point dipole as for a sphere, dielectric or Drude (the coefficient barely depends on the field). This is the
  "1/L law" recorded when the far field was validated: the model reproduces the analytic-dipole check (|F| / exact
  = 1.004702 at gridN 140, n2 13; model 1.00468-1.00476) and the measured Q_NTFF / Q_outer - 1 of the dielectric
  sphere (+0.5732 / +0.4743 / +0.3536 / +0.2827 % at gridN 120 / 140 / 180 / 220; model +0.5756 / +0.4758 / +0.3545 /
  +0.2835 %). With weight 1/2 the model's Q_NTFF and QSCA2 agree to <= 7e-5 and the far-field amplitude error is
  second order in 1/L. The normalised cut shapes move less: 2e-4 to 5e-4 rms in the model (the E and H planes scale
  differently by about 5e-4), the size of the recorded shape residual of the far-field check against Mie (2.9e-4;
  that this residual is the edge term is an inference).

**Fix, the default since job 443:** edge weight 1/2 (`FDTD_FLUX_EDGE_W`, default 0.5) weights the edge samples 1/2 in the main box (EXT, ABS, SCA, the DPW
EXT/ABS), the QSCA2 box and the far field (cuts and solid-angle integral); a symmetry plane is not an edge (a sample on
the y PMC plane keeps its 1/2, the images add the rest; the x PEC plane carries no tangential E). `FDTD_FLUX_EDGE_W=1` is
the legacy rule and reproduces every earlier open-space output bit for bit (the reverse test); other values are for
scans. Every run prints a `[FLUX-EDGE]` line with the weight in use. The change is host-only (post-processing of
the DFT accumulators), so the device code is identical.

**GPU results.** Job 440 (main box, QSCA2, DPW, symmetry planes, dx series, fp64): the default of the old code was
bit-identical to the version before; the change at 300 nm matched the model (ABS -8.75e-4 / -1.40e-3 / -1.88e-3 at
margins 16 / 28 / 44 nm, model -9.04e-4 / -1.45e-3 / -1.97e-3); with 1/2 the dielectric EXT spread over the three
margins is 2.8e-5 of max Qext (legacy 1.23e-2), lossless |ABS| 1.9e-6 (1.9e-3), |QSCA2 - SCA| 2.9e-6 (1.2e-3), DPW
2.3e-5, symmetry planes 1.2e-7, fp64 vs fp32 1.3e-5, and refinement dx 2 -> 1 nm shrinks the Mie error 0.134x (legacy:
grows 1.66x). Two of its gates were red and stay red in the record: the Drude spread at T = 100 fs (5.25e-4, limit
5e-4), which job 440b showed to be DFT truncation (8e-6 at 200 fs, the legacy spread stays 3.2e-3), and the fp32
vacuum null (2.0e-5, limit 1e-5), which is fp32 rounding (fp64 5e-12, the same with either weight). Job 441 (far
field): the change of Q_NTFF matched the model to 0.3 % at six boxes; with 1/2, Q_NTFF vs QSCA2 <= 8.6e-5 (legacy
8.5e-3) and the box-size spread 1.1e-4 (5.1e-3).

---

## 21. Monitor audit: what was fixed, what is only documented (jobs 442, 442b, 445)

Every surface or volume integral was re-derived on exact discrete fields. Fixed (defaults since job 445, legacy
switches in the CHANGELOG): the PBC substrate flux planes (missing E/H half-step, up to 1.2e-3 in T near a glass
Rayleigh anomaly), the open-space volume absorption (continuous instead of discrete loss, ~1e-4), the PBC field-map
phase (fp32 drift), and a guard on the QSCA2 box position. Documented only:

* open-space normalisation: every cross-section is power / (continuum incident intensity); the box itself measures
  the discrete flux, which is cos(k d/2) times that (d = the cell size at the box): -5.5e-5 at 1 nm, -2.2e-4 at
  2 nm, both at 300 nm. The periodic scenes normalise to the discrete flux. Compare the two scenes below 1e-4 only
  with this factor in mind;
* PBC plane-averaged R/T: exact for travelling waves; a standing-wave component (boundary reflection r) enters at
  first order, 2 tan(w dt/2) |r| (bounded at 7e-6 in the verified slab);
* substrate |E|^2 map: the three components of a pixel sit up to half a cell apart (first order near hot spots).
