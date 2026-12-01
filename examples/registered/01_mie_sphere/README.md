# Example 1 — Mie scattering from a sphere

A sphere in vacuum is lit by a plane wave. femtowave's open-space scene computes extinction, scattering and absorption efficiencies; each is a cross-section divided by πr². The script compares them with the analytic Mie solution from `tools/mie.py`.

There are four cases:
- **Case d**, the default, is a mid-infrared ZnS-like sphere (r = 1300 nm, 4400–8000 nm).
- **Cases a, b and c** are 40 nm spheres at 300–900 nm. Case a is the quick check.

## Tolerances and recorded results

The discrepancies below are normalized by the maximum analytic efficiency over the sampled wavelengths, at the stated number of samples (nfreq).

| case | nfreq | max\|ΔEXT\|/max(Qext) | max\|ΔSCA\|/max(Qsca) | extinction peak | tolerance (EXT / SCA) |
|---|---|---|---|---|---|
| a | 50 | 0.023 % | 0.021 % | — (no resonance in the band) | 3 % / 3 % |
| b | 50 | 5.0 % | 11.0 % | 410.2 nm, the same bin as Mie | 10.2 % / 21.1 % |
| c | 50 | 6.5 % | 12.4 % | 373.5 nm, the same bin as Mie | 10.3 % / 20.5 % |
| d | 401 | 0.4171 % (EX1D) | 0.4085 % (EX1D) | band maximum 4400 nm; broad interior peak near 6.1 ?m | 0.9 % / 0.9 % |

Each tolerance of a–c was fixed before the example's own verification run, at about twice the previously measured discrepancy. The baseline used the shipped golden files for a and b, and job 361 for c. Run identifiers and artifact versions for the a/b golden-file baseline measurements are not recorded here.

Job 420 ran this script on the production binary. The EXT / SCA discrepancies were 0.18 % / 0.50 %, 5.08 % / 10.55 % and 6.62 % / 11.97 % for a, b and c. The extinction peaks were in the same sampled bins as Mie. All three cases took 438 s.

Job 443 re-ran the script after the flux-box edge weight 1/2 became the default; see `CHANGELOG`. The discrepancies were 0.023 % / 0.021 %, 4.98 % / 10.96 % and 6.45 % / 12.43 %. The table rounds these results.

Job EX4M (RTX 3060, fresh clone) recorded case a [OK] at 0.0318 % / 0.0233 % in 6 s, and cases b and c at 4.98 % / 10.97 % and 6.45 % / 12.43 %, within their tolerances. All three took 368 s. Case a's 0.0318 % (job EX1B gave the same) is with the automatic shutoff stopping at step 7168. With `--auto-shutoff 0` (all 30000 steps), job EX1B measured 0.0225 % / 0.0214 %, the values in the table.

For the displayed dielectric results, the job-420/job-443 discrepancy ratios are approximately 7.8-fold for extinction and 23.8-fold for scattering.

The attribution of these changes to the edge-weight update is an inference.

On the Yee grid, the sphere's curved surface is represented as a staircase. The resulting geometry error is a known limitation of the method.
**Inference** — Staircasing contributes to the remaining metal discrepancies. This record leaves the respective contributions of edge weighting and staircasing unresolved.
Body-fitted finite element and discontinuous Galerkin methods represent the curved surface directly. See [limitations §13](../../../docs/limitations.md#13-plasmonic-resonance-heights-linewidths-and-channel-balance-are-sensitive-to-the-grid).

## Case d: registration entry (written before registration run EX1D)

**Setting.** These are the flags of pilot job MIDIR6 at shutoff level 1e-3, unchanged:
- Structure file: a sphere of eps 5.0625 (n 2.25, lossless, non-dispersive), radius 1300 nm.
- Grid and band: `--dx-nm 64 --grid-n 156 --lmin-nm 4400 --lmax-nm 8000 --nfreq 401`.
- Absorbing layer: `FDTD_PML_NM=1600` (25 cells).
- Run length: `--nmax 150000 --auto-shutoff 1e-3`.
- Comparison: `tools/mie.py compare … --r-nm 1300 --eps 5.0625 --tol-rel 0.009 --tol-sca 0.009`.

**Pilot (not the registration).** Job MIDIR6 ran on an RTX 3060 on tree `flags_cbc6e7e` (the PR #124 head with the automatic shutoff), comparing against its own Mie script `mie_midir.py`:

| shutoff level | stop | wall | EXT | SCA | max\|Q_abs\| (Mie: 0) |
|---|---|---|---|---|---|
| 1e-3 | step 37888 of 150000 | 89.3 s | 0.417 % (at 6335 nm) | 0.408 % (at 6353 nm) | 4.4e-3 |
| 1e-4 | step 98304 | 227.8 s | 0.396 % | 0.387 % | 1.2e-3 |
| 1e-5 | cap 150000 reached, E² at 2.94e-5 of its peak | 345.0 s | 0.387 % | 0.398 % | 8.2e-4 |

Job MIDIR7 repeated level 1e-3 twice: 87.0 s and 90.0 s, with spectra identical to each other and to MIDIR6's 0.417 % / 0.408 %.

**Tolerance and the rule used.** 0.9 % for EXT and 0.9 % for SCA, at nfreq 401. The rule is the one cases b and c use: about twice the measured discrepancy, here twice the pilot value rounded up to the next 0.1 percentage point (2 × 0.417 = 0.834 → 0.9; 2 × 0.408 = 0.817 → 0.9). The tolerance is tied to this sampling density and this setting; it is never loosened after the run. The margin is meant to cover two differences between pilot and registration: the solver tree (pilot tree versus `main`) and the reference code (`mie_midir.py` versus `tools/mie.py`). That it does is an inference.

**Registration run.** Job EX1D completed with exit code 0 on tree `8855fa2`. It built a fresh tree, ran `examples/01_mie_sphere/run.sh` (case d) and `run.sh a`, and checked the verdict lines and wall times. The wall-time limits, fixed before the run, are 180 s for case d (twice the slowest pilot, 90.0 s) and 20 s for case a.

**Recorded EX1D results.** Case d: 0.4171 % EXT / 0.4085 % SCA in 88.8 s, stopped at step 37888 of 150000. The spectrum is byte-identical to pilot MIDIR6 at level 1e-3, and the structure hash is unchanged. Case a: 0.0318 % EXT / 0.0233 % SCA in 7.5 s. Both scripts returned 0 with `[OK]`; the fixed wall-time gates passed (pilot comparisons: 89.3 s for d and 6 s for a). FDTD and Mie spectra for both cases were copied out; PNGs were generated on the laptop because the GPU environment has no matplotlib. All EX1D G0?G5 gates printed `[OK]`.

**What is claimed** after EX1D: at exactly this setting, on the 401 sampled wavelengths of 4400–8000 nm, FDTD extinction and scattering are within 0.9 % of the largest Mie value. The run time on an RTX 3060 is the one EX1D records.

**What is not claimed:**
- Accuracy between the samples.
- Convergence in cell size: there is no dx study for this sphere. The pilot's 0.39–0.42 % across the three levels suggests a floor set by the grid (inference).
- Time convergence: at level 1e-3 the field had decayed only to 1e-3 of its peak.
- Absorption: the |Q_abs| residual above is not absorption.
- Other GPUs or fp64.
- Higher-index spheres; see below.
- Symmetry planes: `FDTD_SYM_X` is refused with `--structure` (job MIDIR7, issue #148).

## A setting that goes wrong: the silicon sphere (n 3.42)

The first mid-infrared candidate, a lossless silicon sphere (eps 11.6964, r 1050 nm), did not reach a usable accuracy. It is recorded here as a setting that goes wrong. No tolerance was applied; all runs were report-only.

| job | setting | EXT / SCA | did the field decay? |
|---|---|---|---|
| MIDIR1 quick | dx 59 nm, grid-n 130, 4050–8000 nm, nfreq 401, PML 12 cells (708 nm), nmax 40000 | 3.08 % / 3.07 % | no (E² at 8.74e-3 of peak) |
| MIDIR1 publication | dx 39 nm, grid-n 182, nfreq 801, PML 12 cells (468 nm), nmax 50000 | 4.61 % / 4.52 % | no (1.04e-4) |
| MIDIR3 / MIDIR4 base | dx 64 nm, grid-n 148, 4400–8000 nm, nfreq 401, PML 1600 nm, nmax 150000 | 3.90 % / 3.89 % (at 5228 nm) | no (8.90e-5) |
| MIDIR4 clearance control | as base, grid-n 164 | 3.91 % / 3.91 % | no (9.12e-5) |

The maintainer's record summarises this as "3.9 %, did not converge". It attributes the discrepancy to high-index staircasing, citing an index control: the same file and grid with eps 2.25, 0.076 % from Mie. The 0.076 % is from that record. The MIDIR4 log itself compared the control against the n 3.42 reference by mistake, and MIDIR5 notes that it was to be computed separately. **Inference** — the control supports a contribution from staircasing. Changing the index also changes the resonance and leaves the staircase contribution unresolved.

Measured: more clearance (grid-n 164) did not change the error. Inference: the finer grid of MIDIR1 did not help either, but that run had a thin absorbing layer and did not decay, so it does not separate the causes. Inside silicon, 4400 nm is 1287 nm, which is 20 cells of 64 nm; inside the ZnS-like sphere it is 1956 nm, 30.6 cells (computed).

## Run

For the first run, follow the [case-d JSON walkthrough](../../01_mie_sphere/README.md#run) and [read its result](../../01_mie_sphere/README.md#result).

For the shell-script runs, use the commands below from the repository root in a Bash environment. Build the executable first. The script requires Python 3 for the comparisons. Plotting requires matplotlib.

The script uses `bin/femtowave` by default. It does not require `femtowave` on `PATH`. Set `FW` to an absolute executable path to use another build. The bare `femtowave` commands in the case table assume that executable is on `PATH`.

```sh
tools/build_v1.sh                                   # once
examples/registered/01_mie_sphere/run.sh            # case d (default): 89.3 s on an RTX 3060 in pilot job MIDIR6; registration EX1D: 88.8 s
examples/registered/01_mie_sphere/run.sh a          # case a, the quick check: 6 s on an RTX 3060 with the automatic shutoff (job EX4M)
examples/registered/01_mie_sphere/run.sh abc        # the three visible-band cases: 368 s on an RTX 3060 (job EX4M)
```

Results go to `examples/registered/01_mie_sphere/out/`. Set `OUT` to change the output directory. The script recreates the selected case directories on each run.

Each case directory contains `log.txt`, a generated FDTD spectrum matching `fdtd_spectra*.dat`, and an analytic spectrum named `mie.dat`; case d also contains its structure file `zns_r1300.json`. The script does not determine the exact FDTD spectrum filename in advance. It uses the first matching file found in that case directory.

The plots are `out/mie_example.png` (cases a–c) and `out/mie_midir_zns.png` (case d), or the same names under `$OUT`.

The script returns 0 when the comparisons pass, 1 for a failed comparison, and 2 for a detected run failure. A skipped plot does not change that status.

## The cases

| case | sphere | command the script runs | steps (upper limit) |
|---|---|---|---|
| a | dielectric, ε = 2.25 (n = 1.5), r 40 nm | `femtowave --scene openspace --nmax 30000 --object dielectric --grid-n 140 --nfreq 50 --radius-nm 40.0` | 30 000 |
| b | built-in Drude (ε∞ 9.04603, ωp 1.5779×10¹⁶ rad/s, γ 5×10¹³ rad/s), r 40 nm | `femtowave --scene openspace --nmax 150000 --object drude --grid-n 140 --nfreq 50 --radius-nm 40.0` | 150 000 |
| c | silver from a file, `materials/Ag_SCP_M3.json` (3-pole fit to Johnson & Christy), r 40 nm | `femtowave --scene openspace --nmax 60000 --object drude --grid-n 140 --nfreq 50 --radius-nm 40.0 --material-json materials/Ag_SCP_M3.json` | 60 000 |
| d | ZnS-like, ε = 5.0625 (n = 2.25), r 1300 nm, from `zns_r1300.json` | `FDTD_PML_NM=1600 femtowave --scene openspace --structure zns_r1300.json --radius-nm 1300 --grid-n 156 --dx-nm 64 --lmin-nm 4400 --lmax-nm 8000 --nfreq 401 --nmax 150000 --auto-shutoff 1e-3` | 150 000 (pilot stopped at 37 888) |

Cases a–c: the driver hands the scene the positional form `nmax scene gridN nfreq radius_nm`:

* `nmax`: number of time steps.
* `scene`: scene code, with 1 for the Drude sphere and 3 for the dielectric sphere.
* `gridN`: box size in cells. Cells are 1 nm wide, so this box is 140 nm wide.
* `nfreq`: number of sampled wavelengths.
* `radius_nm`: sphere radius in nm.

The FDTD spectrum columns are `lambda_nm EXT ABS SCA`.

The metal cases have a plasmon resonance near 410 nm for b or 373 nm for c. The run must last until the resonant response has decayed. The listed step counts alone do not establish time convergence.

## What the results establish

![Example 1: FDTD (solid) against Mie (dotted)](../../../docs/assets/example1_mie.png)

**Read the metal numbers with care.** The table uses maxima over 50 sampled wavelengths. It does not establish accuracy between those samples.

At 500 wavelengths, reported case-c discrepancies are 12.9 % and 25.4 %; the run identifier is not recorded here. See `docs/materials.md` and `docs/limitations.md` §13.

The recorded metal runs place the extinction peak in the same sampled bin as Mie. This does not establish sub-bin peak accuracy or converged peak height and width. The dielectric results apply to the reported case and sampled wavelengths. For case d, see its registration entry above.

## How the comparison works

`FILE` below means one FDTD spectrum from case a, under `examples/registered/01_mie_sphere/out/a/`, or `$OUT/a/` when `OUT` is set. It must be a file matching `fdtd_spectra*.dat`, not `mie.dat`. Replace `FILE` with that single file's path. The supplied script does not make its exact name determinable.

```sh
python3 tools/mie.py compare "FILE" --r-nm 40 --eps 2.25 --tol-rel 0.03
python3 tools/mie.py compare "FILE_D" --r-nm 1300 --eps 5.0625 --tol-rel 0.009 --tol-sca 0.009   # case d
```

The comparison computes Mie efficiencies at the FDTD wavelengths using the same ε(ω). It prints the discrepancies and peak positions. It exits 0 when both extinction and scattering discrepancies meet their tolerances. The case-a command applies the 3 % threshold to both. For case d, `run.sh` first checks that the spectrum has 401 rows and gives `[VOID]` otherwise.

The recorded CPU validation checked `tools/mie.py` against the Bohren–Huffman textbook value, Qsca = 3.1050 at m = 1.55 and x = 5.213. It also checked the Rayleigh limit and two independent Mie codes. The reported discrepancies are 1e-14 for scattnlay and 7e-8 for miepython over 35 combinations of m and x. CPU validation run identifiers and the textbook citation are not recorded here.

### Reverse test: use the wrong radius

Use the same single case-a spectrum, but compare it with a 44 nm sphere:

```sh
python3 tools/mie.py compare "FILE" --r-nm 44 --eps 2.25 --tol-rel 0.03
```

This is a 10 % radius mismatch. The 44 nm comparison is intended to fail the 3 % threshold. The earlier estimate was about 30 % discrepancy; a measured discrepancy and run identifier are not recorded here.

## Changing it

* **Radius:** For cases a–c, change the fifth argument. The box (`gridN`) must hold the sphere, the TF/SF and flux boxes, and the absorbing layer. The setting checked here is gridN 140 for r = 40 nm. When increasing the radius, enlarge the box in proportion and check that the vacuum run (scene code 4) stays near zero. For case d, change the JSON `radius`, `--radius-nm` and the compare `--r-nm` together and read the log's `margin` line.
* **Material:** Write a JSON file like those in `materials/`. Check it with `tools/check_material_json.py`. Set `FDTD_MATERIAL_JSON` to its path and use scene code 1. For case d, change the structure file's `eps` and the compare `--eps` together; see the silicon record above before raising the index.
* **Wavelength band:** The solver controls are `--lmin-nm` / `--lmax-nm` (or `FDTD_LAMBDA_MIN_NM` and `FDTD_LAMBDA_MAX_NM`). The script's analytic spectrum commands state their bands explicitly (300 to 900 nm; 4400 to 8000 nm for d). Update those commands when changing the band.
* **Oblique incidence:** Use `FDTD_INCIDENT_DIR=mx,my,mz` for an integer direction in user coordinates. The default is 0,0,1 with E along x. Set `FDTD_INCIDENT_POL` for the E direction; see the repository README. For an isotropic sphere in vacuum, the analytic efficiencies are independent of illumination direction. Numerical directional differences can reveal discretization error.
