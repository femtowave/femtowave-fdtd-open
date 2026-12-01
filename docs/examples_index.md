# Examples: order, status and where the numbers come from

The public examples are numbered in the order a reader should meet them, classics first. Each public folder is a
**tutorial** (choose the scene, draw the geometry, set the boundaries, the source, the frequencies and the monitors,
run, read the output, make it yours). The runs a tutorial relies on live in `examples/registered/`, one folder per
registered run with its gates, run ids and reference data; a tutorial's `run.sh` calls the registered script, so the
numbers on a tutorial page are the numbers of a recorded run.

| # | Folder | Scene | Reference | Measured result (run id) | Registered run |
|---|---|---|---|---|---|
| 1 | [`01_mie_sphere`](../examples/01_mie_sphere/) | `openspace` | exact Mie solution | headline case d, mid-infrared ZnS-like sphere (n 2.25, r 1300 nm, 4.4–8 µm, one resonance peak near 6.1 µm): extinction 0.42 %, scattering 0.41 % from Mie at 401 wavelengths, 88.8 s on an RTX 3060 (registration run EX1D; pilot MIDIR6, tolerance 0.9 %); quick check case a, 40 nm glass sphere: 0.0318 % / 0.0233 % with automatic shutoff, 6 s (EX4M); visible silver spheres b 4.98 % / 10.97 %, c 6.45 % / 12.43 % at the plasmon resonance (job EX4M) | [`registered/01_mie_sphere`](../examples/registered/01_mie_sphere/) |
| 2 | [`02_periodic_cylinders`](../examples/02_periodic_cylinders/) | `pbc` | independent RCWA code; thin film against the analytic transfer matrix | quick setting: 4.1 % maximum R/T difference from RCWA (MDX3); S3 FAIL (MDS2); v1 and v2 FAIL (44262985330 and PV9); reference harmonic self-check FAIL; v3 C1–C3 PASS (PV12b), run-length convergence unestablished (X38) | [`registered/14_doped_si_cylinders`](../examples/registered/14_doped_si_cylinders/), [`registered/02_thin_film_RTA`](../examples/registered/02_thin_film_RTA/), [`registered/18_silver_film_graded_z`](../examples/registered/18_silver_film_graded_z/) |
| 3 | [`03_si_waveguide`](../examples/03_si_waveguide/) | `waveguide` | mode-solver consistency W1–W5, exact slab solution S1 | quick setting 32 s on an RTX 3060 (job H007, two standalone repeats, 32 s each); `run.sh validate` 191 s on an RTX 3060 (run 44261130236), 195 s with S1 on a Tesla V100 (HPC job X2) | [`registered/13_si_waveguide`](../examples/registered/13_si_waveguide/) |
| 3b | [`03_si_waveguide/directional_coupler`](../examples/03_si_waveguide/directional_coupler/) | `waveguide` | two-mode (supermode) model | workflow pending on main; feature-branch pilot reference PR #137; C1–C4 verdicts pending | — |
| 4 | [`04_inverse_design`](../examples/04_inverse_design/) | `openspace` + `--design` | 61-point reference sweep of the same objective | one-parameter adjoint optimisation: 393 s and 392 s on an RTX 3060 (job M04Q), [OK] | (in the folder: `case_d.py`) |
| 5 | [`05_solar_absorber`](../examples/05_solar_absorber/) | `pbc` + structure JSON | air-side TMM for no-disk stack; interior-resonance mesh study | Stage 1 error 3.6e-4 (EX05S1C); selected design at 1.25 nm: 849.255984 nm, A=0.990069; uniform CV_mesh FAIL, shift 25.362873 nm against 5 nm (X5C3025 → X5C4125); graded G1 FAIL, shift 14.674 nm against 2 nm and peak A change 0.034403 against 0.01 (X5G5 vs X5C4125); graded G2 FAIL, shifts 23.59, 8.31 and 6.36 nm against 5 nm per halving (X5G10 → X5G5 → X5G25 → X5G125); G2b pending; quick 5 nm, validate 1.25 nm; original selection VOID retained | [`registered/05_solar_absorber`](../examples/registered/05_solar_absorber/) |
| 6 | `06_oblique_incidence` | `pbc-oblique` | layered analytic reference | not written yet as a tutorial; see [`registered/03_bragg_mirror`](../examples/registered/03_bragg_mirror/) | — |
| 7 | [`07_structure_file`](../examples/07_structure_file/) | `openspace` | — (format tutorial) | structure-file format and the dimer example; no acceptance gate | — |

On the Yee grid, the curved surface in the particle, cylinder and disk examples is represented as a staircase. The resulting geometry error is a known limitation of the method.
**Inference** — Staircasing contributes to the sampled particle, cylinder and disk discrepancies. The individual comparisons leave its share of these discrepancies unresolved.
Body-fitted finite element and discontinuous Galerkin methods represent the curved surface directly. See [limitations §13](limitations.md#13-plasmonic-resonance-heights-linewidths-and-channel-balance-are-sensitive-to-the-grid).

## Registered runs not (yet) behind a tutorial

| Folder | What it records |
|---|---|
| [`registered/09_thermo_optic_phase_shifter`](../examples/registered/09_thermo_optic_phase_shifter/) | host mode-solver example |
| [`registered/11_waveguide_bend`](../examples/registered/11_waveguide_bend/) | host mode-solver example |
| [`registered/15_pillars_on_glass`](../examples/registered/15_pillars_on_glass/) | dielectric pillars on glass against RCWA (v2 gates pass, run 44293434105 and HPC job PV17; v1 red) |

## Settings: quick and validation

- **Quick setting**: a configuration for a short first run, with its command and checks listed below. It is usually
  the default of an example's `run.sh`; Example 1 instead uses the explicit case selector `a` for its quick check.
- **Validation setting**: a mode with additional configurations and registered checks. Examples 2 and 3 have runnable
  validation modes; Example 4 reserves `validate` for a pending pixel design and currently returns VOID without a run.
- A setting's name does not mean its result is accepted. Passing gates apply only to the recorded configuration and
  run; pending results, failed gates and unestablished convergence remain explicit.
- No single command runs every check of every example in both precisions. Each command runs only its listed cases.

Commands below are tutorial entry points; they forward to the registered scripts linked above (Example 4 uses its
own driver). Configuration details and retained evidence are in those example pages.

| # | Quick setting | Validation setting | Recorded status |
|---|---|---|---|
| 1 | `examples/01_mie_sphere/run.sh a`: visible dielectric case a, 140 cells per axis at 1 nm, `--nmax 30000` as an upper limit with the automatic shutoff | No validation mode: the script takes a case selector. Default `run.sh` selects mid-infrared case d (64 nm cells, shutoff level 1e-3, `--nmax 150000`); `run.sh abc` selects the visible cases and `run.sh abcd` all four. Each selected case has its own EXT/SCA tolerance. | Case a with automatic shutoff: 6 s (EX4M), 7.5 s (EX1D), 9.6 s (MDS2), all on RTX 3060. EX4M recorded 0.0318 % / 0.0233 % from Mie. The fixed 30000-step case has separate errors (EX1B). Default case d: 88.8 s, 0.42 % / 0.41 %, tolerance 0.9 % (EX1D). |
| 2 | `examples/02_periodic_cylinders/run.sh`: one run, 40 nm cells, CPML 7.68 µm, automatic shutoff; Q1 sanity bound, not C1 accuracy acceptance | `examples/02_periodic_cylinders/run.sh validate`: v3, C1–C3, three fixed-length runs, 40/20 nm cells and reverse test, CPML 1.92 µm. `run.sh validate-v4`: C1–C4, CPML 7.68 µm, longer fixed runs and an N versus 2N comparison. | Q1 setting: 302 s (MDS2), 4.1 % from RCWA (MDX3); shutoff gate S3 remains red. v3: C1–C3 pass, 2144 s on a Tesla V100 (PV12b), but run-length convergence is not established (X38). v4: TODO(gpu), no accepted result. |
| 3 | `examples/03_si_waveguide/run.sh`: one fp32 run, width 0.50 µm, W1–W5 | `examples/03_si_waveguide/run.sh validate`: five runs, widths 0.50/0.40 µm in fp32 + fp64 plus the h_sign reverse test, W1–W5 and E2 gated, E1 reported. `EX13_S1=1 examples/03_si_waveguide/run.sh validate` adds the exact-slab check S1 with one more fp64 run. | Quick: 32 s per run (H007, two standalone repeats). Validate: 191 s on an RTX 3060 (44261130236); with S1: 195 s on a Tesla V100, S1 3.0e-3 against a 1 % tolerance (X2). S1 is optional, not part of plain `validate`. |
| 4 | `examples/04_inverse_design/run.sh`: case D, one parameter, fp64 | `examples/04_inverse_design/run.sh validate`: reserved for the separate pixel design; exits 2 (VOID) without launching a simulation | Case D: [OK] against the 61-point sweep, 393 s (M04Q). Pixel design: no accepted result yet; validation is TODO(gpu). |

## Rules that apply to every row

- Every number in this table comes from a run whose id is given, or is marked `TODO(gpu)`.
- Tolerances are fixed before the run; a failed registration stays recorded as failed ("red stays red").
- Adding an example: take the next free number, write the tutorial page from
  [`docs/example_page_template.md`](example_page_template.md), put the registered run under `examples/registered/`,
  and add one row here. Number 6 remains reserved as shown. For Example 5, the [graded-grid record](notes/ex05_stage2_graded_z.md#measured-results) and the [registered run](../examples/registered/05_solar_absorber/README.md) retain the uniform CV_mesh failure, graded G1/G2 failures, and the separate historical global-maximum pass and interior-peak diagnostic failure.
