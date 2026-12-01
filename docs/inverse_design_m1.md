# M1 design note: density gradient for a dielectric design region (open-space scene)

Status: design, 2026-11-05 (roadmap milestone M1). No solver change in
this document. The gates in section 7 are registered here, before any implementation run; the implementation PRs
copy them unchanged and report against them. Any change to a gate is posted on the PR before the run it applies to.

## 1. What M1 delivers

One gradient, checked: for a frequency-domain objective J of the fields at a set of monitor samples, the derivative
of J with respect to the permittivity of every Yee sample inside a design region, from one forward run and one
adjoint run, in the open-space scene (`--scene openspace`), for a lossless dielectric region (M1). The pieces:

| piece | where | what |
| --- | --- | --- |
| design material | solver | a Yee sample whose eps is its own value, not one of the eight table materials |
| region DFT | solver | DFT of Ex, Ey, Ez over an index box, at the design frequencies only, written to a file |
| current sources | solver | a list of E samples driven by currents whose DFT at the design frequencies is prescribed |
| adjoint driver | Python | eps(rho) map, objective, adjoint amplitudes, gradient, the checks of section 7 |

Everything is opt-in behind one new option (`--design FILE`). Without it the solver runs as today, byte for byte
(gate G0).

## 2. Why these pieces and not others

- **Per-sample eps, not more table materials.** The material table has eight slots and is read from constant memory
  by the field-update kernels. A density design needs a different eps at every sample. The existing mechanism for
  "this sample is updated by another kernel" is the Drude flag: the non-dispersive update kernels skip a sample whose
  material has the flag set, and list kernels update those samples (`k_update_E*_drude*`). The design material
  reuses that flag with its own model id, so the three non-dispersive kernels are not edited; a new list kernel
  updates the design samples with per-sample coefficients. The Drude list kernels keep running over the Drude lists
  only.
- **Eps at Yee sample positions, not per cell.** Material assignment samples membership at each E component's own
  position (`docs/structure_file.md`, "Membership is sampled at each E component's Yee position"). The design region
  keeps that rule: three eps maps, one per E component, each on that component's index box. A coarser voxel density
  (one rho per cell, or a filtered and projected field) is a linear map onto these three maps; the chain rule for it
  runs on the host (roadmap, Architecture). This is also what M2 needs: pole-parameter gradients are sums over the
  same samples with the same DFT fields.
- **Region DFT from the volume monitor.** `FDTD_VOLMON` already accumulates Ex, Ez, Ey over an index box at every
  monitor frequency (`k_accum_volume`), in fp64 accumulators in both builds. M1 adds a region monitor with a frequency
  subset (K design frequencies out of `nfreq`), a file output, and more than one region per run (the design region
  and the objective's monitor samples). The existing `FDTD_VOLMON` kernel is not changed.
- **Sources as a list of samples.** "Points and planes" are both lists of E samples; a plane is a region with one
  degenerate extent. One source kernel serves the adjoint run and, later, dipole sources for the display application.
- **Frequency-domain adjoint, no stored history** (roadmap, Adjoint 1). The objective is a function of the DFT fields
  at the monitor samples; the adjoint run is an ordinary forward run with a different source.

## 3. Interface

```sh
bin/femtowave --scene openspace <nmax> <scene> <gridN> <nfreq> [radius_nm ...] [--structure FILE] --design design.json
```

`design.json` (index boxes in the solver's `(i, k, j)` = `(x, z, y)` indices, 1-based, inclusive; the Python package
converts a box in nm about the domain centre with `femtowave.design.GridInfo.box_nm`):

```json
{
  "version": 1,
  "frequencies_nm": [500, 600],
  "regions": [
    { "name": "design", "i": [41, 61], "k": [46, 56], "j": [41, 61], "dft_out": "design_dft.bin" },
    { "name": "probe",  "i": [50, 52], "k": [50, 52], "j": [70, 72], "dft_out": "probe_dft.bin" }
  ],
  "design": { "region": "design", "eps_map": "eps.bin", "eps_bounds": [1.0, 12.0] },
  "sources": "sources.bin",
  "plane_wave": true
}
```

- `frequencies_nm`: design wavelengths; each is snapped to the nearest entry of the monitor's frequency table (two
  requests on one entry are refused) and the snapped value is printed and written to the output files. The DFT is
  the monitor's own running DFT, `sum_{n=1}^{nmax} E^(n) exp(-i omega n dt)` with `E^(n)` the field after the update
  of step n (`design_region.hpp` restates it; `k_phase_step` advances the phase before the accumulators of a step
  run), so the region values are consistent with the flux-box spectra of the same run.
- `regions`: index boxes shared by the three components; sample `(i, k, j)` of a component is its own Yee sample at
  those indices. Each region writes one file with Ex, Ez, Ey at every sample of the box for the K frequencies
  (complex128, `(i, k, j)` C order, frequency fastest; header: magic `FWDFTREG`, version, box, K, steps run, dx, dy,
  dz, dt, the centre indices, the snapped wavelengths, omega, the table indices). A region must lie strictly inside
  the total-field box (its faces excluded); otherwise the run is refused with the indices it needs. File paths are
  relative to the design file's directory.
- `design.eps_map`: three float64 arrays (Ex, Ez, Ey over the design region's box, `(i, k, j)` C order; magic
  `FWEPSMAP`) of relative permittivity, each value within `eps_bounds` (refused otherwise; `eps_bounds[0] >= 1`). Every sample of the region becomes a design sample with these values. The
  structure file still defines everything outside the region; an object of the structure that reaches into the
  region is overridden there (the count of overridden samples is printed on the `[DESIGN]` line). Without `eps_map` the region
  keeps the structure's materials and only its DFT is written (a forward run of a fixed structure).
- `sources` (magic `FWSRCLST`): a list of E samples (component 0 = Ex, 1 = Ez, 2 = Ey; i, k, j) with K complex
  weights `B_pk` each, and K shared basis signals `phi_k[n]`, n = 0..nmax (n = 0 unused). The solver adds to each
  listed sample, after every E update of step n, `-cb_s * s_p(n)` with `cb_s` the sample's own update coefficient
  (`dt / (eps0 eps_s)`: a soft current source in the Yee sense) and `s_p(n) = Re sum_k B_pk phi_k[n]`. The host
  (`femtowave.design.write_sources`) takes `phi_k[n] = w[n] exp(+i omega_k n dt)` with the forward pulse's Gaussian
  window `w`, plus the window itself as a real basis function, and solves the (2K + 1) x (2K + 1) real system that
  makes the running DFT of `s_p` equal the requested K amplitudes exactly **and the time sum of `s_p` zero**
  (`tests/host/test_design_files.py` checks both against the C++ model of the kernel's sum). The time sum matters: a
  current with a net time integral leaves a charge on its Yee edge that nothing removes, and the static field it
  leaves adds a spurious term to every running DFT over a finite window (measured in the first M1-b run: the
  adjoint run's energy settled at a constant instead of decaying and the gradient came out 0.4-1.5 % low). Sources
  on Drude or passive-interface samples, in the CPML or outside the field arrays are refused in M1. A source file
  must cover the run: nsteps = nmax + 1.
- Design runs require a uniform grid, one slab on one GPU, and the default
  direction and polarization. The design CLI refuses `FDTD_SYM_X`, `FDTD_SYM_Y`,
  `FDTD_SUBPIXEL`, `FDTD_PASSIVE_HARMONIC`, `FDTD_INCIDENT_DIR`, `FDTD_OPEN_FUSED`,
  `FDTD_RERUN_AT` and `FDTD_VOLMON=vol`. The controls for slabs, devices and grid
  grading are `FDTD_OPEN_DOMAINS`, `FDTD_OPEN_DEVICES` and `FDTD_NU_FINE_NM`.
  The adjoint run sets `"plane_wave": false` to zero the TF/SF incident pulse.
  The solver flags the resulting flux-box spectra as unusable.

## 4. Solver changes (M1-a), file by file

- `src/design_region.hpp` (new, host only): the JSON reader, index boxes, file formats, the refusals, and the host
  model of the source signal and the DFT convention (unit-testable without a GPU, `.github/ci/design_checks.sh`).
- `src/scene_openspace.cu`: (1) material model `MODEL_DESIGN` in one table slot with the Drude flag set; the list
  builder puts design samples in `designE{x,z,y}List` with per-sample `ca`, `cb` (ca = 1 in M1; both are kept so the
  lossy and dispersive cases of M2 use the same arrays); (2) `k_update_E{x,z,y}_design`: the non-dispersive update
  with per-sample coefficients, launched where the Drude list kernels are launched, no CPML terms (the region is
  outside the CPML by refusal); (3) `k_accum_region`: `k_accum_volume` with a frequency-index list; (4) `k_add_sources`
  after the E updates and after the TF/SF corrections (both are additive and the sources lie off the TF/SF faces); (5) output of the region files at the end of the run; (6) the
  `--design` option and the refusals. No existing kernel is edited. The byte-identity of the existing paths is a
  gate (G0), not an assumption: the launch sequence of a run without `--design` must be the one of `main`.
  Host validation runs `design_checks.sh`. G0 uses the existing build and acceptance fixtures.
- `python/femtowave/design.py` (new): writes `design.json`, eps maps and source files; reads region files;
  `tests/host/design_files.cpp` + `tests/host/test_design_files.py` (`.github/ci/design_checks.sh`) check the two
  sides against each other without a GPU.

## 5. Host side (M1-b)

`python/femtowave/adjoint.py`:

1. `eps_from_rho(rho, eps_bg, eps_fill)`: `eps = eps_bg + rho * (eps_fill - eps_bg)` at each design sample (M1: rho is
   given directly at the samples; the filter and projection of the roadmap's design rules 1-2 are a later PR and sit
   in front of this function).
2. Forward run with the design map: J and `dJ/dE*` at the probe samples (M1 objective for the checks:
   `J = sum_k sum_p |E_p(omega_k)|^2` over the probe region; a user objective is any differentiable function of the
   probe DFT values).
3. Adjoint run: sources at the probe samples with amplitudes `conj(dJ/dE_p*)` times the constant of item 4; no plane
   wave; the design-region DFT of this run is `E_adj`.
4. Gradient per design sample c and frequency k:

   `dJ/d eps_c = Re[ C(omega_k) * E_adj,c(omega_k) * E_fwd,c(omega_k) ]`, summed over k,

   with `C` collecting the factors of the discrete scheme: the numerical frequency
   `omega~ = (2/dt) sin(omega dt / 2)` of the leap-frog time step, eps0, the half-step offset between the current
   sample and the E sample, and the source normalisation `cb_s`. `C` is derived from the discrete update equations in
   the implementation PR and written there **before** the first finite-difference run; it is not fitted to the
   finite differences afterwards. If rung 2 then fails, the derivation is wrong and the result is red.
5. The checks of section 7, as one script with a fixed seed, printing one `[OK]`/`[FAIL]` line per gate.

Reciprocity (roadmap ladder rung 5) is used twice: as a gate of the source machinery (G3) and as the justification for
running the adjoint system with the forward solver (reciprocal materials and the stretched-coordinate CPML give a
reciprocal discrete system on a uniform grid; G3 measures it rather than assuming it, and a graded grid is refused in
M1 until its own reciprocity check is run).

## 6. What M1 does not do

Lossy or dispersive design materials (M2: per-sample pole weights on the same lists), filters and projections,
flux-box or far-field objectives (their adjoint sources are currents on the box faces; the source list already
accepts them, the host formulas come with M1-c) and the periodic scenes (M3 uses `pbc`).
Multi-device design runs are future work after the scalar and gradient checks pass.

## 7. Registered gates (copied unchanged into the implementation PRs)

Machine: one GPU, CUDA 12.6 production build (`tools/build_v1.sh`) and the fp64 build. The case for G4-G6:
`gridN` 100, `dx` 4 nm, dielectric background 1, design region 20 x 20 x 10 samples per component centred in the
total-field box, `eps_bounds [1, 2.25]`, initial rho uniform random in [0.3, 0.7] with seed 20261105, probe region
3 x 3 x 3 samples 120 nm from the centre along +y, two design wavelengths (500 and 600 nm), plane-wave forward run,
`nmax` such that the total E energy at the last step is below 1e-8 of its peak (printed; a run that does not reach it
is VOID, not red).

| gate | what | threshold |
| --- | --- | --- |
| G0 byte identity | the fast acceptance tier (`tools/verify.sh`, 4 cases) and the 7 open-space cases of the release validation, fp32 and fp64, without `--design`, against the same build of `main` | byte-identical spectra, `probe_timeseries.csv` included |
| G0s speed | the same 7 cases, pair runs interleaved, median of 5 | NEW/OLD >= 0.99 with the same-binary control within 1 %; a control above 1 % voids the measurement |
| G1 design path = table path | design region filled with the structure's own eps (the sphere's value inside the sphere, 1 outside) vs the run without `--design`, fp64 build | max relative difference of the flux-box spectra <= 1e-10; fp32 build reported, registered <= 1e-5 |
| G2 region DFT = flux-box DFT | a one-layer region on the +z flux-box face with all `nfreq` frequencies selected vs the `Exeff_c` accumulator (the existing `FDTD_VOLMON=face` comparison) | byte-identical |
| G3 reciprocity | unit source at sample p, DFT at q, and the reverse, same component, vacuum, fp64, 6 pairs | relative difference <= 1e-6 |
| G3d dipole | one Ex source in vacuum vs the analytic field of a point dipole with the same current, at 10 samples 20 cells away, 500 nm | relative error <= 3 % (discretisation at 20 cells per wavelength; inferred bound, this is the first measurement) |
| G4 rung 2, fp64 | adjoint gradient vs central finite differences of J in eps at 20 random design samples (seed above), h = 1e-3 | `max_c |g_adj - g_fd| / max_c |g_fd| <= 1e-3`; FD validity: the same with h/2 differs from h by <= 2e-4 of `max|g_fd|`, otherwise VOID; `max|g_fd|` must exceed 1e-6 * J / eps_fill, otherwise VOID (an all-zero gradient never passes) |
| G4f rung 2, fp32 | the same with the production build | reported; registered <= 1e-2 |
| G5 rung 3 | directional derivative along one random direction over all design samples, fp64, h = 1e-3 and 5e-4 | relative error <= 1e-3; FD validity as G4 |
| G6 teeth | each must turn G4 red: adjoint source sign flipped; Ex and Ey maps swapped in the gradient; `omega` instead of `omega~` in C; gradient set to zero | each reported as bitten (G4 red) or not bitten (then G6 is red) |

### 7a. Amendment to G4f and G6 (maintainer ruling, 2026-11-07, made after the first timed runs)

This amendment was ruled by the maintainer after the M1-b runs on PR #80 had been seen; it is not a pre-registered
change. The rows above stay as registered and their results stay on the record (PR #80): G4f as registered is VOID
under its own FD-validity clause (the fp32 finite differences with h and h/2 differ by far more than 2e-4 of
`max|g_fd|`), and G6 as registered is red (tooth (c) not bitten). No tolerance is changed. The verdicts for M1-b come
from a new run made after this amendment; numbers from the earlier runs are not reused as verdicts.

| gate | what | threshold |
| --- | --- | --- |
| G4f' rung 2, fp32 | the fp32 production-build adjoint gradient vs the fp64 central finite differences of G4 (same case, same 20 samples, same h; the FD validity and the scale check are those of G4) | `max_c |g_adj,fp32 - g_fd,fp64| / max_c |g_fd,fp64| <= 1e-2` |
| G6' teeth | teeth (a) adjoint source sign flipped, (b) Ex and Ey maps swapped, (c') half-step phase `exp(-i omega dt/2)` of the adjoint source with the wrong sign, (d) gradient set to zero; each must turn G4 red | each reported as bitten or not bitten; G6' is red if any of (a), (b), (c'), (d) is not bitten |

Tooth (c) (`omega` instead of `omega~` in C) is still computed and reported with its relative error, but it does not
count: at the registered `dx` 4 nm the two frequencies differ by a factor `(sin x / x)^2` with `x = omega dt / 2`,
which the script prints, and that difference is below the 1e-3 tolerance, so this case cannot show the tooth either
way. Testing (c) needs a coarser case; that would be a new registered case, not part of M1-b.

Speed of the design path itself is reported (us/step with and without the region monitor and the design kernel), not
gated in M1; its gate comes with M4.

## 8. Order of work

1. M1-a solver PR: sections 3-4, gates G0-G3d.
2. M1-b host PR: section 5, gates G4-G6 (they run on the M1-a binary).
3. M1-c: flux-box objective (adjoint currents on the box faces) and the first design loop (anti-reflection layer,
   ladder rung 6), each with its own registered gates. Design and gates: [`inverse_design_m1c.md`](inverse_design_m1c.md).
