# Periodic scene, oblique incidence: `--scene pbc-oblique`

Bloch-periodic FDTD with a fixed in-plane wavevector. It computes reflection and transmission spectra of a
structure that is periodic in *x* and *y*, for a plane wave travelling towards +*z* at an angle. Plane-integrated fluxes
are used, so every diffraction order is included. (Coordinates: the same convention as every femtowave scene —
light along +z, periodic or transverse plane x–y.)

```sh
bin/femtowave      --scene pbc-oblique --nx 2 --ny 2 --nz 400 --layer 199.5 224.5 2.25 --taper 0.5 \
                   --deg 30 --lref 60 --pol s --steps 16000 --out slab_s30.dat
bin/femtowave_fp64 --scene pbc-oblique ...          # same flags, fp64
```

## How it works

* Complex fields. *x* and *y* are periodic with a Bloch phase: F(x + Lx) = F(x) e^{i kx Lx}, and the same in *y*.
  *z* has a CPML (cubic grading) with PEC behind it.
* The source is a soft current sheet on the plane z = `--src-z`, J(x, y) = pol · e^{i(kx x + ky y)} · g(t), with g a
  Gaussian-modulated sine that covers the band `--lmin` … `--lmax`. s polarisation: J ∥ ẑ × k̂_par (E perpendicular to
  the plane of incidence); p: J ∥ k̂_par.
* **k_par is fixed, so the vacuum angle depends on frequency**: sin θ = |k_par| c / ω. `--deg` sets the angle at the
  reference wavelength `--lref`. Each output row carries its own vacuum angle; −1 marks an evanescent row.
* Every run is done twice in one process: once in vacuum (normalisation and incident field) and once with the structure.
  R = −S_z[E₁−E₀, H₁−H₀](reflection plane) / S_z[E₀, H₀](transmission plane), and
  T = S_z[E₁, H₁](transmission plane) / S_z[E₀, H₀](transmission plane).
* DFT on the two planes, with an optional raised-cosine window over the last `--taper` fraction of the run. The window
  matters: the slowly decaying near-grazing content otherwise leaks into the spectrum, and with `--taper 0.5` the
  error against TMM drops from about 1e-3 to about 1e-6.

## Units and flags

Everything is in **cell units**: dx = dy = dz = 1 and c = 1. The time step is the Courant number, `--courant`
(default 0.5, must be below 1/√3). `--dx-nm` only labels the `lambda_nm` column of the output. An unknown flag is an
error. With `--direction -z` the driver prints the translated core command line (`[frame] ... core argv:`).

| flag | default | meaning |
|---|---|---|
| `--nx --ny --nz` | 4 4 400 | grid: one period in *x* and *y*, and the length along *z* |
| `--pml` | 30 | CPML cells at each *z* end; `--pml-smax` 3.2 is the peak conductivity |
| `--steps` | 8000 | time steps (see the energy section below: resonant structures need far more) |
| `--lmin --lmax --nf` | 40 100 61 | band in cells, and the number of frequencies (uniform in ω) |
| `--deg --lref --phi` | 0 60 0 | angle at the reference wavelength, and the azimuth of k_par, measured from +x towards +y |
| `--pol` | s | `s` or `p`, relative to the plane of incidence |
| `--taper` | 0 | DFT window fraction; 0.5 is what every validation below uses |
| `--tau-factor` | 6.75 | pulse length relative to the band |
| `--src-z --ref-z --trn-z` | pml+10, pml+20, Nz−pml−10 | source, reflection and transmission planes |
| `--layer z0 z1 eps` | — | a dielectric layer between the planes z0 and z1 (repeatable; later ones win) |
| `--sphere cx cy cz r eps` | — | a dielectric sphere, repeated in x and y by minimum image (repeatable) |
| `--out` | bloch_rt.dat | output file |
| `--monitor` | plane | `plane`: full-plane DFT (the reference; memory 2 × 4 × nf × Nx × Ny complex doubles). `orders`: DFT of the diffraction-order amplitudes (see *Monitors*). `order0`: the specular order only |
| `--order-margin` | 0 | `orders` only: also keep bins up to (1 + margin) × the band-edge transverse symbol |
| `--orders-all` | — | `orders` only: keep every bin (a test of the exact identity; gives the plane result) |
| `--direction` | +z | `+z` or `-z` (driver flag, before the scene flags). `-z` mirrors the problem in z: layers, spheres and the three planes are given in the user's coordinates and translated by the driver; `--polarization` is not accepted here (use `--pol s|p`) |

Output columns: `omega  lambda_cells  lambda_nm  theta_vac_deg  R  T  R+T  S_inc`.

The header: line 1 is `# femtowave pbc-oblique  kx=… ky=…  pol=…  S=…  grid …  steps …  dx_nm=…` (read by
`tools/o4gate.py`; its form does not change). Three comment lines follow it: k_par (with `--deg`, `--lref`, `--phi`),
the angle rule sin θ_vac = k_par / ω with −1 for evanescent rows, and the polarisation convention (s: E perpendicular
to the plane of incidence, source along ẑ × k̂_par; p: E in the plane, source along k̂_par). Then the column line. Every
reader skips `#` lines, so the extra lines change no parsed value. kx, ky and phi are in the solver frame (with
`--direction -z` the driver mirrors x; see the `[frame]` line).

**Comparing with TMM.** Each row is at its own angle, so a reference must be evaluated per row, at (ω_row, k_par), not
at the nominal `--deg`. `tools/o4gate.py dtmm` does that (the discrete TMM takes ω and k_par directly), judges only rows
with 0 ≤ θ_vac ≤ THMAX by their own column-4 angle (evanescent rows, −1, never), and refuses to judge (exit 2) when the
angle column is not sin θ = k_par/ω row by row, when `pol=` in the header differs from the polarisation asked for, or
when a judged row is evanescent on the lattice (only possible within a hair of grazing). `tools/tmm.py` is for normal
incidence and refuses a pbc-oblique file. `tools/test_o4gate_angles.py` (CI) checks all of this on synthetic files,
including a file computed at a fixed nominal angle, which must fail.
The [thin-film example](../examples/registered/02_thin_film_RTA/README.md#part-b--lossless-film-oblique-incidence)
shows the comparison and conservation commands. Its plot places dots on the rows in the specified angle intervals.
Use the printed wavelength, angle and incident flux columns to interpret the selected rows.

## Fixed-angle broadband spectra

A fixed-angle curve can be reconstructed from several `pbc-oblique` runs. Keep the
structure, discretization, frequency grid, polarization and azimuth identical across
the sweep. Use a fresh sweep directory so the input glob matches only this sweep.
For example, for a dielectric slab and s polarization:

```sh
python3 tools/oblique_fixed_angle.py plan --angles 0 20 40 --lmin 55 --lmax 70 \
    --nf 61 --pol s --phi 0 --max-dsin 0.07 --out-dir sweep_s -- \
    --nx 2 --ny 2 --nz 400 --steps 16000 --taper 0.5 --layer 199.5 224.5 2.25 > sweep_s.sh
bash -e sweep_s.sh
python3 tools/oblique_fixed_angle.py collect --angles 0 20 40 --out-dir curves_s \
    sweep_s/k_*/bloch_rt.dat
```

The planner prints shell commands. It uses `--lref` equal to the shortest wavelength
and places uniformly spaced `k_par` samples between zero and
`(2*pi/lmin) sin(theta_max)`. At the long-wave edge, where this grid is coarsest in
`sin(theta)`, it caps the spacing at the smaller of `--max-dsin` and
`(1 - sin(theta_max))/2`. This leaves room for a propagating upper bracket in vacuum,
even if higher-`k_par` runs contain evanescent rows elsewhere in the band. The planner
reports the cost as the number of runs, each with its own vacuum and structure pass.

At each common frequency the collector takes `k_target = omega sin(theta)` in cell
units and linearly interpolates R, T and R+T between its two neighboring `k_par`
samples. This is equivalent to interpolating in `sin(theta)` at that frequency.
A target within the wavevector-header rounding tolerance of a sampled node
uses the corresponding row directly. The output
`fixed_angle_<deg>.dat` contains `omega lambda_cells lambda_nm theta_vac_deg R T R+T`.
Its header records the interpolation order, coverage, wavevectors and contributing
rows per run. An unbracketed target or a bracket with an evanescent, grazing or
otherwise unusable sample gives `nan` in the power columns. The collector uses neither
frequency interpolation nor extrapolation across gaps. Incident flux is used to
screen unusable rows and is omitted from the fixed-angle output.

Linear interpolation has second-order error in the `k_par` spacing where the
powers are smooth at fixed frequency. Compare a sweep with a finer one near sharp
resonances, diffraction thresholds or the edge of propagation. Frequency sampling,
finite simulation time, and Yee-grid dispersion still affect the result. The
collector checks shared metadata and frequency grids. Geometry, source settings
and any other inputs absent from the spectrum header must be kept identical by
the caller. A single-run fixed-angle solver is not implemented.


## Monitors

`--monitor plane` (the default) keeps a running DFT of every lateral sample of the two planes; its output is the one
validated below. `--monitor orders` projects each plane field on the diffraction orders
q_mn = k_par + (2π m / Nx, 2π n / Ny) at the component's Yee position, then runs the DFT on the order amplitudes only.
Ex and Hy share their lateral positions, and so do Ey and Hx, so with every bin kept the plane flux equals the sum of the
order fluxes exactly (discrete Parseval); the option keeps the bins that propagate at the band edge on the Yee lattice,
2 sin(ω_max S/2)/S ≥ |(2 sin(qx/2), 2 sin(qy/2))|, and drops the evanescent ones. That is the only approximation: an
evanescent order carries no net flux in the homogeneous vacuum at the planes when only its decaying branch is present.
The memory per pass is 2 × 4 × nf × M complex doubles for M kept orders instead of 2 × 4 × nf × Nx × Ny. `orders` also
writes `<out stem>_orders.dat` with one row per frequency and order: `omega  m  n  theta_vac_deg  R_mn  T_mn` (angle from
sin θ = |q| / ω, −1 where |q| > ω; R and T in the main file are the sums). `order0` keeps only (0, 0): the specular
R and T, which equal the totals only when no other order propagates.

Host check (`tests/host/check_oblique_orders.py`, run by `.github/ci/cpu_checks.sh`, fp64 CPU build, a 12 × 10 × 120
sphere-on-slab lattice with three propagating orders): every bin vs plane 1.0e-14 (limit 1e-10); propagating orders vs
plane 5.2e-6 (limit 1e-4, also used against the discrete TMM); the reverse build (Bloch phase removed with
−kx) 2.3e-1, which exceeds the limit as expected. GPU measurements are pending.

## Scope (what it does not do)

* **Real, non-dispersive dielectrics only.** There is no Drude, Lorentz, CCPR or `--material-json` in this scene, and
  no absorption. Metals and lossy layers need the normal-incidence `--scene pbc`.
* A substrate that continues into the CPML has not been validated (the CPML is written for vacuum). Nothing refuses
  it at start-up, so keep every layer clear of the absorbing region.
* No auto-stop: the run length is `--steps`.
* It is a separate solver inside the same program (its own translation unit and its own build flags, the ones it was
  validated with: no `--use_fast_math`). It does not share the kernels, the monitors or the input format of
  `--scene pbc`.

## How it was checked

All thresholds were fixed before the run that judges them and were not loosened afterwards.

| check | result |
|---|---|
| GPU fp64 == CPU fp64 (same per-cell code, g++) | 1.0e-13 |
| Dielectric slab vs the exact discrete-lattice transfer matrix, fp32, tolerance 1e-4 | normal 1.8e-6; 30° s 3.4e-6, p 2.6e-6; 60° s 3.7e-5, p 4.2e-6 Reproduced through the `femtowave` driver. |
| Step doubling, 30° s | 3.1e-6 |
| Reverse test: Bloch phase in the x wrap scaled by 1.02 must fail (> 1e-2) | fails, 1.8e-2 |
| Reverse test: no DFT window must fail (> 1e-4) | fails, 4.4e-3 |
| Sphere lattice: azimuth 0° vs 90°, supercell vs single cell | 1.8e-7, 1.6e-7 |
| `femtowave --scene pbc-oblique` == the standalone solver, bit for bit (fp32: 5 cases; fp64: 2 cases) | identical |
| Outputs of the open-space and normal-incidence periodic scenes (10 cases, both precisions) | identical with and without this scene |

### Energy conservation on a diffracting lattice

Sphere lattice with diffraction (40 × 300 × 40 cells, sphere r = 12, ε = 4, on a slab; band 30–60 cells; 25° at 45),
lossless, so R + T must be 1. Tolerance 1e-3 for max |R+T−1| over θ ≤ 50°, fixed before the runs and never changed:

| steps | s | p | verdict |
|---|---|---|---|
| 20 000 | 7.2e-2 | 1.6e-1 | exceeded the tolerance |
| 80 000 | 1.4e-2 | 4.1e-2 | exceeded the tolerance |
| 160 000 | 1.4e-3 | — | s only, reported without a verdict |
| **640 000** | **7.0e-5** | **1.4e-4** | **both within tolerance** |

The error falls steadily with run length. It sits at the Rayleigh anomalies and guided-mode resonances of the lattice,
which ring for a very long time: a short run truncates them, and energy is not conserved in what was recorded. **So on a
resonant, diffracting lattice this scene needs of the order of 10^5–10^6 steps**, and there is no auto-stop to tell
you when it is enough. Check R + T on a lossless version of the structure before trusting a short run.

`tools/o4gate.py` is the judge used by all of these checks: `dtmm` (against the discrete TMM), `pair` (two runs),
`cons` (max |R+T−1|).

