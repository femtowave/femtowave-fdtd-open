# Waveguide eigenmode solver (feature F1, host only)

`src/mode_solver.hpp` computes the guided modes of a dielectric waveguide cross-section: 1-D slab modes (TE and TM)
and 2-D modes of strips, ribs or any other cross-section given as ε(x, y). It runs on the host (no CUDA, no GPU) and
returns the effective index and the field profiles. It is the first of the silicon-photonics features. F2 (mode
injection into a new `--scene waveguide`) and F3 (mode-overlap monitors) will use it; nothing in the existing
scenes includes it.

## What it solves

Light propagates along +z, fields ∝ exp(−iβz), with real, isotropic, non-magnetic ε (lossless). The cross-section is
discretised on the transverse Yee layout the waveguide scene will use:

| component | position (cells) | ε used |
|---|---|---|
| Ex, Hy | (i + ½, j) | ε at (i + ½, j) |
| Ey, Hx | (i, j + ½) | ε at (i, j + ½) |
| Ez | (i, j) | ε at (i, j) |
| Hz | (i + ½, j + ½) | — |

The eigenproblem is built from the discrete curl operators themselves (forward differences U from E to H, backward
differences V = −Uᵀ from H to E):

```
K2 [Ex Ey]ᵀ = P Q [Ex Ey]ᵀ,   β [Ex Ey]ᵀ = P [Hx Hy]ᵀ,   β [Hx Hy]ᵀ = Q [Ex Ey]ᵀ,   K2 = β²

P = (1/k0) [ −Ux εz⁻¹ Vy            k0² + Ux εz⁻¹ Vx ]      Q = (1/k0) [ Vx Uy              −(k0² εy + Vx Ux) ]
           [ −(k0² + Uy εz⁻¹ Vy)    Uy εz⁻¹ Vx      ]                 [ k0² εx + Vy Uy     −Vy Ux            ]
```

The derivation is in the header. Two consequences:

* **A mode is an exact eigenmode of the grid.** The FDTD scene that injects it (F2) uses the same operators, so a
  mode launched on the grid is the grid's own mode, not an approximation of the continuous one.
* **Discrete power orthogonality is exact.** P R⁻¹ and R Q are symmetric (R = [[0, 1], [−1, 0]]), so
  Σ (E_i × H_j)_z dx dy = 0 for any two modes with different K2, to round-off, on any grid.

**Along z and in time.** K2 is the square of the grid's longitudinal operator. On a Yee grid along z with step dz,
the physical β follows from (2/dz) sin(β dz / 2) = √K2 (`beta_from_K2`). The time step enters through
k0 → (2 / (c dt)) sin(k0 c dt / 2) (`k0_fdtd`). With dz = 0 and the plain k0, K2 is the semi-discrete β².

**Boundaries.** The edges of the domain are PEC walls: the tangential E and Ez are zero on x = 0 and y = 0, and the
fields are zero beyond the last sample. Optionally y is periodic. Guided modes decay into the cladding, so the walls
only matter when a mode's tail reaches them. Every mode reports `wall_fraction`: its share of Σ|E_t|² (2-D) or Σf²
(1-D) within 10 % of the domain size of a wall. A mode near cutoff has a large one. It is still found and returned,
but its n_eff depends on the domain size, so enlarge the domain until `wall_fraction` is small. Example from the
development runs: the TM4 mode of a 1 µm slab (analytic n_eff 1.44583) comes out at 1.44779 with 2 µm of cladding,
`wall_fraction` 0.17.

**Material sampling.** ε is a point value at each component's position. Shapes use half-open intervals [x0, x1), as
in `pbc-oblique`. The waveguide scene (F2) has to sample ε at the same points with the same rule, or the injected
mode is no longer the grid's eigenmode.

**Algorithms.** 1-D: the TE and TM operators are symmetric tridiagonal (TM after scaling by √εx). Eigenvalues come
from Sturm-sequence bisection, eigenvectors from inverse iteration. 2-D: shift-invert Arnoldi on P Q − σ, with
σ just above k0² max ε, so the modes with the largest β are found first. The banded matrix is assembled by probing
the matrix-free operator; it is factorised by banded LU with partial pivoting, and the Hessenberg eigenvalues come
from Francis double-shift QR. Each 2-D mode reports its residual |A x − K2 x| / (|K2| |x|). The Krylov space is
enlarged and the solve repeated (up to twice) if a residual is above `tol`.

**Cost.** The band is about 4·Ny unknowns wide (6·Ny with periodic y), so put the longer side of the domain along x.
Memory is about 2·Nx·Ny × 3 × (4·Ny) × 8 bytes. Measured: a 128 × 96 grid (24 576 unknowns), one mode, took 3.7 s and 233 MB
(peak resident memory) on one CPU core of the development container.

## Interface

```cpp
#include "mode_solver.hpp"
namespace M = fdtd::mode;

// 1-D slab: eps(x) sampled at nodes and half nodes
M::SlabEps s = M::sample_slab(N, dx, [](double x) { return ...; });
std::vector<M::Mode1D> te = M::slab_modes(M::Pol::TE, s, dx, k0, nmodes /*, dz */);
// Mode1D: K2, beta, neff, wall_fraction, f (TE: Ey at x = i dx; TM: Hy at (i + 1/2) dx; unit norm)

// 2-D cross-section: eps(x, y) sampled at the Ex, Ey, Ez positions
M::Grid2D g = M::sample_grid(Nx, Ny, dx, dy, /*periodic_y=*/false, [](double x, double y) { return ...; });
M::ModeOptions o; o.nmodes = 4; o.dz = 0;
std::vector<M::Mode2D> modes = M::strip_modes(g, k0, o);
// Mode2D: K2, beta, neff, residual, fx (x-polarised fraction), wall_fraction,
//         ex, ey, hx, hy (index i * Ny + j, at their own positions), ez_im, hz_im (Ez = i ez_im, Hz = i hz_im)
// fields normalised to sum (Ex Hy - Ey Hx) dx dy / 2 = 1, largest transverse E entry positive
double p = M::cross_power(g, modes[0], modes[1]);   // 0 to round-off for different modes
```

Units are whatever length unit dx, dy and 1/k0 share.

## Verification (no GPU needed)

`.github/ci/wg_checks.sh` builds and runs `tests/unit/mode_solver_test.cc`, then three reverse builds. The gates
and tolerances were fixed before the solver was written. The test inputs are λ0 = 1.55, n_core 3.48, n_clad 1.444,
lengths in µm; they are test inputs, not material data. Results from the CI container (g++ 13, `-O2`; clang 18 gives
the same verdicts), 4.5 s in total:

| gate | what | tolerance | measured |
|---|---|---|---|
| G1 | 1-D K2 vs an independent shooting recurrence on the same samples (matrix re-typed in the test); TE, TM; d = 0.22 and 1.0; edges on nodes and between nodes; an asymmetric two-layer stack | \|ΔK2\|/K2 ≤ 1e-10 | ≤ 5.4e-14 |
| G2 | 1-D vs the continuous symmetric-slab dispersion relation, d = 0.22, dx = 20 / 10 / 5 / 2.5 nm | TE0 order in [1.8, 2.2]; TM0 order ≥ 0.8; \|Δn\| at 2.5 nm: TE0 ≤ 3e-4, TM0 ≤ 3e-3 | TE0: order 2.000, 6.4e-5; TM0: order 2.000, 6.3e-5 |
| G2 | d = 1.0 at dx = 5 nm: guided-mode count and n_eff | count = analytic; \|Δn\| ≤ 3e-3 | 5 = 5 (TE and TM); 3.8e-4 (TE), 2.0e-3 (TM, the TM4 mode near cutoff, `wall_fraction` 0.17) |
| G3 | orthogonality: 1-D TE (unit norm), 1-D TM (weight 1/εx) | ≤ 1e-10 | 1.2e-14, 1.0e-14 |
| G3 | 2-D power orthogonality, four modes of a 1.0 × 0.24 strip | ≤ 1e-8 | 1.0e-15 |
| G4 | 2-D solver on a slab (uniform in y, periodic y) vs the 1-D solver, same x samples; three geometries | \|ΔK2\|/K2 ≤ 1e-9; field profiles ≤ 1e-6 | ≤ 8.6e-15; ≤ 1.0e-14 |
| G5 | 2-D strip 0.48 × 0.24 in cladding, domain 1.28 × 0.96, dx = dy = 40 / 20 / 10 nm, fundamental mode | n_clad < n_eff < n_core; x-polarised ≥ 0.8; order in [0.8, 3.0]; \|n(10) − n(20)\| ≤ 5e-3 | n_eff 2.50381 / 2.48940 / 2.48573; x-polarised 0.98; order 1.97; 3.7e-3 |
| — | every 2-D eigen-residual | ≤ 1e-8 | ≤ 1.4e-12 |
| G6 | `k0_fdtd`, `beta_from_K2`: limits at steps of 1e-3, exact inverses | 1e-6; 1e-12 | 6.9e-7; ≤ 3.6e-16 |
| — | Hessenberg QR on a known spectrum (8 real eigenvalues and a complex pair); banded assembly vs the matrix-free operator | 1e-9; 1e-12 | 7.1e-15; 3.5e-15 |

**Reverse tests** (each must make the test exit 1): εz replaced by εx in P (3 gates fail); εz replaced by εx in the
1-D TM operator (4 gates fail); εy replaced by εx in Q (2 gates fail).

**What the reverse tests taught (recorded, not hidden).** In the first version all three reverse builds passed:
the gates could not see them. Two reasons:
1. With slab edges on nodes, the node and half-node samples select the same cells, so a half-cell sampling error
   changes nothing.
2. A half-cell shift of one sample set mirrors a symmetric slab, and a mirror image has the same eigenvalues.

Even then, an error that only *translates* the structure (εy sampled at the εx positions in TE, where εy is the only ε
that enters) leaves every eigenvalue unchanged. So geometries were added: edges between nodes, and an asymmetric
two-layer stack. G4 also compares field profiles, since a translation shows only in where the field sits. The
tolerances of the existing gates did not change. The added geometries use the same tolerances, and the profile gate's
tolerance (1e-6) was fixed before its first run.

**What this does not establish.**
* The continuous accuracy of 2-D modes: there is no analytic reference for a strip. G5 shows convergence, not the
  limit.
* Anything about absorbing or dispersive materials (not supported), anisotropy, or bends.
* That the waveguide scene samples ε the same way: that is F2's gate.

## GPU validation plan

F1 is host-only: it adds new files (`src/mode_solver.hpp`, the test, the CI script, this page) and changes no
existing file. No existing source includes the header, so the CUDA build and the three existing scenes are unchanged.
What the maintainer can confirm:

1. `git diff --stat origin/main...feature/mode-solver` lists only new files.
2. `CUDA=/usr/local/cuda tools/build_v1.sh` builds as before (the cuda-build job does this).
3. Add `- run: .github/ci/wg_checks.sh` to the `cpu-physics` job of `.github/workflows/ci.yml` (a workflow change
   this PR does not make itself).

No GPU run, no speed note: nothing that runs on the GPU changes. The GPU gates for injecting these modes belong to F2.
