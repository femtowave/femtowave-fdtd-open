# Waveguide scene: `--scene waveguide` (feature F2: mode injection)

A dielectric waveguide along +z, fed by one of its own guided modes, launched in one direction only. This is the
first piece of femtowave's silicon-photonics solver. The mode comes from the host mode solver
(`src/mode_solver.hpp`, [`mode_solver.md`](mode_solver.md)). F3 (port monitors and S-parameters) and F4 (general
geometry from the structure file) build on it.

```sh
femtowave --scene waveguide [flags]          # builds made with -DFDTD_SCENE_WITH_WG (see "Build" below)
g++ -O2 -std=c++17 -x c++ -I src src/scene_waveguide.cu -o wg && ./wg [flags]     # CPU, fp64, standalone
```

## What it does

* **Grid.** A 3-D Yee grid in cell units (dx = dy = dz = 1, c = 1, dt = S, the Courant number). The transverse
  positions are identical to those of the mode solver.
* **Boundaries.** CPML (κ = 1, α = 0, cubic grading) on all six faces, PEC behind it.
* **Structure** (this version). A z-invariant rectangular strip, n_core in n_clad, centred in the cross-section.
  Permittivity is sampled at every component's own position, mirror-symmetric about the centre node; a sample lying
  exactly on an interface takes the mean permittivity (the rule of examples 7–11). General shapes are F4.
* **Mode injection, total-field / scattered-field on one plane (k = ks).**
  - The TE0 mode of the same cross-section (the highest x-polarised mode) is solved with k̃0 = (2/S) sin(k0 S / 2),
    the k0 the leapfrog update sees. Its β then satisfies (2) sin(β/2) = √K2.
  - So E_t(k) = e_t e^{−iβk}, H_t(k+½) = h_t e^{−iβ(k+½)} is an **exact** solution of the discrete update at the
    design frequency.
  - The time signal comes from an auxiliary 1-D line whose permittivity K2/k̃0² gives it the same discrete wavenumber.
    The incident fields enter only through the four z differences across the source plane.
  - At the design frequency nothing reaches the region upstream of the plane. Away from it, the injected profile and
    the line's dispersion are those of the design frequency, and some power leaks; it is reported (below).
* **Monitors.** A running DFT on chosen planes, at five frequencies (design ±2 %, ±5 %), of the tangential E on the
  plane and the tangential H half a cell on either side. Per plane and frequency, the output file gives:
  - the flux P = ½ Re Σ E × conj(H̄), with H̄ the mean of the two H planes;
  - the forward / backward amplitudes a± of the injected mode, from A = C(E, mode) = a₊ + a₋ and
    B̄ = C(mode, H̄) = (a₊ − a₋) cos(β/2). These are exact for that mode at the design frequency.
  - the incident amplitude A_inc (the line at the source plane).

## Flags (cell units unless stated)

| flag | default | meaning |
|---|---|---|
| `--dx-um` | 0.02 | cell size in µm (labels lengths given in µm) |
| `--lambda-um` | 1.55 | design wavelength |
| `--wg-width-um`, `--wg-height-um` | 0.50, 0.22 | the strip |
| `--n-core`, `--n-clad` | 3.48, 1.444 | real, constant indices (model inputs) |
| `--nx --ny --nz` | 120 100 230 | grid |
| `--pml`, `--pml-smax` | 12, 2.2 | CPML cells per face and peak σ (in 1 / time) |
| `--courant` | 0.5 | S, below 1/√3 |
| `--steps` | 10000 | time steps |
| `--bandwidth` | 0.05 | 1/e half width of the pulse's field spectrum, relative to the design frequency |
| `--src-k` | 50 | source plane (E-plane index); total field for k ≥ src-k |
| `--mon-k` | 30,80,180 | monitor planes (comma-separated); the first must lie upstream of the source |
| `--out` | waveguide.dat | output file |

`--direction` and `--polarization` are refused: this scene runs along +z and selects TE0 itself. An unknown flag
is an error.

## Verification (CPU, fp64; `.github/ci/wg_scene_checks.sh`)

The registered case: 20 nm cells, λ0 = 1.55 µm (77.5 cells), a 0.50 × 0.22 µm strip (25 × 11 cells), n 3.48 in
1.444, a 120 × 100 × 230 grid, CPML 12, S = 0.5, 10000 steps. Planes: upstream 30, source 50, downstream 80 and 180.
Judged by `tools/wg_gate.py` at the design frequency. The tolerances were fixed before the scene was written.

| gate | tolerance (CPU fp64) | measured |
|---|---|---|
| W1 unidirectional: \|P(upstream)\| / P_inc | 1e-4 | **7.9e-8** |
| W2 mode purity downstream: \|a₊\|² cos(β/2) / P − 1 | 1e-4 | 1.7e-6 |
| W3 phase velocity: β from the phase between planes 80 and 180 vs the predicted discrete β (relative) | 1e-6 | 1.1e-7 |
| W4 normalisation: \|a₊\|² / \|A_inc\|² − 1 | 1e-4 | 4.3e-7 |
| W5 lossless straight guide: \|a₊(180)\| / \|a₊(80)\| − 1 | 1e-5 | 2.7e-7 |

The mode itself: n_eff = 2.46324 (β = 0.199703 rad/cell), residual 9.7e-14, x-polarised fraction 0.98, wall fraction 2.3e-6.

**Reverse tests**: each must make its gate fail, and does.

| deliberate error (`FDTD_WG_BUG`, test only) | gate | measured |
|---|---|---|
| `e_only`: the H correction left out (a source of E only, which radiates both ways) | W1 | 0.25 |
| `h_sign`: the incident H negated (the wave is launched backwards) | W1 | 1.0 |
| `k0_plain`: the mode solved with k0 instead of k̃0 | W3 | 1.1e-4 |
| `psi_slab`: the CPML psi slab one cell too narrow | Data rows must change | TODO(gpu) |

**Reported, not gated:**
- Power upstream of the source away from the design frequency: 5.0e-5 / 4.6e-5 at −2 % / +2 %, and 3.2e-4 / 2.8e-4 at −5 % / +5 %. This is the price of injecting one frequency's profile; it grows with the detuning.
- Backward amplitude of the mode seen at plane 80, i.e. the end-CPML reflection: \|a₋\|² / \|a₊\|² = 6.5e-10.
- Speed of the CPU build: 28 Mcell-steps/s per core, with four runs in parallel; 16 min per run. GPU speed: TODO(gpu).

## GPU validation plan (written before any GPU run)

Build as in "Build" below, then run the registered case with the fp64 and the fp32 binary:

```sh
bin/femtowave_fp64 --scene waveguide --out wg64.dat && python3 tools/wg_gate.py wg64.dat
bin/femtowave      --scene waveguide --out wg32.dat && python3 tools/wg_gate.py wg32.dat --profile gpu32
for b in e_only:W1 h_sign:W1 k0_plain:W3; do FDTD_WG_BUG=${b%%:*} bin/femtowave_fp64 --scene waveguide --out r.dat; \
    python3 tools/wg_gate.py r.dat --expect-fail ${b#*:}; done
```

| check | tolerance |
|---|---|
| GPU fp64 vs this CPU fp64 run: every number of the output file | relative 1e-10 |
| GPU fp64: W1–W5 | the CPU tolerances above |
| GPU fp32: W1, W2, W3, W4, W5 | 1e-4, 1e-4, 1e-5, 1e-4, 1e-4 (`--profile gpu32`) |
| reverse tests on the GPU | each must fail its gate |
| existing scenes | the maintainers' usual bit-identity and speed gates against `main` |

Speed: Mcell-steps/s of the time loop (printed) is reported, not gated, in this first version.

## Build

Nothing in the existing build changes. Existing scenes are untouched: no existing kernel or scene file is edited.
The driver `src/fdtd.cu` gets a host-only dispatch block that is compiled in only with `-DFDTD_SCENE_WITH_WG`.
To build the scene into `bin/femtowave`, `tools/build_v1.sh` needs these additions (proposed in the PR; the build
script is maintainer-owned):

```sh
WG32="-O3 $ARCH -std=c++17 -DFDTD_USE_FLOAT -DFDTD_SCENE_NO_MAIN -I src"
WG64="-O3 $ARCH -std=c++17 -DFDTD_SCENE_NO_MAIN -I src"
$CUDA/bin/nvcc $WG32 -c -o obj/wg.o   src/scene_waveguide.cu        # [1/3], next to bloch.o
$CUDA/bin/nvcc $WG64 -c -o obj/wg64.o src/scene_waveguide.cu        # [2/3]
# driver: add -DFDTD_SCENE_WITH_WG to the two driver compiles, and obj/wg.o (obj/wg64.o) to the two link lines
```

Like `pbc-oblique`, it is compiled without `--use_fast_math`.

## What it does not do yet

* Geometry other than one straight strip (F4).
* Broadband exact injection: the profile is the design frequency's mode. The leakage at ±2 % and ±5 % is reported
  in the table above.
* Ports and S-parameters, and power-conservation bookkeeping (F3).
* Dispersive or absorbing materials (F5 for Si / SiO2 dispersion).
* Several GPUs, CUDA graphs, any speed work. The GPU path copies the DFT phase factors to the device every step.
  That is simple, not fast; the speed of this scene is not yet a claim.
