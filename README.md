# femtowave — GPU FDTD solver for Maxwell's equations

<p align="center">
  <img src="docs/assets/femtowave_logo.svg" alt="femtowave — GPU FDTD for electromagnetic simulation" width="560">
</p>

**femtowave** computes electromagnetic fields, optical spectra and scattering cross-sections with the
finite-difference time-domain (FDTD) method on NVIDIA GPUs (CUDA). One program covers isolated scatterers, periodic
structures at normal or oblique incidence and strip waveguides, with dispersive materials, in fp32 and fp64.

[Website](https://femtowave.org) · [Install](#install) · [Examples](#examples) · [User manual](docs/manual.md) ·
[Limitations](docs/limitations.md)

## Features (v0)

| Area | What femtowave v0 does | How you use it |
|:--|:--|:--|
| Isolated scatterers | Extinction, scattering and absorption cross-sections; near-to-far-field patterns | `--scene openspace` |
| Periodic structures, normal incidence | Reflection, transmission and absorption spectra; field maps; objects on a glass substrate | `--scene pbc` |
| Periodic structures, oblique incidence | Plane flux, selected diffraction orders or specular-only power; lossless dielectrics | `--scene pbc-oblique` |
| Strip waveguides | Mode launch; power and forward/backward mode amplitudes at monitor planes | `--scene waveguide` |
| Materials | Constant permittivity, Drude, and single- or multi-pole pole-residue models (Lorentz terms as pole pairs) | [material JSON files](docs/materials.md) |
| Geometry | Spheres, ellipsoids, boxes, cylinders, extruded polygons, vias, repeated objects, layers, GDS import | [structure JSON files](docs/structure_file.md) |
| Grids | Uniform; graded in open space; graded z in periodic runs; opt-in dielectric subpixel smoothing | command-line options |
| Boundaries | CPML absorbing layers, periodic and Bloch boundaries, PEC/PMC symmetry planes | command-line options |
| Sources | Plane waves along an axis, oblique plane waves on periodic cells, exact discrete plane wave in open space, guided mode | per scene |
| Run control | Automatic stop when the fields have decayed; fixed step counts when you want them | `--auto-shutoff` (open space), `--auto-stop-enabled` (periodic), `--nmax` |
| Precision | fp32 for production runs, fp64 for reference runs, from one source tree | `bin/femtowave`, `bin/femtowave_fp64` |
| Several GPUs | One periodic grid split across the GPUs of one node | `FDTD_PBC_DEVICES=N` |
| Python | JSON run files (validate, resolve, run, inspect); adjoint optimisation of a scalar design in open space | [`python/femtowave`](docs/sim_input.md) |
| Host tools | CPU mode solver; Mie, transfer-matrix and RCWA reference tools; plotting | `tools/` |

## Requirements

| You need | For | Tested with |
|:--|:--|:--|
| Linux with bash (on Windows: WSL2 with Ubuntu) | everything | WSL2 Ubuntu; Linux on Tesla V100 nodes |
| NVIDIA GPU and driver | running the CUDA programs | GeForce RTX 3060 (`sm_86`), Tesla V100 (`sm_70`) |
| CUDA toolkit 12.x with cuBLAS | building | CUDA 12.6 |
| C++17 compiler (g++) | building | g++ 9 and newer |
| Python 3.10 or newer with NumPy | JSON runs and example checks | |
| Matplotlib (optional) | plots | |
| SciPy (optional) | Example 4 optimiser, coated-sphere comparison, host analytic checks | |

No NVIDIA GPU? You can still build the CPU driver for oblique periodic films and run the host tools
([start without a GPU](docs/install.md#start-without-an-nvidia-gpu)).

## Install

```sh
git clone https://github.com/femtowave/femtowave-fdtd-open.git
cd femtowave-fdtd-open

# Python environment (once; activate it again in every new terminal)
python3 -m venv ~/femtowave-venv
source ~/femtowave-venv/bin/activate
python3 -m pip install numpy matplotlib scipy

# Build (about 8 minutes on an RTX 3060 machine; ends with "Build complete")
bash tools/preflight.sh cuda && tools/build_v1.sh
```

The build assumes CUDA in `/usr/local/cuda-12.6` and an RTX 30-series GPU. For another toolkit path or GPU, set two
variables before building:

| Your GPU | Set before `tools/build_v1.sh` |
|:--|:--|
| RTX 30 series (e.g. RTX 3060) | nothing (default `ARCH=-arch=sm_86`) |
| Tesla V100 | `export CUDA=/usr/local/cuda ARCH=-arch=sm_70` |
| Other NVIDIA cards | `export ARCH=-arch=sm_XY` with the card's compute capability (untested) |

The build writes three programs:

| Program | Use it for |
|:--|:--|
| `bin/femtowave` | normal work (fp32 fields, all scenes) |
| `bin/femtowave_fp64` | fp64 reference runs, Example 4 |
| `bin/femtowave_fp64_open` | fp64 open space for the checking tools |

Clusters with environment modules, plotting on another machine and troubleshooting:
[installation guide](docs/install.md).

## Check the installation

```sh
bash tools/preflight.sh gpu          # the driver sees an NVIDIA GPU
examples/01_mie_sphere/run.sh a      # glass sphere against Mie theory; 9.6 s on an RTX 3060; exit 0 = agreement
```

Without a GPU, the CPU check of an oblique thin film:

```sh
FW="$PWD/ci_bin/femtowave_cpu" OUT="$PWD/ci_bin/film_cpu" examples/registered/02_thin_film_RTA/run.sh b
```

It writes three spectra to `ci_bin/film_cpu/` and compares them with the transfer-matrix result; exit 0 means all six
comparisons agree within 1e-4. Build the CPU driver first as described in
[start without a GPU](docs/install.md#start-without-an-nvidia-gpu).

## Your first simulations

```sh
# A dielectric sphere in open space: extinction, scattering and absorption spectra
bin/femtowave --scene openspace --nmax 30000 --object dielectric --grid-n 140 --nfreq 50 --radius-nm 40.0

# A periodic unit cell: reflection and transmission spectra in out/
bin/femtowave --scene pbc --dx-nm 20 --dy-nm 20 --dz-nm 20 --nfreq 500 --output-dir out/

# The same periodic cell split across four GPUs of one node
FDTD_PBC_DEVICES=4 bin/femtowave --scene pbc --dx-nm 20 --dy-nm 20 --dz-nm 20 --nfreq 500 --output-dir out4/
```

Read the final `[SHUTOFF]` line of each log: it says whether the fields decayed before the run stopped. To describe
your own structure, write a [structure file](docs/structure_file.md); the [user manual](docs/manual.md) gives a
template per scene with every default. The [JSON workflow](examples/01_mie_sphere/README.md#run) records the solver
revision and settings with each run.

## Examples

Each tutorial explains the setup, runs with one command and compares the result with an independent reference.

| Example | Scene | Compared with | Measured |
|:--|:--|:--|:--|
| [1. Mie sphere](examples/01_mie_sphere/README.md) | `openspace` | Mie theory | case a: extinction 0.032 %, scattering 0.023 % of the largest Mie efficiency |
| [2. Periodic cylinders](examples/02_periodic_cylinders/README.md) and [thin film](examples/registered/02_thin_film_RTA/README.md) | `pbc`, `pbc-oblique` | RCWA; transfer matrix | cylinders: R/T within 4.16 % of RCWA; film: R and T within 9.8e-4 of the transfer matrix |
| [3. Silicon strip waveguide](examples/03_si_waveguide/README.md) | `waveguide` | exact slab mode | propagation constant within 3.0e-3 (8.0 µm strip, fp64) |
| [4. Inverse design](examples/04_inverse_design/README.md) | `openspace` + adjoint | 61-point reference sweep | permittivity within 5.24e-4 of the reference optimum |
| [5. Solar absorber](examples/05_solar_absorber/README.md) | `pbc` + structure file | transfer matrix (planar stack) | planar stack within 3.6e-4 in absorptance |
| [7. Structure files](examples/07_structure_file/README.md) | `openspace` + structure file | Mie theory (spheres) | dimer, rod and coated-sphere inputs |

All examples, run times and records: [examples index](docs/examples_index.md).

## Performance

fp32, whole-loop throughput in million cell updates per second (MCUPS). Revisions, settings and logs of the v0 runs:
[performance record](docs/performance_record.md).

| Workload | Hardware | v0 (this repository) | v1 time blocking (preview) |
|:--|:--|--:|--:|
| Periodic Drude cylinder, 350 × 350 × 332 cells, 20 nm | 1 × GeForce RTX 3060 | **4,029.0** | 6,848.7 (×1.70) |
| Open-space dielectric sphere, 480 × 480 × 480 cells | 1 × Tesla V100-PCIe | **5,591** | 6,922 (×1.24) |
| Periodic Drude cylinder, 350 × 350 × 332 cells, 20 nm | 1 × Tesla V100-PCIe 32 GB | **8,751.7** | 11,970.5 (×1.37) |
| same | 2 × Tesla V100-PCIe 32 GB | **15,886.2** | 20,767.2 (×1.31) |
| same | 4 × Tesla V100-PCIe 32 GB | **27,889.6** | 32,323.4 (×1.16) |
| Periodic Drude cylinder, 583 × 583 × 412 cells, 12 nm | 4 × Tesla V100-PCIe 32 GB | **29,335.5** | 38,761.8 (×1.32) |

Values in MCUPS. The v1 column was measured in the same jobs as the v0 column and is shown as a preview; time blocking
is not part of this repository.

## Documentation

| Page | What it covers |
|:--|:--|
| [Installation](docs/install.md) | requirements, build, checks, clusters, troubleshooting |
| [User manual](docs/manual.md) | scenes, templates with defaults, outputs, common errors |
| [Structure files](docs/structure_file.md) and [materials](docs/materials.md) | geometry and material JSON formats |
| [Oblique incidence](docs/pbc_oblique.md) and [waveguides](docs/waveguide.md) | the `pbc-oblique` and `waveguide` scenes |
| [Option reference](docs/reference.md) | every command-line option and environment variable |
| [Validation](docs/validation.md) and [methodology](docs/methodology.md) | comparisons, references and how speed is measured |
| [Technical notes](docs/technical_notes.md) | performance conditions, multi-GPU design, fast paths |
| [Limitations](docs/limitations.md) | known gaps to read before relying on results |

## Status

**v0 (preview); v1 is in progress.** v0 is free for everyone under Apache-2.0. The next release, v1, adds the
dispersion-model fitting engine and time-blocking acceleration (first for the periodic and open-space scenes; the
oblique-periodic and waveguide scenes are planned), available after registration: free for academic and non-profit
research, with a paid licence for commercial use. They are not part of this repository.

Current limits: multi-GPU runs use the GPUs of one node and exclude some option combinations; the built-in silver model
is a single-pole fit, so use a material file for published optical constants. Validate each geometry and material
over your wavelength range; see [the full limitations](docs/limitations.md).

## Cite, contribute, contact

- Cite femtowave with [CITATION.cff](CITATION.cff).
- Contributions are welcome: [CONTRIBUTING.md](CONTRIBUTING.md).
- Questions, collaborations and large-scale simulations: [femtowave250@gmail.com](mailto:femtowave250@gmail.com).

---

[Changelog](CHANGELOG.md) · [Apache-2.0 license](LICENSE) · Copyright (c) 2026 femtowave
