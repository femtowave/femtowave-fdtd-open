# femtowave — GPU FDTD solver for Maxwell's equations

<p align="center">
  <img src="docs/assets/femtowave_logo.svg" alt="femtowave — GPU FDTD for electromagnetic simulation" width="560">
</p>

**femtowave** computes electromagnetic fields, optical spectra and scattering cross-sections with the
finite-difference time-domain (FDTD) method on NVIDIA GPUs (CUDA). One program covers isolated scatterers, periodic
structures at normal or oblique incidence and a straight strip waveguide, in fp32 and fp64. Dispersive materials
(Drude, pole-residue) are supported in the open-space and normal-incidence periodic scenes.

[Website](https://femtowave.org) · [Solvers](#solvers-and-what-they-are-for) · [Install](#install) · [Applications](#four-applications) ·
[User manual](docs/manual.md) · [Limitations](docs/limitations.md)

## Solvers and what they are for

femtowave v0 has four FDTD solvers (one program, selected with `--scene`) and three supporting tools.
● = the solver you run for that application · ○ = supporting role (mode launch, design loop or comparison)

| Solver | Computes | Nanoparticles & isolated scatterers | Periodic structures | Silicon photonics | Inverse design |
|:--|:--|:-:|:-:|:-:|:-:|
| **FDTD `openspace`** (GPU) | extinction, absorption and scattering efficiencies over a band; opt-in far-field cuts at one frequency | ● | | | ○ forward and adjoint field solves |
| **FDTD `pbc`** (GPU) | R and T at normal incidence, with A = 1 − R − T; objects on a glass substrate | | ● | | |
| **FDTD `pbc-oblique`** (GPU; also a CPU build) | R and T for lossless layers and periodic spheres at oblique incidence; incidence angle at each wavelength | | ● | | |
| **FDTD `waveguide`** (GPU) | one straight strip with a TE0-like launch, power flux and forward/backward mode amplitudes at monitor planes | | | ● | |
| **Mode solver** (host) | effective index and transverse profile of the strip launch mode | | | ○ | |
| **Adjoint optimiser** (Python, SciPy) | objective and gradient for the open-space design example; L-BFGS-B updates one permittivity value | | | | ● |
| **Reference tools** (Python) | Mie theory (including coated spheres), transfer matrix, RCWA and analytic slab mode | ○ Mie | ○ TMM, RCWA | ○ slab mode (wide strip) | |

### Feature progress

Progress applies to the feature scope shown. The v1 column shows progress in the development code: “implemented” or “in progress”. The periodic, oblique and waveguide scenes are previews in v0, with full releases planned for v1.

| Feature | v0 (current) | v1 progress |
|:--|:--|:--|
| Open-space scattering (`openspace`) | Main function | implemented |
| Normal-incidence periodic (`pbc`) | Preview for reflection and transmission | implemented |
| Oblique periodic with Bloch boundaries (`pbc-oblique`) | Preview with fixed in-plane wavevector | implemented |
| Oblique incidence in the shared `pbc` scene | Use `pbc-oblique` | in progress |
| Straight strip waveguide (`waveguide`) | Preview with mode launch and projection | implemented |
| Graded (non-uniform) grid | Open-space grading and periodic z grading | implemented |
| Lateral grading in `pbc` | Uniform x and y spacing | in progress |
| Automatic shutoff | Open-space field decay and normal-incidence periodic R/T and field decay | implemented |
| Temporal blocking | v1 feature (not in this repository) | measured for normal-incidence periodic and open space (performance table below); oblique and waveguide planned |
| Multi-GPU | Same-node support for open space and selected normal-incidence periodic runs | implemented |
| Dispersive materials (Drude/PLRC) | Drude in open space and normal-incidence periodic. PLRC in normal-incidence periodic | implemented |
| Mirror symmetry | Open-space PEC/PMC and selected normal-incidence periodic quarter cells | implemented |
| Structure files / JSON runs | Coverage varies by scene | implemented |
| Resolved geometry and material summaries for structure-file runs | Existing scene logs and run manifests | in progress |
| Monitors (flux, field, NTFF, modal) | Scene-specific flux and field outputs, opt-in open-space NTFF and waveguide modal monitors | implemented |
| Standing physics regression check | Individual physics checks | in progress |

What each FDTD scene accepts:

| | `openspace` | `pbc` | `pbc-oblique` | `waveguide` |
|:--|:--|:--|:--|:--|
| Geometry | built-in objects or a [structure file](docs/structure_file.md) | built-in cylinder or film, or a structure file; substrate layout: objects on glass | dielectric layers and periodic spheres (command-line flags) | one straight rectangular strip |
| Materials | one dispersive material (Drude or [pole-residue file](docs/materials.md)) plus up to three constant permittivities | one dispersive material plus up to two constant permittivities; substrate layout: one constant permittivity | constant real permittivity (lossless) | constant real core and cladding indices |
| Grid and boundaries | uniform or graded; CPML; PEC/PMC symmetry planes; opt-in subpixel smoothing for built-in spheres | uniform or graded in z; periodic in x and y; CPML in z | uniform; Bloch in x and y; CPML in z | uniform; CPML |
| Run length | automatic stop on field decay, or fixed | automatic stop on R/T change and field decay, or fixed | fixed `--steps` | fixed `--steps` |
| Several GPUs of one node | yes | yes (not the substrate layout) | no | no |
| JSON run files | yes | yes | no (command line) | yes |

Both builds, `bin/femtowave` (fp32) and `bin/femtowave_fp64`, contain all four scenes. GDS layouts convert to structure
files with `tools/gds_to_structure.py`. The JSON wrapper (`PYTHONPATH=python python3 -m femtowave.run`) writes a run
manifest with the settings and the solver's hash, and the source revision when you pass `--solver-revision`.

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
| gdstk (optional) | GDS import (`tools/gds_to_structure.py`) | |

No NVIDIA GPU? You can still build the CPU driver for oblique periodic films and run the host tools
([start without a GPU](docs/install.md#start-without-an-nvidia-gpu)).

## Install

```sh
git clone https://github.com/femtowave/femtowave-fdtd-open.git
cd femtowave-fdtd-open

# Python environment (once; activate it again in every new terminal; on Ubuntu: sudo apt install python3-venv)
python3 -m venv ~/femtowave-venv
source ~/femtowave-venv/bin/activate
python3 -m pip install numpy            # add matplotlib for plots, scipy for Example 4 and the coated-sphere check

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
examples/01_mie_sphere/run.sh a      # 40 nm glass sphere against Mie theory; 9.6 s on an RTX 3060; exit 0 = agreement
```

Without a GPU, the CPU check of an oblique thin film:

```sh
FW="$PWD/ci_bin/femtowave_cpu" OUT="$PWD/ci_bin/film_cpu" examples/registered/02_thin_film_RTA/run.sh b
```

It runs part b of the thin-film example (a lossless film at oblique incidence), writes three spectra to
`ci_bin/film_cpu/` and compares them with the transfer-matrix result; exit 0 means all six comparisons agree within 1e-4. Build the CPU driver first as described in
[start without a GPU](docs/install.md#start-without-an-nvidia-gpu).

## Your first simulations

```sh
# A dielectric sphere in open space: extinction, scattering and absorption efficiencies
bin/femtowave --scene openspace --nmax 30000 --object dielectric --grid-n 140 --nfreq 50 --radius-nm 40.0

# A periodic unit cell: reflection and transmission spectra in out/
bin/femtowave --scene pbc --dx-nm 20 --dy-nm 20 --dz-nm 20 --nfreq 500 --output-dir out/

# The same periodic cell split across four GPUs of one node
FDTD_PBC_DEVICES=4 bin/femtowave --scene pbc --dx-nm 20 --dy-nm 20 --dz-nm 20 --nfreq 500 --output-dir out4/
```

Read the final `[SHUTOFF]` line of each log: it says whether the fields decayed before the run stopped. To describe
your own structure, write a [structure file](docs/structure_file.md); the [user manual](docs/manual.md) gives a
template per scene with every default. The [JSON workflow](examples/01_mie_sphere/README.md#run) keeps the settings of each
run in a manifest.

## Four applications

### Nanoparticles and isolated scatterers

Use `--scene openspace` to see how a dielectric or metal particle scatters and absorbs light across a band. Start with a built-in sphere or describe a dimer, rod or coated sphere in a structure file. You get extinction, absorption and scattering efficiencies, normalised by the area of a circle with the reference radius. Multiply by that area to recover cross-sections. An optional far-field output gives angular cuts at one frequency. Metals use the built-in Drude model or one pole-residue material file. Curved surfaces are staircased on the grid, so for metals and narrow peaks compare finer cells, finer wavelength sampling and a longer run.

Start here: [examples/01_mie_sphere/README.md](examples/01_mie_sphere/README.md) — quick check: `examples/01_mie_sphere/run.sh a`  
Structure-file route: [examples/07_structure_file/README.md](examples/07_structure_file/README.md)

### Periodic structures

Use `--scene pbc` to compute normal-incidence spectra for a repeating cell, such as a metasurface, grating or thin film. You get reflection and transmission, with absorptance reported as the residual A = 1 − R − T. The substrate layout places objects of one constant permittivity on glass and reports total and specular R and T. A patterned plasmonic absorber or colour filter can use the experimental structure-file path with one dispersive material. For lossless dielectric layers or periodic spheres at oblique incidence, use `--scene pbc-oblique`. It reports total R and T, or the retained diffraction orders, with the angle at each wavelength, since the in-plane wavevector is fixed across the band. The run length is fixed; resonant or diffracting lattices need long runs ([oblique guide](docs/pbc_oblique.md)). Use a material file that covers your wavelength band ([materials](docs/materials.md)).

Start here: [examples/02_periodic_cylinders/README.md](examples/02_periodic_cylinders/README.md)  
Absorber example: [examples/05_solar_absorber/README.md](examples/05_solar_absorber/README.md)  
Thin films: [examples/registered/02_thin_film_RTA/README.md](examples/registered/02_thin_film_RTA/README.md) (part b runs on a CPU)

### Silicon photonics

In v0, `--scene waveguide` models one straight rectangular silicon strip with constant real core and cladding indices. The waveguide scene is limited to the straight strip; bends, couplers, ports and S-parameters are outside its scope. The examples include an oblique Bragg mirror and a host thermo-optic phase-shifter study ([examples index](docs/examples_index.md)). The host mode solver gives the effective index and cross-section of the TE0-like mode used for launch. At monitor planes along the strip, the FDTD run gives power flux and complex forward and backward amplitudes projected onto the launch mode. The tutorial compares the wide-strip propagation constant with the analytic slab result. Runs have a fixed length (`--steps`), and amplitudes are reported at five frequencies around the design wavelength.

Start here: [examples/03_si_waveguide/README.md](examples/03_si_waveguide/README.md)

### Inverse design

Use the Python adjoint optimiser with the fp64 `openspace` scene to tune the uniform relative permittivity of a dielectric box. The example maximises forward power through a target patch, normalised to the empty-box result. Forward and adjoint field solves give the objective and its gradient at each evaluation, and SciPy uses the gradient to update the permittivity within bounds. You get the evaluation history and the final design value, with a reference sweep for comparison. The example tunes one value; multi-parameter (pixel) designs are not yet part of v0.

Start here: [examples/04_inverse_design/README.md](examples/04_inverse_design/README.md)

## Examples

Each tutorial explains the setup, runs with one command and compares the result with an independent reference.


| Example | Scene | Compared with | Measured |
|:--|:--|:--|:--|
| [1. Mie sphere](examples/01_mie_sphere/README.md) | `openspace` | Mie theory | case a: extinction 0.032 %, scattering 0.023 % of the largest Mie efficiency |
| [2. Periodic cylinders](examples/02_periodic_cylinders/README.md) and [thin film](examples/registered/02_thin_film_RTA/README.md) | `pbc`, `pbc-oblique` | RCWA; transfer matrix | cylinders: R/T within 4.16 % of RCWA; film, normal incidence at 20 nm cells: R and T within 9.8e-4 (absolute) of the transfer matrix |
| [3. Silicon strip waveguide](examples/03_si_waveguide/README.md) | `waveguide` | exact slab mode | wide-strip propagation constant within 3.0e-3 (relative; 8.0 µm strip, fp64) |
| [4. Inverse design](examples/04_inverse_design/README.md) | `openspace` + adjoint | 61-point reference sweep | permittivity within 5.24e-4 of the reference optimum |
| [5. Solar absorber](examples/05_solar_absorber/README.md) | `pbc` + structure file | transfer matrix (planar stack) | planar stack within 3.6e-4 in absorptance |
| [7. Structure files](examples/07_structure_file/README.md) | `openspace` + structure file | Mie theory (spheres) | dimer, rod and coated-sphere inputs |

All examples, run times and records: [examples index](docs/examples_index.md).

## Performance

fp32, whole-loop throughput in million cell updates per second (MCUPS). Revisions, settings and logs of the v0 runs:
[performance record](docs/performance_record.md).

| Workload | Hardware | v0 (this repository) | v1 time blocking (preview, not in this repository) |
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

**v0 (current):** open-space scattering is the main function; periodic, oblique and waveguide scenes are available as previews. **v1 (planned January 2027):** these scenes as full releases, plus temporal blocking and conformal FDTD for curved metal surfaces (such as silver and gold particles). **v2 (planned):** inverse design — gradient-based (adjoint) geometry design and inverse dispersion design. **v3 (exploratory):** a discontinuous Galerkin time-domain (DGTD) solver that takes body-fitted shape meshes as input.

Current limits: multi-GPU runs use the GPUs of one node and exclude some option combinations; the built-in silver model
is a single-pole Drude model, so use a material file for published optical constants. Validate each geometry and material
over your wavelength range; see [the full limitations](docs/limitations.md).

## Cite, contribute, contact

- Cite femtowave with [CITATION.cff](CITATION.cff).
- Contributions are welcome: [CONTRIBUTING.md](CONTRIBUTING.md).
- Questions and collaborations: [femtowave250@gmail.com](mailto:femtowave250@gmail.com).

---

[Changelog](CHANGELOG.md) · [Apache-2.0 license](LICENSE) · Copyright (c) 2026 femtowave
