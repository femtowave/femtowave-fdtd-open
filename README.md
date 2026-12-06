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

| Solver | Computes | Nanoparticles & scatterers | Metasurfaces, gratings & thin films | Plasmonic absorbers | Silicon photonics & inverse design |
|:--|:--|:-:|:-:|:-:|:-:|
| **FDTD `openspace`** (GPU) | extinction, absorption and scattering efficiencies over a band; opt-in far-field pattern at one frequency | ● | | | ○ field solves of the design example |
| **FDTD `pbc`** (GPU) | R and T of a periodic cell at normal incidence, A = 1 − R − T; opt-in field slices; objects on a glass substrate | | ● | ● | |
| **FDTD `pbc-oblique`** (GPU; also a CPU build) | R and T at oblique incidence for lossless layers and periodic spheres; total or order-resolved | | ● | | |
| **FDTD `waveguide`** (GPU) | one straight strip: TE0 launch, power flux and forward/backward TE0 amplitudes at monitor planes | | | | ● |
| **Mode solver** (host) | effective index and profile of the strip mode used for the launch | | | | ○ |
| **Adjoint optimiser** (Python, SciPy) | objective and gradient for an open-space design region; L-BFGS-B updates (example: one permittivity value) | | | | ● |
| **Reference tools** (Python) | Mie (also coated spheres), transfer matrix, RCWA, analytic slab mode | ○ Mie | ○ TMM, RCWA | ○ TMM (planar stack) | ○ slab mode (wide strip) |

### Feature progress

Progress applies to the feature scope shown. “Done” means that implementation has merged. The periodic, oblique and waveguide scenes are previews in v0, with full releases planned for v1.

| Feature | v0 (current) | v1 progress |
|:--|:--|:--|
| Open-space scattering (`openspace`) | Main function | done |
| Normal-incidence periodic (`pbc`) | Preview for reflection and transmission | done |
| Oblique periodic with Bloch boundaries (`pbc-oblique`) | Preview with fixed in-plane wavevector | done |
| Oblique incidence in the shared `pbc` scene | Use `pbc-oblique` | in progress |
| Straight strip waveguide (`waveguide`) | Preview with mode launch and projection | done |
| Graded (non-uniform) grid | Open-space grading and periodic z grading | done |
| Lateral grading in `pbc` | Uniform x and y spacing | in progress |
| Automatic shutoff | Open-space field decay and normal-incidence periodic R/T and field decay | done |
| Temporal blocking | v1 feature (not in this repository) | measured for normal-incidence periodic and open space (performance table below); oblique and waveguide planned |
| Multi-GPU | Same-node support for open space and selected normal-incidence periodic runs | done |
| Dispersive materials (Drude/PLRC) | Drude in open space and normal-incidence periodic. PLRC in normal-incidence periodic | done |
| Mirror symmetry | Open-space PEC/PMC and selected normal-incidence periodic quarter cells | done |
| Structure files / JSON runs | Coverage varies by scene | done |
| Resolved geometry and material summaries for structure-file runs | Existing scene logs and run manifests | validated, awaiting merge |
| Monitors (flux, field, NTFF, modal) | Scene-specific flux and field outputs, opt-in open-space NTFF and waveguide modal monitors | done |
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

*You want to know how strongly a particle (dielectric or metal; a sphere, a dimer, a rod, a coated sphere) scatters and
absorbs light across a band.*

- **Set up:** `--scene openspace`; the particle from a built-in object or a [structure file](docs/structure_file.md);
  a metal from the built-in Drude model or one pole-residue material file.
- **You get:** extinction, absorption and scattering efficiencies over the band (multiply by the geometric cross-section
  for cross-sections); with `FDTD_FARFIELD`, the far-field scattering pattern at one frequency.
- **Start here:** `examples/01_mie_sphere/run.sh a` (glass sphere against Mie theory), then
  [Example 1](examples/01_mie_sphere/README.md) and [Example 7](examples/07_structure_file/README.md) (dimer, rod,
  coated sphere).
- **Good to know:** curved surfaces are staircased on the Yee grid. For metals and narrow resonances, compare finer
  cells, finer wavelength sampling and a longer run before relying on a peak.

### Metasurfaces, gratings and thin films

*You want the reflection, transmission and absorption of a structure that repeats in a plane: a film stack, a particle
array, pillars on glass.*

- **Set up:** `--scene pbc` for normal incidence (one unit cell; dispersive materials allowed; the substrate layout puts
  objects of one constant permittivity on glass). `--scene pbc-oblique` for oblique incidence on lossless dielectric
  layers or periodic spheres: set the angle with `--deg` at the reference wavelength `--lref`.
- **You get:** R and T spectra and A = 1 − R − T; opt-in field slices at one frequency; on the substrate layout, total
  and specular R and T; at oblique incidence, total R and T or the retained diffraction orders, with the angle per
  wavelength.
- **Start here:** [Example 2](examples/02_periodic_cylinders/README.md) (doped-silicon cylinders, compared with RCWA)
  and the [thin-film example](examples/registered/02_thin_film_RTA/README.md) (compared with the transfer matrix; part b
  runs on a CPU).
- **Good to know:** one `pbc-oblique` run fixes the in-plane wavevector, so the angle changes across the band; its run
  length is fixed, and resonant or diffracting lattices need long runs ([oblique guide](docs/pbc_oblique.md)).

### Plasmonic absorbers

*You want a metal–insulator–metal absorber, a perfect absorber or a colour filter and its absorption resonance.*

- **Set up:** `--scene pbc` with a structure file (for example a disk, a dielectric spacer and a mirror), one
  pole-residue material file for the metal and constant permittivities for the dielectrics.
- **You get:** absorptance spectra A = 1 − R − T, resonance positions, and opt-in field slices to inspect the fields
  near a resonance.
- **Start here:** [Example 5](examples/05_solar_absorber/README.md) (gold disk absorber, with a planar-stack check
  against the transfer matrix).
- **Good to know:** metal edges are staircased, so the resonance position depends on the cell size; refine the grid
  and run longer until the peak settles. Use a material file that covers your wavelength band
  ([materials](docs/materials.md) lists which files have been used in runs).

### Silicon photonics and inverse design

*You want to launch the guided mode of a silicon strip and follow its power, or let an optimiser tune a design region
for an objective.*

- **Set up:** `--scene waveguide` (strip width and height, core and cladding indices, design wavelength); the host mode
  solver supplies the TE0 launch. For design: the adjoint loop in `python/femtowave` with an open-space design region
  (fp64 build, SciPy).
- **You get:** power flux and forward/backward TE0 amplitudes at monitor planes, at five frequencies around the design
  wavelength; for design, the objective and its gradient at every evaluation and the final design value.
- **Start here:** [Example 3](examples/03_si_waveguide/README.md) (silicon strip; the wide-strip limit is compared with the
  exact slab mode) and [Example 4](examples/04_inverse_design/README.md) (one permittivity value tuned to raise the
  power through a target window, checked against a reference sweep).
- **Good to know:** v0 has one straight strip with a TE0 launch; bends, couplers, ports and S-parameters are not in v0.
  The design example tunes one value in open space; multi-parameter designs are in development.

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

**v0 (current):** open-space scattering is the main function; periodic, oblique and waveguide scenes are available as previews. **v1 (planned January 2027):** these scenes as full releases, plus temporal blocking.

Current limits: multi-GPU runs use the GPUs of one node and exclude some option combinations; the built-in silver model
is a single-pole Drude model, so use a material file for published optical constants. Validate each geometry and material
over your wavelength range; see [the full limitations](docs/limitations.md).

## Cite, contribute, contact

- Cite femtowave with [CITATION.cff](CITATION.cff).
- Contributions are welcome: [CONTRIBUTING.md](CONTRIBUTING.md).
- Questions, collaborations and large-scale simulations: [femtowave250@gmail.com](mailto:femtowave250@gmail.com).

---

[Changelog](CHANGELOG.md) · [Apache-2.0 license](LICENSE) · Copyright (c) 2026 femtowave
