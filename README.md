# femtowave FDTD — a GPU FDTD (finite-difference time-domain) solver for Maxwell's equations

<p align="center">
  <img src="docs/assets/femtowave_logo.svg" alt="femtowave — GPU FDTD for electromagnetic simulation" width="560">
</p>

> Measurements apply to the revisions and workloads in the linked records.

<p align="center">Periodic structures · isolated scatterers · waveguides · one or several GPUs</p>

**femtowave** solves Maxwell's equations with CUDA finite-difference time-domain (FDTD) simulation. It computes electromagnetic fields, optical spectra and scattering cross-sections on NVIDIA GPUs.

## Quick start

1. [Install the prerequisites and get the source](docs/install.md).
2. [Build from the repository root](docs/install.md#3-build).
3. [Run Example 1 from JSON](examples/01_mie_sphere/README.md#run) for the complete mid-infrared sphere walkthrough (case d), or [run the short visible-band sphere check](docs/install.md#44-additional-visible-band-glass-sphere-check-from-the-shell-case-a) (case a).
4. For case d, [read the result](examples/01_mie_sphere/README.md#result) for the stop reason and the comparison with Mie theory.

### Start without an NVIDIA GPU

On Linux or WSL2, [build the CPU thin-film driver](docs/install.md#start-without-an-nvidia-gpu) and run part b from the repository root:

```sh
FW="$PWD/ci_bin/femtowave_cpu" OUT="$PWD/ci_bin/film_cpu" examples/registered/02_thin_film_RTA/run.sh b
```

Expect three `b_*.dat` spectra in `ci_bin/film_cpu/` and six comparison summaries from `o4gate.py dtmm` and `cons`. Exit 0 means all six checks met the registered `1e-4` limit on the angle-selected rows. CUDA-binary FDTD runs (including both sphere cases, normal-periodic film part a and waveguide propagation) need an NVIDIA GPU. The thin-film CPU build exercises `pbc-oblique`. The host mode solver, JSON Validate/Resolve, analytic references and replotting also run on the CPU.

## Four tutorials, measured

Labels such as registration v1 or v2, `tools/build_v1.sh` and the version-1 input schema are internal version names, not
release versions; the release is v0.

Run the commands from the repository root after building femtowave. Order, status and run ids of all examples, including the solar absorber and structure-file examples: [docs/examples_index.md](docs/examples_index.md).

### 1. Mie sphere

Illuminate an isolated dielectric sphere in `openspace` and read its extinction, scattering and absorption efficiencies.

**Visible-band case a results.** The glass-sphere quick setting: automatic shutoff stopped at step 7168 of the 30000-step cap; job MDS2 recorded 9.6 s on an RTX 3060. For this stopping setting, job EX1B recorded maximum extinction and scattering discrepancies of 0.032 % and 0.023 %, respectively, normalized by the largest exact Mie efficiency for each observable. Separate fixed-length setting: with `--auto-shutoff 0` and all 30000 steps, jobs EX1B and 443 recorded extinction 0.023 % (2.3e-4) and scattering 0.021 %. The registered comparison bounds remain 3 % for each observable.

**Run.** [Case-d JSON workflow](examples/01_mie_sphere/README.md#run) · [Visible-band glass-sphere check](examples/01_mie_sphere/README.md#without-the-json-wrapper)

### 2. Thin film and periodic cylinders: reflection, transmission, absorption

Read reflection, transmission and absorption for a thin film and a periodic array of doped-silicon cylinders. Both use `pbc` at normal incidence. The film tutorial also uses `pbc-oblique`.

**Measured result.** For the normal-incidence film at 20 nm spacing, maximum R and T errors against TMM were 9.5e-4 and 9.8e-4 (job 420). At 40 nm spacing, the cylinder quick setting checks the Q1 sanity bound. Job MDX3 measured a maximum R/T difference of 4.1% against RCWA. The S3 run-length gate failed (job MDS2, recorded at revision 8921f5d). With the open v0 build on an RTX 3060, the quick setting stopped at step 78,300 of 160,000 after 528 s (internal release walk RW80M). The [registered checks](examples/registered/14_doped_si_cylinders/README.md) also retain the failures of registrations v1 and v2 and the reference harmonic-convergence failure.

**Run.** `examples/registered/02_thin_film_RTA/run.sh` · [Thin-film tutorial](examples/registered/02_thin_film_RTA/README.md)  
**Run.** `examples/02_periodic_cylinders/run.sh` · [Periodic cylinders tutorial](examples/02_periodic_cylinders/README.md)

### 3. Silicon strip waveguide

Launch a guided mode through a single silicon strip at 1.55 µm in the `waveguide` scene. The directional-coupler tutorial is planned.

**Measured result.** The strip quick setting ran in 32 s on an RTX 3060 (job H007). In a separate fp64 run on an 8.0 µm-wide strip (the slab limit), the relative propagation-constant error against the exact slab mode was 3.0e-3 (job X2).

**Run.** `examples/03_si_waveguide/run.sh` · [Silicon waveguide tutorial](examples/03_si_waveguide/README.md) · [Directional coupler tutorial](examples/03_si_waveguide/directional_coupler/README.md) (planned)

### 4. Inverse design

Maximise normalised target-patch power using adjoint optimisation in open space. The quick setting varies one uniform relative permittivity of a dielectric box; its objective is the power through the target patch divided by the empty-box power through the same patch. A pixel design has historical checks, which failed or returned VOID; its current registration is pending.

**Measured result.** The quick setting passed against the 61-point X5 reference sweep and ran in 393 s on an RTX 3060 (job M04Q). The recorded pixel-design checks failed or returned VOID, and the pixel validation command currently exits 2 (VOID); validation is pending. See the [Example 4 limits](examples/04_inverse_design/README.md#limits).

**Run.** `examples/04_inverse_design/run.sh` · [Inverse design tutorial](examples/04_inverse_design/README.md)

## Additional command-line checks

After the build, these commands run separate smoke checks.

```bash
# periodic unit cell: smoke test producing reflection / transmission output
# Exit zero and written output do not establish convergence.
# Check the final [SHUTOFF] status and field decay; "not decayed" remains a failure.
# Before relying on spectra, pass separately preregistered decay and
# spectral-stability checks with a longer time window and tolerances fixed before running.
# Any replacement numerical setup requires separate review and registration.
bin/femtowave --scene pbc --dx-nm 20 --dy-nm 20 --dz-nm 20 --nfreq 500 --output-dir out/
# Visible-band sphere, case a: extinction, scattering and absorption (the registered quick case)
bin/femtowave --scene openspace --nmax 30000 --object dielectric --grid-n 140 --nfreq 50 --radius-nm 40.0
# optional, only with four GPUs on one node: repeat the periodic smoke check
FDTD_PBC_DEVICES=4 bin/femtowave --scene pbc --dx-nm 20 --dy-nm 20 --dz-nm 20 --nfreq 500 --output-dir out4/
```

## Applications

| Application | Results | Scene |
|:--|:--|:--|
| Thin films and optical coatings | Reflection, transmission and absorption spectra | `pbc` |
| Periodic gratings and metasurfaces | Normal-incidence spectra; oblique plane flux, selected diffraction orders or specular-only output, depending on the monitor and core | `pbc` / `pbc-oblique` |
| Isolated dielectric particles | Extinction and scattering cross-sections and far-field patterns; experimental field samples | `openspace` |
| Metallic nanoparticles | Spectra and experimental field samples with pole-residue material files | `openspace` |
| Silicon photonic waveguides | Power and forward/backward amplitudes of the launched mode at monitor planes | `waveguide` |

**Materials.** v0 takes dispersive materials as pole-residue JSON files, single- or multi-pole, including Drude and Lorentz terms written in that form; native Lorentz and critical-point input forms come with v1 ([Materials](docs/materials.md)); the built-in silver model is a single-pole fit, so use a material file for published optical constants. The next release, v1, adds the dispersion-model fitting engine and general CCPR, Lorentz and critical-point material models.

One executable handles periodic structures and isolated scatterers, with dispersive materials, oblique incidence and far-field analysis. Single and double precision builds share one source tree. Runs can use one NVIDIA GPU or split one grid across the GPUs of a node. See the [user manual](docs/manual.md) for scene selection, geometry and supported options.

## Capabilities

| Area | Support |
|:--|:--|
| Scenes | Open-space scattering, periodic structures at normal or oblique incidence, and silicon strip waveguide mode launch and propagation |
| Materials | Constant permittivity, Drude, and single- or multi-pole pole-residue JSON material files (`model`: `drude` or `pole_residue`; Lorentz terms are written as pole-residue pairs) |
| Geometry | Structure files with spheres, ellipsoids, boxes, cylinders, extruded polygons and vias, plus repeated objects, layers and GDS import |
| Periodic layouts | Default layout with a cylinder, film or structure file. The substrate layout accepts spheres from a particle list, or objects from a JSON structure file (one constant permittivity, one GPU). |
| Grids | Uniform grids, graded grids in open space and graded z in `pbc` |
| Interfaces | Opt-in dielectric subpixel smoothing |
| Boundaries | CPML absorbing boundaries, periodic and Bloch boundaries, PEC / PMC symmetry planes |
| Sources | Axis-aligned incidence and polarisation, oblique incidence for periodic structures, and an exact discrete plane wave in open space |
| Outputs | Reflection, transmission and absorption spectra, extinction, scattering and absorption cross-sections, field maps in the periodic scene, volume absorption and near-to-far-field patterns |
| Precision | fp32 production and fp64 reference builds from one source tree |
| Several GPUs | Domain decomposition across GPUs of one node, with supported configurations checked for output bit-identity against one GPU |
| Run records | `build_info.txt` records build options and hardware |
| Host tools | CPU mode solver and example checkers |

See [Materials](docs/materials.md) for material-file conventions and the [user manual](docs/manual.md) for supported combinations and restrictions.

## Performance

These fp32 measurements report whole-loop throughput in million cell updates per second (MCUPS) for step-by-step updates. The [performance record](docs/performance_record.md) gives the revision, settings and logs for each run.

| Hardware | Workload | Throughput |
|:--|:--|:--|
| 1 × GeForce RTX 3060 | Periodic Drude cylinder, 350 × 350 × 332 cells at 20 nm, 500 steps, `--nfreq 500`, [OSB1](docs/performance_record.md#osb1) | **4,029.0 MCUPS** |
| 1 × Tesla V100-PCIe | Open-space dielectric sphere, 480 × 480 × 480 cells, 600 steps, [OTB10](docs/performance_record.md#otb10) | **5,591 MCUPS** |
| 1 × Tesla V100-PCIe 32 GB | Periodic Drude cylinder, 350 × 350 × 332 cells at 20 nm, 2,000 steps, run `p1_1`, [TBF6](docs/performance_record.md#tbf6) | **8,751.7 MCUPS** |
| 2 × Tesla V100-PCIe 32 GB | Same grid, run `p2_2`, [TBF6](docs/performance_record.md#tbf6) | **15,886.2 MCUPS** |
| 4 × Tesla V100-PCIe 32 GB | Same grid, run `p4_1`, [TBF6](docs/performance_record.md#tbf6) | **27,889.6 MCUPS** |
| 4 × Tesla V100-PCIe 32 GB | Periodic Drude cylinder, 583 × 583 × 412 cells at 12 nm, 1,000 steps, run `p12_4_2`, [TBF8](docs/performance_record.md#tbf8) | **29,335.5 MCUPS** |

Halo exchange overlaps interior updates across GPUs of one node, and monitors are assembled on one device. The [multi-device record](docs/performance_record.md#mg2a) identifies the configurations checked for byte identity. Small grids can be limited by launch latency and may gain little from additional GPUs. See [reference §10](docs/reference.md).

**Status: v0 (preview). v1 is in progress.** The next release, v1, adds the dispersion-model fitting engine and
time-blocking acceleration (first for the periodic and open-space scenes; the oblique-periodic and waveguide scenes are
planned), available after registration: free for academic and non-profit research,
with a paid licence for commercial use. They are not part of this repository. The v0 build here is free for everyone
under Apache-2.0; it runs the step-by-step update and accepts material models as pole-residue JSON files
([Materials](docs/materials.md)).

Field-update kernels fuse the absorbing boundaries, periodic wrap and dispersive-material memory. Cache-aware thread order reuses neighbouring planes. Frequency-domain monitors use chunked GEMM accumulation with compensation, and CUDA Graphs reduce launch overhead. PEC / PMC symmetry planes reduce the cells needed for symmetric open-space problems.

### Fast paths and what they cover

Measured byte-identity against the same run with the fast path off on the tested cases.

| Scene / path | Verified coverage | Limits |
|---|---|---|
| Periodic, several GPUs | Tested byte-identity configurations are documented in the [multi-device records](docs/performance_record.md#mg2a). | The substrate layout is refused with several devices. |
| Open space, CUDA Graph | 15 tested features byte-identical (internal validation run 44510565850). | Refused with a per-step callback (`FDTD_STOP_AT`). |
| Open space, two x domains on one GPU | 12 tested features byte-identical (internal validation run 44510565850). | Refused with DPW, `FDTD_SYM_X` and `FDTD_SUBPIXEL`. |
| `pbc-oblique` | No fast path. | — |


## Documentation

- [Installation](docs/install.md) — requirements, build, checking the installation
- [User manual](docs/manual.md) — scenes, commands, outputs and troubleshooting
- [Materials](docs/materials.md) — JSON format and conventions
- [Periodic oblique incidence](docs/pbc_oblique.md) — the <code>pbc-oblique</code> scene
- [Validation](docs/validation.md) and [methodology](docs/methodology.md) — comparisons and acceptance gates
- [Technical notes](docs/technical_notes.md) — performance conditions and multi-GPU design
- [Limitations](docs/limitations.md) — known gaps to read before relying on results

## Current limits

femtowave v0 is the first release; v1 is in progress. The built-in silver model is a single-pole fit, so use a material file for published optical constants; multi-pole material files are supported. The dispersion-model fitting engine and general CCPR, Lorentz and critical-point material models will be released in v1.

Multi-GPU runs are limited to one node and exclude some option combinations. See [Performance](#performance) for measured throughput on eligible periodic configurations.

Validate each geometry and material over the wavelength range of interest. See [the full limitations](docs/limitations.md) before relying on results.

## Contact

[femtowave250@gmail.com](mailto:femtowave250@gmail.com)

---

[Changelog](CHANGELOG.md) · [Apache-2.0 license](LICENSE) · [Contributing](CONTRIBUTING.md) · Copyright (c) 2026 femtowave
