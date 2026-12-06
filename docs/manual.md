<p align="center"><img src="assets/femtowave_logo.svg" alt="femtowave" width="560"></p>

# femtowave user manual

This manual explains what femtowave computes, how to set up a run, and how to describe a structure with the JSON
interface. For every option, scene detail and fast path, see the [reference](reference.md). Read
[`limitations.md`](limitations.md) before relying on a result: it lists what is known to be wrong or unverified.

1. [What femtowave computes](#1-what-femtowave-computes) · [Feature progress](#feature-progress)
2. [Build and check the installation](#2-build-and-check-the-installation)
3. [How a run is put together](#3-how-a-run-is-put-together)
4. [A template: what to set, and what happens if you don't](#4-a-template-what-to-set-and-what-happens-if-you-dont)
5. [The structure file (JSON)](#5-the-structure-file-json)
6. [Material files (JSON)](#6-material-files-json)
7. [Check a structure before you run it](#7-check-a-structure-before-you-run-it)
8. [Running a structure file](#8-running-a-structure-file)
9. [Using JSON from Python](#9-using-json-from-python)
10. [Outputs](#10-outputs)
11. [Is my result right?](#11-is-my-result-right)
12. [Common errors](#12-common-errors)
13. [Where to go next](#13-where-to-go-next)

---

## 1. What femtowave computes

femtowave solves Maxwell's equations in the time domain (FDTD on a Yee grid) on NVIDIA GPUs and turns the time
signals into spectra. Four scenes cover three kinds of question: how an isolated object interacts with light
(`openspace`), how a periodic structure reflects and transmits light at normal incidence (`pbc`) or at an oblique angle
(`pbc-oblique`), and how a guided mode travels along a straight dielectric waveguide (`waveguide`).

| question | scene | result |
|---|---|---|
| An isolated object in free space (a nanoparticle, a dimer, a rod) | `--scene openspace` | extinction, absorption and scattering cross-sections |
| A structure that repeats in a plane (a film, a particle array, pillars on glass) | `--scene pbc` (normal incidence) | reflection R, transmission T, absorption A |
| The same, at oblique incidence, real dielectrics only | `--scene pbc-oblique` | integrated plane flux by default; retained orders or specular-only power with the [order monitors](pbc_oblique.md#monitors) |
| A straight dielectric strip waveguide (for example silicon in silica), constant real indices | `--scene waveguide` | power flux and forward/backward amplitudes of the launched mode at monitor planes ([waveguide guide](waveguide.md)) |

For the normal-incidence structure-file runs described below, **light travels along +z and the electric field
points along x**. A periodic structure repeats in the x–y plane. Object positions use these axes; the location of
the origin depends on the scene (section 5.5). For oblique incidence, see [`pbc_oblique.md`](pbc_oblique.md).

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
| Temporal blocking | v1 feature (not in this repository) | measured for normal-incidence periodic and open space (README performance table); oblique and waveguide planned |
| Multi-GPU | Same-node support for open space and selected normal-incidence periodic runs | done |
| Dispersive materials (Drude/PLRC) | Drude in open space and normal-incidence periodic. PLRC in normal-incidence periodic | done |
| Mirror symmetry | Open-space PEC/PMC and selected normal-incidence periodic quarter cells | done |
| Structure files / JSON runs | Coverage varies by scene | done |
| Resolved geometry and material summaries for structure-file runs | Existing scene logs and run manifests | validated, awaiting merge |
| Monitors (flux, field, NTFF, modal) | Scene-specific flux and field outputs, opt-in open-space NTFF and waveguide modal monitors | done |
| Standing physics regression check | Individual physics checks | in progress |

## 2. Build and check the installation

For step-by-step instructions and troubleshooting, see [`install.md`](install.md).

CUDA FDTD simulations require an NVIDIA GPU and driver. Building their binaries requires CUDA 12.x with cuBLAS
and a C++17 compiler. For a CPU-only first run, use the [oblique thin-film walkthrough](install.md#start-without-an-nvidia-gpu)
with g++ and Python 3 with NumPy. Matplotlib is optional for plotting.

Run the shell commands in this manual from the project root, the directory containing `tools/`, `examples/`,
`materials/` and `python/`. Material-file paths inside a structure file are relative to that structure file.

```sh
tools/build_v1.sh                                            # writes bin/femtowave and the fp64 binaries
CUDA=/usr/local/cuda-12.6 ARCH=-arch=sm_86 tools/build_v1.sh # another CUDA install or GPU architecture
```

Use `bin/femtowave` (fp32 fields, the fast one) for normal work. Compare with `bin/femtowave_fp64` to assess
sensitivity to field precision.

Check the CUDA installation with the visible-band glass sphere compared with Mie theory (case a):

```sh
examples/registered/01_mie_sphere/run.sh a
```

It runs one simulation, compares it with `tools/mie.py` and prints whether the difference is inside the example's
tolerance (exit code 0 means it is). The example's [README](../examples/registered/01_mie_sphere/README.md) says what you should
see. For the full JSON workflow with a manifest and spectra, use the [mid-infrared sphere tutorial](../examples/01_mie_sphere/README.md#run)
(case d). The [install guide](install.md#4-check-the-installation) lists the entry points and outputs side by side.

## 3. How a run is put together

A structure-file run separates the geometry from the run settings:

| input | what it holds | format |
|---|---|---|
| **structure file** | what is there: materials and shapes | JSON (`--structure FILE`) |
| **command line** | how it is computed: scene, grid, cell size, run length, wavelength band, outputs | flags and positional arguments (some options are environment variables `FDTD_*`) |

Material data that is too long for the structure file, such as fitted dispersion of a real metal, lives in a
**material file**. This is also JSON, and the structure file refers to it by name.

```text
material.json (optional)
      |
      | referenced by structure.json
      v
structure.json ──► materials + shapes ─┐
                                     ├──► bin/femtowave ──► spectra (.dat) + log
command line   ──► grid, light, steps ─┘
```

One structure file can therefore be run at different resolutions without editing it, and in another scene when it meets
that scene's frame, material and geometry requirements (section 5).
The [versioned simulation JSON](sim_input.md) records run settings for supported open-space, normal-periodic
and waveguide cases. The `femtowave.run` wrapper resolves the JSON to the native command line. Section 4 provides
native command templates and explains defaults. See the [oblique scene guide](pbc_oblique.md) for its native command.

The JSON readers are **strict**: unknown keys, missing required keys, wrong types and undefined materials stop the
run with a message naming the key. The solver also rejects shapes that the selected scene cannot build.
The structure-file tables below identify required and optional keys. `vacuum` is predefined and does not need a
material definition.

## 4. A template: what to set, and what happens if you don't

Copy the template for your scene, change the values, and run it. This section covers `openspace` and `pbc`; for
`pbc-oblique` and `waveguide` start from the [oblique scene guide](pbc_oblique.md) and the [waveguide guide](waveguide.md). The tables list the defaults used when you leave
settings out. These defaults are not tuned to *your* structure: the `pbc` defaults are for the mid-infrared
doped-silicon example. Set at least the lines marked **set this**.

### 4.1 Open space (an object in free space)

```sh
bin/femtowave --scene openspace --structure my_structure.json \
    --radius-nm 45        `# enclosing radius: every object inside it; also the reference area pi R^2   (set this)` \
    --dx-nm 1             `# cell size in nm                                                            (set this)` \
    --grid-n 140          `# cells per axis of the cubic domain, absorbing layers included              (set this)` \
    --nfreq 50 --lmin-nm 350 --lmax-nm 800   `# monitor wavelengths` \
    --nmax 60000          `# upper limit of time steps; the run stops earlier once the field has decayed (--auto-shutoff)` \
    > log.txt
```

The flags are translated by the program into the positional form below, which still works and is what the examples'
scripts use (`bin/femtowave --scene openspace NMAX OBJECT GRIDN NFREQ RADIUS_NM [CORE_RADIUS_NM [DX_NM]]`; the sixth
value is the core radius of the built-in shell object, needed only so that `DX_NM` can follow it). Flags and
positional values cannot be mixed in one command.

| setting | how | if you leave it out |
|---|---|---|
| cell size | `--dx-nm` (7th positional) | 1 nm |
| domain size | `--grid-n` (3rd positional, cells per axis) | 100 cells; the domain is GRIDN × DX_NM wide, cubic, object at the centre |
| absorbing layers | `--pml-nm` or `--pml-cells` (`FDTD_PML_NM`, `FDTD_PML_CELLS`) | 12 cells (CPML) on all six faces, inside GRIDN; a thickness in nm is the safer choice when you change the cell size |
| time step | — | fixed by the cell size: Courant number 0.5, dt = DX / (2c) (`FDTD_COURANT` changes it) |
| source | — | a plane-wave pulse along +z, E along x, with fixed nominal wavelength parameters of 300–900 nm |
| output wavelengths | `--lmin-nm`, `--lmax-nm`, `--nfreq` (`FDTD_LAMBDA_MIN_NM`, `FDTD_LAMBDA_MAX_NM`, 4th positional) | 50 wavelengths, evenly spaced from 300 to 900 nm (both ends included) |
| run length | `--nmax` (1st positional), or `--time-fs` (`FDTD_TIME_FS`, a physical time); `--auto-shutoff LEVEL` | 30000 steps as the **upper limit**: the run stops earlier when the sum of squared electric-field samples over the region enclosed by the absorbing layers, divided by its sampled peak, has fallen to 1e-6 after the source ([automatic shutoff](autostop.md#8-the-automatic-shutoff---auto-shutoff-on-by-default)); the last `[SHUTOFF]` line says which happened. `--auto-shutoff 0` runs exactly `NMAX` steps |
| shell core radius | `--core-radius-nm` (6th positional) | 12 nm when omitted; with `--dx-nm` and no core-radius flag, the flag translator supplies half the enclosing radius. It affects only `--object shell` and must be greater than zero and below the enclosing radius |
| enclosing radius | `--radius-nm` (5th positional) | 20 nm (too small for most structures: the run is refused if an object reaches beyond it) |
| object | `--structure FILE`, or `--object drude\|shell\|dielectric\|vacuum` (2nd positional: 5 with a structure file; 1–4 the built-in test objects) | the built-in Drude sphere |
| material file | `--material-json FILE` (`FDTD_MATERIAL_JSON`) | the built-in Drude parameters of the object |
| output file | — | `fdtd_spectra*.dat` in the current directory (section 10) |

The output band sets the monitor wavelengths. Check incident support at those wavelengths using the injected-pulse
DFT before interpreting incident-normalised results, especially outside the nominal 300–900 nm pulse interval.
See the [conditioning procedure](incident_conditioning.md) and [case-d evidence](../examples/registered/01_mie_sphere/conditioning/issue193/README.md).

### 4.2 Periodic structure, normal incidence (`--scene pbc`)

`pbc` takes frequencies in THz, not wavelengths: f [THz] = 299792.458 / λ [nm]. A 500–1000 nm band is 300–600 THz.

```sh
# ---- what is there (section 5) ----
STRUCT=my_cell.json
PERIOD_UM=0.40      # the unit cell is PERIOD x PERIOD in x-y                                  (set this)
HEIGHT_UM=0.12      # object region in z: every object inside +-HEIGHT/2                     (set this)
# ---- grid ----
DX_NM=10; DZ_NM=5   # cell sizes (x = y = DX_NM)                                               (set this)
# ---- band and spectrum ----
FMIN_THZ=300; FMAX_THZ=600   # 1000-500 nm: source band and output band                       (set this)
NFREQ=200           # number of output frequencies
# ---- run length: automatic (spectral rule + shutoff level 1e-6) unless you set --nmax with --auto-stop-enabled 0 ----

bin/femtowave --scene pbc --structure $STRUCT --period-um $PERIOD_UM --height-um $HEIGHT_UM \
    --dx-nm $DX_NM --dy-nm $DX_NM --dz-nm $DZ_NM --fmin-thz $FMIN_THZ --fmax-thz $FMAX_THZ --nfreq $NFREQ \
    --output-dir out_cell > log.txt
```

| setting | how | if you leave it out |
|---|---|---|
| cell sizes | `--dx-nm`, `--dy-nm`, `--dz-nm` | 40 nm each |
| unit cell | `--period-um`, or `--nx` / `--ny` (cells) | 7.0 µm; nx = round(period / dx), ny = round(period / dy), each at least 8 |
| cells along z | `--nz` | worked out from the layout: absorbing layer, source, monitor, object region, monitor, absorbing layer. A larger `--nz` adds room; a smaller one is raised to the minimum |
| absorbing layers | `--pml-thickness` | 12 cells (CPML) at each z end; x and y are periodic |
| gaps along z | `--src-from-pml`, `--src-to-mon`, `--mon-to-obj` (cells) | 4, 3 and 4 cells |
| time step | — | dt = 0.99 / (c √(1/dx² + 1/dy² + 1/dz_min²)), with dz_min the smallest z spacing |
| source and band | `--fmin-thz`, `--fmax-thz` | 20–40 THz (wavelengths 7.5–15 µm); the pulse is centred on the band |
| output frequencies | `--nfreq` | 500, evenly spaced in frequency from fmin to fmax |
| run length | `--nmax`, `--auto-stop-enabled`, `--nmin-auto` | **automatic stop** (on by default): after a minimum length, every 100 steps the run computes R and T and stops when the largest relative change of R or T since the previous check (over frequencies whose incident flux is at least 1e-6 of the strongest one) is below 5e-4 **and** the field at the monitors has fallen below 1e-5 of its peak, 5 checks in a row (`--check-every`, `--spec-tol`, `--field-tol`, `--stable-required`). `--nmax` is the upper limit; without it the limit is max(4000, 12 τ/dt + 4 Nz + 2 P + 400) steps and the minimum length max(1800, 8 τ/dt + 2 Nz + 2 P + 200), with τ = 4 / (ω_max − ω_min) the pulse time constant, Nz the cells along z (on a graded z axis, the z length divided by the smallest dz, rounded up) and P the absorbing cells. `--auto-stop-enabled 0` runs exactly `--nmax` steps. The [automatic shutoff](autostop.md#8-the-automatic-shutoff---auto-shutoff-on-by-default) (`--auto-shutoff LEVEL`, default 1e-6) runs alongside: the run also stops when the sum of squared E samples in the region enclosed by the absorbing layers, divided by its sampled peak, falls to the level; whichever triggers first stops the run |
| structure | `--structure FILE` | the built-in object: a doped-silicon cylinder (radius 1.6 µm, height 2.4 µm, 6e17 cm⁻³) in a 7 µm cell (registered example `14_doped_si_cylinders`) |
| output | `--output-dir`, `--case-name` | `output/adm_case/` |

### 4.3 Objects on a glass substrate (`--scene pbc --layout substrate`)

Use the settings in 4.2, plus the glass settings and output wavelengths for the substrate flux below. Registered example `15_pillars_on_glass`
provides a complete, checked command (section 8.3).

| setting | how | if you leave it out |
|---|---|---|
| glass index | `--n-glass` | 1.52 |
| gaps along z | `--air-top`: incident-reference plane to the top of the object region (air); `--glass-mon`: glass surface to the transmission plane; `--glass-tail`: transmission plane to the lower CPML (cells) | 30, 15 and 15 cells |
| source placement | `--src-gap` (cells): upper CPML to the reflection plane, and reflection plane to the source; the incident-reference plane is 4 cells below the source | 6 cells |
| output wavelengths (`substrate_flux.dat`) | `--dft-lmin-nm`, `--dft-lmax-nm`, `--dft-nl` | 350–1100 nm, 31 wavelengths |
| substrate DFT sampling (`--layout substrate`) | `--dft-stride` | sample every 2 steps; use a positive integer |
| intermediate substrate outputs (`--layout substrate`) | `--checkpoint-every` | write every 5000 steps; 0 disables intermediate writes (the final output is still written) |
| substrate field-map output (`--layout substrate`) | `--map-enabled` | enabled (`1`); `--map-enabled 0` disables the map |
| substrate field-map wavelength (`--layout substrate`) | `--map-lambda-nm` | target 550 nm; the map uses the output wavelength nearest this target |

**Set both the source band and the output wavelengths.** The source band (`--fmin-thz`, `--fmax-thz`) must cover the
output wavelengths: for 600–1000 nm (300–500 THz), registered example `15_pillars_on_glass` uses 290–510 THz. The defaults (20–40 THz source,
350–1100 nm output) do not cover each other.

### 4.4 Before a long run

1. Check the structure (section 7) and look at the `[STRUCT]` lines of a short run (`NMAX` of a few hundred steps).
2. Check the cell size: the shortest wavelength inside the densest material should span many cells, and metal
   surfaces and thin layers need several cells across them. Halve the cell size while preserving the physical
   domain to assess whether the grid is fine enough (section 11).
3. Check the run length: halve and double the run length on one case and compare (section 11).

## 5. The structure file (JSON)

### 5.1 The smallest file

This is a complete structure file. The examples in sections 5.2–5.4 are fragments to place inside a complete file:
material entries belong inside `materials`, shape entries belong inside `objects`, and `layers` belongs at the
top level. Separate adjacent JSON entries with commas.

```json
{
  "femtowave_structure": 1,
  "units": "nm",
  "materials": { "glass": { "eps": 2.25 } },
  "objects": [
    { "name": "particle", "shape": "sphere", "material": "glass", "center": [0, 0, 0], "radius": 40 }
  ]
}
```

| key | required | meaning |
|---|---|---|
| `femtowave_structure` | yes | format version, `1` |
| `units` | yes | `"nm"` or `"um"`; every length in the file (positions, sizes, layers, repeat steps) is in this unit |
| `materials` | yes | named materials (5.2); `vacuum` (ε = 1) is predefined |
| `objects` | yes | ordered list of shapes (5.3); **later objects win where they overlap** |
| `layers` | no | named z intervals that polygons and vias can refer to (5.4) |

### 5.2 Materials

Each entry inside `materials` uses one of the following three forms. These are separate examples, not a complete
JSON document:

```json
"glass":  { "eps": 2.25 }
"silver": { "file": "../materials/Ag_JC1972_4P.json" }
"metal":  { "drude": { "eps_inf": 9.04603, "omega_p_rad_s": 1.5779137936666154e16, "gamma_rad_s": 5.0e13 } }
```

* `eps`: a constant, real permittivity, at least 1.
* `file`: a material file ([section 6](#6-material-files-json)); the path is relative to the structure file.
* `drude`: a Drude metal written inline: ε∞, the plasma frequency ωp and the damping γ, both in rad/s.

Each scene accepts a limited number of materials per run (section 5.6). The values in the `drude` line above are
the solver's built-in silver-like Drude model. They illustrate the syntax; they are not a fit to use for real silver.

### 5.3 Shapes

Every object has a unique `name`, a `shape`, a `material`, the keys required by its shape, and optionally `repeat`.

| `shape` | keys | notes |
|---|---|---|
| `sphere` | `center` [x, y, z], `radius` | |
| `ellipsoid` | `center`, `semi_axes` [a, b, c] | axes along x, y, z |
| `box` | `center`, `size` [sx, sy, sz] | axis-aligned |
| `cylinder` | `center`, `radius`, `height`, `axis` | `axis` is `"x"`, `"y"` or `"z"` and is required |
| `polygon` | `vertices` [[x, y], ...] (3 or more), and `"layer": name` or `"z": [z0, z1]` | extruded along z |
| `via` | `center` [x, y], `radius`, and `"from"` + `"to"` layer names or `"z": [z0, z1]` | a z cylinder through both layers |

The optional `repeat` field makes copies separated by `step`. For a sphere,
`"repeat": { "count": 2, "step": [44, 0, 0] }` places copy c at `center + c * step`, where c is the copy index
(c = 0 … count − 1). One sphere is at its original `center`; another is at `center + [44, 0, 0]`.

With `units` set to `"nm"`, the following example gives two silver spheres of radius 20 nm with a 4 nm
surface-to-surface gap along x, the electric-field direction:

```json
{ "name": "particle", "shape": "sphere", "material": "silver", "center": [-22, 0, 0], "radius": 20,
  "repeat": { "count": 2, "step": [44, 0, 0] } }
```

A shape fills the cells whose field sample points lie inside it. This creates a staircase boundary, with no
sub-cell averaging, so a curved surface is only as smooth as the grid.

### 5.4 Layers (stacked structures)

For layered structures, name the z intervals once and let polygons and vias refer to them:

```json
"layers": { "spacer": [-40, 20], "antenna": [20, 60] },
"objects": [
  { "name": "spacer", "shape": "polygon", "material": "silica", "layer": "spacer",
    "vertices": [[-200, -200], [200, -200], [200, 200], [-200, 200]] },
  { "name": "bar", "shape": "polygon", "material": "silver", "layer": "antenna",
    "vertices": [[-90, -25], [90, -25], [90, 25], [-90, 25]] }
]
```

A layer places nothing by itself. GDS layouts can be converted with `tools/gds_to_structure.py`
([`structure_file.md`](structure_file.md)).

### 5.5 Where the origin is

| scene | x, y | z |
|---|---|---|
| `openspace` | from the centre of the domain | from the centre of the domain |
| `pbc` (default layout) | from the centre of the unit cell | about the centre of the object region; every object inside ±`--height-um`/2 |
| `pbc --layout substrate` | from the centre of the unit cell | height above the glass surface (z = 0); every object inside 0 … `--height-um` |

In `pbc`, an object that reaches the edge of the unit cell is folded across it, so the structure is periodic.

### 5.6 What each scene accepts

| scene | materials per run | not combined with a structure file |
|---|---|---|
| `openspace` | one dispersive (`file` or `drude`) and up to three constant `eps` | `--direction` / `--polarization` other than the default, symmetry planes `FDTD_SYM_X` / `FDTD_SYM_Y`, `FDTD_SUBPIXEL`, `FDTD_PASSIVE_HARMONIC` |
| `pbc` (default layout) | one dispersive and up to two constant `eps` | `--mirror`, `--radius-um`, non-default direction or polarisation |
| `pbc --layout substrate` | one constant `eps` for all objects (no dispersive material) | `--particles-file`, `--mirror`, `--n-particle`, `--sigma-particle`, `--dz-fine-nm`, several GPUs |
| `pbc-oblique` | does not read structure files; it has its own `--layer` / `--sphere` flags ([`pbc_oblique.md`](pbc_oblique.md)) | — |

With the default `pbc` layout, combine `--structure` with `--dz-fine-nm` to refine z through the
object region. Set `--height-um` to enclose the stack. On graded z, named layer faces anchor to Yee
zH planes by default. The solver reuses a compatible axis or constructs one subject to grading and
coarse guard constraints. It refuses infeasible inputs. `--z-interface-axis legacy` selects the
earlier centred axis, whose planes follow the grid settings. Use `--require-z-interface-alignment 1`
to check declared faces on that axis and report a layer and its boundary coordinate if alignment
fails. Uniform axes and files without named layers keep their earlier default layout. The substrate
layout requires uniform z.

The full format, including the planned shapes, is in [`structure_file.md`](structure_file.md). For a step-by-step
drawing tutorial, see [`structure_tutorial.md`](structure_tutorial.md).

## 6. Material files (JSON)

A material file describes one dispersive material. Ready-made fits are in `materials/` (silver, gold, silicon,
silica, doped silicon); [`materials.md`](materials.md) lists them with their sources and ranges.

Two models are read. The first is `drude`:

```json
{ "name": "Ag_Drude_1P", "model": "drude", "convention": "project",
  "eps_inf": 9.04603, "omega_p_rad_s": 1.5779137936666154e+16, "gamma_rad_s": 50000000000000.0 }
```

The following `pole_residue` example shows the format only. It includes just one of the file's four poles;
use the complete material file for a simulation.

```json
{ "name": "Ag_JC1972_4P", "model": "pole_residue", "convention": "tidy3d", "eps_inf": 0.980198010000003,
  "poles": [ { "a": [-804268613905245.5, 5887107362299791.0], "c": [3287237311299813.0, 16010533991128.182] } ] }
```

Each `a` and `c` value is a `[real, imaginary]` pair in rad/s.

**Check every new material file before you use it:**

```sh
python3 tools/check_material_json.py materials/Ag_JC1972_5P.json
python3 tools/check_material_json.py materials/Ag_JC1972_5P.json --strict
```

Replace the included silver material's path with your own file when it is ready. The checker tests the sign
convention (a wrong sign turns absorption into gain), passivity and the time-step stability limit.
The sign convention is the easiest thing to get wrong; it is explained in [`materials.md`](materials.md).

A material file can be used in two ways: referenced from a structure file (`{ "file": ... }`), or, for the built-in
scenes without a structure file, given directly (open space: `FDTD_MATERIAL_JSON=file`; pbc: `--material-json file`).

## 7. Check a structure before you run it

Both checks run on the CPU in seconds.

**Read it with the solver's rules.** The Python reader applies the same rules as the solver and names the key of any
error:

```sh
PYTHONPATH=python python3 -c "import femtowave as fw; s = fw.Structure.load('my_structure.json'); print('ok, reach', s.reach_nm(), 'nm')"
```

`reach_nm()` is the radius of the smallest sphere about the origin that contains every object. In open space, it is
the smallest enclosing radius you can give (section 8.1).

**Look at it.** `tools/structure_preview.py` draws slices through the geometry:

```sh
python3 tools/structure_preview.py my_structure.json --scene openspace --cell 140 140 --z -70 70 --dx-nm 1 \
    --slice xy:0 --slice xz:0 --out preview.png
```

Use the preview to catch misplaced or missing objects. It samples cell centres rather than the solver's exact
sample points, so a boundary can differ by one cell.

## 8. Running a structure file

### 8.1 Open space

```sh
bin/femtowave --scene openspace --structure FILE --radius-nm R --grid-n N [--dx-nm D] [--nmax NMAX] [--nfreq NF] [--lmin-nm A --lmax-nm B]
```

| flag | meaning |
|---|---|
| `--structure FILE` | the objects (section 5); it selects the structure object (the built-in test objects are `--object drude\|shell\|dielectric\|vacuum`, [reference](reference.md) section 5) |
| `--radius-nm` | **enclosing radius**: every object must lie inside this sphere (the run is refused otherwise, and says how far the structure reaches); it also sets the reference area of the efficiencies, Q = σ / (π R²) |
| `--grid-n` | cells per axis of the cubic domain, absorbing layers (12 cells by default; `--pml-nm` / `--pml-cells`) included |
| `--dx-nm` | cell size (default 1 nm) |
| `--nmax` | upper limit of time steps (default 30000); the automatic shutoff stops the run earlier once the field has decayed (section 4.1) |
| `--nfreq`, `--lmin-nm`, `--lmax-nm` | wavelengths in the spectrum (50 from 300 to 900 nm by default) |

The program translates these into the positional form `NMAX 5 GRIDN NFREQ RADIUS_NM [CORE_RADIUS_NM DX_NM]`, which
the older scripts still use (the core radius belongs to the built-in shell object and only has to be present so that
`DX_NM` can follow it). Flags and positional values cannot be mixed in one command.

Example (two silver spheres, from `examples/07_structure_file`):

```sh
bin/femtowave --scene openspace --nmax 60000 --grid-n 140 --nfreq 50 --radius-nm 45.0 --structure examples/07_structure_file/structures/ag_dimer.json
```

The domain is GRIDN × DX_NM wide: here 140 cells of 1 nm. RADIUS_NM also places the source and monitor boxes around
the objects, so GRIDN must leave room for them and for the absorbing layers.

### 8.2 Periodic structure, default layout

This is a command template, not a complete runnable example. The trailing `...` marks omitted flags; do not type it.
For a complete command, use the template in section 4.2 or a `pbc` example (tutorial 02, registered `14_doped_si_cylinders`, `15_pillars_on_glass`). The command below illustrates
the grid and object-region settings:

```sh
bin/femtowave --scene pbc --structure examples/07_structure_file/structures/pbc_metasurface.json --height-um 0.12 \
    --nx 20 --ny 20 --dx-nm 20 --dy-nm 20 --dz-nm 5 ...
```

The unit cell is `--nx` × `--dx-nm` by `--ny` × `--dy-nm`; `--height-um` is the object region in z. The remaining flags
(band `--fmin-thz` / `--fmax-thz`, `--nfreq`, run length `--nmax`, absorbing layers, monitor positions) are listed in
the [reference](reference.md) section 5 and in the `pbc` examples (02, 14, 15).

### 8.3 Objects on a glass substrate

From registered example `15_pillars_on_glass` (dielectric pillars on glass, checked against an independent RCWA calculation):

```sh
bin/femtowave --scene pbc --layout substrate --structure examples/registered/15_pillars_on_glass/pillars.json \
    --height-um 0.25 --period-um 0.40 --n-glass 1.45 --dx-nm 10 --dy-nm 10 --dz-nm 10 \
    --pml-thickness 24 --src-gap 6 --air-top 30 --glass-mon 30 --glass-tail 30 \
    --dft-lmin-nm 600 --dft-lmax-nm 1000 --dft-nl 41 --fmin-thz 290 --fmax-thz 510 --nmax 105000 --output-dir .
```

The glass comes from `--layout substrate --n-glass`. The structure file holds only the objects above it:

```json
{
  "femtowave_structure": 1,
  "units": "um",
  "materials": { "pillar": { "eps": 6.25 } },
  "objects": [
    { "name": "pillar", "shape": "cylinder", "material": "pillar", "center": [0, 0, 0.125],
      "radius": 0.12, "height": 0.25, "axis": "z" }
  ]
}
```

### 8.4 What the run prints

Each structure-file run prints one `[STRUCT]` line per material and per object (with its reach and material id) and
a hash of the structure file, which is also written to `build_info.txt`. Check these lines first when a result
looks wrong: they show what the solver actually built.

## 9. Using JSON from Python

`python/femtowave` writes structure files and runs open-space simulations. Add `python/` to `PYTHONPATH`; section 7
shows how to set it when invoking Python.

Run the following code from the project root. It writes `dimer.json` there, so its `materials/Ag_SCP_M3.json` path
resolves relative to that directory.

```python
import femtowave as fw

s = fw.Structure(units="nm")
ag = s.material_file("silver", "materials/Ag_SCP_M3.json")
s.sphere("particle", ag, center=(-22, 0, 0), radius=20, repeat=(2, (44, 0, 0)))
s.save("dimer.json")                       # writes the structure-file format described in section 5
```

| method | writes |
|---|---|
| `material_eps(name, eps)`, `material_file(name, path)`, `material_drude(name, eps_inf, omega_p_rad_s, gamma_rad_s)` | an entry of `materials` |
| `sphere`, `ellipsoid`, `box`, `cylinder(..., axis=)`, `polygon(..., layer= or z=)`, `via(...)` | an object (keys as in 5.3) |
| `layer(name, z0, z1)`, `stack(z0, [(name, thickness), ...])` | named layers; `stack` writes consecutive layers |
| `save(path)`, `to_json()`, `Structure.load(path)`, `reach_nm()` | the file; `load` applies the solver's rules |

Numbers are written so the solver reads exactly the same doubles: a structure built in Python and the hand-written
file with the same values are the same structure, bit for bit.

To run it in open space:

```python
r = fw.OpenSpace(s, grid_n=140, nfreq=50, steps=60000).run("out/dimer")
r.lambda_nm, r.q_ext, r.q_abs, r.q_sca        # numpy arrays
r.sigma_ext_nm2                               # cross-section in nm^2 (Q x pi radius^2)
print(r.shell_command())                      # the same run as one shell line
```

`OpenSpace` also takes `radius_nm` (default: the structure's reach), `dx_nm`, `lambda_nm=(min, max)`, `time_fs`
instead of `steps`, `precision="fp64"` and `env={...}` for further `FDTD_*` options. It calls `bin/femtowave` (or
`FEMTOWAVE_BIN`) with an ordinary command line and keeps it in the result, so every Python run can be repeated from a
shell. The `OpenSpace` API is scene-specific. The [JSON wrapper](sim_input.md) supports normal-incidence `pbc`
within its capability catalog. For `pbc-oblique`, use the [native oblique command](pbc_oblique.md).

**Open space, `--design FILE` (opt-in; [`inverse_design_m1.md`](inverse_design_m1.md)).** Regions of the grid whose
Ex, Ez, Ey are DFT'd at a few design wavelengths and written to binary files (`FWDFTREG`), an optional eps map that
makes every sample of one region a design sample with its own permittivity, and an optional list of current sources
driven so that their DFT at the design wavelengths is prescribed (the adjoint run; `"plane_wave": false` turns the
incident wave off). Index boxes, file formats and the refusals are in the design note; `python/femtowave/design.py`
writes the inputs and reads the outputs:

```python
import femtowave.design as fd
g = fd.GridInfo(grid_n=100, dx_nm=1.0)
d = fd.Design([500.0, 600.0]).region("design", fd.Box(41, 61, 46, 56, 41, 61), "design_dft.bin")
d.design_map("design", (ex, ez, ey), eps_bounds=(1.0, 2.25))     # three (ni, nk, nj) arrays
d.write("run/design.json")
# bin/femtowave --scene openspace 6000 3 100 50 40.0 --design run/design.json
r = fd.read_region("run/design_dft.bin")                         # r.ex[ni, nk, nj, K], r.lambda_nm, r.nsteps_run
```

Without `--design` nothing changes: the launch sequence of a run is unchanged.

## 10. Outputs

| scene | file | columns |
|---|---|---|
| `openspace` | `fdtd_spectra*.dat` in the working directory | `lambda_nm EXT ABS SCA`, efficiencies (cross-section / π RADIUS_NM²) |
| `pbc` | `output/<case>/…spectra….dat`, or under `--output-dir` | `freq_THz R T A` and the complex r, t with their phases |
| `pbc --layout substrate` | `substrate_flux.dat` under `--output-dir` | the flux spectra of the substrate layout (registered example `15_pillars_on_glass` reads it) |
| `pbc-oblique` | the `--out` file | `omega lambda_cells lambda_nm theta_vac_deg R T R+T S_inc` ([column definitions](pbc_oblique.md#units-and-flags)) |
| `waveguide` | `waveguide.dat` (or `--out`) | incident rows give relative frequency and source amplitude. Plane rows give monitor index, relative frequency, power flux and complex forward/backward amplitudes ([waveguide outputs](waveguide.md)) |

Every run also writes its log to standard output; keep it (`> log.txt`). Field maps and the other optional outputs
are described in the [reference](reference.md) section 8.

## 11. Is my result right?

Use these four checks to assess a result. They help reveal problems; passing them does not by itself establish
accuracy.

1. **Compare with an exact answer when one exists.** For spheres use `tools/mie.py` or `tools/mie_coated.py`.
   For normal-incidence films use `tools/tmm.py`. For oblique lossless films use `tools/o4gate.py dtmm` against
   the exact discrete reference and `cons` for independent flux balance. The
   [thin-film example](../examples/registered/02_thin_film_RTA/README.md) shows the angle cuts and commands.
2. **Halve the cell while preserving the physical problem.** Adjust the grid dimensions to keep the physical
   domain unchanged, and compare the spectra. The scheme is second order, so for a smooth structure the expected
   error reduction is about 4. However, the staircase boundaries described in section 5.3 mean that refinement can
   also change how the geometry is represented. Do not use the expected factor-of-four reduction as the sole
   convergence test.
3. **Run longer.** Read the last `[SHUTOFF]` line first: `stopped at step N` means the field had decayed to the
   shutoff level; `nmax reached … not decayed` means it had not, and the spectrum is truncated. Then lower the level
   (`--auto-shutoff 1e-7`) or double `nmax`: if the spectrum changes, the first run was too short. Sharp resonances
   and diffracting periodic structures need long runs, and the level guarantees the field, not the spectrum
   ([autostop.md, 8.2](autostop.md#82-what-the-level-does-and-does-not-guarantee)).
4. **Check the materials** with `tools/check_material_json.py`, and the geometry with the preview (section 7).

## 12. Common errors

| message or symptom | what to do |
|---|---|
| `unknown key (allowed here: ...)`, `missing key`, `... is not defined under ...` from the structure reader | the message names the key path; fix that key (section 5) |
| `FATAL: the structure reaches ... nm from the centre, beyond radius_nm = ...` | give a larger `RADIUS_NM` (at least `reach_nm()`, section 7) and a large enough `GRIDN` |
| `FATAL: --structure FILE needs scene code 5` | the second positional argument must be `5` |
| `FATAL: --scene pbc: unknown option ...` | a misspelt option or one of another scene; every scene rejects options it does not know |
| a structure-file run refused with `--direction`, `--mirror`, symmetry planes ... | that combination is not supported yet (section 5.6) |
| NaN or growing values | usually a material with the wrong sign convention: run `tools/check_material_json.py` |
| `build first: tools/build_v1.sh` | the binaries are not built yet |

More symptoms are listed in the [reference](reference.md) section 12.

## 13. Where to go next

| you want | read |
|---|---|
| every flag and environment variable, graded grids, incidence direction, symmetry planes, several GPUs, speed | [`reference.md`](reference.md) |
| the complete structure-file format and its planned extensions | [`structure_file.md`](structure_file.md), [`structure_tutorial.md`](structure_tutorial.md) |
| the material fits and the sign convention | [`materials.md`](materials.md) |
| worked examples with their references and tolerances | Examples 1–4: [sphere](../examples/01_mie_sphere/README.md), [periodic cylinders](../examples/02_periodic_cylinders/README.md), [waveguide](../examples/03_si_waveguide/README.md), [inverse design](../examples/04_inverse_design/README.md); all others in [`examples/`](../examples/) |
| how the solver works | [`methodology.md`](methodology.md), [`technical_notes.md`](technical_notes.md) |
| what is known to be wrong or unverified | [`limitations.md`](limitations.md) |
