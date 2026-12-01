<p align="center"><img src="assets/femtowave_logo.svg" alt="femtowave" width="560"></p>

# femtowave reference: every option, scene detail and fast path

This is the complete reference. For the basics -- how a run is put together and how to use the JSON
interface -- read [`manual.md`](manual.md) first. This page is for running femtowave, not for developing it. It is written against the current tree; anything
marked **(planned)** does not exist yet and says so. Every example in it is also a test: the command lines are the
ones the verification jobs run.

1. [What femtowave computes](#1-what-femtowave-computes)
2. [Build](#2-build)
3. [Your first run](#3-your-first-run)
4. [The three scenes](#4-the-three-scenes)
5. [Describing a structure](#5-describing-a-structure)
6. [Materials](#6-materials)
7. [Incidence: direction and polarisation](#7-incidence-direction-and-polarisation)
8. [Outputs](#8-outputs)
9. [Is my result right?](#9-is-my-result-right)
10. [Speed and memory](#10-speed-and-memory)
11. [Examples](#11-examples)
12. [Troubleshooting](#12-troubleshooting)

---

## 1. What femtowave computes

femtowave solves Maxwell's equations in the time domain (FDTD, Yee grid) on one NVIDIA GPU -- or on several GPUs of one
node, as slabs of one grid ([section 10](#10-speed-and-memory)) -- and turns the time signals into spectra. It answers two kinds of question:

* **An isolated object in free space** (a nanoparticle, a particle on nothing): extinction, scattering and absorption
  cross-sections, and the far-field pattern. → `--scene openspace`
* **A structure that repeats in a plane** (a film, a grating, a particle array, particles on glass): reflection,
  transmission and absorption. → `--scene pbc` (normal incidence, dispersive materials) or `--scene pbc-oblique`
  (oblique incidence, real dielectrics).

It is not a general-purpose modelling tool yet: the shapes each scene can build are listed in
[section 5](#5-describing-a-structure), and [`limitations.md`](limitations.md) lists what is known to be wrong or
unverified. Read that file before relying on a number.

## 2. Build

Requirements: an NVIDIA GPU (developed on an RTX 3060, `sm_86`), the CUDA toolkit (developed against 12.6) with
cuBLAS, a C++17 host compiler, and Python 3 with NumPy for the analysis tools (Matplotlib for the plots).

```sh
tools/build_v1.sh                                     # writes bin/femtowave, bin/femtowave_fp64, bin/femtowave_fp64_open
CUDA=/usr/local/cuda-12.6 ARCH=-arch=sm_86 tools/build_v1.sh   # another CUDA install or GPU
```

| binary | precision | use it for |
|---|---|---|
| `bin/femtowave` | fp32 fields | the default production build |
| `bin/femtowave_fp64` | fp64 | a higher-precision reference run |
| `bin/femtowave_fp64_open` | fp64, open space only | the acceptance tools; you will not normally need it |

See the [validation register](validation.md#against-independent-analytic--semi-analytic-references) for
configuration-specific fp32 and fp64 accuracy results. For the periodic Drude slab, jobs 406 and 407 record
a failed cross-precision transmission check.

**Open-space E update in the fp32 build.** The default build uses float for nondispersive
E updates and prints an `[EF32]` line. To use double for those updates on fp32 fields,
add `-DFDTD_OPEN_E64` to the fp32 build flags. The two builds give different fp32 results.
Run 43094469944 reported per-step speed gains of 13.4 % / 14.9 % / 16.9 %
for float updates against double updates for gridN 200 / 272 / 340, respectively. The run used 1000 steps
on an RTX 3060 with `FDTD_OPEN_FUSED=3`.

## 3. Your first run

The quickest complete run is a glass-like sphere (n = 1.5, radius 40 nm) compared with Mie theory:

```sh
examples/registered/01_mie_sphere/run.sh a
```

The command uses the default automatic shutoff. In the recorded EX4M and EX1B runs, case a stopped
at step 7168 of the `--nmax 30000` upper limit.
See the [registered results](../examples/registered/01_mie_sphere/README.md#tolerances-and-recorded-results).

```
== a) dielectric sphere, eps = 2.25 (n = 1.5), r = 40 nm, --nmax 30000 (upper limit; the automatic shutoff may stop earlier)
  [SHUTOFF] stopped at step 7168 of 30000: E^2 in the region fell to 1.07e-08 of its peak (level 1e-06)
nfreq 50  max|dEXT|/max(Qext) = 0.0318 %  max|dSCA|/max(Qsca) = 0.0233 %  EXT peak: FDTD 300.00 nm, Mie 300.00 nm
[OK] Example 1 case a: max|dQ_ext| 0.0318 % and max|dQ_sca| 0.0233 % within the registered 3 %
```

The `[SHUTOFF]` summary reports how the time stepping ended. The final comparison verdict reports whether each
of the extinction and scattering discrepancies met its own 3 % bound. The script can also write the optional
plot to `examples/registered/01_mie_sphere/out/mie_example.png`. A skipped plot does not affect the verdict.

With `--auto-shutoff 0`, EX1B ran all 30 000 steps and recorded 0.0225 % extinction and 0.0214 % scattering
discrepancies. Chapter 11 walks through this and the thin-film example in detail.

## 4. The three scenes

`femtowave --scene <name> [--direction ±x|±y|±z] [--polarization x|y|z] <arguments>`. An unknown scene name exits with
an error rather than guessing.

**Coordinates.** The default propagation direction is **+z**. In `pbc` and `openspace`, use `--direction` to
choose the propagation axis and sign, and `--polarization` to choose a perpendicular electric-field axis.
With no polarisation specified, the first perpendicular axis in x, y, z order is used (x for +z).
`pbc-oblique` uses `--pol s|p` (see [section 7](#7-incidence-direction-and-polarisation)). Periodic structures
repeat in the plane perpendicular to the propagation direction. The [frame code](../src/frame.hpp) maps
supported axis-dependent inputs from user coordinates to solver coordinates. It maps the selected direction
to solver +z and, for `pbc` and `openspace`, the electric-field axis to solver x. It relabels the `pbc`
substrate intensity map in user coordinates.

In [job 431b](../CHANGELOG.md#open-space-the-tfsf-box-and-the-flux-boxes-are-symmetric-about-the-scatterer),
the open-space +z run was compared with a −z run using the previous solver with the same symmetric TF/SF
and flux boxes. The recorded agreement was within 1e-14 of peak Qext, including the far-field comparison.

| scene | geometry | boundaries | source | measures | arguments |
|---|---|---|---|---|---|
| `openspace` | one object in vacuum | CPML on all six faces | TF/SF plane wave, normal or oblique | EXT, SCA, ABS cross-sections; far field | positional: `nmax scene gridN nfreq radius_nm [core_radius_nm] [dx_nm]` |
| `pbc` | one unit cell of a periodic structure | periodic in x, y; CPML in z | plane wave along +z | R, T, A; optional field map | flags (`--name value`) |
| `pbc-oblique` | one unit cell | Bloch-periodic in x, y; CPML in z | current sheet with a fixed in-plane wavevector, s or p | plane-integrated R/T, retained diffraction orders or specular-only R/T (see [monitors](pbc_oblique.md#monitors)) | flags, cell units ([`pbc_oblique.md`](pbc_oblique.md)) |

The first two share their headers and material reader; `pbc-oblique` is a separate, smaller solver linked into the
same program (it has its own input conventions, so read its page).

## 5. Describing a structure

Each scene builds its structure from its own flags. Open space (scene code 5, below) and `pbc` (`--structure FILE`,
below) also read a structure file; `pbc-oblique` reads flags only. What the file can and cannot do yet is at the end of
this section.

### open space

| scene code | structure |
|---|---|
| 1 | solid sphere, radius `radius_nm`, Drude metal (built-in, or `FDTD_MATERIAL_JSON`) |
| 2 | core–shell sphere: dielectric core (ε = 2.25) of `core_radius_nm` inside a Drude shell of `radius_nm` |
| 3 | solid dielectric sphere, ε = 2.25 |
| 4 | nothing (vacuum run: every result should be near zero; a quick check of the setup) |
| 5 | the objects of a structure file: `--structure FILE` (spheres, ellipsoids, boxes, cylinders along x, y or z, repeated copies; several materials). `radius_nm` is then the enclosing radius and the reference area pi radius_nm^2 of the cross-sections. Format and limits: [`structure_file.md`](structure_file.md) |

The object sits at the centre of a cubic box of `gridN` cells of `dx_nm` (default 1 nm). The dielectric's ε = 2.25 is
fixed in this scene today.

#### open space: a graded grid (fine cells around the sphere)

The sphere needs fine cells; the vacuum around it, out to the PML, does not. With `FDTD_NU_FINE_NM` set, x, y and z are
graded alike: fine cells on a cube around the sphere, geometric ramps, and the positional `dx_nm` everywhere else.
`gridN` keeps its meaning (cells per axis, now even); the extra cells of the uniform part simply cover more physical
distance.

| environment variable | meaning | default |
|---|---|---|
| `FDTD_NU_FINE_NM=h` | fine spacing, on the sphere and `FDTD_NU_PAD` cells beyond its radius on every side; must be smaller than `dx_nm`. Unset (or 0): the uniform grid, bit for bit | unset |
| `FDTD_NU_RATIO=r` | largest ratio of neighbouring spacings on the ramps (`h r, h r^2, ...` up to `dx_nm`); `1 < r <= 1.2`, larger is refused | 1.2 |
| `FDTD_NU_PAD=n` | fine vacuum cells between the sphere's radius and each ramp; at least 7 | 8 |
| `FDTD_NU_OUTER=1` | the legacy layout of the first graded version (TF/SF box and flux box on the coarse cells, pad default 2); less accurate, kept to reproduce old runs | unset |
| `FDTD_TIME_FS=T` | (any run, graded or not) the number of steps from a physical time: `ceil(T / dt)`, instead of the positional `nmax` | unset |

Per axis: `C` cells of `dx_nm` | ramp | `2q` cells of `h` centred on the sphere (`q = ceil(radius / h) + pad`) | ramp |
`C` cells of `dx_nm`, with `gridN = 2 (C + ramp + q)`. The TF/SF box and the flux box sit INSIDE the fine block
(3 and 6 fine cells in from its edge; the flux box at least 2 fine cells outside the sphere, hence pad >= 7), so the
incident plane wave never crosses a ramp: only the scattered field does. The CPML (and the `FDTD_QSCA2` outer box, if
used) lie on the coarse cells: `C` must be at least `PML + 3` (15 with the default 12-cell PML); a smaller `gridN` is
refused with the name of the structure the grading would reach. The time step follows the smallest cell
(`dt = h / 2c` at the default Courant number 0.5), so for the same physical time the run needs as many steps as a
uniform run at `h`; use `FDTD_TIME_FS` or scale `nmax`. A graded run prints `[NU]` lines (layout, positions of the
TF/SF box and the flux box, the cell count a uniform grid of the same edge would need).

**Keep `dx_nm / h` at 3 or below when the uncertainty budget is below about 1e-4.** The fine -> coarse transition adds
an error to the cross-sections that grows linearly with the contrast (docs/limitations.md section 19): for the
dielectric sphere r = 40 nm with h = 1 nm and the default pad, the error against Mie is 1.9e-4 / 2.0e-4 / 3.0e-4 /
7.6e-4 at `dx_nm` = 2 / 3 / 4 / 6 nm (the uniform 1 nm grid: 2.3e-4). Above 3 the run prints a note.

```
# dielectric sphere r = 40 nm: 1 nm cells on the sphere, 3 nm elsewhere, 30000 steps of 1.67 as
FDTD_NU_FINE_NM=1 bin/femtowave --scene openspace 30000 3 158 50 40 20 3
python3 tools/graded_open.py layout 158 3 1 40 --steps 30000     # cells, distances, memory, the uniform equivalents
```

Supported on a graded grid: the three sphere scenes and vacuum, both DFT backends, `FDTD_QSCA2` and `FDTD_FARFIELD`
(face widths and node positions per sample), `FDTD_GRAPH`, `FDTD_RERUN_AT`, `FDTD_REPEAT`, `FDTD_PML_CELLS` (or `FDTD_PML_NM`, a depth in nm), `FDTD_SUBPIXEL=1` (dielectric sphere only, see CHANGELOG),
`FDTD_COURANT`, a non-default `--direction` / `--polarization` (the graded cube is symmetric, so the core run is the
same), the geometry audit. Refused with a message: the symmetry planes `FDTD_SYM_X` / `FDTD_SYM_Y`, oblique incidence
(`FDTD_INCIDENT_DIR`), the volume monitor `FDTD_VOLMON`, an odd `gridN`, a pad below 7. Accuracy, cost and what the
grading does not do: docs/limitations.md section 19.

### pbc

| layout | structure | main flags |
|---|---|---|
| `default` | one cylinder (axis along the propagation direction, z) per unit cell, in air | `--radius-um`, `--height-um`, `--period-um` (or `--nx --ny` cells); a cylinder wider than the cell is a uniform **film** (example 2) |
| `substrate` | spheres resting on a glass half-space (touching the surface) | `--particles-file` (one particle per line: `x_um y_um diameter_um`, the two in-plane coordinates and the **diameter**), `--period-um`, `--n-glass`, `--n-particle`, `--sigma-particle`; `--mirror 1` quarters the cell by symmetry (PEC planes normal to E, PMC planes normal to H) |

#### pbc: a graded z axis (fine cells on a thin layer)

A thin layer (a metal film, a coating) often needs cells far smaller than the rest of the cell column. `--dz-fine-nm`
refines z on the object only; everything else keeps `--dz-nm`:

| flag | meaning | default |
|---|---|---|
| `--dz-fine-nm h` | z spacing on the object (the cylinder's height, i.e. the film) and on `--z-fine-pad` cells each side of it; must be smaller than `--dz-nm`. 0 = uniform z (the old grid, bit for bit) | 0 |
| `--z-grading-ratio r` | largest ratio of neighbouring z spacings on the two ramps between `h` and `--dz-nm` (geometric, `h r, h r^2, ...`); `1 < r <= 1.2`, larger is refused | 1.2 |
| `--z-fine-pad n` | fine vacuum cells between the object and each ramp | 2 |
| `--z-interface-axis anchored\|legacy` | for structure files, place named layer faces on Yee zH planes or use the centred axis from the earlier layout | anchored for named layers on graded z, legacy otherwise |

The anchored layout reuses a compatible axis or adjusts the object grid to fit
the declared faces. It retains the coarse guard spacing and computes the
Courant step from the smallest resulting spacing. For the legacy axis,
`--require-z-interface-alignment 1` checks that each declared face lies on
zH. See [Structure file](structure_file.md#implemented-now-pbc).

Layout along z: the uniform layout of `--dz-nm` cells (PML, `--src-from-pml`, the TF/SF plane, `--src-to-mon`, the
reflection monitor, `--mon-to-obj`), then the ramp down, pad, object, pad in `h` cells, the ramp up, and the same
coarse gaps and PML on the other side. The ramps are inserted: every coarse gap keeps its cell count. The PML, the
TF/SF plane, both monitor planes and the 1-D incident line's ends stay on the coarse spacing (the run is refused if
they would not). On the legacy axis, the object must be a whole number of fine cells thick for its thickness to be exact
(`ceil(height / h)` cells are used, as with `--dz-nm`). The time step follows the smallest cell (0.99 of the 3-D
Courant limit with `h` on z); the default step counts use the z length in units of `h`. A graded run writes
`z_axis.txt` (every spacing and node position) next to the spectra and prints a `[z-grading]` line.

```
bin/femtowave_fp64 --scene pbc --radius-um 100 --height-um 0.04 --nx 8 --ny 8 --dx-nm 80 --dy-nm 80 --dz-nm 80 \
    --dz-fine-nm 10 --z-grading-ratio 1.189207115 --pml-thickness 24 --src-to-mon 20 --mon-to-obj 20 \
    --eps-inf 1 --wp 1.37e16 --gamma 1e14 --fmin-thz 20 --fmax-thz 40 --nfreq 200 --nmax 30752 --auto-stop-enabled 0
```

What it does not do (refused with a message): the substrate layout (and `--mirror`), `--scene pbc-oblique`,
`--scene openspace` with these flags (that scene grades x, y and z with `FDTD_NU_FINE_NM`, above), a non-default `--direction` / `--polarization`, the geometry audit (`FDTD_GEOM_AUDIT`). There is
no x or y grading. Accuracy and cost: docs/limitations.md section 18; exact discrete reference for a film:
`tools/graded_lattice.py`.

### pbc-oblique

Any number of `--layer z0 z1 eps` (planar layers across the cell, between the planes z0 and z1) and `--sphere cx cy cz r eps` (spheres, periodic by
minimum image), in cell units; later ones overwrite earlier ones where they overlap.

### Structure files and geometry flags

Structure files use `"nm"` or `"um"` and list named materials and ordered objects. Later objects win where they
overlap. See the [structure tutorial](structure_tutorial.md#every-supported-shape) for shape syntax.

| scene | available geometry input | shapes | scene restrictions |
|---|---|---|---|
| `openspace` | [scene code 5 and `--structure FILE`](structure_file.md#implemented-now-open-space) | sphere, ellipsoid, box, cylinder along x, y or z, polygon extruded along z, via, `repeat`; named layers; GDS import with `tools/gds_to_structure.py` | one dispersive and three constant-eps materials per run; default direction and polarisation; no symmetry planes, `FDTD_SUBPIXEL` or `FDTD_PASSIVE_HARMONIC` |
| `pbc`, default layout | [`--structure FILE` with `--height-um`](structure_file.md#implemented-now-pbc) | the same reader; objects inside the object region (`--height-um`), folded across the cell edges | uniform or graded z; named layers on graded z anchor to Yee zH planes by default; one dispersive and two constant-eps materials; default direction and polarisation; refuses `--mirror`, `--radius-um` and the geometry audit |
| `pbc --layout substrate` | [`--structure FILE` with `--height-um` and `--n-glass` for the substrate index](structure_tutorial.md#worked-file-3-pillars-on-glass--new) | the same reader; objects standing on the glass, z = height above the surface (0 ≤ z ≤ `--height-um`), folded across the cell edges | one constant ε for all objects; one device; default direction and polarisation; refuses `--particles-file`, `--mirror`, `--n-particle`, `--sigma-particle`, `--radius-um`, `--dz-fine-nm` and the geometry audit |
| `pbc-oblique` | [`--layer` and `--sphere` flags](#pbc-oblique) | planar layers and spheres in cell units | structure-file import is proposed |

Use the [host preview](structure_file.md#preview-a-structure-file) to inspect cell-centre shape slices before
running the solver. Solver material maps use the Yee positions of each electric-field component.

The [historical design proposal](structure_file.md#historical-design-proposal) includes `--dump-geometry` for
solver material maps. Cones, truncated cones, shape rotation and voxel import are also planned. The historical
acceptance requirement calls for **bit-identical** results when the same structure is specified with geometry
flags and with a file.

## 6. Materials

| where | how |
|---|---|
| dielectric (real ε) | open space: scene 3 (ε = 2.25); pbc: `--n-particle`, `--n-glass`; pbc-oblique: the `eps` of each shape |
| built-in Drude | open space: scene 1 (silver-like: ε∞ 9.04603, ωp 1.5779×10¹⁶ rad/s, γ 5×10¹³ rad/s); pbc: doped silicon from `--n-cm3` (default 6e17 cm⁻³, mobility model inside), or set `--eps-inf --wp --gamma` directly |
| any dispersive fit | a JSON file in `materials/` format (`drude` or `pole_residue`): open space `FDTD_MATERIAL_JSON=file`, pbc `--material-json file` |

Run `tools/check_material_json.py materials/<file>.json` before using a new fit. With the project's
`e^{+iω t}` phasor convention, positive Im(ε) means loss, negative Im(ε) means gain, and zero means neither.
The default command requires all three checks to pass.

- **Selected band.** Im(ε) must be strictly positive at every wavelength sampled in 0.5 nm steps
  from the lower band edge. The default band is 300–900 nm. Use `--band LO HI` to set the band in nanometers.
- **Model.** Each pole in a pole-residue fit must satisfy Re(a) ≤ 0, or the Drude damping rate γ must be ≥ 0.
- **Courant number.** The requested Courant number `S` (default 0.5, set with `--courant S`) must satisfy
  `S <= 0.98 * sqrt(eps_inf / 3)`. This check uses the model's `eps_inf` and a 0.98 factor on the
  three-dimensional centered-Q stability limit.

A separate logarithmic scan samples 0.1–20 µm. Negative Im(ε) at any of these samples produces a warning
by default and causes failure with `--strict`. A pass establishes that the required checks succeeded at
the selected settings. The scans establish the sign only at their sampled wavelengths, so even a strict pass
provides no continuous-band passivity proof. See [Materials](materials.md) for the model assumptions and
validation results.

## 7. Incidence: direction and polarisation

| scene | direction | polarisation |
|---|---|---|
| `openspace` | `--direction` (default +z); oblique with `FDTD_INCIDENT_DIR=mx,my,mz` (integer vector, e.g. `1,0,2`) | `--polarization` (default x); with an oblique direction `FDTD_INCIDENT_POL` |
| `pbc` | `--direction` (default +z), normal to the periodic plane | `--polarization` (default x) |
| `pbc-oblique` | `--direction` +z or −z; `--deg` at `--lref`, azimuth `--phi` measured from +x towards +y | `--pol s` or `p` |

Symmetry planes in open space (`FDTD_SYM_X=1`: a PEC plane normal to E; `FDTD_SYM_Y=1`: a PMC plane normal to H, for the
default +z / Ex) halve or quarter the run for a symmetric object at normal incidence; they refuse to start in any other
situation.

## 8. Outputs

Open-space debug snapshots (`FDTD_OPEN_DUMP_AT`) produce `dump_<step>.bin`.
Each file stores Ex, Ey, Ez, Hx, Hy and Hz in that order. For each component,
the solver writes owned x planes in slab order, including each plane's stored
transverse extent. Samples use the build's field scalar type, fp32 or fp64.

| scene | file | columns |
|---|---|---|
| `openspace` | `fdtd_spectra*.dat` | `lambda_nm EXT ABS SCA` (efficiencies: cross-section / πr²) |
| `pbc` | `output/<case>/…spectra….dat` (or `--output-dir`) | `freq_THz R T A` and the complex r, t with their phases |
| `pbc-oblique` | `--out` file | `omega lambda_cells lambda_nm theta_vac_deg R T R+T S_inc`; one row per frequency, each at its own angle (below) |
| `pbc --layout substrate` | `substrate_flux.dat` | total reflection and transmission from integrated plane flux, plus specular R0 and T0 ([definitions](capabilities.md#pbc-substrate-outputs-flux)) |
| `pbc-oblique --monitor orders` or `order0` | `<out stem>_orders.dat` | R and T per retained order. By default `orders` retains bins that propagate at the upper band edge on the Yee lattice. `order0` keeps only the specular bin. The alternate core supports `plane` only. |
| `pbc`, `--field-monitor-enabled 1` | `yz_field_Ex.csv`, `yz_field_Ey.csv`, `yz_field_Hy.csv`, `yz_field_meta.txt` | single-frequency field maps (below) |

**pbc-oblique: one angle per row.** k_par is fixed by `--deg` at `--lref`, so the vacuum angle of row ω is
sin θ = |k_par| c / ω (column 4; −1 where |k_par| > ω, i.e. evanescent in vacuum). The first header line carries
`kx= ky= pol= S=`; the comment lines after it state k_par, the angle formula and the polarisation convention (s: E
perpendicular to the plane of incidence; p: E in it). `tools/o4gate.py dtmm` evaluates the reference at each row's own
angle and refuses to judge a file whose angle column or `pol=` does not match; `tools/tmm.py` is normal incidence only
and refuses a pbc-oblique file.

**pbc field monitor** (off by default; `--field-monitor-enabled 1`, `--field-monitor-i I` (x index, default Nx/2),
`--field-monitor-freq-thz F` (default mid-band)). Only in the default orientation (+z, E along x). Each file is a
y–z plane at x index `I`: one line per z index k = 1…Nz (CPML included), one comma-separated column per y index
j = 1…Ny. The value is |Σₙ Fⁿ e^(−iω dt (n−1))| over the steps actually run (a running DFT at one frequency, no dt
factor, no normalisation, phase advanced by products in the working precision), at the grid frequency nearest to `F`
(`actual_freq_thz` in `yz_field_meta.txt`).

| file | component | meaning (incident E along x, H along +y) | Yee sample (x, y, z), cells |
|---|---|---|---|
| `yz_field_Ex.csv` | Ex | co-polarised E | (I, j − ½, k − ½) |
| `yz_field_Ey.csv` | Ey | cross-polarised E: zero in the incident wave, only what the structure adds | (I − ½, j, k − ½) |
| `yz_field_Hy.csv` | Hy | co-polarised H | (I, j − ½, k) with a fixed run length; (I, j − ½, k − ½), the mean of k − 1 and k, with auto-stop |

(Positions in the offsets of the geometry audit, `"yee"` in `src/scene_pbc.cu`.) Ex and Hy are the co-polarised pair;
Ey is the original cross-polarised map, kept under its old name. `yz_field_Ex.csv` is new; the other two files
and the first six lines of `yz_field_meta.txt` are unchanged, and the meta file now also lists the components.

## 9. Is my result right?

FDTD always produces *a* spectrum. Whether it is the right one is a separate question, and these checks are cheap:

1. **Compare with an exact answer when one exists.** A sphere → `tools/mie.py`; a film → `tools/tmm.py` (normal
   incidence) or `tools/o4gate.py dtmm` (oblique). The examples show the commands. To judge a change between two
   sphere spectra, `tools/mie_band_metrics.py` compares both against the same-material Mie result; its default profile
   is RMS-only (peak heights and FWHMs are printed, not judged). `--profile resonance` with `--max-peak-error-ratio`
   and `--max-fwhm-error-ratio` (optional absolute `--max-peak-error`, `--max-fwhm-error`) also requires EXT and SCA
   peak height and width to move toward Mie; an unmeasurable width gives CANNOT JUDGE (exit 2, FAIL is exit 1). A
   sampled peak and width depend on the wavelength spacing: check that they no longer change when the spacing near
   the resonance is halved, for the simulation and the reference alike.
2. **Halve the cell.** For a smooth structure the error should drop by about 4 (the scheme is second order). If it
   does not, the result is not converged, whatever it looks like.
3. **Run longer.** Resonances ring. If doubling the steps changes the spectrum, the first run was too short. Diffracting
   periodic structures can need 10⁵–10⁶ steps ([`limitations.md`](limitations.md) §17).
4. **Lossless check.** With no absorbing material, R + T = 1 (pbc-oblique) or ABS ≈ 0 (open space) — but in `pbc`,
   A is defined as 1 − R − T, so there it proves nothing.
5. **Try to make it fail.** Change something that *should* change the answer (the radius, the thickness) and confirm
   the comparison notices. A comparison that cannot fail is not a check.

## 10. Speed and memory

The production binary runs the periodic scene at about 3600 million cell-updates per second on an RTX 3060 (40.7 M
cells), and the open-space scene at about 1970 (dielectric) and 1490 (Drude) (job 405). The table in the README gives the measured
numbers and how they were measured. The open-space DFT buffers are sized automatically to a quarter of the free GPU
memory. (A per-cell memory figure for each scene is **(planned)**: it has not been measured, so it is not quoted.)

### Domain decomposition and several GPUs

Both grid scenes can cut the grid into **slabs along one axis** and run one slab per GPU of the same node (no MPI, no
multi-node). The periodic scene cuts along z (the only axis with boundaries, sources and monitors), the open-space
scene along x (its slowest memory index, so a halo plane is one contiguous copy). Each slab holds its own fields,
exchanges one plane of H and one plane of E with its neighbours per step, and the monitors are assembled on device 0.
Default: one domain, one GPU, nothing changes.

| | `--scene pbc` (z slabs) | `--scene openspace` (x slabs) |
|---|---|---|
| number of GPUs (device d runs slab d) | `FDTD_PBC_DEVICES=N` | `FDTD_OPEN_DEVICES=N` |
| number of slabs on **one** GPU (testing; slower) | `FDTD_PBC_DOMAINS=N` | `FDTD_OPEN_DOMAINS=N` |
| explicit split planes instead of the equal split | `FDTD_PBC_SPLIT=k1,k2,...` | `FDTD_OPEN_SPLIT=i1,i2,...` |
| boundary planes first, halo copy overlaps the interior (default 1) | `FDTD_PBC_MG_OVERLAP=0/1` | `FDTD_OPEN_MG_OVERLAP=0/1` |
| halo copy call: `peer` (default) or `uva` | `FDTD_PBC_MG_COPY=peer\|uva` | `FDTD_OPEN_MG_COPY=peer\|uva` |
| capture one CUDA graph across the devices (default 0: launches issued directly) | `FDTD_PBC_MG_GRAPH=0/1` | `FDTD_OPEN_MG_GRAPH=0/1` (with `FDTD_GRAPH=1`) |
| when the chunked-DFT signal slices reach device 0: at the chunk `flush` or every `step`; default `auto` = `step` on grids of at least 8 M cells, `flush` below (both bit-identical; the log line says which was chosen) | — | `FDTD_OPEN_MG_SCOPY=auto\|flush\|step` |
| test-only fault injection (must make the output differ; never set in production) | `FDTD_PBC_MG_BUG=skip_h_halo\|local_k\|no_wait` | `FDTD_OPEN_MG_BUG=skip_h_halo\|local_i\|no_wait` |

```sh
FDTD_PBC_DEVICES=4 bin/femtowave --scene pbc --dx-nm 20 --dy-nm 20 --dz-nm 20 --pml-thickness 24 \
                                  --src-from-pml 4 --src-to-mon 20 --mon-to-obj 56 --nfreq 500 --nmax 2000 --output-dir out/
FDTD_OPEN_DEVICES=2 bin/femtowave --scene openspace 2000 1 280 50 40.0
FDTD_OPEN_DEVICES=3 FDTD_OPEN_SPLIT=45,95 bin/femtowave --scene openspace 2000 1 140 50 40.0   # unequal slabs 1-45, 46-95, 96-140
```

**Rules.**

* `FDTD_*_DEVICES=N` uses CUDA devices 0 … N−1 (choose them with `CUDA_VISIBLE_DEVICES`). With `N` devices there are
  exactly `N` slabs: `FDTD_*_DOMAINS`, if set, must equal `N`, and `FDTD_*_SPLIT` must give `N−1` planes. Fewer visible
  devices than `N` is an error.
* **Split planes.** A split plane `s` means slab d ends with plane `s` and slab d+1 starts with `s+1`. The equal split
  `round(N_axis · d / N)` is moved to the nearest admissible plane; an explicit plane that is not admissible is refused
  with the reason. A plane is **not admissible** when a slab boundary would cut: the absorbing (CPML) slabs and their
  first interior plane (each CPML slab belongs whole to the end slab); the TF/SF source plane and its H partner; a
  monitor plane and its H partner (`pbc`: k_ref, k_trn, the substrate flux planes; `openspace`: the flux-box faces and
  the `FDTD_QSCA2` box faces); the 1-D hard source neighbourhood (`pbc`); the open-space x symmetry plane
  (`FDTD_SYM_X`, no admissible plane at all). The message names the plane and the feature it would cut.
* **Refused with several devices** (clear message, non-zero exit): `pbc`: `--layout substrate`; a build with
  `-DFDTD_PBC_FASTDIV` but without `-DFDTD_PBC_REMAP` (also with several slabs on one GPU). `openspace`: the discrete
  plane wave (`FDTD_INCIDENT_DIR`), `FDTD_SYM_X`, `FDTD_RERUN_AT` (also with several slabs on one GPU). Both: devices
  that cannot access each other's memory (`cudaDeviceCanAccessPeer = 0` between neighbouring slabs, or between device 0
  and any device): use a node whose GPUs are peers (PCIe switch or NVLink).
* **The result does not depend on the decomposition.** `N` devices, `N` slabs on one GPU and one domain write
  bit-identical output files (every spectrum, monitor and map; `build_info.txt` and the diagnostic
  `probe_timeseries.csv` excepted). This is a verified gate, not a tolerance: on V100 nodes it held for 1, 2, 3 (unequal
  split) and 4 slabs/devices in every scene case of the acceptance jobs, with overlap on and off, both copy calls, the
  per-step slice copy, the CUDA-graph paths and the fp64 acceptance tiers. One caveat for the open-space chunked DFT:
  the chunk length T is sized from the free memory of device 0, so several slabs on **one** GPU could pick a smaller T
  than one domain on a grid where the buffers are near the quarter-of-memory rule; pin it with `FDTD_C32_T` when
  comparing such runs.
* **Measured multi-device scaling.** In [MG2a](performance_record.md#mg2a), the 500-step fp32 periodic case
  (350 × 350 × 332 cells in x × y × z order, 500 monitor frequencies) measured H+E kernel speedups of
  1.88× on two devices and 3.23× on four, relative to one device. The four-device whole loop measured
  3.18× and 24.1 GCUPS. On the 96 M-cell grid with 15 nm spacing, the H+E speedups were 1.92× and 3.30×.
  [MG2a and open-space jobs MG3a/MG3b](technical_notes.md#domain-decomposition-and-multi-gpu-docs-108-110-113-jobs-mg1a-c-mg1o-o4-mg2a-b-mg3a-b)
  list the kernel and whole-run comparisons, including graph launches on the smaller open-space grid.
* **What the run prints.** `[mg] domains=N  split ...` (the planes chosen), `[mg] devices=N  ids=[..]
  canAccessPeer=[..]  copy=peer|uva|d2d`, `[mg] overlap=on|off  graph=...` (open space adds `scopy=` and a line on
  where the monitors are merged; the periodic scene prints which device owns the monitors). `build_info.txt` gets
  `mg_devices: N overlap|no-overlap`.
* The periodic-kernel build flags `-DFDTD_PBC_HOIST_H -DFDTD_PBC_STCS -DFDTD_PBC_MATPACK` are independent of the
  decomposition. They are the default when `tools/build_v1.sh` targets `sm_70` (Tesla V100: bit-identical and 6 % faster
  on the periodic step, jobs S1b / MG1c / MG6). For `sm_86` (RTX 3060) the default is `-DFDTD_PBC_HOIST_H` alone
  (bit-identical, 5.4 % faster there; the other two do not help on that card, jobs 454 / 455); other architectures stay
  off until their own speed gate has been measured. `FDTD_PBC_EXTRA` overrides either way, and `build_info.txt` records
  the flags as `pbc_kernel_flags:`.
* **CPML-specialized launches (periodic scene, one GPU).** Each half step can be issued as three launches (low CPML,
  interior without CPML code, high CPML); every plane is still updated once with the same expressions, so the output
  files are byte-identical. `FDTD_PBC_SPLIT_CPML=1` forces it (refused with several GPUs or slabs, and with
  `-DFDTD_PBC_FASTDIV` without `-DFDTD_PBC_REMAP`), `=0` turns it off. Unset, it follows the build: on for a one-GPU,
  one-slab run when the build defines `-DFDTD_PBC_SPLIT_CPML_DEFAULT`, which `tools/build_v1.sh` does for `sm_70` only
  (Tesla V100, long same-node runs L32: median whole-run time 6.7 % lower at dx 40 nm and 7.6 % at dx 20 nm, 6 of 6
  paired wins). The RTX 3060 showed no gain (job 469), so `sm_86` keeps it off; the fp64 build does not use the flag.
  `build_info.txt` records `split_cpml: 0|1` and where the choice came from.

### Open-build execution controls

For `pbc` and `openspace`:

> The open build has no time blocking; setting FDTD_PBC_TB or FDTD_OPEN_TB to a nonzero value stops the run with an error.

In the periodic scene:

- `FDTD_PBC_DOM_DEV=q0,q1,...` maps each z slab to a device. List one device
  index per slab, starting at 0. Each successive index stays the same or
  increases by 1, and every selected device must appear.
- `FDTD_PBC_DEVICE_STEP=1` enables the device-owned step counter. Use
  `--auto-stop-enabled 0` for fixed-length execution.

In open space:

- `FDTD_OPEN_FUSED=0` selects the default separate kernels. Values `1`, `2` and `3`
  select fused H and nondispersive E kernels for eligible whole-slab updates.
  `2` uses stride indexing. `3` also uses periodic-scene thread ordering.
- With `FDTD_OPEN_FUSED=3`, `FDTD_OPEN_JB` sets planes per block. Use a power of
  two from 1 to 256.
- `FDTD_OPEN_WALLTIME=1` reports wall-clock time for the time loop.
- `FDTD_OPEN_DUMP_AT=s1,s2,...` writes full field snapshots at the listed steps.
  See [field outputs](#8-outputs) for the binary layout.
- `FDTD_DRUDE_UNFUSED` selects the separate save-E, E-update and Q-update kernels
  for Drude tests. Leave it unset to use the default fused update.
- `FDTD_HALFSTEP_PHASE` scales the H phase correction for the E/H half-step
  offset. It defaults to 1. Use 0 to disable the correction in tests.
- `FDTD_FLUX_EDGE_W` weights flux-box edge samples. The default is 0.5.
  The earlier convention used 1.
- `FDTD_NTFF_GPU=1` runs the far-field projection on the GPU. Set a positive
  `FDTD_FARFIELD` value and use one GPU.
- `FDTD_LEAKPROBE=N` samples discrete incident plane-wave leakage every N steps.
- `FDTD_B3=bx,by,bz` overrides the field-update block shape for tests. Use
  1 to 1024 threads per block.
- `FDTD_STOP_AT=K` installs a test callback that requests a stop at positive
  step K. CUDA Graph mode refuses this callback.

## 11. Examples

| # | example | scene | reference |
|---|---|---|---|---|
| 1 | [Mie scattering from a sphere](../examples/registered/01_mie_sphere/README.md): dielectric, Drude, silver from a file | `openspace` | Mie (`tools/mie.py`) |
| 2 | [Thin film R / T / A](../examples/registered/02_thin_film_RTA/README.md): absorbing film at normal incidence, lossless film at 0° and 30° (s, p) | `pbc`, `pbc-oblique` | TMM (`tools/tmm.py`, `tools/o4gate.py`) |
| 3 | [Quarter-wave Bragg mirror](../examples/registered/03_bragg_mirror/README.md): 8 pairs n_H 2.0 / n_L 1.5, lossless, normal incidence; the stop band against the exact discrete TMM | `pbc-oblique` | discrete TMM (`tools/o4gate.py dtmm`) |
| 9 | [Thermo-optic phase shifter](../examples/registered/09_thermo_optic_phase_shifter/README.md): dn_eff/dT of TE0 / TM0 against width and the π-phase budget L_π·ΔT_π | host mode solver (`src/mode_solver.hpp`), no GPU | re-solved derivative vs the exact discrete eigenvalue derivative; linearity; grid |
| 11 | [Waveguide bend](../examples/registered/11_waveguide_bend/README.md): bend mode by conformal transformation, straight-to-bend junction loss against radius (radiation not modelled) | host mode solver (`src/mode_solver.hpp`), no GPU | straight limit R → ∞, R⁻² law, y parity, domain size |

The Bragg mirror passed the registered fp32 and fp64 discrete transfer-matrix comparisons in [job 456](../examples/registered/03_bragg_mirror/README.md).

Each example is a folder with `README.md` (what it shows and what numbers to expect), `run.sh` (the exact commands;
exit code 0 means every comparison was within its tolerance) and `plot.py`.

## 12. Troubleshooting

| symptom | likely cause |
|---|---|
| `build first: tools/build_v1.sh` | the binaries are not there yet |
| `FATAL: --scene pbc: unknown option ...` | a misspelt option, or one that belongs to another scene (e.g. `--layer` is a `pbc-oblique` option). Every scene rejects options it does not know, and every `pbc` option takes one value |
| `centered-Q stability condition not satisfied` | the material's ε∞ is below 1; lower the Courant number (`FDTD_COURANT`), see `materials.md` |
| NaN or huge values | a material with the wrong sign convention (check it with `tools/check_material_json.py`) |
| spectrum changes when you run longer | the run was too short; see section 9 |
| `--mirror 1 requires --layout substrate` | mirror planes exist only for the substrate layout at normal incidence |
