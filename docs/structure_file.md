# Structure file

**Status: implemented for `--scene openspace`** (scene code 5, `--structure FILE`) **and `--scene pbc`**
(`--structure FILE`, #58). The [reference](reference.md#structure-files-and-geometry-flags) lists supported scene,
layout and flag combinations. `pbc-oblique` reads its `--layer` and `--sphere` flags. The historical design proposal
follows the implemented workflows.

## Implemented now (pbc)

```sh
bin/femtowave --scene pbc --structure examples/07_structure_file/structures/pbc_metasurface.json --height-um 0.12 \
    --nx 20 --ny 20 --dx-nm 20 --dy-nm 20 --dz-nm 5 ...
```

* In the default layout, `--height-um` is the **object region**: every object must lie within
  ±height/2 in z about its centre (refused otherwise), so the run has the layout of the built-in cylinder of the same
  height. x, y are measured from the centre of the unit cell (`--nx`·`--dx-nm` by `--ny`·`--dy-nm`).
* **Periodic folding**: an object that reaches the cell edge is folded (its images one period away are tested too),
  so a film wider than the cell, or a particle across the edge, comes out periodic. Objects inside the cell are never
  folded, so their maps are exactly those of a plain membership test.
* Materials: at most **one dispersive** (inline `drude` → the scene's `--eps-inf/--wp/--gamma`; a `file` →
  `--material-json`; giving those flags as well is refused) and **two constant eps** values (the table rows the
  substrate layout uses).
* With `--layout substrate` (new): the objects stand on the layout's glass; z is the height above the surface, one
  constant ε, uniform z, no `--dz-fine-nm` / `--particles-file` / `--mirror` / `--n-particle` / `--sigma-particle` (docs/structure_tutorial.md, example 15).
* With `--dz-fine-nm` and named layers, the default layout places each declared
  layer face on a Yee zH plane. It reuses a compatible axis or constructs one
  subject to the grading and coarse guard constraints. An infeasible axis,
  unused layer or layer outside the simulated height is refused.
  `--z-interface-axis legacy` selects the earlier centred grid. In that mode,
  add `--require-z-interface-alignment 1` to check the faces on the chosen grid.
  Uniform z and files without layers retain their earlier default layout.
* Refused with `--structure` in the default layout: `--mirror`, `--radius-um` (the built-in cylinder's
  flag), the geometry audit; `--direction` / `--polarization` other than the default.
* **Acceptance requirement** (TODO(gpu)): compare the built-in cylinder and Example 2 film with their file
  equivalents using the same geometry, grid and material. Put the Drude parameters in the file's material
  declaration for the file run. Supply the matching `--eps-inf`, `--wp` and `--gamma` flags for the built-in run.
  The file-side parser refuses duplicate dispersive options. Require byte-identical outputs and, separately,
  require the centre and folded corner sphere's R and T to agree within 1e-5 (GEO2).

## Implemented now (open space)

```sh
bin/femtowave --scene openspace 60000 5 140 50 45.0 --structure examples/07_structure_file/structures/ag_dimer.json
```

* **Positional arguments as before**, with scene code `5`. `radius_nm` is the **enclosing radius**: every object must lie
  inside the sphere of that radius about the centre (the run is refused otherwise, with the reach it needs). It sets
  what the built-in sphere's radius sets today: the TF/SF and flux-box margins, the fine block of a graded grid
  (`FDTD_NU_FINE_NM`), and the reference area of the cross-sections, **Q = sigma / (pi radius_nm^2)** (multiply by
  pi radius_nm^2 for sigma in nm^2).
* **Coordinates**: `"units": "nm"`, offsets from the centre of the domain, axes of the default frame (light along +z,
  E along x). `--direction` / `--polarization` other than the default are refused with a structure file in this
  version (the objects would have to be rotated with the frame).
* **Materials**: `{ "eps": x }` (real, x >= 1), `{ "file": "....json" }` (a material file, path relative to the
  structure file), `{ "drude": { "eps_inf": ..., "omega_p_rad_s": ..., "gamma_rad_s": ... } }`; `"vacuum"` is
  predefined. Per run: at most **one dispersive** material (file or drude) and **three different constant eps** values.
  `FDTD_MATERIAL_JSON` and `FDTD_DRUDE_GAMMA` are refused together with a dispersive material in the file (one place
  for the material).
* **Units**: `"nm"` or `"um"`, for every length in the file.
* **Layers** (optional): `"layers": { "M1": [z0, z1], ... }` names z intervals, a package stack; they place nothing by
  themselves. The Python builder's `stack(z0, [(name, thickness), ...])` writes consecutive layers.
* **Shapes**: `sphere` (`center`, `radius`), `ellipsoid` (`center`, `semi_axes`), `box` (`center`, `size`, axis-aligned),
  `cylinder` (`center`, `radius`, `height`, **`axis`: "x", "y" or "z", required**),
  `polygon` (`vertices`: three or more `[x, y]`, and either `"layer"` or `"z": [z0, z1]`; extruded along z; even-odd
  rule with half-open edges, so two polygons sharing an edge never both claim a sample on it),
  `via` (`center`: `[x, y]`, `radius`, and either `"from"` + `"to"` layers or `"z"`; a z cylinder through both layers
  and everything between). Any object: `name` (required,
  unique), `material`, optional `repeat: { "count": n, "step": [dx, dy, dz] }` (copy c sits at center + c * step).
  Later objects win where they overlap. Membership is sampled at each E component's Yee position, as for the
  built-in sphere (staircase; no sub-cell averaging).
* **Refused** with a structure file: `FDTD_SYM_X`, `FDTD_SYM_Y` (they assume a symmetric object), `FDTD_SUBPIXEL`,
  `FDTD_PASSIVE_HARMONIC` (built for the solid sphere).
* **Printed**: one `[STRUCT]` line per material and per (expanded) object with its reach, the material ids, and the
  file's FNV-1a hash (also in `build_info.txt`).
* **Acceptance requirement** (the rule of docs/reference.md section 5): the four built-in scenes written as files
  (`examples/07_structure_file/structures/s1..s4`) and the material-file sphere must give byte-identical spectra to
  the positional scene codes. TODO(gpu): the job that runs this.
* Host checks: `.github/ci/structure_checks.sh` (reader, refusals, shapes, reverse tests).
* **GDS import**: `tools/gds_to_structure.py layout.gds layermap.json -o structure.json` turns every polygon (and path)
  of the mapped GDS layers into `polygon` objects on the layers of a stack, via layers into polygons through the layers
  they connect (or, with `"as": "via"`, into equal-area `via` cylinders), optional `fill` layers over the layout's
  bounding box; unmapped layers are listed and skipped. The layer-map format is at the top of the script. Needs
  `gdstk` (`pip install gdstk`). Checked by `tests/host/test_gds_to_structure.py` (in `.github/ci/python_checks.sh`).

Differences from the proposal below: the cylinder has an `axis`; `ellipsoid`, `box`, `polygon`, `via`, named `layers` and `"um"` are in the first version;
`units: "cells"`, `slab`, `halfspace` and `stack` are not read by open space (an open-space object must be finite).

## Preview a structure file

From the repository root, run this host preview with NumPy and Matplotlib installed:

```sh
python tools/structure_preview.py examples/07_structure_file/structures/pbc_metasurface.json \
  --scene pbc --cell 400 400 --z -80 80 --dx-nm 5 \
  --slice xy:0 --slice xz:0 --out metasurface.png
```

The PNG shows cross-sections sampled at cell centres. The solver's material maps sample each electric-field
component's Yee positions, so the samples can differ at shape boundaries. The preview inspects shapes and is
independent of the solver's run configuration. The [structure tutorial](structure_tutorial.md) also gives
commands for open space (`--scene openspace`) and pillars on glass (`--scene pbc-substrate` in the preview).

## Historical design proposal

The sections below preserve the draft interface and its acceptance requirements. Use the reference and the
implemented workflows above for commands supported in this version.

### What it is for

Today each scene builds its structure from its own flags: `pbc` from one cylinder (or spheres on glass from a particles
file), `pbc-oblique` from `--layer` and `--sphere` in cell units, `openspace` from a scene code. The structure file
would let all three scenes read one description alongside their own flags.

Four decisions shape the format:

1. **The file says what is there; the command line says how it is lit and measured.** Materials and geometry go in the
   file. Grid spacing, run length, source, band, angle, polarisation, monitors and output stay on the command line,
   exactly as today. One structure can then be run in every scene and at every resolution without editing it.
2. **Every structure the scenes build today, written as a file, gives bit-identical output** (the acceptance rule
   already fixed in docs/reference.md §5). So the first version adds no shape that the scenes cannot build today, and
   `--structure FILE` sits next to the old flags; it does not replace them.
3. **One coordinate convention**, the one every scene already uses: light along +z, E along x, periodic plane x–y
   (docs/reference.md §4). Positions are in the user's frame; `--direction` keeps working as it does now.
4. **The reader is strict.** The material reader already refuses a missing field and has no defaults
   (`docs/materials.md`). The structure reader goes one step further: an unknown key, a missing unit, a material name
   that is not defined or a shape a scene cannot build is a fatal error naming the key's path.

### How a file reads

A structure file should be readable without this page. The rules that keep it so:

* **In the order the light meets it.** Light travels along +z, so objects are listed from the source side to the far
  side (bottom to top in z). A reader of the file goes through the structure the way the wave does.
* **One object per line**, each with a `name`, so an error message or a geometry dump can point at it.
* **Thicknesses where the structure is layered, coordinates where it is not.** A stack of films is written as its
  thicknesses, in order, from one starting plane; particles are written by their centres.
* **Units once, at the top.** No number in the file carries its own unit, and none is converted silently.
* **Nothing hidden.** No defaults for geometry or materials; the only predefined name is `vacuum`.

### The format

JSON, as the manual already plans and as the material files are. One object with four keys:

```json
{
  "femtowave_structure": 1,
  "units": "nm",
  "materials": { "...": "..." },
  "objects":   [ "..." ]
}
```

| key | meaning |
|---|---|
| `femtowave_structure` | format version (an integer). A reader refuses a version it does not know |
| `units` | `"nm"` or `"cells"` for every length in the file. `"cells"` is what `pbc-oblique` uses today; a file in nm needs `--dx-nm` on the command line to be run there |
| `materials` | named materials (below). `"vacuum"` is predefined (ε = 1) and is the background |
| `objects` | an ordered list of shapes. **Later objects win where they overlap**, the rule `pbc-oblique` already applies to `--layer` and `--sphere` |

#### Materials

Each material refers to what femtowave already reads; the file adds names, not a new material model.

```json
"materials": {
  "glass":  { "eps": 2.25 },
  "high":   { "eps": 4.0 },
  "dSi":    { "file": "materials/si_drude.json" },
  "silver": { "file": "materials/Ag_SCP_M3.json" }
}
```

| form | meaning | scenes |
|---|---|---|
| `{ "eps": x }` | constant, real ε | all |
| `{ "file": "materials/….json" }` | a material file in the existing schema, checked with `tools/check_material_json.py` | `pbc`, `openspace` (`pbc-oblique` has real ε only and refuses it) |

A path is relative to the structure file. The name is only a label; what goes into `build_info.txt` is the resolved
file and its content hash, so a result can still be traced to the exact parameters.

#### Objects

Every object has `"shape"` and `"material"`; the rest depends on the shape. First version: the shapes the scenes
build today.

| shape | keys | today's equivalent |
|---|---|---|
| `slab` | `z: [z0, z1]` — fills the whole periodic cell between two planes | `pbc-oblique --layer z0 z1 eps`; `pbc` cylinder wider than the cell (example 2 part a) |
| `sphere` | `center: [x, y, z]`, `radius` | `pbc-oblique --sphere`; `openspace` scenes 1 and 3; `pbc` substrate particles |
| `cylinder` | `center: [x, y, z]`, `radius`, `height` (axis along z) | `pbc` default layout |
| `halfspace` | `z_below: z` — everything below the plane | `pbc --layout substrate` glass |
| `stack` | `start_z`, `slabs`: an ordered list of `{ "material", "thickness" }` (or a nested `{ "repeat": n, "slabs": [...] }`), laid down along +z from `start_z` | several `pbc-oblique --layer` flags; the film of example 2 is a stack of one |

Two keys apply to any object:

* **`"repeat": { "count": n, "step": [dx, dy, dz] }`**: n copies, each shifted by `step` from the one before, for a
  row of particles or any other object (a layered period is better written as a `stack`, which needs no step).
* **`"name"`**: a label used in error messages and in `--dump-geometry` output.

After the first version, in this order, each with its own acceptance test: box, ellipsoid, cylinder along any axis,
cone / truncated cone, polygon extruded along an axis, rotation for any shape, and the voxel import (an array of
material indices) that docs/reference.md §5 lists.

#### Proposed Bragg mirror example

`vacuum | (H L)^8 | vacuum`, the stack that `examples/registered/03_bragg_mirror` writes as sixteen `--layer` flags:

```json
{
  "femtowave_structure": 1,
  "units": "cells",
  "materials": {
    "H": { "eps": 4.0 },
    "L": { "eps": 2.25 }
  },
  "objects": [
    { "name": "mirror", "shape": "stack", "start_z": 115.5, "slabs": [
        { "repeat": 8, "slabs": [
            { "material": "H", "thickness": 9 },
            { "material": "L", "thickness": 12 } ] } ] }
  ]
}
```

The proposed reader would expand the stack to sixteen slabs (115.5–124.5 H, 124.5–136.5 L, …, 271.5–283.5 L)
and print them so the expansion could be checked. The command below illustrates the draft interface.

```text
femtowave --scene pbc-oblique --structure dbr.json --nx 2 --ny 2 --nz 400 --taper 0.5 --lref 60 --deg 0 --pol s \
          --nf 241 --steps 32000 --out dbr.dat
```

**Proposed acceptance requirement.** `dbr.dat` must be byte-identical to the output of the command with sixteen
`--layer` flags in `examples/registered/03_bragg_mirror/run.sh`.

#### Proposed spheres-on-glass example (`pbc --layout substrate`)

```json
{
  "femtowave_structure": 1,
  "units": "nm",
  "materials": { "glass": { "eps": 2.25 }, "particle": { "eps": 4.0 } },
  "objects": [
    { "name": "substrate", "shape": "halfspace", "material": "glass", "z_below": 0 },
    { "name": "p1", "shape": "sphere", "material": "particle", "center": [0, 0, 50], "radius": 50 }
  ]
}
```

The values here are placeholders that show the form, not a validated case. How today's substrate layout places the
glass surface and the particles in z, and how its `--n-particle` / `--sigma-particle` map onto a material, has to be
read from `src/` before the mapping table below is final (open question 1).

### Proposed command line

| proposed flag | proposed behaviour |
|---|---|
| `--structure FILE` | read the structure from FILE. It refuses to start if any structure flag of the old form is also given (`--layer`, `--sphere`, `--radius-um`, `--height-um`, `--particles-file`, `--n-glass`, …): one source of geometry per run |
| `--dump-geometry` | write the material maps through the centre in x, y and z (PNG and CSV) and exit without running; works with the old flags too, so both can be compared on screen |

### Proposed mapping from flags to files

The planned `tools/structure_from_flags.py` would write a file for a command that uses geometry flags. The
proposed acceptance test would run the flag-based command and its file-based equivalent and compare their outputs
byte for byte, in both precisions, for every case in the golden sets and every example.

| existing flags | proposed file equivalent |
|---|---|
| `pbc-oblique --layer z0 z1 eps` (one or several, not overlapping) | `slab`, or one `stack`; `"units": "cells"` |
| `pbc-oblique --sphere cx cy cz r eps` | `sphere`, `"units": "cells"` |
| `pbc` default: `--radius-um --height-um` + Drude / `--material-json` | `cylinder`; the material from the Drude parameters (open question 2) or `{ "file": … }` |
| `pbc --layout substrate`: `--particles-file`, `--n-glass`, `--n-particle` | `halfspace` + one `sphere` per particle line (diameter / 2 → `radius`) |
| `openspace` scene 3 (dielectric sphere, ε 2.25) | `sphere` with `{ "eps": 2.25 }` at the box centre |
| `openspace` scene 1 (Drude sphere; `FDTD_MATERIAL_JSON`) | `sphere` with `{ "file": … }` |
| `openspace` scene 2 (core–shell) | two `sphere`s, the core after the shell (later wins) |
| `openspace` scene 4 (vacuum) | `"objects": []` |

### What it does not change

The solvers, their time stepping, the material models, the monitors and the output files. A run without
`--structure` is the run of today, bit for bit.

### Open questions (for review)

1. **Placement in z in `pbc`.** Where the default cylinder and the substrate surface sit relative to the monitor
   planes is set inside `scene_pbc.cu` today. The file needs absolute z, so the mapping tool has to reproduce that
   placement exactly. To be read from the source; not guessed here.
2. **Built-in Drude parameters as a material.** `pbc` takes `--eps-inf --wp --gamma` (or `--n-cm3`). Add a
   `{ "drude": { "eps_inf": …, "omega_p_rad_s": …, "gamma_rad_s": … } }` form with the material file's own key names,
   or require a file? An inline form keeps the old commands one-to-one.
3. **JSON or a plainer text form.** JSON matches the material files and the plan in docs/reference.md §5. Its cost: the
   material reader looks up a fixed set of keys in the text and is not a general parser, so nested objects and lists
   need a new reader in `src/` (a small one written for this schema, or a vendored single-header library). A line-per-object text form in the style of today's flags (`slab H 9`) would be shorter
   still. Proposed: JSON only, until a structure that is hard to read in it shows up.
4. **Mixed units.** One `units` per file keeps it simple. Is a per-object unit ever needed?
5. **Shapes a scene cannot build.** Proposed: refused at start-up with the object's name and the scene's list of
   supported shapes, never approximated.
6. **Staircasing.** The file gives exact geometry; how each scene voxelises it (cell centres, sub-cell averaging) is
   the scene's business and is printed by `--dump-geometry`. Sub-cell averaging, if it ever comes, is a separate
   change with its own accuracy gate.
