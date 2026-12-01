# How to draw a structure

A structure file describes materials and geometry. The solver command describes
the grid, illumination, run length and measurements.

The finite shapes implemented for open space and default-layout pbc are sphere,
ellipsoid, box, cylinder, polygon and via. The **new** pbc substrate structure
path uses these objects above a glass surface.

The earlier proposal's `slab`, `halfspace`, `stack` objects and `"cells"` units
are not used in this tutorial. In the new substrate path, glass comes from
`--layout substrate --n-glass`, not a `halfspace` object.

## Coordinate frames

| Scene | Structure coordinates |
|---|---|
| `openspace` | Origin at the domain centre; object offsets are measured from it. Light travels along +z and E is along x. |
| `pbc`, default layout | x and y start at the unit-cell centre. z is measured about the object-region centre, with all objects inside `[-height/2, +height/2]`. |
| `pbc`, substrate layout — **new** | x and y start at the unit-cell centre. z is height above glass: z=0 is the surface, positive z points towards the source, opposite solver propagation. All objects must fit inside `[0, height]`. |

For open space, the positional radius is an enclosing radius about the domain
centre, not necessarily an object's radius. Every object must fit inside that
sphere. It also sets the reference area: Q = sigma / (pi radius_nm²).

Use `"units": "nm"` or `"units": "um"` once per file. Every geometry length,
including layers and repeat steps, uses that unit. Preview CLI lengths are
always nm, except `--height-um`.

## File and materials

```json
{
  "femtowave_structure": 1,
  "units": "nm",
  "materials": {"dielectric": {"eps": 4.0}},
  "objects": []
}
```

`vacuum` is predefined with eps=1. Other materials use one of:

```json
{"eps": 4.0}
```

```json
{"file": "materials/example.json"}
```

```json
{"drude": {"eps_inf": 1.0, "omega_p_rad_s": 1000000000000000.0, "gamma_rad_s": 10000000000000.0}}
```

The last two snippets demonstrate syntax, not validated optical parameters.
Material-file paths are relative to the structure file.

Constant eps must be real and at least 1. Open space permits three distinct
constant values and one dispersive material. Default pbc permits two constant
values and one dispersive material.

The **new substrate path** permits only constant eps, with at most one distinct
value among its objects. Glass is separate, using `--n-glass`. File and Drude
materials are refused.

## Every supported shape

Each line below is an object, using material `dielectric` and lengths in the
file's units. Names must be unique.

```json
{"name":"ball","shape":"sphere","material":"dielectric","center":[0,0,0],"radius":20}
```

```json
{"name":"oval","shape":"ellipsoid","material":"dielectric","center":[0,0,0],"semi_axes":[30,20,10]}
```

```json
{"name":"block","shape":"box","material":"dielectric","center":[0,0,0],"size":[40,30,20]}
```

```json
{"name":"rod","shape":"cylinder","material":"dielectric","center":[0,0,0],"radius":10,"height":40,"axis":"z"}
```

```json
{"name":"patch","shape":"polygon","material":"dielectric","vertices":[[-20,-10],[20,-10],[0,20]],"z":[-5,5]}
```

```json
{"name":"via","shape":"via","material":"dielectric","center":[0,0],"radius":5,"z":[-10,10]}
```

A cylinder requires axis `"x"`, `"y"` or `"z"`. Boxes are axis-aligned.
Polygon vertices are xy coordinates; the polygon is extruded along z.
Polygon membership uses an even-odd rule with half-open edges.
A via is a z-axis cylinder.

## Layers, vias and repeat

Named layers specify z intervals but place nothing themselves:

```json
"layers": {"M1": [-30,-20], "M2": [20,30]}
```

A polygon can use `"layer": "M1"` instead of `"z"`. A via can use
`"from": "M1", "to": "M2"` instead of `"z"`; it spans both layers and the
space between them.

The Python builder's `stack(z0, [(name, thickness), ...])` writes consecutive
named layers. This is distinct from the proposal-only `stack` object shape.

Any object can include:

```json
"repeat": {"count": 4, "step": [50,0,0]}
```

Copy c is shifted by c times the step, starting with c=0. Every expanded copy
must satisfy the scene's extent constraints.

## Overlaps and periodic folding

Later objects win where objects overlap. This permits a later material to
replace an earlier material in the shared volume.

For pbc, an object reaching a lateral cell edge is also tested one period away.
This folds edge-crossing objects into the opposite edge. Objects entirely
inside the cell use the ordinary membership test. Periodicity is in x and y,
not z.

The solver samples geometry at each E component's Yee position. The preview
samples cell centres. Edge pixels can therefore differ; the preview is not a
solver material-map dump.

## Worked file 1: sphere and box in open space

Save as `sphere_box.json`:

```json
{
  "femtowave_structure": 1,
  "units": "nm",
  "materials": {"dielectric": {"eps": 2.25}},
  "objects": [
    {"name":"ball","shape":"sphere","material":"dielectric","center":[-20,0,0],"radius":15},
    {"name":"block","shape":"box","material":"dielectric","center":[20,0,0],"size":[20,20,20]}
  ]
}
```

Both objects fit inside an enclosing radius of 45 nm. The sphere's greatest
reach is 35 nm; the box's farthest corner is sqrt(30²+10²+10²) nm.

Run every command from the repository root, after building (`tools/build_v1.sh`); save the JSON files there:

```sh
bin/femtowave --scene openspace 60000 5 140 50 45.0 --structure sphere_box.json
```

Preview:

```sh
python tools/structure_preview.py sphere_box.json \
  --scene openspace --cell 100 100 --z -50 50 --dx-nm 1 \
  --slice xy:0 --slice xz:0 --out sphere_box.png
```

## Worked file 2: a periodic metasurface cell

Save as `metasurface.json`:

```json
{
  "femtowave_structure": 1,
  "units": "um",
  "materials": {"dielectric": {"eps": 4.0}},
  "objects": [
    {"name":"pillar","shape":"cylinder","material":"dielectric","center":[0,0,0],"radius":0.10,"height":0.12,"axis":"z"}
  ]
}
```

Each lateral direction has 20 cells of 20 nm, a 400 nm × 400 nm unit cell. The cylinder
fits inside the 0.12 um object region, from z=-0.06 to +0.06 um.

Command (spectral band, run length and the remaining flags as in docs/reference.md section 5, "pbc"):

```sh
bin/femtowave --scene pbc --structure metasurface.json \
  --height-um 0.12 --nx 20 --ny 20 --dx-nm 20 --dy-nm 20 --dz-nm 5 \
  --fmin-thz 300 --fmax-thz 600 --nfreq 101 --nmax 40000 --auto-stop-enabled 0
```

Preview:

```sh
python tools/structure_preview.py metasurface.json \
  --scene pbc --cell 400 400 --z -80 80 --dx-nm 5 \
  --slice xy:0 --slice xz:0 --out metasurface.png
```

## Worked file 3: pillars on glass — new

`examples/registered/15_pillars_on_glass/pillars.json` contains:

```json
{
  "femtowave_structure": 1,
  "units": "um",
  "materials": {"pillar": {"eps": 6.25}},
  "objects": [
    {"name":"pillar","shape":"cylinder","material":"pillar","center":[0,0,0.125],"radius":0.12,"height":0.25,"axis":"z"}
  ]
}
```

Its base is at z=0. The top is at z=0.25 um. The glass half-space is supplied
by the layout, with n=1.45.

Run the whole example (two grids, a reverse run and the RCWA comparison) with
`examples/registered/15_pillars_on_glass/run.sh`. Its 10 nm run is:

```sh
bin/femtowave --scene pbc --layout substrate \
  --structure examples/registered/15_pillars_on_glass/pillars.json \
  --height-um 0.25 --period-um 0.40 --n-glass 1.45 \
  --dx-nm 10 --dy-nm 10 --dz-nm 10 --pml-thickness 24 --src-gap 6 --air-top 30 \
  --glass-mon 30 --glass-tail 30 --dft-lmin-nm 600 --dft-lmax-nm 1000 --dft-nl 41 --fmin-thz 290 --fmax-thz 510 \
  --nmax 105000
```

It writes `substrate_flux.dat` (`lambda_nm T_total R_total T0 R0 ...`).

Preview:

```sh
python tools/structure_preview.py examples/registered/15_pillars_on_glass/pillars.json \
  --scene pbc-substrate --n-glass 1.45 --height-um 0.25 \
  --cell 400 400 --z -100 300 --dx-nm 5 \
  --slice xy:125 --slice xz:0 --slice yz:0 --out pillars.png
```

The new substrate structure path refuses `--particles-file`, `--mirror`,
`--n-particle`, `--sigma-particle`, `--radius-um`, `--dz-fine-nm` and
multiple-device execution. Objects outside `[0, height]` are refused with
their bounds. Objects cannot overwrite glass.

The air region above the surface uses ceil(H/dz) cells. This does not change
the requested physical bounds of an object to the rounded-up grid extent.

Output remains `substrate_flux.dat`, including
`lambda_nm T_total R_total T0 R0 ...`, plus a printed `[substrate]` structure line.

## Worked file 4: a polygon imported from GDS

The importer needs gdstk. Its layer-map schema is documented at the top of
`tools/gds_to_structure.py`; that schema is not reproduced in the supplied
specification, so no guessed layer-map file is provided here.

Given `layout.gds` and a valid `layermap.json`:

```sh
python tools/gds_to_structure.py layout.gds layermap.json -o gds_structure.json
```

Mapped polygons and paths become extruded polygon objects. Unmapped layers are
listed and skipped. Via layers can become polygons spanning their connected
layers, or equal-area via cylinders when the map requests `"as": "via"`.
Optional fill layers cover the layout bounding box.

To test the solver and the preview without the importer, save the following hand-written structure as
`gds_structure.json` (it is what a centred rectangular GDS polygon maps to; a reproducible import needs your own
`layout.gds` and `layermap.json`):

```json
{
  "femtowave_structure": 1,
  "units": "nm",
  "materials": {"dielectric": {"eps": 2.25}},
  "layers": {"M1": [-5,5]},
  "objects": [
    {"name":"gds_rectangle","shape":"polygon","material":"dielectric","vertices":[[-20,-10],[20,-10],[20,10],[-20,10]],"layer":"M1"}
  ]
}
```

The importer may choose different names. Inspect its generated coordinates,
units, layer bounds and material before running. The command below applies
to this stated geometry, whose farthest corner is sqrt(20²+10²+5²) nm;
it is not an enclosing-radius prescription for an arbitrary GDS layout.

```sh
bin/femtowave --scene openspace 60000 5 140 50 45.0 --structure gds_structure.json
```

Preview:

```sh
python tools/structure_preview.py gds_structure.json \
  --scene openspace --cell 100 100 --z -50 50 --dx-nm 1 \
  --slice xy:0 --slice xz:0 --out gds_structure.png
```
