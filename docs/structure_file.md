# Structure file

**Supported scenes: `--scene openspace`** (scene code 5, `--structure FILE`) **and `--scene pbc`**
(`--structure FILE`). The [reference](reference.md#structure-files-and-geometry-flags) lists supported scene,
layout and flag combinations. `pbc-oblique` reads its `--layer` and `--sphere` flags.

<a id="implemented-now-pbc"></a>
## Periodic scene (pbc)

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
* With `--layout substrate`: the objects stand on the layout's glass; z is the height above the surface, one
  constant ε, uniform z, no `--dz-fine-nm` / `--particles-file` / `--mirror` / `--n-particle` / `--sigma-particle` (docs/structure_tutorial.md, example 15).
* With `--dz-fine-nm` and named layers, the default layout places each declared
  layer face on a Yee zH plane. It reuses a compatible axis or constructs one
  subject to the grading and coarse guard constraints. An infeasible axis,
  unused layer or layer outside the simulated height is refused.
  `--z-interface-axis legacy` selects a centred grid. In that mode,
  add `--require-z-interface-alignment 1` to check the faces on the chosen grid.
  Uniform z and files without layers use the centred layout.
* Refused with `--structure` in the default layout: `--mirror`, `--radius-um` (the built-in cylinder's
  flag), the geometry audit; `--direction` / `--polarization` other than the default.

<a id="implemented-now-open-space"></a>
## Open space

```sh
bin/femtowave --scene openspace 60000 5 140 50 45.0 --structure examples/07_structure_file/structures/ag_dimer.json
```

* **Positional arguments** as for the built-in sphere, with scene code `5`. `radius_nm` is the **enclosing radius**: every object must lie
  inside the sphere of that radius about the centre (the run is refused otherwise, with the reach it needs). It sets
  what the built-in sphere's radius sets: the TF/SF and flux-box margins, the fine block of a graded grid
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
* Host checks: `.github/ci/structure_checks.sh` (reader, refusals, shapes, reverse tests).
* **GDS import**: `tools/gds_to_structure.py layout.gds layermap.json -o structure.json` turns every polygon (and path)
  of the mapped GDS layers into `polygon` objects on the layers of a stack, via layers into polygons through the layers
  they connect (or, with `"as": "via"`, into equal-area `via` cylinders), optional `fill` layers over the layout's
  bounding box; unmapped layers are listed and skipped. The layer-map format is at the top of the script. Needs
  `gdstk` (`pip install gdstk`). Checked by `tests/host/test_gds_to_structure.py` (in `.github/ci/python_checks.sh`).

In open space every object must be finite, and lengths are given in nm or µm.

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
