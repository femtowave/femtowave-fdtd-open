# Example 7: an open-space structure from a file

`--structure FILE` (scene code 5) builds the object of an open-space run from a JSON file of named materials and an
ordered list of shapes, instead of the four built-in scene codes. Format and limits:
[`docs/structure_file.md`](../../docs/structure_file.md).

```sh
bin/femtowave --scene openspace 60000 5 140 50 45.0 --structure examples/07_structure_file/structures/ag_dimer.json
```

The fifth positional argument (`45.0`) is the **enclosing radius**: every object must lie inside it (the run is refused
otherwise and says how far the structure reaches). It also sets the reference area: the spectra are
Q = sigma / (pi radius_nm^2).

## Files

| file | structure | equivalent to |
|---|---|---|
| `s1_drude_sphere.json` | Drude sphere, r = 40 nm (the built-in Drude values) | scene code 1 |
| `s2_core_shell.json` | Drude shell r = 40 nm, glass core r = 25 nm | scene code 2 with `core_radius_nm` 25 |
| `s3_dielectric_sphere.json` | eps = 2.25 sphere, r = 40 nm | scene code 3 |
| `s4_vacuum.json` | nothing | scene code 4 |
| `ag_sphere_file.json` | silver sphere, r = 40 nm, `materials/Ag_SCP_M3.json` | scene code 1 with `FDTD_MATERIAL_JSON` |
| `ag_dimer.json` | two silver spheres, r = 20 nm, 4 nm gap along x (the E direction) | new |
| `ag_nanorod.json` | silver cylinder along x, r = 10 nm, length 60 nm | new |
| `glass_cube_on_pillar.json` | eps 2.25 box under an eps 4 ellipsoid | new |
| `pbc_disk.json`, `pbc_film_si.json` | `--scene pbc`: a doped-Si disk (r 80 nm, 40 nm) and the 2.4 µm film of example 2 (a cylinder wider than the cell) | the built-in cylinder (flags) |
| `pbc_sphere_center.json`, `pbc_sphere_corner.json` | `--scene pbc`: one sphere at the cell centre and at the corner (folded across the edges) | each other (same R, T) |
| `pbc_metasurface.json` | `--scene pbc`: a silver bar on a silica spacer, 400 nm cell | new |
| `package_stack_um.json` | a small package stack in µm: layers M1 / D1 / M2, a trace and a pad (polygons), a via between them, a polyimide layer | new (format example; the open-space run needs `radius_nm` >= its reach, 4.69 µm) |

## Run and check

Install SciPy before running case `c` or the default combined run (`abc`), which includes case `c`. The coated-sphere
comparator requires it. See the [installation guide](../../docs/install.md#1-what-you-need) for installation commands.

In these recipes the first positional argument is a step cap (`nmax`). Automatic shutoff is enabled by default.
After the source pulse clears, it checks the sum of the squared electric field inside the CPML against its peak and
can stop the run before the cap. Read the final `[SHUTOFF]` line in each run's `log.txt` to see whether it stopped
early or reached the cap. The independent spectral comparisons in case c still apply.

`run.sh a` (acceptance): each built-in scene and its file use a cap of 1000 steps; the spectra files must be
**byte-identical** (`cmp`). This is the rule fixed in docs/reference.md section 5 for the structure file.

`run.sh b` (new structures, cap of 60000 steps each): prints the peak wavelengths of EXT, ABS and SCA. There is no analytic
reference for these shapes, so nothing is checked; what you should see is stated as an expectation, not a measured
result: the dimer along E and the rod along E have their main extinction peak at a longer wavelength than a single
silver sphere (the coupled / longitudinal plasmon; expectation from the physics, to be confirmed by the run). The
earlier "balance" max |EXT − ABS − SCA| / max EXT is no longer printed: the scene obtains SCA as EXT − ABS by
subtraction (`src/scene_openspace.cu`, the comment above the independent Qsca outer box), so the balance holds by construction and tests
nothing.

`run.sh c` (independent references for the sphere files, 50 wavelengths 300–900 nm, gridN 140): each run is compared
with an analytic solution on the FDTD's own wavelengths, metric max|ΔEXT|/max(Qext) and max|ΔSCA|/max(Qsca)
(`compare` of the two tools). The tolerances were fixed before the first run and are not changed afterwards:

| case | file | step cap | reference | tolerance (EXT / SCA) | why this tolerance |
|---|---|---|---|---|---|
| c1 | `s3_dielectric_sphere.json` | 30 000 | Mie, `tools/mie.py` | 3 % / 3 % | example 1 case a (this file is byte-identical to scene 3, part a) |
| c2 | `s1_drude_sphere.json` | 150 000 | Mie, `tools/mie.py` | 10.2 % / 21.1 % | example 1 case b (byte-identical to scene 1, part a) |
| c3 | `s2_core_shell.json` | 150 000 | coated sphere, `tools/mie_coated.py` | 10.2 % / 21.1 % | no earlier measurement: the solid Drude sphere's tolerance, assumed to cover the same staircasing error; if it is red, it stays red |

c3 also runs a reverse test: the same spectrum compared with the *solid* Drude sphere (Mie, r 40 nm) must exceed the
tolerance.

From the repository root, run `python3 tools/mie_coated.py selftest` to check the coated-sphere reference with
SciPy. This host self-test compares extinction and scattering with the homogeneous-sphere solution in three limits
(equal core and shell materials, vanishing core radius, and zero shell thickness), with a relative tolerance of
`1e-9`. It also compares scattering and absorption with the quasistatic coated-sphere polarizability at size
parameter 0.01, with a relative tolerance of `1e-3`. The self-test runs without a solver spectrum.

The historical run below predates automatic shutoff. It used 30 000 steps for c1 and 150 000 each for c2 and c3,
with gridN 140 (1 nm cells) and 50 wavelengths from 300–900 nm.

Measured (part c, RTX 3060, CUDA 12.6 build of f3043c9, nfreq 50, 2026-10-31, about 10 min for all three):

| case | max\|ΔEXT\|/max(Qext) | max\|ΔSCA\|/max(Qsca) | EXT peak FDTD / reference | verdict |
|---|---|---|---|---|
| c1 | 0.0225 % | 0.0214 % | 300.00 / 300.00 nm (no resonance in the band) | pass (3 % / 3 %) |
| c2 | 4.9774 % | 10.9610 % | 410.20 / 410.20 nm | pass (10.2 % / 21.1 %) |
| c3 | **20.8586 %** | **35.2816 %** | 459.18 / 459.18 nm | **fail** (10.2 % / 21.1 %); reverse test bites (94.6 % / 98.4 %) |

c3 fails its registered tolerance and stays failing: the core-shell resonance is at the right wavelength (same bin),
but its height and width differ from the coated-sphere solution by about twice what the solid Drude sphere shows.
Changing either radius of the reference by half a cell moves the difference only within 16.8–21.4 % / 31.0–35.3 %,
so a simple radius offset does not explain it.

**Refinement and wavelength sampling (measured in issue #77, RTX 3070, CUDA 12.6 build of `main` 9be0772, 2026-11-05).** Two hypotheses
were registered before the runs: H1, staircasing of the two interfaces around the 15 nm shell; H2, the resonance
sampled at only 50 wavelengths. The solid Drude sphere (`s1`) was run alongside as a control:

| run | file | cells / wavelengths | max\|ΔEXT\|/max(Qext) | max\|ΔSCA\|/max(Qsca) |
|---|---|---|---|---|
| F1 | `s2_core_shell.json` | 0.5 nm (gridN 280) / 50 | 9.9310 % | 18.4523 % |
| F1c | `s1_drude_sphere.json` | 0.5 nm (gridN 280) / 50 | 2.9344 % | 6.4759 % |
| F2 | `s2_core_shell.json` | 1 nm (gridN 140) / 200 | 28.7873 % | 44.2199 % |
| F2c | `s1_drude_sphere.json` | 1 nm (gridN 140) / 200 | 14.6651 % | 26.4623 % |

- **Grid refinement (H1).** At 0.5 nm the core-shell is within the c3 tolerance (F1 green against 10.2 % / 21.1 %).
  At 50 wavelengths, both EXT and SCA discrepancies fell for the core-shell (F1) and the solid Drude sphere (F1c).
  **Inference** — interface staircasing contributes to these discrepancies. Changing grid spacing also changes other
  discretization errors, so the runs cannot isolate the staircasing contribution.
- **Wavelength sampling (H2).** At 1 nm, increasing from 50 to 200 wavelengths multiplied the max-over-samples
  EXT / SCA discrepancies by **1.38 / 1.25** for the core-shell (c3 to F2) and **2.95 / 2.41** for the solid Drude
  sphere (c2 to F2c). The c1–c3 figures apply to 50 wavelengths. Quote `nfreq` with them.

c3 at 1 nm / 50 wavelengths is the registered case and stays red; `run.sh c` keeps exiting 1. The default run is not
moved to 0.5 nm, because that takes about 50 min on an RTX 3070 (F1: 3048 s) instead of a few minutes.
A subpixel or graded treatment of the shell would be a solver change, outside this example.
On the Yee grid, each of the shell's curved interfaces is represented as a staircase. The resulting geometry error is a known limitation of the method.
Body-fitted finite element and discontinuous Galerkin methods represent the curved surface directly. See [limitations §13](../../docs/limitations.md#13-plasmonic-resonance-heights-linewidths-and-channel-balance-are-sensitive-to-the-grid).

Part b: TODO(gpu) (run times, peak wavelengths).
