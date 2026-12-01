# Example 7: an open-space structure from a file

`--structure FILE` (scene code 5) builds the object of an open-space run from a JSON file of named materials and an
ordered list of shapes, instead of the four built-in scene codes. See the [structure file format and limits](../../docs/structure_file.md). Use one GPU for a structure-file run.

```sh
bin/femtowave --scene openspace 60000 5 140 50 45.0 --structure examples/07_structure_file/structures/ag_dimer.json
```

The fifth positional argument (`45.0`) is the enclosing radius in nm. Every object must fit within that radius. The spectra use the corresponding reference area, Q = sigma / (pi radius_nm^2).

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

Install the coated-sphere comparison dependency before running case `c` or the default combined run (`abc`). See the [installation guide](../../docs/install.md#1-what-you-need).

The first positional argument is a step cap (`nmax`). Automatic shutoff is enabled by default. After the source pulse clears, it compares the sum of squared electric field in the region enclosed by the CPML with its peak. Read the final `[SHUTOFF]` line in each `log.txt` for the stop reason.

- `run.sh a` compares the built-in scenes with their file equivalents using `cmp` on the spectra files. The cap is 1000 steps per run.
- `run.sh b` prints the peak wavelengths for EXT, ABS and SCA with a cap of 60000 steps per run. Scattering is computed as EXT − ABS.
- `run.sh c` compares the sphere files with analytic solutions on the same 50 wavelengths from 300–900 nm (gridN 140). The differences are max|ΔEXT|/max(Qext) and max|ΔSCA|/max(Qsca). The coated-sphere run also compares with a solid Drude sphere of radius 40 nm. `run.sh c` exits 1 because of the core-shell
  comparison; the numbers are in the verification record.

| File | Step cap | Reference |
|---|---|---|
| `s3_dielectric_sphere.json` | 30 000 | Mie, `tools/mie.py` |
| `s1_drude_sphere.json` | 150 000 | Mie, `tools/mie.py` |
| `s2_core_shell.json` | 150 000 | Coated sphere, `tools/mie_coated.py` |

From the repository root, run `python3 tools/mie_coated.py selftest`. The self-test compares extinction and scattering with the homogeneous-sphere solution in three limits (equal materials, vanishing core radius and zero shell thickness), with a relative tolerance of `1e-9`. It also compares scattering and absorption with the quasistatic coated-sphere solution at size parameter 0.01, with a relative tolerance of `1e-3`. The self-test runs without a solver spectrum.

The historical run below predates automatic shutoff. It used 30 000 steps for c1 and 150 000 each for c2 and c3,
with gridN 140 (1 nm cells) and 50 wavelengths from 300–900 nm.

Measured on an RTX 3060 (CUDA 12.6 build f3043c9, nfreq 50, 2026-10-31, about 10 min for all three).

| File | max\|ΔEXT\|/max(Qext) | max\|ΔSCA\|/max(Qsca) | EXT peak FDTD / reference |
|---|---|---|---|
| Dielectric sphere | 0.0225 % | 0.0214 % | 300.00 / 300.00 nm (no resonance in the band) |
| Solid Drude sphere | 4.9774 % | 10.9610 % | 410.20 / 410.20 nm |
| Core-shell sphere | 20.8586 % | 35.2816 % | 459.18 / 459.18 nm |

The solid-sphere reference gave differences of 94.6 % / 98.4 % for the coated sphere. Changing either coated-sphere reference radius by half a cell gave differences of 16.8–21.4 % / 31.0–35.3 %.

## Grid spacing and wavelength sampling

The follow-up runs used an RTX 3070 (CUDA 12.6 build 9be0772, 2026-11-05, issue #77). They compared the coated sphere with a solid Drude sphere as a control.

| run | file | cells / wavelengths | max\|ΔEXT\|/max(Qext) | max\|ΔSCA\|/max(Qsca) |
|---|---|---|---|---|
| F1 | `s2_core_shell.json` | 0.5 nm (gridN 280) / 50 | 9.9310 % | 18.4523 % |
| F1c | `s1_drude_sphere.json` | 0.5 nm (gridN 280) / 50 | 2.9344 % | 6.4759 % |
| F2 | `s2_core_shell.json` | 1 nm (gridN 140) / 200 | 28.7873 % | 44.2199 % |
| F2c | `s1_drude_sphere.json` | 1 nm (gridN 140) / 200 | 14.6651 % | 26.4623 % |

At 50 wavelengths, both spheres had smaller EXT and SCA differences on the 0.5 nm grid. The core-shell run at 0.5 nm took 3048 s (about 50 min on an RTX 3070). The Yee grid represents both curved interfaces of the 15 nm shell as staircases. See [limitations §13](../../docs/limitations.md#13-plasmonic-resonance-heights-linewidths-and-channel-balance-are-sensitive-to-the-grid).

At 1 nm, increasing from 50 to 200 wavelengths multiplied the maximum sampled EXT / SCA differences by **1.38 / 1.25** for the core-shell sphere and **2.95 / 2.41** for the solid Drude sphere. Report the wavelength count with the comparison.

[Verification record](../../docs/validation.md#against-independent-analytic--semi-analytic-references)
