# Example 7 — An open-space structure from a file

Run an open-space simulation of two silver spheres defined in a structure JSON file. The solver saves extinction, absorption and scattering spectra. The example script also reports peak wavelengths and can check sphere spectra against analytic references.

On an RTX 3060, `run.sh b` (dimer, nanorod and box with ellipsoid) took 177 s and `run.sh a` 22 s. The recorded sphere comparison (`run.sh c`, before automatic shutoff) took about 10 min for all three spheres on an RTX 3060. [Verification record](../../docs/validation.md#against-independent-analytic--semi-analytic-references)

## Input

`examples/07_structure_file/structures/ag_dimer.json`

```json
{
  "femtowave_structure": 1,
  "units": "nm",
  "materials": { "silver": { "file": "../../../materials/Ag_SCP_M3.json" } },
  "objects": [
    { "name": "particle", "shape": "sphere", "material": "silver", "center": [-22, 0, 0], "radius": 20,
      "repeat": { "count": 2, "step": [44, 0, 0] } }
  ]
}
```

| Field | Meaning |
| --- | --- |
| `femtowave_structure`, `units` | Format version and unit for all lengths. |
| `materials.silver.file` | Silver material file. The path is relative to the structure JSON. |
| `objects` | A silver sphere of radius 20 nm. `center` is measured from the domain centre. x is the direction of the incident electric field. |
| `repeat` | Place a second copy 44 nm further along x. The centres are at −22 and +22 nm, which leaves a 4 nm gap. The pair reaches 42 nm from the centre, inside the 45.0 nm enclosing radius of the command. |

Keep the file in `examples/07_structure_file/structures/` so its material path resolves. [Structure file format and limits](../../docs/structure_file.md)

Files starting with `pbc_` run with `--scene pbc`, not with the open-space command below. [Structure file format](../../docs/structure_file.md)

| Other file in `structures/` | What it describes |
| --- | --- |
| `s1_drude_sphere.json` | Drude sphere, radius 40 nm (same as scene code 1). |
| `s2_core_shell.json` | Drude shell, outer radius 40 nm, with a glass core of radius 25 nm (scene code 2 with core radius 25 nm). |
| `s3_dielectric_sphere.json` | Dielectric sphere, radius 40 nm, with relative permittivity 2.25 (scene code 3). |
| `s4_vacuum.json` | Empty domain (scene code 4). |
| `ag_sphere_file.json` | Silver sphere, radius 40 nm, using the same material file as the dimer (scene code 1 with `FDTD_MATERIAL_JSON`). |
| `ag_nanorod.json` | Silver cylinder along x, radius 10 nm and length 60 nm. |
| `glass_cube_on_pillar.json` | Glass box under a dielectric ellipsoid. |
| `pbc_disk.json` | Periodic doped-silicon disk, radius 80 nm and height 40 nm. |
| `pbc_film_si.json` | Example 2's periodic 2.4 µm film, represented by a cylinder wider than the cell. |
| `pbc_sphere_center.json` | Periodic sphere at the cell centre. |
| `pbc_sphere_corner.json` | Periodic sphere folded across the cell edges. |
| `pbc_metasurface.json` | Silver bar on silica in a 400 nm periodic cell. |
| `package_stack_um.json` | Package geometry in µm with layers M1, D1 and M2, a trace, a pad, a via and polyimide. |

## Run

Use Bash from the repository root with a built CUDA solver and one GPU. The script needs Python 3 for the peaks. Case `c` and the default combined run also need NumPy and SciPy. If the solver is missing, the script prints `build first: tools/build_v1.sh` and exits 2. [Installation guide](../../docs/install.md#1-what-you-need)

```sh
(mkdir -p ag_dimer_run && cd ag_dimer_run && ../bin/femtowave --scene openspace 60000 5 140 50 45.0 --structure ../examples/07_structure_file/structures/ag_dimer.json > log.txt 2>&1)
```

The solver writes `fdtd_spectra*.dat`, `build_info.txt` and `probe_timeseries.csv` into the working directory, so run it in a directory of its own and keep the log.

`run.sh b` runs the same dimer command (60000-step cap, enclosing radius 45.0 nm), then the nanorod and the box with ellipsoid at 34.0 nm. It deletes and recreates each structure's output directory.

```sh
examples/07_structure_file/run.sh b
```

| Command | Look for |
| --- | --- |
| Solver | `[STRUCT]` lines list each material and expanded object with its reach, and the file hash. The last `[SHUTOFF]` line reads `stopped at step N` (fields decayed) or `nmax = N reached with E^2 still at …: not decayed` (spectrum truncated). |
| Script | One peak summary per structure from the 60000-step runs, for example `ag_dimer  EXT peak   398.0 nm (Q 4.072), ABS peak   398.0 nm, SCA peak   410.2 nm` (RTX 3060). Q is the largest extinction efficiency. |

## Results

The direct command writes solver files to the working directory. The script writes a directory for each structure under `examples/07_structure_file/out/`, including `ag_dimer/`. If you set `OUT`, the script uses it as the output base.

| File | What it holds |
| --- | --- |
| `fdtd_spectra*.dat` | Columns `lambda_nm EXT ABS SCA`. Wavelength is in nm. Extinction, absorption and scattering efficiencies are dimensionless. Efficiencies are cross sections divided by πR², where R is the enclosing radius of the command, not the spheres' geometric area. For the dimer (R = 45 nm) multiply by 6362 nm² for cross sections in nm²; for another run use its own R. |
| `log.txt` | Solver stdout and stderr, captured by both commands. |
| `build_info.txt` | Solver build record, the structure file's FNV-1a hash, and the resolved material file with its content hash. |
| `probe_timeseries.csv` | `step,sumE2,sumPsi2,Ex_probe`: time-step index, raw sum of squared E samples, raw sum of squared dispersive-state components, and one Yee Ex sample. No unit conversion. |

This example ships no figure. Plot columns 1–2 of `fdtd_spectra*.dat` to see the extinction spectrum.

### Is it right?

The dimer has no analytic reference. `run.sh b` reports its peaks without checking them. Confirm that the last `[SHUTOFF]` line reads `stopped at step N`. If it reads `nmax = N reached … not decayed`, double the first positional argument of the direct command and compare the spectra. Scattering is EXT minus ABS, so their balance is an identity, not a check. The sphere runs below check the file workflow itself against built-in scenes and analytic spectra.

```sh
examples/07_structure_file/run.sh a
examples/07_structure_file/run.sh c
```

Case `a` checks that built-in scenes and their file equivalents produce byte-identical spectra with a 1000-step cap. Case `c` compares the spectra at 50 wavelengths from 300 to 900 nm. For each channel, divide the largest absolute difference by the maximum reference efficiency. `run.sh a` prints `byte-identical` or `spectra differ` for each pair. `run.sh c` prints each comparison. With the recorded core-shell differences it exits 1. Exit code 2 means a setup or run problem; if case `a` prints `spectra differ`, also read the corresponding `log.txt` for a solver error. Current runs can stop at decay or at the cap. The recorded values come from 1 nm runs (RTX 3060, 2026-10-31) made before automatic shutoff. Your run stops when the fields decay, so the values can differ slightly.

| Sphere and reference | Step cap | EXT / SCA tolerance | Recorded EXT / SCA difference | EXT peak, FDTD / reference |
| --- | ---: | ---: | ---: | --- |
| Dielectric, Mie | 30,000 | 3% / 3% | 0.0225% / 0.0214% | 300.00 / 300.00 nm (no resonance in band) |
| Solid Drude, Mie | 150,000 | 10.2% / 21.1% | 4.9774% / 10.9610% | 410.20 / 410.20 nm |
| Core-shell, coated sphere | 150,000 | 10.2% / 21.1% | 20.8586% / 35.2816% | 459.18 / 459.18 nm |

The recorded core-shell differences exceeded both tolerances, but the EXT peak matched the coated-sphere reference at 459.18 nm. Compared with a solid Drude sphere, the same spectrum differed by 94.6% (EXT) and 98.4% (SCA), so the run does resolve the glass core; the staircase representation of the 15 nm shell is the likely cause (see Limits). [Verification record](../../docs/validation.md#against-independent-analytic--semi-analytic-references)

## Change something

| Field | Allowed values | Try this |
| --- | --- | --- |
| `objects[0].center` and `repeat.step` | Offsets in nm in this file. Both spheres must fit inside the enclosing radius. | Move the centres along x to change the gap. Adjust both entries to keep the pair centred. |
| `radius_nm` (fifth positional argument) | At least the reach of the structure, with room in the grid for the source, flux box and absorbing layers. | Recheck it after moving the spheres. Changing the radius also changes the area used to normalize the spectra. |

To change the gap from the command line, use the scan script (it needs NumPy; compare cross sections with the printed `sigma_ext max`, or multiply each Qext column by π times its own reach squared). It prints the peak extinction wavelength for each gap and writes `examples/07_structure_file/out/gap_scan/gap_scan.dat`, with wavelength in nm and one extinction-efficiency column per gap.

```sh
python3 examples/07_structure_file/gap_scan.py 4 8
```

## The model and the physics

The dimer sits in vacuum. A pulsed plane wave travels along +z, with the electric field along x, parallel to the line joining the spheres. The grid has 140 cells per axis, each 1 nm wide. A convolutional perfectly matched layer (CPML) absorbs outgoing fields. After the source clears, automatic shutoff compares the sum of squared electric-field samples in the region enclosed by the absorbing layers with its peak. The first positional argument sets the step cap.

Scene code `5` builds the objects in the order listed in the file. Where objects overlap, the later object supplies the material. This lets the glass core replace the centre of the larger Drude sphere. The 45.0 nm enclosing radius places the source and flux boxes and sets the reference area πR². Multiply an efficiency by that area to get a cross section in nm². [Manual](../../docs/manual.md)

## Limits and notes

- The Yee grid samples curved interfaces as staircases. With the same 50 wavelengths, using 0.5 nm cells lowered the core-shell differences to 9.9310% for EXT and 18.4523% for SCA. At 1 nm, sampling 200 wavelengths gave 28.7873% and 44.2199%. Compare spectra at the same wavelength count when assessing a grid change. [Grid and resonance limitations](../../docs/limitations.md#13-plasmonic-resonance-heights-linewidths-and-channel-balance-are-sensitive-to-the-grid)
- The package stack is a geometry-format example. In open space it needs an enclosing radius at least as large as its reach, about 4.69 µm. The dimer command uses dimensions for the dimer.
- The coated-sphere reference has a self-test that runs without a solver spectrum.

```sh
python3 tools/mie_coated.py selftest
```
