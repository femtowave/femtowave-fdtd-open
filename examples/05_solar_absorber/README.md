# Example 5 — Solar absorber

Compute the absorptance spectrum of a periodic gold disk array above a silica spacer and a gold mirror. The run saves reflected, transmitted and absorbed power fractions. Plot the absorptance alongside the same stack without the disks.

On a GeForce RTX 3060, the quick case used a 5 nm grid, took 4.7 s and exited with code 0. For archived results, see the [verification record](../registered/05_solar_absorber/README.md)

## Input

```json
{
  "femtowave_structure": 1,
  "units": "nm",
  "materials": {
    "gold": {"file": "../../materials/Au_JC1972_4P.json"},
    "silica": {"eps": 2.10}
  },
  "objects": [
    {"name": "back_mirror", "shape": "box", "material": "gold", "center": [0, 0, 75], "size": [300, 300, 150]},
    {"name": "spacer", "shape": "box", "material": "silica", "center": [0, 0, -5], "size": [300, 300, 10]},
    {"name": "disk", "shape": "cylinder", "material": "gold", "center": [0, 0, -30], "radius": 60, "height": 40, "axis": "z"}
  ]
}
```

This portable structure input uses the relative gold path from the tutorial template. The run also needs the solver flags below because the simulation input (schema version 1) cannot set the source and monitor positions or the field-decay stop for this case.

| Field | Meaning |
| --- | --- |
| `femtowave_structure`, `units` | Structure format version and geometry unit. |
| `materials` | Both gold objects use the supplied material file. Silica has constant relative permittivity 2.10. |
| `objects` | Mirror and spacer box centres and sizes, then the disk centre, radius and height. The origin is at the spacer–mirror interface, centred in x and y. |

For `quick` and `validate`, `run.sh` uses [structure.json](structure.json) as a template and sets the spacer to 10 nm and the disk radius to 60 nm. It updates their z positions and resolves the gold path. By default, `quick` writes the effective JSON to `out/ex05/quick/structure.json`. To run a different spacer thickness or disk radius, see [Change something](#change-something). If you move a copy of the tutorial template, update its relative gold material path. [Structure format](../../docs/structure_file.md#implemented-now-pbc)

The quick runner supplies these settings to the solver. Use the shell command in [Run](#run) to generate the input and apply them.

```sh
export FDTD_AUTO_SHUTOFF=1e-8
unset FDTD_SYM_X FDTD_SYM_Y
"$FW" --scene pbc --structure "$OUT/structure.json" \
  --nx 60 --ny 60 --dx-nm 5 --dy-nm 5 --dz-nm 5 --height-um .3 \
  --pml-thickness 48 --src-from-pml 8 --src-to-mon 20 --mon-to-obj 40 \
  --fmin-thz 299.792458 --fmax-thz 749.481145 --nfreq 1201 \
  --nmax 100000 --nmin-auto 100001 --auto-stop-enabled 1 --map-enabled 0 \
  --checkpoint-every 100000 --output-dir "$OUT/raw" > "$OUT/log.txt" 2>&1
```

## Run

Run from the repository root with Bash, Python 3 and NumPy, and a solver built with `tools/build_v1.sh`. Install Matplotlib to make the plot. Check that the GPU is idle before running. [Installation guide](../../docs/install.md)

```sh
nvidia-smi
bash examples/05_solar_absorber/run.sh quick
```

The solver writes its messages to `log.txt`. On success, the runner prints the saved-column residual, the field-stop result and the sampled peak. If a check fails, the runner exits with a nonzero code before printing those lines. Open `out/ex05/quick/verdicts.txt` for the diagnostics. Set `FW` to select a different executable or `OUT` to write to a different directory.

| Look for | Recorded output fields |
| --- | --- |
| Saved-column closure | `max_residual=9.81e-07 limit=0.001` |
| Field shutoff | `explicit_stopped=True` |
| Sampled resonance | `wavelength_nm=782.78` and `A=0.9708` (rounded) |
| Shutoff line in the archived 5 nm `log.txt` | `[SHUTOFF] stopped at step 9200 of 100000: E^2 in the region fell to 8.00e-09 of its peak (level 1e-08)` |

## Results

Find these files in `out/ex05/quick/`.

| File | What it holds |
| --- | --- |
| `spectra.dat` | Header starts with `# freq_thz R_P T_P A_P r_re r_im`. The first four data columns give frequency in THz and dimensionless power fractions R, T and A. Later columns give complex amplitudes and phases in radians. This file is a copy of `raw/adm_unitcell_spectra_complex.dat`. |
| `log.txt`, `exit.txt` | Solver messages and exit code. Look for `[SHUTOFF] stopped at step` in the log. |
| `metrics.json` | `peak_nm` in nm, `peak_A`, `cons` (maximum absolute value of 1 − R − T − A) and `shutoff` (true when the log contains the stop line). |
| `structure.json` | Generated solver input. |
| `raw/` | Solver outputs `adm_unitcell_spectra_complex.dat`, `adm_unitcell_monitors_complex.dat`, `autostop_trace.csv`, `build_info.txt`, `mode_summary.txt` and `solver_summary.txt`. |

The tutorial wrapper also saves these files.

| File | What it holds |
| --- | --- |
| `verdicts.txt` | Three result-check lines. |
| `job.txt`, `gpu.txt` | Run label (`local_quick` unless you set `JOB_ID`) and GPU name. |

The [archived 1.25 nm spectrum](../registered/05_solar_absorber/data/step3/cv_dx1.25/spectra.dat) from a uniform-grid run on a GeForce RTX 3060 peaks at 849.26 nm with A = 0.990. The 5 nm quick case on a GeForce RTX 3060 peaks at 782.78 nm with A = 0.9708. [Limits and notes](#limits-and-notes)

![Absorptance versus wavelength for the chosen gold disk array and the no-disk stack](chosen_absorption.png)

The curves show the archived 1.25 nm FDTD spectrum for the chosen design and the no-disk transfer-matrix control.

Regenerate the archive figure from the repository root.

```sh
python3 examples/05_solar_absorber/plot.py examples/registered/05_solar_absorber/data/step3/cv_dx1.25 \
  --single --selected --out examples/05_solar_absorber/chosen_absorption.png
```

Plot your 5 nm result with a dashed transfer-matrix curve for the same spacer and mirror without the disk. The command writes `quick.png` and `quick.json` next to the run. The JSON reports whether the plotter computed a solar-weighted average. If you set `OUT`, substitute it for `out/ex05/quick` in the plot and check commands.

```sh
python3 examples/05_solar_absorber/plot.py out/ex05/quick --single --selected --out out/ex05/quick/quick.png
```

### Is it right?

The runner already calls `step3.py judge`. To check saved output again, run the same check on the result directory. This updates `metrics.json`. The separate `judge.py` is for the [original design](baseline.md) and uses the maximum over the full band.

```sh
python3 examples/registered/05_solar_absorber/step3.py judge out/ex05/quick --prefix CV
```

The 5 nm quick results below are from a GeForce RTX 3060.

| Check | What to look for | Recorded 5 nm result |
| --- | --- | --- |
| Saved-column closure | Maximum absolute value of `1 - R - T - A` at most 0.001. | 9.81e-7 |
| Field shutoff | An explicit stop message in `log.txt`. | `explicit_stopped=True` |
| Resonance | The highest finite sampled local maximum in 500–1000 nm, excluding the endpoints of the spectrum. | 782.78 nm, A = 0.9708. The [archived 5 nm uniform-grid spectrum](../registered/05_solar_absorber/data/step3/cv_dx5/spectra.dat) from a GeForce RTX 3060 agrees to the recorded precision of 782.778589 nm and A = 0.970808. |

The check also requires a successful solver exit and 1201 finite rows with increasing frequency over the requested band. The 0.001 bound checks how well the saved columns satisfy A = 1 − R − T. The solver derives A from those same R and T values. Use the 5 nm peak as a repeatability diagnostic. The quick check sets no numerical tolerance around those peak values.

The disk-free transfer-matrix curve is a reference for the disk-free stack. The verification record reports the separate 2.5 nm comparison. For the selected disk, the peak wavelength shifted by 25.362873 nm from 2.5 to 1.25 nm, exceeding the 5 nm refinement limit. [Verification record](../registered/05_solar_absorber/README.md)

## Change something

After the default quick run, use a fresh output directory. From the repository root, run:

```sh
FW="$PWD/bin/femtowave"; OUT="$PWD/out/ex05/custom"
mkdir -p "$OUT" && cp out/ex05/quick/structure.json "$OUT/structure.json"
```

Edit the copy at `$OUT/structure.json` and run the solver block in [Input](#input) in the same shell. The tutorial runner regenerates its own input each time.

| Field | Try this |
| --- | --- |
| Disk `radius` | Use a positive radius. Try 75 nm for a larger disk. The [5 nm sweep](sweep.png) and [sweep table](../registered/05_solar_absorber/sweep_dx5.csv) show the sampled radii and spacer thicknesses. |
| Spacer thickness | Use a positive thickness and keep the stack inside the object region. Try a z size of 15 nm and a z centre of −7.5 nm. Move the disk centre to −35 nm to keep contact. |
| Cell width | Set both boxes' x/y sizes to 400 nm and use `--nx 80 --ny 80` at 5 nm spacing to increase the period. |

For a 15 nm spacer, omit `--selected` to plot the saved R, T and A. Compute a separate no-disk transfer-matrix curve with a 15 nm spacer if you want a matching control.

The sweep evaluated 16 geometries. The reported selection uses the highest peak A among geometries whose strongest interior peak lies in 600–900 nm. To run the selected geometry on the finest recorded uniform grid, use `validate` in place of `quick`.

## The model and the physics

The plane wave travels along +z with its electric field along x. It reaches the gold disk at −50 to −10 nm, then the silica spacer at −10 to 0 nm, and the gold mirror at 0 to 150 nm. The `pbc` scene repeats the 300 nm square cell in x and y. At 5 nm per cell, each z end has 48 cells (240 nm) of convolutional perfectly matched layer (CPML). The run uses the full cell without symmetry planes.

The source is 8 cells (40 nm) from the incident-side CPML. The reflection monitor is 20 cells (100 nm) beyond the source. Each monitor is 40 cells (200 nm) from the object region. The planes measure reflected and transmitted power fractions per cell. The finite mirror can transmit, so the solver computes absorptance as A = 1 − R − T. The planar reference provides a comparison for the disk-free stack. At 2.5 nm the separate planar baseline differed from its transfer-matrix reference by at most 0.000358267307 in A. [Verification record](../registered/05_solar_absorber/README.md)

See the [manual](../../docs/manual.md#42-periodic-structure-normal-incidence---scene-pbc) and the capability catalog for [periodic structure inputs](../../docs/capabilities.md#pbc-default-geometry-structure) and [spectra](../../docs/capabilities.md#pbc-default-outputs-spectra).

## Limits and notes

- The Yee grid represents the curved disk rim as a staircase. On the uniform meshes, the sampled resonance moved from 782.778589 nm at 5 nm to 823.893111 nm at 2.5 nm and 849.255984 nm at 1.25 nm. The last refinement moved the peak by 25.362873 nm, more than the 5 nm target, and changed peak A by 0.006589. The resonance wavelength remains sensitive to the grid. With a fixed graded z grid, halving the lateral spacing from 2.5 nm to 1.25 nm still moved the resonance by 6.360 nm. [Verification record](../registered/05_solar_absorber/README.md), [graded-z measurements](../../docs/notes/ex05_stage2_graded_z.md), [Grid and resonance limitations](../../docs/limitations.md#13-plasmonic-resonance-heights-linewidths-and-channel-balance-are-sensitive-to-the-grid)
- The 1201 output samples are evenly spaced in frequency from 299.792458 to 749.481145 THz, corresponding to vacuum wavelengths from 1000 to 400 nm. Finer frequency sampling traces the peak more closely. Resolving a narrow peak also needs a long field record. This case stops when the sampled E² ratio falls to 1e-8 or at 100000 steps. The spectral stop check starts beyond that cap. A field shutoff confirms decay and leaves spectral error unquantified.
- The peak values describe individual wavelengths. A solar-weighted average over 400–1000 nm requires a cited AM1.5G irradiance table.
