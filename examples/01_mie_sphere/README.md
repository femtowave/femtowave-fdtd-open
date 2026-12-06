# Example 1 — Light scattering by a sphere

Compute mid-infrared extinction and scattering for a sphere in vacuum. The run saves spectra and a comparison with the analytic Mie solution.

The measured run took 88.8 s on a GeForce RTX 3060 (shell route). The JSON wrapper route took 90.0 s on the same GPU model with the current code. [Verification record](../registered/01_mie_sphere/README.md)

## Input

`sim.json`

```json
{
  "schema_version": 1,
  "structure": {"path": "sim_sphere.json"},
  "domain": {"cell_nm": [9984, 9984, 9984], "boundary": {"x": "open", "y": "open", "z": "open"}},
  "source": {"type": "plane_wave", "direction": "+z", "polarization": "x", "wavelength_nm": [4400, 8000], "n_freq": 401},
  "grid": {"cell_nm": 64, "pml_nm": 1600},
  "outputs": {"cross_sections": true},
  "execution": {"precision": "fp32", "gpus": 1, "stop": {"auto_shutoff": 0.001}, "max_steps": 150000, "outdir": "sim_out"},
  "reference": {"type": "mie_sphere", "tolerance_ext": 0.009, "tolerance_sca": 0.009}
}
```

| Field | Meaning |
| --- | --- |
| `schema_version`, `structure.path` | Input format version and companion file path. |
| `domain`, `grid` | Box size, cell size and absorbing layer thickness in nm. All faces are open. |
| `source` | Plane wave along +z with the electric field along x. The monitor samples 401 vacuum wavelengths from 4400 to 8000 nm. |
| `outputs`, `execution` | Save spectra and cross sections. Run in single precision on one GPU, with a decay stop rule and a step cap. |
| `reference` | Compare extinction and scattering with Mie. Tolerances are fractions. |

`sim_sphere.json`

```json
{
  "femtowave_structure": 1,
  "units": "nm",
  "materials": { "silicon": { "eps": 5.0625 } },
  "objects": [
    { "name": "sphere", "shape": "sphere", "material": "silicon", "center": [0, 0, 0], "radius": 1300 }
  ]
}
```

| Field | Meaning |
| --- | --- |
| `femtowave_structure`, `units` | Structure format version and geometry unit. |
| `materials` | The input key `silicon` labels the ZnS-like test dielectric (relative permittivity 5.0625, refractive index 2.25). The material is lossless and nondispersive. |
| `objects` | Shape, material, centre relative to the box centre, and radius in nm. |

Keep the two files side by side in `examples/registered/01_mie_sphere/`. [sim.json](../registered/01_mie_sphere/sim.json), [sim_sphere.json](../registered/01_mie_sphere/sim_sphere.json)

Full field definitions are in the [Simulation input contract](../../docs/sim_input.md#fields-and-physics) and [structure format](../../docs/structure_file.md).

## Run

From the root of a Git clone, use Bash, the required Python environment and a solver built from the checked-out revision. Use a fresh checkout or archive any existing `sim_out/results/` first. [Installation guide](../../docs/install.md), [Python prerequisites](../../docs/install.md#1-what-you-need)

```sh
export PYTHON="${PYTHON:-python3}"
export PYTHONPATH="$PWD/python"
SIM=examples/registered/01_mie_sphere/sim.json
"$PYTHON" -m femtowave.run "$SIM" validate &&
"$PYTHON" -m femtowave.run "$SIM" resolve &&
"$PYTHON" -m femtowave.run "$SIM" run --solver-revision "$(git rev-parse HEAD)" &&
"$PYTHON" -m femtowave.run "$SIM" inspect --field termination --field validation --field metrics
```

| Step | Look for |
| --- | --- |
| Validate | `"status": "valid"`, `"scene": "openspace"` and one expected warning: the incident pulse uses its fixed nominal 300–900 nm settings while `wavelength_nm` sets the monitor samples. |
| Resolve | `"status": "resolved"` and a path ending in `sim_out/resolved.json`. |
| Run | One line `Run <id> log …/sim_out/results/solver.log`, then about 1.5 minutes with no output (90.0 s on an RTX 3060), then a JSON record with the `manifest` path, `"execution": {"state": "completed", …}`, `"termination": "auto_shutoff"` and `"validation": "passed"`. |
| Inspect | JSON with `termination`, `validation` and `metrics`. |

If Run reports `SOLVER_MISSING` (exit 4), build first (see the installation guide). If it reports `OUTPUT_EXISTS` (exit 3), archive `sim_out/results/`. After any other failure, run `inspect --field errors` and read `solver.log`.

### Without the JSON wrapper

```sh
examples/01_mie_sphere/run.sh
```

This runs case d and writes `examples/01_mie_sphere/out/d/` (`log.txt`, `fdtd_spectra*.dat`, `mie.dat`, `zns_r1300.json` and solver records) and the plot `examples/01_mie_sphere/out/mie_midir_zns.png`. The script exits 0 when both comparisons are within tolerance, 1 for a failed comparison and 2 for a run failure.

<a id="result"></a>

## Results

Find these files in `sim_out/results/` beside `sim.json`. The example spectrum filename, probe coordinates and manifest timer below come from the 64 nm fp32 JSON-wrapper replay on a GeForce RTX 3060.

| File | What it holds |
| --- | --- |
| `fdtd_spectra*.dat` | `lambda_nm EXT ABS SCA`. Wavelength is in nm. Extinction, absorption and scattering efficiencies are dimensionless. The exact name is under `artefacts` (`"$PYTHON" -m femtowave.run "$SIM" inspect --field artefacts`). The replay produced `fdtd_spectra_opt20_baselinecli_structure.dat`. |
| `probe_timeseries.csv` | `step,sumE2,sumPsi2,Ex_probe`: time-step index, raw sum of squared E samples, raw sum of squared dispersive-state components, and one Yee Ex sample. No unit conversion. The first line is a `#` header that also names the probe cell (`probe i=104 k=79 j=79`). Rows start at step 500. |
| `cross_sections.csv` | `lambda_nm`, `extinction_nm2`, `absorption_nm2`, `scattering_nm2`. Wavelength is in nm and cross sections are in nm². ABS is a numerical residual near zero for this lossless sphere and can be slightly negative. |
| `manifest.json` | Run and build identity, stop reason, Mie metrics and output inventory. `wall_time_s` is the wrapper's timer. It runs from just before the wrapper hashes the solver executable and rechecks the inputs until the solver exits (81.0 s in the replay). |
| `resolved.json`, `build_info.txt` | Effective settings and the solver build record. |
| `solver.log`, `reference.log` | Solver setup and shutoff messages, and the numeric Mie comparison. |
| `inputs/sim.json`, `inputs/structure.json` | Archived inputs. For a replay, save `structure.json` as `sim_sphere.json` beside the restored `sim.json`. |

![Extinction and scattering efficiencies versus wavelength in µm, with signed differences from Mie in percent](figures/case_d_wrapper.png)

The figure uses the [retained case-d spectrum](../registered/01_mie_sphere/conditioning/case_d/case_d_spectra.dat). The figure uses µm on the wavelength axis (1 µm = 1000 nm). The data files use nm. The upper panel shows efficiencies. The lower panel shows signed differences as percentages of the corresponding Mie maxima; dashed lines mark the ±0.9% tolerance. With the plotting dependencies installed, this command writes `mie_midir_zns.png` to the results directory. It prints the same `nfreq 401  max|dEXT|/max(Qext) = …` line as `reference.log`, then `plot: …/sim_out/results/mie_midir_zns.png`.

```sh
RESULTS="$(dirname "$SIM")/sim_out/results"
"$PYTHON" examples/registered/01_mie_sphere/plot.py "$RESULTS"
```

### Is it right?

```sh
"$PYTHON" -m femtowave.run "$SIM" inspect --field termination --field validation --field metrics
```

Check that `termination.condition_met` is `true`, `validation.state` is `"passed"`, and `validation.reason` reads like `nfreq 401  max|dEXT|/max(Qext) = 0.4171 %  max|dSCA|/max(Qsca) = 0.4085 %`. Values from another GPU may differ slightly; the criterion is the tolerance. Each metric divides the largest absolute difference by the largest corresponding Mie efficiency over the sampled wavelengths.

| Metric | Tolerance | Recorded value |
| --- | ---: | ---: |
| `mie_ext_max_abs_error_pct` | 0.9% | 0.4171% |
| `mie_sca_max_abs_error_pct` | 0.9% | 0.4085% |

Both recorded runs stopped automatically at step 37888 and produced identical spectra. [Verification record](../registered/01_mie_sphere/README.md)

## Change something

From the repository root, choose an unused directory and copy the pair.

```sh
CASE=examples/registered/01_mie_sphere
DEST=ex01-radius
mkdir "$DEST" && cp "$CASE/sim.json" "$CASE/sim_sphere.json" "$DEST/"
```

Try one edit at a time on a fresh copy. In the run block, set `SIM=ex01-radius/sim.json` in place of the default assignment. Check the resolved settings before running the solver. [Run](#run)

| Field | Allowed values | Try this |
| --- | --- | --- |
| `objects[0].radius` | Greater than zero and at most 2944 nm for this centred sphere and fixed layout. | In `sim_sphere.json`, change 1300 to 1364 nm. The sphere grows, the solver and Mie reference radii both become 1364 nm, and clearance to the flux box decreases. The recorded run at 1364 nm gave 0.8785% EXT and 0.8797% SCA and stopped at step 38912. |
| `source.n_freq` | Integer from 2 to 2147483647 in the schema, subject to available resources. | Change 401 to 201 for fewer wavelength samples across the same band. |
| `execution.max_steps` | Integer from 1 to 2147483647. | Change 150000 to 100000 to lower the cap. This affects runs still going when they reach the new cap. |

## The model and the physics

This case models an isolated, lossless dielectric sphere in vacuum and compares the simulated efficiencies with the exact Mie solution. The sphere has a radius of 1300 nm and a constant relative permittivity of 5.0625, corresponding to a refractive index of 2.25. The monitor samples the vacuum wavelengths from 4400 to 8000 nm at 9 nm intervals.

![Three central cross-sections of the sphere and its cubic domain](figures/geometry.png)

The `openspace` scene centres the sphere in a 9984 nm cube. The Yee grid has 156 cells per axis, each 64 nm wide. A 25-cell convolutional perfectly matched layer (CPML) absorbs outgoing fields on all six faces. A pulsed plane wave travels along +z with its electric field along x. The total-field/scattered-field (TF/SF) box adds the incident wave inside the box. Only the scattered field is present outside it.

The flux box just inside the TF/SF box measures spectral power flow. Inward total-field flux gives absorption, and the interference between the incident and scattered fields gives extinction. The solver calculates scattering as extinction minus absorption. Dividing the powers by the incident flux density gives cross sections. Dividing the cross sections by πr² gives efficiencies. Analytic absorption is zero for this lossless sphere, so computed absorption is a numerical residual.

See the [manual](../../docs/manual.md) for the open-space workflow and the capability catalog for [geometry.structure](../../docs/capabilities.md#openspace-geometry-structure), [materials.base](../../docs/capabilities.md#openspace-materials-base), [source.normal](../../docs/capabilities.md#openspace-source-normal), [outputs.spectra](../../docs/capabilities.md#openspace-outputs-spectra), [execution.one](../../docs/capabilities.md#openspace-execution-one) and [stop](../../docs/capabilities.md#openspace-stop).

## Limits and notes

- The Yee grid represents the curved surface as a staircase. The Mie comparison covers the sampled wavelengths. Narrow resonances can require finer wavelength sampling and a longer observation time. Grid and time convergence for this setting remain unverified. [Grid and resonance limitations](../../docs/limitations.md#13-plasmonic-resonance-heights-linewidths-and-channel-balance-are-sensitive-to-the-grid)
- After the source clears, automatic shutoff checks whether the sampled interior sum of E² has fallen to the specified fraction of its peak. The step cap can end the run first.
- The source uses fixed nominal pulse settings of 300–900 nm. The longer wavelength range in the input sets the monitor samples. Use the injected-pulse spectrum to assess incident support in that band. [Incident-spectrum measurements](../registered/01_mie_sphere/conditioning/case_d/README.md), [raw incident spectrum](../registered/01_mie_sphere/conditioning/case_d/incident_source.dat), [diagnostics guide](../../docs/incident_conditioning.md)
- The structure-file workflow uses the full domain and one GPU. [Open-space limitations](../../docs/limitations.md)
- The displayed plot uses the [retained native spectrum](../registered/01_mie_sphere/conditioning/case_d/case_d_spectra.dat). Plotting saved results needs no GPU. [Plotting dependencies](../../docs/install.md#5-plot-saved-data-on-a-separate-machine)
- For the shell route, look in `examples/01_mie_sphere/out/<case>/` and read `log.txt` for the stop reason. Pass `a` to run the [visible-band glass sphere quick check](../../docs/install.md#44-additional-visible-band-glass-sphere-check-from-the-shell-case-a).
