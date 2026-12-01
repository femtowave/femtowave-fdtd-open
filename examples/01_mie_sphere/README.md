# Example 1 — Light scattering by a sphere

## Problem

Compute extinction and scattering for an isolated, lossless dielectric sphere in vacuum. The registered mid-infrared case d uses a radius of 1300 nm and refractive index 2.25. It compares both efficiencies with the exact Mie solution at 401 vacuum wavelengths from 4400 to 8000 nm. The acceptance limit is 0.9% for each efficiency, using the maximum absolute difference divided by the maximum of the corresponding Mie efficiency over the sampled wavelengths.

## Model

[![Three central cross-sections of the sphere and its cubic domain](figures/geometry.png)](figures/geometry.png)

The wrapper selects the `openspace` scene. The sphere is centred in a 9984 nm cube with 156 Yee cells per axis, each 64 nm wide. A 25-cell convolutional perfectly matched layer (CPML) absorbs outgoing fields on all six faces. A pulsed plane wave propagates along +z with the electric field along x. The total-field/scattered-field (TF/SF) box encloses the sphere, with the incident field added inside the box and only the scattered field outside.

The flux box just inside the TF/SF box measures spectral power flow. Inward total-field flux gives absorption, and the incident–scattered interference term gives extinction. The solver calculates scattering as extinction minus absorption. Dividing each incident-flux-normalised cross section by πr² gives a dimensionless efficiency. For this lossless model, analytic absorption is zero. Any computed absorption is a numerical residual.

The [capability catalog](../../docs/capabilities.json) lists [geometry.structure](../../docs/capabilities.md#openspace-geometry-structure), [materials.base](../../docs/capabilities.md#openspace-materials-base), [source.normal](../../docs/capabilities.md#openspace-source-normal), [outputs.spectra](../../docs/capabilities.md#openspace-outputs-spectra), [execution.one](../../docs/capabilities.md#openspace-execution-one) and [stop](../../docs/capabilities.md#openspace-stop) for this scene. The JSON request `outputs.cross_sections` selects the spectrum capability and adds a cross-section CSV.

## Input

The complete case-d input is [sim.json](../registered/01_mie_sphere/sim.json). Its structure path is relative to that file, so keep [sim_sphere.json](../registered/01_mie_sphere/sim_sphere.json) beside it.

```json
{
  "schema_version": 1,
  "structure": {
    "path": "sim_sphere.json"
  },
  "domain": {
    "cell_nm": [
      9984,
      9984,
      9984
    ],
    "boundary": {
      "x": "open",
      "y": "open",
      "z": "open"
    }
  },
  "source": {
    "type": "plane_wave",
    "direction": "+z",
    "polarization": "x",
    "wavelength_nm": [
      4400,
      8000
    ],
    "n_freq": 401
  },
  "grid": {
    "cell_nm": 64,
    "pml_nm": 1600
  },
  "outputs": {
    "cross_sections": true
  },
  "execution": {
    "precision": "fp32",
    "gpus": 1,
    "stop": {
      "auto_shutoff": 0.001
    },
    "max_steps": 150000,
    "outdir": "sim_out"
  },
  "reference": {
    "type": "mie_sphere",
    "tolerance_ext": 0.009,
    "tolerance_sca": 0.009
  }
}
```

| Field | Meaning |
| --- | --- |
| `schema_version`, `structure.path` | Version of the simulation input contract and name of the companion geometry file. |
| `domain.cell_nm`, `domain.boundary.x/y/z` | Domain side lengths in x, y, z order, in nm, and the boundary type on each pair of faces. |
| `source.type`, `source.direction`, `source.polarization` | Plane-wave illumination, propagation direction and transverse electric-field axis. |
| `source.wavelength_nm`, `source.n_freq` | Inclusive vacuum-wavelength monitor endpoints in nm and the number of uniformly spaced samples. Here the interval between samples is 9 nm. |
| `grid.cell_nm`, `grid.pml_nm` | Yee grid spacing and requested CPML thickness, both in nm. Resolve reports the effective thickness in whole cells. |
| `outputs.cross_sections` | Save the native flux spectrum and cross-section CSV. |
| `execution.precision`, `execution.gpus` | Use single-precision fields and one GPU. |
| `execution.stop.auto_shutoff`, `execution.max_steps` | Stop when the sampled interior sum of E² falls to the specified fraction of its peak after source clearance, or at the integer step cap, whichever comes first. |
| `execution.outdir` | Output directory relative to the simulation input. |
| `reference.type`, `reference.tolerance_ext`, `reference.tolerance_sca` | Compare against Mie for a centred sphere in vacuum. The two dimensionless fractions set the EXT and SCA limits, respectively. |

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
| `femtowave_structure`, `units` | Structure format version and the unit for geometry coordinates and dimensions. |
| `materials`, `materials.silicon.eps` | Named material table and constant relative permittivity. The legacy key `silicon` is a lookup label. The value 5.0625 defines the lossless, nondispersive ZnS-like model with n = 2.25. |
| `objects`, `objects[0].name`, `objects[0].shape` | Geometry list, object identifier and primitive shape. |
| `objects[0].material`, `objects[0].center`, `objects[0].radius` | Material-table key, centre coordinates relative to the domain centre, and physical radius in nm. The wrapper derives the solver and Mie reference radii from this geometry. |

See the [simulation input contract](../../docs/sim_input.md) and [structure format](../../docs/structure_file.md) for the full field definitions.

## Modify

To reproduce the registered radius edit, copy the two inputs together to a fresh directory. From the repository root, choose an unused destination.

```sh
CASE=examples/registered/01_mie_sphere
DEST=ex01-radius
mkdir "$DEST" && cp "$CASE/sim.json" "$CASE/sim_sphere.json" "$DEST/"
```

In `ex01-radius/sim_sphere.json`, change only `objects[0].radius` from 1300 to 1364. In [Run](#run), set `SIM=ex01-radius/sim.json` after the default assignment, before Validate. Compare the two runs' resolved files. The grid, CPML and monitor band stay fixed.

| Field | Unit and legal range | Edit, effect and expected Resolve change |
| --- | --- | --- |
| `objects[0].radius` | nm. For this centred sphere and fixed layout, 0 < r ≤ 2944 nm. | **1300 → 1364** enlarges the sphere and its reference area. `solver_settings.reference_radius_nm` and `reference.radius_nm` both become 1364, `argv` changes `--radius-nm` from `1300.0` to `1364.0`, and `solver_settings.ntff_margin_cells` falls from 27.6875 to 26.6875. |
| `source.n_freq` | Integer wavelength sample count, 2–2147483647 in the schema, with practical resource limits. | **401 → 201** gives fewer samples over the same band. `source.n_freq` and `argv`'s `--nfreq` both become 201. |
| `execution.max_steps` | Integer time steps, 1–2147483647. | **150000 → 100000** lowers the cap if decay has yet to trigger a stop. `execution.max_steps` and `argv`'s `--nmax` both become 100000. |
| `execution.stop.auto_shutoff` | Dimensionless fraction, 0 ≤ value < 1. Zero disables the rule. | **0.001 → 0.002** permits a stop at a higher remaining field-square level. `execution.stop.auto_shutoff` and `argv`'s `--auto-shutoff` both become 0.002. |

The NTFF margin is the clearance from the centred enclosing sphere to the nearest face of the flux box, expressed in grid cells. For this layout the face is 48 cells from the centre. The wrapper requires at least two cells of clearance. This is a geometric check. The other three edits are independent preflight exercises. Apply each to a fresh copy of the original pair and run Validate and Resolve before deciding whether to run the solver.

## Run

Start in a shell at the repository root after [checking the prerequisites and building](../../docs/install.md) with `tools/build_v1.sh`. The install guide lists the [visible-band quick check (case a)](../../docs/install.md#44-additional-visible-band-glass-sphere-check-from-the-shell-case-a) alongside this mid-infrared JSON walkthrough (case d). The JSON run step records the Git revision, so use a `git clone`, not a ZIP download.

Set `PYTHON` to the interpreter with NumPy. The wrapper, plotter and shell example can then use the same environment.

```sh
export PYTHON="${PYTHON:-python3}"
"$PYTHON" -c "import numpy; print(numpy.__version__)"
export PYTHONPATH="$PWD/python"
SIM=examples/registered/01_mie_sphere/sim.json
```

Run each command in order and check its exit status before continuing.

```sh
"$PYTHON" -m femtowave.run "$SIM" validate
"$PYTHON" -m femtowave.run "$SIM" resolve
"$PYTHON" -m femtowave.run "$SIM" run --solver-revision "$(git rev-parse HEAD)"
"$PYTHON" -m femtowave.run "$SIM" inspect --field termination --field validation --field metrics
```

- **Validate** prints a JSON object with `status: valid`, the scene, the audited revision and catalog hash, and warnings. The expected warning records the fixed nominal 300–900 nm pulse parameters alongside the much longer 4400–8000 nm monitor band. Measure incident support using the injected-pulse DFT at the monitor wavelengths. The [case-d conditioning measurements](../registered/01_mie_sphere/conditioning/issue193/README.md) passed the registered checks for this band and pulse. See the [raw incident spectrum](../registered/01_mie_sphere/conditioning/issue193/incident_source.dat) and the [method for recording diagnostics](../../docs/incident_conditioning.md). Preflight checks the input contract and layout. Field decay and numerical convergence require separate evidence.
- **Resolve** prints `status: resolved`, `scene: openspace` and a `path` ending in `sim_out/resolved.json` beside the input. Open that file for the mesh, CPML, time step, reference and argument array. The run archives its effective configuration as `sim_out/results/resolved.json`.
- **Run** needs an unused `sim_out/results` directory. Archive existing results or run from a fresh copy first. Record the actual source revision of the built executable. The wrapper reports progress, prints a JSON run record, and stores the manifest and logs in `sim_out/results`. A `SOLVER_MISSING` diagnostic (exit 4) names the path to build or override with `--solver PATH` before `results/` is created. For a failure with an existing manifest, use `inspect --field errors` and read `solver.log`.
- **Inspect** reads the saved manifest. An archived run can be inspected by passing its `manifest.json` in place of `"$SIM"`. See [Result](#result) for the fields to read.

### Without the JSON wrapper

After building, run `examples/01_mie_sphere/run.sh` for case d, pass `a` for the visible-band glass quick check, or pass `abc` for all three visible-band cases. The shell route writes `examples/01_mie_sphere/out/<case>/` and recreates selected case directories. Read `log.txt` for the stop reason and the final script verdict for the comparison. The [shell registration](../registered/01_mie_sphere/README.md) documents selection, output and plotting.

## Result

![Case-d extinction and scattering efficiencies versus wavelength in µm, with signed peak-normalised Mie residuals in percent](figures/case_d_wrapper.png)

The figure uses the [retained native spectrum](../registered/01_mie_sphere/conditioning/issue193/case_d_spectra.dat), which has the recorded EX1W1 spectrum hash. It was regenerated in the wrapper output layout using the resolved case-d reference and a recomputed comparison log. The upper panel shows dimensionless efficiencies. The lower panel shows signed residuals as percentages of the corresponding Mie maxima, with the ±0.9% limits.

To redraw the figure from your own run, point the plotter at the results directory beside the selected input:

```sh
RESULTS="$(dirname "$SIM")/sim_out/results"
PYTHON="${PYTHON:-python3}"
"$PYTHON" examples/registered/01_mie_sphere/plot.py "$RESULTS"
```

The plotter loads the native spectrum, the saved comparison from `reference.log`, and the radius, permittivity and thresholds from `resolved.json`. It computes the Mie curves at the native sample wavelengths, labels the figure with the resolved radius and writes `mie_midir_zns.png` into the results directory. If Matplotlib is absent on the GPU machine, copy the complete results directory to a plotting machine with NumPy and Matplotlib. Set `RESULTS` to the copied directory and run the same plot command. Plotting needs no GPU.

Read the named Mie metrics `mie_ext_max_abs_error_pct` and `mie_sca_max_abs_error_pct`, along with `validation.state` and `termination.condition_met`. Inspect prints JSON. Omit selectors to see the full manifest, or ask for the run identity, execution state and output files alongside those verdicts.

```sh
"$PYTHON" -m femtowave.run "$SIM" inspect --field run_id --field gpu --field steps \
  --field wall_time_s --field execution --field termination --field validation --field metrics --field artefacts
```

For EX1W1, the recorded run ID was `e5e22daa61f04632b643f4de9fcc734d`; one GPU was recorded, execution completed, and automatic shutoff passed at 37888 steps. Mie validation passed with 0.4171% EXT and 0.4085% SCA. The manifest's `wall_time_s` measures the solver subprocess interval. The walkthrough's elapsed wrapper time also includes preflight and result collection.

| Raw file in `sim_out/results/` | Contents |
| --- | --- |
| `fdtd_spectra*.dat` | The exact name is in `artefacts`. Columns are `lambda_nm EXT ABS SCA`, with dimensionless efficiencies. |
| `cross_sections.csv` | Sampled wavelengths in nm and the three cross sections in nm². |
| `manifest.json`, `resolved.json`, `build_info.txt` | Run identity, hashed artefacts, effective settings and build record. |
| `solver.log`, `reference.log` | Native setup and shutoff messages, and the numeric Mie comparison. |
| `inputs/sim.json`, `inputs/structure.json` | Archived input pair. For a fresh replay, restore `inputs/structure.json` as `sim_sphere.json` beside `sim.json`. |

To repeat the numeric comparison from a copied results directory, use the comparator at the recorded source revision. This keeps the saved arguments intact and runs with the results directory as the working directory, so the spectrum basename resolves.

```sh
"$PYTHON" - "$RESULTS" <<'PY'
import json
from pathlib import Path
import subprocess
import sys

results = Path(sys.argv[1]).resolve()
manifest = json.loads((results / "manifest.json").read_text(encoding="utf-8"))
args = manifest["validation"]["argv"]
comparator = Path("tools/mie.py").resolve()
raise SystemExit(subprocess.call([sys.executable, str(comparator), *args[2:]], cwd=results))
PY
```

## Evidence

The [EX1D registration](../registered/01_mie_sphere/README.md#case-d-registration-entry-written-before-registration-run-ex1d) and [wrapper gate registration](../registered/01_mie_sphere/sim_gates.md) give the fixed comparison and stop criteria. The recorded jobs used one GeForce RTX 3060 and fp32. Wrapper walkthroughs EX1W1 and EX1W2 used solver revision `8613405d75f830df1d202084705280907ccb1d88`.

| Job | Radius (nm) | Steps | Elapsed command time (s) | EXT / SCA | Manifest run ID |
| --- | ---: | ---: | ---: | --- | --- |
| EX1D, shell registration | 1300 | 37888 | 88.8 | 0.4171% / 0.4085% | Shell registration predates wrapper manifests |
| EX1W1, wrapper identity | 1300 | 37888 | 90.368 | 0.4171% / 0.4085% | `e5e22daa61f04632b643f4de9fcc734d` |
| EX1W2, wrapper radius edit | 1364 | 38912 | 92.438 | 0.8785% / 0.8797% | `40b54eeb96794e39a1d232599146b04d` |

EX1W1 met the 180 s wrapper limit and reproduced EX1D spectrum bytes (SHA-256 `3b60d3547c7304b27b81ea755d1529c4402c70d5e8eddc99f30db824ea26e6ae`). EX1W2 kept the same simulation JSON and produced the registered four resolved changes and a different spectrum (SHA-256 `018972b18a7aa7792b4594c66a5f262832c7f3edf3354ed99ed0c6fa2b88e71e`). Both walkthroughs recorded wrapper exit zero, automatic shutoff at level 0.001, and EXT and SCA errors within the unchanged 0.9% limits.

### Limits

- The Mie checks cover the sampled wavelengths. The result and the field-square shutoff criterion give separate evidence. Mesh, time-window and between-sample convergence remain unestablished.
- The high-index pilot (n = 3.42, radius 1050 nm, 64 nm cells) was 3.9% off Mie and reached 150000 steps without meeting the decay criterion (MIDIR3/MIDIR4). No convergence claim is made for that case. On the Yee grid, the sphere’s curved surface is represented as a staircase, which introduces a known geometry error. **Inference** — staircasing contributes to the pilot discrepancy. Body-fitted finite element and discontinuous Galerkin methods represent the curved surface directly. See [limitations §13](../../docs/limitations.md#13-plasmonic-resonance-heights-linewidths-and-channel-balance-are-sensitive-to-the-grid). Narrow resonances can require both a finer spectral sampling grid and a longer observation time.
- The structure-file workflow uses the full domain. See [open-space limitations](../../docs/limitations.md) for structure symmetry and CPML considerations.
