# Example 3 — A silicon strip waveguide at 1.55 µm

Launch the fundamental mode of a silicon strip in silica. The run saves plane flux and forward and backward mode amplitudes. Use them to check how much power reaches the upstream plane and how the mode propagates downstream.

On a GeForce RTX 3060 the quick run takes about 15 s, through the JSON wrapper (the Run step) or `run.sh quick` (earlier runs: 32 s). [Verification record](../registered/13_si_waveguide/README.md)

## Input

`sim.json`

```json
{
  "schema_version": 1,
  "structure": {"path": "sim_waveguide.json"},
  "domain": {"cell_nm": [2400, 2000, 4600], "boundary": {"x": "open", "y": "open", "z": "open"}},
  "grid": {"cell_nm": 20, "pml_nm": 240},
  "source": {"type": "mode", "wavelength_nm": 1550, "bandwidth_fraction": 0.05, "source_index": 50, "monitor_indices": [30, 80, 180]},
  "outputs": {"modal_flux": true},
  "execution": {"precision": "fp32", "gpus": 1, "stop": {"auto_shutoff": 0}, "max_steps": 10000, "outdir": "sim_out"}
}
```

| Field | Meaning |
| --- | --- |
| `schema_version`, `structure.path` | Input format version and companion file path. |
| `domain`, `grid` | Box lengths in x, y, z, cell spacing and absorbing layer thickness in nm. All faces are open. |
| `source` | Mode pulse at a design wavelength of 1550 nm. The field spectrum has a relative half-width of 0.05 at 1/e of its peak. Source and monitor indices are z planes. |
| `outputs`, `execution` | Save modal amplitudes and plane flux. This scene requires `auto_shutoff: 0` and runs `max_steps` = 10000 steps. It uses single precision on one GPU and writes `sim_out/` beside `sim.json`. |

`sim_waveguide.json`

```json
{
  "width_nm": 500,
  "height_nm": 220,
  "n_core": 3.48,
  "n_clad": 1.444
}
```

| Field | Meaning |
| --- | --- |
| `width_nm`, `height_nm` | Width along x and height along y of the centred strip, in nm. |
| `n_core`, `n_clad` | Real, constant refractive indices of the silicon core and silica cladding. |

Keep sim.json and sim_waveguide.json side by side in `examples/registered/13_si_waveguide/`.

The simulation input contract defines the waveguide companion. The general structure format describes the plane-wave scenes. [Simulation input contract](../../docs/sim_input.md#fields-and-physics), [structure format](../../docs/structure_file.md)

## Run

From the root of a Git clone, use Bash, the required Python environment and the fp32 waveguide solver built from the checked-out revision. Use a fresh checkout or archive any existing `sim_out/results/` beside the input. [Installation guide](../../docs/install.md), [Python prerequisites](../../docs/install.md#1-what-you-need), [waveguide build](../../docs/waveguide.md#build)

```sh
export PYTHON="${PYTHON:-python3}"
export PYTHONPATH="$PWD/python"
SIM=examples/registered/13_si_waveguide/sim.json
"$PYTHON" -m femtowave.run "$SIM" validate &&
"$PYTHON" -m femtowave.run "$SIM" resolve &&
"$PYTHON" -m femtowave.run "$SIM" run --solver-revision "$(git rev-parse HEAD)" &&
"$PYTHON" -m femtowave.run "$SIM" inspect --field termination --field validation --field metrics
```

| Step | Look for |
| --- | --- |
| Validate | `"status": "valid"`, `"scene": "waveguide"` and `"warnings": []`. |
| Resolve | `"status": "resolved"` and a path ending in `sim_out/resolved.json`. |
| Run | One line `Run <id> log …/sim_out/results/solver.log`, then about 15 s with no output (15.0 s on a GeForce RTX 3060), then a JSON record with the `manifest` path, `"execution": {"state": "completed", …}`, `"termination": "fixed_steps"` and `"validation": "not_run"` (this input requests no reference; the comparison script below is the check). |
| Inspect | JSON with `termination` (`"state": "fixed_steps"`, `"reason": "[WG] wrote waveguide.dat"`), `validation` (`"state": "not_run"`, `"reason": "no reference requested"`) and `metrics`: `forward_mode_ratio_k30`, `forward_mode_ratio_k80`, `forward_mode_ratio_k180` (centre-frequency forward modal power divided by the incident TE0 amplitude squared; 5.3e-15, 1.0000004 and 1.0000010 in the measured run). |

If Run reports `SOLVER_MISSING` (exit 4), build the solver first. If it reports `OUTPUT_EXISTS` (exit 3), archive `sim_out/results/`. After a run error with a manifest, use `inspect --field errors` and read `solver.log`.

### Without the JSON wrapper

```sh
examples/03_si_waveguide/run.sh quick
```

The console shows `Results: …/run.XXXXXXXX (mode: quick)`, `Running: …/bin/femtowave, width=0.50 um, bug=none`, the five checks below, and finally `Example exit status: 0` (about 15 s on a GeForce RTX 3060). The directory contains `w0.50_fp32.dat` and `w0.50_fp32.dat.log`.

<a id="result"></a>

## Results

Find these files in `sim_out/results/` beside `sim.json`.

| File | What it holds |
| --- | --- |
| `waveguide.dat` | Whitespace-separated monitor data. `inc` rows contain `rel_freq A_inc_real A_inc_imag`. `plane` rows contain `k rel_freq P a_plus_real a_plus_imag a_minus_real a_minus_imag`. The header gives the source plane `ks`, predicted `beta` in rad/cell, `cos_half`, `lambda0_cells` and `n_eff`. |
| `manifest.json` | Run and solver identity, wrapper timer through solver exit (`wall_time_s`), stop reason, the three `forward_mode_ratio_k*` metrics and the output inventory. |
| `resolved.json`, `solver.log` | Effective settings (also written one level up as `sim_out/resolved.json` by the Resolve step) and the solver's console output. |
| `inputs/sim.json`, `inputs/structure.json` | Archived inputs. To replay, restore `structure.json` as `sim_waveguide.json` beside `sim.json`. |

`k` is a z-plane index. `rel_freq` is frequency divided by design frequency minus one, so `0` is the design frequency. `P` is signed plane power in solver units. Join the split columns to form the complex incident amplitude `A_inc` and the forward and backward amplitudes `a_plus` and `a_minus`. At each frequency, divide `P` or `|a_plus|²` by `|A_inc|²` from the matching `inc` row to obtain a dimensionless flux or forward modal power ratio.

Plot the forward modal power at each sampled frequency for your fp32 run of the 500 nm (0.50 µm) strip (|a₊|²/|A_inc|² against frequency). The sampled offsets are −0.05, −0.02, 0, +0.02 and +0.05. At zero, the plane 80 and plane 180 curves should sit at 1 (on a GeForce RTX 3060, the `forward_mode_ratio_k80` and `forward_mode_ratio_k180` metrics were 1.0000004410 and 1.0000009929) and the plane 30 curve near 0. The command writes `w0.50.png` and prints its path after `plot:`. [Plotting dependencies](../../docs/install.md#5-plot-saved-data-on-a-separate-machine)

```sh
RESULTS="$(dirname "$SIM")/sim_out/results"
"$PYTHON" examples/registered/13_si_waveguide/plot.py "$RESULTS/waveguide.dat" --out "$RESULTS/w0.50.png"
```

### Is it right?

```sh
"$PYTHON" -m femtowave.run "$SIM" inspect --field execution --field termination --field validation --field metrics
RESULTS="$(dirname "$SIM")/sim_out/results"
"$PYTHON" tools/wg_gate.py "$RESULTS/waveguide.dat" --profile gpu32
```

Check that `execution.state` is `"completed"`, `termination.state` is `"fixed_steps"` and the `forward_mode_ratio_k80` and `forward_mode_ratio_k180` metrics are close to 1. This input requests no reference, so `validation.state` is `"not_run"`. The five quick checks compare with the injection mode, its discrete propagation prediction and the expected power and modal amplitude in a straight guide. The independent analytic slab comparison uses the separate wide-strip validation setting described below. The comparison script reads the same output, prints the five values below at the design frequency, and exits 0 when all are within the tolerances, 1 when one is outside, and 2 if the output cannot be read or the metrics cannot be computed reliably. For the shell route, give the script `w0.50_fp32.dat` from the `Results:` directory.

| Metric | Tolerance | Recorded value |
| --- | ---: | ---: |
| Absolute upstream plane power / incident power at plane 30 | 1e-4 | 7.9e-8 |
| Downstream mode-purity error | 1e-4 | 1.7e-6 |
| Relative propagation-constant error between planes 80 and 180 | 1e-5 | 1.4e-7 |
| Absolute deviation of downstream forward modal power / incident power from one | 1e-4 | 4.4e-7 |
| Absolute relative change in forward modal amplitude magnitude between planes 80 and 180 | 1e-4 | 2.8e-7 |

The recorded values are from the 0.50 µm fp32 shell run on a GeForce RTX 3060. The JSON wrapper run on a GeForce RTX 3060 with the current code gave 7.857e-8, 1.705e-6, 1.439e-7, 4.410e-7 and 2.759e-7, the same values as the shell run to the digits shown. Compare your values with the tolerances. [Verification record](../registered/13_si_waveguide/README.md#measured-on-an-rtx-3060)

## Change something

From the repository root, copy the two inputs to an unused directory. Point `SIM` in the [run block](#run) at the copied `sim.json`. Try one edit at a time and check the resolved settings before running.

| Field | Allowed values | Try this |
| --- | --- | --- |
| `width_nm` | Positive and smaller than the x span inside the absorbing layers. | Change 500 to 400 nm in `sim_waveguide.json`. The solver recomputes the mode for the narrower strip. |
| `source.bandwidth_fraction` | Greater than 0 and less than 1 in the schema. | Adjust the pulse bandwidth. The monitor frequency offsets stay fixed. |
| `execution.max_steps` | Integer from 1 to 2147483647 in the schema. | Increase the step count to observe the field for longer. The scene runs for exactly the specified number of steps. |

## The model and the physics

A straight silicon strip runs along +z in silica. The higher index confines the fundamental TE0 mode, whose electric field points mainly along x. The field extends into the silica. The run uses a 120 × 100 × 230 Yee grid with 20 nm cells and a Courant number of 0.5. A 12-cell convolutional perfectly matched layer (CPML) absorbs outgoing fields on each face, with a perfect electric conductor behind it.

![Silicon strip in silica with the launch plane, monitor planes and transverse cross-section](figures/geometry.png)

The mode solver uses the same cross-section and the wavenumber seen by the discrete time update. The total-field/scattered-field source injects that TE0 profile at plane 50. The monitors take Fourier samples of the tangential fields. They average H from the two half-cell planes around each E plane to calculate flux. The downstream mode-purity check compares plane flux with forward modal power times `cos_half`, the correction for that averaging. The phase between planes 80 and 180 gives the measured propagation constant in rad/cell. The predicted discrete `beta` selects the phase branch. [Mode solver](../../docs/mode_solver.md), [waveguide details](../../docs/waveguide.md)

Away from the design frequency, the source still uses the design-frequency mode profile. Upstream power ratios in the CPU fp64 measurements were 5.0e-5 and 4.6e-5 at −2% and +2%, and 3.2e-4 and 2.8e-4 at −5% and +5%. [Source and monitor details](../../docs/waveguide.md#what-it-does)

The shell `validate` setting also runs the 0.50 and 0.40 µm widths in both precisions and checks that a deliberately reversed launch is detected. To add the wide-strip comparison, build both precision binaries and run the following command from the repository root.

```sh
WAVEGUIDE_SLAB_CHECK=1 examples/03_si_waveguide/run.sh validate
```

The 8.0 µm-wide fp64 strip gave `beta` = 0.231898 rad/cell on a Tesla V100. The analytic fundamental TE solution for an infinite symmetric slab gives 0.231200 rad/cell. The relative difference was 3.0e-3 against a tolerance of 1%. The slab calculation is independent of the injection mode solver. The phase measurement uses the injected `beta` to select its branch. [Verification record](../registered/13_si_waveguide/README.md)

See the [manual](../../docs/manual.md) and the capability catalog for [geometry](../../docs/capabilities.md#waveguide-geometry), [source and boundaries](../../docs/capabilities.md#waveguide-source), and [outputs](../../docs/capabilities.md#waveguide-outputs).

## Limits and notes

- The scene supports one straight strip with constant, lossless indices. Here transmission means forward modal power divided by incident modal power. The result file also gives signed plane power in solver units. Ports and S-parameters are outside the scope of this scene.
- The run uses a fixed step count. The comparisons leave grid, time-window, transverse-domain and CPML convergence, and a full power balance, unverified. [Automatic shutoff guide](../../docs/autostop.md), [limitations](../../docs/limitations.md)
