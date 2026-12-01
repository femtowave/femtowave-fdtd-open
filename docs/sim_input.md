# Simulation input contract v1

Use [the JSON schema](../python/femtowave/schema/sim_v1.json) to prepare a configuration.
The wrapper uses the versioned [capability catalog](capabilities.json) when checking requested outputs and device counts.
`validate` prints the audited solver commit and catalog SHA-256.
`resolve` records the same catalog identity, the checked configuration and the command.

## Run the registered mid-infrared sphere

For setup, the two case-d input files and the open-space capability rows, see the [Example 1 walkthrough](../examples/01_mie_sphere/README.md#run).
Build with `tools/build_v1.sh` and use Python with NumPy. Start in the repository root.

~~~sh
export PYTHONPATH="$PWD/python"
SIM=examples/registered/01_mie_sphere/sim.json
python -m femtowave.run "$SIM" validate
python -m femtowave.run "$SIM" resolve
python -m femtowave.run "$SIM" run --solver-revision "$(git rev-parse HEAD)"
python -m femtowave.run "$SIM" inspect --field termination --field validation --field metrics
~~~

Use `--solver-revision` to record the actual source commit used for the binary. The binary SHA-256
and native build record identify the executable and runtime settings. `--solver FILE` selects an
alternative binary built at the precision declared in the input.

The example uses the [registered case-d parameters](../examples/registered/01_mie_sphere/README.md)
and the [same sphere geometry](../examples/registered/01_mie_sphere/sim_sphere.json).
To run a radius variation, copy `sim.json` and `sim_sphere.json` together into a new directory.
Edit only the sphere's `radius` in the copied structure, in nm. Then run the same commands with
`SIM` pointing to the copy. Compare the derived `solver_settings.reference_radius_nm`,
`solver_settings.ntff_margin_cells`, `reference.radius_nm` and `--radius-nm` in the resolved
files. The paths will reflect the location of each copy.

A completed run's manifest is under `sim_out/results/manifest.json`. Pass that path to
`inspect` to query an archived run independently of the original input tree. For example,
`--field validation.state --field termination.condition_met` returns those two fields as a
JSON object. Indices work in dotted field paths, as in `--field metrics.0.name`. Omit the field
options for the full manifest. In the example, find the metrics by name
`mie_ext_max_abs_error_pct` and `mie_sca_max_abs_error_pct` and use `validation.state` for the
verdict at the configured limits. `cross_sections.csv` contains cross sections in nm². The
native spectrum contains efficiencies. Use the wavelength column as the horizontal axis and the
appropriate quantity on the vertical axis.

## Replay an archived comparison

Keep the results directory together, including `manifest.json` and the raw spectrum named
in `validation.argv[3]` and listed in `artefacts`. Set `RESULTS` to the relocated results
directory and `SOURCE` to an absolute path to a local checkout at the revision that supplied
the original comparator. Use the run's source record to identify that revision.
`solver.revision` identifies the binary's source and can also identify the comparator when
both came from that revision.

Run the following with a local interpreter that has NumPy and SciPy. The command uses the
archived spectrum basename, radius in nm, relative permittivity, and both tolerance fractions
from the manifest. The comparison prints its new result to the terminal and leaves the
archived verdict and reference log intact.

~~~sh
(
    cd "$RESULTS" || exit
    python - "$SOURCE/tools/mie.py" <<'PY'
import json
from pathlib import Path
import subprocess
import sys

manifest = json.loads(Path("manifest.json").read_text(encoding="utf-8"))
argv = manifest["validation"]["argv"]
raise SystemExit(subprocess.call([sys.executable, sys.argv[1], *argv[2:]]))
PY
)
~~~

## Replay the solver

1. Copy files from the manifest's `archived_inputs` into a new input tree. Each `path`
   gives the archived copy and `original_path` identifies the original name and location.
   Restore the structure at the path named by `structure.path` relative to the simulation
   JSON. Restore each material file at the path named by its `file` entry relative to the
   structure JSON. For case d, copy `inputs/sim.json` as `sim.json` and
   `inputs/structure.json` as `sim_sphere.json` into the same new directory.
2. Use the manifest's `solver` record to select the local binary and check its hash and
   build. Read `argv` from the archived `resolved.json` and replace `argv[0]` with the
   absolute local binary path. For a structure-file scene, replace the argument after
   `--structure` with the absolute path to the restored structure. Keep the other
   arguments and pass each array entry as one argument.
3. Launch that command with a fresh, empty directory as its working directory so relative
   output paths resolve there. Use the recorded `environment_overrides` from
   `resolved.json` with the corresponding local device and library settings. Clear
   unrelated inherited solver overrides. The manifest's `effective_environment` also
   includes settings already supplied by solver flags.

## Fields and physics

| Field | Meaning |
| --- | --- |
| `structure.path` | Path relative to the simulation JSON. Plane-wave scenes use the [solver structure format](structure_file.md), with coordinates relative to the structure origin. Waveguide uses the JSON object in the schema's `waveguide_geometry` definition, with strip width, height and real indices. |
| `domain.cell_nm` | Simulation domain lengths ordered x, y, z in nm. Each length must be a whole multiple of grid spacing. The open-space structure requires a cubic domain. |
| `domain.boundary` | Open x/y/z with a plane wave selects open space. Periodic x/y and open z with a plane wave selects normal-periodic. Open x/y/z with a mode selects a strip waveguide. |
| `grid.cell_nm`, `grid.pml_nm` | Uniform Yee cell spacing and requested CPML depth in nm. Resolve gives the effective whole-cell depth, axes, physical grid size and time step. |
| `source` | Plane-wave structures use the +z TF/SF frame, linearly polarised along x. `wavelength_nm` is the sampled vacuum-wavelength interval and `n_freq` is the sample count. For mode excitation, `wavelength_nm` is the centre wavelength, `bandwidth_fraction` sets the source pulse bandwidth, and the source and monitor indices are z planes. |
| `outputs` | `cross_sections` in open space, `rta` in normal-periodic, and `modal_flux` in waveguide. The schema defines periodic fp32 `field_map` with a one-based `x_index` and a `wavelength_nm` snapped to a solver frequency sample. Preflight requires an Available catalog row for every requested output. |
| `execution` | Build precision, CUDA device count, step cap, shutoff and output directory. Device count uses the catalog's supported precision/device rows. CUDA visibility and related environment settings are recorded. Inherited `FDTD_*` settings raise a preflight error because they can change the physics or execution path. |
| `reference` | Optional `mie_sphere` for one centred, constant-permittivity sphere in vacuum. The tolerance values are fractions of the maximum of the corresponding reference efficiency over the sampled band. |

The open-space `--lmin-nm` and `--lmax-nm` flags select monitor wavelengths. Its Gaussian
pulse keeps the nominal wavelength parameters defined in
[`src/scene_openspace.cu`](../src/scene_openspace.cu#L10204). The normal-periodic scene sets its
Gaussian pulse and monitors from the frequency band. The waveguide scene samples the fixed
relative frequencies listed in [`src/scene_waveguide.cu`](../src/scene_waveguide.cu#L315).

A dispersive material must be a file referenced by the structure JSON. Add a `valid_nm`
array using the fit's documented lower and upper wavelength bounds. The interval must cover
the requested plane-wave sampling band. Constant structure permittivity is nondispersive.
Preflight checks the declared fit interval, model parameters, decaying pole sign and
centred-Q CFL bound. It does not measure loss across the band, pulse support at a monitor
frequency or mesh convergence. The existing files described under [materials](materials.md)
may need a separate copy with the explicit interval.

Open-space efficiencies divide the incident-flux-normalised cross sections by the area of
the enclosing reference sphere. Scattering is computed as extinction minus absorption.
Periodic spectra use co-polarised flux ratios at the reflection and transmission planes.
Periodic A is the balance residual 1 − R − T. The periodic field-map CSVs are native Yee
samples of single-frequency DFT magnitude, without a time-step factor or incident
normalisation. The metadata records component, plane, actual frequency and sampling.
The catalog marks default-periodic structure use Experimental, so the wrapper emits a warning.
It refuses the Experimental periodic field map and the Planned open-space field map.
The Available counts are 1, 2, 3 and 4 for open-space fp32 and 1, 2 and 4 for
normal-periodic fp32. Both scenes accept one device in fp64. The catalog marks their
fp64 multi-device combinations Experimental.

## Logs, states and exit codes

Run checks the resolved executable path first. A missing solver file gives `SOLVER_MISSING`
(exit 4) on stderr with the checked path and the build or `--solver PATH` instructions.
You can retry with the same outdir after fixing the binary path because this check runs
before creating `results/`. Validate and Resolve can run without a built solver.

After that check, Run creates a fresh `results/` directory under `execution.outdir`, relative to the
simulation JSON. The wrapper prints a JSON result on stdout and reports progress on stderr.
Preflight errors are JSON lines on stderr with `code`, `field`, `reason` and `allowed`.
The solver output is retained as `solver.log`. Inspect `--field errors` after a launch or run failure
with a manifest. Archive existing results or choose another outdir before starting another run.

| Exit | Meaning |
| --- | --- |
| 0 | Requested operation succeeded. A run may have `validation.state=not_run`. |
| 2 | Usage or input/preflight error. |
| 3 | Output or other I/O error at the wrapper boundary. |
| 4 | Missing solver file, launch failure, interruption, nonzero exit or a `FATAL:` solver diagnostic. |
| 5 | Solver completed and the requested automatic stop condition was unmet. |
| 6 | Reference comparison failed its tolerance. |
| 7 | Output, device count, stop or reference evidence is incomplete. |

`execution` records whether the process completed. `termination` records the reason, copying
the native `[SHUTOFF]` messages where present and distinguishing decay, cap and fixed-step
completion. A disabled rule is inapplicable and its `condition_met` is null.
`validation` records passed, failed, indeterminate or not run. When outcomes coincide,
the exit-code precedence is incomplete evidence, then unmet shutoff, then reference failure.
The field-square decay rule measures the sampled interior sum of E² relative to its peak.
A successful stop is separate from the Mie comparison and from mesh convergence.
If the solver records a different GPU count from the request, validation is indeterminate.
The open-space spectrum filename comes from the solver log and is recorded in the manifest.

Host checks run with `.github/ci/sim_run_checks.sh`.
