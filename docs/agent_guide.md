# Agent guide to Example 1

Follow the mid-infrared sphere (case d) from the versioned inputs to a replayable result. Start at the repository root with a shell and the interpreter checked in [Installation](install.md). Use `python3` from that environment. The host steps use NumPy. Execution also needs the fp32 solver build and one supported GPU.

## Discover

Read [capabilities.json](capabilities.json) before preparing an input. Check `schema_version`, `audited_main_sha` and the `statuses` definitions. Select the entry in `scenes` with `id: openspace`. For each row in `capabilities`, read `id`, `status`, `detail`, `refs` and `evidence`. The detail defines the scope and the references and evidence identify how it was checked. Preflight reports the catalog's audited commit and SHA-256. The execution record separately identifies the actual solver revision.

| Capability ID | Status | Scope for this example |
| --- | --- | --- |
| `geometry.structure` | Available | Centred sphere from a structure file. |
| `materials.base` | Available | Constant relative permittivity 5.0625 in vacuum. |
| `limits.structure` | Unsupported | Structure combinations such as rotated frames, symmetry and subpixel options are excluded. Read the row for the full limits. |
| `source.normal` | Available | +z plane wave, x-polarised electric field, total-field/scattered-field source and CPML on all six faces. |
| `outputs.spectra` | Available | Flux-box efficiencies requested through `outputs.cross_sections` in the input. |
| `execution.one` | Available | This case requests one GPU and fp32. |
| `stop` | Available | Track the interior electric-field squared norm for automatic shutoff. |

Use the [v1 input schema](../python/femtowave/schema/sim_v1.json) for field names and types, the [input contract](sim_input.md) for units and scene constraints, and the [limitations](limitations.md) for supported combinations. The [examples index](examples_index.md) lists other presets.

## Prepare

Copy the registered [sim.json](../examples/registered/01_mie_sphere/sim.json) and [sim_sphere.json](../examples/registered/01_mie_sphere/sim_sphere.json) together. The former points to the latter by a relative path. Make an unchanged baseline and edit only `objects[0].radius` in the second structure file, from 1300 to 1364 nm. This increases the radius by one 64 nm cell. The structure's material key is a label for the declared constant permittivity.

~~~sh
export PYTHONPATH="$PWD/python"
R=examples/registered/01_mie_sphere
W=$(mktemp -d ./ex01-agent.XXXXXX)
mkdir "$W/base" "$W/edit"
for case_dir in "$W/base" "$W/edit"; do
    cp "$R/sim.json" "$R/sim_sphere.json" "$case_dir/"
done
python3 - "$W/edit/sim_sphere.json" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
raw = path.read_bytes()
old, new = b'"radius": 1300', b'"radius": 1364'
if json.loads(raw)["objects"][0]["radius"] != 1300 or raw.count(old) != 1:
    raise SystemExit("Expected the registered 1300 nm structure.")
path.write_bytes(raw.replace(old, new, 1))
PY
BASE="$W/base/sim.json"
EDIT="$W/edit/sim.json"
~~~

## Validate

~~~sh
python3 -m femtowave.run "$BASE" validate
python3 -m femtowave.run "$EDIT" validate
~~~

Expect exit 0 and `status: "valid"` for both. The warning about the nominal 300–900 nm pulse is expected. The monitor samples 4400–8000 nm, and the [case-d conditioning evidence](../examples/registered/01_mie_sphere/conditioning/case_d/README.md) describes the incident spectrum at those wavelengths. For rejected inputs, exit 2 is accompanied by diagnostic fields `code`, `field`, `reason` and `allowed` on stderr. Validation checks the input contract. Check field decay during execution and assess mesh convergence with separate refinement runs.

## Resolve

~~~sh
python3 -m femtowave.run "$BASE" resolve
python3 -m femtowave.run "$EDIT" resolve
~~~

Expect exit 0 and `status: "resolved"`. Open the `path` printed in each response. The preflight file `sim_out/resolved.json` contains the effective mesh, CPML, time step, stop and output settings, the catalog identity and the solver argument array `argv`. Both copies use 156 cells per axis at 64 nm spacing and 25 CPML cells per face. Apart from case-specific paths, the registered edit changes these values.

| Resolved field or flag | Baseline | Radius edit |
| --- | ---: | ---: |
| `solver_settings.reference_radius_nm` (nm) | 1300 | 1364 |
| `reference.radius_nm` (nm) | 1300 | 1364 |
| `solver_settings.ntff_margin_cells` (cells) | 27.6875 | 26.6875 |
| Value following `--radius-nm` in `argv` (nm) | 1300.0 | 1364.0 |

The margin is the clearance from the sphere surface to the nearest face of the flux box, in grid cells. Execution saves its own copy of the resolved configuration in `sim_out/results/resolved.json` and records outcomes and file hashes in `sim_out/results/manifest.json`.

## Execute

Build at the source revision you will record. These commands run from the repository root and require the build and GPU prerequisites in [Installation](install.md).

~~~sh
tools/build_v1.sh
REV=$(git rev-parse HEAD)
python3 -m femtowave.run "$BASE" run --solver-revision "$REV"
python3 -m femtowave.run "$EDIT" run --solver-revision "$REV"
~~~

Proceed after a successful build and check each run's exit status. Each input uses a fresh results directory beside its copy. To repeat a run, prepare another fresh copy or archive the existing results first. The wrapper reports the run ID and manifest path and keeps solver output in `solver.log`. Use the [retained case d spectrum](../examples/registered/01_mie_sphere/conditioning/case_d/case_d_spectra.dat) to compare an unchanged run byte for byte. For a changed radius, use the Mie reference for that radius. Automatic shutoff and sampled Mie agreement each have a separate criterion. Mesh convergence requires a refinement study.

## Inspect

For a local baseline run, start with the assignment below. For the edit, use its corresponding directory. For an archive, set `RESULTS` to the extracted directory containing `manifest.json`. Inspect reads that manifest without needing the original input tree.

~~~sh
RESULTS="$W/base/sim_out/results"
python3 -m femtowave.run "$RESULTS/manifest.json" inspect \
    --field run_id --field gpu --field steps --field wall_time_s \
    --field execution --field termination --field validation \
    --field metrics --field artefacts
~~~

- `run_id` identifies the result. `gpu` includes `count_requested`, `count_recorded` and `model_record`. `steps` is the recorded number of steps. `wall_time_s` covers the solver launch and wait with prelaunch file checks. Full wrapper timing also includes preflight and result collection.
- Read `execution.state` and the solver and wrapper exit codes for completion. Read `termination.state` and `termination.condition_met` for the stop outcome. Read `validation.state` for the reference verdict. Case d expects `completed`, `auto_shutoff` with `true`, and `passed`.
- Find metrics by `name` and read `value` with `unit`. The `mie_ext_max_abs_error_pct` and `mie_sca_max_abs_error_pct` values are percentages. Each is the maximum absolute sampled discrepancy divided by the maximum of its corresponding analytic efficiency, expressed as a percent. `artefacts` describes the recorded outputs and their hashes where available. The native EXT, ABS and SCA are dimensionless efficiencies. The derived CSV stores areas in nm², and both files use wavelength in nm. SCA is computed as EXT − ABS.

Before any run, inspecting the simulation input itself looks for its results manifest and returns exit 2 if it is missing. See the [contract exit codes](sim_input.md#logs-states-and-exit-codes) when a run fails or evidence is incomplete.

## Reproduce

From the repository root at the matching comparator revision, use the retained results directory for numeric replay. The recorded `validation.argv` gives the comparator, spectrum basename and reference arguments. The command below verifies the saved input pair, resolved configuration and spectrum hashes, then relocates the interpreter and comparator script while preserving the comparison arguments. Use archives from trusted runs.

~~~sh
python3 - "$RESULTS" <<'PY'
import hashlib
import json
import subprocess
import sys
from pathlib import Path

results = Path(sys.argv[1]).resolve()
manifest = json.loads((results / "manifest.json").read_bytes())
argv = manifest["validation"]["argv"]
spectrum = next(item for item in manifest["artefacts"] if item["path"] == argv[3])
for item in (manifest["input"], manifest["structure"], manifest["resolved"], spectrum):
    path = results / item["path"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
        raise SystemExit(f"SHA-256 mismatch for {item['path']}")

comparator = Path("tools/mie.py").resolve()
raise SystemExit(subprocess.run(
    [sys.executable, str(comparator), *argv[2:]], cwd=results
).returncode)
PY
~~~

For a passing archive, require exit 0 and match the printed EXT and SCA percentages to the two named manifest metrics at the printed precision.

For solver replay, restore the archived bytes in a fresh directory. The archive calls the structure `inputs/structure.json`, while `structure.path` in `sim.json` expects `sim_sphere.json` beside it.

~~~sh
REPLAY=$(mktemp -d ./ex01-replay.XXXXXX)
cp "$RESULTS/inputs/sim.json" "$REPLAY/sim.json"
cp "$RESULTS/inputs/structure.json" "$REPLAY/sim_sphere.json"
python3 -m femtowave.run "$REPLAY/sim.json" resolve
~~~

Before executing, select the matching binary as `SOLVER` and set `REV` to the manifest's `solver.revision`. Check the binary's SHA-256 against `solver.binary_sha256` and use the recorded `solver.build_record`, `effective_environment`, precision and GPU settings. The restored input keeps the original run settings and writes to the fresh replay directory.

~~~sh
python3 -m femtowave.run "$REPLAY/sim.json" run --solver "$SOLVER" --solver-revision "$REV"
~~~
