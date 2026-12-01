# Manual contract runtime addendum: issue #194

Gate: Every required family has valid evidence; retain original FAIL/VOID results and distinguish interface checks from numerical accuracy.

Gate: Required contract families have direct runtime evidence that reaches the intended behavior rather than an earlier unrelated guard.

The runnable registration is `tests/manual_contract/issue194_runtime.json`.
It expands the previous pending ledger into individually named commands,
build profiles, expected first diagnostics, positive active-path markers,
forbidden fallbacks and live default state assertions. The registration is
fixed before execution. Original HUNT2 observations are immutable inputs to
the audit, including their FAIL and VOID results. Supplemental ids never
replace original ids. This is interface evidence, not an accuracy gate.

`tools/manual_contract_run.py` runs each hardware shard serially under the
job's shared GPU lock. It records command, environment overrides, binary
SHA256, exit status, full console, elapsed time and spectrum file hashes.
Timeouts, missing binaries and unavailable hardware are VOID. A refusal
needs the named first FATAL and nonzero exit; a signal termination fails.
A successful control needs zero exit, the registered marker and no forbidden
fallback. The offline verifier retains every legacy result and observation.
A reviewer gives the acceptance verdict.

Run the published plans with `tools/manual_contract_run.py` under the shared device lock. The original results ledger supplies the legacy observations. Combine observations from all required shards before judging family coverage. A partial audit leaves omitted obligations VOID. Run the host checks before generating build artifacts.

The `FDTD_MANUAL_CONTRACT_TRACE` test build prints live configuration values
after parsing and derivation. These are reads of the actual state used by the
solver, not a second table of defaults. Ordinary builds compile the trace
calls out. Default pairs omit or explicitly supply the audited value under
a clean environment, check live state and require byte-identical nonempty
spectrum files. State conversion permits relative roundoff of `1e-14` and
no absolute slack; this is not a physical accuracy tolerance. Trace output
proves runtime configuration selection. Short runs do not test whether an
automatic stop or checkpoint eventually fires.

The supplemental registration `tests/manual_contract/issue194_active_defaults.json`
also reaches those events: omitted and explicit defaults run through the
automatic-stop checks with the derived minimum and default check interval.
The other pair runs through the default checkpoint interval plus one step.
The verifier requires the intermediate and final substrate files with their
registered step headers, a nonempty field map, and exact paired file hashes.
File facts record byte count, SHA256 and first header line; full files remain
in the run directory. Original short cases are retained unchanged.

The complete default-audit mapping is:

| Source-audit entries | Runtime obligations |
|---|---|
| PBC `MATCH --...` entries | `default-<option>-omit/explicit`: live state, successful solver completion, paired spectra |
| Open-space config defaults | `open-default-nmax`, `grid-n`, `nfreq`, `radius-nm`, `dx-nm`: both omitted and explicit |
| Open-space shutoff, Courant, PML and wavelength rule | `open-default-shutoff`, `courant`, `pml`, `lmin-nm`, `lmax-nm` pairs |
| PBC shutoff level and Courant factor | `pbc-shutoff` pair and live dimensionless CFL factor in every PBC default pair |
| PBC derived maximum and minimum step counts | `derived-cap` pair checks the registered formulas; `active-auto` pair reaches the corresponding check schedule |
| Substrate checkpoint, map and sampling defaults | `active-checkpoint` pair also requires the real checkpoint, final flux and map files |

The public contract covers supported defaults, refused combinations and the plain build's diagnostic for unavailable acceleration. The original H215/H217/H218/H219 results remain on record.

Material fixtures use every material they count. They cover maximum and
over-limit distinct permittivities, shared equal permittivities, two
dispersive materials, every supported shape and an unsupported shape.
The multi-device shard requires actual visibility of two GPUs before running
a supported control and incompatible combinations. A single-device run
cannot establish that shard's coverage.

The maintainer ruling of 2026-11-26 updates `I194-MG-open-slab-count` to
match the current first FATAL, `FDTD_OPEN_DEVICES=2 needs FDTD_OPEN_DOMAINS=2`.
`I194-MG-open-ntff` sets `FDTD_QSCA2=13` in cells so the outer box is active
beyond the default 12-cell CPML and reaches the GPU projection guard. The
original failures remain in the run record. Issue #342 tracks the silent
ignore when the outer box is inactive.

The refusal ledger links each original HUNT2 refusal to its result. Each assertion identifies the first guard the test reaches.

Maintainer ruling 3 of 2026-11-26 retains the `I194-reason-H181` FAIL and its
original assertion. Since #282, the default layout supports `--structure`
with `--dz-fine-nm`. The separate `pbc-structure-z-grading` family checks
successful completion with the resolved graded-axis summary in the default
layout and the specific first FATAL for the same inputs with `--layout
substrate`.

No default, material law, time integration, boundary condition, unit,
reference result or numerical acceptance threshold changes. No conservation,
spectral accuracy, convergence or performance verdict follows from this suite.
