# Reference outputs

These are **recorded outputs of a named build**, not hand-written expectations. The
acceptance tools compare byte for byte against them.

| directory | scene | used by |
|---|---|---|
| `golden_pbc/` | periodic, CCPR dispersion (merge, job 408; monitors.dat re-labelled for the native frame, job 427: header Ex/Hy, H columns negated, see CHANGELOG) | `tools/verify_pbc.sh --ref tests/golden_pbc` |
| `golden_pbc_plrc/` | periodic, v1 PLRC dispersion (`--disp plrc`; monitors.dat re-labelled the same way, job 427) | `tools/run_acceptance.sh pbc-plrc` |
| `golden_openspace/` | open-space, full tier (four cases, ~20 min) | `tools/verify.sh --full --ref tests/golden_openspace` |
| `fast_openspace/` | open-space, fast tier (four cases, short) | `tools/verify.sh --ref tests/fast_openspace` |

`MD5SUMS.txt` in each directory records the checksums at the time they were recorded.

Identical is not the same as valid: before comparing checksums, `verify.sh` and `verify_pbc.sh` check both files with
`tools/datcheck.py` (at least one data row, a constant number of columns, every entry finite), and a reference file
missing from its directory is a failure, not a skipped case. `tools/run_acceptance.sh fast|full` refuses to run when
the reference directory is missing (verify.sh would otherwise record a new one and exit 0); record references by calling
`tools/verify.sh` directly. `.github/ci/verifier_negative.sh` feeds every comparison tool broken inputs and checks that
each one fails.

## Host-only tests

`host/dft_openspace_math.cpp` (run by `.github/ci/dft_checks.sh`, no GPU): the open-space DFT monitor arithmetic
re-typed from `src/scene_openspace.cu` (file:line references in the source): running vs chunked (DGEMM and an SGEMM
model) vs a direct long-double DFT, the partial last chunk, the drift of the phase recursion over 1e5 steps, and the
E/H half-step phase correction.

`unit/ade_dispersion_test.cc` (run by `.github/ci/ade_checks.sh`, no GPU): the per-cell centered-Q (Tustin) dispersion
update of both scenes re-typed from the kernels (open space fused / unfused, real and complex branch; PBC path A and
path B), driven by a harmonic curl input in fp64 and in fp32; the measured eps_d(w) = (dt/eps0) U / ((z-1) E) against
the Tustin map of the JSON eps(w) (round-off), open space against PBC, second order of eps_d - eps_c in dt, the loss
sign, and the volume monitor's eps'' (`src/dispersion_loss.hpp`). Four reverse builds (`-DFDTD_ADE_BUG=1..4`) must fail.

`unit/grid_axis_test.cc` (run by `.github/ci/grid_checks.sh`, no GPU): the per-axis spacing of `src/grid_axis.hpp`.
A uniform axis holds the old scalar bit for bit (spacings, positions, and the host expressions of `src/scene_pbc.cu`
that read it: den_hz / den_ez with a float or double kappa, the 1-D line coefficients, the time step); a graded axis
has sum of spacings = length, dual = mean of neighbouring primal, neighbour ratio <= the requested one, an exact fine
block; ratios above 1.2 and misplaced blocks are refused and the guards name what the grading overlaps. The reverse
build (`-DFDTD_GRID_AXIS_BUG_DUAL`) must fail. The same script runs `tools/graded_lattice.py selftest` and compares the
scene's own `z_axis.txt` (`FDTD_NU_AXIS_ONLY=1`, no CUDA call) with the tool's independent rebuild.

`unit/graded_open_test.cc` (run by `.github/ci/grid_checks.sh`, no GPU): the graded open-space axes of
`src/graded_open.hpp`: the layout (coarse | ramp | fine block centred on the sphere | ramp | coarse), exact mirror
positions, face widths, guards and refusals, and the material fill at the physical Yee positions (uniform tables give
exactly the old uniform voxels; a graded fill is mirror-symmetric per axis and its sphere volume converges). Reverse
builds (`-DGRADED_OPEN_TEST_BUG_FILL`, `-DFDTD_GRID_AXIS_BUG_DUAL`) must fail. The same script audits graded layouts
of the scene (`FDTD_GEOM_AUDIT`: symmetry with `tools/geom_audit.py`, node tables and material maps against
`tools/graded_open.py`) and checks the open-space refusals, for the default (inner) layout and the legacy one
(`FDTD_NU_OUTER=1`); `graded_open_test.cc` section 6 covers the inner planes and guards.

`unit/open_domain_test.cc` (run by `.github/ci/mg_checks.sh`, no GPU): the x-slab domain plan of the open-space scene
(`src/open_domain.hpp`; `FDTD_OPEN_DOMAINS`, `FDTD_OPEN_SPLIT`, `FDTD_OPEN_DEVICES`): one slab with no variable set,
equal splits that are contiguous, cover the grid and avoid every refused plane (nearest-admissible rule), the unequal
split `45,95` of the GPU jobs, every refusal with its message (CPML, TF/SF, flux-box and QSCA2 faces with their H pairs,
`FDTD_SYM_X`, bad plane lists), `x_slab_owner`. The script rebuilds the test against three weakened copies of the
header (CPML bound off by one, QSCA2 rule removed, search order reversed), each of which must fail. The periodic plan
(`mg_plan_domains` in `src/scene_pbc.cu`) is a static function of a CUDA source and is covered by the GPU jobs only.

`golden_openspace/` and `fast_openspace/` were re-recorded in one operation by job 443, when the flux-box edge weight
1/2 became the default (CHANGELOG, limitations §20). The previous files are reproduced bit for bit by
`FDTD_FLUX_EDGE_W=1`.

## When these must be re-recorded

Only when a change **deliberately** alters numbers — a different material model, a
different discretisation, a corrected physical definition. Such a change is made on its
own, with its own argument, and the re-recording is part of it.

A refactoring step that changes these files has a bug in it.

> ⚠ Recording new references is easy to get half-right. Once, one reference directory
> was re-recorded and a second one was not; the inconsistency stayed hidden for weeks.
> **Re-record every reference directory in the same operation.**

## Not compared

`probe_timeseries.csv` (open-space) contains global reductions whose summation order is
not fixed — the same binary produces different files on successive runs. It is a
diagnostic and is excluded from every comparison. See `docs/limitations.md` §5.

`build_info.txt` (open-space and PBC) is run metadata (build flags, backend, device, driver); it differs
between machines and is not compared either.
