# Single-V100 PBC bottleneck study (P30)

Registered 2026-10-05. Focus on one GPU after the P28/P29 multi-step graph
experiments failed their speed gates. Preserve bit identity, one broadband
pulse, every timestep and frequency, and the current floating-point profile.

Baseline: current main e86f1be, CUDA 12.6, GCC 9.4, sm_70 production build.
The same executable is used for all runtime-configuration comparisons.
No new solver change, altered precision or changed physics in this screen.

## Profiling (diagnostic, never a speed gate)

P30a builds the baseline and runs 40/20 nm, 500 frequencies, 513 steps,
chunked K32, fixed-length CUDA Graph, maps disabled. Collect Nsight Systems
CUDA graph-node kernel, memory-copy and CUDA API summaries. Compare profiled
spectra/monitors to an uninstrumented identical run byte for byte. Collect
two selected update-kernel Nsight Compute samples when hardware counters
are available; permission/tool failures are retained and are not bypassed.
Instrumented wall times must not be used as speed evidence.

## Runtime configuration screen

P30b/P30c independently test 40/20 nm on one V100. Grid geometry, material,
500 frequencies, precision and DFT arithmetic stay fixed. Existing runtime
controls change only the fused-kernel block sizes and remapped thread order.

| Configuration | z walk block JB | H threads/block | E threads/block |
|---|---:|---:|---:|
| base | 64 | 256 | 128 |
| jb16 | 16 | 256 | 128 |
| jb32 | 32 | 256 | 128 |
| jb128 | 128 | 256 | 128 |
| h128 | 64 | 128 | 128 |
| h512 | 64 | 512 | 128 |
| e64 | 64 | 256 | 64 |
| e256 | 64 | 256 | 256 |
| combo | 32 | 128 | 256 |

Before timing, run all nine configurations with both running and chunked
K32 DFT at 513 steps, all field maps enabled. Require byte-identical spectra,
complex monitors and three field maps, finite nonempty output, exit 0,
exact executed steps and metadata-confirmed precision, DFT and block sizes.
Any failed numerical gate stops that job before timing.

After numerical success, run three interleaved identical-base control pairs
and five alternating rounds of all nine configurations, chunked K32,
2,000 steps and maps disabled equally for all variants. Timed spectra and
monitors must still match byte for byte. Retain every whole-process wall
time, setup/loop/output split and MCUPS. Primary gate: >=5% lower minimum
whole-process time than base, >2x the relative difference of control minima,
and >=4/5 paired wins. No thresholds change after observing results.

A result qualifies only for its measured configuration. Do not change a
global default on one grid alone. Select a promising candidate for a fresh
longer-duration/precision/material holdout before proposing promotion.
If no configuration passes, use the profiler evidence to choose a specific
kernel change; do not keep expanding launch sweeps without a bottleneck.

## P30b/c invalid launch configuration (retained failure)

P30b 10407926 and P30c 10407927 failed before timing at H=512. The production
source has launch bounds H<=256 and E<=128; H512, E256 and the original
combo therefore cannot launch in this binary. This was a test-design error,
not a numerical tolerance failure. Neither job has a valid speed verdict.

P30d/e are separate replacement trials with the same source, numerical
checks and speed thresholds. Their seven configurations are base, jb16,
jb32, jb128, h128, e64, and combo64=(JB32,H128,E64). The invalid cases stay
in the original record and are not relabelled as passing. All seven must
pass both numerical backends before either new job starts timing.

P30a 10407902 completed; both Nsight Systems profiles produced byte-identical
spectra and monitors. In its 20 nm profile, E and H updates account for
54.0% and 45.3% of summed GPU kernel time; at 40 nm, 53.0% and 44.7%.
These are instrumented kernel shares, not uninstrumented wall fractions.
Nsight Compute returned ERR_NVGPUCTRPERM (counter access unavailable).
No memory-bandwidth or occupancy measurement is claimed from that failed
counter collection, and no permission settings were changed.

## P30d/e results

Jobs 10408007 (40 nm) and 10408008 (20 nm) passed the complete numerical
screen and timing validity checks. None of the six alternatives passed
the frozen speed gate. Best minimum whole-process reductions were 3.019%
for JB16 at 40 nm and 0.658% for H128 at 20 nm. Defaults are unchanged.

## P31: specialize the non-CPML interior

Registered before GPU execution, 2026-10-05. Hypothesis: the E/H interior
can benefit from removing CPML branches, addresses and auxiliary state
from its compiled kernel. This is not a measured bandwidth diagnosis.
The opt-in FDTD_PBC_SPLIT_CPML=1 divides each half step into low CPML,
interior and high CPML slabs. H low CPML ends at P-1, E at P; both high
slabs start at Nz-P+2. Every plane is updated once, on the same stream,
and the floating-point expressions, source, material and monitor updates
are retained. One GPU and one domain only; unsupported FASTDIV-only
mapping is refused. Default remains disabled.

Build current main e86f1be and the candidate independently using the same
production script, compiler and architecture. Compare main, candidate
disabled and candidate enabled at 40/20 nm, running/chunked K32 DFT,
500 frequencies, 513 steps, maps enabled. Require all five nonempty finite
spectra/monitor/map files byte-identical, exit 0, exact step counts, and
metadata-confirmed mode and precision. Any numerical failure blocks timing.
Then three identical-main control pairs and five alternating main/off/on
rounds at 2,000 steps with maps disabled. All timed spectra and monitors
must remain byte-identical. Keep the P30 speed gate unchanged: >=5%
minimum whole-process reduction, >2x control noise, >=4/5 paired wins.
Retain all samples and time splits. A passing screen requires a separate
long-run, PLRC, multipole and fp64 holdout before promotion; no global
default change is authorized by a single passing case.

P31 holdout matrix (frozen before submission, same candidate f86775e):

| Case | Grid | Precision/material | Screen steps | Timed steps |
|---|---|---|---:|---:|
| P31c | 20 nm | fp32 CCPR | 4,097 | 8,000 |
| P31d | 30 nm | fp32 PLRC | 1,025 | 4,000 |
| P31e | 30 nm | fp32 forced multipole CCPR | 1,025 | 4,000 |
| P31f | 40 nm | fp64 CCPR | 1,025 | 4,000 |

Each has 500 frequencies, both running/chunked K32 numerical screens with
maps, and chunked K32 timing without maps. Each uses independent fresh main
and candidate builds, main/off/on comparisons, three main control pairs,
five alternating rounds and the unchanged P31 exactness and speed gates.
The fp64 profile retains its original production mapping and arithmetic.
The initial plan incorrectly called that mapping legacy: source inspection
and all 27 P31f build-info records confirm REMAP with JB64. No mapping or
acceptance threshold was changed; the description is corrected here.

## P31 initial results

P31a (10408271) and P31b (10408272) completed on separate single V100s.
Both numerical screens and every timed spectra/monitor comparison passed
byte for byte against main. Candidate off was also exact. All five
candidate-on timings beat the corresponding main timing in both cases.

| Grid | Main minimum wall | Split minimum wall | Reduction | Median reduction | Main/split median MCUPS |
|---|---:|---:|---:|---:|---:|
| 40 nm | 2.61 s | 2.46 s | 5.747% | 6.107% | 7,396.9 / 7,942.0 |
| 20 nm | 11.29 s | 10.49 s | 7.086% | 6.997% | 7,733.6 / 8,366.9 |

Whole-process wall time is the primary gate. MCUPS is the solver's whole
loop metric, excluding setup/output. Identical-main control minima differed
by 0.000% and 0.089%, respectively, at the timer's 0.01 s resolution.
These are scoped initial results; holdouts were still running when this
section was recorded. They do not establish a universal speedup.

Static CUDA resource inspection of the candidate's sm_70 production object
reported full/interior registers per thread: H 56/46, single-pole E 64/48,
multipole E 80/72, with zero local memory for all six kernels. This confirms
smaller compiled resource requirements, not achieved hardware occupancy.

To select the experimental path on a supported single-GPU, single-domain
PBC run, set `FDTD_PBC_SPLIT_CPML=1`. Leave it unset or set it to `0` for
the original full-domain launch. No precision, source or DFT change is
required. Do not combine it with FASTDIV without REMAP.

## P31g compatibility checks

Registered before execution: on one V100, compare main versus candidate-off
with two domains; compare main/off/on on the direct stepping path selected
by auto-stop enabled. Use 40 nm, running DFT, 51 frequencies, maximum 513
steps and field maps. Require five byte-identical, finite output files,
matching actual step counts and successful exit. Enabling specialization
with two domains must fail with the documented single-domain error.
Reuse the independently built P31a binaries only after their recorded MD5
checks succeed. These are correctness checks, not additional speed evidence.

## P31 material/precision holdouts: retained speed failures

All three completed holdouts below passed both numerical screens and every
timed spectra/monitor byte comparison against main. None passed its frozen
whole-process speed gate. Full samples, including slow runs, are retained
in [the evidence JSON](data/pbc_single_gpu_p31.json).

| Trial/job | Minimum reduction | Median reduction | Paired wins | Control noise | Speed gate |
|---|---:|---:|---:|---:|---|
| PLRC / 10408363 | 5.982% | -4.842% | 2/5 | 0.000% | FAIL |
| Multipole / 10408364 | 4.578% | 20.742% | 3/5 | 0.000% | FAIL |
| fp64 / 10408365 | 3.081% | 3.218% | 3/5 | 10.021% | FAIL |

The PLRC minimum cleared 5%, but repeatability did not. The other cases
also missed the minimum reduction threshold. Loop MCUPS improvements do
not override a failed whole-process gate. The records contain variable
setup/process overhead; its cause has not been established. No sample is
excluded and no threshold is loosened. The mode remains opt-in.

## C31: RTX 3060 portability check

Registered before execution after the user raised architecture portability.
Run on one RTX 3060 using the production sm_86 defaults (HOIST_H only),
independent fresh builds of main e86f1be and candidate f86775e. Reuse the
P31a/b geometry, steps, frequency count, main/off/on exactness screen,
three control pairs, five alternating rounds and unchanged speed gates
at 40/20 nm, sequentially on this GPU. Refuse to start if another solver
or CUDA build is active. Inspect candidate-off for regressions as well.
V100 results do not count as RTX validation; no architecture-independent
speed claim or default change is made.

## P31 long-run and compatibility outcomes

P31c 10408362 passed the 4,097-step running/chunked numerical screens and
every 8,000-step timed spectra/monitor comparison. All five main wall times
were 42.82 s; split times were 39.63, 39.63, 39.63, 39.63 and 39.64 s.
Minimum and median reductions were both 7.450%, with 5/5 paired wins and
0.023% control noise: the frozen speed gate passed. Median whole-loop
MCUPS was 7,734.2 for main and 8,367.9 for split.

P31g 10408526 passed: direct stepping main/off/on and disabled two-domain
main/off each produced five byte-identical files at 513 actual steps.
The enabled two-domain case exited nonzero with the expected restriction.

The six performance trials therefore give three scoped passes (40/20 nm
standard CCPR and the 20 nm long holdout) and three retained speed failures
(PLRC, forced multipole, fp64). All tested numerical comparisons passed.
RTX performance portability requires its own validation.

## C31 short RTX screen completed; no speed promotion

C31 completed with exit zero. Both grids passed the exact-output screens
and formal output checks. Neither enabled-mode short timing case passed
the original gate: 40 nm minimum reduction 3.272%, 4/5 wins; 20 nm 1.678%,
3/5 wins. The disabled candidate at 20 nm also had a 4.898% worse minimum
than main, with 0/5 wins. This is a regression signal requiring investigation,
not evidence that the default is performance-neutral on RTX.

Following the user's duration objection, these are retained short-screen
observations, not reliable long-run speed conclusions. Long-duration RTX
regression/benefit validation remains required before recommending this
change for RTX. The feature stays opt-in and the PR remains draft.
