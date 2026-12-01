# PBC device-owned step counter trial

## Frozen before GPU execution

Base: main `aedf842`. Preserve one broadband pulse and one time-domain
solve for the entire requested frequency band. The opt-in candidate moves
the step-counter increment into the existing incident-H kernel; the source,
Yee/ADE arithmetic, monitor phases and DFT accumulation order are unchanged.
Default execution keeps the host-written counter.

Numeric gates precede timing: production CUDA builds must pass; current-main
versus candidate opt-out and opt-in spectra, complex monitor files and all
field-map CSVs must match byte for byte. Test one and four V100s, direct
and captured multi-device execution, running and chunked DFT, and a partial
last DFT chunk (513 steps, K=32). Every run must exit zero, use the requested
path, have finite nonempty outputs, and report its final device counter as
exactly the executed step count on every GPU. A frozen-counter reverse hook
must be rejected. Unsupported auto-stop with this option must be refused.

Timing follows only after numeric success. Use the same allocated V100s
and fresh output directories, 500 frequencies and fixed 2,000 steps on
20 nm and 40 nm periodic grids. First run three interleaved same-binary
control pairs per configuration; the relative difference of the two minima
is the measured noise floor. Then run five alternating main/candidate pairs.
Primary time is whole-process wall time (minimum, per methodology); also
retain all observations, medians and setup/time-loop/output splits.
Promote a measured configuration only if the minimum improves by >=5%,
the improvement exceeds twice its same-binary noise floor, and the candidate
wins at least four of five pairs. Report regressions and inconclusive cases.
Do not generalize to other GPU counts, grids or long-run convergence.

No threshold is relaxed after execution. No default switch without evidence.
All measured results and a figure belong in any resulting PR; never merge it.

The timed triples also retain five candidate-opt-out observations. Before
performance execution, register an opt-out regression gate: its minimum
must not exceed main by more than max(3%, twice the same-binary noise floor).
An opt-in speed promotion also requires this gate. Numeric comparisons
include both candidate modes against current main in every timed workload.

P27b is **VOID** before solver execution: its inventory check incorrectly
used nvidia-smi's physical-GPU count as the allocated count. P27d corrects
only that check with cudaGetDeviceCount/cudaGetDeviceProperties, using the
same archived solver and unchanged numerical gates. P27a is the independent
four-device screen; P27c is the single-device benchmark, dependent on P27d.

## Measured results (2026-10-03/04)

Measured source: candidate `d66e94e`, baseline `aedf842`, CUDA 12.6,
GCC 9.4, Tesla V100, sm_70. Documentation and figures added afterwards do
not change the measured solver. The later main `e86f1be` has identical
`src/scene_pbc.cu`, but changes the build and other scenes: these measurements
are against `aedf842`, not a GPU integration test of `e86f1be`.

Completed Slurm jobs: single-device numerical screen P27d `10317779`,
four-device numerical screen P27a `10317774`, single-device benchmark P27c
`10317780`, and four-device benchmark P27e `10317781` (all exit 0).
Both numerical screens build the candidate and baseline production profiles.
Spectra, complex monitors and three field-map CSVs match byte for byte for
main, candidate opt-out and candidate opt-in in every tested screen case.
Both DFT backends pass; the four-device screen tests direct and captured
execution. Exact final counters, frozen-counter rejection and unsupported
auto-stop rejection pass. Timed spectra/monitors are also byte-identical.
This establishes equivalence in these cases, not convergence for arbitrary
materials, layouts, precision profiles or physical simulation durations.

### All timing configurations

The gain is `1 - min(opt-in)/min(main)`. Negative gain means slower.
All raw observations, setup/loop/output splits and frozen gate flags are in
[single.json](measurements/pbc_device_step/single.json) and
[four.json](measurements/pbc_device_step/four.json). These are unmodified
job outputs. The opt-out gate passed in all six configurations, but high
control noise makes several of those bounds weak; it does not establish
universal default-path performance equivalence.

| GPUs / path | Grid | Main min (s) | Opt-in min (s) | Reduction | Control noise | Wins | Speed gate |
|---|---|---:|---:|---:|---:|---:|---|
| 1 / graph | 40 nm | 4.43 | 3.82 | 13.77% | 0.22% | 3/5 | FAIL |
| 1 / graph | 20 nm | 11.27 | 11.27 | 0.00% | 0.08% | 2/5 | FAIL |
| 4 / direct | 40 nm | 4.46 | 2.93 | 34.30% | 49.56% | 2/5 | FAIL |
| 4 / direct | 20 nm | 6.12 | 7.07 | -15.52% | 29.83% | 2/5 | FAIL |
| 4 / graph | 40 nm | 3.14 | 2.86 | 8.92% | 85.05% | 4/5 | FAIL |
| 4 / graph | 20 nm | 8.59 | 7.31 | 14.90% | 0.23% | 5/5 | PASS |

![Every timing observation and minimum](measurements/pbc_device_step/all_configurations.png)

Only four-device graph execution at 20 nm passes the preregistered speed
gate. In that case, median whole-process time is 8.70 to 8.24 s (5.29%
less), and median core-loop time is 3.396 to 3.044 s (10.37% less).
Whole-process minima include setup/teardown variation; the 14.90% minimum
reduction must not be presented as a universal or sustained-loop gain.
These are same-path comparisons, not proof that graph execution beats
the fastest available direct configuration. No long-duration holdout has
been run, and no default is changed.

![Five paired runs for the passing configuration](measurements/pbc_device_step/qualified_configuration.png)

### Reproduction and use

Opt in with `FDTD_PBC_DEVICE_STEP=1`. Unset it for the unchanged host-counter
path; setting it to any other value is rejected. Auto-stop is unsupported.
Within an allocation exposing four V100s, the timed opt-in command is:

```sh
FDTD_PBC_DEVICE_STEP=1 FDTD_PBC_DEVICES=4 FDTD_PBC_MG_GRAPH=1 \
FDTD_PBC_DFT=chunked FDTD_PBC_DFT_K=32 FDTD_PBC_WALLTIME=1 \
/usr/bin/time -f '%e' -o wall_s.txt bin/femtowave --scene pbc \
  --dx-nm 20 --dy-nm 20 --dz-nm 20 --pml-thickness 24 \
  --src-from-pml 4 --src-to-mon 20 --mon-to-obj 56 \
  --nfreq 500 --nmax 2000 --auto-stop-enabled 0 \
  --field-monitor-enabled 0 --output-dir out
```

Use a fresh directory for every observation and the archived baseline or
candidate binary as appropriate. Follow the controls, five alternating
triples and frozen gates above rather than interpreting one invocation.
Reproduce the figures with:

```sh
python3 docs/measurements/pbc_device_step/plot.py
```

Numerical summaries are retained in
[single_numeric.txt](measurements/pbc_device_step/single_numeric.txt) and
[four_numeric.txt](measurements/pbc_device_step/four_numeric.txt).
The separate P28 multi-step graph prototype is not included in this change.
TODO(gpu): repeat integration checks if the measured solver/build changes;
extend the holdout to longer physical duration before broader claims.
