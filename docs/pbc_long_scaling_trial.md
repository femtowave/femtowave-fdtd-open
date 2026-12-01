# L32: long-duration single/four-GPU comparison

Registered 2026-10-05 before execution, following the user's objection to
the duration and separate allocations of the earlier P27 comparisons.
The previously quoted 1.37x whole-process ratio is withdrawn as a reliable
scaling conclusion. P27/P31 short-run observations remain recorded as
observations under their original protocols; they are not substituted for
this experiment. No thresholds of the earlier trials are changed.

## Controlled comparisons

Two jobs, 40 nm and 20 nm, each reserve four V100s on a single node. Build
candidate f86775e once per job, CUDA 12.6, GCC 9.4, sm_70, using the existing
production script and defaults. All variants use the same binary and node:

- `one`: one GPU, CPML specialization disabled.
- `split`: the same first GPU, CPML specialization enabled.
- `four`: all four allocated GPUs, specialization disabled, captured graph.

`one/four` measures GPU-count scaling. `split/four` compares the optimized
single-GPU implementation with the existing four-GPU implementation; it is
not labelled pure hardware scaling. `one/split` measures the new single-GPU
optimization. Retain device identities, topology, software and binary hash.
Do not change clocks, precision, source, frequencies or equations. Use one
broadband pulse, 500 frequencies, chunked K32, auto-stop disabled, identical
geometry and steps across all three variants within each grid.

## Correctness and duration

First compare all three variants at 1,025 steps with maps enabled: require
five finite, nonempty, byte-identical spectra/monitor/map files, exit zero,
matching executed steps and metadata-confirmed GPU count/precision/mode.
Abort before timing if this gate fails.

Run one discarded 4,096-step warmup per variant, then one separate
4,096-step calibration per variant, maps disabled. Derive a common step
count as `ceil(180 / min(calibration_loop_seconds/4096) / 1024) * 1024`.
Use that step count unchanged for all formal measurements. Calibration
does not contribute to speed claims. Reject an infeasible estimated job
duration before starting formal runs. Every formal kernel-loop duration
must be at least 120 seconds; otherwise the experiment has no speed verdict
and must be registered again with a longer duration.

## Balanced measurements and fixed acceptance

Six formal rounds, orders:

1. one, split, four
2. four, split, one
3. split, four, one
4. one, four, split
5. four, one, split
6. split, one, four

Keep all whole-process wall samples, solver setup/loop/output splits and
MCUPS. All formal spectra/monitor files must match byte for byte, including
across GPU counts and rounds. Primary results are median whole-process
times and paired ratios; report all six pairs and their full range. Report
loop-only scaling separately. Do not select minima as the headline result.

A repeatable speed claim requires all six paired wins, median paired time
reduction >=5%, coefficient of variation <=2% for both configurations, and
median paired reduction greater than twice the larger coefficient of
variation. Apply this to whole-process times; loop-only improvements do
not override a failed whole-process gate. Retain failures and all samples.
These six repetitions do not establish a universal performance guarantee.

No default promotion or merge follows automatically from the experiment.
