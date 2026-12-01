# Measuring a speed change (template)

**Status: template; the long-run numbers below are `TODO(gpu)`.** This page is the procedure for any claim that a
change makes femtowave faster (or not slower). It uses the existing speed gate of `tools/verify_pbc.sh` and adds one
pre-registered requirement: **every timed run must last at least 10 times as long as the default case does today.**

## The requirement, fixed before any run

| item | value | where it comes from |
|---|---|---|
| default case today | minimum wall time **7614 ms** per run | `tools/verify_pbc.sh`, comment on the estimator (same binary, 10 runs) |
| required run length | **≥ 76 140 ms** (10 × 7614 ms), minimum over the baseline runs | this page |
| rounds | 9, interleaved candidate / baseline | `verify_pbc.sh` default, chosen by resampling |
| estimator | minimum wall time of each side | `verify_pbc.sh` |
| speed threshold | candidate at most 3.5 % slower than the baseline | `verify_pbc.sh` |
| run too short | **no valid verdict** (exit 6), which is not a pass | `verify_pbc.sh --min-run-ms 76140` |

The 7614 ms figure is the one recorded in the tool's header; the build and date it was measured on are not recorded
there. If the maintainers re-measure the default case, the requirement is 10 × that new minimum, written down here
**before** the comparison is run. The threshold is never lowered after a result is seen (`docs/methodology.md` §3).

Why longer runs: the fixed start-up cost (build of the grid, tables, first launches, output) is the same for a short
run and a long one, so it hides part of a per-step change. A harness whose wall clock was dominated by about 12 s of
start-up showed 2.3–4.0 % round-to-round scatter (`docs/technical_notes.md`, *speed ruler*). That a 10× longer run
also lowers the noise floor is **an inference, not a measurement**; step 3 below measures it.

## Procedure

Run on a GPU, inside one job, with nothing else on the card (`verify_pbc.sh` gives no speed verdict when it sees
another measurement harness running).

**1. Choose the run length.** The run length of the periodic case is `--nmax` (time steps). The default case uses
500. Pick `N` so that one baseline run takes at least 76 140 ms:

```sh
CASE="--dx-nm 20 --dy-nm 20 --dz-nm 20 --pml-thickness 24 --src-from-pml 4 --src-to-mon 20 --mon-to-obj 56 --nfreq 500 --nmax N"
```

`N = 5000` (10 × 500 steps) is a starting guess only: part of the 7614 ms is start-up, so 10 × the steps gives
less than 10 × the time. `TODO(gpu)`: the `N` that reaches 76 140 ms on the RTX 3060, and its measured minimum.

**2. Record a reference for that case from the baseline** (into a work directory, never into `tests/golden_*`):

```sh
tools/verify_pbc.sh src/BASELINE.cu --case "$CASE" --ref ref_long --record
```

**3. Degenerate control: the baseline against itself.** This is the noise floor at this run length.

```sh
tools/verify_pbc.sh src/BASELINE.cu --baseline src/BASELINE.cu --case "$CASE" --ref ref_long --min-run-ms 76140 --label degenerate
```

`TODO(gpu)`: the difference this reports. A later candidate difference smaller than it is "not measurable", whatever
its sign.

**4. The comparison.**

```sh
tools/verify_pbc.sh src/CANDIDATE.cu --baseline src/BASELINE.cu --case "$CASE" --ref ref_long --min-run-ms 76140
```

Exit 0: the outputs are bit-identical and the candidate is not more than 3.5 % slower. Exit 6 with "runs too short":
increase `N`, go back to step 2, and record why. Every other exit code is a failure and is reported as one.

## How long it takes

At least 9 rounds × 2 builds × 76 s ≈ **23 minutes** for step 4 alone, plus one run for the numerics gate and the
two builds. Step 3 costs the same again, and step 2 one run. Expect about 50 minutes per comparison, computed from the
76 s minimum; the real figure is `TODO(gpu)`.

## What goes in the PR

- the case (`$CASE` with the chosen `N`), the card, the power limit and the CUDA version;
- the minimum wall time of each side, the degenerate-control difference, and the candidate difference;
- the full last line of each `verify_pbc.sh` run;
- a speed-up as a ratio of minimum wall times, from step 4 only, and only if it is larger than the step 3 difference.
