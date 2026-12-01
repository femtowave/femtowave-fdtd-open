# Acceptance protocol

The rules below are enforced on every change to this repository. They exist because most
of the mistakes made while building it were *checker* mistakes, not solver mistakes.

---

## 1. Accuracy gate before speed gate

A change may not be evaluated for speed until it has passed its numerical gate. A change
that is faster and different is not an improvement; it is two changes.

## 2. Mechanical refactoring must be bit-identical

Moving code, introducing a type, extracting a header: the outputs must match the previous
build **byte for byte**. If a step genuinely changes numbers, it is done on its own, with
its own argument, and the reference outputs are re-recorded deliberately.

This is stricter than a tolerance and much cheaper to check. It also converts a whole
class of transcription errors into a hard failure instead of a small drift.

## 3. Thresholds are registered before the measurement

Every gate's pass condition is written down — in the job script's header — before the
number is produced. A threshold is never relaxed after seeing the result. When a
criterion turns out to be inapplicable, the result is recorded as **"no valid verdict"**,
which is different from a pass and different from a failure.

## 4. A checker that has never failed is not evidence

Every gate must be shown to bite. Concretely: inject the defect the gate is supposed to
catch and confirm it is rejected. Several gates in this project's history passed for weeks
while protecting nothing.

Two failure modes, with different fixes:

* **the mechanism is not wired** — the branch was not compiled in, the flag never reached
  the code. Fix the mechanism.
* **the case never walks that path** — the pulse never reached that part of the domain.
  **Fix the case, not the mechanism.**

The first question when a reverse test fails to bite is which of the two it is.

## 5. Measure the noise floor before claiming a difference

A difference smaller than the measurement's own resolution is *not measurable*, which is
not the same as *not present*. The floor is obtained from a **degenerate comparison** —
the same binary against itself, interleaved — and by resampling to choose the number of
rounds, not by running a few times and eyeballing the spread.

> A noise floor obtained by "run it five times and look at the scatter" once hid a real
> 3% regression for months, because the distribution was bimodal and the summary statistic
> did not say so.

Timing interference is one-sided, so the **minimum** is the robust estimator, not the
median.

## 6. Comparisons happen inside one job, interleaved

Clock and thermal drift between runs reaches several percent. A/B comparisons are
interleaved within a single measurement session, and a control group — the same binary
against itself — runs first.

## 7. Fairness is checked by machine

A run only counts if it returned zero, completed every step, and wrote every output file.
A run that crashes during teardown after finishing the loop is hundreds of milliseconds
cheaper than one that does not, which is the same size as the effect being measured.

## 8. Count things; do not read diffs

Post-conditions are expressed as counts (of call sites, of launches, of symbols) and
asserted mechanically. Textual assertions strip comments first — the same
comment-contains-the-pattern mistake was made four times before that became a rule.

Expected counts are **derived from measured ones** wherever possible, rather than
hand-computed constants.

## 9. Do not name a mechanism you have not observed

An explanation that fits the data is not the same as an observed mechanism. When a reading
of the code and a measurement disagree, the first step is to check whether the change
actually reached the binary — print the coefficient, not the conclusion.

## 10. A monitor is conservative before it is accurate

Every surface or volume integral that turns fields into a number (flux box, scattered-field box, near-to-far-field
transform, absorbed power) must pass a conservation test on exact discrete fields before it is used: sample a
superposition of source-free discrete plane waves (or a radiating dipole) on the Yee lattice, evaluate the monitor's own
sums, and require the net flux to vanish to rounding, together with a deliberately wrong variant that the test must
catch (`tools/flux_edge_check.py`).

Why this is a rule: the open-space flux box once gave its twelve edge samples full weight while averaging H across the
face. The vacuum null passed (with no scattered field there is nothing to see), yet EXT and ABS moved with the box
position, a lossless sphere showed negative absorption, and the far field carried a "1/L" residual — all the same
bilinear edge term (limitations §20). Therefore:

* a vacuum null is not a monitor test: it is blind to incident x scattered and scattered x scattered errors;
* a quantity that depends on the box position or size, or a 1/L residual, points first at the discrete summation
  rule (end-point weights, where H is averaged, samples shared by two faces), then at the physics;
* a quantity that is exactly zero in the continuum (absorption of a lossless scatterer, QSCA2 − SCA) must be zero to
  rounding, not "within tolerance";
* any change of the grid (non-uniform spacing, domain decomposition) that touches a monitor re-runs the test.

---

## Applying it

Each change is generated by a script that:

1. asserts the md5 of its input,
2. asserts the exact number of occurrences of every anchor it is about to rewrite,
3. writes a new file rather than editing in place, and
4. aborts before writing if any expectation is unmet.

The original sources are never modified. The generators abort more often than they
succeed, which is the intended ratio.
