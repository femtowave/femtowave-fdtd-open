# How femtowave checks accuracy and speed

The rules below apply to every change to this repository. They focus on the checks
themselves, because a check that cannot fail gives no evidence.

---

## 1. Check accuracy before measuring speed

A change may not be evaluated for speed until it has passed its numerical checks. A change
that is faster and different is not an improvement; it is two changes.

## 2. Mechanical refactoring must be bit-identical

Moving code, introducing a type, extracting a header: the outputs must match the previous
build **byte for byte**. If a step genuinely changes numbers, it is done on its own, with
its own argument, and the reference outputs are re-recorded deliberately.

This is stricter than a tolerance and much cheaper to check. It also converts a whole
class of transcription errors into a hard failure instead of a small drift.

## 3. Set thresholds before measuring

Each comparison specifies its reference, metric and acceptance limit before measuring. A threshold is never relaxed after seeing the result. When a
criterion turns out to be inapplicable, the result is recorded as **"no valid verdict"**,
which is different from a pass and different from a failure.

## 4. A checker that has never failed is not evidence

Test each check with a deliberately introduced defect and confirm that it detects the defect. A check can return success without exercising the behavior it is meant to verify.

Two failure modes, with different fixes:

* **the mechanism is not wired** — the branch was not compiled in, the flag never reached
  the code. Fix the mechanism.
* **the case never walks that path** — the pulse never reached that part of the domain.
  **Fix the case, not the mechanism.**

The first question when a reverse test misses the defect is which of the two it is.

## 5. Measure the noise floor before claiming a difference

A difference smaller than the measurement's own resolution is *not measurable*, which is
not the same as *not present*. The floor is obtained from a **degenerate comparison** —
the same binary against itself, interleaved — and by resampling to choose the number of
rounds, not by running a few times and eyeballing the spread.

Timing interference is one-sided, so the **minimum** is the robust estimator, not the
median.

## 6. Interleave comparisons within one timing session

Clock and thermal drift between runs reaches several percent. A/B comparisons are
interleaved within a single measurement session, and a control group — the same binary
against itself — runs first.

## 7. Fairness is checked by machine

A run only counts if it returned zero, completed every step, and wrote every output file.
A run that crashes during teardown after finishing the loop is hundreds of milliseconds
cheaper than one that does not, which is the same size as the effect being measured.

## 8. Count things; do not read diffs

Post-conditions are expressed as counts (of call sites, of launches, of symbols) and
asserted mechanically. Textual assertions strip comments first, so a pattern inside a comment cannot satisfy them.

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
