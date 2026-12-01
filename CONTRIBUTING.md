# Contributing to femtowave

femtowave is licensed under the Apache License, Version 2.0. See `LICENSE` and `NOTICE`.
Contributions use the same license.

## How to contribute

1. Create a branch from current `main` and keep it to one topic. Open a pull request and
   describe the change and how to verify it.
2. Sign off every commit with `git commit -s` to certify the Developer Certificate of
   Origin (DCO). Keep personal data, host names and machine-local paths out of repository files.
3. Record each acceptance gate in the pull request before running it. Include the case,
   metric, threshold and run procedure. Report the measured values, commands and run
   conditions. Keep the original thresholds and report failed or inconclusive checks as such.
4. Required CI checks must pass before merge. The maintainer also arranges GPU validation
   for changes to the solver, a scene, an example's measured results or a throughput claim.

Keep claims tied to measured results. Avoid comparisons with other solvers or products.

## Contributor License Agreement

By submitting a contribution, you:

- license your contribution under the Apache License, Version 2.0 (Apache-2.0);
- grant femtowave, the main developer and copyright holder of femtowave, a perpetual, worldwide, royalty-free right to
  relicense your contribution and to include it in other works, including commercial works;
- confirm that you have the right to make the contribution and to grant these rights, and that the contribution
  contains no third-party proprietary or unpublished material.

To accept this agreement, add the following line to your pull request description:

    I agree to the CLA in CONTRIBUTING.md
