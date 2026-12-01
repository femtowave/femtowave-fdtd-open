# I193V1 retained measurements

Measured on an RTX 3060; baseline main-latest 606cb50; implementation b3375be.
The preregistered method and budgets are in
[incident conditioning](../../../../../docs/incident_conditioning.md).
No pulse, source default or existing Mie tolerance changed.

- Band: 401 wavelengths, 4400--8000 nm; actual steps: 37888.
- Source DFT magnitude range: 0.133541301788 to 0.254352575112 (unweighted source sums).
- Maximum cancellation condition number: 75.5414521841.
- Maximum eps(real_t)*kappa: 9.0052428465e-06.
- Maximum absolute narrowing-error bound / ideal DFT magnitude: 1.47501014155e-06.
- Maximum measured narrowing relative complex error: 6.53909841432e-08.
- Maximum GPU versus actual-table reference relative complex error: 8.81515932756e-15.
- Maximum GPU squared-magnitude relative error: 1.41788707511e-14.
- Reference long-double epsilon: 1.08420217249e-19.

All registered relative budgets are 0.001. See the per-frequency table for
values at every wavelength. `incident_source.dat` retains source parameters,
actual complex snc, its power and phase-step coefficients. The complete actual
pulse history and pre-narrowing double samples are gzip-compressed without
changing their bytes. To reproduce the analysis in a scratch directory, copy
the incident data artifacts there, decompress `incident_pulse.dat.gz`
and run `python3 tools/incident_conditioning.py SCRATCH` from the source tree.
Use a platform with long double wider than double for the registered method.

Both trees passed `.github/ci/hygiene.sh`, `cpu_checks.sh` and `dft_checks.sh`.
The independent reference and reverse corrupted-accumulator check passed.
The original evidence gap was reproduced on main-latest; case a with the fix
and diagnostic off retained the previous output behavior.

- Case a: EX1D spectrum bytes identical; SHA256 79698bbcfd005697d3ebf957f08de59a2c2782796a4a6044b497ed3ce1efb242.
- Case d: EX1D spectrum bytes identical; SHA256 3b60d3547c7304b27b81ea755d1529c4402c70d5e8eddc99f30db824ea26e6ae.

Finite-history source conditioning is established for this registered normal
incidence fixture. This does not establish spatial/time convergence or validate
other source configurations. Formal gate labels remain with project review.

Integration gate lines, verbatim:

```text
[OK] base case a Mie: [OK] Example 1 case a: max|dQ_ext| 0.0318 % and max|dQ_sca| 0.0233 % within the registered 3 %
[OK] base case a spectrum: one nonempty spectrum required
[OK] base case a diagnostic retention: no source measurement (old behavior)
[OK] base case d Mie: [OK] Example 1 case d: max|dQ_ext| 0.4171 % and max|dQ_sca| 0.4085 % within the registered 0.9 %
[OK] base case d spectrum: one nonempty spectrum required
[OK] base case d diagnostic retention: no source measurement (old behavior)
[OK] fix case a Mie: [OK] Example 1 case a: max|dQ_ext| 0.0318 % and max|dQ_sca| 0.0233 % within the registered 3 %
[OK] fix case a spectrum: one nonempty spectrum required
[OK] fix case a diagnostic retention: no source measurement (old behavior)
[OK] fix case d Mie: [OK] Example 1 case d: max|dQ_ext| 0.4171 % and max|dQ_sca| 0.4085 % within the registered 0.9 %
[OK] fix case d spectrum: one nonempty spectrum required
[OK] fix case d diagnostic retention: opt-in source evidence
[OK] case a EX1D preservation: baseline/fix FDTD spectrum bytes identical
[OK] case a stop preservation: ['[SHUTOFF] stopped at step 7168 of 30000: E^2 in the region fell to 1.07e-08 of its peak (level 1e-06)', '[SHUTOFF] stopped at step 7168 of 30000: E^2 in the region fell to 1.07e-08 of its peak (level 1e-06)']
[OK] case d EX1D preservation: baseline/fix FDTD spectrum bytes identical
[OK] case d stop preservation: ['[SHUTOFF] stopped at step 37888 of 150000: E^2 in the region fell to 9.13e-04 of its peak (level 0.001)', '[SHUTOFF] stopped at step 37888 of 150000: E^2 in the region fell to 9.13e-04 of its peak (level 0.001)']
[OK] incident conditioning: retained per-frequency normalization, fixed 0.001 budgets
[OK] reference precision: long double wider than double
[OK] registered incident normalization: all 401 frequencies within fixed 0.001 budgets
[OK] reverse corrupted snc: doubled accumulator fails unchanged GPU-error budget
```
