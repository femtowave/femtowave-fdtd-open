# Incident spectrum and normalization for the mid-infrared sphere

These measurements on an RTX 3060 check whether the injected pulse supports the 4400–8000 nm monitor band and quantify errors in its normalization.
The method and error budgets are in
[incident conditioning](../../../../../docs/incident_conditioning.md).

- Band: 401 wavelengths, 4400--8000 nm; actual steps: 37888.
- Source DFT magnitude range: 0.133541301788 to 0.254352575112 (unweighted source sums).
- Maximum cancellation condition number: 75.5414521841.
- Maximum eps(real_t)*kappa: 9.0052428465e-06.
- Maximum absolute narrowing-error bound / ideal DFT magnitude: 1.47501014155e-06.
- Maximum measured narrowing relative complex error: 6.53909841432e-08.
- Maximum GPU versus actual-table reference relative complex error: 8.81515932756e-15.
- Maximum GPU squared-magnitude relative error: 1.41788707511e-14.
- Reference long-double epsilon: 1.08420217249e-19.

All relative error budgets are 0.001. See the per-frequency table for
values at every wavelength. `incident_source.dat` retains source parameters,
actual complex snc, its power and phase-step coefficients. The complete actual
pulse history and pre-narrowing double samples are gzip-compressed without
changing their bytes. To reproduce the analysis in a scratch directory, copy
the incident data artifacts there, decompress `incident_pulse.dat.gz`
and run `python3 tools/incident_conditioning.py SCRATCH` from the source tree.
Use a platform with long double wider than double for the reference calculation.

The host, DFT and independent reference checks passed. Doubling the accumulated source amplitude deliberately exceeded the GPU error budget. For the 40 nm glass sphere and the mid-infrared sphere, recording the diagnostic gives byte-identical spectra and identical stop steps in the comparison.

| Case | EXT / SCA discrepancy from Mie | Tolerance | Stop step / cap | Remaining E² / peak | Shutoff level |
|---|---|---|---|---|---|
| a | 0.0318 % / 0.0233 % | 3 % | 7168 / 30000 | 1.07e-08 | 1e-06 |
| d | 0.4171 % / 0.4085 % | 0.9 % | 37888 / 150000 | 9.13e-04 | 0.001 |

All 401 frequencies met the 0.001 incident normalization budgets. These measurements apply to this normal-incidence fixture. Spatial and temporal convergence and other source configurations remain unverified.
