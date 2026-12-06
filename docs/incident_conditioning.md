# Incident-source conditioning

This page explains how the open-space source pulse relates to the monitor band in the mid-infrared sphere example (case d), and why the incident spectrum is well conditioned across that band.

The case-d monitor band is 4400--8000 nm, with 401 wavelengths. The tutorial
wrapper forwards to the sphere example. `src/open_flags.hpp` forwards
`--lmin-nm` / `--lmax-nm` to `FDTD_LAMBDA_MIN_NM` / `FDTD_LAMBDA_MAX_NM`.
`Monitor::build_buffers` uses those values only for the monitor table.
`Simulation::setup` constructs the Gaussian-modulated sine from 300--900 nm
using omega_c=(omega_max+omega_min)/2, tau=4/(omega_max-omega_min) and t0=4*tau.

`Source::build_pulse_table` evaluates the waveform in double and narrows it to
`real_t`. The device incident-line kernel injects that table into Hyinc[4].
`k_phase_step` multiplies phase by exp(-i*omega*dt) before adding the table
sample at step n, so snc[nf]=sum(n=1..N) p[n]*exp(-i*omega[nf]*n*dt).
The EXT/ABS normalization uses the per-frequency squared magnitude of this
raw source DFT (`mon.snc[nf]`), with a DBL_MIN clamp. There is no dt multiplier
in that sum. Pulse amplitudes use the solver's source units; the DFT squared
magnitude has squared source units, and conditioning/error ratios are
dimensionless. This is distinct from the propagated incident E/H DFTs.

## How normalization was checked

The check measures the conditioning and numerical error of the incident
source DFT across the monitor band for this pulse.

With `FDTD_INCIDENT_DIAGNOSTICS=1`, normal open-space runs retain:

- `incident_pulse.dat`: every actual device sample used, plus the original
  double waveform before narrowing, for steps 1 through the actual stop.
- `incident_source.dat`: actual snc real/imaginary parts and squared magnitude,
  wavelength, omega, wstep, dt, tau, source omega limits, storage size and steps.

Post-processing runs `python3 tools/incident_conditioning.py RESULT_DIR`.
It retains per-frequency metrics and a JSON summary. The reference uses direct
trigonometric phases and long-double summation, independent of GPU recursive
phase accumulation. Exact-zero terms alone are omitted. The precision of
long double is recorded; GPU validation requires it to exceed double.

All 401 rows must be finite and cover the 4400–8000 nm band; zero/clamped
normalizers and incomplete histories are rejected. The following fixed
budgets are each 0.001. The EXT/SCA comparison against Mie has its own
tolerances of 0.009.

- eps(real_t)*kappa, where kappa=sum(abs(p))/abs(DFT(p)); a worst-case relative
  input-perturbation estimate (first order, not an error observed on the GPU).
- sum(abs(p_actual-p_double))/abs(DFT(p_double)); a worst-case bound on the
  absolute narrowing perturbations, including underflowed pulse tails.
- actual versus double-waveform reference relative complex DFT difference.
- GPU snc versus the actual-table reference relative complex DFT difference.
- GPU squared magnitude versus reference squared magnitude relative difference.

The unit wstep coefficient is also checked against exp(-i*omega*dt), using
an absolute budget of 0.001. All budgets are fixed before the run.
The recording check uses the same pulse throughout and requires byte-identical
spectra and identical shutoff steps for cases a and d. Both cases must meet
their Mie tolerances for EXT and SCA (3% for a and 0.9% for d). A build without
diagnostic support and the case-a run with diagnostics disabled must produce
no incident-source diagnostic files. The check sets no wall-time criterion.

The finite-history check establishes conditioning of the actual discrete
normalization in this fixture. Spatial and temporal convergence, continuum
source fidelity and conditioning for other bands, source configurations,
rerun passes or DPW normalizers remain unverified. The measured errors and
repeatability met the criteria. See the [measurements and raw source data](../examples/registered/01_mie_sphere/conditioning/case_d/README.md).
