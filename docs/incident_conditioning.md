# Incident-source conditioning (issue #193)

The case-d monitor band is 4400--8000 nm, with 401 wavelengths. The tutorial
wrapper forwards to the registered example. `src/open_flags.hpp` forwards
`--lmin-nm` / `--lmax-nm` to `FDTD_LAMBDA_MIN_NM` / `FDTD_LAMBDA_MAX_NM`.
`Monitor::build_buffers` uses those values only for the monitor table.
`Simulation::setup` still constructs the Gaussian-modulated sine from
300--900 nm: omega_c=(omega_max+omega_min)/2, tau=4/(omega_max-omega_min),
t0=4*tau. Neither this change nor the diagnostic changes that accepted pulse.

`Source::build_pulse_table` evaluates the waveform in double and narrows it to
`real_t`. The device incident-line kernel injects that table into Hyinc[4].
`k_phase_step` multiplies phase by exp(-i*omega*dt) before adding the table
sample at step n, so snc[nf]=sum(n=1..N) p[n]*exp(-i*omega[nf]*n*dt).
The EXT/ABS normalization uses the per-frequency squared magnitude of this
raw source DFT (`mon.snc[nf]`), with a DBL_MIN clamp. There is no dt multiplier
in that sum. Pulse amplitudes use the solver's source units; the DFT squared
magnitude has squared source units, and conditioning/error ratios are
dimensionless. This is distinct from the propagated incident E/H DFTs.

## Method registered before I193V1

Gate: Measure and document normalization across the band; preserve EX1D results and separately register any changed source.

Gate: Retained measurements establish valid incident normalization across the registered band under a preregistered conditioning method.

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

All 401 rows must be finite and cover the registered band; zero/clamped
normalizers and incomplete histories are rejected. The following fixed
budgets are each 0.001, allocated to source normalization separately from
the unchanged 0.009 EXT/SCA Mie gates:

- eps(real_t)*kappa, where kappa=sum(abs(p))/abs(DFT(p)); a worst-case relative
  input-perturbation estimate (first order, not an error observed on the GPU).
- sum(abs(p_actual-p_double))/abs(DFT(p_double)); a worst-case bound on the
  absolute narrowing perturbations, including underflowed pulse tails.
- actual versus double-waveform reference relative complex DFT difference.
- GPU snc versus the actual-table reference relative complex DFT difference.
- GPU squared magnitude versus reference squared magnitude relative difference.

The unit wstep coefficient is also checked against exp(-i*omega*dt), using
an absolute budget of 0.001. These budgets are fixed before the run and never
relaxed. They do not substitute for an analytic Mie or convergence check.
The same job runs unmodified main-latest and the fix, requires identical
case-a/d FDTD spectrum bytes, unchanged shutoff steps, and the registered
Mie verdicts (a: 3%; d: 0.9% EXT/SCA). Main must reproduce the evidence gap:
no retained source diagnostic. Diagnostic-off case a must retain that behavior.
No changed source is registered or run. No wall-time acceptance is introduced.

The finite-history check establishes conditioning of the actual discrete
normalization in this fixture. It does not prove spatial convergence,
continuum source fidelity, time convergence, or conditioning for other bands,
source configurations, rerun passes, or DPW normalizers. A Gaussian-tail
explanation alone is not evidence. I193V1 passed the registered checks; [retained measurements and raw source data](../examples/registered/01_mie_sphere/conditioning/issue193/README.md) record the results.
