# Silicon strip waveguide

A straight silicon strip in silica at 1.55 µm wavelength: two widths in both precisions and a reversed-launch test.
Command (repository root, after building both waveguide binaries): `bash examples/registered/13_si_waveguide/run.sh validate`.
Without an argument `run.sh` runs the quick setting only: one fp32 run at 0.50 µm judged by `tools/wg_gate.py
--profile gpu32` (W1–W5); its run time is 32 s on an RTX 3060 (job H007, two runs).
Run 44261130236 took 191 s on an RTX 3060 for all five runs. Expect almost no upstream power and a nearly constant
downstream forward-mode amplitude at the design frequency. The checks compare propagation with the mode solver's
discrete prediction, test launch and normalisation, and compare transmission between precisions. These default checks
are consistency checks against the mode solution used for injection. Validation adds the independent analytic slab
reference S1 only when `EX13_S1=1` is set. S1's phase-branch selection still uses the injected mode's header beta,
as explained below.

Acceptance tolerances are fixed:

| Check | fp64 | fp32 (`gpu32`) |
|---|---:|---:|
| W1 upstream power / incident power | 1e-4 | 1e-4 |
| W2 downstream mode-purity error | 1e-4 | 1e-4 |
| W3 relative propagation-constant error | 1e-6 | 1e-5 |
| W4 incident-normalisation error | 1e-4 | 1e-4 |
| W5 straight-guide amplitude error | 1e-5 | 1e-4 |
| E2 absolute difference between fp32 and fp64 transmission | 1e-4 | 1e-4 |

E1 reports the field-derived effective index, the mode solver's printed
effective index, and their absolute relative difference. W3 owns the
propagation-constant acceptance criterion; E1 adds no independent tolerance.

## Simulation

A straight silicon strip runs along +z in silica. The registered cross-section
is 0.50 × 0.22 µm; a second run uses width 0.40 µm. Both widths run with both
precision binaries.

The design wavelength is 1.55 µm, cell size is 0.02 µm, and constant indices
are 3.48 and 1.444. The grid is 120 × 100 × 230 cells. All six boundaries use
12-cell CPML, with PEC behind it. The Courant number is 0.5, below the
three-dimensional vacuum limit 1/sqrt(3).

The mode solver supplies TE0 for injection at plane 50. Monitors sample
planes 30, 80, and 180. Plane 30 is upstream. The source uses a pulse with
relative spectral half-width 0.05 and each simulation takes 10,000 steps.

GPU run time (RTX 3060, run 44261130236): 191 s for all five runs (two widths in fp32 and fp64, one reverse test).

## Run

Build both binaries with the waveguide scene enabled, following the scene's
build documentation. From the repository root:

    bash examples/registered/13_si_waveguide/run.sh             # quick setting: one fp32 run, W1-W5
    bash examples/registered/13_si_waveguide/run.sh validate    # the five runs and default checks; S1 is optional

The script permits `FW`, `FW64`, `OUT`, and `PYTHON` overrides. It creates a
fresh directory under `OUT` and retains each simulation's data and console log.

The exact normal simulation command, repeated for each combination of binary
and width, is:

    "$binary" --scene waveguide \
      --dx-um 0.02 --lambda-um 1.55 \
      --wg-height-um 0.22 --n-core 3.48 --n-clad 1.444 \
      --nx 120 --ny 100 --nz 230 \
      --pml 12 --pml-smax 2.2 --courant 0.5 \
      --steps 10000 --bandwidth 0.05 \
      --src-k 50 --mon-k 30,80,180 \
      --wg-width-um "$width" --out "$target"

Here `binary` is `bin/femtowave` or `bin/femtowave_fp64`, and `width` is
`0.50` or `0.40`. Normal runs clear any inherited `FDTD_WG_BUG`.

A fifth simulation repeats the registered fp64 case with
`FDTD_WG_BUG=h_sign`. Its gate invocation includes `--expect-fail W1`;
the deliberately reversed launch must be recognised by the gate.

Exit status is 0 when all required checks pass, 1 when a check fails, and 2
when a run fails or any required result cannot be judged. VOID takes
precedence over FAIL. Optional plotting does not affect acceptance.

## What to expect

At the design frequency, power upstream should be negligible. Downstream
power and forward-mode amplitude should remain nearly constant, with a small
backward amplitude. Transmission should be near unity for each precision and
width. Some upstream leakage away from the design frequency is expected.

In GPU run 44261130236 the 0.50 µm fp64 case gave a field-derived effective index of 2.46324288; the mode solver
reported 2.46324260. These are not additional acceptance targets.
The 0.40 µm guide has its own solved mode and predicted propagation constant.

With NumPy and Matplotlib installed, the runner produces one PNG per width
with fp32 and fp64 panels showing normalized forward mode power against
relative frequency at each monitor plane. If Matplotlib is missing, standalone
`plot.py` writes an error to stderr and exits with status 2. If plotting fails,
the `run.sh` runner prints `Optional plotting failed...` to stderr and keeps
the numerical verdict.

## Checks

`judge.py` invokes the existing gate script as subprocesses:

    python3 tools/wg_gate.py "$fp32_data" --profile gpu32
    python3 tools/wg_gate.py "$fp64_data"
    python3 tools/wg_gate.py "$reverse_data" --expect-fail W1

It uses only the subprocess exit codes; it never parses gate console output.
W1–W5 are delegated without reimplementing their thresholds.

E1 uses the forward amplitudes at planes 80 and 180:

    beta_measured = [-arg(a+(180) conj(a+(80))) + 2*pi*m] / 100
    n_eff_measured = beta_measured / k0
    relative_difference = abs(n_eff_measured - n_eff_solver) / abs(n_eff_solver)

The integer m selects the phase branch nearest the predicted discrete beta.
The two planes alone cannot resolve this phase ambiguity independently.
Both beta and k0 are in radians per cell; the resulting index is dimensionless.
Here k0 = 2*pi*dx_um/lambda_um, not the leapfrog-modified k0.

E2 computes, separately for each width:

    T_precision = |a+(180)|^2 / |A_inc|^2
    abs(T_fp32 - T_fp64) <= 1e-4

This is an absolute difference between dimensionless transmissions.

`judge.py` reads the output file through `tools/wg_gate.py`'s own reader (the `inc` and `plane` records and the header
keys `beta`, `ks`, `lambda0_cells`, `n_eff`). A missing record or key, or a non-finite value, makes the check VOID
(exit 2); no missing value is replaced by a reference number.

## S1 slab limit (independent analytic reference)

S1 tolerance fixed 2026-11-19 12:51Z (UTC) before any S1 run.

Enable the additional check with:

```bash
EX13_S1=1 bash examples/registered/13_si_waveguide/run.sh validate
```

Direct `run.sh` execution returns 0 for PASS, 1 for FAIL or 2 for VOID. Omitting `EX13_S1=1` runs the original validation cases.

S1 adds one fp64 run with width 8.0 um. Every other setting matches the
0.50 um fp64 run except nx, which preserves the nominal lateral cladding:

    nx_S1 = nx_base + (width_S1 - width_base)/dx
          = 120 + (8.0 - 0.50)/0.02
          = 495.

The nominal total lateral cladding is 1.90 um, or 0.95 um on each side
for a centered strip. The run clears inherited FDTD_WG_BUG, uses a fresh
output directory, and retains source plane 50 and monitor planes
30,80,180. It introduces no new simulator options.

The independent reference is the fundamental TE mode of an infinite
symmetric slab. With lengths in um:

    k0 = 2*pi/1.55
    V = k0*0.22/2 * sqrt(3.48^2 - 1.444^2)
    u = V*cos(u), 0 < u < pi/2
    n_eff = sqrt(3.48^2 - (2*u/(0.22*k0))^2)
    beta_ref = n_eff*k0*0.02  [rad/cell].

Bisection reduces the root bracket to width at most 1e-14.
No rounded reference value or injection-solver eigenvalue enters this
analytic calculation.

Measurement reuses judge.py's existing measure() without modification.
Its inputs are wg.load()'s planes[80][0.0]['ap'] and
planes[180][0.0]['ap']; inc[0.0] supplies the existing transmission
normalization. The phase is arg(ap80/ap180), unwrapped using head['beta'],
then divided by 100 cells. The existing k0 is
2*pi/head['lambda0_cells'], in rad/cell, so the recovered beta_meas
and beta_ref have identical units.

The reference is independent of the injection solver, but the retained
phase-branch selection is not: it uses header beta exactly as E1 does.
At this 100-cell separation, the physical index interval alone does not
uniquely select a phase branch. S1 therefore does not independently
validate the header's branch selection.

PASS requires:

    abs(beta_meas - beta_ref)/beta_ref <= 0.01.

The negative control uses the same fixed beta_meas and replaces only the
reference with 1.05*beta_ref. Its relative error must exceed 0.01.
If the negative control passes, S1 is VOID. Missing, non-finite, zero
required amplitudes, or otherwise unusable data are VOID.

This is a finite-width approximation to the slab. The 1% threshold is
pre-registered, not established by measured convergence. Actual material
placement, represented thickness, TE polarization, nx support, and
mesh/domain convergence remain unverified from the supplied scripts.
Existing W1-W5, E1, E2 and the h_sign reverse test remain unchanged.

Measured S1: **PASS** on a Tesla V100 (HPC job X2, 2026-11-19, `bin/femtowave_fp64`, `EX13_S1=1`, width 8.0 µm): analytic TE0 n_eff 2.851738986732, beta_ref 0.231200058082 rad/cell, beta_meas 0.231898026557 rad/cell; relative beta error 3.019e-3 against the 1 % tolerance fixed before the run. Negative control against 1.05 × beta_ref: relative error 4.474e-2, FAIL (required). In the same job every W1–W5 and E2 check of the 0.40 µm and 0.50 µm cases passed, and the injected-bug reverse test (`bug=h_sign`) made W1 (and W4) fail, as required. Example 13 wall time 195 s.

## Limits

The model uses constant indices with no material dispersion or absorption.
Injection uses a design-frequency mode profile; off-design injection is not
exact. There are no ports or S-parameters yet. Transmission here is a
normalised forward modal measurement.

These checks do not establish a complete power-conservation budget or mesh,
time-window, transverse-domain, or CPML convergence. The reported index is a
finite-grid phase index. The header's `n_eff` is the mode solver's discrete beta divided by
the plain k0 (`beta / w0` in `src/scene_waveguide.cu`), the same definition as E1's FDTD value.

The script does not build binaries, modify existing scenes, or run the
existing FDTD bit-identity and speed acceptance gates.

## Measured (RTX 3060, run 44261130236)

| width | precision | W1 | W2 | W3 | W4 | W5 | n_eff FDTD / mode solver | E2 \|T32 − T64\| |
|---|---|---|---|---|---|---|---|---|
| 0.50 µm | fp32 | 7.9e-8 | 1.7e-6 | 1.4e-7 | 4.4e-7 | 2.8e-7 | 2.46324296 / 2.46324260 | 1.2e-8 |
| 0.50 µm | fp64 | 7.9e-8 | 1.7e-6 | 1.1e-7 | 4.3e-7 | 2.7e-7 | 2.46324288 / 2.46324260 | |
| 0.40 µm | fp32 | 3.9e-7 | 8.1e-6 | 7.5e-7 | 1.7e-6 | 2.1e-6 | 2.24135540 / 2.24135371 | 4.6e-10 |
| 0.40 µm | fp64 | 3.9e-7 | 8.1e-6 | 7.2e-7 | 1.6e-6 | 2.1e-6 | 2.24135532 / 2.24135371 | |

Reverse test (`FDTD_WG_BUG=h_sign`, the wave launched backwards): W1 = 1.005, so W1 fails as required. Every acceptance check, including the detection of this deliberate failure, passed.
