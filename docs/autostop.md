# Automatic stop: a physical stop rule

For current usage, see [section 8](#8-the-automatic-shutoff---auto-shutoff-on-by-default).
`--auto-shutoff LEVEL` controls the electric-field decay check in `openspace` and `pbc`, where it defaults to
`1e-6`. Use `--auto-shutoff 0` to disable that check. The driver accepts the option for all scenes.
`pbc-oblique` and `waveguide` use the fixed run length set by `--steps`.

Sections 1–7 record the stored-energy design, its host results and its historical implementation and validation plans.

## 1. Scene stopping rules when the stored-energy plan was written

| scene | when it stops | stop rule |
|---|---|---|
| `pbc` | automatically (on by default, `--auto-stop-enabled 1`) | every 100 steps after a minimum length: R and T changed by less than 5e-4 since the last check **and** the plane-averaged field at the two monitors is below 1e-5 of its peak, 5 checks in a row; `--nmax` is an upper limit (`src/scene_pbc.cu`) |
| `openspace` | after exactly `nmax` steps | none: the user chooses the step count and has to check convergence by hand |

Two properties of the `pbc` rule are worth noting (both inferences from the code, not measured failures):

* Its quantities are **numerical**, not physical: a change between two checks and a field at two planes. A slowly
  ringing resonance changes the spectrum a little at each check, so "small change since the last check" is not the
  same as "small change still to come".
* It looks only at the **monitor planes**. Energy held where the monitors do not see it yet (a mode trapped in the
  structure whose field at the monitor planes is small) does not enter it.

## 2. The physical quantity: stored electromagnetic energy, and its budget

The stored energy of the simulated region (the region enclosed by the absorbing layers)

```
W(t) = 1/2 ∫ (ε E·E + μ H·H) dV  (+ the energy held by dispersive materials)
```

obeys dW/dt = (source work) − (absorbed power) − (net power out through the region's boundary).

1. **What it bounds.** Once the source does no more work and **no energy comes back in**, everything that will still
   leave the region comes out of W(T): W(T) bounds the energy still to be *emitted*. It does **not** bound the
   error of one Fourier component, of a local field sample, or of several monitors that see the same energy.
2. **"After the source" must be precise.** Open space (TF/SF): every incident-field correction is zero *and* the
   incident pulse has left the total-field box; until then the stored arrays mix incident and scattered field.
   Periodic scene: the source plane does no more work and the incident pulse has passed the region. The host model
   uses: switch-off time plus one transit of the grid.
3. **Passivity needs the budget, not W alone.** W can fall while a weak gain is hidden by stronger leakage, and with
   absorbing layers energy can flow back into the region. The test is on the **budget**
   B(t) = W(t) + (energy that has left through the region's boundary): for a passive run B never rises after the
   source. In the 1-D Yee model the exact discrete boundary flux is ½ H (Eⁿ + Eⁿ⁺¹) at each boundary half cell
   (fitted to the update to a 4e-16 residual), and B is then conserved to round-off.

In the Yee scheme `W = 1/2 (Eⁿᵀ M_ε Eⁿ + (H^(n−1/2))ᵀ M_μ H^(n+1/2))` (M: the constitutive and cell weights) is the
form the lossless update conserves.

## 3. From stored energy to an error estimate (a heuristic)

The user should give a tolerance in units of the result. For one decaying mode with energy decay rate γ_W, an output
channel's Fourier tail at the resonance is 2 sqrt(U / γ_W), U the channel energy still to come (exact for an
exponential tail). Relating U to W and the recorded spectrum to the incident pulse over the band Δω gives

```
est = 2 sqrt( η · Δω / γ_W ),        η = W(T) / max W,   γ_W from W over the last checks
```

This is a **heuristic**: the coupling between W and the output channel, the incident-energy normalisation and the
band convention set an O(1) prefactor that is not derived, and it can underestimate the error when a weak, slow mode
hides behind a faster one, when a mode is coupled strongly to the output but holds little energy, at the edge of the
source band, or for non-exponential decay. Therefore the rule does not stop on the estimate alone:

**Stop rule (v3).** After the source has ended and its pulse has left:
1. any rise of the budget B by more than 1e-12 of max W blocks every convergence stop ("passivity" failure);
2. a **candidate** is the first check with est ≤ tol;
3. **confirmation:** the run continues until est ≤ tol / 10; it stops only if the *measured* output changed by at most
   tol between the candidate and that point; otherwise the candidate is dropped and the search starts again.

The confirmation turns the heuristic into a measured check of the tail between the two points; it does not bound a
component slower than both (that remains a limitation).

## 4. Measured on the host model

`tools/autostop_model.py`: a 1-D Yee grid (Courant number 1, exact first-order Mur boundaries) with a Fabry–Pérot
cavity between two thin layers of permittivity ε, so the quality factor grows with ε; the source is switched off
explicitly. The reference is the end of a long run, checked independently of the energy (the transmission at 2/3 of
the run and at its end agree to ≤ 1e-9). The error is the largest difference of the transmission spectrum
(201 frequencies) from the reference.

| mirror ε | `pbc` rule: stop step, max\|ΔT\| | energy rule v3, tol 1e-3: stop step, est, max\|ΔT\| | reference steps |
|---|---|---|---|
| 4 | 2400, 1.1e-07 | 2100, 4.0e-05, 8.4e-07 | 40000 |
| 9 | 4500, 3.9e-06 | 4100, 7.9e-05, 2.0e-05 | 40000 |
| 16 | 30400, 1.6e-07 | 78300, 1.0e-04, 4.9e-09 | 120000 |
| 25 | 100600, 7.1e-07 | no stop within 300000 steps | 300000 |

(`python3 tools/autostop_model.py table`; the `pbc` rule is emulated with its constants and minimum length on one
monitor and the transmission only.) What this shows:

* The energy rule met its tolerance in every stop of the registered checks (section 5), including two cavities with
  different decay rates.
* It is **conservative**: 2.6 times the steps of the `pbc` rule at ε = 16, and no stop at ε = 25 within the run. The
  confirmation step costs this; it is the price of not trusting the heuristic.
* In this model the `pbc` rule also works. The case the energy rule is built for, energy that reaches the monitors
  late or weakly, exists in 1-D only in a mild form (the cavity leaks into the monitor directly); that 3-D modes
  trapped in periodic structures or weakly coupled modes of particles make the difference is an inference to be
  tested on the GPU (section 7).
* The passivity check on the budget detects a gain cell that is weaker than the leakage; a check on W alone did not
  (v2, below).

## 5. Registered host checks

| version | fixed (UTC) | result |
|---|---|---|
| v1 | 2026-11-19T16:03Z | all passed; the review then found that the checks could pass for the wrong reasons (source never switched off, passivity not part of the rule, reference judged with the energy itself) |
| v2 | 2026-11-19T16:16Z | **5 red, on record**: two references converged only to 8.5e-9 and 3.5e-9 against 1e-9; the active-cell reverse test was not caught by W (one tolerance even reported "converged") |
| v3 | 2026-11-19T16:17Z | **all pass** (37 checks): passivity on the energy budget, longer references; no tolerance changed |

v3 checks (`python3 tools/autostop_model.py selftest`, run by `.github/ci/autostop_checks.sh`):

| check | requirement |
|---|---|
| reference | transmission at 2/3 of the run and at its end agree to ≤ 1e-9 (ε = 4, 9: 40000 steps; ε = 16: 240000; two cavities: 320000) |
| passivity | after the source, the budget B never rises between checks by more than 1e-12 of max W |
| stop after the pulse | the rule never stops before the switch-off time plus one grid transit |
| accuracy | for tol = 1e-2, 1e-3, 1e-4: wherever the rule stops, max\|ΔT\| ≤ tol; for ε = 4 and 9 it must stop within the run |
| two decay rates | the same accuracy check on two cavities (ε 4 and ε 16 mirrors) in series |
| reverse test | a cell with gain 2e-4 per step after the source raises B by more than 1e-6 of max W, and the rule reports "passivity", never "converged", at every tolerance |

Measured: largest budget rise in the passive runs 1.2e-15 of max W; the gain cell raises it by 4.1e-5.

## 6. Historical implementation plan (stored-energy rule)

The options below belong to the superseded proposal. For the shipped `--auto-shutoff` command, see
[section 8](#8-the-automatic-shutoff---auto-shutoff-on-by-default).

The plan proposed opt-in settings to preserve byte identity for existing runs:

* `--scene openspace`: `FDTD_AUTOSTOP=<tol>`; the positional `nmax` becomes the upper limit.
* `--scene pbc`: `--auto-stop-energy <tol>` replaces the current rule for that run; the current rule stays the default.
* **Energy:** at each check (every 100 steps), a fixed-order reduction of W over the cells outside the absorbing
  layers, with the ε and cell weights; H is kept from before its update at check steps for the conserved form.
* **Budget:** every step, the discrete Poynting flux through the six faces between the region and the absorbing
  layers (a surface sum, accumulated on the device); B = W + accumulated outflow.
* **Source end:** open space: the incident pulse's switch-off time plus its transit across the total-field box;
  pbc: the incident pulse past the far monitor.
* **Dispersive materials:** the Drude current energy |J|² / (2 ε0 ωp²) is added. For pole-residue materials no
  validated discrete storage function exists yet, so `FDTD_AUTOSTOP` is **refused** with them in the first version
  (field energy alone is not safe for stopping).
* The log prints at each check η, γ_W, est and the budget change, and at the end the stop step and the reason
  (converged, passivity failure, or the upper limit reached).

## 7. Historical GPU validation plan (fixed before any GPU run)

These proposed gates belong to section 6. The shipped command has its own
[registration in section 8.4](#84-gpu-validation-plan-fixed-before-any-gpu-run).

| gate | case | requirement |
|---|---|---|
| G0 | every existing open-space and `pbc` acceptance case, flag off | byte-identical outputs to `main`; time per step ≤ 1.004 × `main` |
| G1 | Example 1 case a (dielectric sphere), `FDTD_AUTOSTOP=1e-3` | the run stops "converged"; max over the band of \|ΔQ_ext\| and \|ΔQ_sca\| against a run of 4 × that length ≤ 1e-3 × max Q (the same normalisation as the example); the Mie comparison still passes its tolerance |
| G2 | Example 1 case b (Drude sphere, plasmon resonance), `FDTD_AUTOSTOP=1e-3` | as G1 |
| G3 | G1 and G2 in the fp64 build | budget: B never rises after the source by more than 1e-10 of max W |
| G4 | reverse test: an injected gain hook (`FDTD_*_BUG`) whose gain is smaller than the leakage | the run reports a passivity failure and does not stop as converged |
| G5 | Example 2 (doped-Si cylinders), `--auto-stop-energy 1e-3` | R, T against a run of 4 × the stop length ≤ 1e-3; gate C1 still passes |
| G6 | a pole-residue material with `FDTD_AUTOSTOP` | refused with a message |

Step counts saved or added relative to the current settings are reported, not gated.

## 8. The automatic shutoff (`--auto-shutoff`, on by default)

The driver parses `--auto-shutoff LEVEL` before scene dispatch and sets `FDTD_AUTO_SHUTOFF`. Only `openspace`
and `pbc` read that setting and can use it to stop early. `pbc-oblique` and `waveguide` run for their
configured `--steps` regardless of the setting.

The shipped threshold applies to the squared electric-field norm. Sections 2–7 describe a separate research
proposal (PR #117) built on stored energy, a conservation budget and confirmation using the spectral output.
Sections 8.3–8.5 record the shipped rule's checks, registration and results.

### 8.1 The rule

Every 100 steps (`every`), after the step, the solver sums E² over the three E components of every node in the region
enclosed by the absorbing layers (the region of section 6: two cells of margin on the low side of each CPML slab; in `pbc` every x, y
and the z planes between the slabs). Call it S(n). The run stops at the first check after the source has ended at
which

    S(n) <= level * max_{m <= n} S(m)          level = 1e-6 unless set; nmax stays the upper limit

"After the source has ended" is the switch-off time (9 τ, the pulse below e⁻²⁵ of its peak) plus one transit of the
grid's diagonal (open space; `pbc`: the z length plus the incident line's layer) at the time step, plus one check
interval (`t_clear` in the log). With the chunked DFT the interval is rounded up to the chunk length (1024 in the
production build), because the flux accumulators are complete only at a chunk end; a run can therefore run up to one
chunk longer than the level requires. S is summed in double in a fixed
order, so a check prints the same value on every run. Nothing runs between checks; a run that reaches `nmax` first
is identical to a run without the shutoff.

| setting | how |
|---|---|
| level | For `openspace` and `pbc`, use `--auto-shutoff LEVEL` or `FDTD_AUTO_SHUTOFF=LEVEL`. Use `0` or `off` to disable the electric-field check. |
| `pbc` | runs in the stream loop with the spectral rule of section 1; the first of the two to trigger stops the run; `--auto-stop-enabled 0` turns both off (a fixed-length run, byte-identical to before) |
| open space | Works with chunked DFT, supported x slabs and several devices. With chunked DFT, checks wait for the chunk end. |
| off automatically | `FDTD_RERUN_AT` (the rule's state is not part of the snapshot); `tools/verify.sh` and `tools/verify_accuracy.sh` set `FDTD_AUTO_SHUTOFF=0` (fixed-length MD5 and backend comparisons) |
| log | `[SHUTOFF] level … checked every … after step …` at the start; `[SHUTOFF] step N E2/peak …` every 1000 steps (`FDTD_AUTO_SHUTOFF_LOG=1`: every check); one summary line at the end, also written to `build_info.txt` (`auto_shutoff:`) |

The summary line is the one to read:

    [SHUTOFF] stopped at step 8400 of 30000: E^2 in the region fell to 9.1e-07 of its peak (level 1e-06)
    [SHUTOFF] nmax = 30000 reached with E^2 still at 3.2e-04 of its peak (level 1e-06): not decayed; raise nmax or check the structure

### 8.2 What the level does and does not guarantee

S is an indicator of the field left in the grid. It is **not** the stored energy of section 2 (no constitutive
weights, no H, no material storage) and it **bounds no output error**. Its weakness is a resonance: the peak of S is
set by the incident pulse crossing the grid, a high-Q structure keeps only a small part of that, so "1e-6 of the
peak" can still be a large part of what the resonance holds. The 1-D model (section 4's cavities,
`python3 tools/autostop_model.py shutoff_table`; transmission error against the end of the long run) measures it:

| mirror ε (Q grows with ε) | reference steps | level 1e-4: step, max\|ΔT\| | level 1e-5 | **level 1e-6 (default)** | section 1 `pbc` rule, for comparison |
|---|---|---|---|---|---|
| 4 | 40000 | 1300, 4.2e-3 | 1400, 2.7e-3 | **1500, 6.6e-4** | 2400, 1.1e-7 |
| 9 | 40000 | 1900, 4.0e-2 | 2200, 1.2e-2 | **2600, 3.0e-3** | 4500, 3.9e-6 |
| 16 | 120000 | 2700, 6.2e-2 | 3300, 2.2e-2 | **4200, 4.0e-3** | 30400, 1.6e-7 |
| 25 | 300000 | 3400, 8.4e-2 | 5600, 7.6e-3 | **10500, 8.0e-5** | 100600, 7.1e-7 |

Read it as: at the default level a run on this model stops 7–25 times earlier than the `pbc` rule with an error
below 0.5 %; at 1e-5 the two sharper cavities are at 1–2 %. In a simulation, check spectral convergence by comparing
with a longer run (manual, section 11). Section 8.5 records the measured 3-D results.

### 8.3 Registered host checks (`.github/ci/autostop_checks.sh`)

| version | fixed (UTC) | result |
|---|---|---|
| v1 | 2026-11-21T06:40Z, before the first run | level 1e-5 → max\|ΔT\| ≤ 3e-3 for ε = 4, 9, 16: **2 red, on record** (ε 9: 1.2e-2, ε 16: 2.2e-2). The maintainer then set the default level to 1e-6 |
| v2 | 2026-11-21T07:10Z, after v1, before any GPU run | at the default 1e-6, ε = 4, 9, 16, 25 stop within their reference runs with max\|ΔT\| ≤ 5e-3; a lower level never stops earlier; no stop at or before t_clear; the 1e-6 error ≤ the 1e-5 error: **all pass** (v1's two red lines are still printed, report only) |

Plus the decision itself in C++ (`tests/unit/auto_shutoff_test.cc`, 21 checks: parsing, the t_clear guard, the stop
step at three levels, peak tracking, a non-finite sum, the summary text) and its reverse build (`-DFDTD_SHUTOFF_BUG=1`
removes the t_clear guard; 3 checks must fail).

### 8.4 GPU validation plan (fixed before any GPU run)

An independent read-only reviewer checked the plan before the first GPU run. The review found a check that could read fields before a complete spectral chunk. The first submission (MDS1) failed to build because device code called a host-only function. It produced no measurements.

The runs use fp32 and compare against `main` (98adcde) unless stated. A long run uses the same case with shutoff disabled and the step count listed in the results.

| gate | case | requirement |
|---|---|---|
| S0 | every existing acceptance case of both scenes with `--auto-shutoff 0` (`pbc` also with `--auto-stop-enabled 0`) | outputs byte-identical to `main`; time per step ≤ 1.004 × `main` |
| S0b | registered 2026-11-21T06:40Z after S0's single-run timing (MDS2) came out 1.3–1.9× apart between runs of identical configuration, i.e. unjudgeable | warm-up pair, then 6 interleaved pairs main/branch (shutoff off), scene 3 gridN 140 1500 steps and the `pbc` default case 1500 steps: median(branch) ≤ 1.004 × median(main) for each |
| S1 | Example 1 case a (dielectric sphere, 140³, 1 nm), default level | the run stops; max over the band of \|ΔQ_ext\|, \|ΔQ_sca\| against the 30000-step long run ≤ 1e-3 × max Q; the Mie comparison still passes its 3 % tolerance |
| S2 | Example 1 case b (Drude sphere), default level | as S1 against the 150000-step long run; tolerances of the example unchanged |
| S3 | Example 14 (doped-Si cylinders, dx 40 nm, the v4 CPML of PR #120), default level | the run stops; max over the band of \|ΔR\|, \|ΔT\| against the 40000-step long run ≤ 1e-3; `compare.py` against RCWA unchanged in verdict |
| S4 | Example 18 (20 nm silver film, uniform 2 nm), default level | as S3 against its fixed-length run; TMM gate F2 unchanged in verdict |
| S5 | reverse test: S2 with `FDTD_AUTO_SHUTOFF=0.5` | the run stops at the first check after t_clear (the level is met trivially) and the Mie comparison **fails**: the gate is red by construction and shows that the stop step moves the result |
| S6 | S1 with `FDTD_C32_T=256` for the chunk-size check | The original check requires a stop in (S1's stop − 1024, S1's stop] and the decay level met. See the v2 ruling below. |
| S7 | Periodic identity and stop-step check | The original gate required the S3 stop step and byte-identical outputs from a fixed-length run at the same step count. The recorded verdict applies to the earlier update schedule. Run the multi-device check on the open build under the registered protocol. |

Step counts and wall time saved relative to the examples' fixed lengths are reported, not gated. S1–S4 at level 1e-5
are run and reported alongside (not gated) so that the example pages can state what 1e-5 costs in accuracy.

### 8.5 Measured: job MDS2 (recorded at revision 8921f5d)

GPU: RTX 3060. Baseline: `main` 98adcde. Date: 2026-11-21.

| gate | result | measured |
|---|---|---|
| S0 identity | **green** 4/4 | spectra byte-identical to `main` with the shutoff off (open space scenes 3 and 1, `pbc` fixed-length and spectral-rule runs) |
| S0 time per step | red, unjudgeable | single runs: 874 vs 1651 µs/step (scene 3), 2566 vs 3412 (scene 1); the branch's own identical runs spread 887–1651. Replaced by S0b (maintainer's ruling, below) |
| S1 Example 1 a | **green** | stop 7168 of 30000 (E²/peak 1.07e-8), **9.6 s vs 45.4 s**; max\|ΔQ_ext\| 2.7e-4, \|ΔQ_sca\| 4.0e-5 of max; Mie 3 % passes. Level 1e-5: the same stop (the interval is 1024 with the production chunked DFT) |
| S2 Example 1 b | **green** | stop 140288 of 150000 (9.69e-7), 288 s vs 367 s; 8.8e-5 / 4.8e-5; Mie tolerances pass. Level 1e-5: stop 112640, 2.3e-4 / 3.6e-4 |
| S3 Example 14 | **red, on record** | stop 72624 of 160000 (9.96e-7), **302 s vs 640 s** on the build tested. The open v0 build stopped at 78300 in 528 s (internal release walk RW80M); plain full-length timing is pending (TODO(gpu)). Max\|ΔR\| 2.32e-3, \|ΔT\| 2.19e-3 against the 160000-step run (registered 1e-3). Level 1e-5: stop 19074 (85 s), 4.6e-3 / 5.5e-3. This is the resonant case of 8.2: the 1-D ε = 9 cavity gave 3.0e-3 at the same level. For scale, the configuration is 4.1 % from RCWA at this cell size across the PML thicknesses and run lengths tested in job MDX3 |
| S5 reverse test | Mie part **green** (26.8 % / 52.2 %, fails as required); step bound red in v1 | stopped at 7168, t_clear 6714: the first check after t_clear at interval 1024 (v1 of the gate script assumed an interval of 100) |
| S6a | **green** | Step-by-step control stopped at 7168 with E²/peak 1.07e-8, matching S1 |
| S6b | red in v1 | T = 256: stop 6144 = S1 − 1024 exactly, E²/peak 3.7e-9 (v1 used an open interval; the T = 256 run's t_clear is one interval shorter, so its check at 6144 is past the source) |
| S7 | identity **green**; "same step" red in v1 | The alternate schedule stopped at 78300 (9.45e-7). The tested default checked at intervals of 102 and stopped at 72624. The alternate run matched the fixed-length run at 78300 steps byte for byte. |

**Jobs MDS3 and MDS4 (after the ruling below):** S5 v2 green (stop 7168 = first check after t_clear 6714 at interval
1024; Mie fails as required), S6b v2 green (stop 6144 ∈ [6144, 7168], 3.7e-9). **S0b green**: six interleaved pairs,
open space median 826.5 (main) / 825.3 (branch) µs/step, ratio 0.9986; `pbc` default case median 1.622 / 1.616 s,
ratio 0.9966 (tolerance 1.004). Every gate is therefore green or, for S3, red on record by the ruling.

**Maintainer's ruling (PR #122, 2026-11-21):** S3 stays red as measured and is the level's recorded behaviour on
resonant periodic structures; the default stays 1e-6 and the example pages state the measured truncation error per
level. S5, S6b and S7 get v2 criteria in the gate script (stop ≤ t_clear + the run's interval; closed interval
[S1 − 1024, S1] with the level met; the level met at the stop plus the identity, the step difference reported); S5 and
S6b are re-run, S7 v2 is met by the MDS2 data. S0 is replaced by S0b. Job MDS3 runs S0b and the S5/S6b re-runs.
