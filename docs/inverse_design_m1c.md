# M1-c design note: a flux objective and the first design loop (open-space scene)

Status: design, 2026-11-08. No code in this document. M1-c builds on M1-a/M1-b (PR #80, `docs/inverse_design_m1.md`)
and starts only when #80 is merged (roadmap: each phase starts when the gate before it is green). The gates in section
5 are registered here, before any implementation run; the implementation PR copies them unchanged.

## 1. What M1-c delivers

1. **A flux objective.** J is a function of the time-averaged power through a planar patch, at each design frequency.
   Its gradient with respect to every design sample comes from one forward and one adjoint run, as in M1-b.
2. **A first design loop.** An optimizer on the host calls forward, adjoint and gradient repeatedly. It must recover
   an optimum that is known independently of any gradient (roadmap ladder rung 6).

## 2. No solver change

M1-a already provides everything the solver side needs: region DFTs of Ex, Ey, Ez over index boxes, at the design
frequencies, and soft current sources on any list of E samples.

- **H from E.** The flux needs the tangential H on the patch. M1-c reconstructs it on the host from the E region DFT
  of a slab of samples **two cells thick** around the patch, using the discrete Faraday law of the leap-frog scheme:
  `H~(omega) = (i / (omega~ mu0)) * curl_h E~(omega)` times the half-step phase factor of the H sample. Here `curl_h`
  is the Yee difference operator and `omega~ = (2/dt) sin(omega dt/2)`, the same factor as M1-b. The exact factor is
  derived in the implementation PR **before** the first gradient run, as M1-b did for `C`.
- **Patch position and averaging.** The patch is a plane of H samples. The tangential E at the H positions is the
  average of its two neighbours. This is the averaging the solver's flux box uses; the implementation PR names the
  function it copies.
- **The adjoint source is still a list of E samples.** J depends on E only, through `curl_h` and the averaging, so
  `dJ/dE*` is non-zero on the samples of the slab, and the adjoint run drives exactly those samples. No H sources are
  needed.
- **Finite-run term.** The running DFT of H and the DFT of `curl E` differ by a boundary term in the field left at the
  last step. The decay criterion of M1-b (energy at the end below 1e-8 of its peak) bounds it. Gate H0 measures how
  large it is.

## 3. The objective

`J = sum_k w_k * P_k`, where `P_k = 1/2 Re sum_patch (E~ x conj(H~)) . n dA` at frequency k, `n` is the patch normal
given in the objective, and `w_k` are fixed weights. A ratio objective, transmission `P_k / P_inc,k`, divides by the
incident power of a vacuum run with the same grid; that run is done once and does not depend on the design.

## 4. The design loop

- **Host-side optimizer.** Projected gradient or L-BFGS-B with box bounds on the design variables, as in the roadmap,
  Optimization 1. The solver is started once per run, as today; the one-process loop of roadmap Speed 1 is M4.
- **Design variables.**
  - The known-optimum test (gate G10) uses **one** variable: a uniform eps `s` of a box-shaped design region, so
    `dJ/ds = sum_c dJ/d eps_c`.
  - A density design (one rho per sample) runs on the same code, but it is not gated in M1-c.
- **Why not the anti-reflection layer named in the roadmap.** An anti-reflection layer thickness is a thin-film,
  periodic problem (`pbc`). In open space a finite slab inside the total-field box has edge diffraction, so there is no
  closed-form optimum to recover. M1-c therefore uses an optimum that is known from an independent brute-force sweep
  of the same objective. The anti-reflection case moves to M3, where `pbc` is used (ruling 1, section 6).

## 5. Registered gates

**Machine:** one GPU, CUDA 12.6, production build and fp64 build, as a validation run on a fresh checkout.

**Base case:** the M1-b case (gridN 100, dx 4 nm, vacuum background, design region 20 x 20 x 10 samples per
component centred in the total-field box, `eps_bounds [1, 2.25]`, rho seed 20261105, wavelengths 500 and 600 nm,
plane-wave forward run, `nmax` 3000 with the M1-b decay rule). The patch is a plane normal to +z, 21 x 21 H samples,
centred on the axis, 10 cells beyond the design region's +z face and inside the total-field box.

| gate | what | threshold |
| --- | --- | --- |
| H0 flux from E | in a vacuum plane-wave run, the patch flux computed from the region DFT (section 2) vs the incident intensity the solver uses to normalise its cross-sections, times the patch area. The implementation PR names that solver quantity and its file before the run | relative difference <= 1e-3 at both wavelengths. This is the first measurement, so the bound is inferred from the decay rule and the averaging, not measured. A run that misses the decay rule is VOID |
| G7 rung 2, fp64 | adjoint gradient of `J = P(500) + P(600)` vs central finite differences at 20 random design samples (seed above), h = 1e-3 | `max_c abs(g_adj - g_fd) / max_c abs(g_fd) <= 1e-3`. FD validity and scale checks as in G4, otherwise VOID |
| G7f rung 2, fp32 | fp32 adjoint gradient vs the fp64 finite differences of G7 (the rule of amendment 7a) | <= 1e-2 |
| G8 rung 3 | directional derivative along one random direction over all design samples, fp64, h = 1e-3 and 5e-4 | relative error <= 1e-3; FD validity as G7 |
| G9 teeth | each must turn G7 red: (a) sign of the discrete curl in the H reconstruction flipped (in J and in its `dJ/dE*`); (b) patch normal flipped in the adjoint amplitudes only; (c) `conj` dropped in the Poynting product; (d) gradient set to zero | each reported as bitten or not; G9 is red if any is not bitten |
| G10 rung 6, known optimum | variable `s` = uniform eps of the design region, `s` in [1, 4]; `J(s)` = the transmission ratio at 500 nm through the patch. Reference: 61 independent forward runs at `s` = 1.00, 1.05, ..., 4.00, the best sample refined by a parabola through it and its two neighbours, giving `s*`. Optimizer: L-BFGS-B on `s` from three starts drawn with seed 20261108 | every start ends with `abs(s - s*) <= 0.02` and `abs(J(s) - J(s*)) / abs(J(s*)) <= 1e-3`, in at most 30 forward + adjoint pairs. A reference whose best sample lies at an end of the range is VOID (no interior optimum to recover) |

Why no half-step-phase tooth: at the base case (dt 6.67e-18 s, 500 nm) a wrong half-step factor exp(i omega dt) changes
the real part of the Poynting product by about 1 - cos(omega dt) = 3e-4 (derived, not measured), below the 1e-3
tolerance, so it could not bite. This is the lesson of M1-b's tooth (c). The teeth above change J by order 1.

What H0 should see, derived for a plane wave along z on the lattice (the discrete dispersion makes the reconstructed
H equal E0 / eta0 exactly): the tangential E averaged onto the H plane carries cos(k~ dz / 2), so the patch flux is the
incident intensity times the area times cos(k~ dz / 2). At 4 nm and 500 nm that is about 1 - 3e-4. The host test checks
this factor to round-off; H0 then measures what the solver run adds (the finite-run term and the source).

The H0 and gradient checks use fixed seeds. Each stage reports its verdict as `[OK]`, `[FAIL]` or `[VOID]`. Section 6a gives the G10 and G10′ conditions.

## 6. Maintainer rulings (2026-11-08, before any implementation)

1. The anti-reflection-layer case moves from M1-c to M3 (`pbc`); the roadmap is updated in the same PR.
2. G10 uses the single-wavelength transmission ratio at 500 nm as written; a two-wavelength min-max objective comes
   with a later loop.
3. H0 keeps 1e-3. If it is red, the flux objective is stopped and reported, not re-tuned.

## 6a. Amendment G10′ and two implementation choices (2026-11-09)

The gate results are in PR #89 (validation runs, RTX 3060). They are summarised here because they changed this
note. The original rows stay registered; their results stay on record.

**Measured so far.** H0 OK on fp64 and fp32 (3.209e-4, tolerance 1e-3; run 42475059223). N0, G7 (2.389e-7), G7f
(5.641e-7), G8 (3.434e-8) and G9 (all four teeth bitten) OK in run 42557828694. G7f was VOID in the run before
(42555138862). G10 was VOID in run 42557839919.

**Implementation choice 1: the adjoint source window.** The adjoint sources need only the prescribed DFT at the
design frequencies, so their time window is free. With the forward pulse's window, the flux adjoint was still at
1.8e-8 of its peak energy after 192000 steps, which misses the decay rule. With a window four times wider it reached
8.3e-17 after 6000 steps, and lambda differed from an eight-times window by 3.4e-12 (report-only run 42478681723).
The grad and G10 stages use the 4x window (`Case.adjoint_window_scale = 4`). It was fixed before any gradient gate
ran. The default stays 1.0.

**Implementation choice 2: scaling the adjoint sources.** The flux adjoint's DFT amplitudes are at most 2.4e-24.
Unscaled, the fp32 run sat near energy 1e-58 and grew instead of decaying; this was G7f's VOID. Scaling the sources
by an exact power of two and dividing lambda back fixed it (report-only run 42556974359):

- the fp32 gradient came within 3.5e-7 of the fp64 one;
- the fp64 lambda was bitwise unchanged.

The grad and G10 stages use it (`Case.adjoint_normalize`). The default is off.

**G10 was VOID because the case has no interior optimum.** J(s) rises monotonically on [1, 4], from 1.000 to 1.056,
so the best reference sample is at the end. The design region is 80 nm wide, far below the wavelength.

Report-only sweeps (runs 42560745877 and 42562469255) tested four variants:

- the same geometry with s in [1, 16]: monotonic;
- a region 80 nm thick: monotonic;
- the patch on the incident side: monotonic;
- a near-1-D slab (variant D): an interior maximum at s = 3.0 (J = 3.325). Forward runs of 3000 steps missed the
  decay rule for s >= 1.5.

**G10′ (maintainer ruling, 2026-11-09).** G10 is replaced by G10′ for M1-c.
The amended gate uses the following settings.

- **Geometry: case D.** The design region is i 20..81, k 17..74, j 20..81 (248 x 232 x 248 nm). The same 21 x 21 patch
  sits 10 cells beyond the region's +z face: E planes 84 / 85, slab i 40..61, j 40..61.
- **Objective:** maximise J = P(s) / P(s = 1) at 500 nm, s in [1, 4].
- **Forward length:** chosen by the N0 rule. It doubles from 3000 until the s = 4 and s = 3 forward runs both end below
  1e-8. Every reference and loop run must meet the decay rule; otherwise the gate is VOID.
- **Unchanged from G10:** the 61-sample reference with the parabola for s*, L-BFGS-B from three starts (seed
  20261108), |s - s*| <= 0.02, relative J error <= 1e-3, at most 30 pairs, and the end-point VOID rule.

Variant D was chosen from report-only data. The gate run computes its own reference, and the optimizer had not been
run on D before the ruling.

## 7. Order of work

1. This note (doc PR). Gates are fixed when it is merged.
2. `python/femtowave/flux.py`: the H reconstruction and P. Host tests run in `.github/ci/design_checks.sh`: the
   discrete curl against an analytic plane wave on the Yee lattice, and reverse tests for each tooth of G9.
3. `adjoint.py`: the flux objective and its `dJ/dE*`. `optimize.py`: the loop.
4. Run the stage-specific scripts in sections 5 and 6a as validation runs.
