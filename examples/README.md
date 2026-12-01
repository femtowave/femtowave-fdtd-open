# Examples

The public, numbered folders are tutorials; `registered/` holds the recorded runs they call. Order, status and run ids: [docs/examples_index.md](../docs/examples_index.md).

## Registered runs (historical table)

| Example | What it simulates | Reference | Status and run ID | PR |
|---|---|---|---|---|
| 01 Mie sphere | Sphere extinction, scattering and absorption in vacuum | Analytic Mie solution | On main; passes, jobs 420 and 443 | README rewrite #110 |
| 13 Si strip waveguide | Silicon strip propagation in silica | Injection-mode consistency; S1 analytic slab-limit check added | Recorded run 44261130236; HPC job X2 (S1 and all W1–W5/E2 checks passed, 195 s on a Tesla V100) | #102 |
| 14 Periodic doped-Si cylinders | Array reflection, transmission and absorption | Independent RCWA code; full-band reference convergence unmeasured | v3 gates pass, HPC job PV12b; v1/v2 remain red; RCWA convergence self-check remains red | #103 |
| 15 Pillars on glass | Dielectric-pillar array reflection and transmission | Independent RCWA code; reference truncation spread unmeasured | v2 gates pass, run 44293434105 and HPC job PV17; v1 remains red | #104 |
| 16 Adjoint inverse design | Single-wavelength dielectric metalens analogue | Published designs: Chen et al., JOSA B 41, A161 (2024), problem 1; Christiansen & Sigmund, JOSA B 38, 496/510 (2021); not a benchmark reproduction | one-parameter quick setting recorded on the Example 4 page (job M04Q, 393 s and 392 s on an RTX 3060); pixel design not yet validated (issue #128) | tutorial `04_inverse_design` |
| 17 Metal nanosphere smoothing | Au and Ag sphere extinction with surface smoothing | Analytic Mie solution | Run 44443648105: Au passes; Ag v1 fails at dx 1 nm; overall fails. Ag v2 at dx 0.5 nm registered; no run ID supplied | Draft #106 |

Fix each acceptance tolerance before the run.  
Require a reverse test that must fail the relevant gate.  
Red stays red: retain failed registrations when recording subsequent results.
