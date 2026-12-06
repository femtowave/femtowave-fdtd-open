# Validation results

What has been compared against what, and what the comparison does *not* establish.

> **Read this first.** Every agreement below means *the code is self-consistent with the
> ε(ω) it was given, or consistent with an independent implementation of the same model*.
> None of it is a comparison against measured optical constants — see
> [`limitations.md`](limitations.md) §1.

All numbers below were measured on one device (RTX 3060) unless stated otherwise.

---

## Against independent analytic / semi-analytic references

| scene | case | reference | result |
|---|---|---|---|
| open-space | vacuum, dielectric sphere, Drude sphere, and a deliberately wrong build | Mie (`scattnlay`) | convergence order **1.19** in `dx` (fp64) |
| open-space | total extinction ∫Qext, seven solid spheres | Mie | **+1.9% … +4.3%**, first-order convergent |
| open-space | scattered/absorbed **split** | Mie | ⚠ **half-order, peak non-monotonic** — see limitations §2 |
| open-space | core–shell, 60 cells per radius | `scattnlay` | peak **−0.16%** |
| periodic | lossless ε=4 slab | transfer matrix | max&#124;R+T−1&#124; **9.6e-6** |
| periodic | Ag 5-pole CCPR slab (fp32) | TMM + Yee discretisation | max&#124;ΔR&#124; **9.3e-3** |
| periodic | doped-Si slab, 30 nm Ag film | TMM + Yee discretisation | pass |
| reference data | all 12 reference CSVs | `scattnlay`, two independent derivations | **12/12** pass (an older reference calculation, no longer used, disagreed on 3 of 3) |
| periodic | Drude slab, dx = 20 nm and 40 nm | transfer matrix, written from scratch | max&#124;ΔR&#124; **9.34e-04** / 3.77e-03, max&#124;ΔT&#124; **9.69e-04** / 3.76e-03 |
| periodic | Drude slab 2.4 µm, dx = 20 nm, CCPR | transfer matrix, written from scratch | fp32 max&#124;ΔR&#124; **9.50e-4**, max&#124;ΔT&#124; **9.80e-4**; fp64 9.51e-4 / 9.46e-4 (≤ 2e-3); 40/20 nm ratio **3.98 / 3.98**; 80 nm reverse test 1.52e-2 |
| periodic | Drude + Lorentz slab (synthetic, `si_lorentz.json`), CCPR multi-pole update | transfer matrix, ε from the same poles | fp32 5.04e-4 / 4.81e-4, fp64 5.01e-4 / 4.99e-4 (≤ 2e-3); judged against Drude-only TMM: 0.39 / 0.57 (the pole matters) |
| periodic | fp32 vs fp64, same Drude slab | the other precision | max&#124;ΔR&#124; 4.6e-5, max&#124;ΔT&#124; **1.3e-4 — fails its 1e-4 line** (limitations §15) |
| open-space and periodic | **discrete permittivity of the dispersive update** (host): the per-cell recurrence of the open-space and periodic scenes re-typed and driven harmonically, six materials, fp64 and fp32 | the Tustin map eps(w^), w^ = (2/dt) tan(w dt/2), of the JSON eps(w) | fp64 agreement at round-off (7.4e-13 against the analytic eps of the stored coefficients; open space vs PBC 5.1e-13); eps_d - eps_c second order in dt (observed 2.000-2.007); four reverse builds fail |
| periodic | the same slabs **re-analysed offline** against the exact lattice transfer matrix with eps_d (using the existing GPU measurements) | discrete TMM (`tools/o4gate.py` recurrence) with the Tustin eps_d | predicted distance to the continuous TMM: Drude 9.444e-4 / 9.401e-4 (recorded fp64 9.51e-4 / 9.46e-4), Drude+Lorentz 5.009e-4 / 4.982e-4 (recorded 5.01e-4 / 4.99e-4): the recorded errors are the discretisation itself |
| open-space | dielectric sphere r = 40 nm, earlier measurement (the 1 nm structure-file comparison follows below) | Mie, written from scratch | max&#124;ΔEXT&#124;/max **1.41%**, max&#124;ΔSCA&#124;/max **0.65%** |
| open-space | Drude sphere r = 40 nm, earlier measurement (the 1 nm structure-file comparison follows below) | Mie, written from scratch | 5.12% / 10.21%; **resonance position matches exactly at 410.2 nm** |
| open-space | structure-file comparison, 1 nm cells, 50 wavelengths (RTX 3060, 2026-10-31): dielectric sphere / Drude sphere / core-shell (glass core 25 nm, Drude shell 40 nm) | Mie (`tools/mie.py`); coated sphere (`tools/mie_coated.py`) | max&#124;ΔEXT&#124;/max, max&#124;ΔSCA&#124;/max: 0.0225% / 0.0214%; 4.9774% / 10.9610%; **core-shell 20.8586% / 35.2816%**, exceeding the 10.2% / 21.1% limits |
| open-space | the same core-shell at 0.5 nm cells, 50 wavelengths (RTX 3070) | coated sphere | 9.9310% / 18.4523%, within 10.2% / 21.1%. Refinement lowered both errors for the core-shell and solid Drude control. Inference — interface staircasing contributes to these discrepancies. Changing grid spacing also changes other discretization errors, so the runs cannot isolate the staircasing contribution. At 1 nm, increasing from 50 to 200 wavelengths multiplied the sampled EXT / SCA discrepancies by **1.38 / 1.25** for the core-shell and **2.95 / 2.41** for the solid Drude sphere. The tabulated discrepancies apply to 50 wavelengths. |

On the Yee grid, each curved sphere interface is represented as a staircase. The resulting geometry error is a known limitation of the method.
Body-fitted finite element and discontinuous Galerkin methods represent the curved surface directly. See [limitations §13](limitations.md#13-plasmonic-resonance-heights-linewidths-and-channel-balance-are-sensitive-to-the-grid).

**The slab pair is the strongest external evidence here**: doubling the cell size multiplies
the error by **4.04** (R) and **3.88** (T) — second-order convergence, measured against an
analytic solution rather than against another numerical one. The reference implementations
were self-tested first (Mie reproduces the Bohren–Huffman textbook value `Qsca = 3.1050` at
`m = 1.55, x = 5.213`, and the Rayleigh limit to four digits) before being trusted to judge
anything.

⚠ `R + T + A − 1 = 1.1e-16` in these runs is **not** an energy-conservation check. `A` is
derived as `1 − R − T`, so that identity holds by construction and has no diagnostic value.

## Cross-checks between independent paths inside the code

| what | against | result |
|---|---|---|
| independent scattered-flux box | `EXT − ABSX` | **1.19e-03** |
| near-to-far-field `Q_NTFF` (dielectric) | outer-box and derived values | three-way reconciliation; legacy residual explained by a measured 1/L law = the legacy flux-box edge weight (limitations §20); with the default weight 1/2, Q_NTFF vs QSCA2 <= 8.6e-5 and box-size spread 1.1e-4 |
| NTFF angular distribution (dielectric) | `scattnlay` S1/S2 | shape RMS **~1e-4** |
| chunked GEMM DFT backend | running DFT (same accumulators) | 8 of 8, see the table below |
| geometry predicate, shared header vs original | every sample point of the actual grid | **122,487,750 points, 0 disagreements** |

<a id="the-chunked-dft-backends-accuracy-gate"></a>

### Accuracy of the chunked DFT backend

Criterion fixed before measuring: `max|C − B| ≤ 1e-6`, where `B`
is the running DFT under the production defaults and `C` is the chunked backend. Absolute,
not relative — a relative criterion is dominated by the cancellation in `ABS` on a low-loss
dielectric, and it is undefined on vacuum, where every column is rounding noise.

| case | fp64 GEMM | fp32 GEMM | criterion |
|---|---|---|---|
| dielectric, r = 40 nm | 9.803790e-15 | 3.722477e-08 | `max\|C−B\| ≤ 1e-6` |
| Drude, truncated | 8.659740e-15 | 5.330920e-08 | same |
| Drude, 150,000 steps | 1.893624e-14 | 5.317563e-08 | same |
| vacuum | 1.177797e-07 | 1.176912e-06 | **`D_null ≤ 1e-5`** (absolute-zero test) |

* **The vacuum row uses a different ruler**, and that has to be said whenever "8 of 8" is
  quoted. On vacuum there is no scatterer, so a *relative* criterion has no denominator
  worth dividing by; an *absolute* zero test does have meaning there, and a deliberately shifted DFT kernel increased the vacuum difference by **115x**.
* **The error does not grow with run length.** fp32 GEMM gives 5.330920e-08 at 30,000 steps
  and 5.317563e-08 at 150,000. Five times the length, no change, because the accumulation
  depth in that path is the chunk length, not the step count. Both precisions show it.
* **The table reports absolute differences.** For the dielectric case, the relative criterion
  gives a value about 800 times larger. The `ABS` column is about 1/312 of the `EXT` column,
  so normalizing by absorption magnifies the relative difference.

## Regression protection

| scene | how |
|---|---|
| open-space | four stored reference cases, **bit-identical**, fast and full tiers |
| periodic | two output files, **bit-identical** to a named reference build, plus an interleaved timing comparison |

---

## What these do *not* establish

* **Nothing about agreement with experiment.** See limitations §1.
* **Coverage is specific to each check.** The original regression cases did not exercise
  the complex-pole branch, fp32 inner GEMM or the chunked backend in the default profile.
  See the separate comparisons in [limitations §6](limitations.md#6-paths-that-were-never-executed-and-where-they-stand-now).
* **Auxiliary-line terminations need a separate check.** The short regression runs do not
  reach the far absorber. [Limitations §3](limitations.md#3-the-1-d-auxiliary-incident-lines-absorbing-terminations-now-exercised-by-a-test-hook) shows the long-run test.
* **The NTFF result for a metallic sphere is not validated.** No valid measurement exists yet;
  a grid sweep is needed.
* **The accuracy of the spectra at the sampling density used by the stored reference cases is itself
  marginal** for the narrowest resonance tested (~0.5 points per linewidth). That is a
  property of the baseline, not of any refactoring, and it is why a much higher frequency
  count is the target for the chunked DFT backend.
