# Periodic array of doped-silicon cylinders, R, T, A against RCWA

A square array of doped-silicon cylinders in air, lit at normal incidence. Each unit cell holds one cylinder: radius 1.6 µm, height 2.4 µm (axis along the propagation direction z), period 7.0 µm. Doped silicon is a Drude material, ε(ω) = ε∞ − ωp² / (ω (ω + iγ)) with ε∞ = 11.68, ωp = 8.569993e13 rad/s and γ = 1.887530e13 rad/s (the same material as the [thin-film comparison](../02_thin_film_RTA/README.md)). The band is 20–40 THz (wavelength 7.5–15 µm), with 41 frequencies. The wavelength is longer than the period across the whole band, so only the zeroth diffraction order propagates. R and T are therefore the zeroth-order (plane-averaged) values that the periodic scene measures.

## Reference

The reference is `tools/rcwa2d.py`, a Fourier modal method (RCWA) for one patterned layer between air half-spaces, written for this example (normal-vector factorisation for the circle, stable S-matrix). It is independent of the FDTD code and shares only the Drude formula. `reference_rcwa_M15.dat` holds its spectrum with 15 harmonics per axis (31 × 31); the command that made it is in the file's header.

Its own checks (`python3 tools/rcwa2d.py selftest`):
- a uniform film against the exact Airy formula (1.6e-15);
- energy conservation without loss (6.4e-13);
- x/y symmetry (2.0e-14);
- two reverse tests that must fail, and do.

**Reference truncation.** The difference between 9 and 11 harmonics was 3.8e-3, exceeding the 2e-3 limit. A later diagnostic found that 13 / 15 / 17 harmonics give R = 0.54962 / 0.54903 / 0.54917 at 30 THz. This shows how sensitive the result is to truncation at 30 THz only. It is not an error bound over the full band (full-band convergence of the reference has not been measured).

## How it is checked

The tolerances were fixed before the first FDTD run. Use `run.sh validate` for the comparisons below and see section 1 for the quick setting’s wider bound.

| check | what | tolerance |
|---|---|---|
| 20 nm accuracy | dx 20 nm: max over the band of \|R − R_RCWA\| and \|T − T_RCWA\| | ≤ 1e-2 |
| Mesh improvement | the 20 nm accuracy error at dx 20 nm is smaller than at dx 40 nm | — |
| Doubled-damping control | reverse test: twice the damping must fail 20 nm accuracy | worst > 1e-2 |

A (= 1 − R − T on both sides) is reported without an acceptance threshold. The FDTD frequencies must equal the reference's to within 1e-6 THz; otherwise the comparison is inconclusive because it uses no interpolation.

**Measured on a V100 with distances fixed in µm.** Every comparison met its requirement.

| grid | max\|dR\| | max\|dT\| | max\|dA\| (reported) |
|---|---|---|---|
| dx 20 nm | 9.209e-3 | 9.126e-3 | 7.269e-3 |
| dx 40 nm | 4.069e-2 | 4.083e-2 | 8.130e-3 |

- **20 nm accuracy.** 9.209e-3 ≤ 1e-2 (OK, with little margin).
- **Mesh improvement.** 20 nm 9.2e-3 < 40 nm 4.1e-2 (OK).
- **Doubled-damping control.** twice the damping gives 4.367e-2, so it fails 20 nm accuracy as it must (OK).

This fixed-distance setting has yet to be measured on an RTX card.

**Initial fixed-step setting (RTX 3060, 951 s).** The accuracy and mesh improvement checks missed their targets. Both grids ran 40000 steps, so the 20 nm run covered only half the physical time (1.53 ps).
- 20 nm accuracy: 1.47e-1 (dR; dT 7.3e-2, dA 2.2e-1) against 1e-2.
- Mesh improvement: missed the target (20 nm worse than 40 nm, 4.6e-2).
- Doubled-damping control: exceeded the limit as expected (1.57e-1).

Inference, tested by increasing the step count: the 20 nm run was cut off before the cylinder resonances had decayed. The longer repeat changes only the step count and uses the same tolerances.

**Longer run with distances fixed in cells (V100, 822 s).** The accuracy and mesh improvement checks again missed their targets.
- 20 nm accuracy: 1.20e-1 (dR; dT 4.9e-2, dA 1.7e-1).
- Mesh improvement: missed the target (40 nm 4.6e-2).
- Doubled-damping control: exceeded the limit as expected (1.30e-1).

Equal run time changed the 20 nm error only from 0.147 to 0.120, so it did not remove most of the discrepancy (inference: truncation was not the main cause).

Inference, tested by fixing the physical distances: the run kept the CPML and the monitor distances in cells. At 20 nm everything along z was therefore half as far as at 40 nm (object to CPML 1.6 µm). Meanwhile the cylinders' evanescent first diffraction order decays over about 3 µm at 40 THz (analytic estimate: amplitude decay length 1/sqrt((2π/p)² − (2πf/c)²)), so its near field reaches the CPML. The fixed-distance setting keeps every length along z in µm on both grids (CPML 1.92 µm, object to monitor 4.48 µm, monitor to source 0.8 µm). The tolerances are unchanged.

### Limits of the check

- On the Yee grid, the cylinder’s curved edge is represented as a staircase. The resulting geometry error is a known limitation of the method. **Inference** — Staircasing contributes to the FDTD error. See [limitations §13](../../../docs/limitations.md#13-plasmonic-resonance-heights-linewidths-and-channel-balance-are-sensitive-to-the-grid). Mesh improvement checks that the total R/T difference shrinks from 40 nm to 20 nm; it does not isolate the staircase error or show convergence. Subpixel smoothing of dispersive materials is not available.
- This scene has normal incidence only; the oblique scene (`pbc-oblique`) has no dispersive materials.
- The Drude parameters are a model input, not fitted optical data.

## 1. Quick setting (default `run.sh`)

The default setting is one run:
- dx = dy = dz = 40 nm;
- CPML 192 cells (7.68 µm);
- the automatic shutoff at its default level, 1e-6 ([automatic shutoff](../../../docs/autostop.md#automatic-shutoff-settings)), with `--nmax 160000` as the upper limit; the periodic scene's spectral rule is switched off (`--spec-tol 0 --field-tol 0`) because on this structure its relative R/T change never settles (5e-3 to 6e-2 at step 72600 against its 5e-4 threshold).

```sh
examples/registered/14_doped_si_cylinders/run.sh          # quick setting: one run at dx 40 nm, then the comparison with RCWA
REGEN=1 examples/registered/14_doped_si_cylinders/run.sh  # also recompute the RCWA reference (CPU; its run time is not recorded here)
```

The simulation that `run.sh` starts:

```sh
bin/femtowave --scene pbc --radius-um 1.6 --height-um 2.4 --period-um 7.0 --eps-inf 11.68 --wp 8.569993e13 --gamma 1.887530e13 \
   --dx-nm 40 --dy-nm 40 --dz-nm 40 --pml-thickness 192 --src-from-pml 4 --src-to-mon 20 --mon-to-obj 112 \
   --fmin-thz 20 --fmax-thz 40 --nfreq 41 --nmax 160000 --auto-stop-enabled 1 --spec-tol 0 --field-tol 0
```

The quick grid is 175 × 175 × 720 cells. On an RTX 3060 running v0, the quick setting stopped at step 78,300
of 160,000 after 528 s and passed the quick bound at 0.04161 against 0.05.
In an earlier shutoff comparison that missed the spectral target, the run stopped
at step 72624 of 160000 with a field ratio of 9.96e-07 at the 1e-06 level.

**What you will see:**
- One `[SHUTOFF]` summary in the log and in `build_info.txt` (`auto_shutoff:`).
  It reports the stop reason, step count and field level for your run.
- `out/cylinders.png`: R, T and A against frequency, with the RCWA curves and the dx 40 nm FDTD points on them.
- The largest printed R and T differences against RCWA use a 5e-2 bound chosen after the initial 40 nm study measured 4.1 %. The 20 nm accuracy comparison uses its own tighter limit.

**Accuracy, stated plainly.** This setting is about 4 % off the reference, which is four times the 20 nm accuracy tolerance. It is for looking at the spectrum, not for quoting numbers.

* **Against RCWA: 4.1 %** (max abs R/T difference around 4.1e-2, largest near 33.5 THz). The discrepancy persisted across the tested CPML thicknesses (48, 96 and 192 cells) and run lengths (40000 and 80000 steps). **Inference:** spatial discretisation contributes to the residual; the separate CPML-bias and shutoff comparisons measure boundary and time-truncation sensitivity.
- **Against the fixed 160000-step run: 2e-3** (max\|dR\| 2.32e-3, max\|dT\| 2.19e-3). This is the truncation error of the shutoff at 1e-6 on this structure. The field in the array decays slowly (a resonant structure), and the shutoff level bounds the field left in the grid, not the spectrum. The two differences exceed the fixed 1e-3 shutoff target. The default level is 1e-6.

## 2. Validation settings (`run.sh validate`, `run.sh validate-v4`)

`validate-v4` is the name of the thick-CPML validation mode of `run.sh`.

The quick setting checks the wider 40 nm bound. The `validate` setting uses fixed physical distances with the thinner CPML, and its run-length convergence remains unestablished. The `validate-v4` setting adds a run-length comparison. Its validation results have not yet been measured.

```sh
examples/registered/14_doped_si_cylinders/run.sh validate   # three simulations; exit 0 when all three checks meet their requirements
```

This setting uses the thin CPML at both resolutions.
- dx 40 nm;
- dx 20 nm;
- the **reverse test** at dx 20 nm with twice the damping γ, a deliberately different material that must fail 20 nm accuracy.

All three runs are fixed-length (auto-stop off, 40000 × 40 / dx steps, so every grid covers the same 3.05 ps). Every length along z is the same in µm (CPML 1.92 µm).

**Measured on a V100:**
- run time: 2144 s for all three runs and the comparison;
- dx 20 nm: max\|dR\| 9.209e-3, max\|dT\| 9.126e-3 against RCWA;
- reverse test: 4.367e-2, failing as it must.
- The RTX run time remains unmeasured. Inference: the dx 20 nm run alone takes about 16 times as long as the dx 40 nm run (twice the cells per axis, twice the steps); not measured.

**Open points:**
- **The CPML is thin.** The 1.92 µm CPML in this setting is the "thin CPML" of section 3 at dx 40 nm (48 cells, R/T bias 8.6e-3). At dx 20 nm the same 1.92 µm is 96 cells; its bias there has not been measured. Inference: part of the 9.2e-3 at dx 20 nm may come from the PML, and 20 nm accuracy passes with little margin. A dx 20 nm run with the 7.68 µm CPML of the quick setting uses the thicker CPML setting below (`run.sh validate-v4`), with time and accuracy still unmeasured.
- **A lower shutoff level instead of the fixed length:** for example `--auto-shutoff 1e-7` (steps, time and truncation error remain unmeasured). Do not use a higher level (section 3).

**Run length, measured afterwards (V100, fp32, dx 40 nm, the example's settings, report only).** R_P and
T_P after N steps against a 400000-step run, max over the band of the difference divided by the largest value:
10000: 6.4e-2, 20000: 2.0e-2, 40000 (the example): 1.4e-2, 60000: 9.1e-3, 80000: 1.1e-2, 120000: 8.0e-3,
160000: 1.7e-2. The spectra still change at the 1e-2 level after 160000 steps, and the field energy between the CPML
slabs stays near 2e-4 of its peak instead of decaying. So the 40000-step spectra still exceed the 1e-2 relative convergence threshold,
and the 400000-step run is not shown to be converged either. The cause is not known. Inference, untested: a very slowly
decaying or non-decaying field component that still reaches the R/T monitors.

### Thicker-CPML validation (`run.sh validate-v4`)

The thin-CPML setting did not establish run-length convergence. Its field energy is still 3.4e-4 of its peak
after 320000 steps, and R, T keep changing at the 1e-2 level. With a
7.68 µm CPML (192 cells at 40 nm) the energy at 320000 steps is 3.6e-7, and the thin-CPML setting's converged R, T differ from
the thick-CPML ones by 8.6e-3. The earlier checks met their limits on the thin-CPML setup despite this run-length sensitivity.

This setting uses a 7.68 µm CPML on both grids (192 cells at 40 nm, 384 at 20 nm), and the physical time
is 12.2 ps (160000 steps at 40 nm, 320000 at 20 nm). Geometry, material, band, reference and the three earlier comparisons retain their settings and tolerances. The additional check measures run-length sensitivity.

| check | what | tolerance |
|---|---|---|
| Run-length sensitivity | run length: dx 40 nm, max over the band of \|R(N) − R(2N)\| and \|T(N) − T(2N)\|, N = 160000 | ≤ 1e-3 |

An earlier comparison at 40 nm with the thicker CPML measured a maximum difference of 2.7e-3 between 80000 and 320000 steps. The comparison between 160000 and 320000 steps and the three thicker-CPML validation comparisons have not yet been measured.

The quick setting uses the same 7.68 µm CPML. The shutoff comparison measured 2.3e-3 against
the 160000-step run.

## 3. Settings that go wrong (measured)

| setting | what you observe | number |
|---|---|---|
| thin CPML: 48 cells (1.92 µm) at dx 40 nm | the stored-energy decay stops falling and plateaus; the run does not converge, and its converged R/T are shifted against the thick-PML setting | plateau 3.4e-4 of the peak (192 cells: 3.6e-7); R/T bias 8.6e-3 |
| shutoff `--auto-shutoff 1e-5` on this structure | the run stops early, and the spectrum differs visibly from the long run because the resonances have not decayed | stop at step 19074, 85 s; max\|dR\| 4.58e-3, max\|dT\| 5.53e-3 against the 160000-step run (1e-6: 2.32e-3 / 2.19e-3) |
| dx 40 nm itself | R/T differ from RCWA by about 4 %, largest near 33.5 THz, across the tested PML thicknesses and run lengths | 4.1e-2 (4.083e-2 to 4.161e-2 over CPML 48 / 96 / 192 cells and 40000 / 80000 steps) |
| graded z (80 → 40 nm, Nz 405) instead of uniform 40 nm | the result barely changes and neither does the run time: the step count is set by the smallest cell | 562 s vs 605 s (7 % saved) at 160000 steps; max\|dR\|, \|dT\| between the two 7.1e-4 |

## Verdict

- **Good:** the example is checked against an independent RCWA reference using limits set before the first run. The 20 nm fixed-distance setting meets them. Both earlier settings missed the accuracy and mesh improvement targets.
- **Bad:** the default quick setting is 4.1 % off that reference (four times the example's own 1e-2 tolerance), and the dx 20 nm pass has little margin on a CPML that measured as too thin at dx 40 nm.
