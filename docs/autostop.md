# Automatic shutoff

<a id="8-the-automatic-shutoff---auto-shutoff-on-by-default"></a>

## Automatic shutoff settings

The driver parses `--auto-shutoff LEVEL` before scene dispatch and sets `FDTD_AUTO_SHUTOFF`. Only `openspace`
and `pbc` read that setting and can use it to stop early. `pbc-oblique` and `waveguide` run for their
configured `--steps` regardless of the setting.

### 1. Stopping rule

Every 100 steps (`every`), after the step, the solver sums E² over the three E components of every node in the region
enclosed by the absorbing layers (with two cells of margin on the low side of each CPML slab in open space, and all x and y positions on the z planes between the slabs in `pbc`). Call it S(n). The run stops at the first check after the source has ended at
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
| `pbc` | runs in the stream loop with the [periodic spectral stopping rule](manual.md#42-periodic-structure-normal-incidence---scene-pbc); the first of the two to trigger stops the run; `--auto-stop-enabled 0` turns both off (a fixed-length run, byte-identical to a run without these rules) |
| open space | Works with chunked DFT, supported x slabs and several devices. With chunked DFT, checks wait for the chunk end. |
| off automatically | `FDTD_RERUN_AT` (the rule's state is not part of the snapshot); `tools/verify.sh` and `tools/verify_accuracy.sh` set `FDTD_AUTO_SHUTOFF=0` (fixed-length MD5 and backend comparisons) |
| log | `[SHUTOFF] level … checked every … after step …` at the start; `[SHUTOFF] step N E2/peak …` every 1000 steps (`FDTD_AUTO_SHUTOFF_LOG=1`: every check); one summary line at the end, also written to `build_info.txt` (`auto_shutoff:`) |

The summary line is the one to read:

    [SHUTOFF] stopped at step 8400 of 30000: E^2 in the region fell to 9.1e-07 of its peak (level 1e-06)
    [SHUTOFF] nmax = 30000 reached with E^2 still at 3.2e-04 of its peak (level 1e-06): not decayed; raise nmax or check the structure

<a id="82-what-the-level-does-and-does-not-guarantee"></a>

### 2. Spectral accuracy

S indicates how much electric field remains in the grid. It omits constitutive weights, magnetic fields and energy stored in the materials. The threshold gives no bound on output error. Its weakness is a resonance: the peak of S is
set by the incident pulse crossing the grid, a high-Q structure keeps only a small part of that, so "1e-6 of the
peak" can still be a large part of what the resonance holds. The 1-D model (dielectric-mirror cavities,
`python3 tools/autostop_model.py shutoff_table`; transmission error against the end of the long run) measures it:

| mirror ε (Q grows with ε) | reference steps | level 1e-4: step, max\|ΔT\| | level 1e-5 | **level 1e-6 (default)** | periodic spectral rule, for comparison |
|---|---|---|---|---|---|
| 4 | 40000 | 1300, 4.2e-3 | 1400, 2.7e-3 | **1500, 6.6e-4** | 2400, 1.1e-7 |
| 9 | 40000 | 1900, 4.0e-2 | 2200, 1.2e-2 | **2600, 3.0e-3** | 4500, 3.9e-6 |
| 16 | 120000 | 2700, 6.2e-2 | 3300, 2.2e-2 | **4200, 4.0e-3** | 30400, 1.6e-7 |
| 25 | 300000 | 3400, 8.4e-2 | 5600, 7.6e-3 | **10500, 8.0e-5** | 100600, 7.1e-7 |

In these four cavities, shutoff at the default level occurred before the periodic spectral rule triggered, and the maximum transmission error stayed below 0.5 %. At 1e-5 the ε = 9 and 16 cavities showed errors of 1.2 % and 2.2 %. To check spectral convergence, compare with a longer run. See the [measured 3-D results](#5-measured-shutoff-accuracy-and-timing).

### 3. Host checks (`.github/ci/autostop_checks.sh`)

| Host model check | Result |
|---|---|
| Initial level, 1e-5 | max\|ΔT\| ≤ 3e-3 for ε = 4, 9, 16: **2 checks exceeded the limit** (ε 9: 1.2e-2, ε 16: 2.2e-2). The current default is 1e-6 |
| Current default, 1e-6 | ε = 4, 9, 16, 25 stop within their reference runs with max\|ΔT\| ≤ 5e-3; a lower level never stops earlier; no stop at or before t_clear; the 1e-6 error ≤ the 1e-5 error: **all met their limits** |

Plus the decision itself in C++ (`tests/unit/auto_shutoff_test.cc`, 21 checks: parsing, the t_clear guard, the stop
step at three levels, peak tracking, a non-finite sum, the summary text) and its reverse build (`-DFDTD_SHUTOFF_BUG=1`
removes the t_clear guard; 3 checks must fail).

<a id="84-gpu-comparison-criteria"></a>

### 4. GPU comparison criteria

The comparisons sample the fields at the end of each spectral chunk.

The comparisons use fp32. Fixed-length accuracy baselines use the same physical case with shutoff disabled.

| check | case | requirement |
|---|---|---|
| Disabled-shutoff baseline | the open-space and normal-incidence periodic validation cases with `--auto-shutoff 0` (`pbc` also with `--auto-stop-enabled 0`) | outputs byte-identical to the reference build; time per step ≤ 1.004 × the reference build |
| Paired timing | interleaved timing with shutoff disabled | warm-up pair, then 6 interleaved pairs reference and shutoff-capable builds (shutoff off), homogeneous-medium open-space case with gridN 140 and 1500 steps and the `pbc` default case 1500 steps: median with shutoff support ≤ 1.004 × reference median for each |
| dielectric sphere | Example 1 case a (dielectric sphere, 140³, 1 nm), default level | the run stops; max over the band of \|ΔQ_ext\|, \|ΔQ_sca\| against the 30000-step long run ≤ 1e-3 × max Q; the Mie comparison still passes its 3 % tolerance |
| Drude sphere | Example 1 case b (Drude sphere), default level | as dielectric sphere against the 150000-step long run; tolerances of the example unchanged |
| cylinder check | doped-silicon cylinders, dx 40 nm, with the thicker CPML described in the [cylinder comparison](../examples/registered/14_doped_si_cylinders/README.md), default level | the run stops; max over the band of \|ΔR\|, \|ΔT\| against a fixed-length run ≤ 1e-3 (the criterion named a 40000-step run; the measurement in section 5 used the 160000-step run as the reference); `compare.py` against RCWA unchanged in verdict |
| silver-film check | 20 nm silver film on a uniform 2 nm grid, default level | as cylinder check against its fixed-length run; the uniform 2 nm TMM comparison retains its verdict |
| Premature-stop control | reverse test: Drude sphere with `FDTD_AUTO_SHUTOFF=0.5` | the run stops at the first check after t_clear (the level is met trivially) and the Mie comparison must exceed its tolerances, as required to show that stopping early changes the result |
| Chunk-size check | dielectric sphere with `FDTD_C32_T=256` for the chunk-size check | Original criterion: stop in (dielectric sphere stop − 1024, dielectric sphere stop] and meet the decay level. |
| Periodic repeat | Periodic identity and stop-step check | Original criterion: match the cylinder stop step and reproduce the outputs of a fixed-length run at that step byte for byte. |

The results report step counts and wall time against the fixed lengths. The dielectric sphere, Drude sphere, doped-Si cylinder and silver film checks at level 1e-5 report the effect on accuracy without acceptance thresholds.

### 5. Measured shutoff accuracy and timing

Earlier measurements on an RTX 3060 (2026-11-21) use a build without shutoff support as the timing reference.

| check | result | measured |
|---|---|---|
| Disabled-shutoff baseline identity | Matched 4/4 | spectra byte-identical to the reference build with the shutoff off (open space scenes 3 and 1, `pbc` fixed-length and spectral-rule runs) |
| Disabled-shutoff baseline time per step | Inconclusive | single runs: 874 vs 1651 µs/step (scene 3), 2566 vs 3412 (scene 1); identical repeats of the shutoff-capable build spread 887–1651. Identical configurations varied by a factor of 1.3–1.9. See the paired timing below |
| dielectric sphere Example 1 a | Met the requirement | stop 7168 of 30000 (E²/peak 1.07e-8), **9.6 s vs 45.4 s**; max\|ΔQ_ext\| 2.7e-4, \|ΔQ_sca\| 4.0e-5 of max; Mie 3 % passes. Level 1e-5: the same stop (the interval is 1024 with the production chunked DFT) |
| Drude sphere Example 1 b | Met the requirement | stop 140288 of 150000 (9.69e-7), 288 s vs 367 s; 8.8e-5 / 4.8e-5; Mie tolerances pass. Level 1e-5: stop 112640, 2.3e-4 / 3.6e-4 |
| Doped-silicon cylinders | Missed the spectral target | stop 72624 of 160000 (9.96e-7), **302 s vs 640 s** in the earlier comparison. v0 stopped at 78300 in 528 s. Its full-length timing is unmeasured. Max\|ΔR\| 2.32e-3, \|ΔT\| 2.19e-3 against the 160000-step run (1e-3 limit). Level 1e-5: stop 19074 (85 s), 4.6e-3 / 5.5e-3. For comparison, the 1-D ε = 9 cavity gave 3.0e-3 at the same level. For scale, the configuration is 4.1 % from RCWA at this cell size across the PML thicknesses and run lengths tested |
| Premature-stop control | Original step bound missed. Final criterion met | Stopped at 7168, the first check after `t_clear = 6714` at the actual interval of 1024. The final criterion is `stop ≤ t_clear + interval`, with Mie discrepancies above tolerance. The original bound was `t_clear + 100`. The discrepancies were 26.8 % and 52.2 % |
| Step-by-step control | Met the requirement | Step-by-step control stopped at 7168 with E²/peak 1.07e-8, the same stop as the chunked dielectric-sphere run |
| Shorter-chunk check | Original step bound missed. Final criterion met | With `T = 256`, the stop was 6144, at the lower endpoint of the allowed interval [6144, 7168], and E²/peak = 3.7e-9 met the decay level |
| Periodic repeat | Byte identity matched; stopping step differed | The alternate schedule stopped at 78300 (9.45e-7). The tested default checked at intervals of 102 and stopped at 72624. The alternate run matched the fixed-length run at 78300 steps byte for byte. |

Six interleaved timing pairs met the 1.004 limit. The open-space medians were 826.5 and 825.3 µs/step for the reference and shutoff-capable builds, respectively (ratio 0.9986). The periodic medians were 1.622 and 1.616 s (ratio 0.9966).

At the default 1e-6 shutoff level, the doped-Si cylinder exceeds the 1e-3 spectral limit. The shorter-chunk criterion requires the decay level and a stop in the closed interval [dielectric sphere stop − 1024, dielectric sphere stop]. The periodic repeat meets the decay level and matches the fixed-length run byte for byte at the measured stop. Its stopping step differs from the default schedule as shown above.
