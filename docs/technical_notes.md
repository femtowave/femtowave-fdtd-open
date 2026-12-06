# femtowave — technical notes

The CUDA FDTD solver provides four scenes in both fp32 and fp64.

| scene | boundaries | source | monitors |
|---|---|---|---|
| `pbc` | periodic in *x*,*y* + CPML in *z* | plane wave along +z | plane-averaged R/T spectra |
| `pbc-oblique` | Bloch-periodic in *x*,*y* (fixed k_par) + CPML in *z* | current sheet, oblique, s or p | plane-integrated R/T, all diffraction orders |
| `openspace` | six-face CPML | TF/SF box, normal or oblique | flux box + near-to-far-field |
| `waveguide` | six-face CPML | guided mode along +z | plane flux and forward/backward mode amplitudes |

Normal and oblique incidence exist in both geometries: open space through `FDTD_INCIDENT_DIR` (discrete plane wave),
periodic structures through `--scene pbc-oblique` (dielectric only; see [`docs/pbc_oblique.md`](pbc_oblique.md)).

### Coordinates

Every scene uses the same convention: **light travels along +z and the electric field points along x**, unless you say
otherwise with `--direction` (±x, ±y, ±z) and `--polarization` (x, y, z; for `pbc` and `openspace`). Periodic
structures repeat in the plane perpendicular to the propagation direction (x–y by default). The periodic solver is
written in exactly this textbook frame (+z, E along x, H along y), so a default `pbc` run needs no conversion at all.
For supported orientations, the coordinate mapping (`src/frame.hpp`) rotates inputs into the solver frame and field maps back; any axis-aligned direction runs at the same speed and scalar
results (R, T, cross-sections) are unchanged by the choice (checked bit for bit).

---

## Status

**v0 (current)** provides open-space scattering, with periodic, oblique and [waveguide](waveguide.md) scenes available as previews. **v1 (planned January 2027)** is intended to release these scenes fully and add temporal blocking.

The binaries are `bin/femtowave` (fp32) and `bin/femtowave_fp64`. The periodic and open-space scenes support dispersive materials and can split one grid across GPUs on the same node. The slab identity tests reproduced the single-domain output bit for bit for the files covered
(see *Domain decomposition and multi-GPU* below). The recorded RTX 3060 validation passed all 29 checks
for its test configuration.

**Measured fp32 throughput on one RTX 3060 (170 W):** periodic scene **3820 MCUPS** (40.7 M cells, kernel time,
step 10645.5 us, with the sm_86 default `FDTD_PBC_HOIST_H`; 3619 MCUPS without it), open-space scene
about 1970 MCUPS (dielectric) and 1490 (Drude) including the DFT. How these were measured: *Measured
performance* below.

**Start with the [user manual](manual.md) and the [examples](../examples/)** (Mie scattering; thin-film R/T/A).

The built-in single-pole Drude silver model serves as a test material. For comparisons with
measured spectra, use a fitted pole-residue file with a documented wavelength band and fit errors.
See the [material guide](materials.md) for the shipped fits and [limitations](limitations.md#1-the-built-in-default-material-is-a-single-pole-drude-use-a-fitted-pole-residue-file-for-real-metals)
for the scope of the built-in model.

---

## Build

Requires CUDA (developed against 12.6) and a C++17 host compiler. cuBLAS is used by the
chunked DFT backend.

**The production binary (`bin/femtowave`) defaults to the fastest DFT backend that passes the
accuracy check: chunked DFT, chunk length T = 1024 when its buffers fit in a quarter of free GPU
memory, with compensated (float-float) accumulation (vacuum null 1.3e-7 against
7.2e-6 with the earlier fp32 SGEMM sums, 1.05x end to end; `FDTD_C32_ACC=0` restores SGEMM).** This holds for every feature, including oblique incidence
(`FDTD_INCIDENT_DIR`), CUDA Graph (`FDTD_GRAPH=1`) and save/restore (`FDTD_RERUN_AT`).
`FDTD_DFT_BACKEND=running` selects the running DFT; `FDTD_C32_T` overrides T. The build refuses to
compile a production binary without `-DFDTD_C32_FP32` (the chunked GEMM would silently run in
fp64). Verification measured `max|chunked − running| ≤ 1e-6` (1.9e-7 dielectric,
1.2e-7 truncated Drude, 8.1e-8 oblique), and the tested execution paths (Graph, rerun, Graph + rerun,
oblique + Graph / rerun) **bit-identical** to the plain run, each with a reverse test that bites.
The acceptance tools compile without the production macros, so the reference outputs are unchanged.

```sh
./tools/build_v1.sh            # writes bin/femtowave (fp32), bin/femtowave_fp64, bin/femtowave_fp64_open
CUDA=/usr/local/cuda-12.6 ARCH=-arch=sm_86 ./tools/build_v1.sh   # override
```

`FDTD_PBC_EXTRA` sets the periodic-kernel flags of the production build: `-DFDTD_PBC_HOIST_H -DFDTD_PBC_STCS
-DFDTD_PBC_MATPACK` (H loads issued with the E loads with the original FMA fusion pinned by `__fmaf_rn`, streaming E
stores, packed material ids). Bit-identical and 6 % faster on a Tesla V100, so the script makes
them the **default for `ARCH=-arch=sm_70`**. On the RTX 3060 (`sm_86`) the default is `-DFDTD_PBC_HOIST_H` alone: bit-identical
(five periodic pair cases and both PBC reference outputs) and 0.9456 of the unflagged step time, while STCS adds nothing
(0.9454 with both) and MATPACK alone is slower (1.0304) on that card. Every other architecture keeps an empty
default until its own performance check has been measured. An explicit
`FDTD_PBC_EXTRA` (empty or not) always wins; `build_info.txt` records the result as `pbc_kernel_flags:`.

Two things about the build are **not** stylistic choices, and the script says so in its header:

1. **The open-space and periodic scenes are compiled as separate translation units and linked.**
   Compiling both into one TU is bit-identical but costs the periodic scene **+4.6%**
   wall time. Merging the TUs again will fail the performance check.
2. **Precision is a compile-time axis orthogonal to the scene.** `real_t` is one shared
   type, so each precision is its own executable:

   | binary | precision | scenes | use |
   |---|---|---|---|
   | `bin/femtowave` | fp32 fields | pbc + pbc-oblique + openspace + waveguide | production |
   | `bin/femtowave_fp64` | fp64 | pbc + pbc-oblique + openspace + waveguide | verification, reference runs |
   | `bin/femtowave_fp64_open` | fp64 | openspace only | the name the open-space acceptance tools use; bit-identical to `femtowave_fp64 --scene openspace` |

   An analytic transfer-matrix solution checks the periodic scene in both precisions (`tools/run_acceptance.sh pbc-tmm`). The fp32 outputs also matched the earlier fp32-only build byte for byte.

## Run

```sh
bin/femtowave --scene pbc        --dx-nm 20 --dy-nm 20 --dz-nm 20 --pml-thickness 24 \
                            --src-from-pml 4 --src-to-mon 20 --mon-to-obj 56 \
                            --nfreq 500 --nmax 500 --output-dir out/
bin/femtowave --scene openspace  <nmax> <material> <gridN> <nfreq> <radius_nm>
bin/femtowave --scene pbc-oblique --nx 2 --ny 2 --nz 400 --layer 199.5 224.5 2.25 --taper 0.5 \
                            --deg 30 --pol s --steps 16000 --out slab_s30.dat      # cell units, see docs/pbc_oblique.md
bin/femtowave_fp64 --scene pbc|pbc-oblique|openspace|waveguide ...  # same arguments, fp64
bin/femtowave --scene pbc --direction -x --polarization y ...  # any axis-aligned direction / polarisation
```

Dispersive material in the periodic scene: the built-in Drude (`--n-cm3`, or `--wp` / `--gamma`), or
`--material-json <file>` with the same JSON files the open-space scene reads (`drude` or `pole_residue`).
`--disp plrc` selects the earlier PLRC dispersion scheme (see [Materials](#materials)).

An unrecognised `--scene` exits non-zero rather than silently picking one.

---

## What is checked, and how

The four comparison tools in `tools/` use thresholds fixed before the run.

| tool | scene | what it asserts |
|---|---|---|
| `verify.sh` | open-space | four reference outputs **bit-identical**, plus a performance check |
| `verify_pbc.sh` | periodic | two output files **bit-identical** to the reference build, plus a performance check |
| `verify_accuracy.sh` | open-space | chunked DFT (DGEMM and SGEMM) against the running DFT of the same build, **absolute** difference ≤ 1e-6 |
| `verify_pbc_tmm.sh` | periodic | a 2.4 µm Drude slab against an **analytic** transfer-matrix solution, fp32 and fp64: max\|ΔR\|, max\|ΔT\| ≤ 2e-3 at 20 nm, and a coarse 80 nm grid that must fail |

**Bit-identical, not "close".** Every refactoring step in this repository's history was
required to reproduce the previous build's output byte for byte. A step that changes
numbers is a separate, separately argued change.

**The speed ruler is itself verified.** `verify_pbc.sh` uses a minimum-of-N estimator over
interleaved A/B rounds, because timing interference is one-sided. The number of rounds
(9) was calibrated by resampling, giving a measured noise floor of **0.63%**; the
acceptance threshold is 3.5%. The tool passes three checks of its own:

* a same-build control — the same source compared against itself must not register a difference;
* a deliberately altered output check — a deliberately different build must be rejected;
* a deliberate slowdown check — a deliberately slowed build must be rejected.

A checker that has never been shown to fail is not evidence.

The 0.63% noise floor applies to the 9-round comparison on the machine tested. A separate 4-round comparison with about 12 s of fixed start-up cost showed 2.3–4.0% round-to-round spread at each endpoint. An apparent slowdown of 1.88% was inconclusive. To measure the noise floor for a timing comparison, run the same binary under both labels and use the spread measured in that run.

For this periodic timing procedure, use runs at least 10 times the default length and set `verify_pbc.sh --min-run-ms` accordingly. See [`docs/methodology.md`](methodology.md) for the full protocol and
[`docs/validation.md`](validation.md) for what has actually been compared against
independent references.

---

## Materials

Dispersive materials are described as JSON (`materials/`): a single-pole Drude file and several
pole-residue (CCPR) fits ([materials](materials.md) lists them); two silver files are different fits to the same
measurement, so the spread can be reported. The solver reads them via `FDTD_MATERIAL_JSON`.
Supplying a file is **additive** — the built-in default and the reference outputs are untouched,
which is tested rather than assumed.

`tools/check_material_json.py` validates a file before it reaches the solver: sign
convention, pole passivity, the CFL limit implied by `eps_inf`, and a set of anchors it
must reproduce from the project record before it is trusted to judge anything.
`--selftest` runs that last part alone.

Read [`docs/materials.md`](materials.md) before adding a material. Two things there
will bite otherwise: the published pole-residue convention has the **opposite sign** of
`Im(eps)` to the one this solver uses, and a fit whose `eps_inf` comes out **below 1**
(gold, here) has a CFL limit **stricter than vacuum**.

⚠ The complex-pole path agrees with an independent Mie calculation to 6.61% in extinction
and 11.97% in scattering against tolerances fixed in advance — **on a 50-point comparison,
for one material, one radius and one grid**. At 500 frequency points the same comparison
gives 12.88% and 25.40%, which those tolerances would fail; the metric under-reports at
coarse sampling. Absorption is not an independent measurement (`ABS = EXT - SCA`), and the
solver places its extinction and scattering resonances 9.81 nm apart where Mie places them
0.26 nm apart. See the last section of that document before relying on any of it.

### Dispersion in the periodic scene

The periodic scene uses the same dispersion scheme as the open-space scene: complex-conjugate pole-residue
(CCPR) with the trapezoidal (Tustin) update and the same coefficient formulas, and the same material JSON reader.
The periodic scene also supports piecewise-linear recursive convolution (PLRC). A pole at `a = 0` (the second half of a Drude term)
has `alpha = 1` exactly, so its state never feeds back into the field update and is not stored; a Drude material is
therefore **one** real state per cell, the same memory and the same fused kernel as PLRC, with different
coefficients (measured wall time CCPR / PLRC = 0.997). Several poles, or complex poles, use a second
instantiation of the kernel with extra state arrays.

The dispersion checks use the following tolerances, fixed before the run.

| case | fp32 | fp64 |
|---|---|---|
| Drude slab 2.4 µm vs analytic TMM, dx = 20 nm (≤ 2e-3) | 9.50e-4 / 9.80e-4 | 9.51e-4 / 9.46e-4 |
| Drude + Lorentz slab (synthetic `materials/si_lorentz.json`) vs TMM from the same poles (≤ 2e-3) | 5.04e-4 / 4.81e-4 | 5.01e-4 / 4.99e-4 |
| error ratio 40 nm / 20 nm (window [3, 5]) | — | 3.98 / 3.98 |
| reverse test: 80 nm grid must exceed 2e-3 | — | 1.52e-2 (Drude), 8.3e-3 (Lorentz) |
| reverse test: the Lorentz run judged against a Drude-only TMM | — | 0.39 / 0.57 |

(pairs are max\|ΔR\| / max\|ΔT\| over 500 frequencies, 20–40 THz.) The JSON Drude, the same Drude written as
two poles, and the multi-pole kernel forced onto a Drude material all reproduce the built-in run **bit for bit**.
CCPR and PLRC agree to 1e-6 (the print precision) on the slab. With `--disp plrc`, the run matches the PLRC reference outputs bit for bit (`tools/run_acceptance.sh pbc-plrc`).

fp32 against fp64 on the same slab: max\|ΔT\| = 1.3e-4 with the old running R/T DFT (both
exceeding the 1e-4 limit). The cause was the fp32 running DFT; with the chunked DFT (exact double
phase, double accumulators, the production default ) it is **2.4e-5**. Both precisions are inside the
2e-3 TMM tolerance. See `docs/limitations.md` §15.

---

## Boundary configurations

Face kinds are named in `src/boundary_policy.hpp`
(`CPML`, `Periodic`, `Bloch`, `PEC`, `PMC`) and each of the six faces carries one.
**They are a compile-time property, not a per-step branch**, and that is a measured
constraint rather than a style choice: a kernel-launch census found **0 of 70 launches
carrying `psi_` state** — CPML is *fused inside the field-update kernels*, and the
periodic wrap is fused the same way (`if (i == Nx) Hz[idx3(0,j,k,...)] = hz_new;` sits
inside the H update). That fusion is a large part of why the periodic scene reaches ~81%
of this card's achievable bandwidth. Turning face kind into a runtime `if` would unfuse
those kernels and fail the performance check.

So this solver does not offer a free six-face dropdown. It offers **a table of
configurations that are compiled and verified**, and it rejects anything else loudly:

Coordinates below are the user's (light along +z, E along x by default; see *Coordinates* above).

| selector | x-lo / x-hi | y-lo / y-hi | z-lo / z-hi | status |
|---|---|---|---|---|
| `--scene openspace` | CPML | CPML | CPML | verified, reference outputs bit-identical |
| `--scene pbc` | Periodic | Periodic | CPML | verified, reference outputs bit-identical |
| `--scene pbc-oblique` | Bloch | Bloch | CPML | fp32 verified against the discrete TMM, fp64 equal to a CPU build to 1e-13; dielectric only; separate solver, not a face kind of `--scene pbc` |
| `--scene pbc --layout substrate` | Periodic | Periodic | CPML | verified |
| `--scene pbc --layout substrate --mirror 1` | PEC (planes normal to E) | PMC (planes normal to H) | CPML | normal incidence, mirror-symmetric particles only |
| `--scene openspace` + `FDTD_SYM_X=1` | PEC plane through the scatterer centre (normal to E) / CPML | CPML | CPML | verified with normal incidence, scatterer symmetric in x; QSCA2 and far field allowed; no oblique incidence or volume monitor |
| `--scene openspace` + `FDTD_SYM_Y=1` | CPML | PMC plane through the scatterer centre (normal to H) / CPML | CPML | verified under the same conditions (symmetric in y); combinable with `FDTD_SYM_X=1` |
| other polarisations / oblique incidence with symmetry, volume monitor with symmetry | — | — | — | **not implemented** (refused at start-up) |

An unrecognised selector exits non-zero.

**Oblique incidence is a separate question from Bloch.** The open-space scene has a discrete-plane-wave TF/SF
injection (`FDTD_INCIDENT_DIR=mx,my,mz`, `FDTD_INCIDENT_POL`): the incident field is an exact solution of the discrete
update equations (integer direction vectors), verified against the normal-incidence path, a leakage probe and
reverse tests. Bloch-periodic oblique incidence for periodic structures is `--scene pbc-oblique`, a
separate complex-field solver linked into the same program ([`docs/pbc_oblique.md`](pbc_oblique.md)).

The open-space symmetry planes (`FDTD_SYM_X=1`, PEC; `FDTD_SYM_Y=1`, PMC; user frame) were checked against a full domain at a relative tolerance of 1e-3 on EXT
and SCA (fp64, judged on EXT and SCA: x 1.67e-5, z 1.35e-4, x+z 1.23e-4; Drude x 9.9e-5, z 3.7e-5), QSCA2 with symmetry 1.4e-5 to 3.5e-5, far field with symmetry (image currents on the half surface; cut rows and
the solid-angle Q_sca) 2.9e-5 to 5.8e-5, a vacuum
null, an energy-residual bound, reverse tests that bite, and — for the default path — bit-identity with the flags off.
Wall-time ratio against the full domain: x alone 0.56; x + z 0.397 when first measured, which
missed the < 0.35 target fixed before the run. A later measurement with a different block shape gave 0.318 (12.99 s vs 40.84 s). Not 0.25: the fixed costs and the DFT do not scale with the domain.

---

## Measured performance

Every number below was measured on one machine under one protocol. **The conditions are
part of the number**; quote a value only together with its row's conditions.

```
card            RTX 3060 (GA106, sm_86, 12 GB)      CUDA 12.6
power           enforced.power.limit = 170 W, asserted at the start of every run
fields          fp32 (-DFDTD_USE_FLOAT)             timing instrumentation off
case            open-space, vacuum, gridN = 140     interior 138^3 = 2,628,072 cells
MCUPS           interior cells / whole-step time    (this convention, not another one)
```

Whole-step cost, open-space scene:

| `nfreq` | running DFT | chunked DFT, fp64 GEMM | chunked DFT, fp32 GEMM |
|---|---|---|---|
| 50 | 2864.5 µs (917.5 MCUPS) | 1809.0 µs (1452.8) | **1461.5 µs (1798.2)** |
| 150 | 5650.5 µs (465.1) | 2416.5 µs (1087.6) | — |
| 300 | 9871.0 µs (266.2) | 3413.5 µs (769.9) | — |
| 471 | 14306.5 µs (183.7) | 4601.5 µs (571.1) | **1558.5 µs (1686.3)** |

Whole-program wall time, production binary, (gridN = 140, 3000 steps, `nfreq` = 471):
default (chunked, fp32 GEMM) **16.0 s**, with CUDA Graph 15.8 s, running DFT 54.7 s (ratio 0.29).
At `nfreq` = 50, 30000 steps: dielectric sphere 43.7 s vs 86.1 s; oblique incidence (1,2,0)
151–153 s vs 196–197 s.

Whole-program throughput was measured with the production binary from `tools/build_v1.sh`
at 30000 steps, gridN = 140 and `nfreq` = 50. MCUPS uses 2,628,072 × 30000 divided by the
whole-program wall time, including start-up and output.

| case | production wall time | production MCUPS | reference build MCUPS |
|---|---|---|---|
| dielectric sphere | 40.1 s | 1966 | 1857 |
| dielectric sphere + QSCA2 outer box | 41.8 s | 1885 | 1792 |
| Drude sphere | 53.1 s | 1485 | 1281 |
| oblique incidence (1,2,0) | 45.5 s | 1731 | 935 |
| dielectric sphere, `FDTD_SYM_X=1 FDTD_SYM_Y=1` (full-problem equivalent) | 13.1 s | 6038 | — |
| Drude sphere, `FDTD_SYM_X=1 FDTD_SYM_Y=1` (full-problem equivalent) | 17.7 s | 4446 | — |

The oblique-incidence correction visits a static list of (cell, component) pairs. In this
benchmark the list has 297,036 entries. The reference evaluates a 301,184-cell shell three
times with fp64 mask arithmetic. The production field-update block shape is (16,4,4),
and the reference uses (32,4,2). All eight shapes in the sweep produced bit-identical
outputs. The list and block-shape checks matched the reference bit for bit in every case tested.

One fused Drude / CCPR list kernel per electric-field component saves E^n, updates E and
updates the pole memory. In the bit-identity comparison the Drude E phase took 1140 µs/step
with the fused kernel and 1287 µs/step with three separate kernels. Run-to-run wall-time
spread was about ±2 % with the same binary features. Compare rows measured together.

The field update alone measured **1352 µs/step = 1943.8 MCUPS** on this case, with the DFT
disabled and the reference block shape. The (16,4,4) shape reduced H+E update time by about
7 % in its comparison. At `nfreq = 471`, the fp32-GEMM throughput is **86.8%** of the
measured field-only reference throughput.

Marginal cost of one more frequency point:

| path | µs/step per frequency point |
|---|---|
| running DFT | 27.18 |
| chunked, fp64 GEMM | 6.63 |
| chunked, fp32 GEMM | **0.230** |

The fp32-GEMM slope is the average between the measurements at `nfreq` = 50 and 471. These two points leave linearity unestablished.

Grid scaling of the same speedup: **9.13x** at gridN = 140 (2.63 M interior cells) and
**8.92x** at gridN = 220 (10.36 M). Interior cells grow 3.94x while whole-step cost grows
4.10x, so the ratio is near-linear and the speedup is not an artefact of one problem size.

**Accuracy of the fast backend.** The comparison with the running DFT uses `max|chunked − running| ≤ 1e-6` on three scatterer cases,
plus a separate absolute-zero check `D_null ≤ 1e-5` on the vacuum case
(a *relative* criterion is undefined there, since every column is rounding noise).
All 8 comparisons met their limits across both GEMM precisions. A deliberately shifted
DFT kernel is caught by a factor of **69,317x**, and the vacuum test by **115x**.

### Periodic scene

The two fused kernels of the periodic scene walk the grid in **blocks of 64 planes along z**
(core frame: `k` block outer, then `i`, then the planes of the block, `j` fastest). Blocking
keeps the `i +/- 1` neighbour planes in cache. In plane-by-plane order, a whole plane passes
between uses (about 3 MB of traffic, the entire L2 of this card), so the kernels read the
planes from DRAM again. Both orders use the same arithmetic. The outputs were **bit-identical**
in the tested default, slab, substrate, substrate mirror, multi-pole material, `--disp plrc`
and fp64 cases. The host synchronises at auto-stop checks, checkpoints and the last step.

```
case            periodic default: 350 x 332 x 350 = 40.67 M cells, nfreq 500, CCPR Drude cylinder, RTX 3060 at 170 W
kernel time     CUDA events around the two fused kernels, 500 steps
                plane-by-plane reference 12888 us/step (3156 MCUPS)
                blocked order 11237 us/step (3619 MCUPS), -12.8 %
whole program   production binary, 2000 steps, 11 interleaved rounds, minimum (floor 0.85 %)
                time ratio to comparison build 0.861
                time ratio to periodic reference implementation 0.884
                175 x 332 x 175 cells, 1000 steps: ratio to comparison build 0.886
                substrate case -24 %, 1-D slab -2.5 %
```

On this card, the streaming store, warp vote and reference launch-bound variants gave
bit-identical outputs and took +1.9 % to +4.1 % more time. Packing the three material IDs into
one byte also gave bit-identical outputs and took +4.6 % more time. Build options include
`-DFDTD_PBC_LEGACY_ORDER` for plane-by-plane order and `-DFDTD_PBC_SYNC_EVERY_STEP` for
synchronisation at each step. `FDTD_PBC_JB` overrides the block height at run time.

Both 500-step whole-program comparisons were inconclusive under the timing-noise limit.
Start-up took about 1.6 s and dominated the spread. Two labels for the same binary differed
by 1.42 % and 1.72 % in the respective controls. The whole-program ratios above use the
2000-step comparison under the stated protocol on one GPU. CUDA-event kernel timings
exclude start-up.

---

## Domain decomposition and multi-GPU

Both grid scenes can run as **slabs along one axis**, one slab per GPU of the same node, with the guarantee that the
output does not depend on the decomposition. User-facing summary: docs/reference.md section 10. What follows is how it is built
and what was measured.

**Axis and halo.** `--scene pbc` is cut along z (`src/scene_pbc.cu`, `mg_plan_domains`): x and y are periodic, and z
carries the CPML, the TF/SF source, the 1-D hard source and the R/T monitor planes, so every one of them belongs whole
to one slab and every per-plane reduction keeps its order. A z plane is strided in memory ((Nx+2) rows of (Ny+2)
values), so the halo is a 2-D copy (`cudaMemcpy3DPeerAsync`, or `cudaMemcpy2DAsync` with `cudaMemcpyDefault` for
`FDTD_PBC_MG_COPY=uva` and under graph capture). `--scene openspace` is cut along x (`src/open_domain.hpp`, host
only: plan and split rule; `src/scene_openspace.cu`): x is the slowest index, so a halo plane is one contiguous
`cudaMemcpyPeerAsync`. Per step each interface exchanges two planes each way: after the H update the upper-neighbour
ghost gets Hx, Hy (pbc) / Hy, Hz (open) of the last owned plane; after the E update the lower-neighbour ghost gets
Ex, Ey (pbc) / Ey, Ez (open) of the first owned plane. The kernels read at most ±1 along the axis, so one ghost plane
is enough. Every ghost value is written by exactly one thread; there are no atomics on the path (the only atomic in the
tree, `k_dpw_leak`'s `atomicMax`, belongs to the DPW, which is refused across slabs).

**Several devices** (`FDTD_PBC_DEVICES`, `FDTD_OPEN_DEVICES`; device index q = CUDA id q hosts slab q). Each device has
a compute stream and a copy stream; the halo copy is issued on the *receiving* device's copy stream after a
`cudaStreamWaitEvent` on the event the sender recorded when the boundary plane was complete; the receiver's compute
stream waits for the copy before the kernel that reads the ghost, and the sender waits (next step) before overwriting
the source plane. With `FDTD_*_MG_OVERLAP=1` (default) the boundary plane is computed in a first launch, its event
recorded, and the interior follows while the copy runs. Replicated per device: the 1-D incident line and its
coefficients (its kernels run on every device each step, so the copies stay identical), the CPML coefficient tables,
pulse table, step counter, monitor phase table and every `__constant__` symbol. With N = 1 nothing is ever
`cudaSetDevice`'d and every launch, copy and stream is the single-GPU one. Peer access is enabled between neighbouring
slabs and between device 0 and every device; a pair with `cudaDeviceCanAccessPeer = 0` is refused.

**Monitors.** `pbc`: the R/T plane reductions run on the device that owns the plane (k_ref's owner holds the
accumulators; if k_trn is on another device its per-block partials, at most 32 KB, are copied per step, computed by
`k_monitor_plane_partials_one` in the same per-thread order as the combined kernel); field maps are accumulated per slab
and gathered in k order at the end. `openspace`: the running-DFT accumulators (flux box, QSCA2 outer box, volume
monitor) exist as full-size replicas on every device, each slab writes exactly the elements it owns (the ±x faces by
their owner), and after the last step the owned ranges are copied into device 0's arrays before the host readback. The
chunked GEMM backend keeps **one** GEMM on device 0: each slab gathers its own p ranges into its device's signal buffer
S, and the other devices' slices are copied into device 0's S before the GEMM (`FDTD_OPEN_MG_SCOPY=flush`, all slots of
the chunk at the flush) or per step on the copy stream (`=step`; default `auto` = step from 8 M cells up, flush below, both bit-identical). Per-device GEMMs would change cuBLAS's N and are not
offered. Host post-processing uses the same cross-section integrals and NTFF calculation for all slab counts.

**Why bit-identical.** Every update kernel is per-cell: a cell's value depends on (i, j, k), its own state and the
neighbouring fields of the other half step, never on the thread id or on which launch it runs in; so covering the planes
in two launches (boundary first, then interior) or over several slabs computes every cell bit for bit as one launch.
Open space restricts updates to each slab on the host with pointer and threshold shifts (`shift_x`).
The periodic fused kernels take the local depth and offset as integer arguments (`nz_dec`, `k_off`).
The byte-identity checks on a V100 (2026-09-30) match one slab to the single-domain reference. On one GPU,
N slabs match one slab for N = 2, 3 (unequal split), 4 in every case (`pbc`: default, `--disp plrc`, field maps + auto-stop, multi-pole,
graded z; `openspace`: production chunked, running DFT, dielectric, QSCA2, volume monitor, CUDA graph, vacuum; fp64
acceptance tiers); N devices == N slabs on one GPU for N = 2, 3, 4, with overlap off, `COPY=uva`, `SCOPY=step` and the
multi-device graph capture. Each comparison has a deliberate perturbation that must change the result: `FDTD_*_MG_BUG=skip_h_halo` (no H halo),
`local_k` / `local_i` (CPML applied at the local index; the hook also leaves the coefficient pointers unshifted, since
the thresholds alone did not bite within 500 steps) and `no_wait` (drops the event waits; a race, differs in most runs).
These hooks are test-only and are no-ops with one slab.

**Measured (Tesla V100-PCIe 32 GB, four cards on one PCIe switch, CUDA 12.6, sm_70, fp32 production binary).**

```
periodic default 350 x 332 x 350 (40.67 M cells), nfreq 500, KTIMING H+E median of 5 rounds, 500 steps
  1 GPU 5341.8 us/step   2 GPUs 2848.1 (1.88x, 14.2 GCUPS)   4 GPUs 1654.6 (3.23x; whole loop 3.18x, 24.1 GCUPS)
  4 GPUs overlap off 1671.7 (3.20x)        dx 15 nm, 96 M cells: 1 / 2 / 4 GPUs 10676.8 / 5565.9 / 3240.2 (1.92x, 3.30x, 24.75 GCUPS)
  on one GPU: 2 slabs 5156, 4 slabs 5222 us/step vs 5241 one domain
open space, Drude sphere nfreq 50, 2000 steps, FDTD_TIMING=1 sum of the five groups, median of 5 rounds
  gridN 280: 1 GPU 4365 us/step   2 GPUs 1.81x   4 GPUs 2.85x, 3.16x with FDTD_OPEN_MG_SCOPY=step
  gridN 140: 1 GPU  764 us/step   2 GPUs 1.39x (1.45x SCOPY=step)   4 GPUs 1.45x   -- launch / event latency bound
  gridN 140 whole run 2000 steps (incl. setup), 2 GPUs: direct launches 4.18 s, FDTD_GRAPH=1 FDTD_OPEN_MG_GRAPH=1 3.78 s, 1 GPU 4.34 s
  on one GPU: 2 slabs +10 %, 4 slabs +31 % (per-slab launches on a 0.76 ms step)
```

The 4-GPU efficiency of the periodic scene (81 %) is set by the middle cards: a card feeding both neighbours in the
same direction has one ~12 GB/s path per direction, so its halo costs twice a pair's (peer-to-peer bandwidth measurement; the two
disjoint pairs of the switch do not contend). Small open-space grids are bound by the ~20 host launches per slab per
step, which is why the multi-device graph capture exists.

**Log and build record.** `[mg] domains=N  split k0=[..]  Nz=[..]` (open space: `split i0=[..] Nx=[..]`),
`[mg] devices=N  ids=[..]  canAccessPeer=[a0b0,a0b1 ; a1b0,..]  copy=peer|uva|d2d`, `[mg] overlap=on|off  graph=...`
(pbc: `capture|direct launches|n/a (stream loop)`; open space: `off|capture|capture (multi-device)|direct launches
(...)` plus `scopy=flush|step|n/a`), pbc `[mg] monitors on device X (k_ref owner); k_trn owner device Y ...`, open space
`[mg] monitors: accumulators merged on device 0 (running: per-slab ranges; chunked: S slices per chunk|step)`,
`[mg] bug=...` when a hook is set. `build_info.txt`: `mg_devices: N overlap|no-overlap`.

**Not covered.** `probe_timeseries.csv` (open space): its `sumE2` column is a global reduction assembled from per-slab
partials, so it differs in the last bits between 1 and N devices (6.6e-16 relative, 2026-11-22; the field
samples and every other output file are byte-identical) and is excluded from the bit-identity comparison, as in
[limitations section 5](limitations.md). `pbc-oblique` (its own layout); `--layout substrate` on several devices (allowed as slabs on one GPU);
`-DFDTD_PBC_FASTDIV` without `-DFDTD_PBC_REMAP` with more than one slab; open space: `FDTD_INCIDENT_DIR`, `FDTD_SYM_X`
and `FDTD_RERUN_AT` with more than one slab; more slabs than devices or a device-to-slab mapping other than q = d. The
periodic kernel flags (`FDTD_PBC_EXTRA`, see *Build*) are orthogonal: validated bit-identical on V100 (`-DFDTD_PBC_HOIST_H` also with slabs; all three with 1 / 2 / 4 devices), default on for sm_70 only.

---

## Repository layout

```
src/     solvers, driver, shared headers
tools/   build scripts and comparison tools
docs/    user manual, methodology, validation results, limitations
examples/ runnable examples, each compared with an analytic reference
.github/ CI (no GPU): reference tools, pbc-oblique on the CPU, CUDA compile, hygiene
```

Shared solver headers include
`precision` `layout` `memory` `config` `monitor` `step_plan` `boundary_policy`
`geometry` `source`.

`monitor.hpp` defines a common interface for three DFT backends. Open space supports a running
DFT and a chunked GEMM backend. The periodic scene uses the chunked DFT by default; the plane-average running DFT can be selected with `FDTD_PBC_DFT=running`.

---

## License

Apache-2.0. See [`LICENSE`](../LICENSE).
