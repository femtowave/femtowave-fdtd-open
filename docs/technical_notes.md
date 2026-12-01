# femtowave — technical notes

> This is the long form of what used to be the front page: every number with its conditions, and the reasons behind
> the design constraints. The front page is [`../README.md`](../README.md).

A single-GPU FDTD solver in CUDA, with three **scenes** selectable at run time from one
source tree and one executable:

| scene | boundaries | source | monitors |
|---|---|---|---|
| `pbc` | periodic in *x*,*y* + CPML in *z* | plane wave along +z | plane-averaged R/T spectra |
| `pbc-oblique` | Bloch-periodic in *x*,*y* (fixed k_par) + CPML in *z* | current sheet, oblique, s or p | plane-integrated R/T, all diffraction orders |
| `openspace` | six-face CPML | TF/SF box, normal or oblique | flux box + near-to-far-field |

Normal and oblique incidence exist in both geometries: open space through `FDTD_INCIDENT_DIR` (discrete plane wave),
periodic structures through `--scene pbc-oblique` (dielectric only; see [`docs/pbc_oblique.md`](pbc_oblique.md)).

### Coordinates

Every scene uses the same convention: **light travels along +z and the electric field points along x**, unless you say
otherwise with `--direction` (±x, ±y, ±z) and `--polarization` (x, y, z; for `pbc` and `openspace`). Periodic
structures repeat in the plane perpendicular to the propagation direction (x–y by default). The periodic solver is
written in exactly this textbook frame (+z, E along x, H along y), so a default `pbc` run needs no conversion at all.
Other orientations, and for now the open-space scene, go through a thin layer (`src/frame.hpp`) that rotates what you
type into the solver's frame and rotates field maps back; any axis-aligned direction runs at the same speed and scalar
results (R, T, cross-sections) are unchanged by the choice (checked bit for bit, jobs 421–427).

---

## Status

**v2.1 (2026-10-03; see [`../CHANGELOG.md`](../CHANGELOG.md)).** One source tree, **one program in two precisions**:
`bin/femtowave` (fp32, production) and `bin/femtowave_fp64`, each running the scenes `pbc`, `pbc-oblique`, `openspace`
and, since v2.1, `waveguide` (a dielectric waveguide fed by its own guided mode; see [`waveguide.md`](waveguide.md)),
with dispersive materials in `pbc` and `openspace`. Since v2.0 one grid can be split into slabs across the GPUs of one
node (bit-identical to one domain by gate). The v2.1 release validation on an RTX 3060 (job 464, criteria registered
before the run) came out 29 green / 0 red.

**Measured on one RTX 3060 (170 W), production fp32 binary:** periodic scene **3820 MCUPS** (40.7 M cells, kernel time,
step 10645.5 us, job 464, with the sm_86 default `FDTD_PBC_HOIST_H`; 3619 MCUPS without it, job 413), open-space scene
about 1970 MCUPS (dielectric) and 1490 (Drude) including the DFT (job 405). How these were measured: *Measured
performance* below.

**In progress (host only, no run changed):** the general non-uniform mesh builder NU-G1a (`src/mesh_builder.hpp`,
PR #29), not yet included by any scene; see [`mesh.md`](mesh.md).

**Start with the [user manual](manual.md) and the [examples](../examples/)** (Mie scattering; thin-film R/T/A).

**This is not a finished product.** Read [`docs/limitations.md`](limitations.md)
before using it for anything you care about. The single most important limitation:
**the built-in material model is a single-pole Drude fit, and it does not reproduce published
optical constants** — see that file for the measured discrepancy.

---

## Build

Requires CUDA (developed against 12.6) and a C++17 host compiler. cuBLAS is used by the
chunked DFT backend.

**The production binary (`bin/femtowave`) defaults to the fastest DFT backend that passes the
accuracy gate: chunked DFT, chunk length T = 1024 when its buffers fit in a quarter of free GPU
memory, with compensated (float-float) accumulation since run 44049094805 (vacuum null 1.3e-7 against
7.2e-6 with the earlier fp32 SGEMM sums, 1.05x end to end; `FDTD_C32_ACC=0` restores SGEMM).** This holds for every feature, including oblique incidence
(`FDTD_INCIDENT_DIR`), CUDA Graph (`FDTD_GRAPH=1`) and save/restore (`FDTD_RERUN_AT`).
`FDTD_DFT_BACKEND=running` selects the running DFT; `FDTD_C32_T` overrides T. The build refuses to
compile a production binary without `-DFDTD_C32_FP32` (the chunked GEMM would silently run in
fp64). Verification: job 383b — accuracy `max|chunked − running| ≤ 1e-6` (1.9e-7 dielectric,
1.2e-7 truncated Drude, 8.1e-8 oblique), and every new path (Graph, rerun, Graph + rerun,
oblique + Graph / rerun) **bit-identical** to the plain run, each with a reverse test that bites.
The acceptance tools compile without the production macros, so the golden files are unchanged.

```sh
./tools/build_v1.sh            # writes bin/femtowave (fp32), bin/femtowave_fp64, bin/femtowave_fp64_open
CUDA=/usr/local/cuda-12.6 ARCH=-arch=sm_86 ./tools/build_v1.sh   # override
```

`FDTD_PBC_EXTRA` sets the periodic-kernel flags of the production build: `-DFDTD_PBC_HOIST_H -DFDTD_PBC_STCS
-DFDTD_PBC_MATPACK` (H loads issued with the E loads with the original FMA fusion pinned by `__fmaf_rn`, streaming E
stores, packed material ids). Bit-identical and 6 % faster on a Tesla V100 (jobs S1b, MG1c, MG6), so the script makes
them the **default for `ARCH=-arch=sm_70`**. On the RTX 3060 (`sm_86`) the default is `-DFDTD_PBC_HOIST_H` alone: bit-identical
(five periodic pair cases and both PBC golden references) and 0.9456 of the unflagged step time, while STCS adds nothing
(0.9454 with both) and MATPACK alone is slower (1.0304) on that card (jobs 454, 455). Every other architecture keeps an empty
default until its own speed gate has been measured. An explicit
`FDTD_PBC_EXTRA` (empty or not) always wins; `build_info.txt` records the result as `pbc_kernel_flags:`.

Two things about the build are **not** stylistic choices, and the script says so in its header:

1. **The two scenes are compiled as separate translation units and linked.**
   Compiling both into one TU is bit-identical but costs the periodic scene **+4.6%**
   wall time. Merging the TUs again will fail the speed gate.
2. **Precision is a compile-time axis orthogonal to the scene.** `real_t` is one shared
   type, so each precision is its own executable:

   | binary | precision | scenes | use |
   |---|---|---|---|
   | `bin/femtowave` | fp32 fields | pbc + pbc-oblique + openspace | production |
   | `bin/femtowave_fp64` | fp64 | pbc + pbc-oblique + openspace | verification, reference runs |
   | `bin/femtowave_fp64_open` | fp64 | openspace only | the name the open-space acceptance tools use; bit-identical to `femtowave_fp64 --scene openspace` (job 406) |

   Until the merge the periodic scene carried a `static_assert` requiring fp32, because nothing external could judge
   an fp64 periodic run. It was removed once one could: the periodic scene is now checked against an analytic
   transfer-matrix solution in both precisions (`tools/run_acceptance.sh pbc-tmm`, see *What is checked*).
   The fp32 build of the periodic scene is bit-identical to what it was before the change (job 406).

## Run

```sh
bin/femtowave --scene pbc        --dx-nm 20 --dy-nm 20 --dz-nm 20 --pml-thickness 24 \
                            --src-from-pml 4 --src-to-mon 20 --mon-to-obj 56 \
                            --nfreq 500 --nmax 500 --output-dir out/
bin/femtowave --scene openspace  <nmax> <material> <gridN> <nfreq> <radius_nm>
bin/femtowave --scene pbc-oblique --nx 2 --ny 2 --nz 400 --layer 199.5 224.5 2.25 --taper 0.5 \
                            --deg 30 --pol s --steps 16000 --out slab_s30.dat      # cell units, see docs/pbc_oblique.md
bin/femtowave_fp64 --scene pbc|pbc-oblique|openspace ...  # same arguments, fp64
bin/femtowave --scene pbc --direction -x --polarization y ...  # any axis-aligned direction / polarisation
```

Dispersive material in the periodic scene: the built-in Drude (`--n-cm3`, or `--wp` / `--gamma`), or
`--material-json <file>` with the same JSON files the open-space scene reads (`drude` or `pole_residue`).
`--disp plrc` selects the v1 dispersion scheme (see *Materials*).

An unrecognised `--scene` exits non-zero rather than silently picking one.

---

## What is checked, and how

Two acceptance tools live in `tools/`. Both are **pre-registered**: thresholds are fixed
before a change is made and are not relaxed afterwards.

| tool | scene | what it asserts |
|---|---|---|
| `verify.sh` | open-space | four golden cases **bit-identical**, plus a speed gate |
| `verify_pbc.sh` | periodic | two output files **bit-identical** to the reference build, plus a speed gate |
| `verify_accuracy.sh` | open-space | chunked DFT (DGEMM and SGEMM) against the running DFT of the same build, **absolute** difference ≤ 1e-6 (v1.1) |
| `verify_pbc_tmm.sh` | periodic | a 2.4 µm Drude slab against an **analytic** transfer-matrix solution, fp32 and fp64: max\|ΔR\|, max\|ΔT\| ≤ 2e-3 at 20 nm, and a coarse 80 nm grid that must fail (merge, doc 86) |

**Bit-identical, not "close".** Every refactoring step in this repository's history was
required to reproduce the previous build's output byte for byte. A step that changes
numbers is a separate, separately argued change.

**The speed ruler is itself verified.** `verify_pbc.sh` uses a minimum-of-N estimator over
interleaved A/B rounds, because timing interference is one-sided. The number of rounds
(9) was calibrated by resampling, giving a measured noise floor of **0.63%**; the
acceptance threshold is 3.5%. The tool passes three gates of its own:

* a *degenerate* gate — the same source compared against itself must not register a difference;
* a *numeric teeth* gate — a deliberately different build must be rejected;
* a *speed teeth* gate — a deliberately slowed build must be rejected.

A checker that has never been shown to fail is not evidence.

**That 0.63% belongs to that tool, at 9 rounds, on that machine — it is not a property of
the code and it does not transfer.** We learned this the hard way: a separate 4-round
harness whose wall-clock was dominated by ~12 s of fixed start-up cost showed per-endpoint
round-to-round scatter of 2.3–4.0%, and quoting the 0.63% figure there produced a
confident but meaningless "1.88% slower". **Any timing comparison should carry its own
degenerate control** — the same binary under two labels — and treat the spread between
those two labels, measured in that same run, as its floor.

For a speed claim, follow [`docs/speed_measurement.md`](speed_measurement.md) (runs at least 10 times the
default length, `verify_pbc.sh --min-run-ms`). See [`docs/methodology.md`](methodology.md) for the full protocol and
[`docs/validation.md`](validation.md) for what has actually been compared against
independent references.

---

## Materials

Dispersive materials are described as JSON (`materials/`): a single-pole Drude and three
pole-residue (CCPR) fits, two of them different fits to the same silver measurement so the
spread can be reported rather than hidden. The solver reads them via `FDTD_MATERIAL_JSON`.
Supplying a file is **additive** — the built-in default and the golden cases are untouched,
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

### Dispersion in the periodic scene (merge, doc 86)

The periodic scene now uses the same dispersion scheme as the open-space scene: complex-conjugate pole-residue
(CCPR) with the trapezoidal (Tustin) update and the same coefficient formulas, and the same material JSON reader.
It used a piecewise-linear recursive convolution (PLRC) before. A pole at `a = 0` (the second half of a Drude term)
has `alpha = 1` exactly, so its state never feeds back into the field update and is not stored; a Drude material is
therefore **one** real state per cell, the same memory and the same fused kernel as PLRC, with different
coefficients (measured wall time CCPR / PLRC = 0.997, job 407). Several poles, or complex poles, use a second
instantiation of the kernel with extra state arrays.

What it was checked against (job 407; tolerances fixed before the run):

| case | fp32 | fp64 |
|---|---|---|
| Drude slab 2.4 µm vs analytic TMM, dx = 20 nm (≤ 2e-3) | 9.50e-4 / 9.80e-4 | 9.51e-4 / 9.46e-4 |
| Drude + Lorentz slab (synthetic `materials/si_lorentz.json`) vs TMM from the same poles (≤ 2e-3) | 5.04e-4 / 4.81e-4 | 5.01e-4 / 4.99e-4 |
| error ratio 40 nm / 20 nm (window [3, 5]) | — | 3.98 / 3.98 |
| reverse test: 80 nm grid must exceed 2e-3 | — | 1.52e-2 (Drude), 8.3e-3 (Lorentz) |
| reverse test: the Lorentz run judged against a Drude-only TMM | — | 0.39 / 0.57 |

(pairs are max\|ΔR\| / max\|ΔT\| over 500 frequencies, 20–40 THz.) The JSON Drude, the same Drude written as
two poles, and the multi-pole kernel forced onto a Drude material all reproduce the built-in run **bit for bit**.
CCPR and PLRC agree to 1e-6 (the print precision) on the slab. `--disp plrc` still reproduces the v1 reference
outputs bit for bit (`tools/run_acceptance.sh pbc-plrc`); `tests/golden_pbc` is now recorded with CCPR (job 408).

fp32 against fp64 on the same slab: max\|ΔT\| = 1.3e-4 with the old running R/T DFT (jobs 406 and 407, both
recorded red against the 1e-4 line). The cause was the fp32 running DFT; with the chunked DFT (exact double
phase, double accumulators, the production default since job 434) it is **2.4e-5**. Both precisions are inside the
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
those kernels and fail the speed gate.

So this solver does not offer a free six-face dropdown. It offers **a table of
configurations that are compiled and verified**, and it rejects anything else loudly:

Coordinates below are the user's (light along +z, E along x by default; see *Coordinates* above).

| selector | x-lo / x-hi | y-lo / y-hi | z-lo / z-hi | status |
|---|---|---|---|---|
| `--scene openspace` | CPML | CPML | CPML | verified, golden cases bit-identical |
| `--scene pbc` | Periodic | Periodic | CPML | verified, golden cases bit-identical |
| `--scene pbc-oblique` | Bloch | Bloch | CPML | fp32 verified against the discrete TMM, fp64 equal to a CPU build to 1e-13 (jobs 385, 386, 419); dielectric only; separate solver, not a face kind of `--scene pbc` |
| `--scene pbc --layout substrate` | Periodic | Periodic | CPML | verified (jobs 377, 415, 421) |
| `--scene pbc --layout substrate --mirror 1` | PEC (planes normal to E) | PMC (planes normal to H) | CPML | normal incidence, mirror-symmetric particles only |
| `--scene openspace` + `FDTD_SYM_X=1` | PEC plane through the scatterer centre (normal to E) / CPML | CPML | CPML | jobs 388–405, 422; normal incidence, scatterer symmetric in x; QSCA2 (job 398) and far field (job 404) allowed; no oblique incidence or volume monitor |
| `--scene openspace` + `FDTD_SYM_Y=1` | CPML | PMC plane through the scatterer centre (normal to H) / CPML | CPML | jobs 394–401, 422; same conditions (symmetric in y); combinable with `FDTD_SYM_X=1` |
| other polarisations / oblique incidence with symmetry, volume monitor with symmetry | — | — | — | **not implemented** (refused at start-up) |

An unrecognised selector exits non-zero rather than silently picking one. The two
unimplemented kinds exist in the enum so that the vocabulary is fixed before the work
starts, not so that they can be selected today.

**Oblique incidence is a separate question from Bloch.** The open-space scene has a discrete-plane-wave TF/SF
injection (`FDTD_INCIDENT_DIR=mx,my,mz`, `FDTD_INCIDENT_POL`): the incident field is an exact solution of the discrete
update equations (integer direction vectors), verified against the normal-incidence path, a leakage probe and
reverse tests (see CHANGELOG). Bloch-periodic oblique incidence for periodic structures is `--scene pbc-oblique`, a
separate complex-field solver linked into the same program ([`docs/pbc_oblique.md`](pbc_oblique.md)).

The open-space symmetry planes (`FDTD_SYM_X=1`, PEC; `FDTD_SYM_Y=1`, PMC; user frame) were accepted on a **new basis**, since a
halved-domain run cannot be bit-identical to a full-domain one: a relative ruler of 1e-3 against the full domain on EXT
and SCA (fp64, judged on EXT and SCA: x 1.67e-5, z 1.35e-4, x+z 1.23e-4; Drude x 9.9e-5, z 3.7e-5), QSCA2 with symmetry 1.4e-5 to 3.5e-5, far field with symmetry (image currents on the half surface; cut rows and
the solid-angle Q_sca) 2.9e-5 to 5.8e-5, a vacuum
null, an energy-residual bound, reverse tests that bite, and — for the default path — bit-identity with the flags off.
Wall-time ratio against the full domain: x alone 0.56 (job 392); x + z 0.397 when first measured (job 394), which
missed that job's pre-registered target of < 0.35 and is recorded as a failure; after the block-shape change of job 400
the tree measures 0.318 (job 401, 12.99 s vs 40.84 s). Not 0.25: the fixed costs and the DFT do not scale with the domain.

---

## Measured performance

Every number below was measured on one machine under one protocol. **The conditions are
part of the number**; quoting any of them without the row's conditions is a mistake we
have actually made and paid for (see the note under the speed ruler above).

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

Whole-program wall time, production binary, job 383b (gridN = 140, 3000 steps, `nfreq` = 471):
default (chunked, fp32 GEMM) **16.0 s**, with CUDA Graph 15.8 s, running DFT 54.7 s (ratio 0.29).
At `nfreq` = 50, 30000 steps: dielectric sphere 43.7 s vs 86.1 s; oblique incidence (1,2,0)
151–153 s vs 196–197 s.

Whole-program throughput of the production binary built by `tools/build_v1.sh` (job 405, 30000 steps, gridN = 140,
`nfreq` = 50, MCUPS = 2,628,072 × 30000 / wall time, so start-up and output are included; job 392 values in brackets):

| case | wall time | MCUPS |
|---|---|---|
| dielectric sphere | 40.1 s | 1966 (1857) |
| dielectric sphere + QSCA2 outer box | 41.8 s | 1885 (1792) |
| Drude sphere | 53.1 s | 1485 (1281) |
| oblique incidence (1,2,0) | 45.5 s | 1731 (935) |
| dielectric sphere, `FDTD_SYM_X=1 FDTD_SYM_Y=1` (full-problem equivalent) | 13.1 s | 6038 |
| Drude sphere, `FDTD_SYM_X=1 FDTD_SYM_Y=1` (full-problem equivalent) | 17.7 s | 4446 |

Where the job 400/401 gains come from: the oblique-incidence correction now runs only on the static list of
(cell, component) pairs it actually changes (297,036 entries instead of a 301,184-cell shell evaluated three times, whose
mask arithmetic was fp64), and the field-update block shape is (16,4,4) instead of (32,4,2) (a sweep of eight shapes,
all bit-identical, job 399). Both changes are bit-identical to the previous build on every gated case.
Job 402 fused the three Drude / CCPR list kernels of each E component (save E^n, update E, update the pole memory)
into one, also bit-identical (Drude E phase 1287 → 1140 µs/step). Run-to-run wall-time spread between jobs 401 and
403 on the same binary features is about ±2 %; compare rows within one job, not across jobs.

With the DFT ablated entirely, the field update alone cost **1352 µs/step = 1943.8
MCUPS** on this case (measured before job 400; the (16,4,4) block shape lowered the H+E field update by about 7 %). That is the ceiling for this configuration, and at `nfreq = 471`
the fp32-GEMM backend reaches **86.8%** of it — which is the useful statement: *further
work belongs in the field update, not in the DFT.*

Marginal cost of one more frequency point:

| path | µs/step per frequency point |
|---|---|
| running DFT | 27.18 |
| chunked, fp64 GEMM | 6.63 |
| chunked, fp32 GEMM | **0.230** |

⚠ **Two endpoints only** (`nfreq` = 50 and 471) for the fp32-GEMM column. That is an
average slope between two points; it is **not** a demonstration of linearity, and this
README will not claim one until the middle is measured.

Grid scaling of the same speedup: **9.13x** at gridN = 140 (2.63 M interior cells) and
**8.92x** at gridN = 220 (10.36 M). Interior cells grow 3.94x while whole-step cost grows
4.10x, so the ratio is near-linear and the speedup is not an artefact of one problem size.

**Why the fast backend is allowed to be used at all**: it passes a pre-registered accuracy
gate against the running DFT — `max|chunked − running| ≤ 1e-6` on three scatterer cases,
plus a separately registered absolute-zero test `D_null ≤ 1e-5` on the vacuum case
(a *relative* criterion is undefined there, since every column is rounding noise).
8 of 8 across both GEMM precisions. The gate's teeth were measured: a deliberately shifted
DFT kernel is caught by a factor of **69,317x**, and the vacuum test by **115x**.

### Periodic scene (doc 87, jobs 411-416c)

The two fused kernels of the periodic scene now walk the grid in **blocks of 64 planes along z** (core frame: `k` block
outer, then `i`, then the planes of the block, `j` fastest) instead of plane by plane. With the plane-by-plane order the
`i +/- 1` neighbour
planes were last touched a whole plane earlier -- about 3 MB of traffic, the entire L2 of this card -- and were read from
DRAM a second time; in blocks they are still in cache. The arithmetic is unchanged, so every output is **bit-identical**
to the previous build (default case, slab, substrate, substrate mirror, multi-pole material, `--disp plrc`, fp64; job 415).
The host no longer waits for the GPU after every step, only when it has to (auto-stop check, checkpoint, last step).

```
case            periodic default: 350 x 332 x 350 = 40.67 M cells, nfreq 500, CCPR Drude cylinder, RTX 3060 at 170 W
kernel time     CUDA events around the two fused kernels, 500 steps (job 413)
                before 12888 us/step (3156 MCUPS)   after 11237 us/step (3619 MCUPS)   -12.8 %
whole program   production binary, 2000 steps, 11 interleaved rounds, minimum (job 416c; floor 0.85 %)
                new / previous build 0.861        new / v15 (the pre-project periodic code) 0.884
                175 x 332 x 175 cells, 1000 steps: new / previous 0.886;  substrate case -24 %;  1-D slab -2.5 %
```

Things that were measured and **not** adopted (all bit-identical, all slower on this card): streaming stores, warp
votes and the launch bounds of the older v15 code (+1.9 % to +4.1 %, job 411), packing the three material ids into one
byte (+4.6 %, job 414). The old order is still buildable with `-DFDTD_PBC_LEGACY_ORDER` (and
`-DFDTD_PBC_SYNC_EVERY_STEP`); `FDTD_PBC_JB` overrides the block height at run time.

⚠ Whole-program comparisons with a 500-step run were twice voided by their own noise gate (the ~1.6 s start-up
dominated the spread: 1.42 % and 1.72 % between two labels of the same binary, jobs 415 and 416b); the numbers above
come from the 2000-step ruler registered afterwards (416c). The kernel-time table is not affected by start-up.

⚠ **No comparison with any other solver appears in this repository**, and none should be
added from these numbers. They describe one card, one case, one protocol.

---

## Domain decomposition and multi-GPU (docs 108, 110, 113; jobs MG1a-c, MG1o-o4, MG2a-b, MG3a-b)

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
offered. Host post-processing (cross-section integrals, NTFF) is unchanged.

**Why bit-identical.** Every update kernel is per-cell: a cell's value depends on (i, j, k), its own state and the
neighbouring fields of the other half step, never on the thread id or on which launch it runs in; so covering the planes
in two launches (boundary first, then interior) or over several slabs computes every cell bit for bit as one launch.
Open space does the restriction host-side (pointer and threshold shifts, `shift_x`), so no open-space kernel changed
between the one-GPU and the multi-GPU tree; the periodic fused kernels took two integer arguments (`nz_dec`, `k_off`).
The chain of gates (every one green on V100, 2026-09-30): one slab == the pre-decomposition code; N slabs on one GPU ==
one slab for N = 2, 3 (unequal split), 4 in every case (`pbc`: default, `--disp plrc`, field maps + auto-stop, multi-pole,
graded z; `openspace`: production chunked, running DFT, dielectric, QSCA2, volume monitor, CUDA graph, vacuum; fp64
acceptance tiers); N devices == N slabs on one GPU for N = 2, 3, 4, with overlap off, `COPY=uva`, `SCOPY=step` and the
multi-device graph capture. Each gate has a reverse test that must bite: `FDTD_*_MG_BUG=skip_h_halo` (no H halo),
`local_k` / `local_i` (CPML applied at the local index; the hook also leaves the coefficient pointers unshifted, since
the thresholds alone did not bite within 500 steps) and `no_wait` (drops the event waits; a race, differs in most runs).
These hooks are test-only and are no-ops with one slab.

**Measured (Tesla V100-PCIe 32 GB, four cards on one PCIe switch, CUDA 12.6, sm_70, fp32 production binary).**

```
periodic default 350 x 332 x 350 (40.67 M cells), nfreq 500, KTIMING H+E median of 5 rounds, 500 steps (job MG2a)
  1 GPU 5341.8 us/step   2 GPUs 2848.1 (1.88x, 14.2 GCUPS)   4 GPUs 1654.6 (3.23x; whole loop 3.18x, 24.1 GCUPS)
  4 GPUs overlap off 1671.7 (3.20x)        dx 15 nm, 96 M cells: 1 / 2 / 4 GPUs 10676.8 / 5565.9 / 3240.2 (1.92x, 3.30x, 24.75 GCUPS)
  on one GPU: 2 slabs 5156, 4 slabs 5222 us/step vs 5241 one domain (job MG1c)
open space, Drude sphere nfreq 50, 2000 steps, FDTD_TIMING=1 sum of the five groups, median of 5 rounds (jobs MG3a, MG3b)
  gridN 280: 1 GPU 4365 us/step   2 GPUs 1.81x   4 GPUs 2.85x, 3.16x with FDTD_OPEN_MG_SCOPY=step
  gridN 140: 1 GPU  764 us/step   2 GPUs 1.39x (1.45x SCOPY=step)   4 GPUs 1.45x   -- launch / event latency bound
  gridN 140 whole run 2000 steps (incl. setup), 2 GPUs: direct launches 4.18 s, FDTD_GRAPH=1 FDTD_OPEN_MG_GRAPH=1 3.78 s, 1 GPU 4.34 s
  on one GPU: 2 slabs +10 %, 4 slabs +31 % (per-slab launches on a 0.76 ms step)
```

The 4-GPU efficiency of the periodic scene (81 %) is set by the middle cards: a card feeding both neighbours in the
same direction has one ~12 GB/s path per direction, so its halo costs twice a pair's (P2P microbenchmark H0p3; the two
disjoint pairs of the switch do not contend). Small open-space grids are bound by the ~20 host launches per slab per
step, which is why the multi-device graph capture exists.

**Log and build record.** `[mg] domains=N  split k0=[..]  Nz=[..]` (open space: `split i0=[..] Nx=[..]`),
`[mg] devices=N  ids=[..]  canAccessPeer=[a0b0,a0b1 ; a1b0,..]  copy=peer|uva|d2d`, `[mg] overlap=on|off  graph=...`
(pbc: `capture|direct launches|n/a (stream loop)`; open space: `off|capture|capture (multi-device)|direct launches
(...)` plus `scopy=flush|step|n/a`), pbc `[mg] monitors on device X (k_ref owner); k_trn owner device Y ...`, open space
`[mg] monitors: accumulators merged on device 0 (running: per-slab ranges; chunked: S slices per chunk|step)`,
`[mg] bug=...` when a hook is set. `build_info.txt`: `mg_devices: N overlap|no-overlap`.

**Not covered.** `probe_timeseries.csv` (open space): its `sumE2` column is a global reduction assembled from per-slab
partials, so it differs in the last bits between 1 and N devices (6.6e-16 relative, job MG7c, 2026-11-22; the field
samples and every other output file are byte-identical) and is excluded from the bit-identity comparison, as in
jobs MG2a–MG3b (limitations section 5). `pbc-oblique` (its own layout); `--layout substrate` on several devices (allowed as slabs on one GPU);
`-DFDTD_PBC_FASTDIV` without `-DFDTD_PBC_REMAP` with more than one slab; open space: `FDTD_INCIDENT_DIR`, `FDTD_SYM_X`
and `FDTD_RERUN_AT` with more than one slab; more slabs than devices or a device-to-slab mapping other than q = d. The
periodic kernel flags (`FDTD_PBC_EXTRA`, see *Build*) are orthogonal: validated bit-identical on V100 (job S1b;
`-DFDTD_PBC_HOIST_H` also with slabs, job MG1c; all three with 1 / 2 / 4 devices, job MG6), default on for sm_70 only.

---

## Repository layout

```
src/     solvers, driver, shared headers
tools/   build script and the two acceptance tools
docs/    user manual, methodology, validation register, limitations
examples/ runnable examples, each compared with an analytic reference
.github/ CI (no GPU): reference tools, pbc-oblique on the CPU, CUDA compile, hygiene
```

Shared header layers (both scenes include all nine):
`precision` `layout` `memory` `config` `monitor` `step_plan` `boundary_policy`
`geometry` `source`.

`monitor.hpp` defines a DFT backend interface with three implementations — a running DFT
and a chunked GEMM backend on the open-space side, and a plane-average running DFT on the
periodic side. The third one has a different algorithm, which is the point: the interface
was designed before it existed and did not need to change to accommodate it.

---

## License

Apache-2.0. See [`LICENSE`](../LICENSE).
