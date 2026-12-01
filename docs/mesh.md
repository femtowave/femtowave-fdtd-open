# General non-uniform mesh (NU-G)

**Status: NU-G1a, host only.** This page describes `src/mesh_builder.hpp`, its Python twin `tools/mesh_builder.py`
and their checks. **No scene includes the header yet**: every run of femtowave is unchanged by it. The scene hooks
come in two later steps:
* NU-G1b: open space, x/y/z, and the fix of limitations §19;
* NU-G2: the periodic scene in x/y.

All gates of the three steps are registered below, before the code was written.

## What it is for

The existing graded grids are two fixed layouts:
* `graded_open.hpp`: one fine block centred on the sphere, open space;
* `grid_axis.hpp` / `derive_graded_z`: one fine block in z, periodic scene.

The builder generalises them. One axis at a time, it takes:
* an extent;
* a coarse spacing;
* a largest neighbour ratio r (1 < r ≤ 1.3);
* any number of **refinement regions** (lo, hi, h; optionally *snapped*, so that both faces are mesh lines);
* any number of **keep-coarse ranges**: the CPML and the source and flux planes, which must stay on exactly coarse
  cells.

It returns the primal spacings of the cells in order (the `dH[1..n]` of `GridAxis`), their dual spacings and the
positions.

## Layout rule

`coarse gap | ramp down | fine block | ramp up | coarse gap | … | coarse gap`

* **Fine block** of a region: nf = ceil((hi − lo)/h − 1e-9) cells starting at lo.
  * Plain: nf cells of exactly h.
  * Snapped: nf cells of (hi − lo)/nf, never coarser than h.
* **Ramps**: s_j = h·r^j, j = 1, 2, … while s_j < coarse·(1 − 1e-9). This is the formula of `grading_ramp()`.
* **Coarse gaps**:
  * c = round(G/coarse) cells of exactly `coarse` when G is a whole number of coarse cells (to 1e-12 relative).
  * Otherwise c = ceil(G/coarse) cells. The j cells next to the refined side are shrunk to coarse + (G − c·coarse)/j,
    with j the smallest count that keeps the ratio ≤ r. The refined side is the ramp of the next region; at the end
    of the axis, the ramp of the last region.
  * So the cells at the far side of a gap, where CPML and planes sit, stay exactly coarse.
  * A gap too short for this is refused.
* **Colliding regions**: regions whose blocks and ramps would overlap are merged (the finer h wins). A snapped region
  is never merged, because its faces would stop being mesh lines; a collision with one is refused.
* **No-op regions**: a region with h = coarse is ignored.
* round() is floor(x + 0.5) in both the C++ and the Python code; Python's own round() rounds half to even.

**Refusal codes**, the same in the C++ header and the twin:

| code | when |
|---|---|
| `ratio` | r ≤ 1 or r > 1.3 |
| `spacing` | coarse ≤ 0 |
| `extent` | empty axis |
| `region` | a region that is empty, outside the axis, with h ≤ 0 or h > coarse, or a snapped region that collides with another |
| `keep` | a region, its ramp or a shrunk gap cell inside a keep-coarse range |
| `gap` | a gap that cannot be filled within the ratio limit |

## Seeing a layout before a run

```sh
python3 tools/mesh_builder.py my_axis.spec          # cells, smallest cell, largest ratio
python3 tools/mesh_builder.py my_axis.spec --hex    # the spacings as hex floats
```

```
case soi_vertical
axis 0 4.0 0.04 1.2                 # start end coarse ratio (one length unit for the whole file, here um)
region 1.9 2.12 0.01 1 silicon      # lo hi h snap name
keep 0 0.48 CPML_lo                 # lo hi what
keep 3.52 4.0 CPML_hi
end
```

Output (measured, the unit test's realistic case): `124 cells over 4, smallest 0.01, largest ratio 1.2, 1 refined
block(s); a uniform grid of the smallest cell needs 400 cells`.

## Gates, registered before any code was written (2026-10-03T07:13:04Z)

The registration is reproduced here as written; nothing in it was changed afterwards.

**NU-G1a** (host, CPU; `.github/ci/mesh_checks.sh`):

* **N0a.** The C++ builder and the Python twin give identical primal spacings, bit for bit, compared as hex floats.
  * Inputs: ≥ 40 random valid region sets (seeded), several regions per axis, snap on and off.
  * On ≥ 10 random invalid sets, both refuse with the same reason code.
* **N0b.** Builder invariants on every valid set:
  * every neighbour ratio ≤ r (1e-9 relative);
  * every region covered by cells of at most its h;
  * keep-coarse ranges exactly coarse;
  * snapped faces on mesh lines (|d| ≤ 1e-12 of the axis length);
  * total length = the requested extent, to 1e-12 relative.
* **N0c.** Refusals with a message for each of:
  * r > 1.3;
  * r ≤ 1;
  * h ≤ 0;
  * h > coarse;
  * a region outside the axis;
  * a region overlapping a keep-coarse range (CPML / TF/SF / flux planes);
  * a gap that cannot hold whole coarse cells within the ratio.
* **N2h.** The existing layouts through the new builder; the primal spacings must be identical bit for bit.
  * `open_graded_primal` (open space), every valid combination of:
    * gridN ∈ {140, 158, 200};
    * fine ∈ {0.5, 1, 2} nm;
    * coarse/fine ∈ {2, 3, 4, 6};
    * ratio ∈ {1.05, 1.1, 1.2};
    * pad ∈ {2, 7, 8, 16};
    * radius ∈ {20, 40} nm.
  * The pbc `derive_graded_z` block (`graded_block_primal`):
    * a ∈ {20, 40};
    * F ∈ {1, 5, 30};
    * fine ∈ {5, 10} nm;
    * coarse ∈ {20, 40, 80} nm;
    * ratio ∈ {1.1, 1.189207115, 1.2}.
* **Reverse tests.** Each must make the mesh checks fail:
  * the twin's ramp with ratio^(j+1);
  * the C++ dual spacing taken as the primal (NU-G1b's N9 is the scene-level counterpart);
  * merging of overlapping regions disabled.

**NU-G1b / NU-G2** (GPU, maintainer; tolerances registered now, all `TODO(gpu)`):

* **N1.** The uniform default is byte-identical to main: open 7, PBC 5, fast 4/4, golden, far field CPU/GPU, and #25 /
  F6a / F6b if merged.
* **N2.** The existing graded layouts through the builder: node tables and every output file byte-identical to main.
* **N3.** The limitations-19 fix.
  * Cubic grids: byte-identical.
  * A dx ≠ dy run (dx:dy = 1:1.5, dielectric sphere, plane wave along z) shows max |ΔQext| / max Qext ≥ 1e-3 against
    the fixed build without the fix.
  * It shows ≤ 1e-4 between the fixed build and the uniform-fine reference. That reference is defined in NU-G1b's
    registration before its run.
* **N4.** dx:dy:dz = 1:1.5:2, dielectric sphere vs Mie, two refinements: the error decreases; band RMS at the finer
  ≤ 1e-3.
* **N5.** Two spheres far apart, two fine regions vs the uniform fine grid of the same domain: EXT/SCA max relative
  ≤ 1e-3.
* **N6.** Ramp reflection, vacuum plane wave, r = 1.1 / 1.2 / 1.3: ≤ the discrete lattice prediction × 1.5, monotonic
  in r.
* **N7.** pbc x/y graded grating vs uniform fine of the same period: max |ΔR|, |ΔT| ≤ 2e-3.
* **N8.** Vacuum net flux and lossless ABS on graded grids: at or below the floors measured on main (× 1.5).
* **N9.** Reverse `-DFDTD_NU_BUG=1` (primal instead of dual spacing in the E curl): N4 and N6 must fail.
* **Z.** PBC default ≤ 1.004 × main and ≤ 10677 µs/step (RTX 3060); graded open space vs uniform with the same cell
  count: info only.

### How the NU-G1a gates are implemented, and what was added

* **N0a and N0b**: `tests/unit/mesh_compare.py`.
  * 1000 random axes (seed 20261003): 1–4 regions each, snap on in 30 % of them, CPML keep ranges on 60 %.
  * Some sets are deliberately invalid: a bad ratio, a bad h, a region outside the axis, a region in a CPML range.
  * The C++ side is the unit-test binary in `build` mode, printing hex floats.
  * The invariants are checked in the script, independently of both builders.
  * Region coverage uses 1e-9 relative; the registration gives no tolerance for it.
* **Added before the first run** (stricter, not looser): N0a also compares the dual spacings, and N0b checks that every
  dual spacing is the mean of its two primal ones, bit for bit. Without it, the registered reverse test "dual spacing
  taken as the primal" would have nothing to fail.
* **N0c and N2h**: `tests/unit/mesh_builder_test.cc`.
  * N2h, open space: the combinations the old builder refuses are not valid combinations and are skipped (159 of 864).
  * N2h, pbc: the axis length is n = a + 2m + F + 30, i.e. 30 coarse intervals after the block. The registration
    does not fix n.
* **Reverse tests**: compile-time hooks `FDTD_MESH_BUG=1` and `FDTD_MESH_BUG=2` in the header, and the environment
  variable `FDTD_MESH_TWIN_BUG=1` in the twin. They are never set in a build.

### Results (CI container: g++ 13.3, Python 3.11; `mesh_checks.sh` takes about 15 s)

| gate | result |
|---|---|
| N0a | 524 accepted and 476 refused sets (gap 44, keep 46, ratio 70, region 316); identical spacings and codes: **pass** |
| N0b | every invariant on all 524 accepted sets: **pass** |
| N0c | all ten refusals with the expected code, the seven registered ones included: **pass** |
| N2h open space | 705 valid combinations, 0 differ: **pass** |
| N2h pbc block | 108 combinations (the exact-exponent case 2^(1/4) with coarse/fine = 8 included), 0 differ: **pass** |
| reverse: dual = primal | 1048 failures: **bites** |
| reverse: no merge | 361 failures: **bites** |
| reverse: twin ramp r^(j+1) | 545 failures: **bites** |

### Changes during development (recorded, not hidden; no gate or tolerance changed)

1. **Before the first run**: snapped blocks were first sized with round((hi − lo)/h). That can give cells coarser
   than h, against the registered N0b. They now use ceil, like plain blocks.
   * In the same step, colliding snapped regions became a refusal instead of a merge, because a merge would move
     their faces off the mesh lines (N0b).
2. **Run 1** passed every gate (209 accepted / 791 refused random sets). Gaps that were not whole coarse cells were
   then filled with c equal cells of G/c.
   * Trying the tool on the realistic axis above (a silicon layer between CPML ranges) gave a refusal: the CPML cells
     were stretched. With an irrational ramp length, that is the usual case, not an edge case.
   * The gap rule was changed to the one described above (only the cells next to the ramp are shrunk).
   * **Run 2** (the results table): every gate passes, and more random sets are accepted (524).

## What NU-G1a does not do

* **No scene uses it.** The scene hooks, the material fill on graded x/y and the limitations-§19 fix are NU-G1b; the
  GPU gates N1–N9 and Z belong there and in NU-G2.
* **The ratio is capped at 1.3.** The scenes' own limit is still `kMaxGradingRatio` = 1.2 (grid_axis.hpp); which limit
  a scene accepts is decided in NU-G1b with N6.
* **Snapped regions cannot be close together** (within their ramps): they are refused, not merged. Two adjacent
  features must be written as one region.
* **CI.** `.github/workflows/ci.yml` does not run `mesh_checks.sh` yet, and contributors do not edit workflows. The
  maintainer adds one line to the `cpu-physics` job: `- run: .github/ci/mesh_checks.sh`.
