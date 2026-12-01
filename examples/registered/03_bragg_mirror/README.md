# Example 3 — quarter-wave Bragg mirror (distributed Bragg reflector)

Eight pairs of lossless quarter-wave layers in vacuum, at normal incidence, compared with the exact transfer-matrix
solution. The stack is `vacuum | (H L)^8 | vacuum` with n_H = 2.0 (ε = 4) and n_L = 1.5 (ε = 2.25), quarter-wave at
λ₀ = 72 cells, inside the 40–100-cell band that example 2 part b uses.

```sh
tools/build_v1.sh                         # once
examples/registered/03_bragg_mirror/run.sh           # one run, about 40 s on an RTX 3060
```

Results go to `examples/registered/03_bragg_mirror/out/` (set `OUT=` to change it), with a plot in
`out/bragg_mirror_example.png`.

**Reference and tolerance, fixed before the first run** (the same ruler and the same numbers as example 2 part b):

| check | metric | tolerance |
|---|---|---|
| femtowave vs the exact discrete-lattice TMM (`tools/o4gate.py dtmm`) | max(\|R − R_d\|, \|T − T_d\|) over every frequency | 1e-4 |
| energy conservation (lossless stack) | max\|R + T − 1\| | 1e-4 |
| reverse test: the same run judged against a stack whose first H layer is one cell thicker | as the first row | must **fail** |

`run.sh` exits 0 only if the first two are within 1e-4 and the reverse test fails.

## The command

```sh
femtowave --scene pbc-oblique --nx 2 --ny 2 --nz 400 \
    --layer 115.5 124.5 4 --layer 124.5 136.5 2.25 --layer 136.5 145.5 4 --layer 145.5 157.5 2.25 \
    --layer 157.5 166.5 4 --layer 166.5 178.5 2.25 --layer 178.5 187.5 4 --layer 187.5 199.5 2.25 \
    --layer 199.5 208.5 4 --layer 208.5 220.5 2.25 --layer 220.5 229.5 4 --layer 229.5 241.5 2.25 \
    --layer 241.5 250.5 4 --layer 250.5 262.5 2.25 --layer 262.5 271.5 4 --layer 271.5 283.5 2.25 \
    --taper 0.5 --lref 60 --deg 0 --pol s --nf 241 --steps 32000 --out dbr.dat
```

`run.sh` builds the `--layer` list from `reference.py layers`, so the run and its references are always the same
stack.

## Scene used for the registered run

The registered run uses `--scene pbc-oblique` with `--layer z0 z1 eps` for the lossless layers
and `--deg 0` for normal incidence. See [oblique-scene inputs](../../../docs/pbc_oblique.md).
At normal incidence, `--scene pbc` also supports stacks of layered shapes via
[`--structure`](../../../docs/structure_file.md#implemented-now-pbc).

**Why the reference is not `tools/tmm.py`.** `tools/tmm.py` describes a single film (air | film | air) and refuses a
`pbc-oblique` output file by design. The reference for this scene is `tools/o4gate.py dtmm`, the exact transfer
matrix of the *discrete* grid, which takes any number of layers. It is the same judge example 2 part b uses. For the
plot, `reference.py` also computes the textbook *continuous* TMM (characteristic matrices) of the same stack.

## Grid, layers and run length

Everything is in cell units (dx = 1, c = 1, time step 0.5 at the default Courant number); see `docs/pbc_oblique.md`.

* **Layers.** Quarter-wave at λ₀ = 72 cells gives d_H = 72 / (4 · 2.0) = 9 cells and d_L = 72 / (4 · 1.5) = 12 cells,
  both whole numbers. λ₀ = 60 (example 2's `--lref`) would give d_H = 7.5, which the grid cannot hold exactly. The
  boundaries sit on half-integers, as in example 2, so each layer holds a whole number of E samples. The stack runs
  from z = 115.5 to 283.5 (168 cells), with at least 65 cells of vacuum to the reflection plane (z = 50) and 76 to the
  transmission plane (z = 360). Every layer stays clear of the CPML (30 cells at each end): the scene's page says a
  layer that continues into the CPML has not been validated, so the stack has vacuum on both sides and no substrate.
* **Resolution.** At the short end of the band (λ = 40 cells), a wavelength in the H layers is 20 cells; at λ₀ it is
  36 cells in H and 48 in L. The gate compares with the discrete-grid TMM, so the grid's own dispersion is not part of
  the error. How far the grid is from the continuous stack is shown on its own: the discrete and continuous TMM
  differ by up to 3.5e-2 in R and T, mostly on the steep stop-band edges (`reference.py`, measured), and the discrete
  peak sits at 72.05 instead of 72.00 cells.
* **Frequencies.** 241 (`--nf 241`, uniform in ω over 40–100 cells), so the stop-band edges and the side lobes are
  resolved (the default is 61).
* **Run length.** 32000 steps with the `--taper 0.5` window that every validation of this scene uses. Run length was
  chosen by the manual's [result checks](../../../docs/manual.md#11-is-my-result-right), with the CPU build of the same per-cell code (`ci_bin/femtowave_cpu`,
  fp64, `.github/ci/cpu_checks.sh`). Each value below is the first gate row (vs discrete TMM, max over 241
  frequencies); R + T − 1 is the same size:

  | steps | vs discrete TMM | max\|R + T − 1\| |
  |---|---|---|
  | 16 000 | 2.5e-5 | 2.7e-5 |
  | 32 000 | 3.3e-6 | 3.4e-6 |
  | 64 000 | 3.3e-6 | 3.4e-6 |

  16 000 steps already passes, but its error is set by the run length (the field near the band edges is still
  ringing). From 32 000 steps on, the result no longer changes.

## What you should see

The plot shows R and T from 40 to 100 cells: femtowave as markers, the discrete TMM as lines, the continuous TMM
dotted.

* **The stop band:** R rises to a flat-topped plateau around λ₀ = 72 cells with T near zero, flanked by side lobes
  whose zeros of R are T = 1. From `reference.py stopband` (discrete TMM, the curve femtowave is judged against):

  | quantity | discrete TMM | continuous TMM |
  |---|---|---|
  | peak R | 0.9617 at 72.05 cells | 0.9607 at 72.00 cells |
  | R ≥ half its peak | 63.82 – 82.74 cells | 63.78 – 82.65 cells |
  | centre (mid-point in ω) | 72.06 cells | 72.00 cells |
  | width Δω / ω_c (half-peak) | 0.2581 | 0.2576 |

  The width of the stop band of an *infinite* quarter-wave stack is Δω / ω₀ = (4/π) asin((n_H − n_L)/(n_H + n_L)) =
  0.1825. That counts only where R → 1. The half-peak width of an 8-pair stack also counts the steep flanks, so it is
  wider. These are two different definitions, not a disagreement.
* **The numbers:**

  | run | vs discrete TMM | max\|R + T − 1\| | reverse test | wall time |
  |---|---|---|---|---|
  | CPU build, fp64 (`ci_bin/femtowave_cpu`, this container; not the production binary) | 3.3e-6 | 3.4e-6 | 1.1e-1, fails as it must | 27 s for `run.sh` |
  | `bin/femtowave` (fp32, RTX 3060) | 3.4e-6 | 4.2e-6 | 1.1e-1, fails as it must | 38 s for `run.sh` |
  | `bin/femtowave_fp64` (RTX 3060) | 3.3e-6 | 3.4e-6 | 1.1e-1, fails as it must | 34 s for `run.sh` |

  The GPU rows were measured in maintainer job 456 (production build for sm_86, criteria registered before the run): the
  fp32 and fp64 GPU runs and the fp64 CPU run all agree with the discrete TMM to 3.3e-6 to 3.4e-6, and R + T = 1 to
  within 4.2e-6.

## Files

* `run.sh` — the run, the three checks above, the reference curves, the plot.
* `reference.py` — the stack (one source for the run and the references), the discrete TMM (through
  `tools/o4gate.py`) and the continuous TMM at the run's frequencies or on a fine grid, and the stop-band numbers.
* `plot.py` — R and T from femtowave and both TMMs on one plot, saved as `out/bragg_mirror_example.png`.

## Changing it

* Another number of pairs, other indices or another design wavelength: `N_PAIRS`, `N_H`, `N_L`, `LAMBDA0` at the top
  of `reference.py`. Keep d_H and d_L whole numbers, and keep the stack between the reflection and transmission planes
  (`--nz` larger if needed). The tolerance stays 1e-4. Check the run length again (the table above): more pairs or a
  larger index contrast make the band edges ring longer.
* Oblique incidence: `--deg` and `--pol s|p`, then judge only rows up to 50° as example 2 does (`o4gate.py dtmm FILE pol
  50 1e-4 ...`).
