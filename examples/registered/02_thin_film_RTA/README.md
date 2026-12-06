# Thin film: reflection, transmission, absorption

A single film in air, compared with the analytic transfer-matrix (Airy) solution. Two parts:

* **a)** an absorbing film at normal incidence with `--scene pbc`: doped silicon (a Drude metal in the infrared),
  2.4 µm thick, 20–40 THz;
* **b)** a lossless film at oblique incidence with `--scene pbc-oblique`: ε = 2.25, at 0° and at 30° in s and p.

```sh
tools/build_v1.sh                         # once
examples/registered/02_thin_film_RTA/run.sh          # both parts, about 10 seconds on an RTX 3060
examples/registered/02_thin_film_RTA/run.sh a        # part a: normal-periodic, GPU
examples/registered/02_thin_film_RTA/run.sh b        # part b: oblique-periodic, GPU binary
```

For a CPU run of part b, [build the CPU driver](../../../docs/install.md#start-without-an-nvidia-gpu)
and run from the repository root:

```sh
FW="$PWD/ci_bin/femtowave_cpu" OUT="$PWD/ci_bin/film_cpu" examples/registered/02_thin_film_RTA/run.sh b
```

`FW` selects the executable. Supply an absolute path, particularly for part a, which changes working directories.
Results default to `examples/registered/02_thin_film_RTA/out/` or the explicit `OUT`. The script uses
`${PYTHON:-python3}` for the comparisons and the optional `thin_film_example.png` plot.

![a) FDTD against TMM (dotted), b) the lossless film at 0 and 30 degrees](../../../docs/assets/example2_thin_film.png)

In a full run, part a measured R/T differences of 9.5e-4 / 9.8e-4 at 20 nm and about 3.8e-3 at 40 nm (ratios 3.98 / 3.86). Part b differed from the discrete TMM by 1.8e-6 to 3.4e-6, with R + T − 1 ≤ 2.5e-6.

## Part a — absorbing film, normal incidence

```sh
femtowave --scene pbc --radius-um 100 --height-um 2.4 --nx 8 --ny 8 --dx-nm 20 --dy-nm 20 --dz-nm 20 \
          --pml-thickness 24 --src-from-pml 4 --src-to-mon 20 --mon-to-obj 56 --nfreq 500 --nmax 40000 --auto-stop-enabled 0
```

How this describes a film: the periodic scene places a cylinder in each unit cell. A cylinder of radius 100 µm in a
cell only 8 × 8 cells wide (160 nm) fills the whole cell, so it *is* a uniform layer of thickness `--height-um`. The
material is the built-in Drude (ε∞ 11.68, ωp 8.570×10¹³ rad/s, γ 1.888×10¹³ rad/s), the same as
`materials/si_drude.json`. `--auto-stop-enabled 0` makes the run length exactly `--nmax`.

The spectra file has the columns `freq_THz R T A …`. The script runs the film twice, with 20 nm and 40 nm cells:

| cell | max\|ΔR\| | max\|ΔT\| | tolerance |
|---|---|---|---|
| 20 nm | 9.5e-4 | 9.8e-4 | 2e-3 |
| 40 nm | 3.8e-3 | 3.8e-3 | (report) |

Halving the cell divides the error by about four: the scheme is second order, and that was measured against an exact
solution, not between two numerical runs. At 80 nm the error is 1.5e-2 and the result exceeds the 2e-3 limit, as expected
(`tools/verify_pbc_tmm.sh` runs that reverse test).

**About A.** The periodic scene reports A = 1 − R − T. So A carries no information that R and T do not already carry,
and "R + T + A = 1" is an identity, not a check. The script judges R and T.

## Part b — lossless film, oblique incidence

```sh
FW="${FW:-$PWD/bin/femtowave}"      # or set FW="$PWD/ci_bin/femtowave_cpu"
PYTHON="${PYTHON:-python3}"
"$FW" --scene pbc-oblique --nx 2 --ny 2 --nz 400 --layer 199.5 224.5 2.25 --taper 0.5 --lref 60 \
          --deg 30 --pol s --steps 16000 --out b_s30.dat
"$PYTHON" tools/o4gate.py dtmm b_s30.dat s 50 1e-4 199.5,224.5,2.25
"$PYTHON" tools/o4gate.py cons b_s30.dat 50 1e-4
```

This scene works in **cell units** (see `docs/pbc_oblique.md`): the film is 25 cells thick, the band is 40–100 cells,
and the angle is 30° at the reference wavelength of 60 cells. The in-plane wavevector is fixed, so the angle changes
across the band (each output row has its own angle in degrees, column 4). Both checks use the inclusive interval
from 0° to 50° for the two oblique runs and from 0° to 90° for `n0`, whose propagating rows are all at 0°.
The generated plot marks the angle-selected rows with dots. The comparison prints `max(|R-Rd|,|T-Td|)`, and the
conservation check prints `max|R+T-1|`. Each reports its row count and `tol 0.0001`. A value at or below the
tolerance passes (exit 0). Above it the tool exits 1 and reports that the tolerance was exceeded. An unjudgeable spectrum gives exit 2.

| run | vs exact discrete TMM | max\|R + T − 1\| | tolerance |
|---|---|---|---|
| normal, s | 1.2e-6 to 1.8e-6 | 8e-7 | 1e-4 |
| 30°, s | 3.4e-6 to 3.7e-6 | 2e-6 | 1e-4 |
| 30°, p | 1.0e-6 to 2.6e-6 | 6e-7 | 1e-4 |

(The ranges are fp64 CPU and fp32 GPU runs of the same code.) Here R and T are measured independently (R from the
reflected field, T from the transmitted one), so for a lossless film R + T = 1 **is** a real check.

The part-b reference includes the grid's own dispersion and uses the recorded time step. To assess accuracy against
the continuum, compare with a continuum reference and repeat with a refined grid at the same physical geometry and
angles. To assess time-window convergence, compare spectra from progressively longer runs on the same grid.

## Changing it

* Another thickness: `--height-um` (part a) or the two numbers after `--layer` (part b, in cells).
* Another material in part a: `--material-json materials/<file>.json`, and give the same file to
  `tools/tmm.py compare … --material-json`.
* Another angle or polarisation in part b: `--deg`, `--pol s|p`, `--phi` (azimuth). Above about 60° use 32000 steps.
* Another orientation: `--direction` right after `--scene` (part a: any of ±x, ±y, ±z with `--polarization`; part b:
  `+z` or `-z`, positions still in your coordinates). T is the same from either side of any stack, and so is R
  when nothing absorbs; for an absorbing, asymmetric stack R depends on the side, so the direction is a real input.
* Absorbing films at oblique incidence are not available yet: `--scene pbc-oblique` takes real ε only.
