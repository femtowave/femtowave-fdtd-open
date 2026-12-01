# Example 3 — A silicon strip waveguide at 1.55 µm

**Scene:** `waveguide` · **References:** the mode solver's discrete prediction (consistency, W1–W5) and the exact
slab-waveguide solution (independent, S1) · **Run time:** quick setting **32 s** on an RTX 3060 (job H007, two runs, both 32 s); `run.sh validate` 191 s on an
RTX 3060 (five simulations, internal run 44261130236; 189 s in job H005 on a second RTX 3060) · **Code:** [`examples/registered/13_si_waveguide`](../registered/13_si_waveguide/)

New to femtowave? Install it first ([`docs/install.md`](../../docs/install.md)).

![Geometry: silicon strip in silica, mode source and monitor planes](figures/geometry.png)

## Physics background

**Light in a wire of glass and silicon.** A dielectric waveguide traps light in a core whose refractive index is
higher than its surroundings. Seen as rays, light hitting the core wall at a grazing angle undergoes *total internal
reflection*: from silicon (n = 3.48) into silica (n = 1.444) this happens for every ray steeper than the critical
angle arcsin(1.444 / 3.48) ≈ 24.5° from the wall's normal (computed from the two indices). Seen as waves, only a
discrete set of field patterns, the **guided modes**, travel along the guide without changing shape; each mode has a
propagation constant β, and its effective index n_eff = β/k₀ lies between the cladding and core indices.

**Why 500 × 220 nm.** The large index contrast lets the core be far smaller than the free-space wavelength: at
1.55 µm the wavelength inside silicon is 1.55 / 3.48 ≈ 0.45 µm, about the width of the strip. A 220 nm silicon layer
on buried oxide (silicon-on-insulator, SOI) is a common wafer for silicon photonics, and for these indices a strip
about 0.5 µm wide is expected to carry one quasi-TE mode at 1.55 µm (an expectation from the literature, not checked
by this example). The **TE0** mode has its main electric field across the strip (along x); the figure below shows its
intensity, strongest in the core with evanescent tails in the silica and bright spots at the side walls where the
normal component of E jumps by the ratio of the permittivities (≈ 5.8).

**What a mode source must do.** To study a waveguide device one launches exactly this mode, all of it going forward.
An inaccurate source profile excites backward waves, other modes or radiation, and an error in the discretisation or
the mode calculation shows up as a wrong β. These are what checks W1–W5 measure. The independent check S1 compares
with the analytic dispersion relation of an infinite slab: a very wide strip approaches that limit (the residual
finite-width error is part of what its 1 % tolerance allows).

![TE0 mode intensity of the two strips and where the launched power goes](figures/mode_and_power.png)

*Top: |E_t|² of the TE0 mode computed by femtowave's mode solver on the simulation grid (0.02 µm cells) for the two
strip widths; the dashed line is the 1/e² contour. Bottom: power through the three monitor planes relative to the
incident power, from the 0.50 µm fp64 runs: the normal launch sends 7.9e-8 of the power upstream, and the
deliberately reversed launch sends the power upstream (W1 = 1.005, internal run 44261130236), so W1 catches it.*

## Where it is used

* **Photonic integrated circuits.** The strip waveguide is the "wire" connecting every component on a silicon chip:
  couplers, splitters, ring resonators, modulators and photodetectors.
* **Optical transceivers in data centres** carry data over fibre at 1.3 and 1.55 µm; on-chip waveguides route the
  light between the laser, the modulators and the fibre coupler.
* **Sensing.** The evanescent tail outside the core feels the surrounding medium, so a change in refractive index
  (a bound molecule, a gas) shifts β; this is the basis of waveguide and ring-resonator biosensors.
* **Beam steering and LiDAR** (optical phased arrays), **nonlinear optics** (tight confinement raises the intensity)
  and **quantum photonics** (single photons routed on chip) all start from the same guided mode.

## What is simulated

A straight silicon strip (n = 3.48) buried in silica (n = 1.444). Its fundamental guided mode (TE0), computed by
femtowave's mode solver, is launched at one plane and travels along +z. Monitors before and after the source record
what goes where.

| | value |
|---|---|
| strip | 0.50 × 0.22 µm silicon in silica; `validate` adds a second width, 0.40 µm |
| wavelength | 1.55 µm, a pulse with relative spectral half-width 0.05 |
| grid | 0.02 µm cells, 120 × 100 × 230 cells, CPML 12 cells on all six faces |
| source and monitors | TE0 mode source at plane 50; monitors at planes 30 (upstream), 80 and 180 (downstream) |
| run | **a fixed 10000 steps**, Courant number 0.5 |

**How runs stop.** The waveguide scene always runs the step count given by `--steps`, here 10000. The automatic
shutoff of the other scenes (`--auto-shutoff`, [`docs/autostop.md`](../../docs/autostop.md)) does not act in this
scene; `examples/registered/13_si_waveguide/run.sh` does not pass the flag.

## How it is checked

| check | what | tolerance (fp64 / fp32) | measured, 0.50 µm, fp64 / fp32 (RTX 3060, internal run 44261130236) |
|---|---|---|---|
| W1 | power going upstream / incident power | 1e-4 / 1e-4 | 7.9e-8 / 7.9e-8 |
| W2 | downstream mode-purity error | 1e-4 / 1e-4 | 1.7e-6 / 1.7e-6 |
| W3 | β vs the mode solver's discrete prediction (relative) | 1e-6 / 1e-5 | 1.1e-7 / 1.4e-7 |
| W4 | incident-normalisation error | 1e-4 / 1e-4 | 4.3e-7 / 4.4e-7 |
| W5 | amplitude change along the straight guide | 1e-5 / 1e-4 | 2.7e-7 / 2.8e-7 |
| E2 | \|T(fp32) − T(fp64)\| | 1e-4 | 1.2e-8 |
| reverse | `FDTD_WG_BUG=h_sign` (launched backwards) must fail W1 | — | W1 = 1.005: fails, as it must |
| S1 | β vs the exact TE0 mode of an infinite slab, 8.0 µm-wide strip (fp64) | 1 % (fixed 2026-11-19 before any S1 run) | 3.0e-3 (Tesla V100, HPC job X2); the control at 1.05 × β_ref fails, as it must |

W1–W5 compare the simulation with the mode that was injected, so they are consistency checks. **S1 is the
independent check:** β_ref = 0.231200 rad/cell from the slab dispersion relation, β measured 0.231898 rad/cell. Its
1 % tolerance was registered in advance, not derived from a convergence study, and its phase-branch selection uses
the header's β. The 0.40 µm results and every definition are in the
[detailed README](../registered/13_si_waveguide/README.md).

## 1. Quick setting (default `run.sh`)

One run: the fp32 binary, width 0.50 µm, every other setting as in the table above.

```sh
examples/03_si_waveguide/run.sh            # one fp32 run, then W1–W5 at the registered fp32 tolerances
```

To run the same simulation independently, execute this block in Bash from the repository root after building the waveguide binary. It creates a concrete output directory, clears the deliberate-error hook as the wrapper does, checks for nonempty data, and applies the registered fp32 gates:

```sh
mkdir -p examples/03_si_waveguide/out/manual &&
(
   unset FDTD_WG_BUG
   bin/femtowave --scene waveguide --dx-um 0.02 --lambda-um 1.55 --wg-height-um 0.22 --n-core 3.48 --n-clad 1.444 \
      --nx 120 --ny 100 --nz 230 --pml 12 --pml-smax 2.2 --courant 0.5 --steps 10000 --bandwidth 0.05 \
      --src-k 50 --mon-k 30,80,180 --wg-width-um 0.50 --out examples/03_si_waveguide/out/manual/w0.50_fp32.dat
) &&
test -s examples/03_si_waveguide/out/manual/w0.50_fp32.dat &&
python3 tools/wg_gate.py examples/03_si_waveguide/out/manual/w0.50_fp32.dat --profile gpu32
```

The manual block uses the fixed filename above. The fresh `run.XXXXXXXX` directories and saved console logs described below are created by `run.sh`.

The quick run is judged by `tools/wg_gate.py --profile gpu32`: W1–W5 at the fp32 tolerances of the table
(1e-4, 1e-4, 1e-5, 1e-4, 1e-4), not a new bound.

**Run time:** 32 s on an RTX 3060 (job H007: two runs, 32 s each; the solver run
itself 35 s / 29 s for the two fp32 runs timed in job H005, where the first run of a session is the slower one).

**What you will see:** first a `Results:` line naming a fresh `run.XXXXXXXX` folder under `examples/03_si_waveguide/out/` (the wrapper sets `OUT` there; set `OUT` yourself to change the parent folder), then the wrapper's `Running:` line. The run folder keeps the data file and the solver's console log. After the simulation the gate prints one `ok`/`FAIL` line per check W1–W5 with its value and tolerance, then `reported:` lines for the downstream backward-to-forward squared amplitude ratio and the upstream-to-incident power ratio at the off-design frequencies, in ascending frequency order; these are reported, not gated. The wrapper ends with `Example exit status: 0 (0=PASS, 1=FAIL, 2=VOID)` when every check passes. The quick setting makes no plot.
This is the same command as the 0.50 µm fp32 run of `validate`. **Measured (job H007, RTX 3060, two standalone runs):**
W1 7.857e-8, W2 1.705e-6, W3 1.439e-7, W4 4.410e-7, W5 2.759e-7, the fp32 column of the table to every printed digit. No plot is made in this setting. The precision-pair workflow below uses saved data from both binaries; the plotting script can also plot a single saved file.

**Accuracy, stated plainly.** This setting shows a clean launch and propagation at the mode solver's β. It does not
include the independent slab check S1 or the fp32/fp64 comparison E2.

### Read the saved data

For a wrapper run, use the directory printed after `Results:`. The quick setting writes `w0.50_fp32.dat`; `validate` also writes `w0.50_fp64.dat`, `w0.40_fp32.dat`, `w0.40_fp64.dat` and the deliberately reversed `w0.50_h_sign_fp64.dat`. Each solver invocation has a companion `.dat.log` file.

The `.dat` file is whitespace-separated text, read by `tools/wg_gate.py`. Its first line identifies the waveguide output and contains `key=value` metadata. Relevant keys include `ks` (source plane), `beta` (predicted discrete propagation constant, radians per cell), `cos_half`, `lambda0_cells` and `n_eff`. Subsequent comment lines begin with `#`. The data records are:

```text
inc rel_freq A_inc_real A_inc_imag
plane k rel_freq P a_plus_real a_plus_imag a_minus_real a_minus_imag
```

`rel_freq` means frequency divided by design frequency minus one; `0` is the design frequency. Reconstruct each complex amplitude from its real and imaginary parts. `P` is the signed plane flux, while `a_plus` and `a_minus` are forward and backward modal amplitudes.

At each frequency, the incident normalization is `|A_inc|²` from that frequency's `inc` record. The plotted forward modal quantity is `|a_plus|²/|A_inc|²`. It differs from the signed plane-flux ratio `P/|A_inc|²`: W2 checks the discrete relation between plane flux and `|a_plus|² cos_half`. W1 uses the absolute upstream plane flux divided by incident normalization.

For this setup, plane 30 is upstream of source plane 50; planes 80 and 180 are downstream. E2 uses the design-frequency transmission `T = |a_plus(180)|²/|A_inc|²` and compares fp32 with fp64. Off-design leakage is reported without an acceptance gate. These quantities do not establish a complete power-conservation budget.

### Make it yours with standalone runs

Use standalone solver commands to change solver settings; the tutorial wrapper selects the registered quick or validation workflow. The following complete Bash block runs both registered widths in both precisions with concrete destinations under `out/manual/`. It reproduces registered configurations rather than introducing a new accuracy or convergence claim. Existing files with these manual names are reused as output destinations.

```sh
(
   unset FDTD_WG_BUG
   mkdir -p examples/03_si_waveguide/out/manual || exit
   for width in 0.50 0.40; do
      for precision in fp32 fp64; do
         case "$precision" in
            fp32) binary=bin/femtowave ;;
            fp64) binary=bin/femtowave_fp64 ;;
         esac
         target="examples/03_si_waveguide/out/manual/w${width}_${precision}.dat"
         "$binary" --scene waveguide \
            --dx-um 0.02 --lambda-um 1.55 \
            --wg-height-um 0.22 --n-core 3.48 --n-clad 1.444 \
            --nx 120 --ny 100 --nz 230 \
            --pml 12 --pml-smax 2.2 --courant 0.5 \
            --steps 10000 --bandwidth 0.05 \
            --src-k 50 --mon-k 30,80,180 \
            --wg-width-um "$width" --out "$target" \
            >"$target.log" 2>&1 || exit
         test -s "$target" || exit
      done
      python3 examples/registered/13_si_waveguide/judge.py check \
         "examples/03_si_waveguide/out/manual/w${width}_fp32.dat" \
         "examples/03_si_waveguide/out/manual/w${width}_fp64.dat" \
         --gate tools/wg_gate.py || exit
   done
)
```

The pair checker applies the existing W1–W5 profiles, reports E1 and checks E2. This manual block does not perform the reverse-launch test or S1; use `run.sh validate` and its documented S1 option for those checks.

To plot the saved precision pairs, run from the repository root with NumPy and Matplotlib installed:

```sh
python3 examples/registered/13_si_waveguide/plot.py \
   examples/03_si_waveguide/out/manual/w0.50_fp32.dat \
   examples/03_si_waveguide/out/manual/w0.50_fp64.dat \
   --out examples/03_si_waveguide/out/manual/w0.50.png

python3 examples/registered/13_si_waveguide/plot.py \
   examples/03_si_waveguide/out/manual/w0.40_fp32.dat \
   examples/03_si_waveguide/out/manual/w0.40_fp64.dat \
   --out examples/03_si_waveguide/out/manual/w0.40.png
```

Each file gets a panel showing normalized forward modal power against relative frequency at the monitor planes. If Matplotlib is missing, standalone `plot.py` writes an error to stderr and exits with status 2. If plotting fails, the `run.sh` runner prints `Optional plotting failed...` to stderr and keeps the numerical verdict.

[Copy saved data and plot on a separate machine](../../docs/install.md#5-plot-saved-data-on-a-separate-machine).

Saved wrapper results can also be plotted without a GPU. On the plotting machine, use a checkout of the same revision, create `examples/03_si_waveguide/out/manual/`, and copy the matching `.dat` precision pair from the wrapper's `Results:` directory into it. The commands above then apply directly. Keep each pair at the same width and simulation settings, differing only in precision.

For further customization, edit the standalone solver command and use a separate output destination for each configuration. Changes to cell size, geometry, run length, domain or CPML require their own verification; the registered results do not establish their accuracy or convergence. Fix any new tolerances before running, retain failed results, and keep W1–W5 consistency distinct from S1's independent slab-limit comparison.

## 2. Validation setting (`run.sh validate`)

This name identifies the configurations and checks below; it does not imply acceptance beyond the recorded gates.
The exact-slab check S1 runs only when requested with `EX13_S1=1`.

```sh
examples/03_si_waveguide/run.sh validate             # five simulations, W1–W5, E1, E2, reverse test, plots
EX13_S1=1 examples/03_si_waveguide/run.sh validate   # also S1 (one more fp64 run, 8.0 µm wide, nx 495)
```

- Both widths in both precisions, then the `h_sign` reverse test, and S1 if asked for. Per width, if Matplotlib is
  installed, a plot of the forward mode power |a+|²/|A_inc|² at each monitor plane against frequency, fp32 and fp64 side by side (`w0.50.png`, `w0.40.png` in the run folder).
- Both `bin/femtowave` and `bin/femtowave_fp64` are needed (`tools/build_v1.sh`).
- **Measured:** 191 s on an RTX 3060 for the five runs (internal run 44261130236); 189 s on a second RTX 3060 (job H005, same
  five runs, every check as in that run). On a Tesla V100 with S1 included, 195 s (HPC job X2); every W1–W5, E2,
  reverse-test and S1 check passed. The RTX 3060 time with S1 has not been measured.
- Quote the fp64 numbers, the cell size, and the fact that W1–W5 are consistency checks against the injected mode.

**Open points:**
- No mesh, time-window, transverse-domain or CPML convergence study is part of this example.
- The fixed 10000 steps have not been compared with a longer run.

## 3. Settings that go wrong (measured)

These are the test-only errors injected with `FDTD_WG_BUG`, plus the off-design leakage. Except the GPU reverse test,
they were measured on the CPU fp64 build ([`docs/waveguide.md`](../../docs/waveguide.md)). No scan of user settings
(step count, CPML thickness, cell size) has been measured for this example.

| setting | what you observe | number | source |
|---|---|---|---|
| incident H negated (`h_sign`: launched backwards) | the power goes upstream; W1 fails | W1 = 1.005 (GPU); 1.0 (CPU) | internal run 44261130236; docs/waveguide.md |
| E-only source (`e_only`: the H correction left out) | it radiates both ways; W1 fails | W1 = 0.25 | docs/waveguide.md (CPU fp64) |
| mode solved with plain k₀ (`k0_plain`) instead of the leapfrog k̃₀ | wrong β; W3 fails | 1.1e-4 against 1e-6 | docs/waveguide.md (CPU fp64) |
| reading results away from the design frequency | power leaks upstream; the profile is exact only at the design frequency | 5.0e-5 / 4.6e-5 at −2 % / +2 %; 3.2e-4 / 2.8e-4 at −5 % / +5 % | docs/waveguide.md (CPU fp64) |

## Verdict

- **Good:** for the 0.50 µm strip the W1–W5 consistency metrics range from 7.9e-8 to 1.7e-6 in both precisions (table above), a reverse test that must fail does fail, and
  an independent analytic check (S1, slab limit) passes at 3.0e-3 against a 1 % tolerance fixed before the run.
- **Bad:** the independent reference covers only the wide-strip slab limit, with a 1 % tolerance that was not derived
  from a convergence study and a branch choice that uses the header's β. The 0.50 µm strip itself is checked only
  against its own injected mode, and the run length is a fixed 10000 steps without an automatic shutoff or a
  convergence check.

## Limits

* Constant refractive indices (no dispersion, no loss) and a straight guide only; no ports or S-parameters.
* The mode profile is exact at the design frequency only.
* No mesh, time-window or domain-size convergence study is part of this example.
