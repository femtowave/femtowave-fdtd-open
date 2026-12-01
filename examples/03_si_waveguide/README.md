# Example 3 — A silicon strip waveguide at 1.55 µm

Launch the fundamental mode of a silicon strip and measure its propagation in the `waveguide` scene. The strip runs compare with the discrete mode prediction. A separate wide-strip run compares with the analytic slab solution.

[Installation guide](../../docs/install.md)

![Geometry: silicon strip in silica, mode source and monitor planes](figures/geometry.png)

## Physics background

**Light in a wire of glass and silicon.** A dielectric waveguide traps light in a core whose refractive index is
higher than its surroundings. Seen as rays, light hitting the core wall at a grazing angle undergoes *total internal
reflection*: from silicon (n = 3.48) into silica (n = 1.444) this happens for incidence angles greater than the critical
angle arcsin(1.444 / 3.48) ≈ 24.5° from the wall's normal (computed from the two indices). Seen as waves, only a
discrete set of field patterns, the **guided modes**, travel along the guide without changing shape; each mode has a
propagation constant β, and its effective index n_eff = β/k₀ lies between the cladding and core indices.

**Why 500 × 220 nm.** The large index contrast lets the core be far smaller than the free-space wavelength: at
1.55 µm the wavelength inside silicon is 1.55 / 3.48 ≈ 0.45 µm, about the width of the strip. A 220 nm silicon layer
on buried oxide (silicon-on-insulator, SOI) is a common wafer for silicon photonics, surrounded by silica. The **TE0** mode has its main electric field across the strip (along x); the figure below shows its
intensity, strongest in the core with evanescent tails in the silica and bright spots at the side walls where the
normal component of E jumps by the ratio of the permittivities (≈ 5.8).

The source launches the forward TE0 mode. The monitors measure upstream power and compare the downstream propagation constant with the discrete mode prediction. A wide strip approaches the infinite-slab limit.

![TE0 mode intensity of the two strips and where the launched power goes](figures/mode_and_power.png)

Top panel shows |E_t|² for the TE0 modes on the simulation grid (0.02 µm cells). The dashed line marks the 1/e² contour. The lower panel shows power at the monitor planes relative to incident power for the 0.50 µm fp64 runs. The forward launch sent a fraction of 7.9e-8 upstream. The deliberately reversed launch gave an upstream fraction of 1.005 (run 44261130236).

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

The waveguide scene runs the fixed step count set by `--steps`, here 10000. The `--auto-shutoff` option applies to other scenes. The wrapper calls `examples/registered/13_si_waveguide/run.sh` with the fixed-step configuration. See the [automatic shutoff guide](../../docs/autostop.md).

## Measured comparisons

| Quantity | 0.50 µm strip, fp64 / fp32 |
|---|---|
| Upstream power / incident power | 7.9e-8 / 7.9e-8 |
| Downstream mode-purity error | 1.7e-6 / 1.7e-6 |
| Relative difference in β from the discrete mode prediction | 1.1e-7 / 1.4e-7 |
| Incident-normalisation error | 4.3e-7 / 4.4e-7 |
| Amplitude change along the straight guide | 2.7e-7 / 2.8e-7 |
| \|T(fp32) − T(fp64)\| | 1.2e-8 |

These measurements are from run 44261130236 on an RTX 3060. For the 8.0 µm-wide strip in fp64, β measured 0.231898 rad/cell. The infinite-slab solution gives β_ref = 0.231200 rad/cell. The relative difference was 3.0e-3 (Tesla V100, job X2). The measurement selects the phase branch using the header's β.

## 1. Quick setting (default `run.sh`)

One run: the fp32 binary, width 0.50 µm, every other setting as in the table above.

```sh
examples/03_si_waveguide/run.sh
```

To run the same simulation independently, execute this block in Bash from the repository root after building the waveguide binary. It creates a concrete output directory, clears the deliberate-error hook as the wrapper does, checks for nonempty data, and checks the saved result:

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

**Run time:** 32 s on an RTX 3060 (job H007: two runs, 32 s each; the solver run
itself 35 s / 29 s for the two fp32 runs timed in job H005, with the longer time measured on the first run of that session).

The `Results:` line names a fresh `run.XXXXXXXX` folder under `examples/03_si_waveguide/out/`. Set `OUT` to change its parent folder. The folder keeps the data file and solver log. The console also reports the downstream backward-to-forward squared amplitude ratio and upstream-to-incident power ratio at the off-design frequencies, in ascending frequency order.

The quick simulation uses the 0.50 µm fp32 configuration from `validate`. Two standalone runs (job H007, RTX 3060) measured an upstream power ratio of 7.857e-8, mode-purity error of 1.705e-6, relative β difference of 1.439e-7, incident-normalisation error of 4.410e-7 and amplitude change of 2.759e-7. To plot the quick result, give the plotting script the single saved data file.

### Read the saved data

For a wrapper run, use the directory printed after `Results:`. The quick setting writes `w0.50_fp32.dat`; `validate` also writes `w0.50_fp64.dat`, `w0.40_fp32.dat`, `w0.40_fp64.dat` and the deliberately reversed `w0.50_h_sign_fp64.dat`. Each solver invocation has a companion `.dat.log` file.

The `.dat` file is whitespace-separated text, read by `tools/wg_gate.py`. Its first line identifies the waveguide output and contains `key=value` metadata. Relevant keys include `ks` (source plane), `beta` (predicted discrete propagation constant, radians per cell), `cos_half`, `lambda0_cells` and `n_eff`. Subsequent comment lines begin with `#`. The data records are:

```text
inc rel_freq A_inc_real A_inc_imag
plane k rel_freq P a_plus_real a_plus_imag a_minus_real a_minus_imag
```

`rel_freq` means frequency divided by design frequency minus one; `0` is the design frequency. Reconstruct each complex amplitude from its real and imaginary parts. `P` is the signed plane flux, while `a_plus` and `a_minus` are forward and backward modal amplitudes.

At each frequency, the incident normalization is `|A_inc|²` from that frequency's `inc` record. The plotted forward modal quantity is `|a_plus|²/|A_inc|²`. Use `P/|A_inc|²` for the signed plane-flux ratio. The downstream mode comparison relates plane flux to `|a_plus|² cos_half`. The upstream power metric uses the absolute plane flux divided by incident normalisation.

For this setup, plane 30 is upstream of source plane 50; planes 80 and 180 are downstream. The precision comparison uses the design-frequency transmission `T = |a_plus(180)|²/|A_inc|²` and compares fp32 with fp64. The off-design values describe leakage at the sampled frequencies. These ratios describe the monitored flux and modal content.

### Make it yours with standalone runs

Use standalone solver commands to change solver settings; the tutorial wrapper selects the registered quick or validation workflow. The following complete Bash block runs both registered widths in both precisions with concrete destinations under `out/manual/`. Existing files with these manual names are reused as output destinations.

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

The pair checker compares the fp32 and fp64 outputs. Use `run.sh validate` for the reverse launch and `EX13_S1=1` to add the slab comparison.

To plot the saved precision pairs, install the [plotting dependencies](../../docs/install.md#5-plot-saved-data-on-a-separate-machine) and run these commands from the repository root.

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

Each file gets a panel showing normalised forward modal power against relative frequency at the monitor planes. The standalone plotting command exits with status 2 if the plotting dependency is missing.

[Copy saved data and plot on a separate machine](../../docs/install.md#5-plot-saved-data-on-a-separate-machine).

Saved wrapper results can also be plotted without a GPU. On the plotting machine, use a checkout of the same revision, create `examples/03_si_waveguide/out/manual/`, and copy the matching `.dat` precision pair from the wrapper's `Results:` directory into it. The commands above then apply directly. Keep each pair at the same width and simulation settings, differing only in precision.

For further customisation, edit the standalone solver command and use a separate output destination for each configuration.

## 2. Validation setting (`run.sh validate`)

The validation setting runs both widths in both precisions and reverses the launch once with `h_sign`. Set `EX13_S1=1` to add one fp64 run with an 8.0 µm-wide strip and nx 495 for the slab comparison.

```sh
examples/03_si_waveguide/run.sh validate
EX13_S1=1 examples/03_si_waveguide/run.sh validate
```

Build both `bin/femtowave` and `bin/femtowave_fp64` with `tools/build_v1.sh`. With the plotting dependencies, the run folder contains `w0.50.png` and `w0.40.png`. Each plot shows the forward modal power |a+|²/|A_inc|² at each monitor plane over frequency for both precisions.

The five runs took 191 s on an RTX 3060 (run 44261130236) and 189 s on a second RTX 3060 (job H005). With the slab run included, the workflow took 195 s on a Tesla V100 (job X2).

## Source and frequency measurements

The following measurements use the CPU fp64 build except where noted. See [waveguide output and source details](../../docs/waveguide.md).

| Setting | Measurement |
|---|---|
| Reverse the launch (`FDTD_WG_BUG=h_sign`) | Upstream power ratio 1.005 on GPU (run 44261130236) and 1.0 on CPU |
| Leave out the H correction (`e_only`) | Upstream power ratio 0.25 |
| Use plain k₀ in the mode calculation (`k0_plain`) | Relative β difference 1.1e-4 |
| Sample away from the design frequency | Upstream power ratios 5.0e-5 / 4.6e-5 at −2 % / +2 % and 3.2e-4 / 2.8e-4 at −5 % / +5 % |

## Limits

- This example uses a straight guide with real, constant refractive indices. Its outputs are modal amplitudes and plane flux.
- The source profile is computed at the design frequency. See the upstream power measurements above for nearby frequencies.

[Verification record](../registered/13_si_waveguide/README.md)
