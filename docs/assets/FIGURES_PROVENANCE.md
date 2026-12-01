# Landing page figure provenance

The hero is 1600 × 1000 pixels. Each thumbnail is 960 × 480 pixels. All five
use a white background and 200 dpi. The run IDs below identify jobs on a
GeForce RTX 3060. Paths are relative to the returned job archives, except for
the tracked RCWA reference and the locally regenerated launch-mode profile.
LF4H3 ran on 2026-11-24 UTC. The three saved jobs ran on 2026-11-22 UTC.

| PNG | Job and settings | Data used |
|---|---|---|
| `hero_fdtd.png` | LF4H3, registered open-space sphere case d, fp32, 64 nm cells, 156 cells per axis, 25-cell CPML, sphere shutoff level 1e-3. Frequency-domain amplitude at 6083 nm. | `sphere/sphere_plane.bin`, `sphere/log.txt`, `sphere/zns_r1300.json`, `vacuum/sphere_plane.bin` |
| `ex1_thumb.png` | EX1D, registered case d, fp32, 64 nm cells, sphere radius 1.3 µm, refractive index 2.25, 4.4–8.0 µm output band. | `d/fdtd_spectra_opt20_baselinecli_structure.dat`, `d/mie.dat`, `d/zns_r1300.json`, `d/log.txt` |
| `ex2_thumb.png` | EX4M, registered periodic-cylinder quick run, fp32, 40 nm cells, 7 µm period, 1.6 µm radius, 2.4 µm height, 20–40 THz, 192-cell CPML along z. | `ex2_out/dx40/spectra.dat`, `ex2_out/dx40/log.txt`, `examples/registered/14_doped_si_cylinders/reference_rcwa_M15.dat` |
| `ex3_thumb.png` | EX4M, registered waveguide validation, fp32, 0.50 µm width, 0.22 µm height, 20 nm cells, design wavelength 1.55 µm. | `ex3_out/run.Zb3Ad01h/w0.50_fp32.dat`, `w0.50_fp32.dat.log` in the same directory, and `wg_mode.txt` regenerated as below |
| `ex4_thumb.png` | EX4R, registered Case D quick run, fp64, wavelength 500 nm, 4 nm cells, 12000 forward and 6000 adjoint steps. | `walk_ex4.txt` and `ex4_out/case_d.KaAQwdmp/` (replay inputs below) |

The hero averages neighbouring samples of each complex electric-field DFT
component onto common Yee nodes and takes the vector magnitude on the centre
x–z plane (`y = 0`). It divides each magnitude by the co-located magnitude at
the origin in the vacuum run, measured with the same grid, source, frequency
and DFT time window. The ratio is dimensionless. The plot shows the total field
inside the TF/SF seams, outlines the sphere using the run's structure file
and marks the incident +z direction.

The sphere reached the registered shutoff level after 37,888 steps. The
401-sample spectrum is byte-identical to EX1D. The Mie comparison measured
0.4171% extinction error and 0.4085% scattering error against the registered
0.9% tolerances.

The Example 2 and 3 thumbnails switched from EX23 to EX4M when the model panels
were added. EX4M provides the geometry and launch metadata from the same runs as
the plotted spectra, with the Q1 and waveguide validation records in one archive.
The periodic-cylinder spectrum has the same SHA-256 in both archives. The
waveguide thumbnail uses the EX4M modal data and its matching run log.

The periodic-cylinder panel pairs a transverse view of the registered cell with
R, T and A from the quick-run spectrum. The optional periodic field monitor was
disabled for that saved run. Its Q1 verdict and the waveguide validation verdict
remain in the EX4M log. EX4M also contains a separate Case D attempt with a VOID
decay verdict. EX4R supplies the successful Case D data displayed here.

The waveguide spectrum uses the forward TE₀ modal amplitude at the last monitor,
`k = 180` (z = 3.6 µm), at relative frequencies −0.05, −0.02, 0, +0.02 and +0.05.
The horizontal axis shows `f = (1 + rel_freq)c/λ₀` in THz. Each squared amplitude
uses the same reference, the squared incident amplitude at the design frequency
(193.4 THz). The spectrum therefore includes the launch pulse bandwidth. The
left panel shows the transverse launch eigenmode from the existing mode solver.
The scene writes modal monitor spectra. Spatial fields and time-domain
field snapshots are unavailable in this scene.

The Case D objective divides forward power through the patch by the power through
the same patch in vacuum. The renderer recomputes the objective and the gradient
from the archived DFT arrays and checks all ten values against the job log.
The plot uses every objective as printed by the log, including the dip to
1.782710430 at evaluation 3. The log's `pair  3:` line identifies the third
forward/adjoint evaluation. The lines beginning with `pair` record evaluations.
Acceptance comes from `callback(xk)` in `python/femtowave/optimize.py`, specifically
`accepted.append((len(accepted) + 1, J, xh.copy(), evaluation_index))`. The
Case D log itself prints no per-evaluation acceptance flag. The renderer
replays the registered L-BFGS-B search with the saved values, verifying
the trial permittivities within 1e-12 and recovering seven accepted iterations
from evaluations 2, 4, 6, 7, 8, 9 and 10. Hollow circles mark evaluations 3
and 5. The initial square and final circle show objectives 3.261762448 and
3.326053527. The left panel shows the 400 nm square central x–z cross-section
of the domain, 48 nm CPML, incident TF/SF plane at z = −144 nm, 248 × 232 nm
uniform box and 84 nm-wide patch centred on z = 134 nm. The patch lies halfway
between the two E planes used in the flux calculation. The box uses the final
relative permittivity 3.026562879. The separate pixel-wise validation is pending.

Case D replay inputs are `vacuum/s1/probe_dft.bin` and, for each evaluation
`N = 1–10`, `loop/itN_fwd/{design_dft.bin,probe_dft.bin,eps.bin,run/log.txt}`
and `loop/itN_adj/design_dft.bin` within the returned case directory. The
last accepted evaluation uses `loop/it10_fwd/design.json`, its saved
`eps.bin` and `run/log.txt` for the geometry.

## Reproduction

### Hero capture

LF4H3 used the production fp32 binary built in LF4H2 by `tools/build_v1.sh`
from commit `dd3bd4dc4a05396179fcd870a07a2c52160b0a42` on a GeForce RTX 3060.
It held `flock /tmp/femtowave_gpu.lock` through the capture and its vacuum reference.
The registered Mie table has an interior scattering peak at 6083 nm. Both runs
use this monitor-only `sphere_plane.json` to sample a slab around the centre.
The x and z bounds sit one cell inside the TF/SF faces.

```json
{
  "version": 1,
  "frequencies_nm": [6083],
  "regions": [
    {"name": "sphere_plane", "i": [29, 129], "k": [29, 129], "j": [78, 79],
     "dft_out": "sphere_plane.bin"}
  ]
}
```

```bash
(
set -e
exec 9>/tmp/femtowave_gpu.lock
flock 9
nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv
active=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
if grep -q '[0-9]' <<< "$active"; then exit 2; fi
common=(--scene openspace --radius-nm 1300 --grid-n 156 --dx-nm 64
        --lmin-nm 4400 --lmax-nm 8000 --nfreq 401 --design sphere_plane.json)
export FDTD_OPEN_TB=0 FDTD_PML_NM=1600
(cd "$HERO/sphere"; "$FDTD_FP32" "${common[@]}" --structure zns_r1300.json \
  --nmax 150000 --auto-shutoff 1e-3 > log.txt 2>&1)
steps=$(sed -n 's/^\[SHUTOFF\] stopped at step \([0-9]*\) .*/\1/p' "$HERO/sphere/log.txt" | tail -1)
test -n "$steps"
(cd "$HERO/vacuum"; "$FDTD_FP32" "${common[@]}" --object vacuum \
  --nmax "$steps" --auto-shutoff 0 > log.txt 2>&1)
python tools/mie.py compare "$HERO"/sphere/fdtd_spectra*.dat \
  --r-nm 1300 --eps 5.0625 --tol-rel 0.009 --tol-sca 0.009
)
```

`$HERO` is the LF4H3 archive root. Its sphere directory contains the registered
`zns_r1300.json`. Each run directory contains its own copy of
`sphere_plane.json`. Use the absolute path to the fp32 binary as
`$FDTD_FP32`. Render only the hero with:

```sh
python docs/assets/render_landing_figures.py --hero-only \
  --hero "$HERO/sphere" --incident "$HERO/vacuum/sphere_plane.bin" --out docs/assets
```

### Archived inputs

For the saved jobs, EX1D used the registered case d wrapper, EX4M used
`examples/02_periodic_cylinders/run.sh` and
`examples/03_si_waveguide/run.sh validate`, and EX4R used
`examples/04_inverse_design/run.sh`. Their archived outputs are the inputs
below.

The waveguide cross-section profile uses the same host solve, Yee sampling,
discrete wavenumber and polarization selection as `src/scene_waveguide.cu`.
Save this small driver as `mode.cc` in a scratch directory.

```cpp
#include "mode_solver.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>

int main(int argc, char** argv) {
    if (argc != 10) return 2;
    namespace M = fdtd::mode;
    const int nx = std::atoi(argv[1]), ny = std::atoi(argv[2]);
    const double dx = std::atof(argv[3]), lambda = std::atof(argv[4]);
    const double hw = std::atof(argv[5]) / (2 * dx), hh = std::atof(argv[6]) / (2 * dx);
    const double core = std::atof(argv[7]), clad = std::atof(argv[8]), S = std::atof(argv[9]);
    auto weight = [](double a, double b) {
        return a < b - 1e-9 ? 1.0 : (a <= b + 1e-9 ? 0.5 : 0.0);
    };
    auto eps = [&](double x, double y) {
        return clad * clad + (core * core - clad * clad) *
               weight(std::abs(x - 0.5 * nx), hw) * weight(std::abs(y - 0.5 * ny), hh);
    };
    const auto grid = M::sample_grid(nx, ny, 1.0, 1.0, false, eps);
    M::ModeOptions options;
    options.nmodes = 4;
    const double omega = 2 * 3.14159265358979323846 / (lambda / dx);
    for (const auto& mode : M::strip_modes(grid, M::k0_fdtd(omega, S), options)) {
        if (mode.fx < 0.5) continue;
        std::printf("# K2=%.17g\n", mode.K2);
        for (int i = 0; i < nx; ++i) {
            for (int j = 0; j < ny; ++j)
                std::printf("%.9g%c", std::abs(static_cast<float>(mode.ex[i * ny + j])),
                            j + 1 == ny ? '\n' : ' ');
        }
        return 0;
    }
    return 2;
}
```

From the repository root, using any C++17 compiler with the indicated include
path, reproduce the `wg_mode.txt` input with the archived 0.50 µm settings:

```sh
c++ -std=c++17 -O2 -I src "$WORK/mode.cc" -o "$WORK/mode"
"$WORK/mode" 120 100 0.02 1.55 0.50 0.22 3.48 1.444 0.5 > "$WORK/wg_mode.txt"
```

The eigenvalue in the regenerated data is checked against `K2` in the saved
FDTD output before plotting. The archive roots `$HERO`, `$EX1`, `$EX4M` and
`$EX4` correspond to LF4H3, EX1D, EX4M and EX4R respectively. This command
generates every PNG. Rendering used Python 3.14.0, NumPy 2.4.4 and Matplotlib
3.10.8 with Agg and DejaVu Sans, and SciPy 1.17.1 for the optimiser replay.

```sh
python docs/assets/render_landing_figures.py \
  --hero "$HERO/sphere" --incident "$HERO/vacuum/sphere_plane.bin" --ex1 "$EX1/d" \
  --ex2 "$EX4M/ex2_out/dx40" --ex3 "$EX4M/ex3_out/run.Zb3Ad01h" \
  --wg-mode "$WORK/wg_mode.txt" --ex4-log "$EX4/walk_ex4.txt" \
  --ex4-run "$EX4/ex4_out/case_d.KaAQwdmp" --out docs/assets
```

## SHA-256

| Source or figure | SHA-256 |
|---|---|
| `LF4H3/sphere/sphere_plane.bin` | `8d0103482628039a45d55132324f9f8c075cd4123f47589f9fb1bdbad0948d88` |
| `LF4H3/sphere/sphere_plane.json` | `31859be0b048bcc264caa01151d65c9819f70ac7e3c3623cc05d8c4bfe29bc1e` |
| `LF4H3/sphere/log.txt` | `e10bbe0dc3cca279f1c163b115372ce9c8fcf9bbfe6e7338ecce00d5f4a948bf` |
| `LF4H3/sphere/zns_r1300.json` | `16e606d2dbd6c5818349f9a04da10a315a0bc59b4d0ec3cd6fa3dcda772f978b` |
| `LF4H3/vacuum/sphere_plane.bin` | `f59854e9b574981627ebd3fe6f5c5702087fa91425372f2e7066f60189dd4e05` |
| `LF4H3/vacuum/log.txt` | `874ba79e1535a3ce2158a2c013a5c12d0bec3f8aa182735553733ae112ec2567` |
| `EX1D/d/log.txt` | `abdb452a187883202c08d9883a8ec9392092de9960875a95f3535d2555843db3` |
| `EX1D/d/zns_r1300.json` | `16e606d2dbd6c5818349f9a04da10a315a0bc59b4d0ec3cd6fa3dcda772f978b` |
| `EX1D/d/mie.dat` | `cfad6c23dda72f4aebe1e544655f05d6157a67cd1a4cef4286b3119ad65c0e8e` |
| `EX1D/d/fdtd_spectra_opt20_baselinecli_structure.dat` | `3b60d3547c7304b27b81ea755d1529c4402c70d5e8eddc99f30db824ea26e6ae` |
| `EX4M/ex2_out/dx40/log.txt` | `b3f2be3626587cd24277042936974906cb44c5f92aa3a98dc75527beacd3c16d` |
| `EX4M/ex2_out/dx40/spectra.dat` | `c62c47ac4884c6d42a796c73a4bd37e6113f29f5fa562816d7eb234dcfa1c445` |
| `EX4M/ex3_out/run.Zb3Ad01h/w0.40_fp32.dat` | `cca18784317642d77c2d475e4bae8dfeb426b89ddba698061d4cb44ab77f43cd` |
| `EX4M/ex3_out/run.Zb3Ad01h/w0.50_fp32.dat` | `6feb3e09b4c6b962c0a1de52403383ff3e99ee8fbc81834b3ec7b324c8353659` |
| `EX4M/ex3_out/run.Zb3Ad01h/w0.50_fp32.dat.log` | `cc08b1eb8c8db78135fc45e870ac381e04ca67311756d08d92c14782473188b9` |
| `EX4R/walk_ex4.txt` | `55f636f46db08f614b6d6f0d834ecd08ab475ecbce8e1d3aaab47b6ea334cd74` |
| `EX4R/ex4_out/case_d.KaAQwdmp/loop/it10_fwd/design.json` | `58643147b0730733224b9503e0b8fc024537ab50ef65db62a177ff4d51331988` |
| `EX4R/ex4_out/case_d.KaAQwdmp/loop/it10_fwd/eps.bin` | `6a47ab54a2ec56df2bae70d0bc418c9a7ab4e8a84656a045320229f14fd68f2a` |
| `examples/registered/14_doped_si_cylinders/reference_rcwa_M15.dat` | `d8a052e64056630abbfd6ae102646ab0f1d19a4a3b3c189eecda87808ac3505e` |
| `wg_mode.txt` | `9274871363f8a232ead85b5a3eaeb95d44588f962081d5de23216e160ff34846` |
| `hero_fdtd.png` | `9f7e6e92741c6f11f9d18a90db115bc2afae2d99adcc575f07e963aba2b57485` |
| `ex1_thumb.png` | `4052cdccb5c4e7cd8e3d153da028b1ccd246bf507a37641e67e43d22cf7bb390` |
| `ex2_thumb.png` | `4fcfe357d0df60d5e0e1b3e9022e125b26cb1be7198cf41f14b20fcd08d74205` |
| `ex3_thumb.png` | `e5b0df531986f8dff3ee748f0807f13bc2e4292b9b12b004cfc870f0af934d0e` |
| `ex4_thumb.png` | `b652f3a7cef2da2ba42f436bc530441aef7a09ff8d04c4212f6c3805486d879b` |

## Landing B · Run 45971281033 (FAIL)

The capture failed the registered EX4M spectrum SHA-256 check. The cause was
not measured. Known facts: EX4M ran the fp32 blocked path (T=3, five domains);
the capture enabled the field monitor, which keeps the run unblocked; with the
automatic shutoff on, the captured run stopped at step 78,300 (B2 repeat).
Blocked and unblocked runs are documented as byte-identical at the same step
count (docs/reference.md), so the inference is that the two runs stopped at
different steps because the shutoff is checked at a different cadence on the
two paths. EX4M's stop step was not compared and no paired run was made. GPU run 45971281033

| EX4M identity check | SHA-256 |
|---|---|
| Expected EX4M spectrum | `c62c47ac4884c6d42a796c73a4bd37e6113f29f5fa562816d7eb234dcfa1c445` |
| Observed B spectrum | `be4180600a6c7c4ac891e0b0b0f52710257fb00f4f0d3dcef77e71cf366ae0a4` |

## Landing B2 · Run 45990399577

`landing_b2.png` shows the native co-polarized `|Ex|` monitor divided by the
vacuum `|Ex|` at the same Yee point. The manifest records one-based
`(i, j, k) = (88, 88, 358)` and object-centered
`(x, y, z) = (20, 0, -20) nm`. The vacuum amplitude was
`130909.0`. Each run accumulated 78300 steps from phase time zero
with `dt = 7.6262994781240239E-17 s` at the monitor's printed `27.5 THz` frequency.
B2 separately registered the monitor-enabled, unblocked 40 nm capture. It records the sample spectrum digest as evidence from this run. Q1 compares the spectrum with the pinned M15 RCWA table, matching frequencies within 1e-6 THz and requiring a maximum absolute R/T difference of 0.05 or less. The A difference is reported separately. The sample must explicitly stop by step 160,000 and the vacuum capture must match its grid and time window. GPU run 45990399577

Solver revision `cb66b79563242239b700f9268bd7a31c7e4282b0`, executable SHA-256 `8ae9e0b1012a22d318b252d3f8c9b4d0711ea2ed790ecdfcc365b31078d3a389`. GPU NVIDIA GeForce RTX 3060, driver 595.79.
The renderer used Python 3.12.3, NumPy 1.26.4 and Matplotlib 3.6.3 with Agg. The capture used a build from `tools/build_v1.sh`. The PNG and manifest were recovered from the saved job log and verified against its SHA-256 values. Other evidence hashes below are reported by the manifest. The recovered PNG is installed in the home-page slot as `landing_b.png`.

```text
[OK] M15 SHA-256=d8a052e64056630abbfd6ae102646ab0f1d19a4a3b3c189eecda87808ac3505e
[OK]   Q1 quick setting worst 4.161e-02 (sanity bound 0.05; about 4 % is the known discretisation error at dx 40 nm, see README)
[OK] b2_geometry grid=175x175x720 spacing_nm=40 k_src=196 k_ref=216 k_obj_lo=329 k_obj_hi=388 k_trn=500
[OK] b2_dt dt_s=7.6262994781240239E-17
[OK] b2_cut x_index=88 actual_freq_thz=27.5
[OK] b2_window sample=78300 vacuum=78300 vacuum_cap=78300 phase_start_s=0
[OK] b2_normalization i=88 j=88 k=358 xyz_nm=(20, 0, -20) vacuum_Ex=130909
[OK] landing_b2 admission
```

| Source, evidence or figure | SHA-256 |
|---|---|
| `examples/registered/14_doped_si_cylinders/compare.py` | `71186898d80741db79d970ee6f3607d421f51f71152cdbf549512bb1ee4ccbce` |
| `examples/registered/14_doped_si_cylinders/reference_rcwa_M15.dat` | `d8a052e64056630abbfd6ae102646ab0f1d19a4a3b3c189eecda87808ac3505e` |
| `landing_b2.json` | `3bfa547c0d579fff06db8de660c830d202dcfb8252202b89b9fc5ca89e6c106e` |
| `landing_b2.png` | `400f2ea4f12a2dd47be4deaff3714a0093601cf8aae8b07bddcd0b5c97f6ddcc` |
| `landing_b2/b-vac/axis.log` | `c7a5351fe60343242fc9967a43f38a14017da524469138e0ed37bc69d3524f3b` |
| `landing_b2/b-vac/axis.log.raw.sha256` | `4d6999b5977de373526ee2c0c182e244fdae664ee8f94274406bfe9f156f551f` |
| `landing_b2/b-vac/axis/structure_material_column.txt` | `7d9fbd6f69954dfffd2fba1c788fb5542095142d2b7a3534573e71c03b39523d` |
| `landing_b2/b-vac/axis/z_axis.txt` | `b554f561245655794d8ca7da6c64c83a2055d9dea3db088a56fe98030d26b392` |
| `landing_b2/b-vac/axis_exit.txt` | `9a271f2a916b0b6ee6cecb2426f0b3206ef074578be55d9bc94f6f3fe3ab86aa` |
| `landing_b2/b-vac/commands.txt` | `48afeb35d857a10cebc833747fca6a846abffca801c2b041db8b103c6d2c0ff7` |
| `landing_b2/b-vac/commands.txt.raw.sha256` | `92372c3bd6e0279dc1a9d50c380079dcd72db9049bdae7ab15400767a43f3caa` |
| `landing_b2/b-vac/exit.txt` | `9a271f2a916b0b6ee6cecb2426f0b3206ef074578be55d9bc94f6f3fe3ab86aa` |
| `landing_b2/b-vac/log.txt` | `db06a3180f4fb67e3eb0cd5d98b57effe9ab02611a1c7ff8c2eacfeb7cbaebf2` |
| `landing_b2/b-vac/log.txt.raw.sha256` | `4e84b985fa3504c564a74eb395630c1cf02382fb46352b4a60b20e7eb947ae58` |
| `landing_b2/b-vac/raw/build_info.txt` | `840b6c44437a9c948ad9818f671968592057393bdf7678a04bc01e21074fb0db` |
| `landing_b2/b-vac/raw/solver_summary.txt` | `c3312aab77173ce1070a2dea382f5eec69b1087ee8d2e622954bcc550571d57e` |
| `landing_b2/b-vac/raw/yz_field_Ex.csv` | `ab2b4122c6c81353c91dbfab723ef88f2e2f30103b2d7c53c995b999a986d38c` |
| `landing_b2/b-vac/raw/yz_field_meta.txt` | `ea906ccbd339d4996db8f8719b08c5e69a85affc96eb040fd90f378c9df3a970` |
| `landing_b2/b-vac/spectra.dat` | `7dcd6b95e190e8d4cf8cd9688421e047e7033deacea0660d803e2f568b99eeb1` |
| `landing_b2/b/axis.log` | `2d45391e117b6ea249370a57eacf8809262f5eae0aaf735813d68519d36a902a` |
| `landing_b2/b/axis.log.raw.sha256` | `fcffb2930322c9467e17e58b192b8fd1318da5cdfc0c5968eaab3372d946327a` |
| `landing_b2/b/axis/z_axis.txt` | `28803bdb47e2116bbf32cde5071aacc4b585b79b491a77f6ea4adc357ac7154c` |
| `landing_b2/b/axis_exit.txt` | `9a271f2a916b0b6ee6cecb2426f0b3206ef074578be55d9bc94f6f3fe3ab86aa` |
| `landing_b2/b/commands.txt` | `e1369c4b63d01c363af5a5d6f043a031039477c061b4b7a9c2e7fb431547c1d9` |
| `landing_b2/b/commands.txt.raw.sha256` | `e4292118e0f3e994912b8a3fa1b76ad124e1ad278bd75705a26f538f124ba824` |
| `landing_b2/b/exit.txt` | `9a271f2a916b0b6ee6cecb2426f0b3206ef074578be55d9bc94f6f3fe3ab86aa` |
| `landing_b2/b/log.txt` | `bf88ffca4c81856a25301d7b0d6e16d19355d1853300ad3501ec099006c89b96` |
| `landing_b2/b/log.txt.raw.sha256` | `a64270b0419d52469bf22fd838391672f9c9fb22f845c6ec2557e782fdebb542` |
| `landing_b2/b/raw/build_info.txt` | `79aa2f74556696ffce7eedb9155b571e98a385d2ef288ac875c45856b38804a5` |
| `landing_b2/b/raw/solver_summary.txt` | `90ec50e4cc2ed365e484b13c4f126a576ccde79ff0aa2b495b1f159068a8f0fa` |
| `landing_b2/b/raw/yz_field_Ex.csv` | `b2e884e22c06886e55d740110b532fc2915bb0ca1537f6f5fbde19fefad055c6` |
| `landing_b2/b/raw/yz_field_meta.txt` | `8062650d105a574d768d934318481b1cb7c52ed18a56007cfd755237b72acfff` |
| `landing_b2/b/spectra.dat` | `be4180600a6c7c4ac891e0b0b0f52710257fb00f4f0d3dcef77e71cf366ae0a4` |
| `landing_b2/b/verdicts.txt` | `58e50887ec6fce45ca6054c359b95d133edc0f57e1b032821586e6cc51866871` |
| `landing_b2/gpu.txt` | `349d105cb2506f3b9dc45b91fccf4629a77e9fec627254bfedc81903624f7d1e` |
| `landing_b2/occupancy.txt` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `landing_b2/vacuum.json` | `1eb6aa35c52dabb90d16f2a2fa8f4180ed997537ed70080eda6cda0db0df4cdc` |
| Capture renderer | `d8a904ef991d30681e7970b5d6fea22b38e798ebf6c44b4c6067936791d0d29d` |
| B2 capture launcher | `1767fba2d2c561caf5cd92305da40e3ce6a4f86d4a3413f08dac0d1634b86594` |
| Shared capture launcher | `6efffe9f6526dec259ffb2d50157fda0c6c3bd6607ace8f7678cdcf1cc4fe3b5` |
| `landing_b2/b-vac/axis.log` (raw) | `0526bee992150bbc958e8af420540afacaa91f5fb3e4930eeca4ed3b0e24a8b0` |
| `landing_b2/b-vac/commands.txt` (raw) | `eb3af2d2c7ba6b7677eb70b25da5bfcca9e71bc49071224d4ade2559f8ac7afd` |
| `landing_b2/b-vac/log.txt` (raw) | `1d94bcc554e7bae57319f1809fa392c44593f8cfda83233eb0ec5a47d7ed2bf4` |
| `landing_b2/b/axis.log` (raw) | `fdbfde1a2623fc09e8ebc724ae4f5929c69f945181711a93c8e06dc9a292aa52` |
| `landing_b2/b/commands.txt` (raw) | `96fd82bb61daf69bc9db630618087d1844d4e9e84d577cdd4cad509981dbfcdd` |
| `landing_b2/b/log.txt` (raw) | `5f6a5d4518a8265203c886b9f947abf37c7dfecb1562edcdde58bc394c22a4e4` |

## Landing C · Run 46018291285

`landing_c.png` shows the native co-polarized `|Ex|` monitor divided by the
vacuum `|Ex|` at the same Yee point. The manifest records one-based
`(i, j, k) = (30, 30, 140)` and object-centered
`(x, y, z) = (0, -2.5, -32.5) nm`. The vacuum amplitude was
`33338.6`. Each run accumulated 9200 steps from phase time zero
with `dt = 9.5328743476550299E-18 s` at the monitor's printed `382.985 THz` frequency.
The X5C305 spectrum is the registered `4f9b47e` blob. The 5 nm mesh is unconverged. The gray dotted curve is the no-disk planar control. GPU run 46018291285

Solver revision `cb66b79563242239b700f9268bd7a31c7e4282b0`, executable SHA-256 `328e37bdf4b72d013394311a0564507b5af5c15d051cbce59f658cc3e674d517`.
The renderer used Python 3.12.3, NumPy 1.26.4 and Matplotlib 3.6.3 with Agg. The capture used a build from `tools/build_v1.sh`. The PNG and manifest were recovered from the saved job log and verified against its SHA-256 values. Other evidence hashes below are reported by the manifest.

```text
[OK] X5C305 SHA-256=368b30eb7b8ace5bcb33ef5f3001fd555ee51207ddbc68b948aac3fcdc5c891e
[OK] X5C4125 SHA-256=442678cc6d4339b3780c661d177a3b155773e01dd72b0176e599bc7ab9d31e95
[OK] C_spectrum SHA-256=368b30eb7b8ace5bcb33ef5f3001fd555ee51207ddbc68b948aac3fcdc5c891e
[OK] CV_cons max_residual=9.81e-07 limit=0.001
[OK] CV_shutoff explicit_stopped=True
[OK] CV_resonance wavelength_nm=782.778589 A=0.970808
[OK] c_geometry grid=60x60x292 spacing_nm=5 k_src=56 k_ref=76 k_obj_lo=117 k_obj_hi=176 k_trn=216
[OK] c_dt dt_s=9.5328743476550299E-18
[OK] c_cut x_index=30 actual_freq_thz=382.985
[OK] c_window sample=9200 vacuum=9200 vacuum_cap=9200 phase_start_s=0
[OK] c_normalization i=30 j=30 k=140 xyz_nm=(0, -2.5, -32.5) vacuum_Ex=33338.599999999999
[OK] landing_c admission
```

| Source, evidence or figure | SHA-256 |
|---|---|
| `examples/05_solar_absorber/structure.json` | `e057cd42b79b157260aa284336debd6debcaa8ef786b3842287582f697ef6d41` |
| `examples/registered/05_solar_absorber/data/step3/cv_dx1.25/spectra.dat` | `442678cc6d4339b3780c661d177a3b155773e01dd72b0176e599bc7ab9d31e95` |
| `examples/registered/05_solar_absorber/data/step3/cv_dx5/structure.json` | `281e6b3bef82b48c7211311c22a9179983e23331e5514b9bc6cde6384b96ff8d` |
| `examples/registered/05_solar_absorber/plot.py` | `14cac7188c22538bb42d69c7d0124ab2027f67126e1012bad630763bd8a35e09` |
| `examples/registered/05_solar_absorber/step3.py` | `87b638f986a8519210ecfa39d2e092d96c595f0bd3ba94835e4a3868e850a90b` |
| `landing_c.json` | `5850ff2d82b04fdf41a6499726cbec4abda56431592abf557ddc907bcb7c6e1c` |
| `landing_c.png` (as captured) | `48fb1954a6685b68e1badb144d4e8af48cf1e4967c80dd4f5d4c3258cc3d42c9` |
| `landing_c.png` (landing copy, 2026-12-01: second title line removed; legend relabelled 'Disk absorber, 5 nm mesh', 'Disk absorber, 1.25 nm mesh', 'Planar stack without disk'; data pixels unchanged) | `b76d2c3c3c5ece601d6f2a67f3fea503e879358bc1fd06cd57eaf33151dd5038` |
| `landing_c/c-vac/axis.log` | `2c711ceb4e54030120143acf23786495b3eed0f865a6f6da1df6f937413028cc` |
| `landing_c/c-vac/axis.log.raw.sha256` | `74a44ab6901228307a16fe0aae3ff19a81dd4fe3c7e277d37f49e0bdf28b7a03` |
| `landing_c/c-vac/axis/structure_material_column.txt` | `18e6f5292f260676c2bfcd12b153902d279fc3ab59ce0f30177d5781e7e79f0f` |
| `landing_c/c-vac/axis/z_axis.txt` | `77bcf1b21e77b0bc4ed3b03843076c3d2461d6b49768d5c8af906eb7889b3509` |
| `landing_c/c-vac/axis_exit.txt` | `9a271f2a916b0b6ee6cecb2426f0b3206ef074578be55d9bc94f6f3fe3ab86aa` |
| `landing_c/c-vac/commands.txt` | `dfeddc9767e59827b61ce40fba73c54241aa7b64c99efbb438eb3b4cff40755c` |
| `landing_c/c-vac/commands.txt.raw.sha256` | `45851c8857f87aa8466d17fba90d552af96ec163426ed4e28c6b872aa0f0d300` |
| `landing_c/c-vac/exit.txt` | `9a271f2a916b0b6ee6cecb2426f0b3206ef074578be55d9bc94f6f3fe3ab86aa` |
| `landing_c/c-vac/log.txt` | `31eb1d0dc926db687d4e8040c42554f3c49b54a3dc42789dea8e1da2d4fb03c5` |
| `landing_c/c-vac/log.txt.raw.sha256` | `177c4fa5e70ed7b20578fec38e66d919914814b82a6b2b16faf485b01a71976d` |
| `landing_c/c-vac/raw/build_info.txt` | `a2c431ce67c4817ef55d441a62554bd339466b612340e1b66c084484ac2cb173` |
| `landing_c/c-vac/raw/solver_summary.txt` | `48ecc0afe676b98f8f0e3d0236cbc1704476eaa9db58bc29da78d122117e8580` |
| `landing_c/c-vac/raw/yz_field_Ex.csv` | `60c868ed290fc21b11c592c4fab7cab2f438359d9d8f605ceac3f09994b2c779` |
| `landing_c/c-vac/raw/yz_field_meta.txt` | `4a97c71412e50e14a453ef5b867bdc333b9d49e764c3022d4ccc05594b69279a` |
| `landing_c/c-vac/spectra.dat` | `a89bb85856fc9ce555c87458b4b37a5dbc7c254bba89fa3c775e91a9596ecbb2` |
| `landing_c/c/axis.log` | `e17216f1704e96d2a0d2845fcd4eb4d78bcc1e0625370fd1ed94617057d8a7fc` |
| `landing_c/c/axis.log.raw.sha256` | `1139a4408901cd1ba8c68890d9f9af352fdffe4ffdda3d81067fa25512fea95a` |
| `landing_c/c/axis/structure_material_column.txt` | `35b0bb4f163fc8fe410305ad564d3a2db1de1ff6a2da43785c6f15ed99bf6a01` |
| `landing_c/c/axis/z_axis.txt` | `2103f825953db883e9eb84b21beb5a5e6a4586c988b9afccf78678aea5549141` |
| `landing_c/c/axis_exit.txt` | `9a271f2a916b0b6ee6cecb2426f0b3206ef074578be55d9bc94f6f3fe3ab86aa` |
| `landing_c/c/commands.txt` | `89e03e20e379251e5a228fe14e91182fd6159a7776f3fa3606cf5681634b796c` |
| `landing_c/c/commands.txt.raw.sha256` | `dc529c9f8604a954eaa1ea5b7b99dc8ae1cbe473601ea9c4dd4a59379fa03576` |
| `landing_c/c/exit.txt` | `9a271f2a916b0b6ee6cecb2426f0b3206ef074578be55d9bc94f6f3fe3ab86aa` |
| `landing_c/c/log.txt` | `62b42907cfe17246f97380a9487d968bbfdc186641a0f526bd0a5739a699e260` |
| `landing_c/c/log.txt.raw.sha256` | `13d4e0dec46006e318d62dbeb47aec730aef990ce0f8b912ab536603effcbadd` |
| `landing_c/c/metrics.json` | `a4ab9baf63f8373139ac476e3d2b18973c472f7a08a1f1644b2288354f108a1c` |
| `landing_c/c/raw/build_info.txt` | `086031915d1361dc44b5126b28a426ff393904e0735876727b2f8e3913c700a9` |
| `landing_c/c/raw/solver_summary.txt` | `c5427b000d5cec39e55676abdd7e3ddd7314962d05bcf997c08a61f17fe9a8d9` |
| `landing_c/c/raw/yz_field_Ex.csv` | `a16e7b6d89e3df906bf0205d3e3d9a747420f60c55568a0ae415ddcaa080f904` |
| `landing_c/c/raw/yz_field_meta.txt` | `8a13878080d58a5700985e826d8378c653a7ebf8104bb3c1004e09354b0b6cf4` |
| `landing_c/c/registered_spectra.dat` | `368b30eb7b8ace5bcb33ef5f3001fd555ee51207ddbc68b948aac3fcdc5c891e` |
| `landing_c/c/spectra.dat` | `368b30eb7b8ace5bcb33ef5f3001fd555ee51207ddbc68b948aac3fcdc5c891e` |
| `landing_c/c/structure.json` | `50aee4641a605d4acd51470582bced266ddc2853a3e04790995bb58694874b26` |
| `landing_c/c/structure.json.raw.sha256` | `42226e5d99a889d1904b4226e115cd43e4657fa92fa6aaaf09a15b2865a4dac2` |
| `landing_c/c/verdicts.txt` | `99da2c4b8e8eb1be43a6770b4deadc49fe1ca30c31a7efc5cfa904b9bdddc806` |
| `landing_c/gpu.txt` | `349d105cb2506f3b9dc45b91fccf4629a77e9fec627254bfedc81903624f7d1e` |
| `landing_c/occupancy.txt` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `landing_c/vacuum.json` | `1eb6aa35c52dabb90d16f2a2fa8f4180ed997537ed70080eda6cda0db0df4cdc` |
| `materials/Au_JC1972_4P.json` | `6ddf5f7de620d6e716530e9b65a9cba153afe66970ab705cb4c15347c30b768d` |
| `tools/check_material_json.py` | `4a4ed62c592b5c576e5593ee13416e335dea95d55fd53507f8160a3222274eb7` |
| Capture renderer | `d8a904ef991d30681e7970b5d6fea22b38e798ebf6c44b4c6067936791d0d29d` |
| C capture launcher | `3d8cb9cad1f19cb92adc898a77dad75d204799b6c0eeec91fa9799414d01c081` |
| Shared capture launcher | `6efffe9f6526dec259ffb2d50157fda0c6c3bd6607ace8f7678cdcf1cc4fe3b5` |
| `tools/tmm_oblique.py` | `974262850da2f2fdf529388353e5335eb43fa21f07c533f589e41287529eb215` |
| `landing_c/c-vac/axis.log` (raw) | `5c27e25909128fda71840e087bf60a4e6453ae42de3b313226bec833d64c09b5` |
| `landing_c/c-vac/commands.txt` (raw) | `f78fd98d5e6ab0306a2cc4dcd88ec1a70f88084470405a74414eaed1f4ca5463` |
| `landing_c/c-vac/log.txt` (raw) | `539fe23a90d9f24f080264f7d174dbef12ec8f302cbcb334d0cb59a40804380f` |
| `landing_c/c/axis.log` (raw) | `599213be55d3197759c43fd797dc501f6a4be725d0f63ec3fa1eb46cc57be5d0` |
| `landing_c/c/commands.txt` (raw) | `5739517236756fd0f6d4eba7da914eda533ed4ac8334ad81807ee8723af522ee` |
| `landing_c/c/log.txt` (raw) | `250caf6045be60a08e544715c974efee6489966078dcfc538ba0220328c5db4e` |
| `landing_c/c/structure.json` (raw) | `8bfac7a8c4a13c62729981cf0e3a658ba340aa94a1f95f3fe691eb12dac9a89a` |

## Scene illustrations

`scene_periodic.svg`, `scene_oblique.svg`, `scene_scatterer.svg` and `scene_waveguide.svg` are schematic art drawn by
`render_scene_art.py`. They contain no simulation data and no measured number. Rerun the script to regenerate them.

## Landing copies relabelled on 2026-12-01

Internal run codes in figure titles and legends were replaced by physical labels in the landing copies; plotted data
pixels are unchanged. Regenerated figures carry the same labels.

| Figure | Change | SHA-256 of the landing copy |
|---|---|---|
| `landing_b.png` | right-panel title "FDTD and RCWA spectra" | `ebacd50d9255625a6bd2367834b72842acd7cb793909d7c1b9a442c3eb7ec6bf` |
| `landing_c.png` | see the table above | `b76d2c3c3c5ece601d6f2a67f3fea503e879358bc1fd06cd57eaf33151dd5038` |
| `ex4_thumb.png` | left-panel title "Design geometry" | `43b4a347edb4d77a32998b9b7ea4e98d4de28b2ef74523eba192ae69f55fe5fa` |
