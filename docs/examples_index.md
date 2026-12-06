# Examples

Choose a tutorial by geometry and scene. Each example page explains how to set up a run, read the output and change the inputs. Follow the verification links for the recorded configurations and measurements.

| # | Tutorial | Scene | Reference and measured result | Verification record |
|---|---|---|---|---|
| 1 | [Sphere scattering](../examples/01_mie_sphere/) | `openspace` | The mid-infrared ZnS-like sphere (n 2.25, r 1300 nm, 4.4–8 µm) has an interior peak near 6.1 µm. At 401 wavelengths, extinction and scattering differed from Mie by 0.42 % and 0.41 %. The run took 88.8 s on an RTX 3060. The 40 nm glass sphere differed by 0.0318 % / 0.0233 % with automatic shutoff and took 6 s. In the visible silver cases, the reported extinction / scattering differences were 4.98 % / 10.97 % for b and 6.45 % / 12.43 % for c. | [Sphere record](../examples/registered/01_mie_sphere/README.md) |
| 2 | [Periodic doped-silicon cylinders](../examples/02_periodic_cylinders/) | `pbc` | The quick setting's maximum R/T difference from rigorous coupled-wave analysis (RCWA) was 4.16 %; a fixed-length run gave 4.1 %. The related thin-film examples use transfer-matrix references. | [Cylinder record](../examples/registered/14_doped_si_cylinders/README.md), [thin-film record](../examples/registered/02_thin_film_RTA/README.md), [silver-film record](../examples/registered/18_silver_film_graded_z/README.md) |
| 3 | [Silicon strip waveguide](../examples/03_si_waveguide/) | `waveguide` | Compare with the discrete mode prediction and, for the wide strip, the analytic slab solution. The quick setting takes about 15 s on an RTX 3060 (earlier runs: 32 s). `run.sh validate` took 191 s on an RTX 3060 and 195 s with the slab run on a Tesla V100. | [Waveguide record](../examples/registered/13_si_waveguide/README.md) |
| 4 | [Adjoint inverse design](../examples/04_inverse_design/) | `openspace` + `--design` | Compare the one-parameter optimisation with a 61-point sweep of the same objective. Two runs took 393 s and 392 s on an RTX 3060. | [Case D setup and measurements](../examples/04_inverse_design/README.md) |
| 5 | [Solar absorber](../examples/05_solar_absorber/) | `pbc` + structure JSON | The no-disk stack differed from the air-side transfer-matrix result by 3.6e-4 in absorptance. The selected design on the 1.25 nm uniform grid had a sampled peak at 849.255984 nm with A=0.990069. Grid-refinement measurements are in the absorber record. | [Absorber record](../examples/registered/05_solar_absorber/README.md) |
| 6 | Oblique incidence | `pbc-oblique` | Layered analytic reference. Start with the Bragg mirror record. | [Bragg mirror record](../examples/registered/03_bragg_mirror/README.md) |
| 7 | [Open-space structure file](../examples/07_structure_file/) | `openspace` | Load a dimer from a structure file. The sphere-file recipes compare with analytic solutions for homogeneous and coated spheres. | [Sphere-file measurements](validation.md#against-independent-analytic--semi-analytic-references) |

The Yee grid represents curved particle, cylinder and disk surfaces as staircases. See [limitations §13](limitations.md#13-plasmonic-resonance-heights-linewidths-and-channel-balance-are-sensitive-to-the-grid).

## Other recorded examples

| Record | What it covers |
|---|---|
| [Thermo-optic phase shifter](../examples/registered/09_thermo_optic_phase_shifter/) | Host mode-solver example |
| [Waveguide bend](../examples/registered/11_waveguide_bend/) | Host mode-solver example |
| [Pillars on glass](../examples/registered/15_pillars_on_glass/) | Dielectric pillars on glass compared with RCWA |

## Quick and validation settings

The quick setting is a short first run. It usually uses the default `run.sh` configuration. Example 1 uses the explicit case selector `a` for its quick run. The validation setting selects the extra configurations listed below. Example 4 uses its own driver, `case_d.py`.

| # | Quick setting | Other settings | Measured results |
|---|---|---|---|
| 1 | `examples/01_mie_sphere/run.sh a` uses 140 cells per axis at 1 nm and `--nmax 30000` with automatic shutoff. | The default `run.sh` selects case d (64 nm cells, shutoff level 1e-3, `--nmax 150000`). `run.sh abc` selects the visible cases and `run.sh abcd` selects all four. | Case a took 6 s, 7.5 s and 9.6 s in different runs on an RTX 3060. The 6 s run differed from Mie by 0.0318 % / 0.0233 %. The fixed-length comparison used 30000 steps. Case d took 88.8 s and differed from Mie by 0.42 % / 0.41 %. |
| 2 | `examples/02_periodic_cylinders/run.sh` runs once with 40 nm cells, CPML 7.68 µm and automatic shutoff. | `examples/02_periodic_cylinders/run.sh validate` runs three fixed-length simulations with 40/20 nm cells, including a reverse test, using CPML 1.92 µm. `run.sh validate-v4` uses CPML 7.68 µm and longer fixed runs, including an N versus 2N comparison. | The quick setting took 528 s on an RTX 3060 and differed from RCWA by at most 4.16 %; a fixed-length run gave 4.1 %. The `validate` setting took 2144 s on a Tesla V100. |
| 3 | `examples/03_si_waveguide/run.sh` runs once in fp32 at width 0.50 µm. | `examples/03_si_waveguide/run.sh validate` runs widths 0.50/0.40 µm in fp32 and fp64, plus the `h_sign` reverse launch. `WAVEGUIDE_SLAB_CHECK=1 examples/03_si_waveguide/run.sh validate` adds one fp64 run for comparison with the exact slab solution. | The quick run takes about 15 s on an RTX 3060 (earlier runs: 32 s). The five runs took 191 s on an RTX 3060. With the slab run, the workflow took 195 s on a Tesla V100. The relative difference in β from the slab solution was 3.0e-3. |
| 4 | `examples/04_inverse_design/run.sh` runs case D with one parameter in fp64. | `examples/04_inverse_design/run.sh validate` is reserved for the pixel design and currently exits before simulation. | Case D took 393 s. See the tutorial for the comparison with the 61-point sweep. |
| 5 | Quick uses a 5 nm uniform grid. | `validate` uses a 1.25 nm uniform grid. | The selected 5 nm design peaked at 782.778589 nm with A = 0.970808. Grid-refinement measurements are in the [absorber record](../examples/registered/05_solar_absorber/README.md). |

To add an example, use the next free number and the [tutorial template](example_page_template.md). Put its record under `examples/registered/` and add a row here. Number 6 is reserved for the oblique-incidence tutorial.

## How to read the landing-page figure

The home page shows the field of the dielectric sphere from Example 1: a centre x–z slice at 6083 nm shows the magnitude of the electric-field DFT after averaging neighbouring Yee samples onto common nodes. It is divided by the magnitude at the origin in a matched vacuum run. The sphere case used fp32, 64 nm cells, 156 cells per axis and a 25-cell absorber. It reached the 1e-3 shutoff level at step 37,888. Its 401-point spectrum matched the sphere example byte for byte and was 0.4171% from Mie in extinction and 0.4085% in scattering, within the 0.9% tolerances.
