> Historical baseline record. Use the registered full run.sh sequence to
> reproduce this geometry; the public replay script now uses the selected design.

# Example 5: a periodic gold / silica / gold solar absorber

[structure.json](baseline_structure.json), shown in full:

```json
{
  "femtowave_structure": 1,
  "units": "nm",
  "materials": {
    "gold": {
      "file": "../../materials/Au_JC1972_4P.json"
    },
    "silica": {
      "eps": 2.1
    }
  },
  "objects": [
    {
      "name": "back_mirror",
      "shape": "box",
      "material": "gold",
      "center": [
        0,
        0,
        75
      ],
      "size": [
        300,
        300,
        150
      ]
    },
    {
      "name": "spacer",
      "shape": "box",
      "material": "silica",
      "center": [
        0,
        0,
        -15
      ],
      "size": [
        300,
        300,
        30
      ]
    },
    {
      "name": "disk",
      "shape": "cylinder",
      "material": "gold",
      "center": [
        0,
        0,
        -50
      ],
      "radius": 75,
      "height": 40,
      "axis": "z"
    }
  ]
}
```

- `back_mirror`: gold back reflector, z = 0 to 150 nm, across the whole cell.
- `spacer`: constant-eps silica, z = -30 to 0 nm, across the whole cell.
- `disk`: gold cylinder, radius 75 nm, z = -70 to -30 nm, at the cell centre.

These one-line object comments are outside the JSON so it remains directly usable.

## What you will build

Compute reflection R, transmission T and absorptance A = 1-R-T of a square
300 nm periodic metal-insulator-metal structure over 400--1000 nm.
The diagram is the JSON itself: in increasing z, light meets disk, spacer,
then mirror, as required by ruling R2.

**Validation status:** the registered global-maximum gates pass, but the
interior resonance shifts 10.5024 nm between the 5 and 2.5 nm meshes,
exceeding the requested 5 nm criterion. Publication convergence is not
established. The 2.5 nm setting below is the finest tested candidate.

On the Yee grid, the disk's curved rim is represented as a staircase. The resulting geometry error is a known limitation of the method.
**Inference** — Staircasing contributes to the measured interior-resonance shift. This mesh comparison leaves its share of the shift unresolved.
Body-fitted finite element and discontinuous Galerkin methods represent the curved surface directly. See [limitations §13](../../docs/limitations.md#13-plasmonic-resonance-heights-linewidths-and-channel-balance-are-sensitive-to-the-grid).

## Choose the scene

Use `--scene pbc`: the structure repeats in x and y and is illuminated at
normal incidence. This scene accepts one dispersive material, the supplied
`Au_JC1972_4P.json` gold model. Silica uses constant relative permittivity
2.10; no wavelength-dependent silica model is implied.

## Draw the geometry

All JSON dimensions are in nm and the origin is the cell centre in x and y.
The object region is 300 nm high, enclosing z = -150 to 150 nm. The mirror
is a finite 150 nm gold layer with air beyond it. The planar control
[planar.json](planar.json) removes only the disk, leaving air / silica
30 nm / gold 150 nm / air, illuminated from the silica side (R3).

## Set the boundaries

The x/y sides are periodic; the z ends have CPML. No symmetry plane is used.
All meshes retain 240 nm CPML thickness, 40 nm from CPML to source, 100 nm
from source to reflection monitor and 200 nm from the monitor to the object
region. The transmission monitor is 200 nm beyond the object region.
The gap flags are cell counts, scaled by `run.sh` with cell size.

## Set the source

The built-in plane-wave source travels along +z, from the air side, with
E along x. `--fmin-thz 299.792458 --fmax-thz 749.481145` sets the pulse band
and output frequency endpoints corresponding to 1000 and 400 nm.

## Set the frequencies

Use 1201 uniformly spaced frequencies across that band. Output samples are
not uniform in wavelength. Peaks below are sampled maxima, without fitting;
printed frequencies have finite text precision. Denser output alone cannot
correct spatial discretisation error.

## Set the monitors

Reflection and transmission planes yield power fractions R and T.
`adm_unitcell_spectra_complex.dat` columns begin with frequency (THz), R, T,
A, followed by complex field ratios and phases. The mirror transmission is
retained in A = 1-R-T. At 2.5 nm cells its measured maximum T is 0.000835144
near 501.568 nm (EX05S2A, NVIDIA GeForce RTX 3060). A small conservation residual checks that identity;
it is not an independent volume-dissipation measurement.

## Run

Build the production and fp64 diagnostic executables with
`tools/build_v1.sh` first. Hold the shared GPU lock and run the registered
baseline sequence. The planar case uses 2.5 nm cubic cells. If its fp32
gates pass, the runner tests the baseline disk at 10, 5 and 2.5 nm.

```sh
flock /tmp/femtowave_gpu.lock bash examples/registered/05_solar_absorber/baseline_run.sh
```

Logs and spectra appear in `examples/registered/05_solar_absorber/out`.
Set `OUT` to choose another directory. To plot a new baseline run, pass
its output directory to `plot.py` and specify `--out FIGURE.png`.
The baseline runs use the registered inputs,
E-squared shutoff level 1e-8 and 100000-step cap. Spectral autostop is deferred
past the cap so the explicit `[SHUTOFF] stopped` result decides. That indicator
measures the squared field left in the grid; it does not bound spectral error.
The full planar-then-disk validation sequence is in the
[registered run](../registered/05_solar_absorber/README.md).

## Read the results

![Measured absorption and mesh dependence](absorption.png)

The left panel compares measured Stage 1 FDTD (solid) with the repository
TMM reference (dashed black). The right panel contains the three measured
disk spectra. The white-background figure is generated at 200 dpi by
`plot.py`, which delegates to the registered plotter and reads archived data
by default. The same plotter can read a newly generated single case.

Stage 1, 2.5 nm cells, NVIDIA GeForce RTX 3060, job **EX05S1C**:

| Precision | max absolute A(FDTD)-A(TMM) | Limit | max absolute (1-R-T-A) | Shutoff |
|---|---|---|---|---|
| fp32 production | 0.000358267307 | 0.01 | 9.71e-7 | stopped |
| fp64 repeat | 0.000369050563 | 0.01 | 9.84e-7 | stopped |

Stage 2, fp32, NVIDIA GeForce RTX 3060, job **EX05S2A** (every number below):

| Cell (nm) | Band maximum (nm) | A at band maximum | Interior peak (nm) | A at interior peak | max residual | Shutoff |
|---|---|---|---|---|---|---|
| 10 | 400.000 | 0.974844 | 878.155 | 0.589623 | 9.37e-07 | stopped |
| 5 | 400.000 | 0.973945 | 842.104 | 0.585780 | 9.498e-07 | stopped |
| 2.5 | 400.000 | 0.975771 | 831.602 | 0.578586 | 9.785e-07 | stopped |

The registered `S2_mesh` method selected the global maximum within the band.
It lies at the 400 nm endpoint on every mesh: the 5 to 2.5 nm shift is 0 nm
and A changes by 0.001826, satisfying the registered limits of 5 nm and 0.02.
This does not establish convergence of the interior resonance visible in the
figure. A separately labelled post-hoc diagnostic finds its strongest interior
local maximum at 842.104 nm (5 nm cells) and 831.602 nm (2.5 nm cells): shift
10.5024 nm, A change 0.007194. All these data are from EX05S2A, RTX 3060.
The original green verdict is preserved; the resonance diagnostic fails the
requested wavelength threshold. No publication-convergence claim is made.

### AM1.5G weighting

**TODO:** no offline ASTM G-173 global tilted irradiance spectrum is available
in this project, so no weighted number is reported. This is an explicitly
allowed missing-data item. `plot.py` computes

`integral[A(lambda) I_AM1.5G(lambda) d lambda] / integral[I_AM1.5G(lambda) d lambda]`

over exactly 400--1000 nm when supplied a spectrum. Put a cited, two-column
ASTM G-173 global tilted table in
`examples/registered/05_solar_absorber/am15g_global_tilt.dat` (wavelength nm,
irradiance W m^-2 nm^-1), or pass `--solar-spectrum FILE`. Its source must be
recorded before reporting a result. The plotter preserves the missing-data
status in `absorption.json`; it never substitutes an unweighted average.

## Make it yours

- Change `disk.radius` from 75 to 65 nm to vary lateral size; repeat the mesh gates.
- Change the spacer centre to `[0,0,-20]` and size to `[300,300,40]`, then move
  the disk centre to `[0,0,-60]` to keep its lower face touching the spacer;
  regenerate the no-disk reference and repeat validation.
- To change the period to 400 nm, change both box x/y sizes to 400 and the
  runner's `300` period value to `400`; keep nx times dx and ny times dy equal
  to the new period on every mesh and repeat validation.

## Verified

R2/R3 geometry and air-side TMM reference were used. Source commits were
`8e22ec77` for EX05S1C and `a86f90e5` for EX05S2A; the latter reused binaries
after checking solver sources and the build script were identical. Both jobs
used NVIDIA GeForce RTX 3060. All six registered gate names are green under
the recorded global-maximum definition. The post-hoc interior-resonance check
is red; the finest tested cell size is not labelled publication-converged.
See [run record and evidence](../registered/05_solar_absorber/README.md) for
runner lines, unmodified spectra, provenance and the initial infrastructure
VOID. No solver defaults or existing acceptance results were changed.
