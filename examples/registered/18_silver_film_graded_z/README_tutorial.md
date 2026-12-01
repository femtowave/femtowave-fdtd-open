# Example 2 — Reflection and transmission through a thin silver film

## What you will build

```text
                        x–y plane
                            │
      reflected wave  ←     │
      incident wave   →     │     →  transmitted wave      +z →
                            │
                      silver film
```

Use `--scene pbc` to illuminate a 20 nm Drude silver film at normal incidence and plot its reflection and transmission from 300 to 1100 nm.

## Choose the scene

Does the structure repeat across the illuminated plane? Yes. The film has the same thickness and material everywhere in x and y, so a cell filled edge to edge reproduces an infinite film when its sides repeat. We want the fractions of incident power reflected and transmitted by that film, so choose `--scene pbc`. Example 1 uses `--scene openspace` because its isolated sphere has a finite extent and the quantities of interest are the particle’s cross-sections and efficiencies. [Example 1 run details](../01_mie_sphere/README.md)

## Draw the geometry

Save this as `film.json` in the project root. This tutorial uses the manual’s silver-like Drude parameters. The parameters used in the recorded example are unavailable in the supplied material.

```json
{
  "femtowave_structure": 1,
  "units": "nm",
  "materials": {
    "silver": {
      "drude": {
        "eps_inf": 9.04603,
        "omega_p_rad_s": 1.5779137936666154e16,
        "gamma_rad_s": 5.0e13
      }
    }
  },
  "objects": [
    {
      "name": "film",
      "shape": "box",
      "material": "silver",
      "center": [0, 0, 0],
      "size": [40, 40, 20]
    }
  ]
}
```

The origin is at the centre of the unit cell in x and y and at the centre of the object region in z. Use `--nx 20 --ny 20 --dx-nm 2 --dy-nm 2` to make each lateral side 40 nm, matching the box. Use `--dz-nm 2` through the film and `--height-um 0.02` to fit the 20 nm object region. The solver adds space along z for the source, monitors and absorbing layers.

## Set the boundaries

The x and y sides are periodic. CPML absorbs outgoing waves at both z ends. This command uses the manual’s defaults, with `--pml-thickness 12` at each end and `--src-from-pml 4 --src-to-mon 3 --mon-to-obj 4` for the input CPML-to-source, source-to-reflection-monitor and monitor-to-object-region gaps. All these settings are in cells. The recorded example’s boundary settings are unavailable.

## Set the source

The scene launches a plane-wave pulse along +z with its electric field along x. Set `--fmin-thz` from the 1100 nm endpoint and `--fmax-thz` from the 300 nm endpoint. The pulse is centred on that frequency band.

## Set the frequencies

The periodic solver uses the same frequency endpoints for the output spectrum. In the command below, Python converts each wavelength to THz using the manual’s formula. Use `--nfreq 500`, the documented default, for evenly spaced frequency samples. The points will have uneven spacing when plotted in wavelength. More samples can trace a narrow feature more closely. Resolving it also requires a time signal long enough for the field to decay.

## Set the monitors

The reflection plane sits between the source and the film. The transmission plane sits on the far side of the film. `--src-to-mon` sets the source-to-reflection-plane gap, and `--mon-to-obj` sets the clearance between the monitor planes and the object region. Read `R` and `T` as reflected and transmitted fractions of incident power, and `A = 1 − R − T` as the absorbed fraction.

## Run

From the project root, build with `tools/build_v1.sh` if needed, then run the structure file.

```sh
bin/femtowave --scene pbc --structure film.json \
  --nx 20 --ny 20 --dx-nm 2 --dy-nm 2 --dz-nm 2 --height-um 0.02 \
  --pml-thickness 12 --src-from-pml 4 --src-to-mon 3 --mon-to-obj 4 \
  --fmin-thz "$(python3 -c 'print(299792.458 / 1100)')" \
  --fmax-thz "$(python3 -c 'print(299792.458 / 300)')" \
  --nfreq 500 --output-dir out_film > film.log
```

The command redirects solver output to `film.log`. Check the `[STRUCT]` lines for the built material, box and structure hash. The default run can stop when the spectrum and monitor fields meet the automatic stop criteria, when field decay triggers automatic shutoff, or when it reaches the step cap. The solver chooses the cap when `--nmax` is omitted. Read the last `[SHUTOFF]` line to see whether the field decayed before the cap.

## Read the results

Find the `*spectra*.dat` file under `out_film`. Its leading columns are `freq_THz R T A`, followed by complex reflection and transmission coefficients and their phases. Plot the power fractions against wavelength with NumPy and Matplotlib:

```sh
python3 - <<'PY'
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

spectra, = Path("out_film").rglob("*spectra*.dat")
frequency, reflection, transmission, absorption = np.loadtxt(
    spectra, usecols=(0, 1, 2, 3), unpack=True
)
wavelength = 299792.458 / frequency
plt.plot(wavelength, reflection, label="R")
plt.plot(wavelength, transmission, label="T")
plt.plot(wavelength, absorption, label="A")
plt.xlabel("Wavelength (nm)")
plt.ylabel("Fraction of incident power")
plt.legend()
plt.tight_layout()
plt.savefig("film.png")
PY
```

The plot command writes `film.png`. To compare with the transfer-matrix method (TMM), use `tools/tmm.py` with the same thickness, Drude parameters and spectral sample points. The supplied manual identifies the tool but gives no command-line syntax.

## Make it yours

Start each variation from the original command and structure.

- **Double the silver thickness.** Save a copy as `film_thick.json` and replace the box size with `[40, 40, 40]`. Replace `--structure film.json --height-um 0.02` with `--structure film_thick.json --height-um 0.04` at their respective positions in the command. Keep the 2 nm grid and compare the new R and T curves with the original.
- **Try a dielectric film.** Save a copy as `film_glass.json`. In `materials`, replace the `silver` entry with `"glass": {"eps": 2.25}` and set the box’s `material` to `"glass"`. Replace `--structure film.json` with `--structure film_glass.json` and keep `--height-um 0.02`. Check how closely R and T sum to unity.
- **Put glass behind silver.** Save a copy as `film_stack.json`. Keep `silver` and add `"glass": {"eps": 2.25}` to `materials`. Give the silver box `"center": [0, 0, -10]`, and append `{"name": "glass_film", "shape": "box", "material": "glass", "center": [0, 0, 10], "size": [40, 40, 20]}` to `objects`. Both boxes span the cell, so the wave crosses silver and then glass. Replace `--structure film.json` with `--structure film_stack.json` and `--height-um 0.02` with `--height-um 0.04`. The default periodic layout supports one dispersive material alongside constant dielectrics.

## Limits

- This setup assumes an infinite film at normal incidence. Its R and T describe power fractions for that illumination.
- Keep film interfaces aligned to the z grid when changing thickness. Shapes are sampled on the grid without sub-cell averaging.
- Check spectral convergence if the solver reaches its step cap before the fields decay.

## Verified

The recorded Example 2 comparison for a 20 nm Drude silver film on 2 nm cells over 300–1100 nm reported a maximum absolute difference of 4.9e-4 across R and T versus TMM, with five runs taking 14 s. The exact run settings and case-specific details link are unavailable because the example README and script were absent from the supplied material. GPU verification and the resulting figure for the command on this page are pending (`TODO(gpu)`). [Manual verification guidance](../../../docs/manual.md#11-is-my-result-right)
