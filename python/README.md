# femtowave from Python

A small package that builds structure files and runs the open-space scene, returning the spectra as numpy arrays.
It drives the solver executable (build it first with `tools/build_v1.sh`); it does not change how anything is
computed, and every run keeps the exact command line and environment it used (`Result.shell_command()`), so a Python
run can always be repeated from a shell.

```python
import sys; sys.path.insert(0, "python")          # or: export PYTHONPATH=$PWD/python
import femtowave as fw

s = fw.Structure()
ag = s.material_file("silver", "materials/Ag_SCP_M3.json")
s.sphere("particle", ag, center=(-22, 0, 0), radius=20, repeat=(2, (44, 0, 0)))   # two spheres, 4 nm gap along x

r = fw.OpenSpace(s, grid_n=140, nfreq=50, steps=60000).run("out/dimer")
print(r.lambda_nm[r.q_ext.argmax()], r.sigma_ext_nm2.max())
```

| object | what it is |
|---|---|
| `Structure` | materials (`material_eps`, `material_file`, `material_drude`) and objects (`sphere`, `ellipsoid`, `box`, `cylinder`, each with an optional `repeat=(n, step)`); `save()`, `load()`, `reach()`. Same rules as the solver's reader ([`docs/structure_file.md`](../docs/structure_file.md)), checked when you add an object; `load()` refuses every file the solver refuses, with the same message |
| `OpenSpace(structure, grid_n, nfreq, ...)` | one run: `structure` is a `Structure`, a structure file or a built-in scene code 1..4; `steps` or `time_fs`; `radius_nm` (default: the structure's reach), `dx_nm`, `lambda_nm=(min, max)`, `pml_cells`, `fine_nm` (graded grid), `precision` (`"fp32"` / `"fp64"`), `env` for any other variable |
| `Result` | `lambda_nm`, `q_ext`, `q_abs`, `q_sca` (efficiencies, reference area pi radius_nm^2), `sigma_*_nm2`, `us_per_step`, `gcups`, `log`, `command`, `env` |
| `FemtowaveError` | the solver refused or failed; the message carries its FATAL lines |

The executable is `bin/femtowave` (or `bin/femtowave_fp64`) of this repository, or `FEMTOWAVE_BIN`.

Package stacks: `Structure(units="um")`, `stack(z0, [(name, thickness), ...])`, `polygon(name, material, vertices, layer=...)`, `via(name, material, (x, y), radius, from_layer=..., to_layer=...)`; from a GDS layout: `tools/gds_to_structure.py`.

Checks without a GPU: `.github/ci/python_checks.sh`. Example: `examples/07_structure_file/gap_scan.py`.
