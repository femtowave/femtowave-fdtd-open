# Installing femtowave

femtowave is a CUDA FDTD solver for Maxwell's equations: periodic structures at normal or oblique incidence, isolated
scatterers in open space and strip waveguides, with dispersive materials, in fp32 and fp64.

For a first run on a CPU, follow [Start without an NVIDIA GPU](#start-without-an-nvidia-gpu).
For the CUDA workflow:

1. [Install the prerequisites](#1-what-you-need) and [get the source](#2-get-the-code).
2. [Build the programs](#3-build).
3. [Run Example 1 from JSON](#41-run-example-1-from-json).
4. [Read the result](#42-read-the-result).

## 1. What you need

| | needed for | notes |
|---|---|---|
| Linux, bash | everything | the build and example scripts are bash scripts. On Windows use WSL2 (Ubuntu): femtowave is developed and measured on WSL2 (Ubuntu) with CUDA 12.6 and on native Linux (Tesla V100 nodes) |
| NVIDIA GPU | CUDA-binary FDTD runs | developed and measured on an RTX 3060 (`sm_86`) and on Tesla V100 (`sm_70`) |
| NVIDIA driver | CUDA-binary FDTD runs | one that the CUDA toolkit below supports (see that toolkit's release notes for the minimum driver) |
| CUDA toolkit 12.x with cuBLAS | building the CUDA binaries | developed against CUDA 12.6 |
| C++17 host compiler (g++) | CUDA builds and CPU checks | g++ 9 and newer have been used |
| Python 3.10 or newer + NumPy | the Example 1 JSON workflow and the example comparison tools | |
| Matplotlib | the plots | optional for numerical checks. Install it in the environment where you plot |
| SciPy | Example 4 (the optimizer), Example 7 (the coated-sphere comparator in case `c` and the default `abc` run), and the host analytic checks (coated-sphere reference) | |
| gdstk | only `tools/gds_to_structure.py` (GDS import) | optional |

Select the Python executable once per terminal. The thin-film, Mie sphere and inverse-design example scripts
use the exported `PYTHON` and default to `python3`. Set it to another name or an absolute executable path as needed.

```sh
export PYTHON="${PYTHON:-python3}"
"$PYTHON" -c "import numpy; print(numpy.__version__)"
```

Check these additional packages if you want plots, plan to run Example 4 or Example 7 case `c` (also included in
the default `abc` run), or run the host analytic checks:

```sh
"$PYTHON" -c "import matplotlib; print(matplotlib.__version__)" || echo "Matplotlib unavailable. Plots are optional."
"$PYTHON" -c "import scipy; print(scipy.__version__)" || echo "SciPy unavailable. Example 4, Example 7 case c (including the default abc run), and the host analytic checks need SciPy."
```

Python packages, if missing. On Ubuntu 23.04 and newer (including the WSL2 default) `pip install` into the system
Python is refused (PEP 668); use a virtual environment for femtowave, and activate it in every new terminal:

```sh
sudo apt install -y python3-venv
python3 -m venv ~/femtowave-venv
source ~/femtowave-venv/bin/activate      # again in every new terminal; the example scripts then use this Python
export PYTHON=python3
"$PYTHON" -m pip install numpy
```

For optional plots, run `"$PYTHON" -m pip install matplotlib`. Run `"$PYTHON" -m pip install scipy` before starting
the Example 7 coated-sphere validation with case `c` or the default `abc` run. The Example 4 optimizer and host
analytic checks also require SciPy.

To [plot saved data on a separate machine](#5-plot-saved-data-on-a-separate-machine), install NumPy and
Matplotlib in that machine's Python environment.

If you use system packages, install `python3-numpy` and add `python3-matplotlib` or `python3-scipy` as needed.
Mixing system packages with packages installed by pip into `~/.local` can cause errors such as
"compiled using NumPy 1.x cannot be run in NumPy 2".

## 2. Get the code

If you already have a clone, open a terminal at its root and go on to the build. Otherwise:

```sh
git clone https://github.com/femtowave/femtowave-fdtd-open.git
cd femtowave-fdtd-open
```

Use `git clone` rather than a ZIP download: the JSON run step records the solver's Git revision.

Run the build and Example 1 commands from the repository root.

## Start without an NVIDIA GPU

From the repository root on Linux or WSL2, build the CPU driver with g++ (C++17). The comparison needs Python 3
with NumPy. Matplotlib is optional. Continue after each step succeeds.

```sh
export PYTHON="${PYTHON:-python3}"
bash tools/preflight.sh cpu
mkdir -p ci_bin
g++ -O2 -std=c++17 -x c++ -DFDTD_SCENE_NO_MAIN -c src/scene_pbc_oblique.cu -o ci_bin/bloch.o
g++ -O2 -std=c++17 -x c++ -DFDTD_SCENE_LINK_TUS -DFDTD_SCENE_WITH_BLOCH -c src/fdtd.cu -o ci_bin/driver.o
g++ -O2 -std=c++17 -c .github/ci/stub_scenes.cc -o ci_bin/stub.o
g++ ci_bin/bloch.o ci_bin/driver.o ci_bin/stub.o -o ci_bin/femtowave_cpu
FW="$PWD/ci_bin/femtowave_cpu" OUT="$PWD/ci_bin/film_cpu" examples/registered/02_thin_film_RTA/run.sh b
```

Look in `ci_bin/film_cpu/` for `b_n0.dat`, `b_s30.dat`, `b_p30.dat` and their solver logs. With Matplotlib you also
get `thin_film_example.png`. Each spectrum includes vacuum angle (degrees), wavelength (cells), and dimensionless
`R`, `T` and `R+T`. The script prints three `vs TMM` and three `R+T = 1` summaries ending in `tol 0.0001`.
Exit 0 means both checks passed for all three runs:

- `o4gate.py dtmm` compares R and T against the exact discrete transfer-matrix result. The largest absolute error must be at most `1e-4`.
- `o4gate.py cons` checks the independently measured R and T. The largest `|R+T-1|` must be at most `1e-4` for this lossless film.

Both checks select rows with vacuum angles from 0° through the case's cap (90° for `n0`, 50° for `s30` and `p30`).
The oblique angle is 30° at the 60-cell reference wavelength and varies across the spectrum. These checks verify the
specified grid and run length against a discrete reference. See the [part B commands and interpretation](../examples/registered/02_thin_film_RTA/README.md#part-b--lossless-film-oblique-incidence).

The CUDA binaries need an NVIDIA GPU to run FDTD in `openspace`, `pbc`, `pbc-oblique` and `waveguide`.
This CPU driver supports only `pbc-oblique`. The standalone host mode solver, analytic references, JSON Validate/Resolve
and plotting can also run on the CPU.

## 3. Build

```sh
bash tools/preflight.sh cuda && tools/build_v1.sh
```

The CUDA preflight checks the toolkit path and host compiler. Before running a CUDA binary, check that the
driver reports an NVIDIA GPU with `bash tools/preflight.sh gpu`. Compiling the binaries needs the toolkit and host
compiler. Running them additionally needs the driver and GPU.

The whole build took 446 to 477 s (about 8 minutes) in four builds on the project's RTX 3060 machines. One build on a
busy machine took 1168 s (about 20 minutes). The script prints a line before each compile step and one line with the
elapsed seconds when each program is done. Between those lines `nvcc` can be silent for a long time; compiler warnings may also appear. Warnings alone do not mean the build failed.
**No output during the build is normal.** When the build is done, the script prints `Build complete`. Continue with the [case-d JSON walkthrough](#41-run-example-1-from-json).

This writes three programs into `bin/`:

| program | what it is | use it for |
|---|---|---|
| `bin/femtowave` | fp32 fields, all scenes | normal work (the fast one) |
| `bin/femtowave_fp64` | fp64, all scenes | a reference run to rule out rounding; Example 4 uses it |
| `bin/femtowave_fp64_open` | fp64, open space only | the acceptance tools; you will not normally need it |

The build script assumes the CUDA toolkit in `/usr/local/cuda-12.6` and an `sm_86` GPU (RTX 30 series). Tell it
otherwise with two variables:

```sh
export CUDA=/usr/local/cuda ARCH=-arch=sm_70              # e.g. a Tesla V100
bash tools/preflight.sh cuda && tools/build_v1.sh
```

| your GPU | `ARCH` |
|---|---|
| Tesla V100 | `-arch=sm_70` |
| RTX 30 series (e.g. RTX 3060) | `-arch=sm_86` (the default) |
| other cards | the card's compute capability, `-arch=sm_XY` (see NVIDIA's list) |

For `sm_70` and `sm_86` the build adds speed options that were measured on those cards and give byte-identical
results. Other architectures build without them; results on other architectures are unverified and no speed measurement exists
for them yet.

On a cluster with environment modules, load the CUDA and compiler modules first, then point `CUDA` at the loaded
toolkit, for example:

```sh
module load cuda/12.6 gcc/9.4
export CUDA="$(dirname "$(dirname "$(command -v nvcc)")")" ARCH=-arch=sm_70
bash tools/preflight.sh cuda && tools/build_v1.sh
```

## 4. Check the installation

| Goal | Entry point | Read first |
|---|---|---|
| Short GPU check against Mie theory | [Visible-band glass sphere, case a](#44-additional-visible-band-glass-sphere-check-from-the-shell-case-a) | shell verdict, spectrum and `log.txt` |
| Full JSON tutorial with run records | [Mid-infrared dielectric sphere, case d](#41-run-example-1-from-json) | `sim_out/results/manifest.json`, `solver.log` and the spectrum |

### 4.1 Run Example 1 from JSON

Use the [Example 1 run commands](../examples/01_mie_sphere/README.md#run) from the repository root. Run them in order
and continue only when each command succeeds. Use a fresh checkout or archive any previous case-d
results first.

```sh
export PYTHONPATH="$PWD/python"
SIM=examples/registered/01_mie_sphere/sim.json
"$PYTHON" -m femtowave.run "$SIM" validate
"$PYTHON" -m femtowave.run "$SIM" resolve
"$PYTHON" -m femtowave.run "$SIM" run --solver-revision "$(git rev-parse HEAD)"
```

`--solver-revision` takes the full 40-character Git revision, so this step needs a `git clone`.

If Run returns `SOLVER_MISSING` (exit 4), its diagnostic names the executable path it checked. Build in the
repository root or pass `--solver PATH` for the requested precision, then rerun with the same input. This error
does not create a `results/` directory. After a failure inside an actual run, inspect the manifest's `errors`
and `solver.log`, then archive the previous results or set a fresh `execution.outdir`.

### 4.2 Read the result

From the same shell, use the [Example 1 result command](../examples/01_mie_sphere/README.md#result):

```sh
"$PYTHON" -m femtowave.run "$SIM" inspect --field termination --field validation --field metrics
```

Read the automatic shutoff outcome under `termination` and the Mie comparison outcome under
`validation`. The [Example 1 result guide](../examples/01_mie_sphere/README.md#result)
explains the extinction and scattering metrics and where to find the manifest and spectra.

### 4.3 Host-only checks

These checks run on the CPU and require no plotting packages. They are the same scripts the continuous integration runs.
The CPU checks start with the same g++ and NumPy preflight as the [thin-film walkthrough](#start-without-an-nvidia-gpu).

```sh
.github/ci/hygiene.sh            # repository consistency
.github/ci/tool_checks.sh        # analytic reference tools (Mie, thin film, ...); needs Python 3, NumPy and SciPy
.github/ci/cpu_checks.sh         # the oblique-incidence scene on the CPU
```

Each ends with a line such as `... passed`.

### 4.4 Additional visible-band glass-sphere check from the shell (case a)

From the repository root after building:

```sh
examples/01_mie_sphere/run.sh a
```

This simulates a glass sphere, compares it with Mie theory and prints whether the result is within the
registered 3 % bounds for extinction and scattering. The quick setting uses automatic shutoff; job MDS2 recorded
9.6 s on an RTX 3060. Exit code 0 means the selected numerical comparisons passed.

The tutorial wrapper writes `examples/01_mie_sphere/out/a/log.txt`, a solver spectrum matching
`examples/01_mie_sphere/out/a/fdtd_spectra*.dat`, and the analytic reference
`examples/01_mie_sphere/out/a/mie.dat`. The optional plot is `examples/01_mie_sphere/out/mie_example.png`.
If `OUT` is set, these paths are beneath that directory instead. Inspect the final `[SHUTOFF]` line separately
from the comparison verdict.

Calling `examples/registered/01_mie_sphere/run.sh a` directly instead defaults to
`examples/registered/01_mie_sphere/out/`. The [shell-script section](../examples/01_mie_sphere/README.md#without-the-json-wrapper)
explains the tutorial wrapper's output.

## 5. Plot saved data on a separate machine

Use a checkout of the same revision on the plotting machine. With NumPy and Matplotlib installed in its
Python environment, run the commands below from that checkout's root. No GPU or CUDA build is needed for
these commands. Copy the listed data files from the simulation machine into the indicated paths, creating
the destination directories as needed. If you set `OUT` on the simulation machine, copy from that directory.
The numerical comparisons run independently of plotting, so Matplotlib is optional on the simulation machine.
Select the interpreter in the plotting shell with `export PYTHON="${PYTHON:-python3}"`.

### Example 1 — Mie sphere (shell-script runs)

These plotting commands use files from the [shell-script runs](../examples/01_mie_sphere/README.md#without-the-json-wrapper). For case-d JSON results, see the [result guide](../examples/01_mie_sphere/README.md#result).

For each case you want to plot, copy its `fdtd_spectra*.dat` and companion `mie.dat` into the corresponding
case directory under `examples/01_mie_sphere/out/`, preserving their paths relative to `out/`.

```sh
"$PYTHON" examples/registered/01_mie_sphere/plot.py examples/01_mie_sphere/out --tol-d 0.9 0.9
```

Open `examples/01_mie_sphere/out/mie_example.png` for cases a–c or
`examples/01_mie_sphere/out/mie_midir_zns.png` for case d, depending on which cases you copied.

### Example 2 — Periodic cylinders

Copy `dx40/spectra.dat` into `examples/02_periodic_cylinders/out/` with its `dx40/` directory.
The checkout contains the default RCWA reference, `reference_rcwa_M15.dat`. Run:

```sh
"$PYTHON" examples/registered/14_doped_si_cylinders/plot.py \
  examples/02_periodic_cylinders/out/dx40/spectra.dat \
  examples/registered/14_doped_si_cylinders/reference_rcwa_M15.dat \
  examples/02_periodic_cylinders/out/cylinders.png
```

Open `examples/02_periodic_cylinders/out/cylinders.png` to see the FDTD and RCWA power fractions.
For the two-grid plot, also copy `dx20/spectra.dat` and pass its path before the `dx40` path.
If you regenerated the reference with `REGEN=1`, copy `reference.dat` from the run's output directory
and use it in place of the default reference.

### Example 3 — Silicon waveguide

From the folder printed after `Results:` by `examples/03_si_waveguide/run.sh validate`, copy
`w0.50_fp32.dat`, `w0.50_fp64.dat`, `w0.40_fp32.dat` and `w0.40_fp64.dat` into
`examples/03_si_waveguide/out/manual/`. Keep both precisions together for each width. The incident and
monitor records are in each file, so the plot needs no separate reference file.

```sh
"$PYTHON" examples/registered/13_si_waveguide/plot.py \
  examples/03_si_waveguide/out/manual/w0.50_fp32.dat \
  examples/03_si_waveguide/out/manual/w0.50_fp64.dat \
  --out examples/03_si_waveguide/out/manual/w0.50.png

"$PYTHON" examples/registered/13_si_waveguide/plot.py \
  examples/03_si_waveguide/out/manual/w0.40_fp32.dat \
  examples/03_si_waveguide/out/manual/w0.40_fp64.dat \
  --out examples/03_si_waveguide/out/manual/w0.40.png
```

Open `w0.50.png` and `w0.40.png` in the destination directory to compare normalized forward mode power
across the monitor planes. If the waveguide plotter cannot import Matplotlib, it reports the required
packages on stderr and exits with status 2.

### Testing

The commands above for Examples 2 and 3 were replayed on saved EX4M solver outputs with Python 3.14.0,
NumPy 2.4.4 and Matplotlib 3.10.8, using a checkout with no solver build. The cylinder plot showed the
FDTD markers and RCWA curves for R, T and A. Both waveguide plots showed the upstream trace near zero
and the two downstream traces near one in both precision panels.

| Inspected PNG | SHA-256 from this replay |
|---|---|
| `cylinders.png` | `5bd5dc3d3b7c97127ddf9242d6d5dd2668bd588c83cf91645c1e5685b61f6067` |
| `w0.50.png` | `3d385a1dc7c0546690e5a805d47a1810c45094f1801c6c7c284dc11062a5389f` |

## 6. If something goes wrong

| symptom | what to do |
|---|---|
| the build prints nothing for minutes | quiet intervals are normal: `nvcc` can be silent while it compiles; compiler warnings may also appear (section 3) |
| `CUDA toolkit not found` | Install CUDA 12.x with cuBLAS, or set `CUDA` to the toolkit root if installed elsewhere. |
| `Wrong CUDA path` | Set `CUDA` to the toolkit root containing `bin/nvcc`, then rerun `bash tools/preflight.sh cuda`. |
| `Incomplete CUDA toolkit or wrong CUDA path` | Check that the toolkit is complete and that `CUDA` points to its root with an executable `bin/nvcc`, then rerun `bash tools/preflight.sh cuda`. |
| `No NVIDIA GPU reported` | Check the NVIDIA driver and GPU visibility or follow the CPU walkthrough. |
| `g++ not found on PATH` | Install a C++17 host compiler or load the compiler environment module. |
| `no kernel image is available for execution on the device` | the build is for another GPU: rebuild with the right `ARCH` (section 3) |
| errors about `std::filesystem` or C++17 | the host compiler is too old or not in C++17 mode; use g++ 9 or newer |
| `cannot find -lcublas` | cuBLAS is missing from the CUDA installation; install the full toolkit |
| `build first: tools/build_v1.sh` from an example | the programs are not in `bin/` yet, or you are not in the repository root |
| `ModuleNotFoundError: No module named 'numpy'` | install NumPy with `"$PYTHON" -m pip install numpy` in the selected environment (section 1) |
| `plot failed` or `plot skipped` | read the plotter's diagnostic. Plotting is separate from the numerical verdict |
| `Cannot write` with a NumPy and Matplotlib diagnostic from the waveguide plotter | Install NumPy and Matplotlib in the Python environment where you [plot the saved data](#5-plot-saved-data-on-a-separate-machine). |

If none of this helps, write to femtowave250@gmail.com with the command you ran and the last lines it printed.

## 7. Next

1. Continue with the other tutorials ([`docs/examples_index.md`](examples_index.md): periodic cylinders, silicon waveguide, [inverse design](../examples/04_inverse_design/README.md)),
   each with its reference and tolerance.
2. Make it yours: [the user manual](manual.md) explains how a run is put together, the JSON structure files, and what
   each setting does.

---

femtowave is free and open source (Apache-2.0); the code stays free. For professional consulting, custom features or
large-scale computation on request, contact femtowave250@gmail.com. Comments and questions are welcome at the same
address.
