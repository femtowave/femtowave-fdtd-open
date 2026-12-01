# Batched GPU NTFF trial

The existing frequency monitor already uses chunked cuBLAS GEMM. This
experiment targets the separate CPU far-field postprocessor: at its
selected frequency, form the six surface-current components once, then
project batches of directions with double-complex cuBLAS GEMM. Phase
panels are generated on the GPU and bounded in size. The original CPU
path remains the default and reference.

`FDTD_NTFF_GPU=1` selects the experiment when `FDTD_FARFIELD` is active.
`FDTD_NTFF_TIMING=1` reports NTFF wall time including packing, allocation,
transfers, phase generation, projection and output. Whole-process wall
time remains the primary performance measure. This is postprocessing
acceleration and does not increase Yee update throughput.

## Gates frozen before GPU execution

1. Production CUDA build and a host complex-projection/symmetry model pass.
2. Opt-out sphere, vacuum and dielectric spectra and far-field records
   are byte-identical to current main. Opt-in spectra remain byte-identical
   because the time loop and monitor accumulation are unchanged.
3. CPU/GPU cut complex amplitudes differ by at most 1e-7 times the largest
   reference cut amplitude; phase error is <=1e-6 rad where the component
   magnitude exceeds 1e-6 of that peak. All outputs are finite. Integrated
   scattering differs by <=1e-8 times max(1, abs(reference Qsca)). Test full
   and two-plane-symmetric sphere, dielectric, reversed phase sign and
   a partial final direction batch. Existing physical acceptance checks
   remain applicable; agreement alone does not establish physical accuracy.
4. Five interleaved CPU/GPU pairs at each of grid sizes 140 and 280, with
   the same steps, 101 frequencies, 181 cut angles and 32x64 quadrature.
   Promote only if median whole-process wall time improves by >=10% on
   both grids and GPU wins at least four of five pairs on each. Also report
   NTFF-only time, explicit device workspace and individual observations.

Failing gates remain red. No timing threshold or numerical tolerance is
relaxed after execution. A useful result needs a comparison figure in its
PR. Initial GPU validation is single-device V100; other GPUs and any
broader production recommendation need separate evidence. This branch is based
on current main and does not combine the separate passive-interface accuracy
trial; the combined configuration has not been measured.

The repeated timing workload uses 2,000 steps (about 3.3 fs at 1 nm);
it is a postprocessing-heavy benchmark, not a converged spectrum. Before
running a separate holdout, N26c is specified as one CPU/GPU pair of the
20 nm sphere at grid 100, 1 nm, 220 fs and 501 wavelengths, with the same
181-angle/32x64 far-field request. It uses the same numerical gates and
reports timing descriptively; a single pair supplies no repeatability verdict.

## Implementation and limits

The phase matrix has columns of observation directions, and the current
matrix has six rows (N and L, each in x,z,y storage order). A surface panel
has at most 8,192 samples and a direction panel at most 128 directions.
One ZGEMM adds each surface panel to the six output potentials. The final
partial panel uses its actual leading dimension. The phase buffer is
16 MiB; the reported explicit device workspace also includes packed
positions, currents, directions and results, excluding cuBLAS internal
allocations. No tensor-core or reduced-precision mode is requested.

The existing face loops supply the same Yee sub-lattice positions, edge
weights, areas and surface-current signs. PEC/PMC images are expanded
once during packing. The existing H half-step correction has already
been applied. Both cuts and solid-angle integration use the batch result;
the original projection, normalization and output formatting are retained.
The acceleration covers the currently selected far-field frequency, as
the existing interface does; it does not add all-frequency far-field output.

An active outer scattered-field box is required, for example
`FDTD_QSCA2=13 FDTD_PML_CELLS=12 FDTD_FARFIELD=181
FDTD_FARFIELD_QUAD=32x64 FDTD_NTFF_GPU=1`. The flag is interpreted in
the far-field postprocessor. Multi-device use is rejected there; its
earlier FDTD work is not avoided by that late validation.

## Initial V100 numeric screen

N26a (Slurm 10313326) tested source `3517a4b`, archive MD5
`17a68e312fd39b318d43496e26c33d5b`, with the production sm70 build.
Full/symmetric Drude, dielectric, vacuum and reversed-phase cases all
passed, each with 65 angles per cut, 8x16 quadrature and 50 wavelengths.
The 130 cut directions exercise a partial final 128-direction panel.
All spectra were byte-identical between CPU and GPU postprocessing;
reported Qsca values were identical at printed precision. Maximum
normalized complex difference was 1.24e-16 and maximum phase difference
4.87e-17 rad in the parsed output. This is agreement at output precision,
not a claim of that error bound on unrounded internal potentials.

## V100 repeated measurements (2026-10-03)

N26b (Slurm `10313760`) compared the same screened candidate binary with
untouched main `0ae6a42` (main archive MD5
`774a7f878fb3bfaa5ea2582d6f4f5188`). The production build, default-path
Drude/dielectric/vacuum byte checks, all ten numeric pairs, and both frozen
performance gates passed. The GPU is a Tesla V100 with 32 GB.

| Cubic grid | Main CPU median (s) | GPU median (s) | Overall speedup | Wall reduction | GPU wins |
|---:|---:|---:|---:|---:|---:|
| 140 | 47.78 | 4.18 | 11.43x | 91.3% | 5/5 |
| 280 | 222.86 | 21.58 | 10.33x | 90.3% | 5/5 |

These are whole-process measurements for **2,000 steps / about 3.3 fs**,
101 wavelengths, 181 angles per cut and 32x64 quadrature, with a 40 nm
Drude sphere. This deliberately postprocessing-heavy workload is not a
converged optical spectrum. All five observations, numerical errors and
explicit workspace sizes are retained in [measurements](ntff_gpu_measurements.json).
The largest parsed normalized complex difference was `9.74873334e-17`,
phase difference `5.13137927e-17` rad, and normalized Qsca difference
`0`. Spectra remained byte-identical. These are differences at
printed output precision, not bounds on unrounded internal values.

![V100 NTFF paired timing and longer-duration holdout](figures/ntff_gpu_benchmark.png)

The middle panel's CPU NTFF time is one separately labelled observation
from the candidate with GPU disabled; the primary left-panel reference
uses untouched main. GPU NTFF time is the median of five inclusive timings.
At grid 140, inclusive NTFF was 45.583574 s CPU and 0.072310 s GPU; explicit device workspace was 36,336,256 bytes.
At grid 280, inclusive NTFF was 210.717177 s CPU and 0.301687 s GPU; explicit device workspace was 111,533,056 bytes.
This workspace excludes cuBLAS internal allocations and is not total peak GPU memory.

N26c (Slurm `10313781`) is the separately registered **220 fs / 501
wavelength** holdout at grid 100 with a 20 nm sphere. The single main/GPU
pair took **71.62 / 55.16 s**, a **23.0%** reduction in total wall time.
Its spectra were byte-identical and all numeric gates passed; the timing
is one observation and establishes no repeatability claim. GPU NTFF was
0.040977 s. The full [holdout record](ntff_gpu_holdout.json) is retained.

Both experiments use the same single-frequency far-field interface. No
Yee update acceleration, all-frequency NTFF, multi-GPU performance or
RTX speedup is claimed. Ordinary runs without far-field output receive no
speedup from this option. The CPU reference remains the default.

## Reproduce a timed pair

Build main `0ae6a42` and candidate `3517a4b` separately with
`tools/build_v1.sh`; use absolute binary paths below. Run in fresh folders
on an otherwise idle single GPU. This example reproduces one grid-140
pair; change `140` to `280` for the second grid. Alternate CPU/GPU order
between pairs and retain five pairs per grid. `main` is the untouched CPU
reference, not the candidate with its GPU switch disabled.

```bash
mkdir cpu gpu
(cd cpu && env -u FDTD_NTFF_GPU -u FDTD_TIME_FS \
  FDTD_PML_CELLS=12 FDTD_SYM_X=0 FDTD_SYM_Y=0 FDTD_QSCA2=13 \
  FDTD_FARFIELD=181 FDTD_FARFIELD_QUAD=32x64 FDTD_TIMING=0 \
  FDTD_DFT_BACKEND=chunked \
  /usr/bin/time -f '%e' -o wall_s.txt /absolute/main/bin/femtowave \
  --scene openspace 2000 1 140 101 40.0 > run.txt 2>&1; echo $? > rc.txt)
(cd gpu && env -u FDTD_TIME_FS FDTD_NTFF_GPU=1 FDTD_NTFF_TIMING=1 \
  FDTD_PML_CELLS=12 FDTD_SYM_X=0 FDTD_SYM_Y=0 FDTD_QSCA2=13 \
  FDTD_FARFIELD=181 FDTD_FARFIELD_QUAD=32x64 FDTD_TIMING=0 \
  FDTD_DFT_BACKEND=chunked \
  /usr/bin/time -f '%e' -o wall_s.txt /absolute/candidate/bin/femtowave \
  --scene openspace 2000 1 140 101 40.0 > run.txt 2>&1; echo $? > rc.txt)
python3 tools/ntff_compare.py cpu gpu --angles 181 --frequencies 101 --quadrature 32 64
```

Start from a clean environment without unrelated `FDTD_*` overrides.
For the 220 fs holdout, set `FDTD_TIME_FS=220` in both runs and replace
both positional argument lists with `1 1 100 501 20.0 10.0 1.0`.
The comparator uses the same fixed numerical thresholds as the V100 jobs.
It checks printed far-field records and exact spectrum bytes, not internal
unrounded potentials. The host preflight is an additional algebra screen;
it cannot replace these CUDA comparisons. CI also exercises the comparator
with missing/empty/nonfinite records, wrong phase, Qsca, wavelength, direction,
backend selection and failed process output; each must fail.
