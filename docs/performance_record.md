# Performance record

The README performance table uses whole-time-loop throughput.
MCUPS means million cell updates per second, calculated as grid cells times
time steps divided by elapsed loop seconds and by one million. One GCUPS is
1,000 MCUPS. In the commands below, shell variables stand in for local paths.

## Periodic cylinder on one RTX 3060, initial timing

- GPU: one NVIDIA GeForce RTX 3060.
- Build: production fp32 `femtowave`, CUDA 12.6, `ARCH=-arch=sm_86`.
- Grid: periodic Drude cylinder, 350 × 350 × 332 (x × y × z) =
  40,670,000 cells, with 20 nm spacing and 500 steps per run.

The step-by-step command ran in fresh directories with the same binary (`$BIN`).

```sh
env FDTD_PBC_WALLTIME=1 FDTD_PBC_TB=0 "$BIN" --scene pbc --dx-nm 20 --dy-nm 20 --dz-nm 20 --pml-thickness 24 --src-from-pml 4 --src-to-mon 20 --mon-to-obj 56 --nfreq 500 --nmax 500 --output-dir result
```

The two whole-loop logs follow in run order.

```text
[WALLTIME] setup 0.543 s  loop 5.233 s (500 steps, 10466.1 us/step, 3885.9 MCUPS whole loop)  output 0.002 s  total 5.778 s
[WALLTIME] setup 0.493 s  loop 5.234 s (500 steps, 10467.8 us/step, 3885.2 MCUPS whole loop)  output 0.003 s  total 5.730 s
```

The faster run measured 3,885.9 MCUPS with `--nfreq 500`.
The README cites the repeated result below for that frequency count.

## Periodic cylinder on one RTX 3060, two frequency counts

- GPU: one NVIDIA GeForce RTX 3060 (12,288 MiB).
- Binary: production fp32 `femtowave` compiled with `tools/build_v1.sh`.
- Grid: periodic Drude cylinder, 350 × 350 × 332 (x × y × z) = 40,670,000 cells, 20 nm spacing,
  500 steps per run.

Each monitor count was measured twice in interleaved order. The table uses whole-loop MCUPS from the timing log.

```sh
env FDTD_PBC_WALLTIME=1 FDTD_PBC_TB=0 "$BIN" --scene pbc --dx-nm 20 --dy-nm 20 --dz-nm 20 --pml-thickness 24 --src-from-pml 4 --src-to-mon 20 --mon-to-obj 56 --nmax 500 --nfreq "$NF" --output-dir "$W/out"
```

| Setting | Round 1 | Round 2 | Fastest |
| --- | ---: | ---: | ---: |
| Plain, `--nfreq 500` | 4,029.0 | 3,921.1 | 4,029.0 |
| Plain, `--nfreq 61` | 3,979.3 | 4,012.3 | 4,012.3 |

The README cites the `--nfreq 500` row, which measured 4,029.0 MCUPS in round 1.

## Open-space sphere on one V100

- GPU: one Tesla V100-PCIe.
- Build: fp32 `femtowave`, built with `tools/build_v1.sh`. The command uses `$BIN`.
- Grid: open-space dielectric sphere, 480 × 480 × 480 = 110,592,000 cells,
  600 steps per run.

The build exported `ARCH=-arch=sm_70` and set `CUDA` to the toolkit root
resolved from `nvcc`. This command times the step-by-step update.

```sh
env FDTD_OPEN_WALLTIME=1 "$BIN" --scene openspace 600 3 480 50 40.0
```

The archived plain-run log gives the whole-loop timing.

```text
[WALLTIME] loop 11.8676 s (600 steps, 19779.35 us/step, 5.591 GCUPS on 110592000 cells)
```

The README cites this log. Its 5.591 GCUPS equals 5,591 MCUPS.

<a id="mg2a"></a>

## Periodic cylinder on one and four V100 GPUs

- GPU: Tesla V100-PCIe, one for the baseline and four on the same node for
  the multi-GPU run.
- Builds: fp32 `femtowave` built with `tools/build_v1.sh`. The commands use `$BASELINE_BIN` and `$MULTI_GPU_BIN`.
- Grid: periodic cylinder, 350 × 350 × 332 (x × y × z) = 40,670,000 cells,
  500 steps per run. The four-GPU case uses four 83-plane z slabs.

The allocation exposed `CUDA_VISIBLE_DEVICES=0,1,2,3`. The build exported
`ARCH=-arch=sm_70` and set `CUDA` to the toolkit root resolved from `nvcc`.
The whole-loop timings used the following commands.

```sh
env FDTD_PBC_WALLTIME=1 FDTD_PBC_DOMAINS=1 "$BASELINE_BIN" --scene pbc --dx-nm 20 --dy-nm 20 --dz-nm 20 --pml-thickness 24 --src-from-pml 4 --src-to-mon 20 --mon-to-obj 56 --nfreq 500 --nmax 500
env FDTD_PBC_WALLTIME=1 FDTD_PBC_DEVICES=4 "$MULTI_GPU_BIN" --scene pbc --dx-nm 20 --dy-nm 20 --dz-nm 20 --pml-thickness 24 --src-from-pml 4 --src-to-mon 20 --mon-to-obj 56 --nfreq 500 --nmax 500
```

The timing summary gives the following lines. The H+E values
come from five separate runs per configuration with `FDTD_PBC_KTIMING=1`
in place of `FDTD_PBC_WALLTIME=1`.

```text
  1 GPU          KTIMING H+E median   5341.8 us/step (spread 2.5)  speedup x1.00 | whole loop 2.680 s (x1.00) 7587.6 MCUPS
  4 GPUs         KTIMING H+E median   1654.6 us/step (spread 3.7)  speedup x3.23 | whole loop 0.844 s (x3.18) 24082.4 MCUPS
```

A separate repeatability check found five byte-identical files for the same four-domain layout run on four GPUs and on one GPU.

## Build settings for the V100 grid-spacing comparisons

The production fp32 `bin/femtowave` was built with `tools/build_v1.sh`, CUDA 12.6, GCC 9.4 and `ARCH=-arch=sm_70`.
The build used the CUDA toolkit root resolved from `nvcc`. The build logs list the periodic
kernel flags `HOIST_H STCS MATPACK SPLIT_CPML_DEFAULT`.

Set `$P` to the output directory. `$tag` is the run directory name. The tables
rank runs by logged whole-loop MCUPS. Loop time is printed to three decimals,
so runs with the same displayed time can have different throughput.

## Periodic cylinder at 20 nm on V100 GPUs

- GPU: Tesla V100-PCIe 32 GB, up to four GPUs.
- Binary: see the build settings above.
- Grid: periodic Drude cylinder, 350 × 350 × 332 (x × y × z) = 40,670,000 cells at 20 nm, 2,000 steps per run.

Run from the repository root. Each subdirectory identifies the GPU count and repeat.

```bash
run() {
  local tag=$1
  shift
  env FDTD_PBC_WALLTIME=1 "$@" timeout 900 bin/femtowave --scene pbc --dx-nm 20 --dy-nm 20 --dz-nm 20 --pml-thickness 24 --src-from-pml 4 --src-to-mon 20 --mon-to-obj 56 --nfreq 500 --nmax 2000 --output-dir "$P/$tag/o"
}
for r in 1 2; do
  for n in 1 2 4; do
    run "p${n}_$r" FDTD_PBC_DEVICES=$n
  done
done
```

The plain logs follow in submission order. The four-GPU records end after the reported loop throughput because the saved log was truncated.

```text
Step-by-step, 1 GPU, repeat 1  [WALLTIME] setup 3.629 s  loop 9.294 s (2000 steps, 4647.1 us/step, 8751.7 MCUPS whole loop)  output 0.012 s  total 12.935 s
Step-by-step, 2 GPUs, repeat 1  [WALLTIME] setup 3.753 s  loop 5.126 s (2000 steps, 2562.8 us/step, 15869.1 MCUPS whole loop)  output 0.012 s  total 8.890 s
Step-by-step, 4 GPUs, repeat 1  [WALLTIME] setup 3.984 s  loop 2.916 s (2000 steps, 1458.2 us/step, 27889.6 MCUPS)
Step-by-step, 1 GPU, repeat 2  [WALLTIME] setup 3.657 s  loop 9.295 s (2000 steps, 4647.5 us/step, 8750.9 MCUPS whole loop)  output 0.012 s  total 12.964 s
Step-by-step, 2 GPUs, repeat 2  [WALLTIME] setup 3.728 s  loop 5.120 s (2000 steps, 2560.1 us/step, 15886.2 MCUPS whole loop)  output 0.020 s  total 8.869 s
Step-by-step, 4 GPUs, repeat 2  [WALLTIME] setup 4.038 s  loop 2.917 s (2000 steps, 1458.3 us/step, 27887.8 MCUPS)
```

The table lists the fastest plain run for each GPU count.

| GPUs | Setting | Repeat | Loop (s) | MCUPS |
| --- | --- | --- | ---: | ---: |
| 1 | Step-by-step (default) | 1 | 9.294 | 8,751.7 |
| 2 | Step-by-step (default) | 2 | 5.120 | 15,886.2 |
| 4 | Step-by-step (default) | 1 | 2.916 | 27,889.6 |

The README cites the fastest row for each GPU count.

## Periodic cylinder at 15 nm and 12 nm on V100 GPUs

- GPU: Tesla V100-PCIe 32 GB, up to four GPUs.
- Binary: see the build settings above.
- Grid: periodic Drude cylinder at 15 nm (467 × 467 × 372, 81,129,108 cells) or 12 nm (583 × 583 × 412, 140,034,268 cells), 1,000 steps per run.

Run from the repository root. Each subdirectory identifies the spacing in nm, GPU count and repeat.

```bash
run() {
  local tag=$1 dx=$2
  shift 2
  env FDTD_PBC_WALLTIME=1 "$@" timeout 1500 bin/femtowave --scene pbc --dx-nm "$dx" --dy-nm "$dx" --dz-nm "$dx" --pml-thickness 24 --src-from-pml 4 --src-to-mon 20 --mon-to-obj 56 --nfreq 500 --nmax 1000 --output-dir "$P/$tag/o"
}
for r in 1 2; do
  for n in 1 2 4; do
    run "p15_${n}_$r" 15 FDTD_PBC_DEVICES=$n
  done
  for n in 2 4; do
    run "p12_${n}_$r" 12 FDTD_PBC_DEVICES=$n
  done
done
```

The whole-loop logs compare step-by-step execution with the v1 time-blocking preview. The v1 time-blocking code is outside this repository. Each line gives the cell spacing, GPU count and repeat.

```text
Step-by-step, 15 nm, 1 GPU, repeat 1  [WALLTIME] setup 4.554 s  loop 9.774 s (1000 steps, 9773.7 us/step, 8300.7 MCUPS whole loop)  output 0.011 s  total 14.339 s
Time-blocked, 15 nm, 1 GPU, repeat 1  [WALLTIME] setup 6.107 s  loop 6.947 s (1000 steps, 6947.3 us/step, 11677.8 MCUPS whole loop)  output 0.011 s  total 13.065 s
Step-by-step, 15 nm, 2 GPUs, repeat 1  [WALLTIME] setup 4.713 s  loop 5.353 s (1000 steps, 5353.5 us/step, 15154.5 MCUPS whole loop)  output 0.011 s  total 10.077 s
Time-blocked, 15 nm, 2 GPUs, repeat 1  [WALLTIME] setup 6.096 s  loop 3.919 s (1000 steps, 3919.1 us/step, 20701.0 MCUPS whole loop)  output 0.010 s  total 10.025 s
Step-by-step, 15 nm, 4 GPUs, repeat 1  [WALLTIME] setup 5.050 s  loop 2.892 s (1000 steps, 2891.8 us/step, 28054.9 MCUPS whole loop)  output 0.010 s  total 7.952 s
Time-blocked, 15 nm, 4 GPUs, repeat 1  [WALLTIME] setup 6.207 s  loop 2.240 s (1000 steps, 2240.0 us/step, 36219.1 MCUPS whole loop)  output 0.010 s  total 8.457 s
Step-by-step, 12 nm, 2 GPUs, repeat 1  [WALLTIME] setup 5.705 s  loop 9.249 s (1000 steps, 9249.4 us/step, 15139.8 MCUPS whole loop)  output 0.011 s  total 14.965 s
Time-blocked, 12 nm, 2 GPUs, repeat 1  [WALLTIME] setup 7.751 s  loop 6.523 s (1000 steps, 6523.4 us/step, 21466.4 MCUPS whole loop)  output 0.011 s  total 14.285 s
Step-by-step, 12 nm, 4 GPUs, repeat 1  [WALLTIME] setup 5.994 s  loop 4.774 s (1000 steps, 4773.6 us/step, 29335.0 MCUPS whole loop)  output 0.010 s  total 10.777 s
Time-blocked, 12 nm, 4 GPUs, repeat 1  [WALLTIME] setup 5.148 s  loop 3.613 s (1000 steps, 3612.7 us/step, 38761.8 MCUPS whole loop)  output 0.011 s  total 8.771 s
Step-by-step, 15 nm, 1 GPU, repeat 2  [WALLTIME] setup 4.559 s  loop 9.774 s (1000 steps, 9774.1 us/step, 8300.4 MCUPS whole loop)  output 0.011 s  total 14.344 s
Time-blocked, 15 nm, 1 GPU, repeat 2  [WALLTIME] setup 6.078 s  loop 6.943 s (1000 steps, 6943.2 us/step, 11684.6 MCUPS whole loop)  output 0.010 s  total 13.031 s
Step-by-step, 15 nm, 2 GPUs, repeat 2  [WALLTIME] setup 4.718 s  loop 5.354 s (1000 steps, 5354.1 us/step, 15152.7 MCUPS whole loop)  output 0.011 s  total 10.083 s
Time-blocked, 15 nm, 2 GPUs, repeat 2  [WALLTIME] setup 5.965 s  loop 3.890 s (1000 steps, 3889.5 us/step, 20858.4 MCUPS whole loop)  output 0.010 s  total 9.865 s
Step-by-step, 15 nm, 4 GPUs, repeat 2  [WALLTIME] setup 4.906 s  loop 2.890 s (1000 steps, 2890.4 us/step, 28068.6 MCUPS whole loop)  output 0.010 s  total 7.807 s
Time-blocked, 15 nm, 4 GPUs, repeat 2  [WALLTIME] setup 6.300 s  loop 2.245 s (1000 steps, 2245.0 us/step, 36136.9 MCUPS whole loop)  output 0.011 s  total 8.556 s
Step-by-step, 12 nm, 2 GPUs, repeat 2  [WALLTIME] setup 5.629 s  loop 9.250 s (1000 steps, 9249.8 us/step, 15139.1 MCUPS whole loop)  output 0.020 s  total 14.899 s
Time-blocked, 12 nm, 2 GPUs, repeat 2  [WALLTIME] setup 7.839 s  loop 6.482 s (1000 steps, 6481.6 us/step, 21604.8 MCUPS whole loop)  output 0.011 s  total 14.332 s
Step-by-step, 12 nm, 4 GPUs, repeat 2  [WALLTIME] setup 5.968 s  loop 4.774 s (1000 steps, 4773.5 us/step, 29335.5 MCUPS whole loop)  output 0.010 s  total 10.752 s
Time-blocked, 12 nm, 4 GPUs, repeat 2  [WALLTIME] setup 7.913 s  loop 3.672 s (1000 steps, 3672.2 us/step, 38133.3 MCUPS whole loop)  output 0.011 s  total 11.596 s
```

The fastest run per setting is listed below.

| Spacing (nm) | GPUs | Setting | Repeat | Loop (s) | MCUPS |
| --- | --- | --- | --- | ---: | ---: |
| 15 | 1 | Step-by-step (default) | 1 | 9.774 | 8,300.7 |
| 15 | 2 | Step-by-step (default) | 1 | 5.353 | 15,154.5 |
| 15 | 4 | Step-by-step (default) | 2 | 2.890 | 28,068.6 |
| 12 | 2 | Step-by-step (default) | 1 | 9.249 | 15,139.8 |
| 12 | 4 | Step-by-step (default) | 2 | 4.774 | 29,335.5 |

The README cites the 12 nm, four-GPU step-by-step result of 29,335.5 MCUPS.

## V100 release re-measurement

The open v0 build (`tools/build_v1.sh`, 177 s to build) was measured on one Tesla V100-PCIe 32 GB node on 2026-11-30. Each case ran twice in interleaved order. The table gives the faster whole-loop throughput and its ratio to the published measurement. This repeat had no acceptance tolerance.

| case | record | re-measured | ratio |
|---|---|---|---|
| Open-space sphere (600 steps) | 5,591 MCUPS | 5,637.0 MCUPS | 1.008 |
| 20 nm cylinders, 1 GPU (2000 steps) | 8,751.7 MCUPS | 8,717.0 MCUPS | 0.996 |
| 20 nm cylinders, 2 GPUs (2000 steps) | 15,886.2 MCUPS | 15,761.4 MCUPS | 0.992 |
| 20 nm cylinders, 4 GPUs (2000 steps) | 27,889.6 MCUPS | 27,508.5 MCUPS | 0.986 |
| 12 nm cylinders, 4 GPUs (1000 steps) | 29,335.5 MCUPS | 28,982.6 MCUPS | 0.988 |
