# Performance record

The [performance cards](index.html#performance) use whole-time-loop throughput.
MCUPS means million cell updates per second, calculated as grid cells times
time steps divided by elapsed loop seconds and by one million. One GCUPS is
1,000 MCUPS. In the commands below, shell variables stand in for local paths.

## SPD2

- Job ID: `SPD2` (bridge submission `SPD2L`).
- GPU: one NVIDIA GeForce RTX 3060.
- Binary: production fp32 `femtowave` (recorded at revision 5ef965cc),
  built with `tools/build_v1.sh` using CUDA 12.6 and `ARCH=-arch=sm_86`.
  Binary SHA-256: `0eb37735dd25776e15421923a47eb112aaed7e029cb6592c95a61f8554afd485`.
- Grid: MG2a periodic Drude cylinder, 350 × 350 × 332 (x × y × z) =
  40,670,000 cells, with 20 nm spacing and 500 steps per run.
- Bridge archive folder: `SPD2L`.

The plain command ran in fresh directories with the same binary (`$SPD2_BIN`).

```sh
env FDTD_PBC_WALLTIME=1 FDTD_PBC_TB=0 "$SPD2_BIN" --scene pbc --dx-nm 20 --dy-nm 20 --dz-nm 20 --pml-thickness 24 --src-from-pml 4 --src-to-mon 20 --mon-to-obj 56 --nfreq 500 --nmax 500 --output-dir result
```

The two plain whole-loop logs follow in run order.

```text
[WALLTIME] setup 0.543 s  loop 5.233 s (500 steps, 10466.1 us/step, 3885.9 MCUPS whole loop)  output 0.002 s  total 5.778 s
[WALLTIME] setup 0.493 s  loop 5.234 s (500 steps, 10467.8 us/step, 3885.2 MCUPS whole loop)  output 0.003 s  total 5.730 s
```

The faster plain SPD2 run measured 3,885.9 MCUPS with `--nfreq 500`.
The README and home page cite the OSB1 result for that frequency count.

## OSB1

- Validation run `45775570455` used commit `227051983eb93d5209e0b1abab7da10409217204` (solver results recorded at revision e186ffa).
- GPU: one NVIDIA GeForce RTX 3060 (12,288 MiB).
- Binary: production fp32 `femtowave` built by the workflow with `tools/build_v1.sh`.
- Grid: the SPD2 periodic Drude cylinder, 350 × 350 × 332 (x × y × z) = 40,670,000 cells, 20 nm spacing,
  500 steps per run.

Each monitor count ran twice in interleaved order. The table uses whole-loop MCUPS from the timing log.

```sh
env FDTD_PBC_WALLTIME=1 FDTD_PBC_TB=0 "$BIN" --scene pbc --dx-nm 20 --dy-nm 20 --dz-nm 20 --pml-thickness 24 --src-from-pml 4 --src-to-mon 20 --mon-to-obj 56 --nmax 500 --nfreq "$NF" --output-dir "$W/out"
```

| Setting | Round 1 | Round 2 | Fastest |
| --- | ---: | ---: | ---: |
| Plain, `--nfreq 500` | 4,029.0 | 3,921.1 | 4,029.0 |
| Plain, `--nfreq 61` | 3,979.3 | 4,012.3 | 4,012.3 |

The README and home page cite the `--nfreq 500` row, which measured 4,029.0 MCUPS in round 1. The same job also timed the oblique scene. See the record for PR #345.

## OTB10

- Job ID: `OTB10` (submission `OTB10_v100`, scheduler job `10669168`).
- GPU: one Tesla V100-PCIe.
- Binary: fp32 `femtowave` (recorded at revision 95b2c21), built with
  `tools/build_v1.sh` from `otb17_tree.tgz` (MD5
  `b6a7dffb471c762f8c75211776aafc58`). The command uses `$OTB10_BIN`.
- Grid: open-space dielectric sphere, 480 × 480 × 480 = 110,592,000 cells,
  600 steps per run.
- Bridge archive folder: `OTB10_v100`.

The build exported `ARCH=-arch=sm_70` and set `CUDA` to the toolkit root
resolved from `nvcc`. This command times the step-by-step update.

```sh
env FDTD_OPEN_WALLTIME=1 "$OTB10_BIN" --scene openspace 600 3 480 50 40.0
```

The archived plain-run log gives the whole-loop timing.

```text
[WALLTIME] loop 11.8676 s (600 steps, 19779.35 us/step, 5.591 GCUPS on 110592000 cells)
```

The README and home page cite this log. Its 5.591 GCUPS equals 5,591 MCUPS.

## MG2a

- Job ID: `MG2a` (submission `MG2a_pbc_multigpu`, scheduler job `10291754`).
- GPU: Tesla V100-PCIe, one for the baseline and four on the same node for
  the multi-GPU run.
- Binaries: fp32 `femtowave` builds made with `tools/build_v1.sh`. The archive
  identifies the baseline (`$MG1_BIN`) by `mg1v4_tree.tgz` (MD5
  `aea13c7f3a7283fbb56617d9f9a0e0d2`) and the multi-GPU build
  (`$MG2_BIN`) by `mg2v4_tree.tgz` (MD5
  `6271e916be68e466b08ea9c642e6d6a5`). The job identifies the builds by
  these checksums.
- Grid: periodic cylinder, 350 × 350 × 332 (x × y × z) = 40,670,000 cells,
  500 steps per run. The four-GPU case uses four 83-plane z slabs.
- Bridge archive folders: `out` for the job timing summary and `MG2a`
  for the build and scene logs.

The allocation exposed `CUDA_VISIBLE_DEVICES=0,1,2,3`. The build exported
`ARCH=-arch=sm_70` and set `CUDA` to the toolkit root resolved from `nvcc`.
The job prepended `$W/pylib` to `PYTHONPATH`, where `$W` is the work
directory. The job timed the whole loop with the following commands.

```sh
env FDTD_PBC_WALLTIME=1 FDTD_PBC_DOMAINS=1 "$MG1_BIN" --scene pbc --dx-nm 20 --dy-nm 20 --dz-nm 20 --pml-thickness 24 --src-from-pml 4 --src-to-mon 20 --mon-to-obj 56 --nfreq 500 --nmax 500
env FDTD_PBC_WALLTIME=1 FDTD_PBC_DEVICES=4 "$MG2_BIN" --scene pbc --dx-nm 20 --dy-nm 20 --dz-nm 20 --pml-thickness 24 --src-from-pml 4 --src-to-mon 20 --mon-to-obj 56 --nfreq 500 --nmax 500
```

The archived job timing summary gives the following lines. Its H+E columns
come from five separate runs per configuration with `FDTD_PBC_KTIMING=1`
in place of `FDTD_PBC_WALLTIME=1`.

```text
  1GPU_N1        KTIMING H+E median   5341.8 us/step (spread 2.5)  speedup x1.00 | whole loop 2.680 s (x1.00) 7587.6 MCUPS
  DEV4           KTIMING H+E median   1654.6 us/step (spread 3.7)  speedup x3.23 | whole loop 0.844 s (x3.18) 24082.4 MCUPS
```

MG2a timed one-device and four-device runs. A separate `N2 DEF DEVICES=4 ==
DOMAINS=4` check reported five byte-identical files when it compared matching
four-domain runs on four GPUs and one GPU.

## Build settings for TBF6 and TBF8

Both jobs built production fp32 `bin/femtowave` (recorded at revision e6bc8bf).
They checked `tbp46_tree.tgz` against MD5 `625bb645ae370d3f9be085e224ea032c` and
built with `tools/build_v1.sh`, CUDA 12.6, GCC 9.4 and `ARCH=-arch=sm_70`.
They set `CUDA` to the toolkit root from `nvcc`. The build logs list the periodic
kernel flags `HOIST_H STCS MATPACK SPLIT_CPML_DEFAULT`.

`$P` is the job output directory. `$tag` is the run directory name. The tables
rank runs by logged whole-loop MCUPS. Loop time is printed to three decimals,
so runs with the same displayed time can have different throughput.

## TBF6

- Job ID: `TBF6` (submission `TBF6_v100`, scheduler job `10652459`).
- GPU: Tesla V100-PCIe 32 GB, up to four GPUs.
- Binary: see the build settings above.
- Grid: periodic Drude cylinder, 350 × 350 × 332 (x × y × z) = 40,670,000 cells at 20 nm, 2,000 steps per run.
- Bridge archive: `TBF6_v100` and `TBF6_v100_report.txt`.

The job ran the commands from the extracted source directory. The plain run tags give the GPU count and round.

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

The plain logs follow in submission order. Two TBF6 plain lines end where the archived report cuts them off.

```text
p1_1  [WALLTIME] setup 3.629 s  loop 9.294 s (2000 steps, 4647.1 us/step, 8751.7 MCUPS whole loop)  output 0.012 s  total 12.935 s
p2_1  [WALLTIME] setup 3.753 s  loop 5.126 s (2000 steps, 2562.8 us/step, 15869.1 MCUPS whole loop)  output 0.012 s  total 8.890 s
p4_1  [WALLTIME] setup 3.984 s  loop 2.916 s (2000 steps, 1458.2 us/step, 27889.6 MCUPS whole lo
p1_2  [WALLTIME] setup 3.657 s  loop 9.295 s (2000 steps, 4647.5 us/step, 8750.9 MCUPS whole loop)  output 0.012 s  total 12.964 s
p2_2  [WALLTIME] setup 3.728 s  loop 5.120 s (2000 steps, 2560.1 us/step, 15886.2 MCUPS whole loop)  output 0.020 s  total 8.869 s
p4_2  [WALLTIME] setup 4.038 s  loop 2.917 s (2000 steps, 1458.3 us/step, 27887.8 MCUPS whole lo
```

The table lists the fastest plain run for each GPU count.

| GPUs | Setting | Run | Loop (s) | MCUPS |
| --- | --- | --- | ---: | ---: |
| 1 | Plain, T unset | `p1_1` | 9.294 | 8,751.7 |
| 2 | Plain, T unset | `p2_2` | 5.120 | 15,886.2 |
| 4 | Plain, T unset | `p4_1` | 2.916 | 27,889.6 |

The README cites `p1_1` (8,751.7 MCUPS), `p2_2` (15,886.2 MCUPS) and
`p4_1` (27,889.6 MCUPS). The complete mixed-build gate record retains its
original verdicts.

## TBF8

- Job ID: `TBF8` (submission `TBF8_v100`, scheduler job `10653596`).
- GPU: Tesla V100-PCIe 32 GB, up to four GPUs.
- Binary: see the build settings above.
- Grid: periodic Drude cylinder at 15 nm (467 × 467 × 372, 81,129,108 cells) or 12 nm (583 × 583 × 412, 140,034,268 cells), 1,000 steps per run.
- Bridge archive: `TBF8_v100` and `TBF8_v100_report.txt`.

The job ran the commands from the extracted source directory. The plain run tags give the spacing in nm, GPU count and round.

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

The complete whole-loop lines follow submission order.

```text
p15_1_1  [WALLTIME] setup 4.554 s  loop 9.774 s (1000 steps, 9773.7 us/step, 8300.7 MCUPS whole loop)  output 0.011 s  total 14.339 s
b15_1_1  [WALLTIME] setup 6.107 s  loop 6.947 s (1000 steps, 6947.3 us/step, 11677.8 MCUPS whole loop)  output 0.011 s  total 13.065 s
p15_2_1  [WALLTIME] setup 4.713 s  loop 5.353 s (1000 steps, 5353.5 us/step, 15154.5 MCUPS whole loop)  output 0.011 s  total 10.077 s
b15_2_1  [WALLTIME] setup 6.096 s  loop 3.919 s (1000 steps, 3919.1 us/step, 20701.0 MCUPS whole loop)  output 0.010 s  total 10.025 s
p15_4_1  [WALLTIME] setup 5.050 s  loop 2.892 s (1000 steps, 2891.8 us/step, 28054.9 MCUPS whole loop)  output 0.010 s  total 7.952 s
b15_4_1  [WALLTIME] setup 6.207 s  loop 2.240 s (1000 steps, 2240.0 us/step, 36219.1 MCUPS whole loop)  output 0.010 s  total 8.457 s
p12_2_1  [WALLTIME] setup 5.705 s  loop 9.249 s (1000 steps, 9249.4 us/step, 15139.8 MCUPS whole loop)  output 0.011 s  total 14.965 s
b12_2_1  [WALLTIME] setup 7.751 s  loop 6.523 s (1000 steps, 6523.4 us/step, 21466.4 MCUPS whole loop)  output 0.011 s  total 14.285 s
p12_4_1  [WALLTIME] setup 5.994 s  loop 4.774 s (1000 steps, 4773.6 us/step, 29335.0 MCUPS whole loop)  output 0.010 s  total 10.777 s
b12_4_1  [WALLTIME] setup 5.148 s  loop 3.613 s (1000 steps, 3612.7 us/step, 38761.8 MCUPS whole loop)  output 0.011 s  total 8.771 s
p15_1_2  [WALLTIME] setup 4.559 s  loop 9.774 s (1000 steps, 9774.1 us/step, 8300.4 MCUPS whole loop)  output 0.011 s  total 14.344 s
b15_1_2  [WALLTIME] setup 6.078 s  loop 6.943 s (1000 steps, 6943.2 us/step, 11684.6 MCUPS whole loop)  output 0.010 s  total 13.031 s
p15_2_2  [WALLTIME] setup 4.718 s  loop 5.354 s (1000 steps, 5354.1 us/step, 15152.7 MCUPS whole loop)  output 0.011 s  total 10.083 s
b15_2_2  [WALLTIME] setup 5.965 s  loop 3.890 s (1000 steps, 3889.5 us/step, 20858.4 MCUPS whole loop)  output 0.010 s  total 9.865 s
p15_4_2  [WALLTIME] setup 4.906 s  loop 2.890 s (1000 steps, 2890.4 us/step, 28068.6 MCUPS whole loop)  output 0.010 s  total 7.807 s
b15_4_2  [WALLTIME] setup 6.300 s  loop 2.245 s (1000 steps, 2245.0 us/step, 36136.9 MCUPS whole loop)  output 0.011 s  total 8.556 s
p12_2_2  [WALLTIME] setup 5.629 s  loop 9.250 s (1000 steps, 9249.8 us/step, 15139.1 MCUPS whole loop)  output 0.020 s  total 14.899 s
b12_2_2  [WALLTIME] setup 7.839 s  loop 6.482 s (1000 steps, 6481.6 us/step, 21604.8 MCUPS whole loop)  output 0.011 s  total 14.332 s
p12_4_2  [WALLTIME] setup 5.968 s  loop 4.774 s (1000 steps, 4773.5 us/step, 29335.5 MCUPS whole loop)  output 0.010 s  total 10.752 s
b12_4_2  [WALLTIME] setup 7.913 s  loop 3.672 s (1000 steps, 3672.2 us/step, 38133.3 MCUPS whole loop)  output 0.011 s  total 11.596 s
```

The fastest run per setting is listed below.

| Spacing (nm) | GPUs | Setting | Run | Loop (s) | MCUPS |
| --- | --- | --- | --- | ---: | ---: |
| 15 | 1 | Plain, T unset | `p15_1_1` | 9.774 | 8,300.7 |
| 15 | 2 | Plain, T unset | `p15_2_1` | 5.353 | 15,154.5 |
| 15 | 4 | Plain, T unset | `p15_4_2` | 2.890 | 28,068.6 |
| 12 | 2 | Plain, T unset | `p12_2_1` | 9.249 | 15,139.8 |
| 12 | 4 | Plain, T unset | `p12_4_2` | 4.774 | 29,335.5 |

The README and home page cite `p12_4_2`, the 12 nm, four-GPU row at
29,335.5 MCUPS. The complete mixed-build gate record retains its original verdicts.

## Release re-measurement RW80V

Internal release walk RW80V, 2026-11-30, one Tesla V100-PCIe 32 GB node, open v0 build (`tools/build_v1.sh`, built in
177 s). Each case ran twice, interleaved S1 to S5; the table gives the faster whole-loop throughput and its ratio to the
record above. No tolerance was registered for this repeat; it checks that the published plain numbers still hold.

| case | record | re-measured | ratio |
|---|---|---|---|
| S1 OTB10, open-space sphere (600 steps) | 5,591 MCUPS | 5,637.0 MCUPS | 1.008 |
| S2 TBF6, 1 GPU (2000 steps) | 8,751.7 MCUPS | 8,717.0 MCUPS | 0.996 |
| S3 TBF6, 2 GPUs (2000 steps) | 15,886.2 MCUPS | 15,761.4 MCUPS | 0.992 |
| S4 TBF6, 4 GPUs (2000 steps) | 27,889.6 MCUPS | 27,508.5 MCUPS | 0.986 |
| S5 TBF8, 4 GPUs (1000 steps) | 29,335.5 MCUPS | 28,982.6 MCUPS | 0.988 |
