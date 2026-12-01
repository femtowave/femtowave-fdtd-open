# Synthetic probe DFT GEMM and double buffering

`tools/bench_probe_gemm.cu` isolates the arithmetic and scheduling proposed
for an arbitrary-probe frequency monitor. It packs six component samples for
10,000 probes per port, applies a `2F × B` cosine/sine phase matrix with one
cuBLAS SGEMM per chunk, and compares one stream with two buffers on separate
sample and GEMM streams. CUDA events mark a full buffer and prevent reuse until
its GEMM consumes it. A 1-step and a 129-step case check the final partial
chunk.

The sample kernel reads a synthetic field and writes time-major samples. There
is no Yee update, physical probe interpolation, source, R/T calculation or
port-mode projection. The two-port case doubles the packed point count; it
does not model two physical ports. Timing is therefore **monitor workload
only**, not an FDTD whole-loop speedup. The tool makes no choice of production
buffer size or backend.

## Registered checks and measurement

Build on V100 with CUDA 12.6:

```sh
nvcc -O3 -arch=sm_70 -std=c++17 -o bench_probe_gemm tools/bench_probe_gemm.cu -lcublas
./bench_probe_gemm
```

Before the GPU run, the checks are fixed as follows:

- Single versus double buffer: maximum absolute difference `<= 1e-4` and
  maximum difference divided by `max(1, |single|)` `<= 1e-5`; reject NaN/Inf.
- Direct double-precision sum on the first eight points for 1 and 129 steps
  and for the first repetition of each large case, in both variants: maximum
  absolute difference `<= 1e-3`.
- Every timed case must have positive elapsed time. Report three interleaved
  repetitions per variant as medians; no speedup threshold is registered.

Cases use 101 frequencies, 512 steps, `B=32,64,128,256`, and 1 or 2 synthetic
port groups (`P=60,000` or `120,000`). Run the same code on RTX 3060 with
`-arch=sm_86` before drawing a cross-device conclusion. A production solver
integration also needs physical Yee sample locations, H half-step phases,
multi-GPU ownership, graph capture, event lifetime on rerun, peak device
memory and comparisons against the running DFT for R/T and resonances.

## V100 result (2026-10-02)

Job `P16c_v100_probe_bench` (Slurm `10310278`) ran source commit `719b972`
from archive MD5 `6e02ef4c8da9cdc81fd962e47c821d01` on a Tesla
V100-PCIE-32GB. The CUDA build, 1- and 129-step partial-chunk checks, all
eight large-case checks, and three interleaved repetitions per case passed.
The single- and double-buffer outputs were identical in these runs. The
largest direct-sum difference among the sampled points was `8.21094431e-05`,
below the registered `1e-3` threshold.

| Synthetic port groups | `B` | One stream median (ms) | Double buffer median (ms) | Double / one |
|---:|---:|---:|---:|---:|
| 1 | 32 | 4.155 | 5.174 | 1.245 |
| 1 | 64 | 3.203 | 4.199 | 1.311 |
| 1 | 128 | 2.831 | 3.750 | 1.324 |
| 1 | 256 | 2.618 | 3.317 | 1.267 |
| 2 | 32 | 7.123 | 8.025 | 1.127 |
| 2 | 64 | 5.279 | 6.177 | 1.170 |
| 2 | 128 | 4.592 | 5.399 | 1.176 |
| 2 | 256 | 4.031 | 4.764 | 1.182 |

The two-stream version was slower for every synthetic case. This measures
sample-kernel writes plus cuBLAS work without an FDTD update. It does not
establish whether a GEMM could be hidden behind real field updates, and gives
no reason to enable double buffering in the production solver yet.

Jobs `P16a` (`10310268`) and `P16b` (`10310276`) **failed** the same-output
gate at two-port `B=32,64,128`; they remain failed records. `P16b` gave each
chunk a distinct event and still failed. `P16c` added an initialization
barrier before launching nonblocking streams, with unchanged pairwise
tolerances and additional direct checks, and passed. The order-dependent
earlier outputs and this controlled change support an initialization race
between the default-stream `cudaMemset` and the timed streams as the cause.
