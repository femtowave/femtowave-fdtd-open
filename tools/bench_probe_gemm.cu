// Synthetic probe DFT throughput experiment. Not a solver path or an FDTD speed claim.
// Build: nvcc -O3 -arch=sm_70 -std=c++17 -o bench_probe_gemm tools/bench_probe_gemm.cu -lcublas
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

static void check(cudaError_t rc, const char* call) {
    if (rc != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", call, cudaGetErrorString(rc)); std::exit(2); }
}
static void check(cublasStatus_t rc, const char* call) {
    if (rc != CUBLAS_STATUS_SUCCESS) { std::fprintf(stderr, "%s: cuBLAS status %d\n", call, (int)rc); std::exit(2); }
}
#define CU(x) check((x), #x)
#define BLAS(x) check((x), #x)

__global__ static void sample(float* s, const float* field, int points, int step) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < points) s[p] = field[p] * (1.0f + 0.0001f * (float)step);
}

struct Result { float ms; std::vector<float> spectrum; };

static Result run(int points, int freq, int steps, int block, bool pipelined) {
    const int cols = 2 * freq;
    const int chunks = (steps + block - 1) / block;
    const size_t spectrum_n = (size_t)points * cols;
    std::vector<float> hfield(points), hphase((size_t)steps * cols);
    for (int p = 0; p < points; ++p) hfield[p] = (float)((p % 17) - 8) / 9.0f;
    const double pi = std::acos(-1.0);
    for (int t = 0; t < steps; ++t) for (int f = 0; f < freq; ++f) {
        const double angle = 2.0 * pi * (f + 1) * t / (double)steps;
        hphase[(size_t)t * cols + f] = (float)std::cos(angle);
        hphase[(size_t)t * cols + freq + f] = (float)-std::sin(angle);
    }

    float *dfield = nullptr, *dphase = nullptr, *ds[2] = {nullptr, nullptr}, *dc = nullptr;
    CU(cudaMalloc(&dfield, (size_t)points * sizeof(float)));
    CU(cudaMalloc(&dphase, hphase.size() * sizeof(float)));
    CU(cudaMalloc(&ds[0], (size_t)points * block * sizeof(float)));
    if (pipelined) CU(cudaMalloc(&ds[1], (size_t)points * block * sizeof(float)));
    else ds[1] = ds[0];
    CU(cudaMalloc(&dc, spectrum_n * sizeof(float)));
    CU(cudaMemcpy(dfield, hfield.data(), (size_t)points * sizeof(float), cudaMemcpyHostToDevice));
    CU(cudaMemcpy(dphase, hphase.data(), hphase.size() * sizeof(float), cudaMemcpyHostToDevice));
    CU(cudaMemset(dc, 0, spectrum_n * sizeof(float)));
    // The timed streams below are nonblocking. Their work is not ordered
    // behind the legacy default stream's memset merely by host call order.
    CU(cudaDeviceSynchronize());

    cudaStream_t gather = nullptr, gemm = nullptr;
    CU(cudaStreamCreateWithFlags(&gather, cudaStreamNonBlocking));
    if (pipelined) CU(cudaStreamCreateWithFlags(&gemm, cudaStreamNonBlocking));
    else gemm = gather;
    cublasHandle_t cb;
    BLAS(cublasCreate(&cb));
    BLAS(cublasSetStream(cb, gemm));
    cudaEvent_t begin, end;
    // The host queues the entire run ahead. Give each chunk its own event
    // generation so a later record cannot replace an earlier dependency.
    std::vector<cudaEvent_t> filled(chunks, nullptr), consumed(chunks, nullptr);
    CU(cudaEventCreate(&begin)); CU(cudaEventCreate(&end));
    if (pipelined) for (int c = 0; c < chunks; ++c) {
        CU(cudaEventCreateWithFlags(&filled[c], cudaEventDisableTiming));
        CU(cudaEventCreateWithFlags(&consumed[c], cudaEventDisableTiming));
    }

    const float alpha = 1.0f, beta = 1.0f;
    CU(cudaEventRecord(begin, gather));
    for (int c = 0; c < chunks; ++c) {
        const int b = pipelined ? c % 2 : 0;
        const int first = c * block;
        const int len = std::min(block, steps - first);
        if (pipelined && c >= 2) CU(cudaStreamWaitEvent(gather, consumed[c - 2], 0));
        for (int t = 0; t < len; ++t) {
            sample<<<(points + 255) / 256, 256, 0, gather>>>(ds[b] + (size_t)t * points,
                                                               dfield, points, first + t);
        }
        CU(cudaGetLastError());
        if (pipelined) {
            CU(cudaEventRecord(filled[c], gather));
            CU(cudaStreamWaitEvent(gemm, filled[c], 0));
        }
        // Row-major [len,points] samples are column-major [points,len].
        // The transpose flag gives [len,points] without a copy.
        BLAS(cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_T, cols, points, len,
                         &alpha, dphase + (size_t)first * cols, cols,
                         ds[b], points, &beta, dc, cols));
        if (pipelined) CU(cudaEventRecord(consumed[c], gemm));
    }
    CU(cudaEventRecord(end, gemm)); CU(cudaEventSynchronize(end));
    float elapsed = 0.0f; CU(cudaEventElapsedTime(&elapsed, begin, end));
    Result out{elapsed, std::vector<float>(spectrum_n)};
    CU(cudaMemcpy(out.spectrum.data(), dc, spectrum_n * sizeof(float), cudaMemcpyDeviceToHost));

    if (pipelined) for (int c = 0; c < chunks; ++c) {
        CU(cudaEventDestroy(filled[c])); CU(cudaEventDestroy(consumed[c]));
    }
    CU(cudaEventDestroy(begin)); CU(cudaEventDestroy(end));
    BLAS(cublasDestroy(cb));
    if (pipelined) CU(cudaStreamDestroy(gemm));
    CU(cudaStreamDestroy(gather));
    CU(cudaFree(dc)); CU(cudaFree(ds[0]));
    if (pipelined) CU(cudaFree(ds[1]));
    CU(cudaFree(dphase)); CU(cudaFree(dfield));
    return out;
}

static bool compare(const Result& a, const Result& b, double* max_abs, double* max_scaled) {
    *max_abs = 0.0; *max_scaled = 0.0;
    bool reported = false;
    for (size_t i = 0; i < a.spectrum.size(); ++i) {
        const double x = a.spectrum[i], y = b.spectrum[i];
        if (!std::isfinite(x) || !std::isfinite(y)) return false;
        const double d = std::abs(x - y);
        const double scaled = d / std::max(1.0, std::abs(x));
        if (!reported && (d > 1e-4 || scaled > 1e-5)) {
            std::printf("first_mismatch index=%zu single=%.9g double=%.9g abs=%.9g scaled=%.9g\n",
                        i, x, y, d, scaled);
            reported = true;
        }
        *max_abs = std::max(*max_abs, d);
        *max_scaled = std::max(*max_scaled, scaled);
    }
    return *max_abs <= 1e-4 && *max_scaled <= 1e-5;
}

static bool direct_check(const Result& r, int points, int freq, int steps) {
    const double pi = std::acos(-1.0);
    double worst = 0.0;
    for (int p = 0; p < std::min(points, 8); ++p) for (int f = 0; f < freq; ++f) {
        double re = 0.0, im = 0.0;
        const double field = (double)((p % 17) - 8) / 9.0;
        for (int t = 0; t < steps; ++t) {
            const double x = field * (1.0 + 0.0001 * t);
            const double angle = 2.0 * pi * (f + 1) * t / (double)steps;
            re += x * std::cos(angle); im -= x * std::sin(angle);
        }
        worst = std::max(worst, std::abs(re - r.spectrum[(size_t)p * 2 * freq + f]));
        worst = std::max(worst, std::abs(im - r.spectrum[(size_t)p * 2 * freq + freq + f]));
    }
    std::printf("direct_check points=%d freq=%d steps=%d max_abs=%.9g threshold=1e-3\n",
                points, freq, steps, worst);
    return worst <= 1e-3;
}

int main() {
    int device = 0; CU(cudaGetDevice(&device));
    cudaDeviceProp prop; CU(cudaGetDeviceProperties(&prop, device));
    std::printf("GPU=%s synthetic probe DFT, one stream versus event-synchronized two streams\n", prop.name);
    std::printf("registered: same-output max_abs<=1e-4, max_scaled<=1e-5; direct subset max_abs<=1e-3\n");
    bool ok = true;
    for (int steps : {1, 129}) {
        const Result single = run(64, 3, steps, 128, false);
        const Result double_buf = run(64, 3, steps, 128, true);
        double a = 0.0, s = 0.0;
        const bool pair_ok = compare(single, double_buf, &a, &s);
        const bool direct_ok = direct_check(single, 64, 3, steps);
        std::printf("partial steps=%d pair_abs=%.9g pair_scaled=%.9g %s\n",
                    steps, a, s, pair_ok && direct_ok ? "PASS" : "FAIL");
        ok &= pair_ok && direct_ok;
    }
    std::printf("ports,probes,components,freq,steps,B,single_median_ms,double_median_ms,double/single,max_abs,max_scaled,result\n");
    for (int ports : {1, 2}) for (int block : {32, 64, 128, 256}) {
        const int points = ports * 10000 * 6;
        std::vector<float> single_ms, double_ms;
        double a = 0.0, s = 0.0;
        bool pair_ok = true;
        for (int rep = 0; rep < 3; ++rep) {
            // Interleave the order to limit a warm-up or clock drift bias.
            Result single, double_buf;
            if (rep % 2 == 0) {
                single = run(points, 101, 512, block, false);
                double_buf = run(points, 101, 512, block, true);
            } else {
                double_buf = run(points, 101, 512, block, true);
                single = run(points, 101, 512, block, false);
            }
            double ar = 0.0, sr = 0.0;
            pair_ok &= compare(single, double_buf, &ar, &sr);
            if (rep == 0) {
                pair_ok &= direct_check(single, points, 101, 512);
                pair_ok &= direct_check(double_buf, points, 101, 512);
            }
            a = std::max(a, ar); s = std::max(s, sr);
            single_ms.push_back(single.ms); double_ms.push_back(double_buf.ms);
        }
        std::sort(single_ms.begin(), single_ms.end());
        std::sort(double_ms.begin(), double_ms.end());
        const float sm = single_ms[1], dm = double_ms[1];
        pair_ok &= sm > 0.0f && dm > 0.0f;
        std::printf("%d,10000,6,101,512,%d,%.6f,%.6f,%.6f,%.9g,%.9g,%s\n",
                    ports, block, sm, dm, dm / sm,
                    a, s, pair_ok ? "PASS" : "FAIL");
        ok &= pair_ok;
    }
    return ok ? 0 : 1;
}
