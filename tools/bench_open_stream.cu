// bench_open_stream.cu -- report-only microbenchmark (not part of the solver): how close can the open-space Yee update
// of a vacuum/dielectric interior get to the memory bandwidth? Same array layout as the open-space scene (j fastest,
// then k, then i; index (i * NZ + k) * NY + j), fp32 fields, one byte of material id per E component, ca / cb from
// __constant__ tables, per-axis inverse spacings (den arrays), no CPML (the interior).
//
//   copy      cudaMemcpy D2D of one field array: the practical bandwidth ceiling
//   V0 b      one thread per cell, block b (the scene's fused kernels: (16,4,4))
//   V2 JB     the PBC scene's thread order (FDTD_PBC_REMAP): 1-D blocks of 256, j fastest, then JB consecutive k planes,
//             then i, then the next k block; __launch_bounds__(256, 2) as PBC_LB_H
//   V1 bx,by  2.5D: a thread per (j, k) marches along i and keeps the i-1 / i+1 planes it needs in registers, so
//             every field value is read from DRAM once per half step (the j / k neighbours come through L1)
//
// Bandwidth is reported on the minimum traffic: H half step 9 floats (read H, E; write H) = 36 B/cell, E half step
// 9 floats + 3 bytes = 39 B/cell. Cells/s = cells / (t_H + t_E). The arithmetic is the scene's interior form but the
// coefficients are not the scene's (this is about bytes, not physics); V0 and V1 are checked against each other.
//
// build: nvcc -O3 -arch=sm_86 -o bench_open_stream tools/bench_open_stream.cu      run: ./bench_open_stream [N] [reps]
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cmath>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA %s at %d\n", cudaGetErrorString(e_), __LINE__); std::exit(1); } } while (0)

__constant__ float c_ca[8], c_cb[8];

struct F {
    float *Hx, *Hy, *Hz, *Ex, *Ey, *Ez; const unsigned char *mx, *my, *mz;
    const float *dx_, *dy_, *dz_;   // inverse spacings per index (graded-ready)
    int NX, NZ, NY; float DA, DB;
};

__device__ __forceinline__ size_t ix(const F& f, int i, int k, int j) { return ((size_t)i * f.NZ + k) * f.NY + j; }

// ---------------- V0: one thread per cell ----------------
__global__ void h_v0(F f) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x + 1, k = blockIdx.y * blockDim.y + threadIdx.y + 1, i = blockIdx.z * blockDim.z + threadIdx.z + 1;
    if (i > f.NX - 2 || k > f.NZ - 2 || j > f.NY - 2) return;
    const size_t c = ix(f, i, k, j), sk = f.NY, si = (size_t)f.NZ * f.NY;
    const float ey = f.Ey[c], ez = f.Ez[c], ex = f.Ex[c];
    f.Hx[c] = f.DA * f.Hx[c] + f.DB * ((f.Ey[c + sk] - ey) * f.dz_[k] + (ez - f.Ez[c + 1]) * f.dy_[j]);
    f.Hz[c] = f.DA * f.Hz[c] + f.DB * ((ey - f.Ey[c + si]) * f.dx_[i] + (f.Ex[c + 1] - ex) * f.dy_[j]);
    f.Hy[c] = f.DA * f.Hy[c] + f.DB * ((f.Ez[c + si] - ez) * f.dx_[i] + (ex - f.Ex[c + sk]) * f.dz_[k]);
}
__global__ void e_v0(F f) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x + 1, k = blockIdx.y * blockDim.y + threadIdx.y + 1, i = blockIdx.z * blockDim.z + threadIdx.z + 1;
    if (i > f.NX - 2 || k > f.NZ - 2 || j > f.NY - 2) return;
    const size_t c = ix(f, i, k, j), sk = f.NY, si = (size_t)f.NZ * f.NY;
    const float hy = f.Hy[c], hz = f.Hz[c], hx = f.Hx[c];
    const unsigned char a = f.mx[c], b = f.mz[c], d = f.my[c];
    f.Ex[c] = c_ca[a] * f.Ex[c] + c_cb[a] * ((f.Hy[c - sk] - hy) * f.dz_[k] + (hz - f.Hz[c - 1]) * f.dy_[j]);
    f.Ez[c] = c_ca[b] * f.Ez[c] + c_cb[b] * ((hy - f.Hy[c - si]) * f.dx_[i] + (f.Hx[c - 1] - hx) * f.dy_[j]);
    f.Ey[c] = c_ca[d] * f.Ey[c] + c_cb[d] * ((f.Hz[c - si] - hz) * f.dx_[i] + (hx - f.Hx[c - sk]) * f.dz_[k]);
}

// ---------------- V1: 2.5D march along i ----------------
__global__ void h_v1(F f) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x + 1, k = blockIdx.y * blockDim.y + threadIdx.y + 1;
    if (k > f.NZ - 2 || j > f.NY - 2) return;
    const size_t sk = f.NY, si = (size_t)f.NZ * f.NY;
    const float dyj = f.dy_[j], dzk = f.dz_[k];
    size_t c = ix(f, 1, k, j);
    float ey = f.Ey[c], ez = f.Ez[c];
    for (int i = 1; i <= f.NX - 2; ++i, c += si) {
        const float eyn = f.Ey[c + si], ezn = f.Ez[c + si], ex = f.Ex[c], dxi = f.dx_[i];
        f.Hx[c] = f.DA * f.Hx[c] + f.DB * ((f.Ey[c + sk] - ey) * dzk + (ez - f.Ez[c + 1]) * dyj);
        f.Hz[c] = f.DA * f.Hz[c] + f.DB * ((ey - eyn) * dxi + (f.Ex[c + 1] - ex) * dyj);
        f.Hy[c] = f.DA * f.Hy[c] + f.DB * ((ezn - ez) * dxi + (ex - f.Ex[c + sk]) * dzk);
        ey = eyn; ez = ezn;
    }
}
__global__ void e_v1(F f) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x + 1, k = blockIdx.y * blockDim.y + threadIdx.y + 1;
    if (k > f.NZ - 2 || j > f.NY - 2) return;
    const size_t sk = f.NY, si = (size_t)f.NZ * f.NY;
    const float dyj = f.dy_[j], dzk = f.dz_[k];
    size_t c = ix(f, 1, k, j);
    float hyp = f.Hy[c - si], hzp = f.Hz[c - si];
    for (int i = 1; i <= f.NX - 2; ++i, c += si) {
        const float hy = f.Hy[c], hz = f.Hz[c], hx = f.Hx[c], dxi = f.dx_[i];
        const unsigned char a = f.mx[c], b = f.mz[c], d = f.my[c];
        f.Ex[c] = c_ca[a] * f.Ex[c] + c_cb[a] * ((f.Hy[c - sk] - hy) * dzk + (hz - f.Hz[c - 1]) * dyj);
        f.Ez[c] = c_ca[b] * f.Ez[c] + c_cb[b] * ((hy - hyp) * dxi + (f.Hx[c - 1] - hx) * dyj);
        f.Ey[c] = c_ca[d] * f.Ey[c] + c_cb[d] * ((hzp - hz) * dxi + (hx - f.Hx[c - sk]) * dzk);
        hyp = hy; hzp = hz;
    }
}

// ---------------- V2: the PBC thread order ----------------
__device__ __forceinline__ bool decode_v2(const F& f, unsigned jb, int& i, int& k, int& j) {
    const unsigned N = (unsigned)(f.NY - 2), NXi = (unsigned)(f.NX - 2), NZi = (unsigned)(f.NZ - 2);
    const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned rq = t / N; j = (int)(t - rq * N) + 1;
    const unsigned jr = rq % jb, r2 = rq / jb;
    const unsigned iq = r2 / NXi; i = (int)(r2 - iq * NXi) + 1;
    k = (int)(iq * jb + jr) + 1;
    return k <= (int)NZi && iq * jb < NZi + jb;
}
__global__ void __launch_bounds__(256, 2) h_v2(F f, unsigned jb) {
    int i, k, j; if (!decode_v2(f, jb, i, k, j)) return;
    const size_t c = ix(f, i, k, j), sk = f.NY, si = (size_t)f.NZ * f.NY;
    const float ey = f.Ey[c], ez = f.Ez[c], ex = f.Ex[c];
    f.Hx[c] = f.DA * f.Hx[c] + f.DB * ((f.Ey[c + sk] - ey) * f.dz_[k] + (ez - f.Ez[c + 1]) * f.dy_[j]);
    f.Hz[c] = f.DA * f.Hz[c] + f.DB * ((ey - f.Ey[c + si]) * f.dx_[i] + (f.Ex[c + 1] - ex) * f.dy_[j]);
    f.Hy[c] = f.DA * f.Hy[c] + f.DB * ((f.Ez[c + si] - ez) * f.dx_[i] + (ex - f.Ex[c + sk]) * f.dz_[k]);
}
__global__ void __launch_bounds__(256, 2) e_v2(F f, unsigned jb) {
    int i, k, j; if (!decode_v2(f, jb, i, k, j)) return;
    const size_t c = ix(f, i, k, j), sk = f.NY, si = (size_t)f.NZ * f.NY;
    const float hy = f.Hy[c], hz = f.Hz[c], hx = f.Hx[c];
    const unsigned char a = f.mx[c], b = f.mz[c], d = f.my[c];
    f.Ex[c] = c_ca[a] * f.Ex[c] + c_cb[a] * ((f.Hy[c - sk] - hy) * f.dz_[k] + (hz - f.Hz[c - 1]) * f.dy_[j]);
    f.Ez[c] = c_ca[b] * f.Ez[c] + c_cb[b] * ((hy - f.Hy[c - si]) * f.dx_[i] + (f.Hx[c - 1] - hx) * f.dy_[j]);
    f.Ey[c] = c_ca[d] * f.Ey[c] + c_cb[d] * ((f.Hz[c - si] - hz) * f.dx_[i] + (hx - f.Hx[c - sk]) * f.dz_[k]);
}

int main(int argc, char** argv) {
    const int N = argc > 1 ? std::atoi(argv[1]) : 256, reps = argc > 2 ? std::atoi(argv[2]) : 50;
    cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0));
    std::printf("device %s, %d SMs, L2 %d KB; grid %d^3 interior, fp32, %d reps\n", p.name, p.multiProcessorCount, p.l2CacheSize / 1024, N, reps);
    F f; f.NX = f.NZ = f.NY = N + 2; f.DA = 1.0f; f.DB = 0.25f;
    const size_t n = (size_t)f.NX * f.NZ * f.NY, cells = (size_t)N * N * N;
    float* a[6];
    for (auto& q : a) { CK(cudaMalloc(&q, n * sizeof(float))); }
    unsigned char* m[3]; for (auto& q : m) { CK(cudaMalloc(&q, n)); }
    float* d[3]; for (auto& q : d) { CK(cudaMalloc(&q, f.NX * sizeof(float))); }
    { std::vector<float> h(n); for (size_t q = 0; q < n; ++q) h[q] = std::sin(0.001f * (float)(q % 100003));
      for (auto& q : a) CK(cudaMemcpy(q, h.data(), n * sizeof(float), cudaMemcpyHostToDevice));
      std::vector<unsigned char> hm(n); for (size_t q = 0; q < n; ++q) hm[q] = (unsigned char)((q / 777) % 3 == 0);
      for (auto& q : m) CK(cudaMemcpy(q, hm.data(), n, cudaMemcpyHostToDevice));
      std::vector<float> hd(f.NX, 0.3f); for (auto& q : d) CK(cudaMemcpy(q, hd.data(), f.NX * sizeof(float), cudaMemcpyHostToDevice)); }
    const float ca[8] = {1, 0.98f, 1, 1, 1, 1, 1, 1}, cb[8] = {0.5f, 0.2f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f};
    CK(cudaMemcpyToSymbol(c_ca, ca, sizeof ca)); CK(cudaMemcpyToSymbol(c_cb, cb, sizeof cb));
    f.Hx = a[0]; f.Hy = a[1]; f.Hz = a[2]; f.Ex = a[3]; f.Ey = a[4]; f.Ez = a[5]; f.mx = m[0]; f.my = m[1]; f.mz = m[2];
    f.dx_ = d[0]; f.dy_ = d[1]; f.dz_ = d[2];
    cudaEvent_t t0, t1; CK(cudaEventCreate(&t0)); CK(cudaEventCreate(&t1));
    auto timeit = [&](auto&& fn) { fn(); CK(cudaDeviceSynchronize()); CK(cudaEventRecord(t0)); for (int r = 0; r < reps; ++r) fn();
        CK(cudaEventRecord(t1)); CK(cudaEventSynchronize(t1)); float ms; CK(cudaEventElapsedTime(&ms, t0, t1)); return ms / reps; };
    float* tmp; CK(cudaMalloc(&tmp, n * sizeof(float)));
    const float tc = timeit([&] { CK(cudaMemcpyAsync(tmp, a[0], n * sizeof(float), cudaMemcpyDeviceToDevice)); });
    const double bwc = 2.0 * n * sizeof(float) / (tc * 1e-3) / 1e9;
    std::printf("copy D2D: %.3f ms  %.1f GB/s (read + write)\n", tc, bwc);
    auto report = [&](const char* name, float th, float te) {
        const double gh = 36.0 * cells / (th * 1e-3) / 1e9, ge = 39.0 * cells / (te * 1e-3) / 1e9, gc = cells / ((th + te) * 1e-3) / 1e9;
        std::printf("%-14s H %7.3f ms %6.1f GB/s (%3.0f%%)  E %7.3f ms %6.1f GB/s (%3.0f%%)  -> %.3f Gcells/s\n", name, th, gh, 100 * gh / bwc, te, ge, 100 * ge / bwc, gc);
    };
    const dim3 shapes[] = {dim3(16, 4, 4), dim3(32, 4, 2), dim3(32, 8, 1), dim3(64, 4, 1), dim3(32, 2, 4)};
    for (const dim3& b : shapes) {
        const dim3 g((N + b.x - 1) / b.x, (N + b.y - 1) / b.y, (N + b.z - 1) / b.z);
        const float th = timeit([&] { h_v0<<<g, b>>>(f); }), te = timeit([&] { e_v0<<<g, b>>>(f); });
        char nm[32]; std::snprintf(nm, sizeof nm, "V0 %u,%u,%u", b.x, b.y, b.z); report(nm, th, te);
    }
    const dim3 s2[] = {dim3(32, 4), dim3(32, 8), dim3(64, 2), dim3(64, 4), dim3(128, 1), dim3(32, 16)};
    for (const dim3& b : s2) {
        const dim3 g((N + b.x - 1) / b.x, (N + b.y - 1) / b.y);
        const float th = timeit([&] { h_v1<<<g, b>>>(f); }), te = timeit([&] { e_v1<<<g, b>>>(f); });
        char nm[32]; std::snprintf(nm, sizeof nm, "V1 %u,%u", b.x, b.y); report(nm, th, te);
    }
    for (unsigned jb : {4u, 8u, 16u, 32u, 64u}) {
        const size_t nkb = (N + jb - 1) / jb, tot = (size_t)N * jb * N * nkb;
        const unsigned g = (unsigned)((tot + 255) / 256);
        const float th = timeit([&] { h_v2<<<g, 256>>>(f, jb); }), te = timeit([&] { e_v2<<<g, 256>>>(f, jb); });
        char nm[32]; std::snprintf(nm, sizeof nm, "V2 JB %u", jb); report(nm, th, te);
    }
    // consistency: one H + E step of V0 and of V1 from the same state give the same fields
    {
        std::vector<std::vector<float>> s0(6, std::vector<float>(n)), s1(6, std::vector<float>(n));
        std::vector<float> h(n); for (size_t q = 0; q < n; ++q) h[q] = std::cos(0.0013f * (float)(q % 99991));
        auto reset = [&] { for (auto& q : a) CK(cudaMemcpy(q, h.data(), n * sizeof(float), cudaMemcpyHostToDevice)); };
        reset(); { dim3 b(16, 4, 4), g((N + 15) / 16, (N + 3) / 4, (N + 3) / 4); h_v0<<<g, b>>>(f); e_v0<<<g, b>>>(f); }
        for (int q = 0; q < 6; ++q) CK(cudaMemcpy(s0[q].data(), a[q], n * sizeof(float), cudaMemcpyDeviceToHost));
        reset(); { dim3 b(32, 8), g((N + 31) / 32, (N + 7) / 8); h_v1<<<g, b>>>(f); e_v1<<<g, b>>>(f); }
        for (int q = 0; q < 6; ++q) CK(cudaMemcpy(s1[q].data(), a[q], n * sizeof(float), cudaMemcpyDeviceToHost));
        size_t diff = 0; for (int q = 0; q < 6; ++q) diff += std::memcmp(s0[q].data(), s1[q].data(), n * sizeof(float)) != 0;
        std::printf("V0 vs V1 after one step: %s\n", diff ? "DIFFERENT" : "bit-identical");
    }
    return 0;
}
