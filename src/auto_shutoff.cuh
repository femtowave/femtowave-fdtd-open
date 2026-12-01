// auto_shutoff.cuh: the automatic shutoff shared by the scenes (--auto-shutoff FRAC, environment FDTD_AUTO_SHUTOFF;
// docs/autostop.md section 8).
//
// Rule. Every `every` time steps (100), after the step, S(n) = sum over the three E components of E^2 over the region
// between the absorbing layers (every x, y, z index inside the CPML slabs; no material or cell weights). The run stops
// at the first check after the source has ended (step > t_clear) at which
//     S(n) <= frac * max_{m <= n} S(m)                                  (frac = 1e-6 unless set)
// nmax stays the upper limit. S is an indicator of the field left in the grid, in the sense of the field-energy
// fraction a user sets in a shutoff level; it is not the stored electromagnetic energy of docs/autostop.md section 2
// (no constitutive weights, no H, no material storage), and it bounds no output error. What it does guarantee is the
// quantity it states: the squared field left in the region is at most frac of its peak.
//
// Arithmetic. Each component's region is a box of indices; a thread squares one node (in double), a block sums its
// 256 values in a fixed tree, and one thread adds the block partials in a fixed order (k_fold). The result does not
// depend on the launch order, so a check prints the same S on every run. Nothing runs between checks: a run with the
// shutoff off (frac 0) launches nothing from this file.
//
// Layouts. A node index is affine in (i, k, j): base + i * si + k * sk + j * sj (Box). The open-space arrays are
// fdtd::idx3(i, k, j, D2, D3); the periodic scene's are idx3(i, j, k, Nz, Ny). The scenes fill the Box.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
#include "auto_shutoff.hpp"

namespace fdtd_shutoff {

static constexpr int kThreads = 256;

// index(i, k, j) = base + i * si + k * sk + j * sj for i in [i0, i0 + ni), k in [k0, k0 + nk), j in [j0, j0 + nj)
struct Box {
    long long base = 0, si = 0, sk = 0, sj = 0;
    int i0 = 0, k0 = 0, j0 = 0, ni = 0, nk = 0, nj = 0;
    __host__ __device__ long long count() const { return (long long)ni * nk * nj; }
};

__device__ __forceinline__ void block_sum(double v, double* __restrict__ part) {
    __shared__ double sh[kThreads];
    sh[threadIdx.x] = v;
    __syncthreads();
    for (int s = kThreads / 2; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) part[blockIdx.x] = sh[0];
}

// part[block] = sum over the block's nodes of f^2 (double)
template <typename R>
__global__ static void k_sum_sq(const R* __restrict__ f, Box b, double* __restrict__ part) {
    const long long t = (long long)blockIdx.x * kThreads + threadIdx.x;
    double v = 0.0;
    if (t < b.count()) {
        const int j = b.j0 + (int)(t % b.nj);
        const int k = b.k0 + (int)((t / b.nj) % b.nk);
        const int i = b.i0 + (int)(t / ((long long)b.nj * b.nk));
        const long long id = b.base + (long long)i * b.si + (long long)k * b.sk + (long long)j * b.sj;
        const double x = (double)f[id];
        v = x * x;
    }
    block_sum(v, part);
}

// acc[0] += sum(part[0..nb)): one block; thread t sums part[t], part[t + kThreads], ... in order, then the fixed tree.
// The order is fixed, so the result is the same on every run.
__global__ static void k_fold(const double* __restrict__ part, int nb, double* __restrict__ acc) {
    double s = 0.0;
    for (int q = threadIdx.x; q < nb; q += kThreads) s += part[q];
    __shared__ double sh[kThreads];
    sh[threadIdx.x] = s;
    __syncthreads();
    for (int w = kThreads / 2; w > 0; w >>= 1) {
        if ((int)threadIdx.x < w) sh[threadIdx.x] += sh[threadIdx.x + w];
        __syncthreads();
    }
    if (threadIdx.x == 0) acc[0] += sh[0];
}

static inline int blocks(long long n) { return (int)((n + kThreads - 1) / kThreads); }

// The partial buffer and accumulator of one CUDA device. A scene keeps one Accum per device its fields live on.
struct Accum {
    int dev = -1;
    double* part = nullptr;
    double* acc = nullptr;
    int nb = 0;
    static void must(cudaError_t e, const char* what) {
        if (e != cudaSuccess) throw std::runtime_error(std::string("auto-shutoff: ") + what + ": " + cudaGetErrorString(e));
    }
    void setup(int device, long long max_nodes) {
        dev = device;
        nb = std::max(1, blocks(max_nodes));
        int prev = 0; must(cudaGetDevice(&prev), "cudaGetDevice"); if (dev >= 0 && dev != prev) must(cudaSetDevice(dev), "cudaSetDevice");
        must(cudaMalloc(&part, (size_t)nb * sizeof(double)), "cudaMalloc(part)");
        must(cudaMalloc(&acc, sizeof(double)), "cudaMalloc(acc)");
        if (dev >= 0 && dev != prev) must(cudaSetDevice(prev), "cudaSetDevice(prev)");
    }
    void release() {
        if (part) cudaFree(part); if (acc) cudaFree(acc);
        part = nullptr; acc = nullptr;
    }
    // the caller has selected this device
    void begin(cudaStream_t st) const { must(cudaMemsetAsync(acc, 0, sizeof(double), st), "cudaMemsetAsync"); }
    template <typename R>
    void add(const R* f, const Box& b, cudaStream_t st) const {
        const long long n = b.count();
        if (n <= 0) return;
        const int nbl = blocks(n);
        k_sum_sq<R><<<nbl, kThreads, 0, st>>>(f, b, part);
        k_fold<<<1, kThreads, 0, st>>>(part, nbl, acc);
    }
    double finish(cudaStream_t st) const {
        double h = 0.0;
        must(cudaGetLastError(), "kernel launch");
        must(cudaMemcpyAsync(&h, acc, sizeof(double), cudaMemcpyDeviceToHost, st), "cudaMemcpyAsync");
        must(cudaStreamSynchronize(st), "cudaStreamSynchronize");
        return h;
    }
};

inline void print_header(const Rule& R, const char* region, int ndom) {
    std::printf("[SHUTOFF] level %g: sum of E^2 over %s, checked every %d steps after step %ld, %d domain(s); nmax is the upper limit\n",
                R.frac, region, R.every, R.t_clear, ndom);
    std::fflush(stdout);
}
inline void print_check(const Rule& R, long n) {
    std::printf("[SHUTOFF] step %ld E2/peak %.3e%s\n", n, R.ratio(), R.status == Rule::STOPPED ? " -> stop" : "");
}
}  // namespace fdtd_shutoff
