#pragma once
// =============================================================================
// Indexing and array views.
//
// Layout: idx3(i, k, j, D2, D3) = (i*(D2+1) + k)*(D3+1) + j, so y (index j) is fastest, then z (k), and x (i) is
// slowest. D2 is the largest z index and D3 the largest y index of the array. Shape3::index and View3::index take
// the same (i, k, j) order.
//
// Array dimensions in this code are the LARGEST INDEX, not the element count, so every extent needs +1:
//     idx3(i, k, j, Nz+1, Ny+1)        shape of Ex
//     idx3(i, k, j, Nz,   Ny+1)        shape of Ez
//     idx3(i, k, j, Nz+1, Ny  )        shape of Ey
// A missing +1 does not fail to compile; it silently computes wrong indices.
//
// View3 fixes the shape once, where the array is created, so every use inherits it instead of each call site
// repeating the strides. index() keeps the idiom of sharing one linear index between several arrays of the same
// shape (`size_t id = idx3(...); Ex[id]; matid[id];`), so the compiler does not recompute it for each view.
// =============================================================================

#include <cstddef>
#include <type_traits>

namespace fdtd {

__host__ __device__ inline size_t idx2(size_t i, size_t k, size_t D2) {
    return i * (D2 + 1u) + k;
}
__host__ __device__ inline size_t idx3(size_t i, size_t k, size_t j, size_t D2, size_t D3) {
    return (i * (D2 + 1u) + k) * (D3 + 1u) + j;
}

// Shape3: the shape only; the pointer is passed separately as a raw __restrict__ pointer.
// Passing a View3 (pointer inside a struct) costs about 3 % in the H-field kernels, so kernels take raw pointers
// plus a Shape3 instead.
struct Shape3 {
    int d2;
    int d3;
    __host__ __device__ __forceinline__ size_t index(size_t i, size_t k, size_t j) const {
        return (i * ((size_t)d2 + 1u) + k) * ((size_t)d3 + 1u) + j;
    }
};

// d2 / d3 are largest indices; the real extents are d+1, as for idx3.
template <typename T>
struct View3 {
    T* __restrict__ p;
    int d2;
    int d3;

    View3() = default;
    __host__ __device__ __forceinline__ View3(T* q, int a, int b) : p(q), d2(a), d3(b) {}

    // View3<T> -> View3<const T>, for read-only kernel arguments (H fields, matid, ...). Without it the same
    // array would need a writable and a read-only view, and the shape would be declared twice.
    template <typename U, typename = typename std::enable_if<
                              std::is_same<T, const U>::value>::type>
    __host__ __device__ __forceinline__ View3(const View3<U>& o)
        : p(o.p), d2(o.d2), d3(o.d3) {}

    __host__ __device__ __forceinline__ Shape3 shape() const { return Shape3{d2, d3}; }

    __host__ __device__ __forceinline__ size_t index(size_t i, size_t k, size_t j) const {
        return (i * ((size_t)d2 + 1u) + k) * ((size_t)d3 + 1u) + j;
    }
    __host__ __device__ __forceinline__ T& operator()(size_t i, size_t k, size_t j) const {
        return p[index(i, k, j)];
    }
    __host__ __device__ __forceinline__ T& operator[](size_t lin) const { return p[lin]; }
    __host__ __device__ __forceinline__ operator bool() const { return p != nullptr; }
};

template <typename T>
__host__ __device__ inline View3<T> view3(T* p, int d2, int d3) {
    return View3<T>(p, d2, d3);
}

}  // namespace fdtd

// ---------------------------------------------------------------------------
// Kernel arguments: pointer and shape are passed together, expanded from a single token.
//
// Why not pass a View3: nvcc does not apply __restrict__ optimisations to a struct member, which makes the H-field
// kernels 2.4-3.4 % slower; a raw __restrict__ pointer plus a Shape3 is as fast as hand-written strides.
//
// Why pointer and shape cannot be mismatched: the call site writes one FDTD_ARG(v_Hy), and both expand from the
// same view, so there is no way to pair Hy with the shape of Hz.
// ---------------------------------------------------------------------------
#define FDTD_ARG(v) (v).p, (v).shape()
