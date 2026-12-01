#pragma once

#include <cmath>
#include <cstddef>
#include <type_traits>

#ifdef __CUDACC__
#define OBLIQUE_HD __host__ __device__ __forceinline__
#else
#define OBLIQUE_HD inline
#endif

namespace fdtd_scene_bloch {

template <class T> struct alignas(2 * sizeof(T)) Pair { T re, im; };

template <class T> OBLIQUE_HD Pair<T> operator+(Pair<T> a, Pair<T> b) { return {a.re + b.re, a.im + b.im}; }
template <class T> OBLIQUE_HD Pair<T> operator-(Pair<T> a, Pair<T> b) { return {a.re - b.re, a.im - b.im}; }
// Fix the device rounding points shared by the pair and future tiled updates.
template <class T> OBLIQUE_HD T rounded_product(T a, T b) {
#ifdef __CUDA_ARCH__
    if constexpr (std::is_same_v<T, float>) return __fmul_rn(a, b);
    else return __dmul_rn(a, b);
#else
    return a * b;
#endif
}
template <class T> OBLIQUE_HD T multiply_add(T a, T b, T c) {
#ifdef __CUDA_ARCH__
    if constexpr (std::is_same_v<T, float>) return __fmaf_rn(a, b, c);
    else return fma(a, b, c);
#else
    // The native CPU legacy replay uses its own compiler's contraction.
    return a * b + c;
#endif
}
template <class T> OBLIQUE_HD Pair<T> update(T s, Pair<T> a, Pair<T> old) {
    return {multiply_add(s, a.re, old.re), multiply_add(s, a.im, old.im)};
}
template <class T> OBLIQUE_HD Pair<T> cpml_history(T b, Pair<T> old, T c, Pair<T> dz) {
    return {multiply_add(b, old.re, rounded_product(c, dz.re)),
            multiply_add(b, old.im, rounded_product(c, dz.im))};
}

template <bool Forward, class T>
OBLIQUE_HD Pair<T> seam(Pair<T> a, Pair<T> phase) {
    if (phase.re == T(1) && phase.im == T(0)) return a;
    // The legacy sm_86 kernels round the cross products before the FMA.
    const T cross_re = rounded_product(a.im, phase.im);
    const T cross_im = rounded_product(a.re, phase.im);
    return {multiply_add(a.re, phase.re, Forward ? -cross_re : cross_re),
            multiply_add(a.im, phase.re, Forward ? cross_im : -cross_im)};
}

// X ghosts store (Ez, Ey) on the high E face and (Hz, Hy) on the low H face.
// Y ghosts store (Ez, Ex) on the high E face and (Hz, Hx) on the low H face.
// Each curl neighbor crosses at most one face. No corner values are consumed.
template <class T> struct PairGrid {
    int Nx, Ny, Nz;
    size_t pitch, plane;
    T dt;
    Pair<T> phx, phy;
    Pair<T> *Ex, *Ey, *Ez, *Hx, *Hy, *Hz;
    Pair<T> *pHx, *pHy, *pEx, *pEy;
    const T *bE, *cE, *bH, *cH, *cbx, *cby, *cbz;
    Pair<T> *highEx, *highEy, *lowHx, *lowHy;  // face buffers, named by axis
};

template <class T> OBLIQUE_HD size_t ID(const PairGrid<T>& g, int x, int y, int z) {
    return z * g.plane + y * g.pitch + x;
}
template <class T> OBLIQUE_HD size_t x_face(const PairGrid<T>& g, int y, int z) {
    return 2 * (static_cast<size_t>(z) * g.Ny + y);
}
template <class T> OBLIQUE_HD size_t y_face(const PairGrid<T>& g, int x, int z) {
    return 2 * (static_cast<size_t>(z) * g.Nx + x);
}

template <class T> OBLIQUE_HD void pair_H(const PairGrid<T>& g, int x, int y, int z) {
    const size_t id = ID(g, x, y, z);
    const bool high_x = x == g.Nx - 1, high_y = y == g.Ny - 1;
    const size_t fx = x_face(g, y, z), fy = y_face(g, x, z);
    if (z < g.Nz) {
        const Pair<T> ez = g.Ez[id];
        const Pair<T> dy = (high_y ? g.highEy[fy] : g.Ez[id + g.pitch]) - ez;
        const Pair<T> dx = (high_x ? g.highEx[fx] : g.Ez[id + 1]) - ez;
        const Pair<T> dz_y = g.Ey[id + g.plane] - g.Ey[id];
        const Pair<T> dz_x = g.Ex[id + g.plane] - g.Ex[id];
        const Pair<T> px = cpml_history(g.bH[z], g.pHx[id], g.cH[z], dz_y);
        const Pair<T> py = cpml_history(g.bH[z], g.pHy[id], g.cH[z], dz_x);
        g.pHx[id] = px;
        g.pHy[id] = py;
        const Pair<T> hx = update(-g.dt, dy - (dz_y + px), g.Hx[id]);
        const Pair<T> hy = update(-g.dt, (dz_x - dx) + py, g.Hy[id]);
        g.Hx[id] = hx;
        g.Hy[id] = hy;
        if (high_y) g.lowHy[fy + 1] = seam<false>(hx, g.phy);
        if (high_x) g.lowHx[fx + 1] = seam<false>(hy, g.phx);
    }
    const Pair<T> dx = (high_x ? g.highEx[fx + 1] : g.Ey[id + 1]) - g.Ey[id];
    const Pair<T> dy = (high_y ? g.highEy[fy + 1] : g.Ex[id + g.pitch]) - g.Ex[id];
    const Pair<T> hz = update(-g.dt, dx - dy, g.Hz[id]);
    g.Hz[id] = hz;
    if (high_x) g.lowHx[fx] = seam<false>(hz, g.phx);
    if (high_y) g.lowHy[fy] = seam<false>(hz, g.phy);
}

template <class T> OBLIQUE_HD void publish_tangential_E(const PairGrid<T>& g, int x, int y, int z,
                                                       Pair<T> ex, Pair<T> ey) {
    if (x == 0) g.highEx[x_face(g, y, z) + 1] = seam<true>(ey, g.phx);
    if (y == 0) g.highEy[y_face(g, x, z) + 1] = seam<true>(ex, g.phy);
}

template <class T> OBLIQUE_HD void pair_E(const PairGrid<T>& g, int x, int y, int z, int zs) {
    const size_t id = ID(g, x, y, z);
    const size_t fx = x_face(g, y, z), fy = y_face(g, x, z);
    if (z > 0 && z < g.Nz) {
        const Pair<T> hz = g.Hz[id];
        const Pair<T> dy = hz - (y == 0 ? g.lowHy[fy] : g.Hz[id - g.pitch]);
        const Pair<T> dx = hz - (x == 0 ? g.lowHx[fx] : g.Hz[id - 1]);
        const Pair<T> dz_y = g.Hy[id] - g.Hy[id - g.plane];
        const Pair<T> dz_x = g.Hx[id] - g.Hx[id - g.plane];
        const Pair<T> px = cpml_history(g.bE[z], g.pEx[id], g.cE[z], dz_y);
        const Pair<T> py = cpml_history(g.bE[z], g.pEy[id], g.cE[z], dz_x);
        g.pEx[id] = px;
        g.pEy[id] = py;
        const Pair<T> ex = update(g.cbx[id], dy - (dz_y + px), g.Ex[id]);
        const Pair<T> ey = update(g.cby[id], (dz_x - dx) + py, g.Ey[id]);
        g.Ex[id] = ex;
        g.Ey[id] = ey;
        // The sheet publishes corrected Ex/Ey on its plane. The PEC planes
        // keep their initial zero fields and tangential ghosts.
        if (z != zs) publish_tangential_E(g, x, y, z, ex, ey);
    }
    if (z < g.Nz) {
        const Pair<T> dx = g.Hy[id] - (x == 0 ? g.lowHx[fx + 1] : g.Hy[id - 1]);
        const Pair<T> dy = g.Hx[id] - (y == 0 ? g.lowHy[fy + 1] : g.Hx[id - g.pitch]);
        const Pair<T> ez = update(g.cbz[id], dx - dy, g.Ez[id]);
        g.Ez[id] = ez;
        if (x == 0) g.highEx[fx] = seam<true>(ez, g.phx);
        if (y == 0) g.highEy[fy] = seam<true>(ez, g.phy);
    }
}

template <class T> OBLIQUE_HD void cell_src(const PairGrid<T>& g, int x, int y, int z, T amp,
                                          const Pair<T>* wx, const Pair<T>* wy) {
    const size_t id = ID(g, x, y, z), p = static_cast<size_t>(y) * g.Nx + x;
    const Pair<T> ex = update(amp, wx[p], g.Ex[id]);
    const Pair<T> ey = update(amp, wy[p], g.Ey[id]);
    g.Ex[id] = ex;
    g.Ey[id] = ey;
    publish_tangential_E(g, x, y, z, ex, ey);
}

}  // namespace fdtd_scene_bloch

#undef OBLIQUE_HD
