// =============================================================================
// graded_open.hpp -- graded (rectilinear, non-uniform) x, y and z axes of the open-space scene (step NU3).
//
// Host only; nothing here is visible to a kernel. The open-space kernels already divide every derivative by one
// entry of a per-index array (den_h? for the H update, den_e? for the E update; src/scene_openspace.cu), so a graded
// axis only changes what the host writes into those arrays, into the 1-D incident line, into the material maps and
// into the weights / positions of the flux-box integrals.
//
// Axis convention (src/grid_axis.hpp, the same on x, y and z): the INTEGER Yee nodes of an axis (index n = 1 .. N+1)
// are the "E nodes" of GridAxis (position pE[n]); the HALF nodes (n = 0 .. N, between integer nodes n and n+1) are its
// "H nodes" (position pH[n]). Per axis, the components on integer nodes are
//     x: Ey, Ez, Hx        y: Ex, Ez, Hy        z: Ex, Ey, Hz
// and the others sit on half nodes. dH[n] = pE[n+1] - pE[n] (primal, the width of the half-node cell n: den_h?[n]
// = 1 / (kappa dH[n])), dE[n] = pH[n] - pH[n-1] (dual, the width of the integer-node cell n: den_e?[n] = 1 / (kappa
// dE[n])); on a graded axis dE[n] = (dH[n-1] + dH[n]) / 2.
//
// Open-space layout of one axis (N even, centre E node c = N/2 + 1, the scatterer centre of the uniform scene):
//     primal intervals 1..C coarse | m ramp cells (coarse -> fine) | 2q fine | m ramp cells (fine -> coarse) | C coarse
//     N = 2 (C + m + q),  q = ceil(radius / fine) + pad
// so the fine block covers the sphere and `pad` fine cells beyond it on every side, the ramps are geometric
// (fine * r^j, j = 1..m, every neighbour ratio <= r <= 1.2), and the CPML, the TF/SF box, the QSCA2 box, the flux box
// and the whole region outside the flux box stay on the coarse spacing (the scene refuses the layout otherwise, see
// open_guards()). That is the LEGACY layout (FDTD_NU_OUTER=1); the default inner layout
// (open_inner_planes below) moves the TF/SF box and the flux box into the fine block and keeps only the CPML and the
// QSCA2 box on the coarse spacing. The axis is mirror-symmetric about c by construction, and positions are computed outward from the
// centre so that mirror nodes have exactly opposite coordinates (pE[c + j] == -pE[c - j], pH[c - 1 + j] ==
// -pH[c - j] bit for bit).
//
// A uniform axis is not touched by anything here: the scene keeps its original expressions (the positions
// (i - ic + 0.5) * dx of the material fill, the areas dx * dy of the flux box, ...) and the per-index widths of a
// uniform axis are the scalar spacing itself (make_uniform_axis), so the uniform path is bit-identical.
// =============================================================================
#pragma once

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

#include "grid_axis.hpp"
#include "geometry.hpp"

namespace fdtd {

struct OpenGrading {
    int n = 0;          // cells on the axis (gridN)
    int c = 0;          // centre E node (n / 2 + 1)
    int q = 0;          // fine intervals on each side of the centre
    int m = 0;          // ramp cells on each side
    int C = 0;          // coarse intervals on each end
    double fine = 0.0, coarse = 0.0, ratio = 0.0;
    int pad = 0;
    double radius = 0.0;   // the sphere radius the fine block was sized for (m)
};

// Fine intervals on each side of the centre: the sphere radius in fine cells (rounded up) plus the pad.
inline int open_fine_halfwidth(double radius, double fine, int pad) {
    if (!(radius > 0.0) || !(fine > 0.0)) throw std::runtime_error("grading: the radius and the fine spacing must be positive");
    if (pad < 0) throw std::runtime_error("grading: FDTD_NU_PAD must be >= 0");
    return (int)std::ceil(radius / fine - 1e-9) + pad;
}

// The primal spacings dH[0 .. n+1] of the open-space layout above (throws with a message if it does not fit).
inline std::vector<double> open_graded_primal(int n, double radius, double fine, double coarse, double ratio, int pad,
                                              OpenGrading* info) {
    if (!(fine > 0.0) || !(coarse > 0.0)) throw std::runtime_error("grading: spacings must be positive");
    if (!(fine < coarse)) throw std::runtime_error("grading: the fine spacing (FDTD_NU_FINE_NM) must be smaller than the coarse one (dx_nm)");
    if (!(ratio > 1.0)) throw std::runtime_error("grading: the grading ratio (FDTD_NU_RATIO) must be > 1");
    if (ratio > kMaxGradingRatio * (1.0 + 1e-12))
        throw std::runtime_error("grading: grading ratio " + std::to_string(ratio) + " exceeds the limit 1.2");
    if (n % 2 != 0) throw std::runtime_error("grading: the graded open-space grid needs an even gridN (the fine block is centred on an E node)");
    const std::vector<double> s = grading_ramp(fine, coarse, ratio);
    const int m = (int)s.size();
    const int q = open_fine_halfwidth(radius, fine, pad);
    const int C = n / 2 - q - m;
    if (C < 1)
        throw std::runtime_error("grading: gridN " + std::to_string(n) + " is too small for the refined block (" +
                                 std::to_string(2 * q) + " fine + " + std::to_string(2 * m) + " ramp cells)");
    if (info) {
        info->n = n; info->c = n / 2 + 1; info->q = q; info->m = m; info->C = C;
        info->fine = fine; info->coarse = coarse; info->ratio = ratio; info->pad = pad; info->radius = radius;
    }
    // intervals C+1 .. C+m ramp down, C+m+1 .. C+m+2q fine (F + 1 = 2q intervals), C+m+2q+1 .. C+2m+2q ramp up
    return graded_block_primal(n, C + 1, 2 * q - 1, fine, coarse, s);
}

// Positions relative to the centre E node c, built outward from the centre (exact mirror symmetry). Throws if the
// primal spacings are not mirror-symmetric about c (dH[c - 1 - j] == dH[c + j]).
inline void centred_positions(const GridAxis& a, int c, std::vector<double>& pE, std::vector<double>& pH) {
    const int n = a.n;
    if (c < 1 || c > n + 1 || 2 * c != n + 2) throw std::runtime_error("grading: the centre is not the middle E node");
    for (int j = 0; j <= c - 1; ++j)
        if (a.dH[c - 1 - j] != a.dH[c + j]) throw std::runtime_error("grading: the axis is not mirror-symmetric about its centre");
    pE.assign(n + 2, 0.0); pH.assign(n + 2, 0.0);
    pE[c] = 0.0;
    for (int j = 1; c + j <= n + 1; ++j) { pE[c + j] = pE[c + j - 1] + a.dH[c + j - 1]; pE[c - j] = -pE[c + j]; }
    // c - j reaches 1 when c + j = n + 1; pE[0] is the node outside the axis
    pE[0] = pE[1] - a.dH[0];
    for (int k = 0; k <= n; ++k) pH[k] = 0.5 * (pE[k] + pE[k + 1]);
    pH[n + 1] = pE[n + 1] + 0.5 * a.dH[n + 1];
}

// A named index range [lo, hi] of primal intervals that must keep the coarse spacing exactly (open-space wording;
// the logic is check_axis_guards of grid_axis.hpp).
inline std::string check_open_guards(const GridAxis& a, const char* axis, const std::vector<AxisGuard>& guards) {
    if (!a.graded) return "";
    for (const auto& g : guards) {
        const int lo = std::max(0, g.lo), hi = std::min(a.n + 1, g.hi);
        for (int k = lo; k <= hi; ++k)
            if (a.dH[k] != a.coarse)
                return std::string("grading overlaps the ") + g.what + " on " + axis + " (primal interval " +
                       std::to_string(k) + " has " + std::to_string(a.dH[k] * 1e9) + " nm, the coarse spacing is " +
                       std::to_string(a.coarse * 1e9) + " nm)";
    }
    return "";
}

// Guards of one open-space axis with n cells: P CPML cells per end, TF/SF planes at E nodes tfsf and n+2-tfsf,
// flux box at E nodes ntff and n+2-ntff, the QSCA2 outer box (n2 > 0) at n2 and n+2-n2. Each plane needs its two
// neighbouring intervals (the H average of the monitors and the TF/SF corrections use the coarse scalar spacing);
// the whole region outside the flux box (1-D line, source, CPML) must be coarse as well. Interval k joins E nodes k
// and k+1; its mirror image about the centre is interval n + 1 - k.
inline std::vector<AxisGuard> open_guards(int n, int P, int tfsf, int ntff, int n2) {
    std::vector<AxisGuard> g = {
        {"CPML (low end)", 0, P}, {"CPML (high end)", n + 1 - P, n + 1},
        {"TF/SF box (low face)", tfsf - 2, tfsf + 1}, {"TF/SF box (high face)", n - tfsf, n + 3 - tfsf},
    };
    if (n2 > 0) {
        g.push_back({"QSCA2 outer box (low face)", n2 - 2, n2 + 1});
        g.push_back({"QSCA2 outer box (high face)", n - n2, n + 3 - n2});
    }
    g.push_back({"NTFF flux box (low face)", ntff - 2, ntff + 1});
    g.push_back({"NTFF flux box (high face)", n - ntff, n + 3 - ntff});
    g.push_back({"region outside the flux box (low end)", 0, ntff + 1});
    g.push_back({"region outside the flux box (high end)", n - ntff, n + 1});
    return g;
}

// Inner layout (step NU3b, the default; FDTD_NU_OUTER=1 = the legacy layout below). The TF/SF box and the NTFF flux
// box move INSIDE the fine block, so the incident plane wave never crosses a ramp: the incident field is the plane wave
// of the uniform fine lattice, the incident line is a uniform fine line, and only the scattered field (scattered-field
// region) meets the ramps.
// On an axis of n cells with the fine block on primal intervals C+m+1 .. C+m+2q:
//     TF/SF plane at E node tfsf = C + m + 3 (its intervals tfsf-2 .. tfsf+1 are fine), and n+2-tfsf;
//     flux box at E node ntff = tfsf + 3 (the offset of the uniform scene, ntff - tfsf = 3), and n+2-ntff.
// The flux-box plane must stay at least 2 fine cells outside the sphere: q - 5 >= ceil(radius / fine) + 2, i.e.
// pad >= 7 (the default pad of the inner layout is 8). Throws with a message otherwise.
// Why (jobs 444, 446-449): in the legacy layout the incident wave crossed the ramps; the ramps' reflection returned to the
// hard source of the 1-D line and was re-reflected, the forward amplitude in the fine block differed from the source's,
// and the far ramp reflected the transmitted wave back onto the object: about 2e-3 on Qext for 4 nm / 1 nm at 300 nm.
inline void open_inner_planes(const OpenGrading& g, double radius, int& tfsf, int& ntff) {
    tfsf = g.C + g.m + 3;
    ntff = tfsf + 3;
    const int rc = (int)std::ceil(radius / g.fine - 1e-9);
    const int gap = (g.c - ntff) - rc;   // fine cells between the sphere's radius and the flux-box plane
    if (gap < 2)
        throw std::runtime_error("grading (inner layout): the flux box would be " + std::to_string(gap) +
                                 " fine cells outside the sphere (at least 2); FDTD_NU_PAD must be >= 7 (it is " +
                                 std::to_string(g.pad) + "; FDTD_NU_OUTER=1 selects the legacy layout)");
}

// Guards of the inner layout: the CPML and the QSCA2 outer box on the coarse spacing (as before); the TF/SF planes
// and the flux-box planes on the FINE spacing (each plane with its two neighbouring intervals).
inline std::vector<AxisGuard> open_guards_inner_coarse(int n, int P, int n2) {
    std::vector<AxisGuard> g = {{"CPML (low end)", 0, P}, {"CPML (high end)", n + 1 - P, n + 1}};
    if (n2 > 0) {
        g.push_back({"QSCA2 outer box (low face)", n2 - 2, n2 + 1});
        g.push_back({"QSCA2 outer box (high face)", n - n2, n + 3 - n2});
    }
    return g;
}
inline std::vector<AxisGuard> open_guards_inner_fine(int n, int tfsf, int ntff) {
    return {{"TF/SF box (low face)", tfsf - 2, tfsf + 1}, {"TF/SF box (high face)", n - tfsf, n + 3 - tfsf},
            {"NTFF flux box (low face)", ntff - 2, ntff + 1}, {"NTFF flux box (high face)", n - ntff, n + 3 - ntff}};
}
inline std::string check_open_guards_fine(const GridAxis& a, const char* axis, const std::vector<AxisGuard>& guards, double fine) {
    if (!a.graded) return "";
    for (const auto& g : guards) {
        const int lo = std::max(0, g.lo), hi = std::min(a.n + 1, g.hi);
        for (int k = lo; k <= hi; ++k)
            if (a.dH[k] != fine)
                return std::string("inner layout: the ") + g.what + " on " + axis + " is not on the fine spacing (primal interval " +
                       std::to_string(k) + " has " + std::to_string(a.dH[k] * 1e9) + " nm, the fine spacing is " +
                       std::to_string(fine * 1e9) + " nm)";
    }
    return "";
}

// Material maps of the graded grid: every E component is sampled at its own physical Yee position (positions
// relative to the scatterer centre; x/y/z tables of the integer (E) and half (H) nodes). The loops, the index ranges
// and the array layout (idx3(i, k, j, D2, D3), x slowest, y fastest) are those of fill_material_maps in
// src/scene_openspace.cu:
//     Ex at (x half i, y integer j, z integer k)   i = 1..Nx,   j = 1..Ny+1, k = 1..Nz+1, shape (Nz+1, Ny+1)
//     Ez at (x integer i, y integer j, z half k)   i = 1..Nx+1, j = 1..Ny+1, k = 1..Nz,   shape (Nz,   Ny+1)
//     Ey at (x integer i, y half j, z integer k)   i = 1..Nx+1, j = 1..Ny,   k = 1..Nz+1, shape (Nz+1, Ny)
// Geometry::material_at takes (x, z, y).
// FDTD_NU_BUG_FILL (the argument bug_uniform_formula, a reverse-test hook of the scene; never set in production):
// the uniform formula (index - centre + offset) * coarse is used on the graded indices instead of the positions.
struct AxisTables { const double* pE; const double* pH; double coarse; int c; };

inline void fill_maps_graded(const Geometry& geom, const AxisTables& X, const AxisTables& Y, const AxisTables& Z,
                             int Nx, int Nz, int Ny, unsigned char* matEx, unsigned char* matEz, unsigned char* matEy,
                             bool bug_uniform_formula = false) {
    auto at3 = [](size_t i, size_t k, size_t j, size_t D2, size_t D3) { return (i * (D2 + 1u) + k) * (D3 + 1u) + j; };
    auto E = [&](const AxisTables& A, int n) { return bug_uniform_formula ? ((double)n - (double)A.c) * A.coarse : A.pE[n]; };
    auto H = [&](const AxisTables& A, int n) { return bug_uniform_formula ? ((double)n - (double)A.c + 0.5) * A.coarse : A.pH[n]; };
    for (int j = 1; j <= Ny + 1; ++j) for (int k = 1; k <= Nz + 1; ++k) for (int i = 1; i <= Nx; ++i)
        matEx[at3(i, k, j, Nz + 1, Ny + 1)] = geom.material_at(H(X, i), E(Z, k), E(Y, j));
    for (int j = 1; j <= Ny + 1; ++j) for (int k = 1; k <= Nz; ++k) for (int i = 1; i <= Nx + 1; ++i)
        matEz[at3(i, k, j, Nz, Ny + 1)] = geom.material_at(E(X, i), H(Z, k), E(Y, j));
    for (int j = 1; j <= Ny; ++j) for (int k = 1; k <= Nz + 1; ++k) for (int i = 1; i <= Nx + 1; ++i)
        matEy[at3(i, k, j, Nz + 1, Ny)] = geom.material_at(E(X, i), E(Z, k), H(Y, j));
}

}  // namespace fdtd
