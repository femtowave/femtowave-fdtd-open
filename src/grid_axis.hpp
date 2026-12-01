// =============================================================================
// grid_axis.hpp -- per-axis spacing of the Yee lattice (non-uniform grid, steps NU1 and NU2).
//
// Host only. Nothing here is visible to a kernel: the kernels already read one 1-D array of inverse spacings per
// axis and per field family (den_h*, den_e*), so a non-uniform axis only changes what the host writes into them.
//
// Index convention (the PBC z layout, src/scene_pbc.cu):
//   E nodes (Ex, Ey)      k = 1 .. n+1   position zE[k]; uniform: (k - 0.5) d
//   H nodes (Hx, Hy, Ez)  k = 0 .. n     position zH[k]; uniform:  k d
//   dH[k] = zE[k+1] - zE[k]   primal spacing, between E nodes k and k+1: the H update divides the difference
//                             E[k+1] - E[k] by it (den_h*[k] = 1 / (kappa dH[k]))
//   dE[k] = zH[k] - zH[k-1]   dual spacing, between H nodes k-1 and k: the E update divides H[k] - H[k-1] by it
//                             (den_e*[k] = 1 / (kappa dE[k]))
// On a graded axis the E nodes are primary: H nodes sit half-way between neighbouring E nodes, so
// dE[k] = (dH[k-1] + dH[k]) / 2. dH[0] and dH[n+1] are the (virtual) spacings just outside the axis; they are
// always the uniform spacing `coarse`.
//
// FDTD_GRID_AXIS_BUG_DUAL (compile time) is a test hook of tests/unit/grid_axis_test.cc (the dual spacing is set to
// the primal one); it is never defined in a build.
//
// A uniform axis stores EXACTLY the old scalar in every entry (same type, no arithmetic), and positions are not
// used from it: callers keep their original formulas when !graded, so the uniform path is bit-identical.
// =============================================================================
#pragma once

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace fdtd {

struct GridAxis {
    int n = 0;                 // cells (E nodes 1..n+1, H nodes 0..n)
    double coarse = 0.0;       // the scalar spacing of a uniform axis; on a graded axis, the spacing of its uniform parts
    bool graded = false;
    std::vector<double> dH;    // [0 .. n+1]
    std::vector<double> dE;    // [0 .. n+1]; dE[0] = coarse (unused by the solver)
    std::vector<double> zE;    // [0 .. n+1]
    std::vector<double> zH;    // [0 .. n+1]

    double min_spacing() const {   // smallest primal or dual spacing on the axis (dual >= primal minimum anyway)
        if (!graded) return coarse;
        double m = coarse;
        for (int k = 0; k <= n + 1; ++k) m = std::min(m, std::min(dH[k], dE[k]));
        return m;
    }
    double length() const {        // zE[n+1] - zE[1] = sum dH[1..n]
        if (!graded) return double(n) * coarse;
        double s = 0.0;
        for (int k = 1; k <= n; ++k) s += dH[k];
        return s;
    }
    // Largest ratio of neighbouring primal spacings (1 on a uniform axis).
    double max_ratio() const {
        double r = 1.0;
        if (!graded) return r;
        for (int k = 1; k <= n + 1; ++k) r = std::max(r, std::max(dH[k] / dH[k - 1], dH[k - 1] / dH[k]));
        return r;
    }
};

// Uniform axis: every spacing is the scalar d itself.
inline GridAxis make_uniform_axis(int n, double d) {
    GridAxis a;
    a.n = n; a.coarse = d; a.graded = false;
    a.dH.assign(n + 2, d); a.dE.assign(n + 2, d);
    a.zE.resize(n + 2); a.zH.resize(n + 2);
    for (int k = 0; k <= n + 1; ++k) { a.zE[k] = (double(k) - 0.5) * d; a.zH[k] = double(k) * d; }
    return a;
}

// Graded axis from the primal spacings dH[0 .. n+1] (dH[0] and dH[n+1] must be `coarse`).
inline GridAxis make_axis_from_primal(const std::vector<double> &dH, double coarse) {
    if (dH.size() < 3) throw std::runtime_error("grid axis: fewer than one cell");
    const int n = int(dH.size()) - 2;
    for (int k = 0; k <= n + 1; ++k)
        if (!(dH[k] > 0.0) || !std::isfinite(dH[k])) throw std::runtime_error("grid axis: a spacing is not positive and finite");
    if (dH[0] != coarse || dH[n + 1] != coarse) throw std::runtime_error("grid axis: the spacing outside the axis must be the coarse one");
    GridAxis a;
    a.n = n; a.coarse = coarse; a.graded = true; a.dH = dH;
    a.dE.assign(n + 2, coarse);
#ifndef FDTD_GRID_AXIS_BUG_DUAL
    for (int k = 1; k <= n + 1; ++k) a.dE[k] = 0.5 * (dH[k - 1] + dH[k]);
#else
    for (int k = 1; k <= n + 1; ++k) a.dE[k] = dH[k];   // test hook of the unit test's reverse build; never set in a build
#endif
    a.zE.assign(n + 2, 0.0); a.zH.assign(n + 2, 0.0);
    a.zE[1] = 0.5 * coarse;                              // as on the uniform axis: E node 1 at half a cell
    a.zE[0] = a.zE[1] - dH[0];
    for (int k = 1; k <= n; ++k) a.zE[k + 1] = a.zE[k] + dH[k];
    for (int k = 0; k <= n; ++k) a.zH[k] = 0.5 * (a.zE[k] + a.zE[k + 1]);
    a.zH[n + 1] = a.zE[n + 1] + 0.5 * dH[n + 1];
    return a;
}

// Largest neighbour ratio accepted for a graded axis. Above ~1.2 the local truncation error of the dual
// (averaged) spacing grows quickly; the limit is a design rule, enforced, not a tunable.
constexpr double kMaxGradingRatio = 1.2;

// Geometric ramp from `fine` up to (not including) `coarse`: s_j = fine * ratio^j, j = 1, 2, ..., while
// s_j < coarse (with a 1e-9 relative allowance, so a ratio that divides coarse/fine exactly in exponent, e.g.
// 2^(1/4) with coarse/fine = 8, ends exactly one step below coarse). Ascending order.
// Every neighbour ratio in fine, s_1, ..., s_m, coarse is <= ratio (to 1e-9 relative).
inline std::vector<double> grading_ramp(double fine, double coarse, double ratio) {
    if (!(fine > 0.0) || !(coarse > 0.0)) throw std::runtime_error("z grading: spacings must be positive");
    if (!(fine < coarse)) throw std::runtime_error("z grading: the fine spacing must be smaller than the coarse one (--dz-nm)");
    if (!(ratio > 1.0)) throw std::runtime_error("z grading: the grading ratio must be > 1");
    if (ratio > kMaxGradingRatio * (1.0 + 1e-12))
        throw std::runtime_error("z grading: grading ratio " + std::to_string(ratio) + " exceeds the limit 1.2");
    std::vector<double> s;
    for (int j = 1; ; ++j) {
        const double v = fine * std::pow(ratio, double(j));
        if (!(v < coarse * (1.0 - 1e-9))) break;
        s.push_back(v);
        if (j > 100000) throw std::runtime_error("z grading: ramp too long");
    }
    return s;
}

// Primal spacings dH[0 .. n+1] of an axis that is coarse except for one refined block: from interval `a` on,
// the ramp descending (ramp[m-1] .. ramp[0]), then F + 1 intervals of `fine` (so the F E nodes a+m+1 .. a+m+F
// have fine intervals on both sides: primal and dual spacing exactly `fine`), then the ramp ascending, then
// coarse again. Throws if the block does not fit in intervals 1..n.
inline std::vector<double> graded_block_primal(int n, int a, int F, double fine, double coarse, const std::vector<double> &ramp) {
    const int m = int(ramp.size());
    if (a < 1 || F < 0 || a + 2 * m + F >= n + 1) throw std::runtime_error("z grading: the refined block does not fit in the axis");
    std::vector<double> dH(size_t(n) + 2, coarse);
    for (int j = 0; j < m; ++j) { dH[a + j] = ramp[m - 1 - j]; dH[a + m + F + 1 + j] = ramp[j]; }
    for (int k = a + m; k <= a + m + F; ++k) dH[k] = fine;
    return dH;
}

// A named index range [lo, hi] of primal intervals that must keep the coarse spacing exactly.
struct AxisGuard { const char *what; int lo, hi; };

// Returns "" if every guarded interval (and the dual spacing of every E node whose two intervals are guarded)
// is exactly `coarse`; otherwise the first violation, named after its guard. Guards are checked in order.
inline std::string check_axis_guards(const GridAxis &a, const std::vector<AxisGuard> &guards) {
    if (!a.graded) return "";
    for (const auto &g : guards) {
        const int lo = std::max(0, g.lo), hi = std::min(a.n + 1, g.hi);
        for (int k = lo; k <= hi; ++k)
            if (a.dH[k] != a.coarse)
                return std::string("z grading overlaps the ") + g.what + " (primal interval " + std::to_string(k) +
                       " has " + std::to_string(a.dH[k] * 1e9) + " nm, the coarse spacing is " +
                       std::to_string(a.coarse * 1e9) + " nm)";
    }
    return "";
}

}  // namespace fdtd
