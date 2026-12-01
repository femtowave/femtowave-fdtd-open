#pragma once
// =============================================================================
// mesh_builder.hpp -- general non-uniform mesh lines per axis (NU-G, docs/mesh.md). Host only; no kernel sees it.
//
// One axis at a time: the extent [start, end], a coarse spacing, a largest neighbour ratio r (1 < r <= 1.3), a list
// of refinement regions (lo, hi, h) and a list of ranges that must stay exactly coarse (CPML, TF/SF planes, flux
// planes). The builder returns the primal spacings of the cells in order -- the dH[1 .. n] of src/grid_axis.hpp --
// and their positions.
//
// Layout rule (the one the two existing graded layouts already follow, so they come out bit for bit):
//     coarse gap | ramp down | fine block | ramp up | coarse gap | ramp down | fine block | ... | coarse gap
//   * fine block of region (lo, hi, h): nf = ceil((hi - lo) / h - 1e-9) cells of exactly h starting at lo; with
//     `snap`, the same nf cells of (hi - lo) / nf (never coarser than h), so both faces are mesh lines;
//   * ramps: s_j = h r^j, j = 1, 2, ... while s_j < coarse (1 - 1e-9) -- the formula of grading_ramp();
//   * coarse gaps: c = round(G / coarse) cells of exactly `coarse` when |G - c coarse| <= 1e-12 max(G, coarse);
//     otherwise c = ceil(G / coarse) cells, of which the j next to the refined side (the ramp of the next region; at
//     the end of the axis, the ramp of the last one) are shrunk to coarse + (G - c coarse) / j, j the smallest count
//     that keeps the ratio to the coarse cells <= r. The cells away from the refined side, where the CPML and the
//     source and flux planes sit, stay exactly coarse. A gap too short for that is refused;
//   * regions whose fine blocks and ramps would collide are merged first (the finer h wins); a snapped region is
//     never merged (its faces would no longer be mesh lines): a collision with one is refused. A region with
//     h == coarse is no refinement and is ignored;
//   * a region that overlaps a keep-coarse range is refused before anything is built.
// round() is floor(x + 0.5) here and in the Python twin (tools/mesh_builder.py): Python's round() rounds half to
// even. The twin must give the same spacings bit for bit (.github/ci/mesh_checks.sh compares them).
//
// Refusals carry a short code the twin reproduces: ratio, extent, spacing, region, keep, gap.
//
// FDTD_MESH_BUG (compile time, test hooks of the CI reverse tests, never set in a build): 1 = dual spacing taken as
// the primal one; 2 = merging of colliding regions disabled.
// =============================================================================

#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fdtd {
namespace mesh {

struct Region { double lo = 0, hi = 0, h = 0; bool snap = false; std::string name; };
struct KeepCoarse { double lo = 0, hi = 0; std::string what; };
struct AxisSpec {
    double start = 0, end = 0, coarse = 0, ratio = 1.2;
    std::vector<Region> regions;
    std::vector<KeepCoarse> keep;
};
struct AxisMesh {
    std::vector<double> dH;      // primal spacing of cell k (k = 0 .. n-1), in order from `start`
    std::vector<double> dE;      // dual spacing at the inner lines 1 .. n-1 (index k: between cells k-1 and k), dE[0] unused
    std::vector<double> x;       // line positions, x[0] = start, x[n] = start + sum dH
    std::vector<Region> merged;  // the regions after merging, in order
    double min_h = 0, max_ratio = 1;
};

struct MeshError : std::runtime_error {
    std::string code;
    MeshError(const std::string& c, const std::string& m) : std::runtime_error(m), code(c) {}
};

inline double round_half_up(double v) { return std::floor(v + 0.5); }

// The geometric ramp of grading_ramp() (src/grid_axis.hpp), with the limit of this builder (r <= 1.3).
inline std::vector<double> ramp(double h, double coarse, double r) {
    std::vector<double> s;
    for (int j = 1; ; ++j) {
        const double v = h * std::pow(r, double(j));
        if (!(v < coarse * (1.0 - 1e-9))) break;
        s.push_back(v);
        if (j > 100000) throw MeshError("ratio", "mesh: ramp too long");
    }
    return s;
}
inline double ramp_length(const std::vector<double>& s) { double t = 0; for (double v : s) t += v; return t; }

// Fine block of a region: number of cells, spacing, and its end.
inline void block(const Region& g, int& nf, double& hb, double& b1) {
    nf = (int)std::ceil((g.hi - g.lo) / g.h - 1e-9);
    if (nf < 1) nf = 1;
    if (g.snap) {
        hb = (g.hi - g.lo) / nf;
        b1 = g.hi;
    } else {
        hb = g.h;
        b1 = g.lo + nf * g.h;
    }
}

inline AxisMesh build_axis(const AxisSpec& s) {
    const double r = s.ratio, C = s.coarse;
    if (!(r > 1.0) || r > 1.3 * (1.0 + 1e-12)) throw MeshError("ratio", "mesh: the ratio must be in (1, 1.3]");
    if (!(C > 0.0) || !std::isfinite(C)) throw MeshError("spacing", "mesh: the coarse spacing must be positive");
    if (!(s.end > s.start)) throw MeshError("extent", "mesh: the axis extent is empty");
    // regions: validate, drop the no-op ones, sort
    std::vector<Region> rg;
    for (const Region& g : s.regions) {
        if (!(g.hi > g.lo) || g.lo < s.start || g.hi > s.end)
            throw MeshError("region", "mesh: region " + g.name + " is empty or outside the axis");
        if (!(g.h > 0.0) || g.h > C * (1.0 + 1e-12))
            throw MeshError("region", "mesh: region " + g.name + " needs 0 < h <= the coarse spacing");
        for (const KeepCoarse& kc : s.keep)
            if (g.lo < kc.hi && g.hi > kc.lo)
                throw MeshError("keep", "mesh: region " + g.name + " overlaps the " + kc.what + ", which must stay coarse");
        if (g.h < C * (1.0 - 1e-12)) rg.push_back(g);
    }
    std::stable_sort(rg.begin(), rg.end(), [](const Region& a, const Region& b) { return a.lo < b.lo || (a.lo == b.lo && a.hi < b.hi); });
    // merge regions whose blocks and ramps collide (the finer h wins; a collision with a snapped region is refused)
    std::vector<Region> m;
    for (const Region& g : rg) {
#if !defined(FDTD_MESH_BUG) || FDTD_MESH_BUG != 2
        if (!m.empty()) {
            Region& a = m.back();
            int nf; double hb, b1; block(a, nf, hb, b1);
            const double Ra = ramp_length(ramp(a.h, C, r)), Rb = ramp_length(ramp(g.h, C, r));
            if (g.lo - Rb < b1 + Ra) {
                if (a.snap || g.snap)
                    throw MeshError("region", "mesh: snapped region " + (a.snap ? a.name : g.name) + " collides with region " +
                                              (a.snap ? g.name : a.name) + "; write them as one region");
                a.hi = std::max(a.hi, g.hi); a.h = std::min(a.h, g.h); a.name = a.name + "+" + g.name;
                continue;
            }
        }
#endif
        m.push_back(g);
    }
    // assemble: gap, ramp down, block, ramp up, ..., gap
    AxisMesh out; out.merged = m;
    std::vector<double>& dH = out.dH;
    double pos = s.start, prev_edge = C;   // spacing just before the next gap (the virtual cell outside the axis)
    // a coarse gap of length G between prev_edge and right_edge; the shrunk cells (if any) go on the right side, or on
    // the left side at the end of the axis (shrink_left), i.e. always next to a ramp
    auto gap = [&](double G, double right_edge, bool shrink_left, const std::string& where) {
        if (G < -1e-12 * std::max(std::fabs(G), C)) throw MeshError("gap", "mesh: no room " + where);
        int c = (int)round_half_up(G / C);
        if (c == 0 && G <= 1e-12 * C) return;
        std::vector<double> cells;
        if (c > 0 && std::fabs(G - c * C) <= 1e-12 * std::max(G, C)) {
            cells.assign(size_t(c), C);
        } else {
            c = (int)std::ceil(G / C);
            const double rem = G - c * C;                              // in (-C, 0]
            int j = (int)std::ceil(-rem * r / (C * (r - 1.0)) - 1e-9);   // smallest j with C / (C + rem / j) <= r
            if (j < 1) j = 1;
            if (j > c) j = c;
            const double sh = C + rem / j;
            cells.assign(size_t(c), C);
            for (int k = 0; k < j; ++k) cells[shrink_left ? size_t(k) : size_t(c - 1 - k)] = sh;
        }
        std::vector<double> seq; seq.push_back(prev_edge); seq.insert(seq.end(), cells.begin(), cells.end()); seq.push_back(right_edge);
        for (size_t k = 1; k < seq.size(); ++k)
            if (std::max(seq[k] / seq[k - 1], seq[k - 1] / seq[k]) > r * (1 + 1e-9))
                throw MeshError("gap", "mesh: the gap " + where + " (" + std::to_string(G) + ") cannot be filled with coarse cells "
                                       "within the ratio limit");
        dH.insert(dH.end(), cells.begin(), cells.end());
        prev_edge = cells.back();
    };
    for (size_t i = 0; i < m.size(); ++i) {
        const Region& g = m[i];
        int nf; double hb, b1; block(g, nf, hb, b1);
        const std::vector<double> sr = ramp(hb, C, r);
        const double R = ramp_length(sr);
        const double edge = sr.empty() ? hb : sr.back();
        gap((g.lo - R) - pos, edge, false, "before region " + g.name);
        pos = g.lo - R;
        for (size_t j = sr.size(); j-- > 0;) dH.push_back(sr[j]);
        for (int k = 0; k < nf; ++k) dH.push_back(hb);
        for (size_t j = 0; j < sr.size(); ++j) dH.push_back(sr[j]);
        pos = b1 + R;
        prev_edge = edge;
    }
    gap(s.end - pos, C, true, "at the end of the axis");
    if (dH.empty()) throw MeshError("extent", "mesh: no cells");
    // positions, dual spacings, invariants
    const size_t n = dH.size();
    out.x.resize(n + 1); out.x[0] = s.start;
    for (size_t k = 0; k < n; ++k) out.x[k + 1] = out.x[k] + dH[k];
    out.dE.assign(n, 0.0);
#if defined(FDTD_MESH_BUG) && FDTD_MESH_BUG == 1
    for (size_t k = 1; k < n; ++k) out.dE[k] = dH[k];
#else
    for (size_t k = 1; k < n; ++k) out.dE[k] = 0.5 * (dH[k - 1] + dH[k]);
#endif
    out.min_h = *std::min_element(dH.begin(), dH.end());
    double mr = std::max(C / dH[0], dH[0] / C);
    for (size_t k = 1; k < n; ++k) mr = std::max(mr, std::max(dH[k] / dH[k - 1], dH[k - 1] / dH[k]));
    mr = std::max(mr, std::max(C / dH[n - 1], dH[n - 1] / C));
    out.max_ratio = mr;
    const double tol = 1e-9 * C;   // positions are sums of spacings: a cell that only touches the range is not in it
    for (const KeepCoarse& kc : s.keep)
        for (size_t k = 0; k < n; ++k)
            if (out.x[k] < kc.hi - tol && out.x[k + 1] > kc.lo + tol && dH[k] != C)
                throw MeshError("keep", "mesh: the " + kc.what + " must lie on coarse cells (cell " + std::to_string(k) +
                                        " has " + std::to_string(dH[k]) + ")");
    return out;
}

// One-line layout summary: cells, smallest cell, and the uniform grid of that smallest cell over the same extent.
inline std::string describe(const AxisSpec& s, const AxisMesh& a) {
    std::ostringstream o;
    const double L = a.x.back() - a.x.front();
    o << a.dH.size() << " cells over " << L << ", smallest " << a.min_h << ", largest ratio " << a.max_ratio
      << ", " << a.merged.size() << " refined block(s); a uniform grid of the smallest cell needs "
      << (long long)std::ceil(L / a.min_h - 1e-9) << " cells";
    (void)s;
    return o.str();
}

// ---- the two existing layouts as front ends (NU-G2: their spacings must equal the old builders' bit for bit) ----
// Open space (graded_open.hpp, open_graded_primal): n cells, fine block of 2q cells centred, ramps, C coarse each end.
inline AxisSpec open_layout(int n, double fine, double coarse, double ratio, int q) {
    const std::vector<double> sr = ramp(fine, coarse, ratio);
    const int C = n / 2 - q - (int)sr.size();
    const double R = ramp_length(sr);
    AxisSpec s; s.start = 0; s.coarse = coarse; s.ratio = ratio;
    Region g; g.lo = C * coarse + R; g.hi = g.lo + 2 * q * fine; g.h = fine; g.name = "sphere block";
    s.regions.push_back(g);
    s.end = g.hi + R + C * coarse;
    return s;
}
// One refined block (grid_axis.hpp, graded_block_primal): intervals 1 .. a-1 coarse, ramp, F+1 fine, ramp, coarse to n.
inline AxisSpec block_layout(int n, int a, int F, double fine, double coarse, double ratio) {
    const std::vector<double> sr = ramp(fine, coarse, ratio);
    const int m = (int)sr.size();
    const double R = ramp_length(sr);
    AxisSpec s; s.start = 0; s.coarse = coarse; s.ratio = ratio;
    Region g; g.lo = (a - 1) * coarse + R; g.hi = g.lo + (F + 1) * fine; g.h = fine; g.name = "layer block";
    s.regions.push_back(g);
    s.end = g.hi + R + (n - (a - 1) - 2 * m - (F + 1)) * coarse;
    return s;
}

}  // namespace mesh
}  // namespace fdtd
