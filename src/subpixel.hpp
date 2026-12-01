// =============================================================================
// subpixel.hpp -- anisotropic subpixel smoothing of a non-dispersive dielectric sphere (open space, step SP1).
//
// Host only (the device kernel k_subpixel_correct lives in scene_openspace.cu). Opt-in with FDTD_SUBPIXEL=1.
//
// Every E sample e (component a) whose dual cell (a cube of side h centred on the sample) is cut by the sphere gets the
// inverse permittivity tensor of that cell (Kottke / Farjadpour anisotropic average):
//     K(e) = P <1/eps> + (I - P) / <eps>,   P = n n^T,  <eps> = f eps_m + (1 - f) eps_b,  <1/eps> = f / eps_m + (1 - f) / eps_b
// with f the filled fraction of the cell (ns^3 sub-samples) and n the outward normal of the sphere at the sample.
// The E update becomes  E_a(e) += (dt / eps0) sum_b K_ab curl(H)_b. The solver's own update already applies
// (dt / eps0) (1 / eps_stair) curl_a with the staircased material of the sample, so the smoothing is a correction
// applied after the E update:
//     dE_a(e) = (dt / eps0) [ (K_aa(e) - 1/eps_stair(e)) curl_a(e) + sum over the 4 neighbours n of each other component b
//                             of c(e, n) curl_b(n) ],        c(e, n) = (K_ab(e) + K_ba(n)) / 8
// i.e. the off-diagonal coupling to the 4 surrounding samples of component b with weight 1/4, SYMMETRISED pair by pair
// (the same coefficient for e <- n and n <- e: the mean of the two samples' K_ab). The symmetric form is what makes the
// scheme stable: the assembled operator is symmetric positive definite (2-D and 3-D studies of this lattice: the
// unsymmetrised coupling grows without bound, doc 105); K_ab of a cell that is not cut is 0, so pairs of uncut cells
// carry nothing.
//
// Index conventions are the scene's: sample (i, k, j) = (x, z, y) node indices; slot order of the components
// 0 = Ex (x half, z int, y int), 1 = Ez (x int, z half, y int), 2 = Ey (x int, z int, y half). Physical tensor axes
// x, y, z = 0, 1, 2. Neighbours (the 4 samples of component b around sample e of component a):
//     Ex(i,k,j): Ez(i+di, k-1+dk, j),  Ey(i+di, k, j-1+dj)
//     Ez(i,k,j): Ex(i-1+di, k+dk, j),  Ey(i, k+dk, j-1+dj)
//     Ey(i,k,j): Ex(i-1+di, k, j+dj),  Ez(i, k-1+dk, j+dj)            (di, dj, dk in {0, 1})
// The cells must be uniform (side h) around the sphere; the scene checks it (uniform grid, or the fine block of a
// graded grid, which covers the sphere and pad >= 7 cells).
// =============================================================================
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace fdtd {

struct SubpixList {
    std::vector<int> rowp;                     // CSR over targets: terms rowp[t] .. rowp[t+1]-1
    std::vector<std::array<int, 4>> tgt;       // (slot, i, k, j) of each target
    std::vector<std::array<int, 4>> src;       // (slot, i, k, j) whose curl the term multiplies
    std::vector<double> coef;                  // K coefficient of the term
    int n_cut[3] = {0, 0, 0};                  // cut samples per slot (0 < f < 1)
    double vol_rel[3] = {0, 0, 0};             // sum f h^3 / (4/3 pi r^3) - 1 per slot
    double max_dk = 0.0;                       // largest |K_aa - 1/eps_stair|
};

// position of sample (slot, i, k, j): x, y, z (m) relative to the sphere centre
using SubpixPos = std::function<void(int slot, int i, int k, int j, double& x, double& y, double& z)>;

inline void subpix_tensor(double f, const double n[3], double eps_m, double eps_b, double K[3][3]) {
    if (f <= 0.0 || f >= 1.0) {   // an uncut cell: exactly the isotropic 1/eps (no rounding residue off the diagonal)
        const double k = 1.0 / (f >= 1.0 ? eps_m : eps_b);
        for (int p = 0; p < 3; ++p) for (int q = 0; q < 3; ++q) K[p][q] = (p == q) ? k : 0.0;
        return;
    }
    const double ia = f / eps_m + (1.0 - f) / eps_b, ea = f * eps_m + (1.0 - f) * eps_b;
    for (int p = 0; p < 3; ++p) for (int q = 0; q < 3; ++q)
        K[p][q] = n[p] * n[q] * ia + ((p == q ? 1.0 : 0.0) - n[p] * n[q]) / ea;
}

// Builds the correction list. N[slot] = {imax, kmax, jmax} of each component's samples (indices start at 1).
// bug_diag: reverse-test hook (the scene's FDTD_SUBPIXEL_BUG=diag): no off-diagonal terms (first order).
inline SubpixList build_subpixel(double r, double eps_m, double eps_b, double h, const SubpixPos& pos,
                                 const int N[3][3], int ns = 12, bool bug_diag = false) {
    if (!(r > 0) || !(h > 0) || ns < 2) throw std::runtime_error("subpixel: bad arguments");
    static const int phys[3] = {0, 2, 1};   // slot -> physical axis (Ex -> x, Ez -> z, Ey -> y)
    struct Cell { double f, K[3][3], istair; };
    auto key = [](int s, int i, int k, int j) -> uint64_t {
        return ((uint64_t)s << 60) | ((uint64_t)i << 40) | ((uint64_t)k << 20) | (uint64_t)j; };
    std::unordered_map<uint64_t, Cell> cells;
    const double band = 2.0 * h, half_diag = 0.5 * std::sqrt(3.0) * h;
    const double V = 4.0 / 3.0 * 3.14159265358979323846 * r * r * r;
    double fsum[3] = {0, 0, 0};
    SubpixList L;
    for (int s = 0; s < 3; ++s)
        for (int i = 1; i <= N[s][0]; ++i) for (int k = 1; k <= N[s][1]; ++k) for (int j = 1; j <= N[s][2]; ++j) {
            double x, y, z; pos(s, i, k, j, x, y, z);
            const double rr = std::sqrt(x * x + y * y + z * z);
            if (std::fabs(rr - r) > band) { if (rr < r) fsum[s] += 1.0; continue; }   // not near the surface
            Cell c{};
            if (std::fabs(rr - r) > half_diag) c.f = (rr < r) ? 1.0 : 0.0;          // the cell is not cut
            else {
                int in = 0;
                for (int a = 0; a < ns; ++a) for (int b = 0; b < ns; ++b) for (int d = 0; d < ns; ++d) {
                    const double X = x + ((a + 0.5) / ns - 0.5) * h, Y = y + ((b + 0.5) / ns - 0.5) * h, Z = z + ((d + 0.5) / ns - 0.5) * h;
                    in += (std::sqrt(X * X + Y * Y + Z * Z) - r <= 0.0);
                }
                c.f = (double)in / (double)(ns * ns * ns);
            }
            fsum[s] += c.f;
            double n[3] = {0, 0, 1};
            if (rr > 0) { n[0] = x / rr; n[1] = y / rr; n[2] = z / rr; }
            subpix_tensor(c.f, n, eps_m, eps_b, c.K);
            c.istair = (rr - r <= 0.0) ? 1.0 / eps_m : 1.0 / eps_b;   // the scene's fill test (geometry.hpp)
            if (c.f > 0.0 && c.f < 1.0) ++L.n_cut[s];
            cells[key(s, i, k, j)] = c;
        }
    for (int s = 0; s < 3; ++s) L.vol_rel[s] = fsum[s] * h * h * h / V - 1.0;
    auto nbrs = [](int s, int i, int k, int j, std::vector<std::array<int, 4>>& out) {
        out.clear();
        for (int p = 0; p < 2; ++p) for (int q = 0; q < 2; ++q) {
            if (s == 0) { out.push_back({1, i + p, k - 1 + q, j}); out.push_back({2, i + p, k, j - 1 + q}); }
            if (s == 1) { out.push_back({0, i - 1 + p, k + q, j}); out.push_back({2, i, k + q, j - 1 + p}); }
            if (s == 2) { out.push_back({0, i - 1 + p, k, j + q}); out.push_back({1, i, k - 1 + p, j + q}); }
        }
    };
    // targets in a deterministic order: slot, i, k, j
    std::vector<std::array<int, 4>> order;
    for (const auto& kv : cells) {
        const uint64_t K = kv.first;
        order.push_back({(int)(K >> 60), (int)((K >> 40) & 0xFFFFF), (int)((K >> 20) & 0xFFFFF), (int)(K & 0xFFFFF)});
    }
    std::sort(order.begin(), order.end());
    std::vector<std::array<int, 4>> nb;
    L.rowp.push_back(0);
    for (const auto& e : order) {
        const Cell& ce = cells.at(key(e[0], e[1], e[2], e[3]));
        const int pa = phys[e[0]];
        std::vector<std::array<int, 4>> ts; std::vector<double> cs;
        const double dk = ce.K[pa][pa] - ce.istair;
        if (dk != 0.0) { ts.push_back(e); cs.push_back(dk); if (std::fabs(dk) > L.max_dk) L.max_dk = std::fabs(dk); }
        if (!bug_diag) {
            nbrs(e[0], e[1], e[2], e[3], nb);
            for (const auto& n : nb) {
                if (n[1] < 1 || n[1] > N[n[0]][0] || n[2] < 1 || n[2] > N[n[0]][1] || n[3] < 1 || n[3] > N[n[0]][2]) continue;
                const int pb = phys[n[0]];
                auto it = cells.find(key(n[0], n[1], n[2], n[3]));
                const double kn = (it == cells.end()) ? 0.0 : it->second.K[pb][pa];
                const double cval = 0.125 * (ce.K[pa][pb] + kn);
                if (cval != 0.0) { ts.push_back(n); cs.push_back(cval); }
            }
        }
        if (ts.empty()) continue;
        L.tgt.push_back(e);
        for (size_t q = 0; q < ts.size(); ++q) { L.src.push_back(ts[q]); L.coef.push_back(cs[q]); }
        L.rowp.push_back((int)L.src.size());
    }
    return L;
}

}  // namespace fdtd
