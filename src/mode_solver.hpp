#pragma once
// =============================================================================
// Eigenmode solver for dielectric waveguides, host only (no CUDA). Feature F1 (docs/mode_solver.md).
//
// Light propagates along +z with fields ~ exp(-i beta z). The cross-section is discretised on the transverse
// Yee layout the waveguide scene will use, and the eigenproblem is built from the discrete curl operators
// themselves, so a mode is an exact eigenmode of the grid:
//
//     nodes (i, j) at x = i dx, y = j dy, i = 0..Nx-1, j = 0..Ny-1
//     Ex, Hy at (i+1/2, j)      Ey, Hx at (i, j+1/2)      Ez at (i, j)      Hz at (i+1/2, j+1/2)
//
// Boundaries: x = 0 and y = 0 are PEC walls (the tangential E and Ez on them are held at zero); beyond the last
// sample (x = Nx dx, y = Ny dy) the fields are zero, i.e. PEC as well. Optionally y is periodic (wrap j mod Ny).
//
// With k0 = omega / c and forward differences U (E -> H positions), backward differences V = -U^T (H -> E):
//     beta [Ex Ey]^T = P [Hx Hy]^T,   beta [Hx Hy]^T = Q [Ex Ey]^T,   so   K2 [Ex Ey]^T = P Q [Ex Ey]^T,  K2 = beta^2
//     P = (1/k0) [ -Ux ez^-1 Vy          k0^2 + Ux ez^-1 Vx ]
//                [ -(k0^2 + Uy ez^-1 Vy)  Uy ez^-1 Vx       ]
//     Q = (1/k0) [ Vx Uy                 -(k0^2 ey + Vx Ux) ]
//                [ k0^2 ex + Vy Uy       -Vy Ux             ]
// P R^-1 and R Q are symmetric (R = [[0,1],[-1,0]]), which gives the discrete power orthogonality
//     sum (E_i x H_j)_z dx dy = 0 for K2_i != K2_j
// exactly, not only in the limit dx -> 0.
//
// The eigenvalue K2 is the square of the grid's own longitudinal operator. On a Yee grid along z with step dz the
// physical beta follows from (2/dz) sin(beta dz / 2) = sqrt(K2) (beta_from_K2), and the FDTD time step enters
// through k0 -> (2 / (c dt)) sin(k0 c dt / 2) (k0_fdtd). With dz = 0 and the plain k0, K2 is the semi-discrete beta^2.
//
// Material sampling: eps is a point value at each component's position, with half-open intervals [x0, x1) for the
// shapes (the rule of the pbc-oblique scene). Real, isotropic, non-magnetic, lossless.
//
// 1-D slabs (slab_modes): the same discretisation with no y dependence. TE = Ey (eps_y at nodes x = i dx); TM = Hy, Ex
// at (i+1/2) dx with eps_x there and Ez at nodes with eps_z there. Both are symmetric tridiagonal problems, solved
// by Sturm bisection and inverse iteration. 2-D (strip_modes): shift-invert Arnoldi on the banded matrix P Q.
// =============================================================================

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace fdtd {
namespace mode {

// ---------------------------------------------------------------- discrete dispersion helpers
// k0 seen by the FDTD update at time step dt (cdt = c * dt): the centred time difference turns omega into
// (2/dt) sin(omega dt / 2).
inline double k0_fdtd(double k0, double cdt) { return cdt > 0 ? 2.0 / cdt * std::sin(0.5 * k0 * cdt) : k0; }
// physical beta on a Yee grid along z with step dz, from the eigenvalue K2 = ((2/dz) sin(beta dz / 2))^2
inline double beta_from_K2(double K2, double dz) {
    if (K2 <= 0) return 0.0;
    const double k = std::sqrt(K2);
    if (dz <= 0) return k;
    const double s = 0.5 * k * dz;
    if (s >= 1.0) throw std::runtime_error("mode: sqrt(K2) dz / 2 >= 1, the mode is not resolved along z");
    return 2.0 / dz * std::asin(s);
}

// ---------------------------------------------------------------- 1-D slab
enum class Pol { TE, TM };

struct Mode1D {
    double K2 = 0, beta = 0, neff = 0;
    double wall_fraction = 0;   // share of sum f^2 in the outer 10 % at each end: large = the walls shape the mode
    std::vector<double> f;   // TE: Ey at x = i dx;  TM: Hy at x = (i+1/2) dx.  Unit Euclidean norm, largest entry > 0
};

// Symmetric tridiagonal matrix: diagonal d[0..n-1], off-diagonal e[0..n-2].
struct Tridiag { std::vector<double> d, e; };

// number of eigenvalues smaller than x (Sturm sequence)
inline int sturm_count(const Tridiag& T, double x) {
    const int n = (int)T.d.size(); int c = 0; double q = 1.0;
    for (int i = 0; i < n; ++i) {
        const double e2 = i ? T.e[i - 1] * T.e[i - 1] : 0.0;
        q = T.d[i] - x - (i ? e2 / q : 0.0);
        if (q == 0.0) q = -1e-300;
        if (q < 0) ++c;
    }
    return c;
}

// k-th largest eigenvalue (k = 0: the largest)
inline double tridiag_eig_from_top(const Tridiag& T, int k) {
    const int n = (int)T.d.size();
    double lo = 1e300, hi = -1e300;
    for (int i = 0; i < n; ++i) {
        const double r = (i ? std::fabs(T.e[i - 1]) : 0.0) + (i < n - 1 ? std::fabs(T.e[i]) : 0.0);
        lo = std::min(lo, T.d[i] - r); hi = std::max(hi, T.d[i] + r);
    }
    const int want = n - 1 - k;   // index from the bottom
    for (int it = 0; it < 200; ++it) {
        const double mid = 0.5 * (lo + hi);
        if (mid == lo || mid == hi) break;
        if (sturm_count(T, mid) > want) hi = mid; else lo = mid;
    }
    return 0.5 * (lo + hi);
}

// eigenvector for eigenvalue lam by inverse iteration (tridiagonal Gaussian elimination with partial pivoting)
inline std::vector<double> tridiag_eigvec(const Tridiag& T, double lam) {
    const int n = (int)T.d.size();
    const double shift = lam + 1e-12 * std::max(1.0, std::fabs(lam));
    std::vector<double> x(n, 1.0);
    for (int i = 0; i < n; ++i) x[i] = 1.0 + 0.01 * std::sin(1.3 * i);   // deterministic start
    for (int it = 0; it < 4; ++it) {
        // rows: sub a[i] (i>=1), diag b[i], super c[i]; elimination with pivoting gives up to 2 super-diagonals
        std::vector<double> a(n, 0), b(n), c(n, 0), c2(n, 0), r = x;
        for (int i = 0; i < n; ++i) { b[i] = T.d[i] - shift; if (i) a[i] = T.e[i - 1]; if (i < n - 1) c[i] = T.e[i]; }
        for (int i = 0; i < n - 1; ++i) {
            // pivot between row i (b[i], c[i], c2[i]) and row i+1 (a[i+1], b[i+1], c[i+1])
            if (std::fabs(a[i + 1]) > std::fabs(b[i])) {
                std::swap(b[i], a[i + 1]); std::swap(c[i], b[i + 1]); std::swap(c2[i], c[i + 1]); std::swap(r[i], r[i + 1]);
            }
            if (b[i] == 0.0) b[i] = 1e-300;
            const double m = a[i + 1] / b[i];
            b[i + 1] -= m * c[i]; c[i + 1] -= m * c2[i]; r[i + 1] -= m * r[i]; a[i + 1] = 0;
        }
        if (b[n - 1] == 0.0) b[n - 1] = 1e-300;
        for (int i = n - 1; i >= 0; --i) {
            double s = r[i];
            if (i + 1 < n) s -= c[i] * x[i + 1];
            if (i + 2 < n) s -= c2[i] * x[i + 2];
            x[i] = s / b[i];
        }
        double nrm = 0; for (double v : x) nrm += v * v; nrm = std::sqrt(nrm);
        for (double& v : x) v /= nrm;
    }
    return x;
}

// eps samples for a slab given by eps(x): TE needs eps_y at nodes; TM needs eps_x at half nodes and eps_z at nodes.
struct SlabEps { std::vector<double> node, half; };   // node[i] = eps(i dx), half[i] = eps((i+1/2) dx)
inline SlabEps sample_slab(int N, double dx, const std::function<double(double)>& eps) {
    SlabEps s; s.node.resize(N); s.half.resize(N);
    for (int i = 0; i < N; ++i) { s.node[i] = eps(i * dx); s.half[i] = eps((i + 0.5) * dx); }
    return s;
}

// The 1-D operators. TE unknowns: Ey at nodes i = 1..N-1 (Ey(0) = 0 on the wall). TM unknowns: g = Hy / sqrt(eps_x)
// at half nodes i = 0..N-1, with Ez(0) = 0 on the wall and Ez beyond the last node zero.
inline Tridiag slab_operator(Pol pol, const SlabEps& s, double dx, double k0) {
    const int N = (int)s.node.size(); const double h2 = 1.0 / (dx * dx); Tridiag T;
    if (pol == Pol::TE) {
        T.d.resize(N - 1); T.e.resize(N - 2);
        for (int i = 1; i < N; ++i) T.d[i - 1] = k0 * k0 * s.node[i] - 2.0 * h2;   // Ey(N) = 0 beyond the last node
        for (int i = 1; i < N - 1; ++i) T.e[i - 1] = h2;
    } else {
        // c[i] = 1/eps_z at node i (0 on the wall i = 0); c[N] = 0 (Ez beyond the last node)
        std::vector<double> c(N + 1, 0.0);
        for (int i = 1; i < N; ++i) c[i] = 1.0 / s.node[i];   // tm-epsz
        T.d.resize(N); T.e.resize(N - 1);
        for (int i = 0; i < N; ++i) T.d[i] = s.half[i] * (k0 * k0 - (c[i + 1] + c[i]) * h2);
        for (int i = 0; i < N - 1; ++i) T.e[i] = std::sqrt(s.half[i] * s.half[i + 1]) * c[i + 1] * h2;
    }
    return T;
}

// nmodes highest modes (or fewer, if fewer are guided: K2 > k0^2 eps_min is required). dz as in beta_from_K2.
inline std::vector<Mode1D> slab_modes(Pol pol, const SlabEps& s, double dx, double k0, int nmodes, double dz = 0) {
    const int N = (int)s.node.size();
    if (N < 4) throw std::runtime_error("mode: slab needs at least 4 samples");
    const Tridiag T = slab_operator(pol, s, dx, k0);
    double emin = 1e300;
    for (int i = 0; i < N; ++i) emin = std::min(emin, std::min(s.node[i], s.half[i]));
    std::vector<Mode1D> out;
    for (int k = 0; k < nmodes && k < (int)T.d.size(); ++k) {
        Mode1D m; m.K2 = tridiag_eig_from_top(T, k);
        if (m.K2 <= k0 * k0 * emin) break;   // not guided
        std::vector<double> v = tridiag_eigvec(T, m.K2);
        if (pol == Pol::TE) { m.f.assign(N, 0.0); for (int i = 1; i < N; ++i) m.f[i] = v[i - 1]; }
        else { m.f.resize(N); for (int i = 0; i < N; ++i) m.f[i] = v[i] * std::sqrt(s.half[i]); }
        double nrm = 0, big = 0; for (double x : m.f) { nrm += x * x; if (std::fabs(x) > std::fabs(big)) big = x; }
        nrm = std::sqrt(nrm) * (big < 0 ? -1 : 1);
        for (double& x : m.f) x /= nrm;
        for (int i = 0; i < N; ++i) if (i < N / 10 || i >= N - N / 10) m.wall_fraction += m.f[i] * m.f[i];
        m.beta = beta_from_K2(m.K2, dz); m.neff = m.beta / k0;
        out.push_back(m);
    }
    return out;
}

// ---------------------------------------------------------------- 2-D cross-section
struct Grid2D {
    int Nx = 0, Ny = 0; double dx = 0, dy = 0; bool periodic_y = false;
    std::vector<double> ex, ey, ez;   // eps at the Ex, Ey, Ez positions, index i * Ny + j
};

inline Grid2D sample_grid(int Nx, int Ny, double dx, double dy, bool periodic_y,
                          const std::function<double(double, double)>& eps) {
    Grid2D g; g.Nx = Nx; g.Ny = Ny; g.dx = dx; g.dy = dy; g.periodic_y = periodic_y;
    const size_t n = (size_t)Nx * Ny; g.ex.resize(n); g.ey.resize(n); g.ez.resize(n);
    for (int i = 0; i < Nx; ++i)
        for (int j = 0; j < Ny; ++j) {
            const size_t k = (size_t)i * Ny + j;
            g.ex[k] = eps((i + 0.5) * dx, j * dy);
            g.ey[k] = eps(i * dx, (j + 0.5) * dy);
            g.ez[k] = eps(i * dx, j * dy);
        }
    return g;
}

// Matrix-free operators on vectors of length 2 Nx Ny: E = [Ex Ey] interleaved, index 2 (i Ny + j) + c, c = 0 (x), 1 (y);
// H = [Hx Hy] in the same layout (Hx at the Ey position, Hy at the Ex position, but stored as c = 0 for Hx and c = 1 for
// Hy). Walls: Ex(i, 0) and Ez(i, 0) are zero unless y is periodic; Ey(0, j) and Ez(0, j) are zero.
struct Ops {
    const Grid2D& g; double k0;
    Ops(const Grid2D& g_, double k0_) : g(g_), k0(k0_) {}
    int Ny() const { return g.Ny; }
    size_t id(int i, int j) const { return (size_t)i * g.Ny + j; }
    // neighbour j+1 / j-1 with the boundary rule: -1 means "zero"
    int jp(int j) const { return j + 1 < g.Ny ? j + 1 : (g.periodic_y ? 0 : -1); }
    int jm(int j) const { return j > 0 ? j - 1 : (g.periodic_y ? g.Ny - 1 : -1); }
    bool ex_free(int, int j) const { return g.periodic_y || j > 0; }
    bool ey_free(int i, int) const { return i > 0; }
    bool ez_free(int i, int j) const { return i > 0 && (g.periodic_y || j > 0); }

    // Q: H = Q E (the factor beta is not applied)
    void applyQ(const std::vector<double>& E, std::vector<double>& H) const {
        const int Nx = g.Nx, Ny = g.Ny; const double idx = 1.0 / g.dx, idy = 1.0 / g.dy;
        // Hz-like intermediate: C = Ux Ey - Uy Ex at (i+1/2, j+1/2)
        std::vector<double> C((size_t)Nx * Ny);
        for (int i = 0; i < Nx; ++i)
            for (int j = 0; j < Ny; ++j) {
                const double ey1 = i + 1 < Nx ? E[2 * id(i + 1, j) + 1] : 0.0, ey0 = E[2 * id(i, j) + 1];
                const int j1 = jp(j);
                const double ex1 = j1 >= 0 ? E[2 * id(i, j1)] : 0.0, ex0 = E[2 * id(i, j)];
                C[id(i, j)] = (ey1 - ey0) * idx - (ex1 - ex0) * idy;
            }
        H.assign(E.size(), 0.0);
        for (int i = 0; i < Nx; ++i)
            for (int j = 0; j < Ny; ++j) {
                const size_t k = id(i, j);
                // Hx at (i, j+1/2) = (1/k0) [ -k0^2 eps_y Ey - Vx C ],  Vx C = C(i+1/2) - C(i-1/2)
                const double cm = i > 0 ? C[id(i - 1, j)] : 0.0;
                const double epsy = g.ey[k];   // q-epsy
                H[2 * k] = (-k0 * k0 * epsy * E[2 * k + 1] - (C[k] - cm) * idx) / k0;
                // Hy at (i+1/2, j) = (1/k0) [ k0^2 eps_x Ex - Vy C ],  Vy C = C(j+1/2) - C(j-1/2)
                const int j0 = jm(j);
                const double cjm = j0 >= 0 ? C[id(i, j0)] : 0.0;
                H[2 * k + 1] = (k0 * k0 * g.ex[k] * E[2 * k] - (C[k] - cjm) * idy) / k0;
            }
    }
    // the intermediate Ez = -i/(k0 eps_z) (Vx Hy - Vy Hx); returns D = (Vx Hy - Vy Hx) / eps_z on free nodes, 0 on walls
    void ez_term(const std::vector<double>& H, std::vector<double>& D) const {
        const int Nx = g.Nx, Ny = g.Ny; const double idx = 1.0 / g.dx, idy = 1.0 / g.dy;
        D.assign((size_t)Nx * Ny, 0.0);
        for (int i = 0; i < Nx; ++i)
            for (int j = 0; j < Ny; ++j) {
                if (!ez_free(i, j)) continue;
                const size_t k = id(i, j);
                const double hy0 = H[2 * k + 1], hym = i > 0 ? H[2 * id(i - 1, j) + 1] : 0.0;
                const int j0 = jm(j);
                const double hx0 = H[2 * k], hxm = j0 >= 0 ? H[2 * id(i, j0)] : 0.0;
                const double epsz = g.ez[k];   // p-epsz
                D[k] = ((hy0 - hym) * idx - (hx0 - hxm) * idy) / epsz;
            }
    }
    // P: E = P H (the factor beta is not applied)
    void applyP(const std::vector<double>& H, std::vector<double>& E) const {
        const int Nx = g.Nx, Ny = g.Ny; const double idx = 1.0 / g.dx, idy = 1.0 / g.dy;
        std::vector<double> D; ez_term(H, D);
        E.assign(H.size(), 0.0);
        for (int i = 0; i < Nx; ++i)
            for (int j = 0; j < Ny; ++j) {
                const size_t k = id(i, j);
                // Ex (i+1/2, j) = (1/k0) [ k0^2 Hy + Ux D ]
                if (ex_free(i, j)) {
                    const double d1 = i + 1 < Nx ? D[id(i + 1, j)] : 0.0;
                    E[2 * k] = (k0 * k0 * H[2 * k + 1] + (d1 - D[k]) * idx) / k0;
                }
                // Ey (i, j+1/2) = (1/k0) [ -k0^2 Hx + Uy D ]
                if (ey_free(i, j)) {
                    const int j1 = jp(j);
                    const double d1 = j1 >= 0 ? D[id(i, j1)] : 0.0;
                    E[2 * k + 1] = (-k0 * k0 * H[2 * k] + (d1 - D[k]) * idy) / k0;
                }
            }
    }
    void mask(std::vector<double>& E) const {
        for (int i = 0; i < g.Nx; ++i)
            for (int j = 0; j < g.Ny; ++j) {
                if (!ex_free(i, j)) E[2 * id(i, j)] = 0;
                if (!ey_free(i, j)) E[2 * id(i, j) + 1] = 0;
            }
    }
    // A = P Q, restricted to the free unknowns (fixed unknowns map to 0 and are never reached)
    void applyA(const std::vector<double>& x, std::vector<double>& y) const {
        std::vector<double> xm = x, H; mask(xm); applyQ(xm, H); applyP(H, y); mask(y);
    }
    // half-bandwidth of A in the interleaved ordering
    int bandwidth() const { return g.periodic_y ? 2 * (3 * g.Ny) + 4 : 2 * (2 * g.Ny + 2) + 2; }
};

// ---------------------------------------------------------------- banded LU with partial pivoting (column storage)
struct BandLU {
    int n = 0, kl = 0, ku = 0, ld = 0;
    std::vector<double> ab; std::vector<int> piv;
    double& at(int i, int j) { return ab[(size_t)j * ld + (kl + ku + i - j)]; }
    double at(int i, int j) const { return ab[(size_t)j * ld + (kl + ku + i - j)]; }
    void init(int n_, int kl_, int ku_) { n = n_; kl = kl_; ku = ku_; ld = 2 * kl + ku + 1; ab.assign((size_t)n * ld, 0.0); piv.assign(n, 0); }
    void factor() {
        const int kv = kl + ku; int ju = 0;
        for (int j = 0; j < n; ++j) {
            const int km = std::min(kl, n - 1 - j);
            int p = j; double best = std::fabs(at(j, j));
            for (int i = j + 1; i <= j + km; ++i) if (std::fabs(at(i, j)) > best) { best = std::fabs(at(i, j)); p = i; }
            piv[j] = p;
            if (best == 0.0) throw std::runtime_error("mode: singular shifted matrix (move the shift)");
            ju = std::max(ju, std::min(j + ku + p - j, n - 1));
            ju = std::min(ju, std::min(j + kv, n - 1));
            if (p != j) for (int c = j; c <= ju; ++c) std::swap(at(j, c), at(p, c));
            const double inv = 1.0 / at(j, j);
            for (int i = j + 1; i <= j + km; ++i) at(i, j) *= inv;
            for (int c = j + 1; c <= ju; ++c) {
                const double a = at(j, c);
                if (a != 0.0) for (int i = j + 1; i <= j + km; ++i) at(i, c) -= at(i, j) * a;
            }
        }
    }
    void solve(std::vector<double>& b) const {
        const int kv = kl + ku;
        for (int j = 0; j < n; ++j) {
            if (piv[j] != j) std::swap(b[j], b[piv[j]]);
            const int km = std::min(kl, n - 1 - j); const double bj = b[j];
            if (bj != 0.0) for (int i = j + 1; i <= j + km; ++i) b[i] -= at(i, j) * bj;
        }
        for (int j = n - 1; j >= 0; --j) {
            b[j] /= at(j, j); const double bj = b[j];
            for (int i = std::max(0, j - kv); i < j; ++i) b[i] -= at(i, j) * bj;
        }
    }
};

// Assemble the band of a matrix-free operator by probing: columns 2w+1 apart have disjoint row ranges.
template <class F>
inline void assemble_band(int n, int w, const F& apply, BandLU& B, double diag_shift) {
    B.init(n, w, w);
    const int m = 2 * w + 1; std::vector<double> v(n), y;
    for (int p = 0; p < m && p < n; ++p) {
        std::fill(v.begin(), v.end(), 0.0);
        for (int c = p; c < n; c += m) v[c] = 1.0;
        apply(v, y);
        for (int r = 0; r < n; ++r) {
            if (y[r] == 0.0) continue;
            int d = ((r - p) % m + m) % m;            // r - c for the probed column c nearest below
            int c = d <= w ? r - d : r - d + m;
            if (c < 0 || c >= n || std::abs(r - c) > w) throw std::runtime_error("mode: operator wider than the band");
            B.at(r, c) = y[r];
        }
    }
    for (int i = 0; i < n; ++i) B.at(i, i) -= diag_shift;
}

// ---------------------------------------------------------------- eigenvalues of an upper Hessenberg matrix (Francis QR)
// a: n x n row-major, destroyed. wr, wi: real and imaginary parts.
inline void hqr(std::vector<double>& A, int n, std::vector<double>& wr, std::vector<double>& wi) {
    auto a = [&](int i, int j) -> double& { return A[(size_t)i * n + j]; };
    auto sgn = [](double x, double y) { return y >= 0 ? std::fabs(x) : -std::fabs(x); };
    wr.assign(n, 0); wi.assign(n, 0);
    double anorm = 0;
    for (int i = 0; i < n; ++i) for (int j = std::max(i - 1, 0); j < n; ++j) anorm += std::fabs(a(i, j));
    int nn = n - 1; double t = 0.0;
    while (nn >= 0) {
        int its = 0, l;
        do {
            for (l = nn; l >= 1; --l) {
                double s = std::fabs(a(l - 1, l - 1)) + std::fabs(a(l, l));
                if (s == 0.0) s = anorm;
                if (std::fabs(a(l, l - 1)) + s == s) { a(l, l - 1) = 0.0; break; }
            }
            double x = a(nn, nn);
            if (l == nn) { wr[nn] = x + t; wi[nn] = 0.0; --nn; }
            else {
                double y = a(nn - 1, nn - 1), w = a(nn, nn - 1) * a(nn - 1, nn);
                if (l == nn - 1) {
                    double p = 0.5 * (y - x), q = p * p + w, z = std::sqrt(std::fabs(q));
                    x += t;
                    if (q >= 0.0) {
                        z = p + sgn(z, p); wr[nn - 1] = wr[nn] = x + z;
                        if (z != 0.0) wr[nn] = x - w / z;
                        wi[nn - 1] = wi[nn] = 0.0;
                    } else { wr[nn - 1] = wr[nn] = x + p; wi[nn - 1] = -(wi[nn] = z); }
                    nn -= 2;
                } else {
                    if (its == 60) throw std::runtime_error("mode: hqr did not converge");
                    if (its == 10 || its == 20) {
                        t += x;
                        for (int i = 0; i <= nn; ++i) a(i, i) -= x;
                        double s = std::fabs(a(nn, nn - 1)) + std::fabs(a(nn - 1, nn - 2));
                        y = x = 0.75 * s; w = -0.4375 * s * s;
                    }
                    ++its;
                    int m; double p = 0, q = 0, r = 0, z;
                    for (m = nn - 2; m >= l; --m) {
                        z = a(m, m); r = x - z; double s = y - z;
                        p = (r * s - w) / a(m + 1, m) + a(m, m + 1); q = a(m + 1, m + 1) - z - r - s; r = a(m + 2, m + 1);
                        s = std::fabs(p) + std::fabs(q) + std::fabs(r); p /= s; q /= s; r /= s;
                        if (m == l) break;
                        double u = std::fabs(a(m, m - 1)) * (std::fabs(q) + std::fabs(r));
                        double v = std::fabs(p) * (std::fabs(a(m - 1, m - 1)) + std::fabs(z) + std::fabs(a(m + 1, m + 1)));
                        if (u + v == v) break;
                    }
                    for (int i = m; i < nn - 1; ++i) { a(i + 2, i) = 0.0; if (i != m) a(i + 2, i - 1) = 0.0; }
                    for (int k = m; k < nn; ++k) {
                        if (k != m) {
                            p = a(k, k - 1); q = a(k + 1, k - 1); r = 0.0;
                            if (k + 1 != nn) r = a(k + 2, k - 1);
                            if ((x = std::fabs(p) + std::fabs(q) + std::fabs(r)) != 0.0) { p /= x; q /= x; r /= x; }
                        }
                        double s = sgn(std::sqrt(p * p + q * q + r * r), p);
                        if (s != 0.0) {
                            if (k == m) { if (l != m) a(k, k - 1) = -a(k, k - 1); }
                            else a(k, k - 1) = -s * x;
                            p += s; x = p / s; y = q / s; z = r / s; q /= p; r /= p;
                            for (int j = k; j <= nn; ++j) {
                                p = a(k, j) + q * a(k + 1, j);
                                if (k + 1 != nn) { p += r * a(k + 2, j); a(k + 2, j) -= p * z; }
                                a(k + 1, j) -= p * y; a(k, j) -= p * x;
                            }
                            const int mmin = nn < k + 3 ? nn : k + 3;
                            for (int i = l; i <= mmin; ++i) {
                                p = x * a(i, k) + y * a(i, k + 1);
                                if (k + 1 != nn) { p += z * a(i, k + 2); a(i, k + 2) -= p * r; }
                                a(i, k + 1) -= p * q; a(i, k) -= p;
                            }
                        }
                    }
                }
            }
        } while (nn >= 0 && l < nn - 1);
    }
}

// dense solve (Gaussian elimination with partial pivoting), M n x n row-major (copied)
inline std::vector<double> dense_solve(std::vector<double> M, int n, std::vector<double> b) {
    for (int k = 0; k < n; ++k) {
        int p = k;
        for (int i = k + 1; i < n; ++i) if (std::fabs(M[(size_t)i * n + k]) > std::fabs(M[(size_t)p * n + k])) p = i;
        if (p != k) { for (int j = 0; j < n; ++j) std::swap(M[(size_t)k * n + j], M[(size_t)p * n + j]); std::swap(b[k], b[p]); }
        double piv = M[(size_t)k * n + k]; if (piv == 0.0) piv = M[(size_t)k * n + k] = 1e-300;
        for (int i = k + 1; i < n; ++i) {
            const double f = M[(size_t)i * n + k] / piv;
            if (f != 0.0) { for (int j = k; j < n; ++j) M[(size_t)i * n + j] -= f * M[(size_t)k * n + j]; b[i] -= f * b[k]; }
        }
    }
    for (int i = n - 1; i >= 0; --i) {
        double s = b[i];
        for (int j = i + 1; j < n; ++j) s -= M[(size_t)i * n + j] * b[j];
        b[i] = s / M[(size_t)i * n + i];
    }
    return b;
}

struct Mode2D {
    double K2 = 0, beta = 0, neff = 0;
    double residual = 0;   // |A x - K2 x| / (|K2| |x|)
    double fx = 0;         // fraction of sum |E_t|^2 in Ex (x-polarised fraction)
    double wall_fraction = 0;   // share of sum |E_t|^2 within 10 % of the domain size of a PEC wall (diagnostic)
    // transverse fields, index i * Ny + j at their own positions; normalised to sum (Ex Hy - Ey Hx) dx dy / 2 = 1.
    // Ez = i * ez_im, Hz = i * hz_im (a quarter period out of phase with the transverse fields).
    std::vector<double> ex, ey, hx, hy, ez_im, hz_im;
};

struct ModeOptions {
    int nmodes = 1;
    double dz = 0;          // beta_from_K2 step (0: report sqrt(K2))
    double sigma = 0;       // shift; 0 = k0^2 * max eps * (1 + 1e-6), just above every guided K2
    double tol = 1e-9;      // required residual
    int krylov = 0;         // Krylov dimension; 0 = max(4 nmodes + 30, 40)
};

// power-type product sum (E_a x H_b)_z dx dy / 2 of two modes (exactly zero for different K2 on this grid)
inline double cross_power(const Grid2D& g, const Mode2D& a, const Mode2D& b) {
    double s = 0;
    for (size_t k = 0; k < a.ex.size(); ++k) s += a.ex[k] * b.hy[k] - a.ey[k] * b.hx[k];
    return 0.5 * s * g.dx * g.dy;
}

inline std::vector<Mode2D> strip_modes(const Grid2D& g, double k0, const ModeOptions& o) {
    const Ops ops(g, k0);
    const int n = 2 * g.Nx * g.Ny;
    double emax = 0, emin = 1e300;
    for (size_t k = 0; k < g.ex.size(); ++k) {
        emax = std::max(emax, std::max(g.ex[k], std::max(g.ey[k], g.ez[k])));
        emin = std::min(emin, std::min(g.ex[k], std::min(g.ey[k], g.ez[k])));
    }
    const double sigma = o.sigma != 0 ? o.sigma : k0 * k0 * emax * (1 + 1e-6);
    BandLU B;
    assemble_band(n, ops.bandwidth(), [&](const std::vector<double>& x, std::vector<double>& y) { ops.applyA(x, y); }, B, sigma);
    B.factor();
    int m = o.krylov > 0 ? o.krylov : std::max(4 * o.nmodes + 30, 40);
    for (int attempt = 0; attempt < 3; ++attempt, m *= 2) {
        m = std::min(m, n - 1);
        // Arnoldi on (A - sigma)^-1, start vector: free unknowns, deterministic
        std::vector<std::vector<double>> V(1, std::vector<double>(n));
        for (int k = 0; k < n; ++k) V[0][k] = 1.0 + 0.3 * std::sin(0.7 * k) + 0.2 * std::cos(1.9 * k);
        ops.mask(V[0]);
        { double s = 0; for (double v : V[0]) s += v * v; s = std::sqrt(s); for (double& v : V[0]) v /= s; }
        std::vector<double> H((size_t)m * m, 0.0);
        int mm = m;
        for (int j = 0; j < m; ++j) {
            std::vector<double> w = V[j]; B.solve(w); ops.mask(w);
            for (int pass = 0; pass < 2; ++pass)
                for (int i = 0; i <= j; ++i) {
                    double h = 0; for (int k = 0; k < n; ++k) h += V[i][k] * w[k];
                    for (int k = 0; k < n; ++k) w[k] -= h * V[i][k];
                    H[(size_t)i * m + j] += h;
                }
            double s = 0; for (double v : w) s += v * v; s = std::sqrt(s);
            if (j + 1 < m) {
                if (s < 1e-14) { mm = j + 1; break; }
                H[(size_t)(j + 1) * m + j] = s;
                for (double& v : w) v /= s;
                V.push_back(w);
            }
        }
        // eigenvalues of the leading mm x mm block
        std::vector<double> Hs((size_t)mm * mm);
        for (int i = 0; i < mm; ++i) for (int j = 0; j < mm; ++j) Hs[(size_t)i * mm + j] = H[(size_t)i * m + j];
        std::vector<double> A2 = Hs, wr, wi; hqr(A2, mm, wr, wi);
        std::vector<int> order;
        for (int i = 0; i < mm; ++i) if (std::fabs(wi[i]) <= 1e-10 * std::fabs(wr[i]) && wr[i] != 0.0) order.push_back(i);
        std::sort(order.begin(), order.end(), [&](int a, int b) { return std::fabs(wr[a]) > std::fabs(wr[b]); });
        std::vector<Mode2D> out; bool ok = true;
        for (int idx : order) {
            if ((int)out.size() >= o.nmodes) break;
            const double theta = wr[idx], K2 = sigma + 1.0 / theta;
            if (K2 <= k0 * k0 * emin) break;   // not guided
            // Ritz vector: inverse iteration on (H - theta), then x = V y
            std::vector<double> M = Hs; const double sh = theta * (1 + 1e-13);
            for (int i = 0; i < mm; ++i) M[(size_t)i * mm + i] -= sh;
            std::vector<double> y(mm, 1.0);
            for (int it = 0; it < 3; ++it) {
                y = dense_solve(M, mm, y);
                double s = 0; for (double v : y) s += v * v; s = std::sqrt(s); for (double& v : y) v /= s;
            }
            std::vector<double> x(n, 0.0);
            for (int i = 0; i < mm; ++i) for (int k = 0; k < n; ++k) x[k] += y[i] * V[i][k];
            std::vector<double> Ax; ops.applyA(x, Ax);
            double r = 0, nx = 0; for (int k = 0; k < n; ++k) { const double d = Ax[k] - K2 * x[k]; r += d * d; nx += x[k] * x[k]; }
            Mode2D md; md.K2 = K2; md.residual = std::sqrt(r) / (std::fabs(K2) * std::sqrt(nx));
            if (md.residual > o.tol) ok = false;
            // fields
            const size_t N = (size_t)g.Nx * g.Ny; std::vector<double> Hv; ops.applyQ(x, Hv);
            const double b = std::sqrt(K2);
            md.ex.resize(N); md.ey.resize(N); md.hx.resize(N); md.hy.resize(N);
            double ex2 = 0, ey2 = 0;
            for (size_t k = 0; k < N; ++k) {
                md.ex[k] = x[2 * k]; md.ey[k] = x[2 * k + 1]; md.hx[k] = Hv[2 * k] / b; md.hy[k] = Hv[2 * k + 1] / b;
                ex2 += md.ex[k] * md.ex[k]; ey2 += md.ey[k] * md.ey[k];
            }
            md.fx = ex2 / (ex2 + ey2);
            for (int i = 0; i < g.Nx; ++i)
                for (int j = 0; j < g.Ny; ++j) {
                    const bool nearx = i < g.Nx / 10 || i >= g.Nx - g.Nx / 10;
                    const bool neary = !g.periodic_y && (j < g.Ny / 10 || j >= g.Ny - g.Ny / 10);
                    if (nearx || neary) { const size_t k = ops.id(i, j); md.wall_fraction += md.ex[k] * md.ex[k] + md.ey[k] * md.ey[k]; }
                }
            md.wall_fraction /= (ex2 + ey2);
            // normalise: power 1, and the largest transverse E entry positive
            double P = cross_power(g, md, md), big = 0;
            for (size_t k = 0; k < N; ++k) { if (std::fabs(md.ex[k]) > std::fabs(big)) big = md.ex[k]; if (std::fabs(md.ey[k]) > std::fabs(big)) big = md.ey[k]; }
            if (P <= 0) throw std::runtime_error("mode: a guided mode with non-positive power (check the structure)");
            const double sc = (big < 0 ? -1.0 : 1.0) / std::sqrt(P);
            for (size_t k = 0; k < N; ++k) { md.ex[k] *= sc; md.ey[k] *= sc; md.hx[k] *= sc; md.hy[k] *= sc; }
            // longitudinal components: Ez = -i D / k0 with D = (Vx Hy - Vy Hx) / eps_z;  Hz = i (Ux Ey - Uy Ex) / k0
            std::vector<double> Ht(2 * N), D;
            for (size_t k = 0; k < N; ++k) { Ht[2 * k] = md.hx[k]; Ht[2 * k + 1] = md.hy[k]; }
            ops.ez_term(Ht, D); md.ez_im.resize(N); for (size_t k = 0; k < N; ++k) md.ez_im[k] = -D[k] / k0;
            md.hz_im.assign(N, 0.0);
            for (int i = 0; i < g.Nx; ++i)
                for (int j = 0; j < g.Ny; ++j) {
                    const size_t k = ops.id(i, j);
                    const double ey1 = i + 1 < g.Nx ? md.ey[ops.id(i + 1, j)] : 0.0;
                    const int j1 = ops.jp(j);
                    const double ex1 = j1 >= 0 ? md.ex[ops.id(i, j1)] : 0.0;
                    md.hz_im[k] = ((ey1 - md.ey[k]) / g.dx - (ex1 - md.ex[k]) / g.dy) / k0;
                }
            md.beta = beta_from_K2(K2, o.dz); md.neff = md.beta / k0;
            out.push_back(md);
        }
        if (ok || attempt == 2 || m >= n - 1) return out;
    }
    return {};
}

}  // namespace mode
}  // namespace fdtd
