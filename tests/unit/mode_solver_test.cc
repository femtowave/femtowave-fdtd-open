// Unit test of src/mode_solver.hpp (feature F1, docs/mode_solver.md). Host only. Exit 0 = every gate passed.
// The gates and tolerances below were fixed before the solver was written or run (see docs/mode_solver.md,
// "Verification"); they are not loosened.
//   G1 1-D: the solver's K2 vs an independent shooting recurrence on the same samples (the matrix re-typed here from
//      the formulas, not taken from the header): |dK2|/K2 <= 1e-10, TE and TM, d = 0.22 and d = 1.0, every guided mode
//   G2 1-D vs the continuous symmetric-slab dispersion relation: TE0 order in [1.8, 2.2], TM0 order >= 0.8,
//      |dn| TE0 <= 3e-4 and TM0 <= 3e-3 at dx = 2.5 nm; d = 1.0: guided count = analytic count, |dn| <= 3e-3 at 5 nm
//   G3 orthogonality: 1-D TE (unit norm) and TM (weight 1/eps_x) <= 1e-10; 2-D power orthogonality <= 1e-8, 4 modes
//   G4 2-D slab (uniform, periodic y) vs 1-D TE0 / TM0 on the same x samples: |dK2|/K2 <= 1e-9; and (added with the
//      asymmetric case, tolerance fixed before its first run) the field profiles Ey (TE) and Hy (TM), unit-normalised
//      and sign-aligned, agree to max |d| <= 1e-6: a sampling error that only translates the structure leaves every
//      eigenvalue unchanged and is visible only in the field's position
//   G5 2-D strip 0.48 x 0.24, dx = 40, 20, 10 nm: n_clad < n < n_core, x-polarised fraction >= 0.8, order in
//      [0.8, 3.0], |n(10) - n(20)| <= 5e-3; every 2-D mode residual <= 1e-8
//   G6 k0_fdtd and beta_from_K2: limits (rel 1e-6 at steps of 1e-3) and exact inverses (1e-12)
//   infrastructure: hqr on known spectra (1e-9); banded assembly reproduces the operator (1e-12)
// Test inputs (not material claims): lambda0 = 1.55, n_core = 3.48, n_clad = 1.444, lengths in um.
#include "mode_solver.hpp"

#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>

namespace M = fdtd::mode;
static int g_fail = 0, g_pass = 0;
static void check(bool ok, const std::string& what) {
    if (ok) { ++g_pass; std::printf("  ok   %s\n", what.c_str()); }
    else { ++g_fail; std::printf("  FAIL %s\n", what.c_str()); }
}
static std::string fmt(const char* f, double a) { char b[160]; std::snprintf(b, sizeof b, f, a); return b; }

static const double PI = 3.14159265358979323846;
static const double LAM = 1.55, N1 = 3.48, N2 = 1.444, K0 = 2 * PI / LAM;
static const double E1 = N1 * N1, E2 = N2 * N2;

// slab [x0, x0 + d) in cladding; positions compared with a 1e-9 guard so that i * dx lands on the intended side
static std::function<double(double)> slab_eps(double x0, double d) {
    return [=](double x) { return (x >= x0 - 1e-9 && x < x0 + d - 1e-9) ? E1 : E2; };
}

// asymmetric two-layer slab: core [x0, x0 + d) and eps 4 on [x0 + d, x0 + d + 0.1). Used with edges between nodes: a
// half-cell shift of one sample set mirrors a symmetric slab (same eigenvalues), so only an asymmetric stack can see it
static std::function<double(double)> asym_eps(double x0, double d) {
    return [=](double x) { return (x >= x0 - 1e-9 && x < x0 + d - 1e-9) ? E1 : (x >= x0 + d - 1e-9 && x < x0 + d + 0.1 - 1e-9) ? 4.0 : E2; };
}

// ---- continuous symmetric slab: mode m, r = 1 (TE) or eps1/eps2 (TM); returns n_eff, or -1 if not guided
static double analytic_neff(M::Pol pol, double d, int m) {
    const double V = K0 * std::sqrt(E1 - E2), r = pol == M::Pol::TE ? 1.0 : E1 / E2;
    if (m >= std::ceil(V * d / PI)) return -1;
    auto F = [&](double k) { const double g = std::sqrt(std::max(V * V - k * k, 0.0)); return k * d - m * PI - 2 * std::atan(r * g / k); };
    double lo = 1e-12, hi = V;
    for (int it = 0; it < 200; ++it) { const double mid = 0.5 * (lo + hi); if (F(mid) < 0) lo = mid; else hi = mid; }
    const double k = 0.5 * (lo + hi);
    return std::sqrt(E1 - k * k / (K0 * K0));
}

// ---- independent shooting on the same samples; returns the residual of the last row (scaled, sign kept)
static double shoot(M::Pol pol, const M::SlabEps& s, double dx, double lam) {
    const int N = (int)s.node.size(); const double h2 = 1.0 / (dx * dx);
    if (pol == M::Pol::TE) {
        // unknowns u_i = Ey at nodes i = 1..N-1:  h2 u_{i-1} + (k0^2 eps_i - 2 h2 - lam) u_i + h2 u_{i+1} = 0
        double um = 0, u = 1;
        for (int i = 1; i < N - 1; ++i) {
            const double un = -((K0 * K0 * s.node[i] - 2 * h2 - lam) * u + h2 * um) / h2;
            um = u; u = un;
            const double sc = std::fabs(u) + std::fabs(um); if (sc > 1e100) { u /= sc; um /= sc; }
        }
        return (K0 * K0 * s.node[N - 1] - 2 * h2 - lam) * u + h2 * um;
    }
    // TM: h_i = Hy at (i+1/2) dx; c_i = 1/eps_z(node i), c_0 = 0 (wall), c_N = 0
    // eps_x,i [ k0^2 h_i + h2 (c_{i+1} (h_{i+1} - h_i) - c_i (h_i - h_{i-1})) ] = lam h_i
    auto c = [&](int i) { return (i <= 0 || i >= N) ? 0.0 : 1.0 / s.node[i]; };
    double hm = 0, h = 1;
    for (int i = 0; i < N - 1; ++i) {
        const double hn = h + ((lam / s.half[i] - K0 * K0) * h / h2 + c(i) * (h - hm)) / c(i + 1);
        hm = h; h = hn;
        const double sc = std::fabs(h) + std::fabs(hm); if (sc > 1e100) { h /= sc; hm /= sc; }
    }
    const int i = N - 1;
    return s.half[i] * (K0 * K0 * h + h2 * (-c(i) * (h - hm))) - lam * h;
}
static double shoot_root(M::Pol pol, const M::SlabEps& s, double dx, double K2) {
    double lo = K2 * (1 - 1e-6), hi = K2 * (1 + 1e-6);
    double flo = shoot(pol, s, dx, lo), fhi = shoot(pol, s, dx, hi);
    if (flo * fhi > 0) return NAN;
    for (int it = 0; it < 200; ++it) {
        const double mid = 0.5 * (lo + hi), fm = shoot(pol, s, dx, mid);
        if (mid == lo || mid == hi) break;
        if (fm * flo <= 0) { hi = mid; } else { lo = mid; flo = fm; }
    }
    return 0.5 * (lo + hi);
}

static std::vector<M::Mode1D> slab(M::Pol pol, double d, double dx, M::SlabEps* keep = nullptr, double shift = 0) {
    const double clad = 2.0, L = d + 2 * clad; const int N = (int)std::lround(L / dx);
    M::SlabEps s = M::sample_slab(N, dx, slab_eps(clad + shift, d));
    if (keep) *keep = s;
    return M::slab_modes(pol, s, dx, K0, 20);
}

// ---------------------------------------------------------------- infrastructure
static void hessenberg(std::vector<double>& A, int n) {   // Householder reduction, in place
    for (int k = 0; k < n - 2; ++k) {
        double a = 0; for (int i = k + 1; i < n; ++i) a += A[i * n + k] * A[i * n + k]; a = std::sqrt(a);
        if (a == 0) continue;
        std::vector<double> v(n, 0.0);
        const double x0 = A[(k + 1) * n + k]; v[k + 1] = x0 + (x0 >= 0 ? a : -a);
        for (int i = k + 2; i < n; ++i) v[i] = A[i * n + k];
        double vv = 0; for (double t : v) vv += t * t;
        for (int j = 0; j < n; ++j) { double s = 0; for (int i = 0; i < n; ++i) s += v[i] * A[i * n + j]; s *= 2 / vv; for (int i = 0; i < n; ++i) A[i * n + j] -= s * v[i]; }
        for (int i = 0; i < n; ++i) { double s = 0; for (int j = 0; j < n; ++j) s += A[i * n + j] * v[j]; s *= 2 / vv; for (int j = 0; j < n; ++j) A[i * n + j] -= s * v[j]; }
    }
}
static void test_hqr() {
    std::printf("== hqr on known spectra\n");
    std::mt19937 rng(7); std::uniform_real_distribution<double> U(-1, 1);
    const int n = 10;
    // block-diagonal D: eight real eigenvalues and one complex pair 0.5 +- 2i
    std::vector<double> D(n * n, 0.0);
    const double re[8] = {-3.5, -1.25, 0.1, 0.75, 1.9, 2.6, 4.4, 7.0};
    for (int i = 0; i < 8; ++i) D[i * n + i] = re[i];
    D[8 * n + 8] = 0.5; D[8 * n + 9] = 2.0; D[9 * n + 8] = -2.0; D[9 * n + 9] = 0.5;
    std::vector<double> S(n * n);
    for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) S[i * n + j] = (i == j ? 1.0 : 0.0) + 0.3 * U(rng);
    std::vector<double> Si(n * n);
    for (int j = 0; j < n; ++j) { std::vector<double> e(n, 0.0); e[j] = 1; auto c = M::dense_solve(S, n, e); for (int i = 0; i < n; ++i) Si[i * n + j] = c[i]; }
    std::vector<double> A(n * n, 0.0), T(n * n, 0.0);
    for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) for (int k = 0; k < n; ++k) T[i * n + j] += S[i * n + k] * D[k * n + j];
    for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) for (int k = 0; k < n; ++k) A[i * n + j] += T[i * n + k] * Si[k * n + j];
    hessenberg(A, n);
    std::vector<double> wr, wi; M::hqr(A, n, wr, wi);
    std::vector<double> got, gotc;
    for (int i = 0; i < n; ++i) { if (std::fabs(wi[i]) < 1e-9) got.push_back(wr[i]); else gotc.push_back(std::fabs(wi[i]) + 10 * wr[i]); }
    std::sort(got.begin(), got.end());
    double err = got.size() == 8 ? 0 : 1;
    if (got.size() == 8) for (int i = 0; i < 8; ++i) err = std::max(err, std::fabs(got[i] - re[i]));
    for (double c : gotc) err = std::max(err, std::fabs(c - (2.0 + 5.0)));
    check(got.size() == 8 && gotc.size() == 2 && err <= 1e-9, fmt("hqr: 8 real + one complex pair recovered, max |dlambda| = %.2e (<= 1e-9)", err));
}
static void test_band() {
    std::printf("== banded assembly by probing reproduces the matrix-free operator\n");
    for (int per = 0; per < 2; ++per) {
        auto g = M::sample_grid(14, 9, 0.05, 0.04, per == 1, [](double x, double y) { return (x > 0.2 && x < 0.5 && y > 0.1 && y < 0.25) ? E1 : E2; });
        const M::Ops ops(g, K0); const int n = 2 * g.Nx * g.Ny, w = ops.bandwidth();
        M::BandLU B; M::assemble_band(n, w, [&](const std::vector<double>& x, std::vector<double>& y) { ops.applyA(x, y); }, B, 0.0);
        std::mt19937 rng(3); std::uniform_real_distribution<double> U(-1, 1);
        std::vector<double> x(n), y1, y2(n, 0.0); for (double& v : x) v = U(rng);
        ops.applyA(x, y1);
        for (int r = 0; r < n; ++r) for (int c = std::max(0, r - w); c <= std::min(n - 1, r + w); ++c) y2[r] += B.at(r, c) * x[c];
        double num = 0, den = 0; for (int r = 0; r < n; ++r) { num += (y1[r] - y2[r]) * (y1[r] - y2[r]); den += y1[r] * y1[r]; }
        check(std::sqrt(num / den) <= 1e-12, fmt(per ? "periodic y: band . x == A x, rel %.2e (<= 1e-12)" : "PEC walls: band . x == A x, rel %.2e (<= 1e-12)", std::sqrt(num / den)));
    }
}

// ---------------------------------------------------------------- G1, G2, G3 (1-D)
static void test_slab() {
    std::printf("== G1 1-D solver vs independent shooting on the same samples\n");
    // shift 0: edges on nodes; shift dx/2: edges between nodes, so node and half-node samples differ (added after the
    // reverse tests showed that with edges on nodes both sample sets coincide and a half-cell sampling error is invisible)
    for (double shift : {0.0, 0.005})
    for (double d : {0.22, 1.0})
        for (M::Pol pol : {M::Pol::TE, M::Pol::TM}) {
            M::SlabEps s; const double dx = 0.01;
            auto modes = slab(pol, d, dx, &s, shift);
            double worst = 0; bool all = !modes.empty();
            for (auto& m : modes) { const double r = shoot_root(pol, s, dx, m.K2); if (!(r == r)) { all = false; continue; } worst = std::max(worst, std::fabs(r - m.K2) / m.K2); }
            check(all && worst <= 1e-10, std::string(pol == M::Pol::TE ? "TE" : "TM") + fmt(" d = %.2f", d) + (shift ? " (edges between nodes)" : "") +
                  fmt(": %.0f guided modes,", (double)modes.size()) + fmt(" max |dK2|/K2 = %.2e (<= 1e-10)", worst));
        }
    for (M::Pol pol : {M::Pol::TE, M::Pol::TM}) {
        const double dx = 0.01, d = 0.22; const int N = (int)std::lround((d + 0.1 + 4.0) / dx);
        M::SlabEps s = M::sample_slab(N, dx, asym_eps(2.005, d));
        auto modes = M::slab_modes(pol, s, dx, K0, 20);
        double worst = 0; bool all = !modes.empty();
        for (auto& m : modes) { const double r = shoot_root(pol, s, dx, m.K2); if (!(r == r)) { all = false; continue; } worst = std::max(worst, std::fabs(r - m.K2) / m.K2); }
        check(all && worst <= 1e-10, std::string(pol == M::Pol::TE ? "TE" : "TM") + " asymmetric two-layer slab (edges between nodes):" +
              fmt(" %.0f guided modes,", (double)modes.size()) + fmt(" max |dK2|/K2 = %.2e (<= 1e-10)", worst));
    }
    std::printf("== G2 1-D vs the continuous slab dispersion relation (d = 0.22; dx = 20, 10, 5, 2.5 nm)\n");
    for (M::Pol pol : {M::Pol::TE, M::Pol::TM}) {
        const double na = analytic_neff(pol, 0.22, 0);
        double err[4]; const double dxs[4] = {0.02, 0.01, 0.005, 0.0025};
        for (int k = 0; k < 4; ++k) { auto m = slab(pol, 0.22, dxs[k]); err[k] = m.empty() ? 1.0 : m[0].neff - na; }
        const double p = std::log2(std::fabs(err[2] / err[3]));
        const char* nm = pol == M::Pol::TE ? "TE0" : "TM0";
        std::printf("  %s analytic n_eff %.8f; dn at 20/10/5/2.5 nm: %.3e %.3e %.3e %.3e\n", nm, na, err[0], err[1], err[2], err[3]);
        if (pol == M::Pol::TE) {
            check(p >= 1.8 && p <= 2.2, fmt("TE0 observed order (5 -> 2.5 nm) %.3f in [1.8, 2.2]", p));
            check(std::fabs(err[3]) <= 3e-4, fmt("TE0 |dn| at 2.5 nm = %.2e (<= 3e-4)", std::fabs(err[3])));
        } else {
            check(p >= 0.8, fmt("TM0 observed order (5 -> 2.5 nm) %.3f (>= 0.8)", p));
            check(std::fabs(err[3]) <= 3e-3, fmt("TM0 |dn| at 2.5 nm = %.2e (<= 3e-3)", std::fabs(err[3])));
        }
    }
    for (M::Pol pol : {M::Pol::TE, M::Pol::TM}) {
        auto modes = slab(pol, 1.0, 0.005); int na = 0; double worst = 0;
        while (analytic_neff(pol, 1.0, na) > 0) ++na;
        for (int m = 0; m < (int)modes.size() && m < na; ++m) worst = std::max(worst, std::fabs(modes[m].neff - analytic_neff(pol, 1.0, m)));
        check((int)modes.size() == na && worst <= 3e-3, std::string(pol == M::Pol::TE ? "TE" : "TM") +
              fmt(" d = 1.0 at 5 nm: %.0f guided modes", (double)modes.size()) + fmt(" (analytic %.0f),", (double)na) + fmt(" max |dn| = %.2e (<= 3e-3)", worst));
    }
    std::printf("== G3 1-D orthogonality (d = 1.0, dx = 10 nm)\n");
    for (M::Pol pol : {M::Pol::TE, M::Pol::TM}) {
        M::SlabEps s; auto modes = slab(pol, 1.0, 0.01, &s); double worst = 0;
        auto dot = [&](const M::Mode1D& a, const M::Mode1D& b) {
            double t = 0; for (size_t i = 0; i < a.f.size(); ++i) t += a.f[i] * b.f[i] / (pol == M::Pol::TE ? 1.0 : s.half[i]); return t; };
        for (size_t a = 0; a < modes.size(); ++a)
            for (size_t b = a + 1; b < modes.size(); ++b)
                worst = std::max(worst, std::fabs(dot(modes[a], modes[b])) / std::sqrt(dot(modes[a], modes[a]) * dot(modes[b], modes[b])));
        check(modes.size() >= 2 && worst <= 1e-10, std::string(pol == M::Pol::TE ? "TE" : "TM (weight 1/eps_x)") +
              fmt(": %.0f modes,", (double)modes.size()) + fmt(" max |<i,j>| = %.2e (<= 1e-10)", worst));
    }
}

// ---------------------------------------------------------------- G4, G5, G3 (2-D), residuals
static double g_resid = 0;
static std::vector<M::Mode2D> strip(const M::Grid2D& g, int nmodes) {
    M::ModeOptions o; o.nmodes = nmodes;
    auto m = M::strip_modes(g, K0, o);
    for (auto& x : m) g_resid = std::max(g_resid, x.residual);
    return m;
}
static void test_2d() {
    std::printf("== G4 2-D slab (uniform in y, periodic y) vs 1-D TE0 / TM0 on the same x samples\n");
    for (int kase = 0; kase < 3; ++kase) {   // edges on nodes; between nodes (dx/2 = 0.01); asymmetric, between nodes
        const double d = 0.22, dx = 0.02, clad = 2.0, shift = kase ? 0.01 : 0.0; const int N = (int)std::lround((d + 2 * clad) / dx);
        auto e1 = kase == 2 ? asym_eps(clad + shift, d) : slab_eps(clad + shift, d);
        auto g = M::sample_grid(N, 4, dx, 0.02, true, [&](double x, double) { return e1(x); });
        auto m2 = strip(g, 2);
        M::SlabEps s = M::sample_slab(N, dx, e1);
        auto te = M::slab_modes(M::Pol::TE, s, dx, K0, 1), tm = M::slab_modes(M::Pol::TM, s, dx, K0, 1);
        bool ok = m2.size() == 2 && !te.empty() && !tm.empty();
        double dte = 1, dtm = 1, fte = 1, ftm = 1;
        auto prof = [&](const std::vector<double>& a2, const std::vector<double>& a1) {   // column j = 0 of a2 vs a1
            std::vector<double> u(N); double nu = 0, n1 = 0, dot = 0;
            for (int i = 0; i < N; ++i) { u[i] = a2[(size_t)i * g.Ny]; nu += u[i] * u[i]; n1 += a1[i] * a1[i]; dot += u[i] * a1[i]; }
            const double sg = dot < 0 ? -1 : 1; double w = 0;
            for (int i = 0; i < N; ++i) w = std::max(w, std::fabs(sg * u[i] / std::sqrt(nu) - a1[i] / std::sqrt(n1)));
            return w; };
        if (ok) for (auto& m : m2) {
            if (m.fx < 0.5) { dte = std::fabs(m.K2 - te[0].K2) / te[0].K2; fte = prof(m.ey, te[0].f); }
            else { dtm = std::fabs(m.K2 - tm[0].K2) / tm[0].K2; ftm = prof(m.hy, tm[0].f); } }
        const std::string where = kase == 0 ? " (edges on nodes)" : kase == 1 ? " (edges between nodes)" : " (asymmetric, edges between nodes)";
        check(ok && dte <= 1e-9, fmt("TE0 (Ey): |dK2|/K2 = %.2e (<= 1e-9)", dte) + where);
        check(ok && dtm <= 1e-9, fmt("TM0 (Ex): |dK2|/K2 = %.2e (<= 1e-9)", dtm) + where);
        check(ok && fte <= 1e-6, fmt("TE0 Ey profile: max |d| = %.2e (<= 1e-6)", fte) + where);
        check(ok && ftm <= 1e-6, fmt("TM0 Hy profile: max |d| = %.2e (<= 1e-6)", ftm) + where);
    }
    std::printf("== G5 2-D strip 0.48 x 0.24 in cladding, domain 1.28 x 0.96, dx = dy = 40, 20, 10 nm\n");
    {
        auto eps = [](double x, double y) { return (x >= 0.40 - 1e-9 && x < 0.88 - 1e-9 && y >= 0.36 - 1e-9 && y < 0.60 - 1e-9) ? E1 : E2; };
        double n[3]; bool inside = true, pol = true; const double hs[3] = {0.04, 0.02, 0.01};
        for (int k = 0; k < 3; ++k) {
            const int Nx = (int)std::lround(1.28 / hs[k]), Ny = (int)std::lround(0.96 / hs[k]);
            auto m = strip(M::sample_grid(Nx, Ny, hs[k], hs[k], false, eps), 1);
            if (m.empty()) { n[k] = 0; inside = false; continue; }
            n[k] = m[0].neff;
            std::printf("  dx = %2.0f nm: n_eff %.8f, x-polarised fraction %.4f, residual %.1e\n", hs[k] * 1e3, n[k], m[0].fx, m[0].residual);
            inside = inside && n[k] > N2 && n[k] < N1; pol = pol && m[0].fx >= 0.8;
        }
        const double p = std::log2(std::fabs((n[0] - n[1]) / (n[1] - n[2])));
        check(inside, "fundamental mode guided on every grid: n_clad < n_eff < n_core");
        check(pol, "fundamental mode x-polarised (fraction >= 0.8) on every grid");
        check(p >= 0.8 && p <= 3.0, fmt("observed order from 40 / 20 / 10 nm %.3f in [0.8, 3.0]", p));
        check(std::fabs(n[2] - n[1]) <= 5e-3, fmt("|n(10) - n(20)| = %.2e (<= 5e-3)", std::fabs(n[2] - n[1])));
    }
    std::printf("== G3 2-D power orthogonality: four modes of a 1.0 x 0.24 strip, dx = 40 nm\n");
    {
        auto eps = [](double x, double y) { return (x >= 0.48 - 1e-9 && x < 1.48 - 1e-9 && y >= 0.36 - 1e-9 && y < 0.60 - 1e-9) ? E1 : E2; };
        auto g = M::sample_grid(48, 24, 0.04, 0.04, false, eps);
        auto m = strip(g, 4); double worst = 0;
        for (size_t a = 0; a < m.size(); ++a)
            for (size_t b = 0; b < m.size(); ++b) if (a != b)
                worst = std::max(worst, std::fabs(M::cross_power(g, m[a], m[b])) / std::sqrt(M::cross_power(g, m[a], m[a]) * M::cross_power(g, m[b], m[b])));
        for (auto& x : m) std::printf("  n_eff %.8f  x-polarised fraction %.4f  residual %.1e\n", x.neff, x.fx, x.residual);
        check(m.size() == 4 && worst <= 1e-8, fmt("%.0f modes,", (double)m.size()) + fmt(" max |sum (E_i x H_j)_z| / sqrt(P_i P_j) = %.2e (<= 1e-8)", worst));
    }
    check(g_resid <= 1e-8, fmt("every 2-D mode: residual |A x - K2 x| / (|K2| |x|) <= 1e-8 (worst %.2e)", g_resid));
}

static void test_helpers() {
    std::printf("== G6 discrete dispersion helpers\n");
    const double k0 = K0, step = 1e-3;
    const double a = M::k0_fdtd(k0, step), b = M::beta_from_K2(k0 * k0, step);
    check(std::fabs(a - k0) / k0 <= 1e-6, fmt("k0_fdtd -> k0 at c dt = 1e-3: rel %.2e (<= 1e-6)", std::fabs(a - k0) / k0));
    check(std::fabs(b - k0) / k0 <= 1e-6, fmt("beta_from_K2 -> sqrt(K2) at dz = 1e-3: rel %.2e (<= 1e-6)", std::fabs(b - k0) / k0));
    const double cdt = 0.05, dz = 0.03;
    const double inv1 = 2 / cdt * std::asin(M::k0_fdtd(k0, cdt) * cdt / 2);
    const double bb = M::beta_from_K2(30.0, dz), inv2 = std::pow(2 / dz * std::sin(bb * dz / 2), 2);
    check(std::fabs(inv1 - k0) / k0 <= 1e-12, fmt("k0_fdtd inverts exactly: rel %.2e (<= 1e-12)", std::fabs(inv1 - k0) / k0));
    check(std::fabs(inv2 - 30.0) / 30.0 <= 1e-12, fmt("beta_from_K2 inverts exactly: rel %.2e (<= 1e-12)", std::fabs(inv2 - 30.0) / 30.0));
}

int main() {
    test_hqr();
    test_band();
    test_helpers();
    test_slab();
    test_2d();
    std::printf("summary: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
