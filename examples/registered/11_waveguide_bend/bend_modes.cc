// Example 11: waveguide bend -- the bend mode by conformal transformation and the straight-to-bend junction loss
// (src/mode_solver.hpp, host only). README.md states what is and is not modelled. Exit 0 = every check passed.
#include "mode_solver.hpp"

#include <chrono>
#include <cstdio>
#include <string>

namespace M = fdtd::mode;
static const double PI = 3.14159265358979323846;
static const double N_SI = 3.48, N_OX = 1.444, T = 0.22, W = 0.50, K0 = 2 * PI / 1.55;   // model inputs (README)
static int nfail = 0;
static void check(bool ok, const std::string& s) { std::printf("  %s %s\n", ok ? "ok  " : "FAIL", s.c_str()); if (!ok) ++nfail; }
static std::string f(const char* fmt, double a, double b = 0, double c = 0, double d = 0) { char s[300]; std::snprintf(s, sizeof s, fmt, a, b, c, d); return s; }

static double wgt(double a, double w) { const double e = 1e-9; return a < w - e ? 1.0 : (a <= w + e ? 0.5 : 0.0); }
// Bend of radius R (um) about a centre on the -x side, at x = cx - R: the conformal map turns the bend into a straight
// guide with eps_eq(x, y) = eps(x, y) (1 + (x - cx) / R)^2. R <= 0: straight.
static M::Grid2D grid(double R, double Lx, double Ly, double h) {
    const int Nx = (int)std::lround(Lx / h), Ny = (int)std::lround(Ly / h);
    const double cx = 0.5 * Nx * h, cy = 0.5 * Ny * h;
    return M::sample_grid(Nx, Ny, h, h, false, [=](double x, double y) {
        const double e = N_OX * N_OX + (N_SI * N_SI - N_OX * N_OX) * wgt(std::fabs(x - cx), W / 2) * wgt(std::fabs(y - cy), T / 2);
        const double s = R > 0 ? 1 + (x - cx) / R : 1.0;
        return e * s * s; });
}
static M::Mode2D te0(const M::Grid2D& g) {
    M::ModeOptions o; o.nmodes = 2; auto m = M::strip_modes(g, K0, o);
    for (auto& x : m) if (x.fx >= 0.5) return x;
    throw std::runtime_error("no TE-like mode");
}
// Junction efficiency between the straight mode a, displaced by s cells in x (+ = towards the outside of the bend), and
// the bend mode b: the overlap of the transverse E fields, (sum Ea.Eb)^2 / (sum |Ea|^2 sum |Eb|^2), which is bounded by 1.
// (Not the E x H power overlap: the conformal map scales eps only, so the bend mode's H belongs to the transformed frame
// and the power overlap is not bounded by 1 -- the first run of this example showed eta > 1 with it.)
static double eta(const M::Grid2D& g, const M::Mode2D& a, const M::Mode2D& b, int s = 0) {
    double ab = 0, aa = 0, bb = 0;
    for (int i = 0; i < g.Nx; ++i) {
        const int ia = i - s;
        for (int j = 0; j < g.Ny; ++j) {
            const size_t kb = (size_t)i * g.Ny + j;
            bb += b.ex[kb] * b.ex[kb] + b.ey[kb] * b.ey[kb];
            if (ia < 0 || ia >= g.Nx) continue;
            const size_t ka = (size_t)ia * g.Ny + j;
            ab += a.ex[ka] * b.ex[kb] + a.ey[ka] * b.ey[kb];
        }
    }
    for (size_t k = 0; k < a.ex.size(); ++k) aa += a.ex[k] * a.ex[k] + a.ey[k] * a.ey[k];
    return ab * ab / (aa * bb);
}
// the E x H power overlap C12 C21 / (P1 P2), reported only (its H is that of the transformed frame for the bend mode)
static double eta_power(const M::Mode2D& a, const M::Mode2D& b) {
    auto C = [&](const M::Mode2D& p, const M::Mode2D& q) { double t = 0; for (size_t k = 0; k < p.ex.size(); ++k) t += p.ex[k] * q.hy[k] - p.ey[k] * q.hx[k]; return t; };
    return C(a, b) * C(b, a) / (C(a, a) * C(b, b));
}
static double parity_y(const M::Grid2D& g, const M::Mode2D& m) {
    double big = 0, d = 0; for (double v : m.ex) big = std::max(big, std::fabs(v));
    for (int i = 0; i < g.Nx; ++i) for (int j = 1; j < g.Ny; ++j)
        d = std::max(d, std::fabs(m.ex[(size_t)i * g.Ny + j] - m.ex[(size_t)i * g.Ny + (g.Ny - j)]));
    return d / big;
}

static bool close_csv(FILE* stream, const std::string& path) {
    const bool write_error = std::ferror(stream) != 0;
    if (std::fclose(stream) != 0 || write_error) {
        std::fprintf(stderr, "Cannot write %s\n", path.c_str());
        return false;
    }
    return true;
}

int main(int argc, char** argv) {
    const std::string out = argc > 1 ? argv[1] : ".";
    auto t0 = std::chrono::steady_clock::now();
    const std::string sweep_path = out + "/bend_sweep.csv";
    FILE* fs = std::fopen(sweep_path.c_str(), "w");
    if (!fs) {
        std::fprintf(stderr, "Cannot open %s for writing\n", sweep_path.c_str());
        return 2;
    }
    std::fprintf(fs, "# R_um, n_eff (at the centreline radius), junction loss dB (E overlap), junction loss dB (E x H overlap), 1-eta (E overlap), mode centroid shift_nm (+ = outwards)\n");
    // Detect an unwritable stream before starting the mode solves.
    if (std::fflush(fs) != 0 || std::ferror(fs)) {
        std::fclose(fs);
        std::fprintf(stderr, "Cannot write %s\n", sweep_path.c_str());
        return 2;
    }
    const double h = 0.01, Lx = 2.0, Ly = 1.2;
    auto gs = grid(-1, Lx, Ly, h); auto ms = te0(gs);
    std::printf("== straight 0.50 x 0.22 um strip: TE0 n_eff %.6f (dx 10 nm, domain 2.0 x 1.2 um)\n", ms.neff);
    double wr = ms.residual, wpar = parity_y(gs, ms);
    std::printf("== bends, junction straight -> bend, centred: loss from the E overlap (gated) and the E x H overlap (reported)\n");
    const double Rs[5] = {3, 5, 10, 20, 50}; double one_minus[5];
    for (int k = 0; k < 5; ++k) {
        auto g = grid(Rs[k], Lx, Ly, h); auto m = te0(g); wr = std::max(wr, m.residual); wpar = std::max(wpar, parity_y(g, m));
        const double e0 = eta(g, ms, m); one_minus[k] = 1 - e0;
        const double ep = eta_power(ms, m);
        // centroid of |Ex|^2 of the bend mode, relative to the strip centre
        double sw = 0, sx = 0;
        for (int i = 0; i < g.Nx; ++i) for (int j = 0; j < g.Ny; ++j) { const double v = std::pow(m.ex[(size_t)i * g.Ny + j], 2); sw += v; sx += v * ((i + 0.5) * h - Lx / 2); }
        std::fprintf(fs, "%.1f,%.8f,%.6f,%.6f,%.6e,%.2f\n", Rs[k], m.neff, -10 * std::log10(e0), -10 * std::log10(ep), 1 - e0, 1e3 * sx / sw);
        std::printf("  R %4.0f um: n_eff %.6f  junction loss %.4f dB (E overlap), %.4f dB (E x H)  mode centroid %+.1f nm  wall %.0e\n",
                    Rs[k], m.neff, -10 * std::log10(e0), -10 * std::log10(ep), 1e3 * sx / sw, m.wall_fraction);
        if (k == 1) {
            const std::string fields_path = out + "/fields_R5.csv";
            FILE* ff = std::fopen(fields_path.c_str(), "w");
            if (!ff) {
                std::fprintf(stderr, "Cannot open %s for writing\n", fields_path.c_str());
                close_csv(fs, sweep_path);
                return 2;
            }
            std::fprintf(ff, "# i, j, Ex straight, Ex bend R = 5 um (unit power), at (i+1/2, j) dx, dx 10 nm\n");
            for (int i = 0; i < g.Nx; ++i) for (int j = 0; j < g.Ny; ++j) { const size_t q = (size_t)i * g.Ny + j; std::fprintf(ff, "%d,%d,%.6e,%.6e\n", i, j, ms.ex[q], m.ex[q]); }
            if (!close_csv(ff, fields_path)) {
                close_csv(fs, sweep_path);
                return 2;
            }
        }
    }
    if (!close_csv(fs, sweep_path)) return 2;
    check(wr <= 1e-8, f("B1 every residual <= 1e-8 (worst %.1e)", wr));
    check(wpar <= 1e-8, f("B4 Ex even in y at every radius, max mismatch %.1e (<= 1e-8)", wpar));
    {
        auto g = grid(1e6, Lx, Ly, h); auto m = te0(g);
        const double dn = std::fabs(m.neff - ms.neff), de = std::fabs(1 - eta(g, ms, m));
        check(dn <= 1e-6 && de <= 1e-6, f("B2 R = 1e6 um vs straight: |dn| = %.1e, |1 - eta| = %.1e (both <= 1e-6)", dn, de));
    }
    {
        const double slope = std::log(one_minus[4] / one_minus[3]) / std::log(Rs[4] / Rs[3]);
        check(slope >= -2.2 && slope <= -1.8, f("B3 junction loss ~ R^p between R = 20 and 50 um: p = %.3f (in [-2.2, -1.8])", slope));
    }
    {
        auto g1 = grid(5, 2.0, 1.2, h), g2 = grid(5, 3.0, 1.2, h); const double d = std::fabs(te0(g1).neff - te0(g2).neff);
        check(d <= 1e-4, f("B5 R = 5 um, domain 2.0 vs 3.0 um wide: |dn| = %.1e (<= 1e-4)", d));
        auto g3 = grid(3, 2.0, 1.2, h), g4 = grid(3, 3.0, 1.2, h); const double d3 = std::fabs(te0(g3).neff - te0(g4).neff);
        std::printf("  R = 3 um (reported, not gated): domain 2.0 vs 3.0 um wide changes n_eff by %.1e\n", d3);
    }
    {
        const double e1 = eta(gs, ms, ms, 1);
        check(e1 < 1 - 1e-6, f("reverse: the straight mode against itself shifted by one cell (10 nm): 1 - eta = %.2e (must exceed 1e-6)", 1 - e1));
    }
    std::printf("wall time %.0f s; %s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
                nfail ? "SOME CHECKS FAILED" : "all checks passed");
    return nfail ? 1 : 0;
}
