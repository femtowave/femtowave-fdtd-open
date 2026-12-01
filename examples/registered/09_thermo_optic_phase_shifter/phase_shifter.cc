// Example 9: thermo-optic phase shifter -- dn_eff/dT of a silicon strip and the heater length x temperature for a pi
// phase shift (src/mode_solver.hpp, host only). Three independent routes to dn_eff/dT are compared (README.md).
// Writes CSV files for plot.py; exit 0 = every check fixed beforehand passed.
#include "mode_solver.hpp"

#include <chrono>
#include <cstdio>
#include <string>

namespace M = fdtd::mode;
static const double PI = 3.14159265358979323846;
static const double N_SI = 3.48, N_OX = 1.444, T = 0.22, LAM = 1.55, K0 = 2 * PI / 1.55;   // model inputs
static const double DNDT_SI = 1.8e-4, DNDT_OX = 1.0e-5;                                      // per kelvin, model inputs
static int nfail = 0;
static void check(bool ok, const std::string& s) { std::printf("  %s %s\n", ok ? "ok  " : "FAIL", s.c_str()); if (!ok) ++nfail; }
static std::string f(const char* fmt, double a, double b = 0, double c = 0, double d = 0) { char s[300]; std::snprintf(s, sizeof s, fmt, a, b, c, d); return s; }

// silicon weight along one axis: 1 inside, 1/2 exactly on the edge (within 1e-9 um), 0 outside (mean-permittivity rule)
static double wgt(double a, double w) { const double e = 1e-9; return a < w - e ? 1.0 : (a <= w + e ? 0.5 : 0.0); }
struct Geo { double W, Lx, Ly, h; };
// permittivity at (x, y) for a temperature rise dT (K)
static double eps_at(const Geo& G, double cx, double cy, double x, double y, double dT) {
    const double ns = N_SI + DNDT_SI * dT, no = N_OX + DNDT_OX * dT;
    const double w = wgt(std::fabs(x - cx), G.W / 2) * wgt(std::fabs(y - cy), T / 2);
    return no * no + (ns * ns - no * no) * w;
}
static double silicon_electric_energy(double weight, double field_squared) {
    return weight * (N_SI * N_SI) * field_squared;
}
static M::Grid2D grid(const Geo& G, double dT) {
    const int Nx = (int)std::lround(G.Lx / G.h), Ny = (int)std::lround(G.Ly / G.h);
    const double cx = 0.5 * Nx * G.h, cy = 0.5 * Ny * G.h;
    return M::sample_grid(Nx, Ny, G.h, G.h, false, [=](double x, double y) { return eps_at(G, cx, cy, x, y, dT); });
}
static std::vector<M::Mode2D> solve(const M::Grid2D& g) { M::ModeOptions o; o.nmodes = 4; return M::strip_modes(g, K0, o); }
static int pick(const std::vector<M::Mode2D>& m, bool te) { for (size_t i = 0; i < m.size(); ++i) if ((m[i].fx >= 0.5) == te) return (int)i; return -1; }

struct Result { double fd = 0, hf = 0, hf_wrong = 0, pert = 0, neff = 0, conf = 0, resid = 0; bool ok = false; };
// all three routes for the TE0 (te = true) or TM0 mode of geometry G
static Result analyse(const Geo& G, bool te, double dT_fd = 1.0) {
    Result r;
    const M::Grid2D g0 = grid(G, 0), gp = grid(G, dT_fd), gm = grid(G, -dT_fd);
    auto m0 = solve(g0), mp = solve(gp), mm = solve(gm);
    const int a = pick(m0, te), b = pick(mp, te), c = pick(mm, te);
    if (a < 0 || b < 0 || c < 0) return r;
    r.ok = true; r.neff = m0[a].neff;
    r.resid = std::max(m0[a].residual, std::max(mp[b].residual, mm[c].residual));
    // 1. central difference of re-solved eigenvalues
    r.fd = (mp[b].neff - mm[c].neff) / (2 * dT_fd);
    // 2. discrete Hellmann-Feynman: dK2/dT = w^T (dA/dT) x / (w^T x), left eigenvector w = R Q x
    const size_t N = (size_t)g0.Nx * g0.Ny; std::vector<double> x(2 * N), H, Ap, Am, w(2 * N);
    for (size_t k = 0; k < N; ++k) { x[2 * k] = m0[a].ex[k]; x[2 * k + 1] = m0[a].ey[k]; }
    const M::Grid2D gp1 = grid(G, 1.0), gm1 = grid(G, -1.0);   // operator derivative with a +-1 K step
    M::Ops(gp1, K0).applyA(x, Ap); M::Ops(gm1, K0).applyA(x, Am);
    M::Ops(g0, K0).applyQ(x, H);
    for (size_t k = 0; k < N; ++k) { w[2 * k] = H[2 * k + 1]; w[2 * k + 1] = -H[2 * k]; }
    double num = 0, den = 0, numw = 0, denw = 0;
    for (size_t k = 0; k < 2 * N; ++k) {
        const double dA = (Ap[k] - Am[k]) / 2.0;
        num += w[k] * dA; den += w[k] * x[k]; numw += x[k] * dA; denw += x[k] * x[k];
    }
    const double b0 = std::sqrt(m0[a].K2);
    r.hf = (num / den) / (2 * b0 * K0);          // dn = dK2 / (2 beta k0)
    r.hf_wrong = (numw / denw) / (2 * b0 * K0);  // reverse test: the right eigenvector used as the left one
    // 3. continuum perturbation integral: dn_eff/dT = (1/4) sum deps/dT |E|^2 dx dy, unit power, each component at its
    //    own position with its own permittivity derivative
    const int Nx = g0.Nx, Ny = g0.Ny; const double h = G.h, cx = 0.5 * Nx * h, cy = 0.5 * Ny * h;
    double s = 0, e_si = 0, e_all = 0;
    for (int i = 0; i < Nx; ++i)
        for (int j = 0; j < Ny; ++j) {
            const size_t k = (size_t)i * Ny + j;
            auto de = [&](double px, double py) { return (eps_at(G, cx, cy, px, py, 1) - eps_at(G, cx, cy, px, py, -1)) / 2; };
            const double ex2 = m0[a].ex[k] * m0[a].ex[k], ey2 = m0[a].ey[k] * m0[a].ey[k], ez2 = m0[a].ez_im[k] * m0[a].ez_im[k];
            s += de((i + 0.5) * h, j * h) * ex2 + de(i * h, (j + 0.5) * h) * ey2 + de(i * h, j * h) * ez2;
            // Partition each mixed sample using the constituent permittivity and the same sampled field.
            auto wsi = [&](double px, double py) { return wgt(std::fabs(px - cx), G.W / 2) * wgt(std::fabs(py - cy), T / 2); };
            const double ux = g0.ex[k] * ex2, uy = g0.ey[k] * ey2, uz = g0.ez[k] * ez2;
            e_all += ux + uy + uz;
            e_si += silicon_electric_energy(wsi((i + 0.5) * h, j * h), ex2)
                  + silicon_electric_energy(wsi(i * h, (j + 0.5) * h), ey2)
                  + silicon_electric_energy(wsi(i * h, j * h), ez2);
        }
    r.pert = 0.25 * s * h * h;
    r.conf = e_si / e_all;
    return r;
}

int main(int argc, char** argv) {
    const std::string out = argc > 1 ? argv[1] : ".";
    auto t0 = std::chrono::steady_clock::now();
    std::printf("== width sweep W = 0.40 .. 0.80 um, dx 10 nm, domain 2.0 x 2.6 um; dn/dT model inputs Si %.1e, SiO2 %.1e per K\n", DNDT_SI, DNDT_OX);
    const std::string sweep_path = out + "/sweep.csv";
    FILE* fs = std::fopen(sweep_path.c_str(), "w");
    if (!fs) {
        std::fprintf(stderr, "Cannot open %s for writing\n", sweep_path.c_str());
        return 2;
    }
    std::fprintf(fs, "# W_um, mode, n_eff, dneff_dT_central, dneff_dT_hellmann_feynman, dneff_dT_perturbation, Si energy share, Lpi_dTpi_um_K\n");
    // Detect an unwritable stream before starting the mode solves.
    if (std::fflush(fs) != 0 || std::ferror(fs)) {
        std::fclose(fs);
        std::fprintf(stderr, "Cannot write %s\n", sweep_path.c_str());
        return 2;
    }
    double w_res = 0, w_hf = 0, w_pert = 0, w_rev = 1e300;
    for (int k = 0; k <= 4; ++k) {
        const double W = 0.40 + 0.10 * k;
        for (int te = 1; te >= 0; --te) {
            Result r = analyse({W, 2.0, 2.6, 0.01}, te == 1);
            if (!r.ok) { std::printf("  W %.2f %s: mode not found\n", W, te ? "TE0" : "TM0"); ++nfail; continue; }
            const double ehf = std::fabs(r.hf - r.fd) / std::fabs(r.fd), ep = std::fabs(r.pert - r.fd) / std::fabs(r.fd);
            const double erev = std::fabs(r.hf_wrong - r.fd) / std::fabs(r.fd), lpi = LAM / (2 * r.fd);
            w_res = std::max(w_res, r.resid); w_hf = std::max(w_hf, ehf); w_pert = std::max(w_pert, ep); w_rev = std::min(w_rev, erev);
            std::fprintf(fs, "%.2f,%s,%.8f,%.8e,%.8e,%.8e,%.5f,%.3f\n", W, te ? "TE0" : "TM0", r.neff, r.fd, r.hf, r.pert, r.conf, lpi);
            std::printf("  W %.2f %s: n_eff %.5f  dn/dT %.4e /K (HF %+.1e, pert %+.2e rel)  Si share %.3f  L_pi*dT_pi %.1f um K\n",
                        W, te ? "TE0" : "TM0", r.neff, r.fd, (r.hf - r.fd) / r.fd, (r.pert - r.fd) / r.fd, r.conf, lpi);
        }
    }
    const bool sweep_error = std::ferror(fs) != 0;
    if (std::fclose(fs) != 0 || sweep_error) {
        std::fprintf(stderr, "Cannot write %s\n", sweep_path.c_str());
        return 2;
    }
    check(w_res <= 1e-8, f("T1 every residual <= 1e-8 (worst %.1e)", w_res));
    check(w_hf <= 1e-5, f("T2 Hellmann-Feynman vs central difference <= 1e-5 relative (worst %.2e)", w_hf));
    check(w_pert <= 0.02, f("T3 perturbation integral vs central difference <= 2 %% (worst %.3f %%)", 100 * w_pert));
    check(w_rev > 1e-5, f("reverse: right eigenvector as the left one fails T2 (smallest error %.2e, must exceed 1e-5)", w_rev));
    std::printf("== T4 linearity at W = 0.50 um, TE0: central difference with dT = +-20 K vs +-1 K\n");
    {
        Result a = analyse({0.50, 2.0, 2.6, 0.01}, true, 1.0), b = analyse({0.50, 2.0, 2.6, 0.01}, true, 20.0);
        const double d = std::fabs(b.fd - a.fd) / std::fabs(a.fd);
        check(d <= 1e-3, f("T4 relative difference %.2e (<= 1e-3): %.6e vs %.6e per K", d, b.fd, a.fd));
    }
    std::printf("== T5 grid at W = 0.50 um, TE0, domain 2.0 x 1.2 um: dx 20 vs 10 nm\n");
    {
        Result a = analyse({0.50, 2.0, 1.2, 0.02}, true), b = analyse({0.50, 2.0, 1.2, 0.01}, true);
        const double d = std::fabs(a.fd - b.fd) / std::fabs(b.fd);
        check(d <= 0.02, f("T5 relative difference %.3f %% (<= 2 %%): %.5e (20 nm) vs %.5e (10 nm) per K", 100 * d, a.fd, b.fd));
    }
    std::printf("wall time %.0f s; %s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
                nfail ? "SOME CHECKS FAILED" : "all checks passed");
    return nfail ? 1 : 0;
}
