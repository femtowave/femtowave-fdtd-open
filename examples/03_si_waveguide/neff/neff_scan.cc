// n_eff of the Example 3 strips (0.22 um silicon, n 3.48, in silica 1.444) with src/mode_solver.hpp, host only.
// Build: g++ -O2 -std=c++17 -Isrc examples/03_si_waveguide/neff/neff_scan.cc -o neff_scan
// Run:   neff_scan WIDTH_UM DX_UM NLAMBDA LAMBDA0 LAMBDA1 LX_UM LY_UM   (prints lambda, then n_eff fx wall per mode)
#include "mode_solver.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
namespace M = fdtd::mode;
int main(int argc, char** argv) {
    const double PI = 3.14159265358979323846, n1 = 3.48, n2 = 1.444;
    const double w = atof(argv[1]), h = 0.22, dx = atof(argv[2]);
    const int nl = atoi(argv[3]); const double l0 = atof(argv[4]), l1 = atof(argv[5]);
    const double Lx = atof(argv[6]), Ly = atof(argv[7]); const int Nx = (int)(Lx / dx + 0.5), Ny = (int)(Ly / dx + 0.5);
    auto eps = [&](double x, double y) { return (std::fabs(x - Lx / 2) < w / 2 - 1e-9 && std::fabs(y - Ly / 2) < h / 2 - 1e-9) ? n1 * n1 : n2 * n2; };
    auto g = M::sample_grid(Nx, Ny, dx, dx, false, eps);
    for (int k = 0; k < nl; ++k) {
        const double lam = nl > 1 ? l0 + (l1 - l0) * k / (nl - 1) : l0;
        M::ModeOptions o; o.nmodes = 4;
        auto m = M::strip_modes(g, 2 * PI / lam, o);
        std::printf("%.4f", lam);
        for (auto& q : m) std::printf("  %.6f fx%.3f wall%.3f", q.neff, q.fx, q.wall_fraction);
        std::printf("\n"); std::fflush(stdout);
    }
}
