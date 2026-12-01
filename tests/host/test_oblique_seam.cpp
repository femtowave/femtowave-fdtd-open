#include "oblique_core.cuh"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstring>
#include <vector>

using fdtd_scene_bloch::Pair;
using fdtd_scene_bloch::seam;
using Complex = std::complex<double>;

static Pair<double> pair(Complex z) { return {z.real(), z.imag()}; }
static Complex value(Pair<double> z) { return {z.re, z.im}; }

int main(int argc, char** argv) {
    const bool reverse = argc == 2 && std::strcmp(argv[1], "--reverse") == 0;
    double adjoint_error = 0, sign_error = 0;
    for (int n : {1, 2, 7}) {
        for (double angle : {0.0, 0.37, -0.61}) {
            const Complex phase = std::polar(1.0, reverse ? -angle : angle);
            std::vector<Complex> u(n), v(n);
            for (int j = 0; j < n; ++j) {
                u[j] = {0.4 + 0.3 * j, -0.9 + 0.07 * j * j};
                v[j] = {-0.8 + 0.03 * j * j, 0.5 - 0.4 * j};
            }
            Complex lhs{}, rhs{};
            for (int j = 0; j < n; ++j) {
                const Complex plus = j + 1 == n ? value(seam<true>(pair(v[0]), pair(phase))) : v[j + 1];
                const Complex minus = j == 0 ? value(seam<false>(pair(u[n - 1]), pair(phase))) : u[j - 1];
                lhs += std::conj(u[j]) * (plus - v[j]);
                rhs += std::conj(u[j] - minus) * v[j];
            }
            adjoint_error = std::max(adjoint_error, std::abs(lhs + rhs));

            // D+ and D- are still negative adjoints when both phase signs are
            // reversed. Compare the two physical ghost locations independently.
            const double k = angle / n;
            const Complex low = std::polar(1.0, k * (n - 0.5));
            const Complex high = std::polar(1.0, k * 0.5);
            const Complex e = value(seam<true>(pair(high), pair(phase)));
            const Complex h = value(seam<false>(pair(low), pair(phase)));
            sign_error = std::max(sign_error, std::abs(e - std::polar(1.0, k * (n + 0.5))));
            sign_error = std::max(sign_error, std::abs(h - std::polar(1.0, -k * 0.5)));
        }
    }
    const bool pass = adjoint_error <= 1e-12 && sign_error <= 1e-12;
    std::printf("[%s] Host seam adjoint error %.3e, signed ghost error %.3e (each <= 1e-12)\n",
                pass ? "OK" : "FAIL", adjoint_error, sign_error);
    return pass ? 0 : 1;
}
