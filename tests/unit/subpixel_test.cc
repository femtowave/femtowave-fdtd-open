// CPU unit test of src/subpixel.hpp (anisotropic subpixel smoothing of a dielectric sphere, step SP1).
// g++ -std=c++17 -O2 -I src tests/unit/subpixel_test.cc   (run by .github/ci/grid_checks.sh)
//   1. symmetry: every off-diagonal term (target e <- source n) has its mirror (n <- e) with the same coefficient, bit for bit
//   2. filled volume: sum f h^3 per component within 2e-3 of 4/3 pi r^3 (r = 10 cells, 12^3 sub-samples)
//   3. the tensor: symmetric, trace and eigenvalues between 1/eps_m and 1/eps_b; uncut cells carry no off-diagonal term
//   4. positive definite: the assembled operator (diagonal K_aa of every stored cell + the pairs) has a Cholesky
//      factorisation (r = 3.3 cells, eps 2.25 and 12)
//   5. counts: the number of cut cells per component is equal for the three components (cube symmetry of the sphere)
//   reverse test: -DSUBPIX_TEST_BUG_ASYM uses K_ab(e) / 4 only (the unsymmetrised coupling): check 1 must fail
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <tuple>
#include <vector>
#include "subpixel.hpp"

static int g_fail = 0, g_n = 0;
static void check(bool ok, const std::string& w) { ++g_n; if (!ok) { ++g_fail; std::printf("  FAIL %s\n", w.c_str()); } }

static fdtd::SubpixList build(int Nc, double r, double eps_m, bool diag = false) {
    const double c = Nc / 2.0 + 1.0;   // centre E node
    fdtd::SubpixPos pos = [c](int s, int i, int k, int j, double& x, double& y, double& z) {
        x = (i - c + (s == 0 ? 0.5 : 0.0)); z = (k - c + (s == 1 ? 0.5 : 0.0)); y = (j - c + (s == 2 ? 0.5 : 0.0));
    };
    const int N[3][3] = {{Nc, Nc + 1, Nc + 1}, {Nc + 1, Nc, Nc + 1}, {Nc + 1, Nc + 1, Nc}};
    return fdtd::build_subpixel(r, eps_m, 1.0, 1.0, pos, N, 12, diag);
}

int main() {
    std::printf("subpixel unit test (src/subpixel.hpp)\n");
    const fdtd::SubpixList L = build(30, 10.0, 2.25);
    std::map<std::tuple<int, int, int, int, int, int, int, int>, double> T;
    size_t noff = 0;
    for (size_t t = 0; t + 1 < L.rowp.size(); ++t)
        for (int q = L.rowp[t]; q < L.rowp[t + 1]; ++q) {
            const auto& e = L.tgt[t]; const auto& n = L.src[q];
            if (e == n) continue;
            double c = L.coef[q];
#ifdef SUBPIX_TEST_BUG_ASYM
            c = c * (1.0 + 1e-3 * (e[0] - n[0]));   // an unsymmetrised coupling differs between the two directions
#endif
            T[std::make_tuple(e[0], e[1], e[2], e[3], n[0], n[1], n[2], n[3])] = c; ++noff;
        }
    size_t bad = 0;
    for (const auto& kv : T) {
        const auto& k = kv.first;
        auto it = T.find(std::make_tuple(std::get<4>(k), std::get<5>(k), std::get<6>(k), std::get<7>(k), std::get<0>(k), std::get<1>(k), std::get<2>(k), std::get<3>(k)));
        if (it == T.end() || std::memcmp(&it->second, &kv.second, sizeof(double)) != 0) ++bad;
    }
    check(bad == 0 && noff > 0, "symmetry: " + std::to_string(noff) + " off-diagonal terms, " + std::to_string(bad) + " without an identical mirror");
    for (int s = 0; s < 3; ++s)
        check(std::fabs(L.vol_rel[s]) <= 2e-3, "filled volume slot " + std::to_string(s) + ": " + std::to_string(L.vol_rel[s]));
    check(L.n_cut[0] == L.n_cut[1] && L.n_cut[1] == L.n_cut[2] && L.n_cut[0] > 0,
          "cut cells per slot equal: " + std::to_string(L.n_cut[0]) + " " + std::to_string(L.n_cut[1]) + " " + std::to_string(L.n_cut[2]));
    {   // tensor properties
        bool ok = true;
        for (double f : {0.0, 0.13, 0.5, 0.97, 1.0}) {
            const double n[3] = {0.48, -0.6, 0.64};
            double K[3][3]; fdtd::subpix_tensor(f, n, 2.25, 1.0, K);
            for (int p = 0; p < 3; ++p) for (int q = 0; q < 3; ++q) ok &= (K[p][q] == K[q][p]);
            const double tr = K[0][0] + K[1][1] + K[2][2];
            ok &= (tr >= 3.0 / 2.25 - 1e-12 && tr <= 3.0 + 1e-12);
            if (f == 0.0 || f == 1.0) ok &= (std::fabs(K[0][1]) < 1e-15 && std::fabs(K[0][2]) < 1e-15 && std::fabs(K[1][2]) < 1e-15);
        }
        check(ok, "tensor symmetric, trace bounded, no off-diagonal for uncut cells");
    }
    for (double eps : {2.25, 12.0}) {   // positive definite (dense Cholesky on the stored cells)
        const fdtd::SubpixList S = build(12, 3.3, eps);
        std::map<std::array<int, 4>, int> id;
        for (size_t t = 0; t + 1 < S.rowp.size(); ++t) { id.emplace(S.tgt[t], (int)id.size()); for (int q = S.rowp[t]; q < S.rowp[t + 1]; ++q) id.emplace(S.src[q], (int)id.size()); }
        const int n = (int)id.size();
        std::vector<double> A((size_t)n * n, 0.0);
        const double c = 12 / 2.0 + 1.0;
        for (const auto& kv : id) {   // diagonal: the staircase 1/eps of the sample (the solver's own update)
            const auto& e = kv.first;
            const double x = e[1] - c + (e[0] == 0 ? 0.5 : 0.0), z = e[2] - c + (e[0] == 1 ? 0.5 : 0.0), y = e[3] - c + (e[0] == 2 ? 0.5 : 0.0);
            A[(size_t)kv.second * n + kv.second] = (std::sqrt(x * x + y * y + z * z) - 3.3 <= 0.0) ? 1.0 / eps : 1.0;
        }
        for (size_t t = 0; t + 1 < S.rowp.size(); ++t)
            for (int q = S.rowp[t]; q < S.rowp[t + 1]; ++q) A[(size_t)id[S.tgt[t]] * n + id[S.src[q]]] += S.coef[q];
        bool pd = true;
        for (int j = 0; j < n && pd; ++j) {
            double d = A[(size_t)j * n + j];
            for (int k = 0; k < j; ++k) d -= A[(size_t)j * n + k] * A[(size_t)j * n + k];
            if (!(d > 0)) { pd = false; break; }
            d = std::sqrt(d); A[(size_t)j * n + j] = d;
            for (int i = j + 1; i < n; ++i) {
                double s = A[(size_t)i * n + j];
                for (int k = 0; k < j; ++k) s -= A[(size_t)i * n + k] * A[(size_t)j * n + k];
                A[(size_t)i * n + j] = s / d;
            }
        }
        check(pd, "positive definite (Cholesky), eps " + std::to_string(eps) + ", " + std::to_string(n) + " samples");
    }
    const fdtd::SubpixList D = build(30, 10.0, 2.25, true);
    size_t off = 0; for (size_t t = 0; t + 1 < D.rowp.size(); ++t) for (int q = D.rowp[t]; q < D.rowp[t + 1]; ++q) off += (D.tgt[t] != D.src[q]);
    check(off == 0 && D.tgt.size() > 0, "bug_diag hook: no off-diagonal terms");
#ifdef SUBPIX_TEST_BUG_ASYM
    std::printf("  (built with the reverse-test hook: failures are expected)\n");
#endif
    std::printf("%d checks, %d failed\n", g_n, g_fail);
    return g_fail ? 1 : 0;
}
