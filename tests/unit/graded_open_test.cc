// CPU unit test of src/graded_open.hpp (graded x, y, z of --scene openspace, step NU3).
// Host only: g++ -std=c++17 -ffp-contract=off -I src tests/unit/graded_open_test.cc  (run by .github/ci/grid_checks.sh)
//
// What it checks:
//   1. layout: N = 2 (C + m + q), q = ceil(radius / fine) + pad; the primal spacings are coarse / ramp / fine exactly
//      where they should be, mirror-symmetric about the centre E node c = N/2 + 1; every neighbour ratio <= the
//      requested one; positions: pE[c] = 0, exact mirror pairs (pE[c + j] == -pE[c - j], pH[c - 1 + j] == -pH[c - j]
//      as bit patterns), pE differences == primal, pH differences == dual (1e-12), the fine nodes at exactly j * fine
//      for a binary-exact fine spacing; the flux-box face widths sum to the box width (half nodes) and to the box width
//      plus one coarse cell (integer nodes, the full edge weight of the uniform rule).
//   2. guards: a normal layout passes; a block reaching the flux box, the TF/SF box or the CPML is refused with the
//      name of the structure; odd N, a too small N, ratio > 1.2, fine >= coarse are refused.
//   3. material fill (fill_maps_graded, the scene's graded fill):
//      a. with unit spacing tables built by the uniform formulas ((n - c) d, (n - c + 0.5) d) the voxels are exactly
//         those of the scene's old uniform fill (same index loops, same material_at arguments), radii including
//         samples exactly on the sphere;
//      b. the same with the tables of centred_positions() of a uniform unit-spacing axis (the graded code path);
//      c. graded: every map is mirror-symmetric per axis (index mirror E: n <-> N+2-n, H: n <-> N+1-n), and the sphere
//         volume from the Ex map (cell volume dH_x dE_y dE_z per sample) converges to 4/3 pi r^3 as the fine spacing
//         is halved (errors decrease; the finest within 1 %).
//   4. reverse tests: built with -DGRADED_OPEN_TEST_BUG_FILL the fill uses the uniform formula with the coarse spacing
//      on the graded indices (the scene's FDTD_NU_BUG_FILL): the volume check must fail; built with
//      -DFDTD_GRID_AXIS_BUG_DUAL (dual = primal) the dual-width check must fail. Either build must exit 1.
//   5. uniform grid: the flux-box / QSCA2 weights and the far-field areas and phase positions, written with the axis
//      entries, have the bits of the former scalar expressions (dx * dy, (I - ic + 0.5) * dx).
//   6. inner layout (open_inner_planes, the default since step NU3b): r 40 nm, 1 / 4 nm, pad 8, N 160 -> TF/SF at E node
//      35, flux box at 38 (3 fine cells outside the sphere); pad 6 refused ("must be >= 7"), pad 7 accepted (gap 2);
//      the fine-plane guards pass on that layout and name the structure when a plane is moved onto the ramp; the
//      coarse guards (CPML, QSCA2 at P+2) pass with C = 25 and refuse C = 5.
// Exit code: 0 pass, 1 fail.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include "graded_open.hpp"

static int g_fail = 0, g_n = 0;
static void check(bool ok, const std::string& what) {
    ++g_n;
    if (!ok) { ++g_fail; std::printf("  FAIL %s\n", what.c_str()); }
}
static bool same_bits(double a, double b) { return std::memcmp(&a, &b, sizeof a) == 0; }
static std::string S(double v) { char b[64]; std::snprintf(b, sizeof b, "%.6g", v); return b; }

#ifdef GRADED_OPEN_TEST_BUG_FILL
static const bool kBugFill = true;
#else
static const bool kBugFill = false;
#endif

struct Built { fdtd::GridAxis a; fdtd::OpenGrading g; std::vector<double> pE, pH; };
static Built build(int n, double r, double fine, double coarse, double ratio, int pad) {
    Built b;
    const std::vector<double> dH = fdtd::open_graded_primal(n, r, fine, coarse, ratio, pad, &b.g);
    b.a = fdtd::make_axis_from_primal(dH, coarse);
    fdtd::centred_positions(b.a, b.g.c, b.pE, b.pH);
    return b;
}

// ---- 1. layout ----
static void test_layout(int n, double r, double fine, double coarse, double ratio, int pad, bool binary_fine) {
    const std::string tag = "N " + std::to_string(n) + " r " + S(r * 1e9) + " fine " + S(fine * 1e9) + " coarse " + S(coarse * 1e9) +
                            " ratio " + S(ratio) + " pad " + std::to_string(pad);
    Built b = build(n, r, fine, coarse, ratio, pad);
    const fdtd::OpenGrading& g = b.g; const fdtd::GridAxis& a = b.a;
    check(g.n == n && g.c == n / 2 + 1 && n == 2 * (g.C + g.m + g.q), tag + ": N = 2 (C + m + q)");
    check(g.q == (int)std::ceil(r / fine - 1e-9) + pad, tag + ": q = ceil(r / fine) + pad");
    bool ok = true;
    for (int k = 1; k <= g.C; ++k) ok &= a.dH[k] == coarse && a.dH[n + 1 - k] == coarse;
    for (int k = g.C + g.m + 1; k <= g.C + g.m + 2 * g.q; ++k) ok &= a.dH[k] == fine;
    for (int j = 1; j <= g.m; ++j) ok &= a.dH[g.C + g.m + 1 - j] == fine * std::pow(ratio, j) && a.dH[g.C + g.m + 2 * g.q + j] == fine * std::pow(ratio, j);
    check(ok, tag + ": coarse | ramp | 2q fine | ramp | coarse at the expected intervals");
    ok = true;
    for (int j = 0; j <= g.c - 1; ++j) ok &= a.dH[g.c - 1 - j] == a.dH[g.c + j];
    check(ok, tag + ": primal spacings mirror-symmetric about the centre node");
    check(a.max_ratio() <= ratio * (1 + 1e-9), tag + ": neighbour ratio " + S(a.max_ratio()) + " <= " + S(ratio));
    ok = same_bits(b.pE[g.c], 0.0);
    for (int j = 1; j <= g.c - 1; ++j) ok &= same_bits(b.pE[g.c + j], -b.pE[g.c - j]) && same_bits(b.pH[g.c - 1 + j], -b.pH[g.c - j]);
    check(ok, tag + ": positions are exact mirror pairs (bit patterns)");
    double e1 = 0.0, e2 = 0.0;
    for (int k = 1; k <= n; ++k) e1 = std::max(e1, std::fabs((b.pE[k + 1] - b.pE[k]) - a.dH[k]));
    for (int k = 1; k <= n; ++k) e2 = std::max(e2, std::fabs((b.pH[k] - b.pH[k - 1]) - a.dE[k]));
    check(e1 <= 1e-12 * coarse, tag + ": pE differences == primal spacings (" + S(e1 / coarse) + ")");
    check(e2 <= 1e-12 * coarse, tag + ": pH differences == dual spacings (" + S(e2 / coarse) + ")");
    ok = true;
    for (int k = 1; k <= n + 1; ++k) ok &= std::fabs(a.dE[k] - 0.5 * (a.dH[k - 1] + a.dH[k])) <= 1e-15 * coarse;
    check(ok, tag + ": dual == mean of the neighbouring primal spacings");
    if (binary_fine) {
        ok = true;
        for (int j = -g.q; j <= g.q; ++j) ok &= b.pE[g.c + j] == j * fine;
        check(ok, tag + ": fine E nodes at exactly j * fine");
    }
    // flux box of the scene (PML 12: ntff = 18): the half-node widths sum to the box width
    const int ntff = 18;
    if (g.C >= ntff + 1) {   // a layout the scene accepts (the flux-box faces on coarse cells)
        double sh = 0.0, se = 0.0;
        for (int i = ntff; i <= n + 1 - ntff; ++i) sh += a.dH[i];
        for (int i = ntff; i <= n + 2 - ntff; ++i) se += a.dE[i];
        const double W = b.pE[n + 2 - ntff] - b.pE[ntff];
        check(std::fabs(sh - W) <= 1e-12 * W, tag + ": half-node face widths sum to the flux-box width");
        check(std::fabs(se - (W + coarse)) <= 1e-12 * W, tag + ": integer-node face widths sum to the width + one coarse cell");
    }
}

// ---- 2. guards and refusals ----
static bool throws(int n, double r, double fine, double coarse, double ratio, int pad, const char* pat) {
    try { fdtd::OpenGrading g; fdtd::open_graded_primal(n, r, fine, coarse, ratio, pad, &g); }
    catch (const std::exception& e) { return std::strstr(e.what(), pat) != nullptr; }
    return false;
}
static void test_guards() {
    const int P = 12, tfsf = P + 3, ntff = P + 6;
    Built b = build(160, 40e-9, 1e-9, 4e-9, std::pow(2.0, 0.25), 2);   // C = 80 - 42 - 7 = 31
    check(fdtd::check_open_guards(b.a, "x", fdtd::open_guards(160, P, tfsf, ntff, 14)).empty(), "guards: normal layout passes");
    Built s = build(2 * (42 + 7 + 18), 40e-9, 1e-9, 4e-9, std::pow(2.0, 0.25), 2);   // C = 18: the ramp starts at interval 19 = ntff + 1
    const std::string m1 = fdtd::check_open_guards(s.a, "x", fdtd::open_guards(s.g.n, P, tfsf, ntff, 0));
    check(m1.find("NTFF flux box") != std::string::npos, "guards: ramp at the flux box refused: " + m1.substr(0, 60));
    Built t = build(2 * (42 + 7 + 19), 40e-9, 1e-9, 4e-9, std::pow(2.0, 0.25), 2);   // C = 19 = ntff + 1: the smallest that passes
    check(fdtd::check_open_guards(t.a, "x", fdtd::open_guards(t.g.n, P, tfsf, ntff, 0)).empty(), "guards: C = ntff + 1 passes");
    Built u = build(2 * (42 + 7 + 14), 40e-9, 1e-9, 4e-9, std::pow(2.0, 0.25), 2);   // C = 14: the ramp starts at the TF/SF face
    const std::string m2 = fdtd::check_open_guards(u.a, "x", fdtd::open_guards(u.g.n, P, tfsf, ntff, 0));
    check(m2.find("TF/SF box") != std::string::npos, "guards: ramp at the TF/SF box refused: " + m2.substr(0, 60));
    std::vector<double> dH = b.a.dH;   // the scene's FDTD_NU_BUG_CPML: block moved to the start of the axis
    std::rotate(dH.begin() + 1, dH.begin() + b.g.C, dH.begin() + 161);
    const fdtd::GridAxis c = fdtd::make_axis_from_primal(dH, 4e-9);
    const std::string m3 = fdtd::check_open_guards(c, "x", fdtd::open_guards(160, P, tfsf, ntff, 0));
    check(m3.find("CPML (low end)") != std::string::npos, "guards: block in the CPML refused: " + m3.substr(0, 60));
    std::vector<double> pE, pH; bool thr = false;
    try { fdtd::centred_positions(c, 81, pE, pH); } catch (const std::exception&) { thr = true; }
    check(thr, "centred_positions refuses an asymmetric axis");
    check(throws(161, 40e-9, 1e-9, 4e-9, 1.2, 2, "even gridN"), "odd N refused");
    check(throws(2 * (42 + 7), 40e-9, 1e-9, 4e-9, std::pow(2.0, 0.25), 2, "too small"), "N without coarse cells refused");
    check(throws(200, 40e-9, 1e-9, 4e-9, 1.25, 2, "exceeds the limit 1.2"), "ratio 1.25 refused");
    check(throws(200, 40e-9, 4e-9, 4e-9, 1.2, 2, "must be smaller"), "fine == coarse refused");
    check(throws(200, 40e-9, 1e-9, 4e-9, 1.2, -1, "FDTD_NU_PAD"), "negative pad refused");
}

// ---- 6. inner layout ----
static void test_inner() {
    fdtd::OpenGrading g;
    const std::vector<double> dH = fdtd::open_graded_primal(160, 40e-9, 1e-9, 4e-9, 1.2, 8, &g);
    const fdtd::GridAxis a = fdtd::make_axis_from_primal(dH, 4e-9);
    int tf = 0, nt = 0;
    fdtd::open_inner_planes(g, 40e-9, tf, nt);
    check(g.C == 25 && g.m == 7 && g.q == 48, "inner: layout C 25, m 7, q 48 (got " + std::to_string(g.C) + " " + std::to_string(g.m) + " " + std::to_string(g.q) + ")");
    check(tf == 35 && nt == 38, "inner: TF/SF at 35, flux box at 38 (got " + std::to_string(tf) + " " + std::to_string(nt) + ")");
    check((g.c - nt) - 40 == 3, "inner: flux box 3 fine cells outside the sphere");
    check(fdtd::check_open_guards_fine(a, "x", fdtd::open_guards_inner_fine(160, tf, nt), g.fine).empty(), "inner: fine-plane guards pass");
    const std::string mf = fdtd::check_open_guards_fine(a, "x", fdtd::open_guards_inner_fine(160, tf - 3, nt), g.fine);
    check(mf.find("TF/SF box") != std::string::npos, "inner: a TF/SF plane on the ramp is refused: " + mf.substr(0, 60));
    check(fdtd::check_open_guards(a, "x", fdtd::open_guards_inner_coarse(160, 12, 14)).empty(), "inner: CPML and QSCA2 guards pass with C = 25");
    fdtd::OpenGrading g5; const std::vector<double> d5 = fdtd::open_graded_primal(120, 40e-9, 1e-9, 4e-9, 1.2, 8, &g5);
    const fdtd::GridAxis a5 = fdtd::make_axis_from_primal(d5, 4e-9);
    const std::string mc = fdtd::check_open_guards(a5, "x", fdtd::open_guards_inner_coarse(120, 12, 0));
    check(mc.find("CPML") != std::string::npos, "inner: C = 5 refused at the CPML: " + mc.substr(0, 60));
    bool thr6 = false, ok7 = true;
    try { fdtd::OpenGrading g6; fdtd::open_graded_primal(160, 40e-9, 1e-9, 4e-9, 1.2, 6, &g6); int x, y; fdtd::open_inner_planes(g6, 40e-9, x, y); }
    catch (const std::exception& e) { thr6 = std::strstr(e.what(), "must be >= 7") != nullptr; }
    try { fdtd::OpenGrading g7; fdtd::open_graded_primal(160, 40e-9, 1e-9, 4e-9, 1.2, 7, &g7); int x, y; fdtd::open_inner_planes(g7, 40e-9, x, y); }
    catch (const std::exception&) { ok7 = false; }
    check(thr6, "inner: pad 6 refused");
    check(ok7, "inner: pad 7 accepted");
}

// ---- 3. material fill ----
static size_t at3(size_t i, size_t k, size_t j, size_t D2, size_t D3) { return (i * (D2 + 1u) + k) * (D3 + 1u) + j; }
struct Maps { std::vector<unsigned char> ex, ez, ey; };
static Maps alloc(int N) {
    Maps m;
    m.ex.assign(((size_t)N + 1) * ((size_t)N + 2) * ((size_t)N + 2), 0);
    m.ez.assign(((size_t)N + 2) * ((size_t)N + 1) * ((size_t)N + 2), 0);
    m.ey.assign(((size_t)N + 2) * ((size_t)N + 2) * ((size_t)N + 1), 0);
    return m;
}
// the scene's old uniform fill (fill_material_maps, uniform branch), re-typed
static void old_fill(const fdtd::Geometry& geom, int N, double d, Maps& m) {
    const double ic = ((double)N + 2.0) / 2.0, kc = ic, jc = ic;
    for (int j = 1; j <= N + 1; ++j) for (int k = 1; k <= N + 1; ++k) for (int i = 1; i <= N; ++i)
        m.ex[at3(i, k, j, N + 1, N + 1)] = geom.material_at(((double)i - ic + 0.5) * d, ((double)k - kc) * d, ((double)j - jc) * d);
    for (int j = 1; j <= N + 1; ++j) for (int k = 1; k <= N; ++k) for (int i = 1; i <= N + 1; ++i)
        m.ez[at3(i, k, j, N, N + 1)] = geom.material_at(((double)i - ic) * d, ((double)k - kc + 0.5) * d, ((double)j - jc) * d);
    for (int j = 1; j <= N; ++j) for (int k = 1; k <= N + 1; ++k) for (int i = 1; i <= N + 1; ++i)
        m.ey[at3(i, k, j, N + 1, N)] = geom.material_at(((double)i - ic) * d, ((double)k - kc) * d, ((double)j - jc + 0.5) * d);
}
static void test_fill_uniform() {
    for (int N : {40, 64}) for (double r : {5.0, 9.5, 12.0, 15.0}) {
        fdtd::Geometry geom; geom.add_sphere(r, 2); if (r > 9.0) geom.add_sphere(0.5 * r, 1);
        Maps o = alloc(N), a = alloc(N), b = alloc(N);
        old_fill(geom, N, 1.0, o);
        const int c = N / 2 + 1;
        std::vector<double> E(N + 2), H(N + 2);
        for (int n = 0; n <= N + 1; ++n) { E[n] = ((double)n - (double)c) * 1.0; H[n] = ((double)n - (double)c + 0.5) * 1.0; }
        const fdtd::AxisTables T{E.data(), H.data(), 1.0, c};
        fdtd::fill_maps_graded(geom, T, T, T, N, N, N, a.ex.data(), a.ez.data(), a.ey.data());
        check(a.ex == o.ex && a.ez == o.ez && a.ey == o.ey, "fill with uniform-formula tables == old uniform fill, N " + std::to_string(N) + " r " + S(r));
        const fdtd::GridAxis ua = fdtd::make_uniform_axis(N, 1.0);
        std::vector<double> pE, pH; fdtd::centred_positions(ua, c, pE, pH);
        const fdtd::AxisTables U{pE.data(), pH.data(), 1.0, c};
        fdtd::fill_maps_graded(geom, U, U, U, N, N, N, b.ex.data(), b.ez.data(), b.ey.data());
        check(b.ex == o.ex && b.ez == o.ez && b.ey == o.ey, "fill with centred_positions of a uniform unit axis == old uniform fill, N " + std::to_string(N) + " r " + S(r));
    }
}
// volume error of the Ex map (cell volume dH_x dE_y dE_z) against 4/3 pi r^3; mirror symmetry of all three maps
static double fill_graded(double fine, double coarse, double ratio, int pad, double r, bool& sym) {
    const int q = fdtd::open_fine_halfwidth(r, fine, pad);
    const int m = (int)fdtd::grading_ramp(fine, coarse, ratio).size();
    const int N = 2 * (q + m + 20);
    Built b = build(N, r, fine, coarse, ratio, pad);
    fdtd::Geometry geom; geom.add_sphere(r, 2);
    Maps mp = alloc(N);
    const fdtd::AxisTables T{b.pE.data(), b.pH.data(), coarse, b.g.c};
    fdtd::fill_maps_graded(geom, T, T, T, N, N, N, mp.ex.data(), mp.ez.data(), mp.ey.data(), kBugFill);
    double V = 0.0;
    for (int j = 1; j <= N + 1; ++j) for (int k = 1; k <= N + 1; ++k) for (int i = 1; i <= N; ++i)
        if (mp.ex[at3(i, k, j, N + 1, N + 1)]) V += b.a.dH[i] * b.a.dE[j] * b.a.dE[k];
    sym = true;   // E: n <-> N+2-n, H: n <-> N+1-n
    for (int j = 1; j <= N + 1; ++j) for (int k = 1; k <= N + 1; ++k) for (int i = 1; i <= N; ++i) {
        const unsigned char v = mp.ex[at3(i, k, j, N + 1, N + 1)];
        sym &= v == mp.ex[at3(N + 1 - i, k, j, N + 1, N + 1)] && v == mp.ex[at3(i, N + 2 - k, j, N + 1, N + 1)] && v == mp.ex[at3(i, k, N + 2 - j, N + 1, N + 1)];
    }
    for (int j = 1; j <= N + 1; ++j) for (int k = 1; k <= N; ++k) for (int i = 1; i <= N + 1; ++i) {
        const unsigned char v = mp.ez[at3(i, k, j, N, N + 1)];
        sym &= v == mp.ez[at3(N + 2 - i, k, j, N, N + 1)] && v == mp.ez[at3(i, N + 1 - k, j, N, N + 1)] && v == mp.ez[at3(i, k, N + 2 - j, N, N + 1)];
    }
    for (int j = 1; j <= N; ++j) for (int k = 1; k <= N + 1; ++k) for (int i = 1; i <= N + 1; ++i) {
        const unsigned char v = mp.ey[at3(i, k, j, N + 1, N)];
        sym &= v == mp.ey[at3(N + 2 - i, k, j, N + 1, N)] && v == mp.ey[at3(i, N + 2 - k, j, N + 1, N)] && v == mp.ey[at3(i, k, N + 1 - j, N + 1, N)];
    }
    const double V0 = 4.0 / 3.0 * 3.14159265358979323846 * r * r * r;
    return V / V0 - 1.0;
}
static void test_fill_graded() {
    const double r = 20e-9, coarse = 8e-9;
    double e[3]; bool s[3];
    const double fines[3] = {2e-9, 1e-9, 0.5e-9};
    for (int l = 0; l < 3; ++l) {
        e[l] = fill_graded(fines[l], coarse, 1.2, 2, r, s[l]);
        check(s[l], "graded fill mirror-symmetric per axis (Ex, Ez, Ey), fine " + S(fines[l] * 1e9) + " nm");
    }
    std::printf("  graded sphere r 20 nm, coarse 8 nm: volume error of the Ex map %.3e %.3e %.3e (fine 2, 1, 0.5 nm)\n", e[0], e[1], e[2]);
    check(std::fabs(e[1]) < std::fabs(e[0]) && std::fabs(e[2]) < std::fabs(e[1]), "graded sphere volume error decreases with the fine spacing");
    check(std::fabs(e[2]) < 0.01, "graded sphere volume within 1 % at fine 0.5 nm (" + S(e[2]) + ")");
}

// ---- 5. uniform grid: the host expressions of the flux box / QSCA2 / far field that now read the axis keep their bits ----
static void test_uniform_exprs() {
    bool ok = true;
    unsigned long long seed = 12345;
    auto rnd = [&]() { seed = seed * 6364136223846793005ULL + 1442695040888963407ULL; return (double)(seed >> 11) / 9007199254740992.0 - 0.5; };
    for (double d : {1.0e-9, 0.37e-9, 2.0e-9, 4.1e-9}) {
        const fdtd::GridAxis a = fdtd::make_uniform_axis(140, d);
        const double ic = (140.0 + 2.0) / 2.0;
        for (int t = 0; t < 2000; ++t) {
            const int I = 1 + t % 141, K = 1 + (t * 7) % 141;
            const double v = rnd() * 1e3, s = (t % 3 == 0) ? 0.5 : 1.0;
            // finalize_flux_and_c4 / ScatteredFluxBox::report: (s) * dx * dy * 0.5 * v  ->  (s) * wH[I] * wE[K] * 0.5 * v
            const double o1 = s * d * d * 0.5 * v, n1 = s * a.dH[I] * a.dE[K] * 0.5 * v;
            // far field: (s) * (dx * dy) and the phase argument ((double)I - ic + 0.5) * dx * rh
            const double dA = d * d, o2 = s * dA, n2 = s * (a.dH[I] * a.dE[K]);
            const double rh = rnd(), YD = (double)I - ic + 0.5;
            const double o3 = (YD) * d * rh, n3 = (((double)I - ic + 0.5) * d) * rh;
            ok &= same_bits(o1, n1) && same_bits(o2, n2) && same_bits(o3, n3);
        }
    }
    check(ok, "uniform grid: face weights, far-field areas and phase positions bit-identical to the former scalar expressions");
}

int main() {
    std::printf("graded_open unit test (src/graded_open.hpp)\n");
    test_uniform_exprs();
    test_layout(160, 40e-9, 1e-9, 4e-9, std::pow(2.0, 0.25), 2, false);
    test_layout(260, 40e-9, 0.5e-9, 4e-9, 1.2, 0, false);
    test_layout(96, 20e-9, 1.0 / 1073741824.0, 8.0 / 1073741824.0, std::pow(2.0, 0.25), 3, true);   // binary-exact fine spacing
    test_layout(200, 13.3e-9, 0.7e-9, 5.1e-9, 1.1, 1, false);
    test_guards();
    test_inner();
    test_fill_uniform();
    test_fill_graded();
#if defined(GRADED_OPEN_TEST_BUG_FILL) || defined(FDTD_GRID_AXIS_BUG_DUAL)
    std::printf("  (built with a reverse-test hook: failures are expected)\n");
#endif
    std::printf("%d checks, %d failed\n", g_n, g_fail);
    return g_fail ? 1 : 0;
}
