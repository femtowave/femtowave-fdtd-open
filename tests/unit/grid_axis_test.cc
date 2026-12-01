// CPU unit test of src/grid_axis.hpp (per-axis spacing; graded z of --scene pbc, steps NU1/NU2).
// Host only: g++ -std=c++17 -ffp-contract=off -I src tests/unit/grid_axis_test.cc  (run by .github/ci/grid_checks.sh)
//
// What it checks:
//   1. uniform axis == the old scalar, bit for bit: every primal / dual spacing, the positions against the old
//      formulas (k - 0.5) d and k d, the smallest spacing, and the host expressions of src/scene_pbc.cu that now read
//      the axis (den_hz / den_ez with a float or double kappa, the 1-D line coefficients, the time step), each
//      evaluated both ways and compared as bit patterns, in double and in float storage.
//   2. graded axis: the sum of the primal spacings equals the axis length (positions), every dual spacing is the mean
//      of its two neighbouring primal spacings and the distance of its two H nodes, the neighbour ratio stays below
//      the requested one, the ramp ends one ratio below the coarse spacing, the refined block sits where it was put,
//      its fine E nodes have primal and dual spacing exactly `fine` and exact positions, the smallest spacing is `fine`.
//   3. refusals: ratio > 1.2, ratio <= 1, fine >= coarse, a block that does not fit; the guards name the CPML, a
//      monitor, ... when the grading overlaps them and pass when it does not.
//   4. reverse test: the whole program built with -DFDTD_GRID_AXIS_BUG_DUAL (dual spacing = primal spacing) must exit 1.
// Exit code: 0 pass, 1 fail.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "grid_axis.hpp"

static int g_fail = 0, g_n = 0;
static void check(bool ok, const std::string &what) {
    ++g_n;
    if (!ok) { ++g_fail; std::printf("  FAIL %s\n", what.c_str()); }
}
template <class T> static bool same_bits(T a, T b) { return std::memcmp(&a, &b, sizeof(T)) == 0; }

// The host expressions of src/scene_pbc.cu, with the spacing passed in (old: the scalar; new: the axis entry).
template <class R, class K> static R den_kappa(K kappa, double d) { return R(1.0 / (kappa * d)); }
template <class R> static R den_plain(double d) { return R(1.0 / d); }
template <class R> static R cb_line(double dt, double epso, double d) { return R(dt / (epso * d)); }
static double dt_cfl(double dx, double dz, double dy) {
    const double c = 2.99792458e8;
    return 0.99 / (c * std::sqrt(1.0 / (dx * dx) + 1.0 / (dz * dz) + 1.0 / (dy * dy)));
}

template <class R> static void uniform_exprs(const fdtd::GridAxis &a, double d, const char *tag) {
    const double epso = 8.854187817e-12, muo = 4.0 * 3.14159265358979323846 * 1.0e-7, dt = dt_cfl(d, d, d);
    bool ok = true;
    for (int k = 1; k <= a.n; ++k) {
        const R kf = R(1.0 + 14.0 * std::pow(double(k % 13) / 12.0, 3));   // a CPML-like kappa in storage precision
        ok &= same_bits(den_kappa<R>(kf, a.dH[k]), den_kappa<R>(kf, d)) && same_bits(den_kappa<R>(kf, a.dE[k]), den_kappa<R>(kf, d));
        ok &= same_bits(den_plain<R>(a.dH[k]), den_plain<R>(d)) && same_bits(den_plain<R>(a.dE[k]), den_plain<R>(d));
        ok &= same_bits(cb_line<R>(dt, epso, a.dE[k]), cb_line<R>(dt, epso, d)) && same_bits(cb_line<R>(dt, muo, a.dH[k]), cb_line<R>(dt, muo, d));
    }
    check(ok, std::string("uniform ") + tag + ": den_hz, den_ez (with kappa), line cb / db bit-identical to the scalar form");
}

static void test_uniform() {
    const double ds[] = {40.0 * 1.0e-9, 20.0 * 1.0e-9, 1.0 * 1.0e-9, 16.0 * 1.0e-9, 7.3 * 1.0e-9, 0.1 * 1.0e-9};
    for (double d : ds) {
        for (int n : {1, 7, 150, 1003}) {
            const fdtd::GridAxis a = fdtd::make_uniform_axis(n, d);
            bool ok = !a.graded && a.n == n && same_bits(a.coarse, d) && int(a.dH.size()) == n + 2 && int(a.dE.size()) == n + 2;
            for (int k = 0; k <= n + 1; ++k) {
                ok &= same_bits(a.dH[k], d) && same_bits(a.dE[k], d);
                ok &= same_bits(a.zE[k], (double(k) - 0.5) * d) && same_bits(a.zH[k], double(k) * d);
            }
            ok &= same_bits(a.min_spacing(), d) && a.max_ratio() == 1.0 && same_bits(a.length(), double(n) * d);
            const double dzmin = a.graded ? a.min_spacing() : d;
            ok &= same_bits(dt_cfl(d * 0.7, dzmin, d * 1.3), dt_cfl(d * 0.7, d, d * 1.3));
            char b[96]; std::snprintf(b, sizeof(b), "uniform axis d = %.3g nm, n = %d: every entry is the scalar (bits)", d * 1e9, n);
            check(ok, b);
            if (n == 150) { uniform_exprs<float>(a, d, "float"); uniform_exprs<double>(a, d, "double"); }
        }
    }
    check(fdtd::check_axis_guards(fdtd::make_uniform_axis(50, 1e-9), {{"CPML (low z)", 0, 50}}).empty(), "uniform axis passes every guard");
}

struct Built { fdtd::GridAxis a; int a0, m, F; };
static Built build(int n, int a0, int F, double fine, double coarse, double ratio) {
    const std::vector<double> s = fdtd::grading_ramp(fine, coarse, ratio);
    return {fdtd::make_axis_from_primal(fdtd::graded_block_primal(n, a0, F, fine, coarse, s), coarse), a0, int(s.size()), F};
}

static void test_graded(double fine, double coarse, double ratio, int expect_m) {
    const int n = 300, a0 = 60, F = 14;
    const Built B = build(n, a0, F, fine, coarse, ratio);
    const fdtd::GridAxis &a = B.a;
    char tag[96]; std::snprintf(tag, sizeof(tag), "graded %.3g/%.3g nm r %.6f", fine * 1e9, coarse * 1e9, ratio);
    const std::string t = tag;
    check(a.graded && a.n == n, t + ": graded, n");
    if (expect_m >= 0) check(B.m == expect_m, t + ": ramp length " + std::to_string(B.m) + " (expected " + std::to_string(expect_m) + ")");
    // the ramp is geometric and ends one ratio (at most) below coarse
    bool ok = true;
    for (int j = 0; j < B.m; ++j) ok &= std::fabs(a.dH[a0 + B.m - 1 - j] / (fine * std::pow(ratio, j + 1)) - 1.0) < 1e-12;
    check(ok, t + ": ramp s_j = fine * r^j");
    check(coarse / a.dH[a0] <= ratio * (1 + 1e-9) && coarse / a.dH[a0] > 1.0, t + ": last ramp step to coarse <= r");
    // lengths and positions
    double sum = 0.0; for (int k = 1; k <= n; ++k) sum += a.dH[k];
    const double L = a.zE[n + 1] - a.zE[1];
    check(std::fabs(sum - L) <= 1e-12 * L && std::fabs(a.length() - L) <= 1e-12 * L, t + ": sum of primal spacings == z length");
    double expect = double(n) * coarse;   // the coarse cells it replaces: n - (2m + F + 1) coarse + ramps + fine
    expect = double(n - 2 * B.m - F - 1) * coarse + double(F + 1) * fine;
    for (int j = 0; j < B.m; ++j) expect += 2.0 * fine * std::pow(ratio, j + 1);
    check(std::fabs(L - expect) <= 1e-12 * L, t + ": length == coarse part + ramps + fine block (closed form)");
    // dual spacing = mean of neighbours = H-node distance; H nodes midway between E nodes
    ok = true; bool ok2 = true, ok3 = true;
    for (int k = 1; k <= n + 1; ++k) {
        ok &= a.dE[k] == 0.5 * (a.dH[k - 1] + a.dH[k]);
        ok2 &= std::fabs(a.dE[k] - (a.zH[k] - a.zH[k - 1])) <= 1e-12 * coarse;
    }
    for (int k = 0; k <= n; ++k) ok3 &= std::fabs(a.zH[k] - 0.5 * (a.zE[k] + a.zE[k + 1])) <= 1e-12 * coarse;
    check(ok, t + ": dual spacing == mean of the two neighbouring primal spacings");
    check(ok2, t + ": dual spacing == distance of the two H nodes");
    check(ok3, t + ": H nodes midway between E nodes");
    // ratio limit, smallest spacing
    check(a.max_ratio() <= ratio * (1 + 1e-9), t + ": neighbour ratio <= r (" + std::to_string(a.max_ratio()) + ")");
    check(a.min_spacing() == fine, t + ": smallest spacing == fine");
    // refined block: F fine E nodes a0+m+1 .. a0+m+F with primal and dual spacing exactly fine, at exact positions
    const int f0 = a0 + B.m + 1, f1 = a0 + B.m + F;
    ok = true;
    for (int k = f0; k <= f1; ++k) ok &= a.dE[k] == fine && a.dH[k] == fine && a.dH[k - 1] == fine;
    check(ok, t + ": fine E nodes have primal and dual spacing exactly fine");
    ok = true;
    for (int k = f0; k <= f1; ++k) ok &= std::fabs((a.zE[k] - a.zE[f0]) - double(k - f0) * fine) <= 1e-9 * fine;
    check(ok, t + ": fine E nodes at zE[f0] + (k - f0) fine");
    check(std::fabs((a.zH[f1] - a.zH[f0 - 1]) - double(F) * fine) <= 1e-9 * fine, t + ": the fine block's H-node span is F fine cells");
    // everything outside the block is coarse, bit for bit
    ok = true;
    for (int k = 0; k < a0; ++k) ok &= a.dH[k] == coarse && (k == 0 || a.dE[k] == coarse);
    for (int k = a0 + 2 * B.m + F + 1; k <= n + 1; ++k) ok &= a.dH[k] == coarse && (k == a0 + 2 * B.m + F + 1 || a.dE[k] == coarse);
    check(ok, t + ": outside the block every spacing is the coarse one");
    // guards: the block's own intervals are flagged, the coarse part is not
    check(fdtd::check_axis_guards(a, {{"CPML (low z)", 0, a0 - 1}, {"CPML (high z)", a0 + 2 * B.m + F + 1, n + 1}}).empty(), t + ": guards pass outside the block");
    const std::string m1 = fdtd::check_axis_guards(a, {{"CPML (low z)", 0, a0}});
    check(m1.find("CPML (low z)") != std::string::npos, t + ": a guard reaching the block is refused and named (" + m1.substr(0, 40) + ")");
    const std::string m2 = fdtd::check_axis_guards(a, {{"CPML (low z)", 0, 10}, {"reflection monitor", a0 + B.m + 3, a0 + B.m + 5}});
    check(m2.find("reflection monitor") != std::string::npos, t + ": the first violated guard is named");
}

template <class F> static bool throws(F f) { try { f(); } catch (const std::exception &) { return true; } return false; }

static void test_refusals() {
    check(throws([] { fdtd::grading_ramp(2e-9, 16e-9, 1.21); }), "ratio 1.21 refused");
    check(throws([] { fdtd::grading_ramp(2e-9, 16e-9, 1.5); }), "ratio 1.5 refused");
    check(!throws([] { fdtd::grading_ramp(2e-9, 16e-9, 1.2); }), "ratio 1.2 accepted");
    check(throws([] { fdtd::grading_ramp(2e-9, 16e-9, 1.0); }), "ratio 1.0 refused");
    check(throws([] { fdtd::grading_ramp(16e-9, 16e-9, 1.2); }), "fine == coarse refused");
    check(throws([] { fdtd::grading_ramp(20e-9, 16e-9, 1.2); }), "fine > coarse refused");
    check(throws([] { fdtd::grading_ramp(0.0, 16e-9, 1.2); }), "fine = 0 refused");
    check(throws([] { build(40, 30, 10, 2e-9, 16e-9, 1.2); }), "a block that does not fit is refused");
    check(throws([] { std::vector<double> d(10, 1e-9); d[0] = 2e-9; fdtd::make_axis_from_primal(d, 1e-9); }), "non-coarse outer spacing refused");
    check(fdtd::grading_ramp(2e-9, 2.3e-9, 1.2).empty(), "coarse/fine < ratio: empty ramp (one step fine -> coarse)");
}

int main() {
    std::printf("grid_axis unit test (src/grid_axis.hpp)\n");
    test_uniform();
    test_graded(2e-9, 16e-9, std::pow(2.0, 0.25), 11);     // 16/2 = 8 = r^12: ramp r..r^11, last step r
    test_graded(1e-9, 8e-9, std::pow(2.0, 0.125), 23);
    test_graded(10e-9, 80e-9, 1.2, 11);                     // 1.2^11 = 7.43 < 8 < 1.2^12
    test_graded(5e-9, 40e-9, 1.05, -1);
    test_graded(2.5e-9, 2.9e-9, 1.2, 0);
    test_refusals();
#ifdef FDTD_GRID_AXIS_BUG_DUAL
    std::printf("  (built with FDTD_GRID_AXIS_BUG_DUAL: failures are expected)\n");
#endif
    std::printf("%d checks, %d failed\n", g_n, g_fail);
    return g_fail ? 1 : 0;
}
