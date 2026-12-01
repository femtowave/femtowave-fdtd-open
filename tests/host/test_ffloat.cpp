// Host checks of src/ffloat.hpp. Built with -ffp-contract=off and without -ffast-math (cpu_checks.sh).
//   E1 two_sum exact:  (long double)a + b == (long double)s + e      for 2e6 random pairs over exponents -20..20
//   E2 two_prod exact: (long double)a * b == (long double)p + e
//   E3 fast_two_sum exact when |a| >= |b|
//   F1 ff_add (accurate) relative error vs long double <= 2^-44, including cancelling pairs
//   F2 ff_mul and ff_mul_f relative error <= 2^-44
//   F3 ff_from_double / ff_to_double keeps a double to <= 2^-47 relative; ff_to_float(ff_from_double(x)) == (float)x
//   R  (reverse build -DFF_BUG_TWOSUM) E1 must fail; the program exits 0 only if every check behaves as stated.
#include <cstdio>
#include <cmath>
#include <cstdint>
#include <random>
#include "ffloat.hpp"
using namespace fdtd::ffl;

static int nbad = 0;
static void check(const char* name, bool ok, const char* detail) {
    std::printf("  %-4s %s  %s\n", ok ? "ok" : "BAD", name, detail);
    if (!ok) ++nbad;
}
int main() {
    std::mt19937_64 g(20261108);
    std::uniform_real_distribution<double> m(1.0, 2.0);
    std::uniform_int_distribution<int> ex(-20, 20), sg(0, 1);
    auto rf = [&]() { return (float)((sg(g) ? -1.0 : 1.0) * std::ldexp(m(g), ex(g))); };
    auto rdbl = [&]() { return (sg(g) ? -1.0 : 1.0) * std::ldexp(m(g), ex(g)); };   // a double with a full 53-bit significand
    const int N = 2000000;
    long n1 = 0, n2 = 0, n3 = 0; double w1 = 0, w2 = 0, w3 = 0;
    for (int i = 0; i < N; ++i) {
        float a = rf(), b = rf(), s, e, p, q;
        two_sum(a, b, s, e);
        if ((long double)a + (long double)b != (long double)s + (long double)e) ++n1;
        two_prod(a, b, p, q);
        if ((long double)a * (long double)b != (long double)p + (long double)q) ++n2;
        float x = std::fabs(a) >= std::fabs(b) ? a : b, y = std::fabs(a) >= std::fabs(b) ? b : a;
        fast_two_sum(x, y, s, e);
        if ((long double)x + (long double)y != (long double)s + (long double)e) ++n3;
        // float-float: random ff values (hi random, lo = a residue below ulp(hi)/2)
        ff A = ff_from_double(rdbl());
        ff B = ff_from_double(rdbl());
        if (i % 4 == 0) { B = ff_from_double(-ff_to_double(A) * (1.0 + std::ldexp(m(g) - 1.5, -12))); }  // cancellation
        long double ra = (long double)A.hi + A.lo, rb = (long double)B.hi + B.lo;
        ff C = ff_add(A, B); long double rc = (long double)C.hi + C.lo, ex_ = ra + rb;
        if (ex_ != 0) w1 = std::fmax(w1, (double)std::fabs((rc - ex_) / ex_));
        ff D = ff_mul(A, B); long double rd = (long double)D.hi + D.lo, ed = ra * rb;
        if (ed != 0) w2 = std::fmax(w2, (double)std::fabs((rd - ed) / ed));
        float f = rf(); ff M = ff_mul_f(A, f); long double rm = (long double)M.hi + M.lo, em = ra * f;
        if (em != 0) w2 = std::fmax(w2, (double)std::fabs((rm - em) / em));
        double xd = rdbl();
        ff X = ff_from_double(xd);
        w3 = std::fmax(w3, std::fabs((ff_to_double(X) - xd) / xd));
        if (ff_to_float(X) != (float)xd) ++n3;
    }
    char buf[160];
    std::snprintf(buf, sizeof buf, "%ld of %d pairs inexact", n1, N); check("E1 two_sum", n1 == 0, buf);
    std::snprintf(buf, sizeof buf, "%ld of %d inexact", n2, N);       check("E2 two_prod", n2 == 0, buf);
    std::snprintf(buf, sizeof buf, "%ld failures (with F3 rounding)", n3); check("E3 fast_two_sum + F3 to_float", n3 == 0, buf);
    std::snprintf(buf, sizeof buf, "max rel %.3e (2^-44 = %.3e)", w1, std::ldexp(1.0, -44)); check("F1 ff_add", w1 <= std::ldexp(1.0, -44), buf);
    std::snprintf(buf, sizeof buf, "max rel %.3e", w2); check("F2 ff_mul, ff_mul_f", w2 <= std::ldexp(1.0, -44), buf);
    std::snprintf(buf, sizeof buf, "max rel %.3e (2^-47 = %.3e)", w3, std::ldexp(1.0, -47)); check("F3 split of a double", w3 <= std::ldexp(1.0, -47), buf);
    std::printf("ffloat checks: %d failures\n", nbad);
    return nbad ? 1 : 0;
}
