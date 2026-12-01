// Host unit test of the automatic shutoff decision (src/auto_shutoff.hpp; docs/autostop.md section 8).
// Build: g++ -std=c++17 -I src tests/unit/auto_shutoff_test.cc; run with no arguments. Exit 0 = every check passed.
// -DFDTD_SHUTOFF_BUG=1: the t_clear guard removed (the reverse test must then fail check 2).
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "auto_shutoff.hpp"

static int bad = 0;
static void check(bool ok, const char* what) { std::printf("  [%s] %s\n", ok ? "ok" : "FAIL", what); if (!ok) ++bad; }

using fdtd_shutoff::Rule;

// a synthetic field sum: a pulse peak at step 300, then exponential decay
static double S_of(long n) { return n <= 300 ? 1.0 * n / 300.0 : std::exp(-(double)(n - 300) / 400.0); }

int main() {
    // 1. parsing of the level
    { double f; std::string e;
      check(fdtd_shutoff::parse_level(nullptr, 1e-5, f, e) && f == 1e-5, "unset -> the default level");
      check(fdtd_shutoff::parse_level("", 1e-5, f, e) && f == 1e-5, "empty -> the default level");
      check(fdtd_shutoff::parse_level("0", 1e-5, f, e) && f == 0.0, "0 -> off");
      check(fdtd_shutoff::parse_level("off", 1e-5, f, e) && f == 0.0, "off -> off");
      check(fdtd_shutoff::parse_level("1e-6", 1e-5, f, e) && f == 1e-6, "1e-6 accepted");
      check(!fdtd_shutoff::parse_level("1", 1e-5, f, e) && !e.empty(), "1 refused (not in (0, 1))");
      check(!fdtd_shutoff::parse_level("abc", 1e-5, f, e), "abc refused");
      check(!fdtd_shutoff::parse_level("-1e-5", 1e-5, f, e), "negative refused"); }

    // 2. no stop at or before t_clear even when the sum is already small
    { Rule R; R.frac = 1e-5; R.every = 100; R.t_clear = 6000;
      long stop = -1;
      for (long n = 100; n <= 20000; n += 100) if (R.check_step(n) && R.feed(n, S_of(n)) == Rule::STOPPED) { stop = n; break; }
#ifdef FDTD_SHUTOFF_BUG
      (void)stop;
#endif
      check(stop > R.t_clear, "stop step is after t_clear");
      // the first check after t_clear at which S <= frac * peak: S(n)/1 = exp(-(n-300)/400) <= 1e-5 -> n >= 300 + 400 ln(1e5) = 4905
      check(stop == 6100, "stop at the first check past t_clear (6100) when the field is already below the level"); }

    // 3. the stop step follows the level and the decay (t_clear small)
    { auto stop_at = [](double frac) { Rule R; R.frac = frac; R.every = 100; R.t_clear = 500;
          for (long n = 100; n <= 50000; n += 100) if (R.check_step(n) && R.feed(n, S_of(n)) == Rule::STOPPED) return n;
          return -1L; };
      const long s5 = stop_at(1e-5), s4 = stop_at(1e-4), s6 = stop_at(1e-6);
      check(s5 == 5000, "level 1e-5: stop at step 5000 (first check with exp(-(n-300)/400) <= 1e-5)");
      check(s4 == 4000 && s6 == 5900, "levels 1e-4 and 1e-6: steps 4000 and 5900");
      check(s4 < s5 && s5 < s6, "a lower level stops later"); }

    // 4. peak tracking: a second, larger pulse after t_clear raises the peak and delays the stop
    { Rule R; R.frac = 1e-5; R.every = 100; R.t_clear = 500;
      long stop = -1;
      for (long n = 100; n <= 50000; n += 100) {
          double s = S_of(n); if (n == 2000) s = 3.0;   // a burst three times the first peak
          if (R.feed(n, s) == Rule::STOPPED) { stop = n; break; } }
      check(R.peak == 3.0, "peak follows the largest sum seen");
      check(stop == 4500, "stop at the first check with S <= 1e-5 * 3 (n >= 300 + 400 ln(1/3e-5) = 4466 -> step 4500)"); }

    // 5. a non-finite sum switches the rule off (INVALID), never STOPPED
    { Rule R; R.frac = 1e-5; R.every = 100; R.t_clear = 500;
      R.feed(100, 1.0); const Rule::Status st = R.feed(200, NAN);
      check(st == Rule::INVALID && R.status == Rule::INVALID && !R.check_step(300), "NaN -> invalid, no further checks");
      check(fdtd_shutoff::summary(R, 200, 1000).find("non-finite") != std::string::npos, "summary names the non-finite sum"); }

    // 6. off (frac 0): never a check step
    { Rule R; R.frac = 0.0; bool any = false; for (long n = 100; n <= 1000; n += 100) any |= R.check_step(n);
      check(!any, "level 0: no check step");
      check(fdtd_shutoff::summary(R, 1000, 1000).rfind("off", 0) == 0, "summary says off"); }

    // 7. the summary of a run that reaches nmax
    { Rule R; R.frac = 1e-5; R.every = 100; R.t_clear = 500;
      for (long n = 100; n <= 1000; n += 100) R.feed(n, S_of(n));
      const std::string s = fdtd_shutoff::summary(R, 1000, 1000);
      check(s.find("not decayed") != std::string::npos && s.find("1000") != std::string::npos, "nmax reached: 'not decayed' with the ratio");
      Rule Q; Q.frac = 1e-5; Q.t_clear = 5000;
      check(fdtd_shutoff::summary(Q, 1000, 1000).find("shorter than the pulse") != std::string::npos, "no check at all: 'shorter than the pulse'"); }

    std::printf("auto_shutoff_test: %s\n", bad ? "FAILED" : "all passed");
    return bad ? 1 : 0;
}
