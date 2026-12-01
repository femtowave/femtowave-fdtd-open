// auto_shutoff.hpp: the host part of the automatic shutoff (src/auto_shutoff.cuh has the device sums and the scene
// interface; docs/autostop.md section 8). No CUDA here: tests/unit/auto_shutoff_test.cc compiles it with a host compiler.
#pragma once
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace fdtd_shutoff {

// The decision. Host only; tested by tests/unit/auto_shutoff_test.cc.
struct Rule {
    double frac = 1e-6;     // shutoff level: stop when S <= frac * peak
    int every = 100;        // check interval in steps
    long t_clear = 0;       // no stop at or before this step (the source is still on or its pulse still in the grid)
    double peak = 0.0, last = 0.0;
    long stop_step = -1, checks = 0;
    enum Status { RUNNING, STOPPED, INVALID };
    Status status = RUNNING;
    bool check_step(long n) const { return frac > 0.0 && status == RUNNING && (n % every) == 0; }
    // after the step n with S(n) = s; STOPPED: the loop stops after this step; INVALID: S is not finite (the rule
    // switches itself off and the run continues to nmax)
    Status feed(long n, double s) {
        ++checks; last = s;
        if (!std::isfinite(s)) { status = INVALID; stop_step = n; return status; }
        if (s > peak) peak = s;
#ifdef FDTD_SHUTOFF_BUG
        const bool past_source = true;   // reverse test of tests/unit/auto_shutoff_test.cc: the t_clear guard removed
#else
        const bool past_source = n > t_clear;
#endif
        if (past_source && peak > 0.0 && s <= frac * peak) { status = STOPPED; stop_step = n; }
        return status;
    }
    double ratio() const { return peak > 0.0 ? last / peak : 0.0; }
};

// FDTD_AUTO_SHUTOFF: unset -> the default level; "0" or "off" -> 0 (no shutoff); otherwise a number in (0, 1).
// Returns false (and sets err) when the value is not one of these.
inline bool parse_level(const char* e, double def, double& frac, std::string& err) {
    frac = def;
    if (!e || !*e) return true;
    if (std::strcmp(e, "0") == 0 || std::strcmp(e, "off") == 0) { frac = 0.0; return true; }
    char* end = nullptr;
    const double v = std::strtod(e, &end);
    if (!(end && *end == '\0' && v > 0.0 && v < 1.0)) { err = std::string("FDTD_AUTO_SHUTOFF=") + e + ": 0 (off) or a level in (0, 1) is required"; return false; }
    frac = v; return true;
}

// the one line a user reads at the end
inline std::string summary(const Rule& R, long last_step, int nmax) {
    char b[200];
    if (R.frac <= 0.0) std::snprintf(b, sizeof b, "off: ran %ld steps", last_step);
    else if (R.status == Rule::STOPPED) std::snprintf(b, sizeof b, "stopped at step %ld of %d: E^2 in the region fell to %.2e of its peak (level %g)", R.stop_step, nmax, R.ratio(), R.frac);
    else if (R.status == Rule::INVALID) std::snprintf(b, sizeof b, "off since step %ld: a non-finite field sum; ran to nmax = %d", R.stop_step, nmax);
    else if (R.checks == 0) std::snprintf(b, sizeof b, "nmax = %d reached before the first check after the source (step %ld): the run is shorter than the pulse", nmax, R.t_clear);
    else std::snprintf(b, sizeof b, "nmax = %d reached with E^2 still at %.2e of its peak (level %g): not decayed; raise nmax or check the structure", nmax, R.ratio(), R.frac);
    return b;
}

}  // namespace fdtd_shutoff
