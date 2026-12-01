// Host unit test of the open-space flag translation (src/open_flags.hpp; docs/manual.md 4.1).
// Build: g++ -std=c++17 -I src tests/unit/open_flags_test.cc; exit 0 = every check passed.
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include "open_flags.hpp"

static int bad = 0;
static void check(bool ok, const std::string& what) { std::printf("  [%s] %s\n", ok ? "ok" : "FAIL", what.c_str()); if (!ok) ++bad; }
static std::vector<char*> argv_of(std::vector<std::string>& keep, std::initializer_list<const char*> a) {
    keep.assign(a.begin(), a.end()); std::vector<char*> v; for (auto& s : keep) v.push_back(const_cast<char*>(s.c_str())); return v; }
static std::string join(const std::vector<char*>& v) { std::string s; for (size_t i = 1; i < v.size(); ++i) { s += v[i]; s += ' '; } return s; }
static bool run(std::initializer_list<const char*> a, std::string& out, std::string& err) {
    std::vector<std::string> keep, store; std::vector<char*> rest; auto in = argv_of(keep, a);
    const bool ok = fdtd_flags::translate_open_flags(in, rest, store, err); out = ok ? join(rest) : ""; return ok; }

int main() {
    std::string out, err; bool ok;
    auto expect = [&](std::initializer_list<const char*> a, const char* want, const char* what) {
        ok = run(a, out, err); check(ok && out == want, std::string(what) + " (got '" + out + "'" + (ok ? "" : ", error: " + err) + ")"); };
    auto refuse = [&](std::initializer_list<const char*> a, const char* what) {
        ok = run(a, out, err); check(!ok && !err.empty(), std::string(what) + ": " + err); };
    // 1. the Example 1 case a command, as flags, becomes exactly its positional form (five arguments, as run.sh passes them)
    expect({"fw", "--nmax", "30000", "--object", "dielectric", "--grid-n", "140", "--nfreq", "50", "--radius-nm", "40.0"}, "30000 3 140 50 40.0 ", "Example 1 a flags -> the example's five positionals");
    // 2. no flags: the arguments pass through untouched (positional form, and nothing at all)
    expect({"fw", "30000", "3", "140", "50", "40.0"}, "30000 3 140 50 40.0 ", "positional form untouched");
    expect({"fw"}, "", "no arguments untouched");
    // 3. --structure implies the structure object; --dx-nm forces the sixth positional (half the radius) before it; the
    //    positionals go before the remaining flags
    expect({"fw", "--radius-nm", "45", "--grid-n", "140", "--dx-nm", "1", "--structure", "s.json"}, "30000 5 140 50 45 22.5 1 --structure s.json ", "--structure implies object 5 and is kept");
    // 4. --core-radius-nm given: used as the sixth positional; --object shell
    expect({"fw", "--object", "shell", "--radius-nm", "40", "--core-radius-nm", "25"}, "30000 2 100 50 40 25 ", "core radius and shell object (six positionals)");
    // 5. mixing flags and positionals, a bad object name, a missing value: refused
    refuse({"fw", "--nmax", "100", "3"}, "flags + positionals refused");
    refuse({"fw", "--object", "metal"}, "bad --object refused");
    refuse({"fw", "--nmax"}, "missing value refused");
    // 5b. review findings (PR #124): a dash-prefixed positional is still a positional; a flag cannot be a value; an
    //     explicit --object is kept next to --structure; --structure alone starts the translation; the positional form
    //     with --structure (examples/05, manual 8.1) passes through untouched
    refuse({"fw", "--nfreq", "50", "-1"}, "flag + '-1' positional refused");
    refuse({"fw", "--nmax", "--grid-n", "140"}, "'--nmax --grid-n' refused (a flag is not a value)");
    expect({"fw", "--object", "drude", "--radius-nm", "40", "--structure", "s.json"}, "30000 1 100 50 40 --structure s.json ", "explicit --object drude kept with --structure");
    expect({"fw", "--structure", "s.json"}, "30000 5 100 50 20.0 --structure s.json ", "--structure alone: the structure object with the defaults");
    expect({"fw", "60000", "5", "140", "50", "45.0", "--structure", "s.json"}, "60000 5 140 50 45.0 --structure s.json ", "positional form with --structure untouched");
    // Issue #182: preserve scene-owned design arguments without classifying their filenames as positionals.
    expect({"fw", "--nmax", "8", "--object", "dielectric", "--grid-n", "100", "--nfreq", "2", "--radius-nm", "10", "--dx-nm", "1", "--design", "hunt_design.json"}, "8 3 100 2 10 5 1 --design hunt_design.json ", "named design command translated");
    expect({"fw", "--design", "d.json", "--nmax", "8"}, "8 1 100 50 20.0 --design d.json ", "design before named flags");
    expect({"fw", "8", "3", "100", "50", "10", "--design", "d.json"}, "8 3 100 50 10 --design d.json ", "positional design untouched");
    expect({"fw", "--design", "d.json"}, "--design d.json ", "design alone untouched");
    expect({"fw", "--nmax", "8", "--structure", "s.json", "--design", "d.json"}, "8 5 100 50 20.0 --structure s.json --design d.json ", "structure and design file values preserved");
    expect({"fw", "--nmax", "8", "--design"}, "8 1 100 50 20.0 --design ", "missing design file left to scene validation");
    expect({"fw", "--nmax", "8", "--design", "d.json", "--design", "d.json"}, "8 1 100 50 20.0 --design d.json --design d.json ", "duplicate design left to scene validation");
    refuse({"fw", "--nmax", "8", "--design", "d.json", "3"}, "design does not hide a real positional");
    refuse({"fw", "--nmax", "8", "--design", "d.json", "-1"}, "design does not hide a negative positional");
    // 6. environment-backed flags set the variables the scene reads and are removed from the arguments
    unsetenv("FDTD_LAMBDA_MIN_NM"); unsetenv("FDTD_LAMBDA_MAX_NM"); unsetenv("FDTD_PML_NM"); unsetenv("FDTD_TIME_FS"); unsetenv("FDTD_MATERIAL_JSON");
    expect({"fw", "--radius-nm", "40", "--lmin-nm", "350", "--lmax-nm", "800", "--pml-nm", "60", "--time-fs", "120", "--material-json", "m.json"}, "30000 1 100 50 40 ", "environment-backed flags removed from the arguments");
    auto env = [](const char* k) { const char* v = getenv(k); return std::string(v ? v : "(unset)"); };
    check(env("FDTD_LAMBDA_MIN_NM") == "350" && env("FDTD_LAMBDA_MAX_NM") == "800" && env("FDTD_PML_NM") == "60" && env("FDTD_TIME_FS") == "120" && env("FDTD_MATERIAL_JSON") == "m.json",
          "FDTD_LAMBDA_MIN_NM/MAX, FDTD_PML_NM, FDTD_TIME_FS, FDTD_MATERIAL_JSON set (" + env("FDTD_LAMBDA_MIN_NM") + ", " + env("FDTD_LAMBDA_MAX_NM") + ", " + env("FDTD_PML_NM") + ", " + env("FDTD_TIME_FS") + ", " + env("FDTD_MATERIAL_JSON") + ")");
    std::printf("open_flags_test: %s\n", bad ? "FAILED" : "all passed");
    return bad ? 1 : 0;
}
