// CPU unit test of src/open_domain.hpp: the x-slab plan of --scene openspace (FDTD_OPEN_DOMAINS, FDTD_OPEN_SPLIT,
// FDTD_OPEN_DEVICES; docs 108 and 113). Host only: g++ -std=c++17 -I src tests/unit/open_domain_test.cc
// (run by .github/ci/mg_checks.sh). The header is the one the scene uses; nothing is copied.
//
// What it checks (the geometry is the production gridN 140 case: 12 CPML cells, TF/SF x faces 15 / 127, flux-box
// x faces 18 / 124, QSCA2 outer box off or n2 = 13):
//   1. N = 1 identity: no variable, FDTD_OPEN_DOMAINS=1 and one device give exactly one slab i0 = 0, Nx = 140.
//   2. equal splits (FDTD_OPEN_DOMAINS=N and FDTD_OPEN_DEVICES=N): N slabs, contiguous, covering 1..Nx, every split
//      plane admissible, the planes round(Nx d / N) when those are admissible (70; 47, 93; 35, 70, 105), and the
//      nearest-admissible rule on a grid where the target is refused (alternating +1, -1, +2, ...).
//   3. unequal split FDTD_OPEN_SPLIT=45,95: slabs (0,45) (45,50) (95,45); consistent with FDTD_OPEN_DOMAINS=3 and
//      with three devices; a wrong FDTD_OPEN_DOMAINS, a wrong device count, non-increasing, out-of-range, empty and
//      refused planes each throw with their own message.
//   4. the split rule x_split_refused: every reason fires on its planes (CPML, TF/SF faces, flux-box faces and their
//      H pairs, QSCA2 faces and pairs, FDTD_SYM_X) and is silent on an admissible plane; no admissible plane -> throw.
//   5. x_slab_owner for the owned planes and the two ghost planes.
// Exit code: 0 pass, 1 fail.
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>
#include "open_domain.hpp"

static int g_fail = 0, g_n = 0;
static void check(bool ok, const std::string& what) {
    ++g_n;
    if (!ok) { ++g_fail; std::printf("  FAIL %s\n", what.c_str()); }
}
static void env(const char* k, const char* v) { if (v) setenv(k, v, 1); else unsetenv(k); }
static void clear_env() { env("FDTD_OPEN_DOMAINS", nullptr); env("FDTD_OPEN_SPLIT", nullptr); }
static std::string what_throws(const std::function<void()>& f) {
    try { f(); } catch (const std::exception& e) { return e.what(); }
    return std::string();
}
static bool has(const std::string& s, const char* sub) { return s.find(sub) != std::string::npos; }

static fdtd::XSplitGeometry g140(int n2 = 0, bool sym_x = false) {
    fdtd::XSplitGeometry g;
    g.Nx = 140; g.nxPML_1 = g.nxPML_2 = 12; g.tfsf = 15; g.sfr = 127; g.ntff = 18; g.n2 = n2; g.sym_x = sym_x;
    return g;
}
static std::string plan_str(const std::vector<fdtd::XSlab>& p) {
    std::string s;
    for (const auto& d : p) s += "(" + std::to_string(d.i0) + "," + std::to_string(d.Nx) + ")";
    return s;
}
// the invariants every plan must satisfy
static void check_plan(const fdtd::XSplitGeometry& g, const std::vector<fdtd::XSlab>& p, int ndom, const std::string& tag) {
    check((int)p.size() == ndom, tag + ": " + std::to_string(p.size()) + " slabs, expected " + std::to_string(ndom));
    if (p.empty()) return;
    check(p[0].i0 == 0, tag + ": first slab starts at i0 = 0");
    int sum = 0;
    for (size_t d = 0; d < p.size(); ++d) {
        check(p[d].Nx >= 1, tag + ": slab " + std::to_string(d) + " has Nx >= 1");
        if (d > 0) {
            check(p[d].i0 == p[d - 1].i0 + p[d - 1].Nx, tag + ": slab " + std::to_string(d) + " is contiguous");
            check(fdtd::x_split_refused(g, p[d].i0).empty(), tag + ": split plane " + std::to_string(p[d].i0) + " admissible");
        }
        sum += p[d].Nx;
    }
    check(sum == g.Nx, tag + ": slabs cover 1..Nx (" + std::to_string(sum) + " of " + std::to_string(g.Nx) + ")");
}

static void test_identity() {
    const fdtd::XSplitGeometry g = g140();
    clear_env();
    check(plan_str(fdtd::plan_x_slabs(g)) == "(0,140)", "no variable: one slab (0,140)");
    check(plan_str(fdtd::plan_x_slabs(g, 1)) == "(0,140)", "one device: one slab (0,140)");
    env("FDTD_OPEN_DOMAINS", "1");
    check(plan_str(fdtd::plan_x_slabs(g)) == "(0,140)", "FDTD_OPEN_DOMAINS=1: one slab (0,140)");
    check(plan_str(fdtd::plan_x_slabs(g140(13, true))) == "(0,140)", "FDTD_OPEN_DOMAINS=1 with FDTD_SYM_X and QSCA2: one slab (no split plane to refuse)");
    env("FDTD_OPEN_DOMAINS", "0");
    check(has(what_throws([&] { fdtd::plan_x_slabs(g); }), "must be >= 1"), "FDTD_OPEN_DOMAINS=0 refused");
    clear_env();
    const std::vector<fdtd::XSlab> one = fdtd::plan_x_slabs(g);
    check(fdtd::x_slab_owner(one, 1) == 0 && fdtd::x_slab_owner(one, 140) == 0 && fdtd::x_slab_owner(one, 141) == 0, "one slab owns every plane");
}

static void test_equal_splits() {
    const fdtd::XSplitGeometry g = g140(13);
    const char* want[5] = {nullptr, "(0,140)", "(0,70)(70,70)", "(0,47)(47,46)(93,47)", "(0,35)(35,35)(70,35)(105,35)"};
    for (int n = 1; n <= 4; ++n) {
        clear_env(); env("FDTD_OPEN_DOMAINS", std::to_string(n).c_str());
        const std::vector<fdtd::XSlab> p = fdtd::plan_x_slabs(g);
        check_plan(g, p, n, "FDTD_OPEN_DOMAINS=" + std::to_string(n));
        check(plan_str(p) == want[n], "FDTD_OPEN_DOMAINS=" + std::to_string(n) + ": " + plan_str(p) + " == " + want[n]);
        clear_env();
        const std::vector<fdtd::XSlab> q = fdtd::plan_x_slabs(g, n);   // FDTD_OPEN_DEVICES=n, FDTD_OPEN_DOMAINS unset
        check(plan_str(q) == want[n], "FDTD_OPEN_DEVICES=" + std::to_string(n) + " (DOMAINS unset): " + plan_str(q));
        env("FDTD_OPEN_DOMAINS", std::to_string(n).c_str());
        check(plan_str(fdtd::plan_x_slabs(g, n)) == want[n], "FDTD_OPEN_DEVICES=" + std::to_string(n) + " with FDTD_OPEN_DOMAINS=" + std::to_string(n));
    }
    clear_env(); env("FDTD_OPEN_DOMAINS", "2");
    check(has(what_throws([&] { fdtd::plan_x_slabs(g, 4); }), "needs FDTD_OPEN_DOMAINS=4"), "FDTD_OPEN_DEVICES=4 with FDTD_OPEN_DOMAINS=2 refused");
    // owner of the planes with four slabs
    clear_env();
    const std::vector<fdtd::XSlab> p4 = fdtd::plan_x_slabs(g, 4);
    check(fdtd::x_slab_owner(p4, 0) == 0 && fdtd::x_slab_owner(p4, 35) == 0 && fdtd::x_slab_owner(p4, 36) == 1 &&
          fdtd::x_slab_owner(p4, 105) == 2 && fdtd::x_slab_owner(p4, 106) == 3 && fdtd::x_slab_owner(p4, 141) == 3, "x_slab_owner with four slabs (planes 0, 35, 36, 105, 106, 141)");
    // nearest-admissible rule: a grid whose equal-split target is refused. Nx = 36, PML 12, tfsf 15 / sfr 23,
    // ntff 18 (high face 18..20): the only admissible plane is 21 (target 18 -> 19, 17, 20, 16 refused -> 21).
    fdtd::XSplitGeometry h; h.Nx = 36; h.nxPML_1 = h.nxPML_2 = 12; h.tfsf = 15; h.sfr = 23; h.ntff = 18;
    env("FDTD_OPEN_DOMAINS", "2");
    const std::vector<fdtd::XSlab> ph = fdtd::plan_x_slabs(h);
    check(plan_str(ph) == "(0,21)(21,15)", "target 18 refused -> nearest admissible 21: " + plan_str(ph));
    check_plan(h, ph, 2, "Nx 36, two slabs");
    env("FDTD_OPEN_DOMAINS", "3");
    check(has(what_throws([&] { fdtd::plan_x_slabs(h); }), "no admissible split plane"), "Nx 36, three slabs: no admissible plane -> refused");
    // the moved plane is the nearest one on the alternating search (+1 first): Nx 140 with the flux face at 70
    fdtd::XSplitGeometry f = g140(); f.ntff = 70;   // low face 68..70 refused, high face 70..72 refused
    env("FDTD_OPEN_DOMAINS", "2");
    check(plan_str(fdtd::plan_x_slabs(f)) == "(0,73)(73,67)", "target 70 inside 68..72 -> 73 (+3 before -3): " + plan_str(fdtd::plan_x_slabs(f)));
    clear_env();
}

static void test_unequal_split() {
    const fdtd::XSplitGeometry g = g140();
    clear_env(); env("FDTD_OPEN_SPLIT", "45,95");
    const std::vector<fdtd::XSlab> p = fdtd::plan_x_slabs(g);
    check(plan_str(p) == "(0,45)(45,50)(95,45)", "FDTD_OPEN_SPLIT=45,95: " + plan_str(p));
    check_plan(g, p, 3, "FDTD_OPEN_SPLIT=45,95");
    check(plan_str(fdtd::plan_x_slabs(g, 3)) == "(0,45)(45,50)(95,45)", "FDTD_OPEN_SPLIT=45,95 with three devices");
    env("FDTD_OPEN_DOMAINS", "3");
    check(plan_str(fdtd::plan_x_slabs(g)) == "(0,45)(45,50)(95,45)", "FDTD_OPEN_SPLIT=45,95 with FDTD_OPEN_DOMAINS=3");
    env("FDTD_OPEN_DOMAINS", "2");
    check(has(what_throws([&] { fdtd::plan_x_slabs(g); }), "gives 3 domains but FDTD_OPEN_DOMAINS=2"), "FDTD_OPEN_SPLIT=45,95 with FDTD_OPEN_DOMAINS=2 refused");
    env("FDTD_OPEN_DOMAINS", nullptr);
    // the device-count check is the scene's (plan.size() != ndev); the plan itself only knows the default count
    check(fdtd::plan_x_slabs(g, 2).size() == 3, "FDTD_OPEN_SPLIT=45,95 with two devices: the plan returns 3 slabs (the scene refuses the mismatch)");
    env("FDTD_OPEN_SPLIT", "45 95");
    check(plan_str(fdtd::plan_x_slabs(g)) == "(0,45)(45,50)(95,45)", "space-separated planes accepted");
    env("FDTD_OPEN_SPLIT", "95,45");
    check(has(what_throws([&] { fdtd::plan_x_slabs(g); }), "strictly increasing"), "non-increasing planes refused");
    env("FDTD_OPEN_SPLIT", "45,45");
    check(has(what_throws([&] { fdtd::plan_x_slabs(g); }), "strictly increasing"), "repeated plane refused");
    env("FDTD_OPEN_SPLIT", "0");
    check(has(what_throws([&] { fdtd::plan_x_slabs(g); }), "outside 1..Nx-1"), "plane 0 refused");
    env("FDTD_OPEN_SPLIT", "140");
    check(has(what_throws([&] { fdtd::plan_x_slabs(g); }), "outside 1..Nx-1"), "plane Nx refused");
    env("FDTD_OPEN_SPLIT", "");
    check(has(what_throws([&] { fdtd::plan_x_slabs(g); }), "no split plane given"), "empty FDTD_OPEN_SPLIT refused");
    env("FDTD_OPEN_SPLIT", "x");
    check(has(what_throws([&] { fdtd::plan_x_slabs(g); }), "no split plane given"), "non-numeric FDTD_OPEN_SPLIT refused");
    env("FDTD_OPEN_SPLIT", "70,124");
    check(has(what_throws([&] { fdtd::plan_x_slabs(g); }), "flux-box x face"), "explicit plane on the high flux-box face refused with the reason");
    env("FDTD_OPEN_SPLIT", "15");
    check(has(what_throws([&] { fdtd::plan_x_slabs(g); }), "TF/SF x face"), "explicit plane on the TF/SF face refused with the reason");
    env("FDTD_OPEN_SPLIT", "70");
    check(has(what_throws([&] { fdtd::plan_x_slabs(g140(0, true)); }), "FDTD_SYM_X"), "explicit plane with FDTD_SYM_X refused");
    env("FDTD_OPEN_SPLIT", "14,70,127");   // 14 is refused before 127 is looked at
    check(has(what_throws([&] { fdtd::plan_x_slabs(g); }), "i = 14"), "the first refused plane is named");
    clear_env();
}

static void test_split_rule() {
    const fdtd::XSplitGeometry g = g140(13);
    struct Row { int s; const char* why; };
    const Row rows[] = {
        {1, "low x-CPML"}, {12, "low x-CPML"}, {13, "low x-CPML"},
        {14, "low TF/SF"}, {15, "low TF/SF"},
        {16, "low flux-box"}, {17, "low flux-box"}, {18, "low flux-box"},
        {122, "high flux-box"}, {123, "high flux-box"}, {124, "high flux-box"},
        {126, "high TF/SF"}, {127, "high TF/SF"},
        {128, "high x-CPML"}, {139, "high x-CPML"}, {140, "high x-CPML"},
    };
    for (const Row& r : rows) check(has(fdtd::x_split_refused(g, r.s), r.why), "plane " + std::to_string(r.s) + " refused: " + r.why + " (got '" + fdtd::x_split_refused(g, r.s) + "')");
    for (int s = 19; s <= 121; ++s) check(fdtd::x_split_refused(g, s).empty(), "plane " + std::to_string(s) + " admissible (gridN 140, QSCA2 13)");
    check(fdtd::x_split_refused(g, 19).empty() && fdtd::x_split_refused(g, 121).empty(), "19 and 121 are the first / last admissible planes");
    // QSCA2 faces inside the admissible range (synthetic geometry: the production n2 = P+1 / P+2 lies in the CPML / TF/SF rules)
    fdtd::XSplitGeometry q; q.Nx = 200; q.nxPML_1 = q.nxPML_2 = 12; q.tfsf = 30; q.sfr = 172; q.ntff = 40; q.n2 = 60;
    for (int s : {58, 59, 60}) check(has(fdtd::x_split_refused(q, s), "low QSCA2"), "plane " + std::to_string(s) + " on the low QSCA2 face / H pair refused");
    for (int s : {140, 141, 142}) check(has(fdtd::x_split_refused(q, s), "high QSCA2"), "plane " + std::to_string(s) + " on the high QSCA2 face / H pair refused");
    for (int s : {57, 61, 139, 143, 100}) check(fdtd::x_split_refused(q, s).empty(), "plane " + std::to_string(s) + " next to the QSCA2 faces admissible");
    q.n2 = 0;
    for (int s : {58, 59, 60, 140, 141, 142}) check(fdtd::x_split_refused(q, s).empty(), "plane " + std::to_string(s) + " admissible with QSCA2 off");
    // the x symmetry plane refuses every plane
    const fdtd::XSplitGeometry sx = g140(0, true);
    for (int s : {1, 70, 139}) check(has(fdtd::x_split_refused(sx, s), "FDTD_SYM_X"), "plane " + std::to_string(s) + " refused with FDTD_SYM_X");
    clear_env(); env("FDTD_OPEN_DOMAINS", "2");
    check(has(what_throws([&] { fdtd::plan_x_slabs(sx); }), "FDTD_SYM_X on"), "FDTD_OPEN_DOMAINS=2 with FDTD_SYM_X: no admissible plane, refused");
    // the rule follows the geometry it is given, not fixed numbers: 8 CPML cells move every face
    fdtd::XSplitGeometry p8; p8.Nx = 140; p8.nxPML_1 = p8.nxPML_2 = 8; p8.tfsf = 11; p8.sfr = 131; p8.ntff = 14;
    check(has(fdtd::x_split_refused(p8, 9), "low x-CPML") && has(fdtd::x_split_refused(p8, 11), "TF/SF") && has(fdtd::x_split_refused(p8, 12), "flux-box") &&
          fdtd::x_split_refused(p8, 15).empty() && fdtd::x_split_refused(p8, 125).empty() && has(fdtd::x_split_refused(p8, 126), "flux-box") &&
          has(fdtd::x_split_refused(p8, 131), "TF/SF") && has(fdtd::x_split_refused(p8, 132), "high x-CPML"), "8 CPML cells: faces 11 / 131, 14 / 128 move the refused ranges");
    clear_env();
}

int main() {
    std::printf("open_domain unit test (src/open_domain.hpp)\n");
    test_identity();
    test_equal_splits();
    test_unequal_split();
    test_split_rule();
    std::printf("%d checks, %d failed\n", g_n, g_fail);
    return g_fail ? 1 : 0;
}
