// Host unit test of src/mesh_builder.hpp (NU-G1a, docs/mesh.md); run by .github/ci/mesh_checks.sh.
//
//   mesh_builder_test             unit checks, N0c (refusals) and N2h (the two existing graded layouts through the
//                                 builder, bit for bit); exit 1 if any check fails
//   mesh_builder_test build SPEC  build every case of SPEC (format of tools/mesh_builder.py) and print the spacings as
//                                 hex floats, for the comparison with the Python twin (N0a)
#include "mesh_builder.hpp"
#include "grid_axis.hpp"
#include "geometry.hpp"
#include "graded_open.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>

using namespace fdtd::mesh;

static int g_fail = 0, g_pass = 0;
static void check(bool ok, const std::string& what) {
    if (ok) ++g_pass; else { ++g_fail; std::printf("  FAIL %s\n", what.c_str()); }
}

static double num(const std::string& t) { return std::strtod(t.c_str(), nullptr); }   // decimal or C99 hex float

static int build_spec(const char* path) {
    std::ifstream f(path);
    if (!f) { std::fprintf(stderr, "cannot read %s\n", path); return 2; }
    std::string line, name;
    AxisSpec s;
    while (std::getline(f, line)) {
        const size_t hash = line.find('#');
        if (hash != std::string::npos) line.resize(hash);
        std::istringstream in(line);
        std::vector<std::string> w; std::string t;
        while (in >> t) w.push_back(t);
        if (w.empty()) continue;
        if (w[0] == "case") { name = w[1]; s = AxisSpec(); }
        else if (w[0] == "axis") { s.start = num(w[1]); s.end = num(w[2]); s.coarse = num(w[3]); s.ratio = num(w[4]); }
        else if (w[0] == "region") {
            Region g; g.lo = num(w[1]); g.hi = num(w[2]); g.h = num(w[3]); g.snap = w[4] == "1";
            g.name = w.size() > 5 ? w[5] : "r" + std::to_string(s.regions.size());
            s.regions.push_back(g);
        } else if (w[0] == "keep") {
            KeepCoarse k; k.lo = num(w[1]); k.hi = num(w[2]); k.what = w.size() > 3 ? w[3] : "range";
            s.keep.push_back(k);
        } else if (w[0] == "end") {
            try {
                const AxisMesh a = build_axis(s);
                std::printf("case %s ok %zu\ndH", name.c_str(), a.dH.size());
                for (double v : a.dH) std::printf(" %a", v);
                std::printf("\ndE");
                for (size_t k = 1; k < a.dE.size(); ++k) std::printf(" %a", a.dE[k]);
                std::printf("\n");
            } catch (const MeshError& e) {
                std::printf("case %s err %s %s\n", name.c_str(), e.code.c_str(), e.what());
            }
        } else { std::fprintf(stderr, "unknown line: %s\n", line.c_str()); return 2; }
    }
    return 0;
}

static std::string refusal(const AxisSpec& s) {
    try { build_axis(s); } catch (const MeshError& e) { return e.code; }
    return "accepted";
}

static AxisSpec base(double end = 4.0) {
    AxisSpec s; s.start = 0; s.end = end; s.coarse = 0.04; s.ratio = 1.2;
    return s;
}
static Region reg(double lo, double hi, double h, bool snap = false, const char* name = "g") {
    Region g; g.lo = lo; g.hi = hi; g.h = h; g.snap = snap; g.name = name; return g;
}

int main(int argc, char** argv) {
    if (argc == 3 && std::string(argv[1]) == "build") return build_spec(argv[2]);

    std::printf("== unit\n");
    {   // no region: the uniform coarse axis
        const AxisMesh a = build_axis(base());
        bool all = a.dH.size() == 100;
        for (double v : a.dH) all = all && v == 0.04;
        check(all, "no region gives 100 cells of exactly the coarse spacing");
    }
    {   // one region: the fine block starts at lo with exactly h, the ramps are fine * r^j
        AxisSpec s = base(); s.regions.push_back(reg(2.0, 2.1, 0.01));
        const AxisMesh a = build_axis(s);
        const std::vector<double> sr = ramp(0.01, 0.04, 1.2);
        size_t nfine = 0; for (double v : a.dH) nfine += v == 0.01;
        check(nfine == 10, "one region: 10 fine cells (got " + std::to_string(nfine) + ")");
        check(sr.size() == 7, "ramp 0.01 -> 0.04 at 1.2 has 7 cells (got " + std::to_string(sr.size()) + ")");
        check(a.max_ratio <= 1.2 * (1 + 1e-9), "one region: largest neighbour ratio <= 1.2");
        check(std::fabs(a.x.back() - 4.0) <= 1e-12 * 4.0, "one region: total length");
    }
    {   // snap: both faces are mesh lines, the block never coarser than h
        AxisSpec s = base(); s.regions.push_back(reg(1.0, 1.0 + 0.105, 0.01, true));
        const AxisMesh a = build_axis(s);
        bool lo = false, hi = false;
        for (double x : a.x) { lo = lo || std::fabs(x - 1.0) <= 1e-12 * 4; hi = hi || std::fabs(x - 1.105) <= 1e-12 * 4; }
        check(lo && hi, "snap: both faces on mesh lines");
        check(a.min_h <= 0.01 && a.min_h > 0.0095, "snap: 11 cells of 0.105/11 (never coarser than h)");
    }
    {   // two regions close together are merged into one block of the finer h
        AxisSpec s = base(); s.regions.push_back(reg(1.0, 1.1, 0.01, false, "a")); s.regions.push_back(reg(1.15, 1.3, 0.02, false, "b"));
        const AxisMesh a = build_axis(s);
        check(a.merged.size() == 1 && a.merged[0].h == 0.01, "colliding regions merged, finer h kept");
    }
    {   // two regions far apart stay two blocks
        AxisSpec s = base(); s.regions.push_back(reg(1.0, 1.1, 0.01)); s.regions.push_back(reg(3.0, 3.1, 0.02));
        const AxisMesh a = build_axis(s);
        check(a.merged.size() == 2, "distant regions stay separate");
    }
    {   // h == coarse is no refinement
        AxisSpec s = base(); s.regions.push_back(reg(1.0, 2.0, 0.04));
        check(build_axis(s).dH.size() == 100, "a region with h == coarse is ignored");
    }

    {   // a realistic axis: a 0.22 silicon layer (snapped) on a 4.0 axis with 12-cell CPML ranges at both ends. The
        // gap before the ramp is not a whole number of coarse cells: only the cells next to the ramp are shrunk.
        AxisSpec s = base(); s.regions.push_back(reg(1.9, 2.12, 0.01, true, "silicon"));
        KeepCoarse lo; lo.lo = 0; lo.hi = 0.48; lo.what = "CPML_lo"; KeepCoarse hi; hi.lo = 3.52; hi.hi = 4.0; hi.what = "CPML_hi";
        s.keep.push_back(lo); s.keep.push_back(hi);
        try {
            const AxisMesh a = build_axis(s);
            bool cpml = true; for (int k = 0; k < 12; ++k) cpml = cpml && a.dH[k] == 0.04 && a.dH[a.dH.size() - 1 - k] == 0.04;
            check(cpml, "SOI axis: both CPML ranges exactly coarse");
            check(a.max_ratio <= 1.2 * (1 + 1e-9), "SOI axis: largest ratio <= 1.2");
            std::printf("  SOI axis: %s\n", describe(s, a).c_str());
        } catch (const MeshError& e) { check(false, std::string("SOI axis refused: ") + e.what()); }
    }

    std::printf("== N0c refusals\n");
    struct Ref { const char* what; AxisSpec s; const char* code; };
    std::vector<Ref> refs;
    { AxisSpec s = base(); s.ratio = 1.31; refs.push_back({"ratio > 1.3", s, "ratio"}); }
    { AxisSpec s = base(); s.ratio = 1.0; refs.push_back({"ratio <= 1", s, "ratio"}); }
    { AxisSpec s = base(); s.regions.push_back(reg(1, 2, 0.0)); refs.push_back({"h <= 0", s, "region"}); }
    { AxisSpec s = base(); s.regions.push_back(reg(1, 2, 0.05)); refs.push_back({"h > coarse", s, "region"}); }
    { AxisSpec s = base(); s.regions.push_back(reg(3.9, 4.2, 0.01)); refs.push_back({"region outside the axis", s, "region"}); }
    { AxisSpec s = base(); s.regions.push_back(reg(0.3, 0.6, 0.01)); KeepCoarse k; k.lo = 0; k.hi = 0.48; k.what = "CPML";
      s.keep.push_back(k); refs.push_back({"region overlapping a keep-coarse range", s, "keep"}); }
    { AxisSpec s = base(); s.regions.push_back(reg(0.4, 0.6, 0.01)); KeepCoarse k; k.lo = 0; k.hi = 0.36; k.what = "CPML";
      s.keep.push_back(k); refs.push_back({"ramp reaching into a keep-coarse range", s, "keep"}); }
    { AxisSpec s = base(); const double lo2 = 1.1 + 2 * ramp_length(ramp(0.01, 0.04, 1.2)) + 0.012;   // a 0.012 gap between the ramps
      s.regions.push_back(reg(1.0, 1.1, 0.01)); s.regions.push_back(reg(lo2, lo2 + 0.2, 0.01));
      refs.push_back({"gap that cannot hold whole coarse cells", s, "gap"}); }
    { AxisSpec s = base(); s.end = 0.0; refs.push_back({"empty extent", s, "extent"}); }
    { AxisSpec s = base(); s.regions.push_back(reg(1.0, 1.1, 0.01, true, "a")); s.regions.push_back(reg(1.12, 1.3, 0.01, false, "b"));
      refs.push_back({"snapped region colliding with another", s, "region"}); }
    for (const Ref& r : refs) {
        const std::string got = refusal(r.s);
        check(got == r.code, std::string("refusal ") + r.what + ": expected " + r.code + ", got " + got);
        std::printf("  %-42s -> %s\n", r.what, got.c_str());
    }

    std::printf("== N2h existing layouts through the builder, bit for bit\n");
    int open_n = 0, open_bad = 0, open_skip = 0;
    for (int n : {140, 158, 200})
      for (double fine : {0.5, 1.0, 2.0})
        for (double cf : {2.0, 3.0, 4.0, 6.0})
          for (double ratio : {1.05, 1.1, 1.2})
            for (int pad : {2, 7, 8, 16})
              for (double radius : {20.0, 40.0}) {
                  const double coarse = cf * fine;
                  std::vector<double> old;
                  try { old = fdtd::open_graded_primal(n, radius, fine, coarse, ratio, pad, nullptr); }
                  catch (const std::exception&) { ++open_skip; continue; }   // not a valid combination of the old layout
                  ++open_n;
                  const int q = fdtd::open_fine_halfwidth(radius, fine, pad);
                  bool same = false;
                  try {
                      const AxisMesh a = build_axis(open_layout(n, fine, coarse, ratio, q));
                      same = (int)a.dH.size() == n;
                      for (int k = 0; same && k < n; ++k) same = a.dH[k] == old[k + 1];
                  } catch (const MeshError&) { same = false; }
                  if (!same) {
                      ++open_bad;
                      if (open_bad <= 5) check(false, "open layout n=" + std::to_string(n) + " fine=" + std::to_string(fine) +
                                                     " cf=" + std::to_string(cf) + " r=" + std::to_string(ratio) +
                                                     " pad=" + std::to_string(pad) + " radius=" + std::to_string(radius));
                  }
              }
    check(open_bad == 0, "open space: " + std::to_string(open_bad) + " of " + std::to_string(open_n) + " layouts differ");
    check(open_n >= 100, "open space: at least 100 valid combinations (got " + std::to_string(open_n) + ")");
    std::printf("  open space: %d valid combinations (%d refused by the old builder), %d differ\n", open_n, open_skip, open_bad);
    int blk_n = 0, blk_bad = 0;
    for (int a0 : {20, 40})
      for (int F : {1, 5, 30})
        for (double fine : {5.0, 10.0})
          for (double coarse : {20.0, 40.0, 80.0})
            for (double ratio : {1.1, 1.189207115, 1.2}) {
                const std::vector<double> sr = fdtd::grading_ramp(fine, coarse, ratio);
                const int n = a0 + 2 * (int)sr.size() + F + 30;   // 30 coarse intervals after the block
                const std::vector<double> old = fdtd::graded_block_primal(n, a0, F, fine, coarse, sr);
                ++blk_n;
                bool same = false;
                try {
                    const AxisMesh a = build_axis(block_layout(n, a0, F, fine, coarse, ratio));
                    same = (int)a.dH.size() == n;
                    for (int k = 0; same && k < n; ++k) same = a.dH[k] == old[k + 1];
                } catch (const MeshError&) { same = false; }
                if (!same) {
                    ++blk_bad;
                    if (blk_bad <= 5) check(false, "block layout a=" + std::to_string(a0) + " F=" + std::to_string(F) + " fine=" +
                                                   std::to_string(fine) + " coarse=" + std::to_string(coarse) + " r=" + std::to_string(ratio));
                }
            }
    check(blk_bad == 0, "pbc block: " + std::to_string(blk_bad) + " of " + std::to_string(blk_n) + " layouts differ");
    std::printf("  pbc block: %d combinations, %d differ\n", blk_n, blk_bad);

    std::printf("%s: %d checks, %d failed\n", g_fail ? "FAIL" : "PASS", g_pass + g_fail, g_fail);
    return g_fail ? 1 : 0;
}
