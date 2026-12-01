#include "structure.hpp"
#include "z_anchor_planner.hpp"

#include <chrono>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>

namespace {
using namespace fdtd::anchor;
constexpr double nm = 1e-9;
constexpr Limits trial{4096, 16384}; // measurement budget, not a production cap

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

template<class F> void refuses(F operation, Failure kind) {
    try {
        operation();
    } catch (const Refusal& error) {
        require(error.kind == kind, error.what());
        return;
    }
    throw std::runtime_error("expected planner refusal");
}

struct Layout {
    int pml, source, reflect, gap, pad;
};

struct Fixture {
    Request req;
    fdtd::GridAxis axis;
    int first, last;
    double origin;
    std::vector<fdtd::AxisGuard> guards;

    Legacy legacy() const { return {axis, first, last, origin, guards}; }
};

Fixture fixture(double height_um, double coarse_nm, double fine_nm, Fraction ratio, Layout l) {
    Fixture f{};
    auto& r = f.req;
    r.half_height_m = 0.5 * height_um * 1e-6;
    r.coarse_m = coarse_nm * nm;
    r.fine_m = fine_nm * nm;
    r.ratio = ratio;
    const int src = l.pml + l.source, ref = src + l.reflect, start = ref + l.gap;
    const int tail = l.reflect + 8 + l.pml;
    const int cells = int(std::ceil((2 * r.half_height_m) / (fine_nm ? r.fine_m : r.coarse_m)));
    if (!fine_nm) {
        r.left_coarse = start;
        r.right_coarse = l.gap + tail;
        f.first = start;
        f.last = start + cells;
        f.origin = 0.5 * (f.first + f.last);
        f.axis = fdtd::make_uniform_axis(f.last + int(r.right_coarse), r.coarse_m);
        return f;
    }

    r.ramp_m = fdtd::grading_ramp(r.fine_m, r.coarse_m, double(ratio.numerator) / double(ratio.denominator));
    const int m = int(r.ramp_m.size()), block = 2 * l.pad + cells;
    const int trn = start + 2 * m + block + 1 + l.gap, n = trn + tail;
    r.left_coarse = start - 1;
    r.right_coarse = l.gap + tail + 1;
    r.pad = l.pad;
    f.first = start + m + l.pad;
    f.last = f.first + cells;
    f.axis = fdtd::make_axis_from_primal(
        fdtd::graded_block_primal(n, start, block, r.fine_m, r.coarse_m, r.ramp_m), r.coarse_m);
    f.origin = 0.5 * (f.axis.zH[f.first] + f.axis.zH[f.last]);
    f.guards = {{"low PML", 0, l.pml}, {"high PML", n + 1 - l.pml, n + 1},
                {"source", src - 2, src + 1}, {"reflection", ref - 2, ref + 1},
                {"transmission", trn - 2, trn + 1}, {"source line", 0, ref + 1},
                {"transmission tail", trn - 2, n + 1}};
    return f;
}

bool near(double a, double b) {
    return std::abs(a - b) <= 4 * std::numeric_limits<double>::epsilon() * std::max(std::abs(a), std::abs(b));
}

// Fixture-only oracle for the owner ruling. The future scene must apply this
// policy to its own resolved objects before calling the integer planner.
std::vector<double> fixture_faces(const fdtd::structure::Structure& s, double edge) {
    std::vector<double> faces, object_faces;
    for (const auto& object : s.objects) {
        double lo[3], hi[3];
        object.bbox(lo, hi);
        object_faces.push_back(s.m(lo[2]));
        object_faces.push_back(s.m(hi[2]));
    }
    for (const auto& layer : s.layers) {
        const double lower = s.m(layer.second.first), upper = s.m(layer.second.second);
        std::string why;
        if (lower < -edge && !near(lower, -edge)) why = "below simulated height";
        else if (upper > edge && !near(upper, edge)) why = "above simulated height";
        else if (!std::any_of(object_faces.begin(), object_faces.end(), [&](double f) { return near(f, lower); }) ||
                 !std::any_of(object_faces.begin(), object_faces.end(), [&](double f) { return near(f, upper); }))
            why = "unused or unmatched face";
        if (!why.empty()) throw std::runtime_error("FATAL: layer \"" + layer.first + "\": " + why);
        faces.push_back(lower);
        faces.push_back(upper);
    }
    return faces;
}

fdtd::structure::Structure read(const std::string& name) {
    fdtd::structure::Structure s;
    std::string error;
    if (!fdtd::structure::load(name, s, error)) throw std::runtime_error(error);
    return s;
}

std::uint64_t bits(double value) {
    std::uint64_t out;
    static_assert(sizeof(value) == sizeof(out));
    std::memcpy(&out, &value, sizeof(out));
    return out;
}

void identical(const Plan& a, const Plan& b) {
    require(a.reused == b.reused && a.origin_half == b.origin_half && a.first == b.first &&
            a.last == b.last && a.face_indices == b.face_indices && a.widths == b.widths,
            "repeat or face-order mismatch");
}

void verify_rebuild(const Fixture& f, const Plan& p) {
    std::vector<double> widths;
    for (auto tick : p.widths) widths.push_back(metres(product(2, tick)));
    const bool graded = f.req.fine_m > 0;
    const auto a = graded ? fdtd::make_axis_from_primal(widths, widths[0])
                          : fdtd::make_uniform_axis(int(widths.size()) - 2, widths[0]);
    const double origin = metres(p.origin_half), eps = 1e-12 * a.length();
    require(a.zH[p.first] - origin <= -f.req.half_height_m + eps &&
            a.zH[p.last] - origin >= f.req.half_height_m - eps, "floating reconstruction misses object edge");
    auto faces = f.req.faces_m;
    std::sort(faces.begin(), faces.end());
    faces.erase(std::unique(faces.begin(), faces.end()), faces.end());
    require(faces.size() == p.face_indices.size(), "unexpected number of face indices");
    for (std::size_t i = 0; i < faces.size(); ++i) {
        const auto k = p.face_indices[i];
        require(k >= p.first && k <= p.last && (i == 0 || k > p.face_indices[i - 1]), "face index order or range");
        require(std::abs(a.zH[k] - origin - faces[i]) <= eps, "floating reconstruction misses face");
        if (graded) require(p.widths[k] == quantize(f.req.fine_m, 36), "anchor containing interval is not pinned");
    }
    if (!graded) return;
    for (Tick k = 0; k <= f.req.left_coarse; ++k) require(widths[k] == a.coarse, "low coarse guard changed");
    for (Tick k = a.n + 1; k >= a.n - f.req.right_coarse + 1; --k)
        require(widths[k] == a.coarse, "high coarse guard changed");
    for (Tick q = 0; q < f.req.pad; ++q) {
        const auto h = quantize(f.req.fine_m, 36);
        require(p.widths[p.first - q - 1] == h && p.widths[p.last + q + 1] == h, "fine pad changed");
    }
    const auto r = f.req.ratio;
    require(a.max_ratio() <= double(r.numerator) / double(r.denominator) * (1.0 + 1e-9),
            "floating reconstruction exceeds ratio limit");
}

void transcript(std::ostream& out, const std::string& name, const Plan& p, const Fixture& f) {
    out << name << ' ' << p.first << ' ' << p.last;
    for (auto k : p.face_indices) out << ' ' << k;
    // Emit every binary64 value so the compiler comparison is exact.
    if (p.reused) {
        out << ' ' << std::hex << bits(f.origin);
        for (double width : f.axis.dH) out << ' ' << bits(width);
        for (double z : f.axis.zE) out << ' ' << bits(z);
        for (double z : f.axis.zH) out << ' ' << bits(z);
    } else {
        out << ' ' << std::hex << bits(metres(p.origin_half));
        for (auto tick : p.widths) out << ' ' << bits(metres(product(2, tick)));
    }
    out << std::dec << '\n';
}

void measure(const std::string& name, Fixture f, bool force, int repeats, bool expect_reuse, std::ostream& axes) {
    const auto legacy = f.legacy();
    Trace trace;
    const auto reference = plan(f.req, legacy, trial, trace, force);
    require(reference.reused == expect_reuse, "unexpected reuse/rebuild path");
    if (reference.reused)
        require(trace.gaps.empty() && trace.visited == 0 && trace.completed == 0 &&
                reference.widths.empty(), "reuse enumerated or rebuilt");
    else
        verify_rebuild(f, reference);
    std::vector<double> times;
    for (int i = 0; i < repeats; ++i) {
        const auto start = std::chrono::steady_clock::now();
        auto current = plan(f.req, legacy, trial, trace, force);
        const auto elapsed = std::chrono::steady_clock::now() - start;
        times.push_back(std::chrono::duration<double, std::micro>(elapsed).count());
        identical(reference, current);
    }
    const auto label = name + (force ? "/forced" : "");
    transcript(axes, label, reference, f);
    std::reverse(f.req.faces_m.begin(), f.req.faces_m.end());
    Trace reverse;
    identical(reference, plan(f.req, legacy, trial, reverse, force));
    std::sort(times.begin(), times.end());
    std::cout << std::fixed << std::setprecision(3) << label << " " << (reference.reused ? "reuse" : "rebuild")
              << " us median/max " << times[times.size() / 2] << '/' << times.back()
              << " widths " << (reference.reused ? f.axis.dH.size() : reference.widths.size())
              << " prefixes/candidates " << trace.visited << '/' << trace.completed
              << " separations before/after/prefix-pruned";
    for (const auto& gap : trace.gaps) std::cout << ' ' << gap.before << '/' << gap.after << '/' << gap.prefix_pruned;
    if (trace.gaps.empty()) std::cout << " 0/0/0";
    std::cout << '\n';
}

void check_issue282_column(Fixture f, const fdtd::structure::Structure& s) {
    f.req.faces_m = fixture_faces(s, f.req.half_height_m);
    Trace trace;
    const auto reuse = plan(f.req, f.legacy(), trial, trace);
    const auto rebuild = plan(f.req, f.legacy(), trial, trace, true);
    require(reuse.reused && !rebuild.reused && reuse.face_indices == rebuild.face_indices,
            "dyadic Ez control took the wrong path or moved a face");
    std::vector<double> widths;
    for (auto tick : rebuild.widths) widths.push_back(metres(product(2, tick)));
    const auto rebuilt = fdtd::make_axis_from_primal(widths, widths.front());
    fdtd::PolygonPrismShape lower, upper;
    lower.vx = upper.vx = {-8 * nm, 8 * nm, 8 * nm, -8 * nm};
    lower.vy = upper.vy = {-8 * nm, -8 * nm, 8 * nm, 8 * nm};
    lower.z0 = f.req.faces_m[0];
    lower.z1 = upper.z0 = f.req.faces_m[1];
    upper.z1 = f.req.faces_m[3];
    auto material = [&](double z) { return upper.inside(0, z, 0) ? 3 : lower.inside(0, z, 0) ? 2 : 0; };
    const Tick mid = reuse.first + 8;
    for (int k = 1; k <= f.axis.n + 1; ++k) {
        const Tick offset = k - mid;
        const int e = offset >= -5 && offset <= -1 ? 2 : offset >= 0 && offset <= 6 ? 3 : 0;
        const int h = offset >= -6 && offset <= -2 ? 2 : offset >= -1 && offset <= 6 ? 3 : 0;
        require(material(f.axis.zE[k] - f.origin) == e &&
                material(rebuilt.zE[k] - metres(rebuild.origin_half)) == e, "dyadic Ex/Ey column");
        if (k <= f.axis.n)
            require(material(f.axis.zH[k] - f.origin) == h &&
                    material(rebuilt.zH[k] - metres(rebuild.origin_half)) == h, "dyadic Ez column");
    }
    std::cout << "[OK] #282 host reuse/forced rebuild Ex/Ey/Ez column; anchored Ez 2,3,3\n";
}

void layer_refusal(const std::string& name, const fdtd::structure::Structure& s, double edge,
                   const char* layer, const char* cause, int repeats) {
    std::vector<double> times;
    const std::string expected = std::string("FATAL: layer \"") + layer + "\": " + cause;
    for (int i = 0; i < repeats; ++i) {
        const auto start = std::chrono::steady_clock::now();
        try {
            fixture_faces(s, edge);
        } catch (const std::runtime_error& error) {
            const auto elapsed = std::chrono::steady_clock::now() - start;
            times.push_back(std::chrono::duration<double, std::micro>(elapsed).count());
            require(error.what() == expected, error.what());
            continue;
        }
        throw std::runtime_error("expected declaration refusal");
    }
    std::sort(times.begin(), times.end());
    std::cout << name << " fixture validation refused; us median/max "
              << times[times.size() / 2] << '/' << times.back() << "; " << expected
              << "; planner not called\n";
}

void measure_uniform_refusal(Fixture f, int repeats) {
    const auto legacy = f.legacy();
    Trace trace;
    std::vector<double> times;
    for (int i = 0; i < repeats; ++i) {
        const auto start = std::chrono::steady_clock::now();
        refuses([&] { plan(f.req, legacy, trial, trace); }, Failure::construction);
        const auto elapsed = std::chrono::steady_clock::now() - start;
        times.push_back(std::chrono::duration<double, std::micro>(elapsed).count());
    }
    std::sort(times.begin(), times.end());
    std::cout << "issue282-uniform construction refusal us median/max "
              << times[times.size() / 2] << '/' << times.back()
              << " prefixes/candidates " << trace.visited << '/' << trace.completed
              << " separations before/after/prefix-pruned";
    for (const auto& gap : trace.gaps) std::cout << ' ' << gap.before << '/' << gap.after << '/' << gap.prefix_pruned;
    std::cout << '\n';
}

void units(std::ostream& axes) {
    require(quantize(metres(1), 36) == 0 && quantize(metres(3), 36) == 2 &&
            quantize(metres(-1), 36) == 0 && quantize(metres(-3), 36) == -2, "nearest-even ties");
    require(bits(metres(tick_min)) == bits(-67'108'864.0 / 1e9) &&
            bits(metres(137438953472)) == bits(1e-9), "exact rational conversion");
    require(less_equal({tick_max - 2, tick_max - 1}, {tick_max - 1, tick_max}) &&
            !less_equal({tick_max - 1, tick_max}, {tick_max - 2, tick_max - 1}), "large fraction comparison");
    refuses([] { add(tick_max, 1); }, Failure::arithmetic);
    refuses([] { sub(0, tick_min); }, Failure::arithmetic);
    refuses([] { product(tick_max, 2); }, Failure::arithmetic);
    refuses([] { quantize(1.0, 37); }, Failure::arithmetic);
    refuses([] { allowed_ratio({tick_max - 2, tick_max - 3}); }, Failure::arithmetic);
    refuses([] { allowed_ratio({1, 1}); }, Failure::input);

    Trace t;
    const Layout layout{4, 4, 4, 8, 2};
    auto u = fixture(0.02, 2, 0, {6, 5}, layout);
    u.req.faces_m = {-9 * nm, 9 * nm};
    u.req.nz_min = 100;
    auto p = plan(u.req, u.legacy(), trial, t);
    require(!p.reused && p.last - p.first == 11 && p.widths.size() == 102, "uniform phase or --nz bound");
    verify_rebuild(u, p);
    u.req.faces_m = {-9.75 * nm, 9.75 * nm};
    refuses([&] { plan(u.req, u.legacy(), trial, t, true); }, Failure::construction);
    u.req.faces_m = {-9.6875 * nm, 9.6875 * nm};
    p = plan(u.req, u.legacy(), trial, t);
    require(p.widths.front() == quantize(1.9375 * nm, 36), "uniform spacing rebuild");
    u.req.faces_m = {1 * nm};
    p = plan(u.req, u.legacy(), trial, t);
    require(p.widths.front() == quantize(2 * nm, 36), "single anchor changed width");
    u.req.faces_m = {-9 * nm, 0, 9 * nm};
    refuses([&] { plan(u.req, u.legacy(), trial, t, true); }, Failure::construction);
    u.req.faces_m = {-9 * nm, 9 * nm};
    refuses([&] { plan(u.req, u.legacy(), {10, 100}, t, true); }, Failure::capacity);
    u.req.faces_m = {0, std::nextafter(0.0, 1.0)};
    refuses([&] { plan(u.req, u.legacy(), trial, t, true); }, Failure::arithmetic);

    auto g = fixture(0.08, 8, 2, {1189207115, 1000000000}, {64, 4, 20, 40, 2});
    g.req.faces_m = {-9.625 * nm, 9.625 * nm};
    p = plan(g.req, g.legacy(), trial, t);
    require(!p.reused && p.face_indices[1] - p.face_indices[0] == 10, "19.25 nm alternative separation");
    verify_rebuild(g, p);
    transcript(axes, "graded-independent-19.25nm", p, g);
    g.req.faces_m = {-9.5 * nm, 9.5 * nm};
    refuses([&] { plan(g.req, g.legacy(), trial, t, true); }, Failure::construction);
    g.req.faces_m = {0, metres(product(4, quantize(2 * nm, 36)) + 1)};
    refuses([&] { plan(g.req, g.legacy(), trial, t, true); }, Failure::construction);
    g.req.faces_m = {0, 20 * nm, 40 * nm};
    refuses([&] { plan(g.req, g.legacy(), {4096, 1}, t, true); }, Failure::capacity);
    g.req.faces_m = {0, 20 * nm};
    g.req.ramp_m.clear();
    refuses([&] { plan(g.req, g.legacy(), trial, t, true); }, Failure::construction);
}

} // namespace

int main(int argc, char** argv) try {
    require(argc == 4, "usage: o3_anchor_planner_test fixture-dir repeats axis-dump");
    std::ofstream axes(argv[3], std::ios::binary);
    require(bool(axes), "cannot open axis transcript");
    const auto file = [&](const std::string& name) { return read(std::string(argv[1]) + "/" + name + ".json"); };
    const int repeats = std::stoi(argv[2]);
    require(repeats > 0, "nonpositive repetition count");
    units(axes);
    const Layout defaults{12, 4, 3, 4, 2};
    const double dyadic = std::ldexp(1.0, -29);
    auto run = [&](const std::string& name, Fixture f, const fdtd::structure::Structure& s,
                   bool reuse_expected, bool force) {
        f.req.faces_m = fixture_faces(s, f.req.half_height_m);
        measure(name, f, false, repeats, reuse_expected, axes);
        if (force) measure(name, f, true, repeats, false, axes);
    };
    run("example07", fixture(.12, 5, 0, {6, 5}, defaults),
        read("examples/07_structure_file/structures/pbc_metasurface.json"), true, true);
    run("example05-stage1", fixture(.3, 2.5, 0, {6, 5}, {96, 16, 40, 80, 2}), file("stage1"), true, true);
    run("example05-stage2", fixture(.3, 5, 1.25, {6, 5}, {48, 8, 20, 40, 2}), file("stage2"), true, true);
    auto issue = fixture(16 * dyadic * 1e6, dyadic * 1e9 * 81 / 64, dyadic * 1e9,
                         {9, 8}, {24, 4, 20, 20, 2});
    run("issue282-graded", issue, file("issue282"), true, true);
    check_issue282_column(issue, file("issue282"));
    auto issue_uniform = fixture(16 * dyadic * 1e6, dyadic * 1e9 * 81 / 64, 0, {9, 8}, {24, 4, 20, 20, 2});
    issue_uniform.req.faces_m = fixture_faces(file("issue282"), issue_uniform.req.half_height_m);
    measure_uniform_refusal(issue_uniform, repeats);
    const auto converted = fixture(.04, 2, 0, {6, 5}, defaults);
    run("converted-aligned", converted, file("converted_aligned"), true, true);
    run("converted-offgrid", converted, file("converted_offgrid"), false, false);
    run("python-stack-um", converted, file("python_stack_um"), true, true);
    layer_refusal("converted-unused", file("converted_unused"), converted.req.half_height_m,
                  "unused", "unused or unmatched face", repeats);
    layer_refusal("converted-above", file("converted_above"), converted.req.half_height_m,
                  "above", "above simulated height", repeats);
    layer_refusal("converted-below", file("converted_below"), converted.req.half_height_m,
                  "below", "below simulated height", repeats);
    layer_refusal("converted-reduced-height", file("converted_aligned"), 9 * nm,
                  "lower", "below simulated height", repeats);
    axes.close();
    require(bool(axes), "cannot write axis transcript");
    std::cout << "[OK] O3 anchor planner host tests\n";
} catch (const std::exception& error) {
    std::cerr << "[FAIL] " << error.what() << '\n';
    return 1;
}
