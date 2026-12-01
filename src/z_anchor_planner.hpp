#pragma once

// Host-only O3 planning. Integer lengths are primal ticks (2^-36 nm); plane
// coordinates and the origin use half ticks. No scene or CUDA entry point.
#include "grid_axis.hpp"

#include <cstdint>
#include <limits>
#include <numeric>
#include <utility>

namespace fdtd::anchor {
using Tick = std::int64_t;
constexpr Tick tick_max = (std::numeric_limits<Tick>::max)();
constexpr Tick tick_min = (std::numeric_limits<Tick>::min)();

enum class Failure { input, arithmetic, capacity, construction };

struct Refusal : std::runtime_error {
    Failure kind;
    Refusal(Failure why, const char* message) : std::runtime_error(message), kind(why) {}
};

inline Tick add(Tick a, Tick b) {
    if ((b > 0 && a > tick_max - b) || (b < 0 && a < tick_min - b))
        throw Refusal(Failure::arithmetic, "anchor planner: tick addition overflow");
    return a + b;
}
inline Tick sub(Tick a, Tick b) {
    if ((b > 0 && a < tick_min + b) || (b < 0 && a > tick_max + b))
        throw Refusal(Failure::arithmetic, "anchor planner: tick subtraction overflow");
    return a - b;
}
inline Tick product(Tick a, Tick b) { // nonnegative operands
    if (a != 0 && b > tick_max / a)
        throw Refusal(Failure::arithmetic, "anchor planner: tick product overflow");
    return a * b;
}
inline Tick ceil_div(Tick x, Tick y) { return x / y + (x % y != 0); } // x >= 0, y > 0
inline Tick distance(Tick a, Tick b) { return a >= b ? sub(a, b) : sub(b, a); }

inline Tick quantize(double metres, int exponent) {
    const double x = std::ldexp(metres * 1e9, exponent);
    if (!std::isfinite(x) || x < -0x1p63 || x >= 0x1p63)
        throw Refusal(Failure::arithmetic, "anchor planner: coordinate outside lattice range");
    const double base = std::floor(x);
    const Tick whole = static_cast<Tick>(base);
    const double rem = x - base;
    return add(whole, rem > 0.5 || (rem == 0.5 && whole % 2 != 0));
}

// Convert half ticks / (2^37 * 10^9) to binary64 with one nearest-even rounding.
// The remainder stays below 10^9 and the significand stays at or below 2^53.
inline double metres(Tick half_ticks) {
    if (half_ticks == 0) return 0.0;
    constexpr std::uint64_t divisor = 1000000000;
    const std::uint64_t magnitude = half_ticks < 0
        ? std::uint64_t(-(half_ticks + 1)) + 1 : std::uint64_t(half_ticks);
    std::uint64_t significand = magnitude / divisor, rem = magnitude % divisor;
    int exponent = -37;
    while (significand < (std::uint64_t{1} << 52)) {
        rem *= 2;
        significand = significand * 2 + rem / divisor;
        rem %= divisor;
        --exponent;
    }
    if (rem * 2 > divisor || (rem * 2 == divisor && significand % 2)) ++significand;
    return std::ldexp(half_ticks < 0 ? -double(significand) : double(significand), exponent);
}

struct Fraction { Tick numerator, denominator; };

// Continued-fraction comparison. Each reciprocal reverses the ordering.
inline bool less_equal(Fraction a, Fraction b) {
    bool inverted = false;
    for (;;) {
        const Tick aq = a.numerator / a.denominator, bq = b.numerator / b.denominator;
        if (aq != bq) return inverted ? aq > bq : aq < bq;
        const Tick ar = a.numerator % a.denominator, br = b.numerator % b.denominator;
        if (ar == 0 || br == 0) return inverted ? br == 0 : ar == 0;
        a = {a.denominator, ar};
        b = {b.denominator, br};
        inverted = !inverted;
    }
}

inline Fraction allowed_ratio(Fraction nominal) {
    if (nominal.denominator <= 0 || nominal.numerator <= nominal.denominator ||
        !less_equal(nominal, {6'000'000'000'006LL, 5'000'000'000'000LL}))
        throw Refusal(Failure::input, "anchor planner: invalid nominal grading ratio");
    auto cancel = [](Tick& a, Tick& b) {
        const Tick g = std::gcd(a, b);
        a /= g;
        b /= g;
    };
    Tick p = nominal.numerator, q = nominal.denominator;
    Tick allowance_num = 1'000'000'001, allowance_den = 1'000'000'000;
    cancel(p, q);
    cancel(p, allowance_den);
    cancel(allowance_num, q);
    return {product(p, allowance_num), product(q, allowance_den)};
}

struct Request {
    double half_height_m = 0, coarse_m = 0, fine_m = 0;
    Fraction ratio{6, 5}; // canonical decimal p/q supplied with the nominal ramp
    std::vector<double> ramp_m; // existing nominal fine-to-coarse ramp, in increasing order
    std::vector<double> faces_m; // resolved, eligible declared faces (duplicates allowed)
    Tick left_coarse = 0, right_coarse = 0, pad = 0, nz_min = 0;
};

struct Legacy {
    const GridAxis& axis;
    int first, last; // inclusive zH indices of the object region
    double origin;  // metres for graded, cell units for uniform, as used by material fill
    std::vector<AxisGuard> guards; // all named coarse ranges from the scene layout
};

struct Limits { Tick widths, states; }; // caller supplied until the limits are frozen
struct GapTrace { Tick before = 0, after = 0, prefix_pruned = 0; };
struct Trace { std::vector<GapTrace> gaps; Tick visited = 0, completed = 0; };

struct Plan {
    bool reused = false;
    Tick origin_half = 0; // subtract from zH positions measured from the low domain boundary
    Tick first = 0, last = 0;
    std::vector<Tick> face_indices;
    std::vector<Tick> widths; // dH[0..Nz+1], including the two virtual widths; empty on reuse
};

namespace detail {
inline double relative_plane(const Legacy& legacy, int k) {
    return legacy.axis.graded ? legacy.axis.zH[k] - legacy.origin
                              : (double(k) - legacy.origin) * legacy.axis.coarse;
}

inline bool reuse(const Request& req, const Legacy& legacy, const std::vector<double>& faces, Plan& out) {
    const auto& axis = legacy.axis;
    const double tolerance = 1e-12 * axis.length();
    if (!(tolerance > 0) || !std::isfinite(tolerance) ||
        relative_plane(legacy, legacy.first) > -req.half_height_m + tolerance ||
        relative_plane(legacy, legacy.last) < req.half_height_m - tolerance)
        return false;
    if (axis.graded) {
        const double nominal = double(req.ratio.numerator) / double(req.ratio.denominator);
        if (!(axis.max_ratio() <= nominal * (1.0 + 1e-9)) ||
            !check_axis_guards(axis, legacy.guards).empty())
            return false;
    }
    if (axis.n < req.nz_min) return false;
    int k = legacy.first;
    for (double face : faces) {
        while (k < legacy.last &&
               std::abs(relative_plane(legacy, k + 1) - face) < std::abs(relative_plane(legacy, k) - face))
            ++k;
        const double step = std::min(axis.dE[std::max(k, 1)], axis.dE[k + 1]);
        const double residual = std::abs(relative_plane(legacy, k) - face);
        if (!(residual <= tolerance && residual < 0.25 * step) ||
            (!out.face_indices.empty() && k <= out.face_indices.back()))
            return false;
        out.face_indices.push_back(k);
    }
    out.reused = true;
    out.first = legacy.first;
    out.last = legacy.last;
    return true;
}

struct Range {
    Tick lo, hi;
    Tick size() const { return hi < lo ? 0 : add(hi - lo, 1); }
};

inline void visit(Trace& trace, Limits limits) {
    if (trace.visited == limits.states)
        throw Refusal(Failure::capacity, "anchor planner: search capacity exceeded");
    ++trace.visited;
}

inline Tick width_count(Tick real, const Request& r, Limits limits) {
    const Tick count = add(std::max(real, r.nz_min), 2);
    if (count > limits.widths || std::uint64_t(count) > std::vector<Tick>().max_size())
        throw Refusal(Failure::capacity, "anchor planner: width capacity exceeded");
    return count;
}

inline Range band(Tick nominal, Tick ceiling = tick_max) {
    // ceil(0.95h) and floor(1.05h), without overflow-prone multiplication.
    return {nominal - nominal / 20, std::min(add(nominal, nominal / 20), ceiling)};
}

struct Candidate {
    Tick deviation, cells, shift, first_half;
    std::vector<Tick> indices, fine;
};

inline bool prefer(const Candidate& a, const Candidate& b, bool graded) {
    if (graded && a.cells != b.cells) return a.cells < b.cells;
    if (a.deviation != b.deviation) return a.deviation < b.deviation;
    if (a.cells != b.cells) return a.cells < b.cells;
    if (a.shift != b.shift) return a.shift < b.shift;
    if (!graded && a.first_half != b.first_half) return a.first_half < b.first_half;
    return a.indices < b.indices;
}

inline Candidate uniform(Tick h, Tick edge, const std::vector<Tick>& faces, Tick old_first,
                         Limits limits, Trace& trace) {
    Candidate best{};
    const auto bounds = band(h);
    const Tick span = sub(faces.back(), faces.front());
    const Range counts = span == 0 ? Range{1, 1}
        : Range{ceil_div(span, product(2, bounds.hi)), span / product(2, bounds.lo)};
    if (span != 0) {
        trace.gaps.resize(faces.size()); // outer span, then each adjacent gap
        trace.gaps[0].before = counts.size();
    }
    for (Tick n = counts.lo; n <= counts.hi; n = add(n, 1)) {
        visit(trace, limits);
        if (span != 0 && (span % product(2, n) != 0)) continue;
        const Tick width = span == 0 ? h : span / product(2, n);
        const Tick step = product(2, width);
        bool valid = true;
        if (span != 0) {
            ++trace.gaps[0].after;
            for (std::size_t i = 1; i < faces.size(); ++i) {
                auto& gap = trace.gaps[i];
                ++gap.before;
                if (sub(faces[i], faces[i - 1]) % step != 0) { valid = false; break; }
                ++gap.after;
            }
        }
        if (!valid) continue;
        const Tick left = ceil_div(add(faces.front(), edge), step);
        const Tick first = sub(faces.front(), product(left, step));
        const Tick cells = ceil_div(sub(edge, first), step);
        Candidate next{distance(width, h), cells, distance(first, old_first), first, {}, {width}};
        for (Tick f : faces) next.indices.push_back(sub(f, first) / step);
        ++trace.completed;
        if (best.fine.empty() || prefer(next, best, false)) best = std::move(next);
    }
    return best;
}

// A graded gap has pinned h at each anchor. The two half-widths contribute
// exactly h. The intervening intervals lie inside the object block, so the
// pads, which lie outside it, never consume an adjustable interval.
inline Candidate graded(const Request& req, Tick h, Tick coarse, Tick edge, const std::vector<Tick>& faces,
                        const std::vector<Tick>& ramp, Tick old_first, Limits limits, Trace& trace) {
    const auto ratio = allowed_ratio(req.ratio);
    const auto bounds = band(h, coarse - 1);
    auto compatible = [&](Tick a, Tick b) { return less_equal({std::max(a, b), std::min(a, b)}, ratio); };
    Tick previous = h;
    for (const Tick width : ramp) {
        if (width <= 0 || width < previous || width >= coarse || !compatible(previous, width))
            throw Refusal(Failure::construction, "anchor planner: invalid quantized ramp interval or fine join");
        previous = width;
    }
    if (!compatible(previous, coarse))
        throw Refusal(Failure::construction, "anchor planner: invalid coarse ramp join");

    const Tick nominal_step = product(2, h);
    const Tick left = ceil_div(add(faces.front(), edge), nominal_step);
    const Tick right = ceil_div(sub(edge, faces.back()), nominal_step);
    const Tick first_half = sub(faces.front(), product(left, nominal_step));
    const Tick extensions = add(left, right);
    const Tick envelope = add(edge, product(2, bounds.hi)) / bounds.lo;
    const Tick gap_count = Tick(faces.size()) - 1;
    std::vector<Range> ranges;
    std::vector<Tick> remainders;
    for (Tick i = 0; i < gap_count; ++i) {
        const Tick span = sub(faces[i + 1], faces[i]);
        if (span % 2)
            throw Refusal(Failure::construction, "anchor planner: graded face gap is an odd number of half ticks");
        const Tick length = span / 2;
        const Range raw{ceil_div(length, bounds.hi), length / bounds.lo};
        const Tick rem = sub(length, h);
        const Range tight = rem < 0 ? Range{1, 0} :
            Range{std::max(raw.lo, add(1, ceil_div(rem, bounds.hi))),
                  std::min(raw.hi, add(1, rem / bounds.lo))};
        trace.gaps.push_back({raw.size(), tight.size(), 0});
        ranges.push_back(tight);
        remainders.push_back(rem);
    }

    std::vector<Tick> suffix(faces.size(), 0);
    for (Tick i = gap_count; i > 0; --i) {
        if (ranges[i - 1].size() == 0) return {};
        suffix[i - 1] = add(suffix[i], ranges[i - 1].lo);
    }
    const Tick overhead = add(add(req.left_coarse, req.right_coarse),
                              add(product(2, add(req.pad, Tick(ramp.size()))), 1));
    width_count(add(overhead, add(extensions, suffix[0])), req, limits);

    Candidate best{};
    std::vector<Tick> selection(faces.size(), 0), prefix(faces.size(), 0);
    if (gap_count) selection[0] = ranges[0].lo;
    Tick i = 0;
    while (i >= 0) {
        if (i == gap_count) {
            ++trace.completed;
            const Tick cells = add(extensions, prefix[i]);
            width_count(add(overhead, cells), req, limits);
            Candidate next{0, cells, distance(first_half, old_first), first_half, {left}, {}};
            next.fine.assign(static_cast<std::size_t>(add(add(req.pad, left), 1)), h);
            bool valid = true;
            for (Tick g = 0; g < gap_count && valid; ++g) {
                const Tick count = selection[g] - 1;
                if (count > 0) {
                    const Tick quotient = remainders[g] / count, tail = remainders[g] % count;
                    Tick error = 0;
                    for (Tick k = 0; k < count; ++k) {
                        // Equivalent to accumulating tail and subtracting count on carry.
                        const bool carry = error >= count - tail;
                        error = carry ? error - (count - tail) : error + tail;
                        const Tick width = quotient + carry;
                        if (!compatible(next.fine.back(), width)) { valid = false; break; }
                        next.deviation = std::max(next.deviation, distance(width, h));
                        next.fine.push_back(width);
                    }
                }
                valid = valid && compatible(next.fine.back(), h);
                next.fine.push_back(h);
                next.indices.push_back(add(left, prefix[g + 1]));
            }
            if (valid) {
                next.fine.insert(next.fine.end(), static_cast<std::size_t>(add(right, req.pad)), h);
                if (best.fine.empty() || prefer(next, best, true)) best = std::move(next);
            }
            --i;
        } else if (selection[i] > ranges[i].hi) {
            --i;
        } else {
            visit(trace, limits);
            prefix[i + 1] = add(prefix[i], selection[i]);
            const Tick minimum = add(extensions, add(prefix[i + 1], suffix[i + 1]));
            if (minimum > envelope || (!best.fine.empty() && minimum > best.cells)) {
                // All later choices at this depth are at least as large.
                trace.gaps[i].prefix_pruned = add(trace.gaps[i].prefix_pruned, add(ranges[i].hi - selection[i], 1));
                --i;
            } else {
                ++i;
                if (i < gap_count) {
                    selection[i] = ranges[i].lo;
                    continue;
                }
                continue;
            }
        }
        if (i >= 0) selection[i] = add(selection[i], 1);
    }
    return best;
}
} // namespace detail

inline Plan plan(const Request& req, const Legacy& legacy, Limits limits, Trace& trace,
                 bool force_construction = false) {
    trace = {};
    const auto& axis = legacy.axis;
    if (!(req.half_height_m > 0) || !std::isfinite(req.half_height_m) ||
        !(req.coarse_m > 0) || !std::isfinite(req.coarse_m) ||
        !std::isfinite(req.fine_m) || req.fine_m < 0 || req.fine_m >= req.coarse_m ||
        req.left_coarse < 0 || req.right_coarse < 0 || req.pad < 0 || req.nz_min < 0 ||
        limits.widths < 3 || limits.states < 1 || legacy.first < 0 ||
        legacy.last <= legacy.first || legacy.last > axis.n || !std::isfinite(legacy.origin) ||
        axis.n < 1 || axis.dH.size() < std::size_t(axis.n) + 2 ||
        axis.dE.size() < std::size_t(axis.n) + 2 || axis.zH.size() < std::size_t(axis.n) + 2 ||
        axis.graded != (req.fine_m > 0) || axis.coarse != req.coarse_m)
        throw Refusal(Failure::input, "anchor planner: invalid request, legacy axis, or limits");
    if (axis.graded && (req.ratio.denominator <= 0 || req.ratio.numerator <= req.ratio.denominator ||
        !less_equal(req.ratio, {6'000'000'000'006LL, 5'000'000'000'000LL})))
        throw Refusal(Failure::input, "anchor planner: invalid nominal grading ratio");
    for (double f : req.faces_m)
        if (!std::isfinite(f) || std::abs(f) - req.half_height_m > 4 * std::numeric_limits<double>::epsilon() * req.half_height_m)
            throw Refusal(Failure::input, "anchor planner: face outside object height or nonfinite");

    auto faces = req.faces_m;
    std::sort(faces.begin(), faces.end());
    faces.erase(std::unique(faces.begin(), faces.end()), faces.end());
    Plan out;
    if (faces.empty()) {
        out.reused = true;
        out.first = legacy.first;
        out.last = legacy.last;
        return out;
    }
    if (!force_construction && detail::reuse(req, legacy, faces, out)) return out;
    out.face_indices.clear();
    if (faces.size() > static_cast<std::uint64_t>(limits.widths) ||
        req.ramp_m.size() > static_cast<std::uint64_t>(limits.widths))
        throw Refusal(Failure::capacity, "anchor planner: face or ramp capacity exceeded");

    const Tick coarse = quantize(req.coarse_m, 36);
    const Tick h = axis.graded ? quantize(req.fine_m, 36) : coarse;
    const Tick edge = quantize(req.half_height_m, 37);
    if (h <= 0 || edge <= 0 || (axis.graded && h >= coarse))
        throw Refusal(Failure::arithmetic, "anchor planner: spacing or height collapses on the lattice");

    std::vector<Tick> anchors, ramp;
    for (double f : faces) {
        const Tick t = quantize(std::clamp(f, -req.half_height_m, req.half_height_m), 37);
        if (!anchors.empty() && t <= anchors.back())
            throw Refusal(Failure::arithmetic, "anchor planner: distinct faces collapse on the lattice");
        anchors.push_back(t);
    }
    if (axis.graded)
        for (double w : req.ramp_m) ramp.push_back(quantize(w, 36));
    const Tick old_first = quantize(detail::relative_plane(legacy, legacy.first), 37);
    const auto selected = axis.graded
        ? detail::graded(req, h, coarse, edge, anchors, ramp, old_first, limits, trace)
        : detail::uniform(h, edge, anchors, old_first, limits, trace);
    if (selected.fine.empty())
        throw Refusal(Failure::construction, "anchor planner: no feasible anchor construction");

    const Tick width = axis.graded ? coarse : selected.fine.front();
    const Tick side = axis.graded ? add(Tick(ramp.size()), req.pad) : 0;
    out.first = add(req.left_coarse, add(side, axis.graded ? 1 : 0));
    out.last = add(out.first, selected.cells);
    const Tick real = axis.graded
        ? add(add(out.last, side), req.right_coarse)
        : add(out.last, req.right_coarse);
    out.widths.assign(static_cast<std::size_t>(detail::width_count(real, req, limits)), width);
    if (axis.graded) {
        auto at = out.widths.begin() + add(req.left_coarse, 1);
        at = std::copy(ramp.rbegin(), ramp.rend(), at);
        at = std::copy(selected.fine.begin(), selected.fine.end(), at);
        std::copy(ramp.begin(), ramp.end(), at);
    }

    // zH[0] = 0 and the zH step is half the sum of adjacent primal widths.
    // Independently reconstruct every assigned index in the final padded axis.
    Tick plane = 0;
    Tick length = 0;
    for (std::size_t k = 1; k + 1 < out.widths.size(); ++k) length = add(length, out.widths[k]);
    const double tolerance = 1e-12 * metres(product(2, length));
    std::size_t face = 0;
    for (Tick k = 0; k + 1 < Tick(out.widths.size()); ++k) {
        if (k > 0) plane = add(plane, add(out.widths[k - 1], out.widths[k]));
        if (k == out.first) out.origin_half = sub(plane, selected.first_half);
        if (face < anchors.size() && k == add(out.first, selected.indices[face])) {
            const auto at = static_cast<std::size_t>(k);
            const Tick step = add(out.widths[at], std::min(out.widths[at == 0 ? at : at - 1], out.widths[at + 1]));
            const double residual = std::abs(metres(sub(plane, out.origin_half)) - faces[face]);
            if (!(residual <= tolerance && residual < 0.25 * metres(step)))
                throw Refusal(Failure::construction, "anchor planner: reconstructed face residual exceeds bound");
            out.face_indices.push_back(k);
            ++face;
        }
        if (k == out.last && sub(plane, out.origin_half) < edge)
            throw Refusal(Failure::construction, "anchor planner: reconstructed object interval misses upper edge");
    }
    if (face != anchors.size())
        throw Refusal(Failure::construction, "anchor planner: reconstructed axis misses an anchor index");
    return out;
}

} // namespace fdtd::anchor
