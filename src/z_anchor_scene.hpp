#pragma once

#include "structure.hpp"
#include "z_anchor_planner.hpp"

#include <cstdlib>

namespace fdtd::anchor {

struct NamedFace {
    double z;
    std::vector<std::string> layers;
};

inline bool same_face(double a, double b) {
    return std::abs(a - b) <= 4 * std::numeric_limits<double>::epsilon() *
                               std::max(std::abs(a), std::abs(b));
}

inline std::vector<NamedFace> declared_faces(const structure::Structure& s, double half_height) {
    std::vector<NamedFace> faces;
    if (s.layers.empty()) return faces;
    std::vector<double> object_faces;
    for (const auto& object : s.objects) {
        double lo[3], hi[3];
        object.bbox(lo, hi);
        object_faces.push_back(s.m(lo[2]));
        object_faces.push_back(s.m(hi[2]));
    }
    std::sort(object_faces.begin(), object_faces.end());
    auto used = [&](double z) {
        auto at = std::lower_bound(object_faces.begin(), object_faces.end(), z);
        return (at != object_faces.end() && same_face(z, *at)) ||
               (at != object_faces.begin() && same_face(z, *(at - 1)));
    };
    std::vector<std::pair<double, std::string>> named;
    for (const auto& layer : s.layers) {
        const double low = s.m(layer.second.first), high = s.m(layer.second.second);
        const auto label = "structure layer \"" + layer.first + "\"";
        if (high > half_height && !same_face(high, half_height))
            throw std::runtime_error(label + " extends above simulated height");
        if (low < -half_height && !same_face(low, -half_height))
            throw std::runtime_error(label + " extends below simulated height");
        if (!used(low) || !used(high))
            throw std::runtime_error(label + " has an unused endpoint");
        named.emplace_back(low, layer.first);
        named.emplace_back(high, layer.first);
    }
    std::sort(named.begin(), named.end());
    for (const auto& face : named) {
        if (faces.empty() || !same_face(faces.back().z, face.first))
            faces.push_back({face.first, {}});
        faces.back().layers.push_back(face.second);
    }
    return faces;
}

// Canonical shortest decimal for the same binary64 ratio used by grading_ramp.
inline Fraction decimal_ratio(double ratio) {
    char decimal[32];
    if (!(ratio > 1.0 && ratio <= kMaxGradingRatio * (1.0 + 1e-12)))
        throw Refusal(Failure::input, "anchor planner: invalid nominal grading ratio");
    for (int digits = 2; digits <= std::numeric_limits<double>::max_digits10; ++digits) {
        std::snprintf(decimal, sizeof(decimal), "%.*g", digits, ratio);
        if (std::strtod(decimal, nullptr) == ratio) break;
    }
    Tick numerator = 0, denominator = 1;
    bool fractional = false;
    for (const char* p = decimal; *p; ++p) {
        if (*p == '.') { fractional = true; continue; }
        numerator = add(product(numerator, 10), *p - '0');
        if (fractional) denominator = product(denominator, 10);
    }
    const Tick common = std::gcd(numerator, denominator);
    return {numerator / common, denominator / common};
}

inline double fill_plane(const GridAxis& axis, double origin, int k) {
    return axis.graded ? axis.zH[k] - origin : (double(k) - origin) * axis.coarse;
}

inline void check_realized(const Request& req, const Legacy& realized,
                           const Plan& plan, const std::vector<NamedFace>& faces) {
    const auto& axis = realized.axis;
    const double tolerance = 1e-12 * axis.length();
    const int first = realized.first, last = realized.last;
    if (axis.n < req.nz_min || first < 0 || first >= last || last > axis.n ||
        first != plan.first || last != plan.last)
        throw std::runtime_error("z-interface-axis: invalid reconstructed object indices or Nz");
    const auto guard_error = check_axis_guards(axis, realized.guards);
    if (!guard_error.empty()) throw std::runtime_error(guard_error);
    if (!axis.graded && (axis.coarse < 0.95 * req.coarse_m - metres(2) ||
                         axis.coarse > 1.05 * req.coarse_m + metres(2)))
        throw std::runtime_error("z-interface-axis: uniform spacing outside requested band");

    const double ratio_limit = double(req.ratio.numerator) / double(req.ratio.denominator) * (1.0 + 1e-9);
    const auto fail_interval = [](int k, const char* why) {
        throw std::runtime_error("z-interface-axis: primal interval " + std::to_string(k) + why);
    };
    for (int k = 0; k <= axis.n + 1; ++k) {
        const double d = axis.dH[k];
        if (!(d > 0.0) || !std::isfinite(d) || !(axis.dE[k] > 0.0) || !std::isfinite(axis.dE[k]))
            fail_interval(k, " has a nonpositive or nonfinite spacing");
        if (k > 0 && std::max(d, axis.dH[k - 1]) / std::min(d, axis.dH[k - 1]) > ratio_limit)
            fail_interval(k, " exceeds the neighbour ratio");
        if (axis.graded && k >= first - req.pad && k <= last + req.pad) {
            const double slack = metres(2);
            if (d < 0.95 * req.fine_m - slack || d > 1.05 * req.fine_m + slack || d >= axis.coarse)
                fail_interval(k, " outside the fine-width band");
            if ((k < first || k > last) && std::abs(d - req.fine_m) > slack)
                fail_interval(k, " differs from the nominal pad width");
        }
    }
    if (plan.face_indices.size() != faces.size())
        throw std::runtime_error("z-interface-axis: incomplete face assignment");
    int previous = first - 1;
    for (std::size_t i = 0; i < faces.size(); ++i) {
        const int k = int(plan.face_indices[i]);
        const bool valid = k > previous && k >= first && k <= last;
        const double residual = valid ? std::abs(fill_plane(axis, realized.origin, k) - faces[i].z) : std::numeric_limits<double>::infinity();
        if (!valid || !(residual <= tolerance && residual < 0.25 * std::min(axis.dE[std::max(1, k)], axis.dE[k + 1])))
            throw std::runtime_error("z-interface-axis: layer \"" + faces[i].layers.front() +
                "\" face at " + std::to_string(faces[i].z * 1e9) +
                " nm misses assigned zH plane " + std::to_string(k));
        previous = k;
    }
    if (!(fill_plane(axis, realized.origin, first) <= -req.half_height_m + tolerance &&
          fill_plane(axis, realized.origin, last) >= req.half_height_m - tolerance))
        throw std::runtime_error("z-interface-axis: reconstructed planes miss object height");
}

} // namespace fdtd::anchor
