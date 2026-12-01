#pragma once
// =============================================================================
// Geometry audit (item B1): a host-only dump of where every structure of a scene sits on the Yee lattice.
//
// With FDTD_GEOM_AUDIT=<path> set, a scene computes its index layout with its own host code, writes it to <path> as
// JSON and exits before its first CUDA call, so the audit runs on a machine without a GPU. tools/geom_audit.py turns
// the indices into physical sample positions (cells) with the per-component Yee offsets declared in the file and
// checks mirror symmetry per axis. With the variable unset nothing here is called.
//
// JSON vocabulary (all indices are the solver's own array indices; axes are named x, y, z, axis-true):
//   "yee":       per component, its offset (x, y, z) from the integer index, in cells
//   "centre":    mirror centre per axis (the scatterer centre), in the same position units
//   "sym":       per axis, 1 if a symmetry plane replaces the low half of the domain (mirror checks skipped)
//   "period":    per axis, the period of a periodic axis (0 = not periodic); positions are compared modulo it
//   "samples":   index sets of one component: per axis a range [lo, hi] (inclusive) or, for an axis listed in
//                "avg", the two indices whose values are averaged (the sample then sits at their mean position)
//                   group/side: entries of one group with side "lo" and "hi" are a mirror pair along "normal";
//                   side "self" is one structure that must be mirror-symmetric on its own; "info" is not checked
//                   "about": optional per-axis mirror centre overriding "centre" (e.g. the domain centre)
//                   "colocate": entries sharing a colocate key must sit at the same position along "normal"
//   "profiles":  graded absorber samples [index, value] along one axis; lo and hi of a group must be mirror images
//   "points":    explicit point lists [i, j, k] or [i, j, k, material] of one component (material maps, lists)
// This header only formats; every number comes from the calling scene.
// =============================================================================

#include <cstdio>
#include <string>
#include <vector>

namespace fdtd {
namespace geom_audit {

struct Ax { int a = 0, b = 0; bool avg = false; };   // range [a, b], or the average of indices a and b
inline Ax R(int lo, int hi) { Ax r; r.a = lo; r.b = hi; r.avg = false; return r; }
inline Ax P(int v) { return R(v, v); }
inline Ax AVG(int a, int b) { Ax r; r.a = a; r.b = b; r.avg = true; return r; }

class Writer {
public:
    std::string head, samples, profiles, points;

    void kv(const char* k, long long v) { sep(head); head += q(k) + ":" + std::to_string(v); }
    void kv(const char* k, double v) { sep(head); head += q(k) + ":" + num(v); }
    void kv(const char* k, const std::string& v) { sep(head); head += q(k) + ":" + q(v); }
    void kv3(const char* k, double x, double y, double z) {
        sep(head); head += q(k) + ":{\"x\":" + num(x) + ",\"y\":" + num(y) + ",\"z\":" + num(z) + "}";
    }
    // raw JSON value (object/array built by the caller)
    void raw(const char* k, const std::string& v) { sep(head); head += q(k) + ":" + v; }

    // One sampled index set. Axis arguments are in axis-true order (x, y, z).
    void sample(const std::string& name, const std::string& group, const std::string& side, const std::string& normal,
                const std::string& comp, Ax x, Ax y, Ax z, const std::string& colocate = "",
                const std::string& about = "", const std::string& note = "") {
        sep(samples);
        std::string s = "{\"name\":" + q(name) + ",\"group\":" + q(group) + ",\"side\":" + q(side) + ",\"normal\":" +
                        q(normal) + ",\"comp\":" + q(comp) + ",\"x\":" + ax(x) + ",\"y\":" + ax(y) + ",\"z\":" + ax(z);
        std::string av;
        if (x.avg) av += "\"x\",";
        if (y.avg) av += "\"y\",";
        if (z.avg) av += "\"z\",";
        if (!av.empty()) av.pop_back();
        s += ",\"avg\":[" + av + "]";
        if (!colocate.empty()) s += ",\"colocate\":" + q(colocate);
        if (!about.empty()) s += ",\"about\":" + about;
        if (!note.empty()) s += ",\"note\":" + q(note);
        samples += s + "}";
    }

    // A graded profile: values[n] sampled at index idx[n] along `axis`; comp gives the Yee offset along that axis.
    void profile(const std::string& name, const std::string& group, const std::string& side, const std::string& axis,
                 const std::string& comp, const std::vector<int>& idx, const std::vector<double>& val,
                 const std::string& about = "") {
        sep(profiles);
        std::string s = "{\"name\":" + q(name) + ",\"group\":" + q(group) + ",\"side\":" + q(side) + ",\"axis\":" +
                        q(axis) + ",\"comp\":" + q(comp);
        if (!about.empty()) s += ",\"about\":" + about;
        s += ",\"samples\":[";
        for (size_t n = 0; n < idx.size(); ++n) s += (n ? ",[" : "[") + std::to_string(idx[n]) + "," + num(val[n]) + "]";
        profiles += s + "]}";
    }

    // Explicit points of one component, [i, j, k] or [i, j, k, m] (axis-true order).
    void point_list(const std::string& name, const std::string& group, const std::string& comp,
                    const std::vector<int>& flat, int per_point) {
        sep(points);
        std::string s = "{\"name\":" + q(name) + ",\"group\":" + q(group) + ",\"comp\":" + q(comp) + ",\"points\":[";
        for (size_t n = 0; n + per_point <= flat.size(); n += (size_t)per_point) {
            s += (n ? ",[" : "[");
            for (int c = 0; c < per_point; ++c) s += (c ? "," : "") + std::to_string(flat[n + c]);
            s += "]";
        }
        points += s + "]}";
    }

    bool write(const char* path) const {
        std::FILE* f = std::fopen(path, "w");
        if (!f) return false;
        std::string out = "{" + head + ",\n\"samples\":[" + samples + "],\n\"profiles\":[" + profiles +
                          "],\n\"points\":[" + points + "]}\n";
        const bool ok = std::fwrite(out.data(), 1, out.size(), f) == out.size();
        return (std::fclose(f) == 0) && ok;
    }

    static std::string q(const std::string& s) {
        std::string r = "\"";
        for (char c : s) { if (c == '"' || c == '\\') r += '\\'; r += c; }
        return r + "\"";
    }
    static std::string num(double v) { char b[64]; std::snprintf(b, sizeof b, "%.17g", v); return b; }
    static std::string about1(const char* axis, double v) { return std::string("{\"") + axis + "\":" + num(v) + "}"; }

private:
    static void sep(std::string& s) { if (!s.empty()) s += ",\n"; }
    static std::string ax(Ax a) { return "[" + std::to_string(a.a) + "," + std::to_string(a.b) + "]"; }
};

}  // namespace geom_audit
}  // namespace fdtd
