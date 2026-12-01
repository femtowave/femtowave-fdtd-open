#pragma once
// =============================================================================
// structure.hpp: the structure file (docs/structure_file.md), first version. Host only; no CUDA.
//
// What it does: reads a JSON file of named materials and an ordered list of objects, checks it strictly (an unknown
// key, a missing key, a wrong type, an undefined material or a non-positive size is an error naming the key's path),
// expands "repeat", and hands the scene a flat list. The scene maps materials to its own material ids and builds a
// fdtd::Geometry from the objects (later objects win where they overlap).
//
// First version, read by --scene openspace only:
//   units      "nm" or "um" (every length of the file); positions are offsets from the centre of the domain (the scatterer centre of the built-in
//              scenes), in the user's frame (x, y, z) = the core frame of the default direction (+z, E along x)
//   materials  { "eps": x } constant real eps >= 1; { "file": "materials/....json" } (path relative to the structure
//              file); { "drude": { "eps_inf", "omega_p_rad_s", "gamma_rad_s" } }; "vacuum" is predefined
//   layers     optional { "M1": [z0, z1], ... }: named z intervals (a package stack); objects can refer to them
//   shapes     sphere (center, radius), ellipsoid (center, semi_axes), box (center, size),
//              cylinder (center, radius, height, axis "x" | "y" | "z"),
//              polygon (vertices [[x, y], ...] >= 3, and "layer" or "z": [z0, z1]): extruded along z,
//              via (center [x, y], radius, and "from" + "to" layers or "z": [z0, z1]): a z cylinder through layers
//   any object "name" (required), "material", "shape", optional "repeat": { "count": n, "step": [dx, dy, dz] }
// =============================================================================

#include "geometry.hpp"
#include "json_mini.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace fdtd {
namespace structure {

struct Material {
    enum Kind { Vacuum, Eps, File, Drude } kind = Vacuum;
    std::string name;
    double eps = 1.0;                                // Eps
    std::string file;                                // File: the path as resolved (relative to the structure file)
    double eps_inf = 0.0, wp = 0.0, gamma = 0.0;     // Drude (rad/s)
    bool dispersive() const { return kind == File || kind == Drude; }
};

struct Object {
    std::string name, shape;     // shape: sphere | ellipsoid | box | cylinder | polygon | via
    int mat = 0;                 // index into Structure::materials
    double c[3] = {0, 0, 0};     // centre (x, y, z), nm
    double radius = 0, height = 0;
    double v[3] = {0, 0, 0};     // ellipsoid: semi-axes; box: size (x, y, z)
    int axis = 2;                // cylinder: 0 x, 1 y, 2 z
    std::vector<double> poly;    // polygon: x0, y0, x1, y1, ...
    double z0 = 0, z1 = 0;       // polygon, via: z range
    // Axis-aligned bounding box (file units): lo / hi in (x, y, z). Exact for every shape of this version.
    void bbox(double lo[3], double hi[3]) const {
        double h[3] = {0, 0, 0};
        if (shape == "polygon") {
            lo[0] = hi[0] = poly[0]; lo[1] = hi[1] = poly[1];
            for (size_t q = 0; q + 1 < poly.size(); q += 2) {
                lo[0] = std::min(lo[0], poly[q]); hi[0] = std::max(hi[0], poly[q]);
                lo[1] = std::min(lo[1], poly[q + 1]); hi[1] = std::max(hi[1], poly[q + 1]);
            }
            lo[2] = z0; hi[2] = z1; return;
        }
        if (shape == "via") { lo[0] = c[0] - radius; hi[0] = c[0] + radius; lo[1] = c[1] - radius; hi[1] = c[1] + radius; lo[2] = z0; hi[2] = z1; return; }
        if (shape == "sphere") h[0] = h[1] = h[2] = radius;
        else if (shape == "ellipsoid" || shape == "box") { const double f = shape == "box" ? 0.5 : 1.0; h[0] = f * v[0]; h[1] = f * v[1]; h[2] = f * v[2]; }
        else { h[0] = h[1] = h[2] = radius; h[axis] = 0.5 * height; }
        for (int a = 0; a < 3; ++a) { lo[a] = c[a] - h[a]; hi[a] = c[a] + h[a]; }
    }
    // Largest distance of any point of the object from the origin (file units): exact for a sphere, a bound otherwise.
    double reach() const {
        const double zm = std::fabs(z0) > std::fabs(z1) ? std::fabs(z0) : std::fabs(z1);
        if (shape == "polygon") {
            double r2 = 0;
            for (size_t q = 0; q + 1 < poly.size(); q += 2) { const double e = poly[q] * poly[q] + poly[q + 1] * poly[q + 1] + zm * zm; if (e > r2) r2 = e; }
            return std::sqrt(r2);
        }
        if (shape == "via") { const double ex = std::fabs(c[0]) + radius, ey = std::fabs(c[1]) + radius; return std::sqrt(ex * ex + ey * ey + zm * zm); }
        const double d = std::sqrt(c[0] * c[0] + c[1] * c[1] + c[2] * c[2]);
        if (shape == "sphere") return d + radius;
        if (shape == "ellipsoid") { double m = v[0]; if (v[1] > m) m = v[1]; if (v[2] > m) m = v[2]; return d + m; }
        double h[3];
        if (shape == "box") { h[0] = 0.5 * v[0]; h[1] = 0.5 * v[1]; h[2] = 0.5 * v[2]; }
        else { h[0] = h[1] = h[2] = radius; h[axis] = 0.5 * height; }   // cylinder: its bounding box
        double r2 = 0;
        for (int a = 0; a < 3; ++a) { const double e = std::fabs(c[a]) + h[a]; r2 += e * e; }
        return std::sqrt(r2);
    }
};

struct Structure {
    std::string path;
    uint64_t hash = 0;                   // FNV-1a 64 of the file bytes (build_info)
    std::vector<Material> materials;     // [0] = vacuum
    std::vector<Object> objects;         // repeat expanded, file order
    std::string units = "nm";            // "nm" or "um"
    double unit_nm = 1.0;                // nm per file unit (1 or 1000)
    std::vector<std::pair<std::string, std::pair<double, double> > > layers;   // name -> [z0, z1], file units
    double reach() const { double r = 0; for (const auto& o : objects) if (o.reach() > r) r = o.reach(); return r; }   // file units
    double reach_nm() const { return reach() * unit_nm; }
    // metres of a length in file units: the same expression the scenes apply to their nm arguments (x * 1.0e-9)
    double m(double x) const { return unit_nm == 1.0 ? x * 1.0e-9 : x * 1.0e-6; }
};

namespace detail {
using json::Value;

inline bool fail(std::string& err, const std::string& path, const std::string& msg) { err = path + ": " + msg; return false; }

// Every key of an object must be listed in `allowed`.
inline bool only_keys(const Value& v, const std::string& path, std::initializer_list<const char*> allowed, std::string& err) {
    for (const auto& kv : v.obj) {
        bool ok = false;
        for (const char* a : allowed) if (kv.first == a) ok = true;
        if (!ok) {
            std::string list;
            for (const char* a : allowed) { if (!list.empty()) list += ", "; list += a; }
            return fail(err, path + "." + kv.first, "unknown key (allowed here: " + list + ")");
        }
    }
    return true;
}
inline bool need(const Value& v, const char* k, Value::Kind kind, const std::string& path, const Value*& out, std::string& err) {
    out = v.get(k);
    if (!out) return fail(err, path, std::string("missing key \"") + k + "\"");
    if (out->kind != kind) {
        Value t; t.kind = kind;
        return fail(err, path + "." + k, std::string("must be a ") + t.kind_name() + ", not a " + out->kind_name());
    }
    return true;
}
inline bool num(const Value& v, const char* k, const std::string& path, double& x, bool positive, std::string& err) {
    const Value* p; if (!need(v, k, Value::Number, path, p, err)) return false;
    x = p->num;
    if (!std::isfinite(x)) return fail(err, path + "." + k, "not a finite number");
    if (positive && !(x > 0.0)) return fail(err, path + "." + k, "must be > 0 (got " + p->str + ")");
    return true;
}
inline bool vec3(const Value& v, const char* k, const std::string& path, double* x, bool positive, std::string& err) {
    const Value* p; if (!need(v, k, Value::Array, path, p, err)) return false;
    if (p->arr.size() != 3) return fail(err, path + "." + k, "must be a list of three numbers [x, y, z]");
    for (int a = 0; a < 3; ++a) {
        const Value& e = p->arr[a];
        if (e.kind != Value::Number || !std::isfinite(e.num)) return fail(err, path + "." + k + "[" + std::to_string(a) + "]", "not a finite number");
        if (positive && !(e.num > 0.0)) return fail(err, path + "." + k + "[" + std::to_string(a) + "]", "must be > 0 (got " + e.str + ")");
        x[a] = e.num;
    }
    return true;
}
inline std::string dir_of(const std::string& p) { const size_t s = p.find_last_of('/'); return s == std::string::npos ? std::string() : p.substr(0, s + 1); }
}  // namespace detail

inline uint64_t fnv1a64(const std::string& s) {
    uint64_t h = 1469598103934665603ull;
    for (unsigned char ch : s) { h ^= ch; h *= 1099511628211ull; }
    return h;
}

// Parse and check a structure held in `text` (path: used for messages and for relative material files).
inline bool load_text(const std::string& text, const std::string& path, Structure& st, std::string& err) {
    using json::Value; using namespace detail;
    st = Structure(); st.path = path; st.hash = fnv1a64(text);
    Value root;
    { std::string perr; if (!json::parse(text, root, perr)) { err = path + ": " + perr; return false; } }
    if (root.kind != Value::Object) return fail(err, "(top level)", "must be an object");
    if (!only_keys(root, "(top level)", {"femtowave_structure", "units", "layers", "materials", "objects"}, err)) return false;
    const Value* p;
    if (!need(root, "femtowave_structure", Value::Number, "(top level)", p, err)) return false;
    if (p->str != "1") return fail(err, "femtowave_structure", "version " + p->str + " is not known to this build (1 is)");
    if (!need(root, "units", Value::String, "(top level)", p, err)) return false;
    if (p->str == "nm") { st.units = "nm"; st.unit_nm = 1.0; }
    else if (p->str == "um") { st.units = "um"; st.unit_nm = 1000.0; }
    else return fail(err, "units", "\"" + p->str + "\" is not accepted (\"nm\" or \"um\")");
    if (const Value* L = root.get("layers")) {
        if (L->kind != Value::Object) return fail(err, "layers", "must be an object of \"name\": [z0, z1]");
        for (const auto& kv : L->obj) {
            const std::string lp = "layers." + kv.first;
            if (kv.first.empty()) return fail(err, lp, "empty name");
            const Value& z = kv.second;
            if (z.kind != Value::Array || z.arr.size() != 2 || z.arr[0].kind != Value::Number || z.arr[1].kind != Value::Number ||
                !std::isfinite(z.arr[0].num) || !std::isfinite(z.arr[1].num)) return fail(err, lp, "must be [z0, z1] (two finite numbers)");
            if (!(z.arr[1].num > z.arr[0].num)) return fail(err, lp, "z1 must be > z0");
            st.layers.push_back({kv.first, {z.arr[0].num, z.arr[1].num}});
        }
    }

    Material vac; vac.kind = Material::Vacuum; vac.name = "vacuum"; st.materials.push_back(vac);
    const Value* mats; if (!need(root, "materials", Value::Object, "(top level)", mats, err)) return false;
    for (const auto& kv : mats->obj) {
        const std::string mp = "materials." + kv.first;
        if (kv.first == "vacuum") return fail(err, mp, "\"vacuum\" is predefined and cannot be redefined");
        if (kv.first.empty()) return fail(err, mp, "empty name");
        const Value& m = kv.second;
        if (m.kind != Value::Object) return fail(err, mp, "must be an object");
        if (m.obj.size() != 1) return fail(err, mp, "must have exactly one of the keys eps, file, drude");
        Material M; M.name = kv.first;
        if (m.get("eps")) {
            M.kind = Material::Eps;
            if (!num(m, "eps", mp, M.eps, true, err)) return false;
            if (!(M.eps >= 1.0)) return fail(err, mp + ".eps", "must be >= 1 in this version (got " + m.get("eps")->str + ")");
        } else if (m.get("file")) {
            M.kind = Material::File;
            if (!need(m, "file", Value::String, mp, p, err)) return false;
            if (p->str.empty()) return fail(err, mp + ".file", "empty path");
            M.file = (p->str[0] == '/') ? p->str : dir_of(path) + p->str;
            std::ifstream f(M.file.c_str());
            if (!f) return fail(err, mp + ".file", "cannot open " + M.file);
        } else if (m.get("drude")) {
            M.kind = Material::Drude;
            const Value* d; if (!need(m, "drude", Value::Object, mp, d, err)) return false;
            const std::string dp = mp + ".drude";
            if (!only_keys(*d, dp, {"eps_inf", "omega_p_rad_s", "gamma_rad_s"}, err)) return false;
            if (!num(*d, "eps_inf", dp, M.eps_inf, true, err) || !num(*d, "omega_p_rad_s", dp, M.wp, true, err) ||
                !num(*d, "gamma_rad_s", dp, M.gamma, true, err)) return false;
        } else {
            return fail(err, mp + "." + m.obj[0].first, "unknown key (allowed here: eps, file, drude)");
        }
        st.materials.push_back(M);
    }

    const Value* objs; if (!need(root, "objects", Value::Array, "(top level)", objs, err)) return false;
    std::vector<std::string> names;
    for (size_t n = 0; n < objs->arr.size(); ++n) {
        const Value& o = objs->arr[n];
        std::string op = "objects[" + std::to_string(n) + "]";
        if (o.kind != Value::Object) return fail(err, op, "must be an object");
        if (!need(o, "name", Value::String, op, p, err)) return false;
        Object O; O.name = p->str;
        if (O.name.empty()) return fail(err, op + ".name", "empty name");
        for (const auto& nm : names) if (nm == O.name) return fail(err, op + ".name", "\"" + O.name + "\" is used twice");
        names.push_back(O.name);
        op += " (\"" + O.name + "\")";
        if (!need(o, "shape", Value::String, op, p, err)) return false;
        O.shape = p->str;
        if (O.shape == "sphere") { if (!only_keys(o, op, {"name", "shape", "material", "repeat", "center", "radius"}, err)) return false; }
        else if (O.shape == "ellipsoid") { if (!only_keys(o, op, {"name", "shape", "material", "repeat", "center", "semi_axes"}, err)) return false; }
        else if (O.shape == "box") { if (!only_keys(o, op, {"name", "shape", "material", "repeat", "center", "size"}, err)) return false; }
        else if (O.shape == "cylinder") { if (!only_keys(o, op, {"name", "shape", "material", "repeat", "center", "radius", "height", "axis"}, err)) return false; }
        else if (O.shape == "polygon") { if (!only_keys(o, op, {"name", "shape", "material", "repeat", "vertices", "layer", "z"}, err)) return false; }
        else if (O.shape == "via") { if (!only_keys(o, op, {"name", "shape", "material", "repeat", "center", "radius", "from", "to", "z"}, err)) return false; }
        else return fail(err, op + ".shape", "\"" + O.shape + "\" is not a shape of this version (sphere, ellipsoid, box, cylinder, polygon, via)");
        if (!need(o, "material", Value::String, op, p, err)) return false;
        int mi = -1;
        for (size_t m = 0; m < st.materials.size(); ++m) if (st.materials[m].name == p->str) mi = (int)m;
        if (mi < 0) return fail(err, op + ".material", "\"" + p->str + "\" is not defined under \"materials\" (nor is it \"vacuum\")");
        O.mat = mi;
        auto layer_z = [&](const char* key, double& a, double& b) -> bool {
            const Value* q; if (!need(o, key, Value::String, op, q, err)) return false;
            for (const auto& l : st.layers) if (l.first == q->str) { a = l.second.first; b = l.second.second; return true; }
            return fail(err, op + "." + key, "\"" + q->str + "\" is not defined under \"layers\"");
        };
        auto zrange = [&](bool via) -> bool {   // "z": [z0, z1], or a layer ("layer"; via: "from" + "to"), exactly one form
            const bool hz = o.get("z") != nullptr, hl = via ? (o.get("from") || o.get("to")) : (o.get("layer") != nullptr);
            if (hz == hl) return fail(err, op, via ? "give either \"z\": [z0, z1] or \"from\" and \"to\" layers (one of the two)"
                                                   : "give either \"z\": [z0, z1] or \"layer\" (one of the two)");
            if (hz) {
                const Value* z = o.get("z");
                if (z->kind != Value::Array || z->arr.size() != 2 || z->arr[0].kind != Value::Number || z->arr[1].kind != Value::Number ||
                    !std::isfinite(z->arr[0].num) || !std::isfinite(z->arr[1].num)) return fail(err, op + ".z", "must be [z0, z1] (two finite numbers)");
                O.z0 = z->arr[0].num; O.z1 = z->arr[1].num;
            } else if (!via) {
                if (!layer_z("layer", O.z0, O.z1)) return false;
            } else {
                double a0, a1, b0, b1;
                if (!layer_z("from", a0, a1) || !layer_z("to", b0, b1)) return false;
                O.z0 = a0 < b0 ? a0 : b0; O.z1 = a1 > b1 ? a1 : b1;   // through both layers and everything between
            }
            if (!(O.z1 > O.z0)) return fail(err, op + ".z", "z1 must be > z0");
            return true;
        };
        if (O.shape == "polygon") {
            const Value* vs; if (!need(o, "vertices", Value::Array, op, vs, err)) return false;
            if (vs->arr.size() < 3) return fail(err, op + ".vertices", "needs at least 3 vertices [x, y]");
            double area2 = 0;
            for (size_t q = 0; q < vs->arr.size(); ++q) {
                const Value& e = vs->arr[q];
                const std::string vp = op + ".vertices[" + std::to_string(q) + "]";
                if (e.kind != Value::Array || e.arr.size() != 2 || e.arr[0].kind != Value::Number || e.arr[1].kind != Value::Number ||
                    !std::isfinite(e.arr[0].num) || !std::isfinite(e.arr[1].num)) return fail(err, vp, "must be [x, y] (two finite numbers)");
                O.poly.push_back(e.arr[0].num); O.poly.push_back(e.arr[1].num);
            }
            const size_t n = O.poly.size() / 2;
            for (size_t a = 0, b = n - 1; a < n; b = a++) {
                area2 += O.poly[2 * b] * O.poly[2 * a + 1] - O.poly[2 * a] * O.poly[2 * b + 1];
                if (O.poly[2 * a] == O.poly[2 * b] && O.poly[2 * a + 1] == O.poly[2 * b + 1])
                    return fail(err, op + ".vertices[" + std::to_string(a) + "]", "repeats the previous vertex");
            }
            if (!(std::fabs(area2) > 0.0)) return fail(err, op + ".vertices", "the polygon has zero area");
            if (!zrange(false)) return false;
        } else if (O.shape == "via") {
            const Value* cc; if (!need(o, "center", Value::Array, op, cc, err)) return false;
            if (cc->arr.size() != 2 || cc->arr[0].kind != Value::Number || cc->arr[1].kind != Value::Number ||
                !std::isfinite(cc->arr[0].num) || !std::isfinite(cc->arr[1].num)) return fail(err, op + ".center", "a via's center is [x, y] (two finite numbers)");
            O.c[0] = cc->arr[0].num; O.c[1] = cc->arr[1].num;
            if (!num(o, "radius", op, O.radius, true, err)) return false;
            if (!zrange(true)) return false;
        } else if (!vec3(o, "center", op, O.c, false, err)) return false;
        if (O.shape == "polygon" || O.shape == "via") {}
        else if (O.shape == "sphere") { if (!num(o, "radius", op, O.radius, true, err)) return false; }
        else if (O.shape == "ellipsoid") { if (!vec3(o, "semi_axes", op, O.v, true, err)) return false; }
        else if (O.shape == "box") { if (!vec3(o, "size", op, O.v, true, err)) return false; }
        else {
            if (!num(o, "radius", op, O.radius, true, err) || !num(o, "height", op, O.height, true, err)) return false;
            if (!need(o, "axis", Value::String, op, p, err)) return false;
            if (p->str == "x") O.axis = 0; else if (p->str == "y") O.axis = 1; else if (p->str == "z") O.axis = 2;
            else return fail(err, op + ".axis", "must be \"x\", \"y\" or \"z\"");
        }
        int count = 1; double step[3] = {0, 0, 0};
        if (const Value* r = o.get("repeat")) {
            const std::string rp = op + ".repeat";
            if (r->kind != Value::Object) return fail(err, rp, "must be an object");
            if (!only_keys(*r, rp, {"count", "step"}, err)) return false;
            double cnt; if (!num(*r, "count", rp, cnt, true, err)) return false;
            if (cnt != std::floor(cnt) || cnt > 100000) return fail(err, rp + ".count", "must be a whole number from 1 to 100000");
            count = (int)cnt;
            if (!vec3(*r, "step", rp, step, false, err)) return false;
        }
        for (int c = 0; c < count; ++c) {
            Object C = O;
            if (count > 1) C.name = O.name + "#" + std::to_string(c);
            // copy c: the centre plus c steps (c * step, so a copy does not accumulate rounding)
            for (int a = 0; a < 3; ++a) C.c[a] = (c == 0) ? O.c[a] : O.c[a] + (double)c * step[a];
            if (c > 0) {   // polygon and via: the vertices / z range move with the copy as well
                for (size_t q = 0; q + 1 < C.poly.size(); q += 2) { C.poly[q] = O.poly[q] + (double)c * step[0]; C.poly[q + 1] = O.poly[q + 1] + (double)c * step[1]; }
                if (O.shape == "polygon" || O.shape == "via") { C.z0 = O.z0 + (double)c * step[2]; C.z1 = O.z1 + (double)c * step[2]; }
            }
            st.objects.push_back(C);
        }
    }
    return true;
}

inline bool load(const std::string& path, Structure& st, std::string& err) {
    std::ifstream f(path.c_str(), std::ios::binary);
    if (!f) { err = path + ": cannot open the file"; return false; }
    std::stringstream ss; ss << f.rdbuf();
    return load_text(ss.str(), path, st, err);
}

// Append the objects to `geom` in file order (later wins). mat_id[m] is the scene's material id of material m.
// Lengths: nm -> m with `x * 1.0e-9`, the same expression the scenes apply to their nm arguments, so a sphere at the
// origin of radius r in the file is the SphereShape that `--scene openspace ... r` builds, bit for bit.
inline void add_to_geometry(const Structure& st, const std::vector<unsigned char>& mat_id, Geometry& geom) {
    for (const Object& O : st.objects) {
        const unsigned char m = mat_id[(size_t)O.mat];
        const double cx = st.m(O.c[0]), cy = st.m(O.c[1]), cz = st.m(O.c[2]);
        if (O.shape == "sphere") {
            SphereShape* s = new SphereShape(st.m(O.radius), m); s->cx = cx; s->cz = cz; s->cy = cy;
            geom.shapes.push_back(std::unique_ptr<Shape>(s));
        } else if (O.shape == "ellipsoid") {
            EllipsoidShape* s = new EllipsoidShape(); s->material = m; s->cx = cx; s->cz = cz; s->cy = cy;
            s->ax = st.m(O.v[0]); s->ay = st.m(O.v[1]); s->az = st.m(O.v[2]);
            geom.shapes.push_back(std::unique_ptr<Shape>(s));
        } else if (O.shape == "box") {
            BoxShape* s = new BoxShape(); s->material = m; s->cx = cx; s->cz = cz; s->cy = cy;
            s->hx = st.m(0.5 * O.v[0]); s->hy = st.m(0.5 * O.v[1]); s->hz = st.m(0.5 * O.v[2]);
            geom.shapes.push_back(std::unique_ptr<Shape>(s));
        } else if (O.shape == "polygon") {
            PolygonPrismShape* s = new PolygonPrismShape(); s->material = m;
            for (size_t q = 0; q + 1 < O.poly.size(); q += 2) { s->vx.push_back(st.m(O.poly[q])); s->vy.push_back(st.m(O.poly[q + 1])); }
            s->z0 = st.m(O.z0); s->z1 = st.m(O.z1);
            geom.shapes.push_back(std::unique_ptr<Shape>(s));
        } else if (O.shape == "via") {   // a z cylinder over [z0, z1]
            CylinderAxisShape* s = new CylinderAxisShape(); s->material = m; s->cx = cx; s->cy = cy; s->cz = st.m(0.5 * (O.z0 + O.z1));
            s->r = st.m(O.radius); s->half_len = st.m(0.5 * (O.z1 - O.z0)); s->axis = 2;
            geom.shapes.push_back(std::unique_ptr<Shape>(s));
        } else {
            CylinderAxisShape* s = new CylinderAxisShape(); s->material = m; s->cx = cx; s->cz = cz; s->cy = cy;
            s->r = st.m(O.radius); s->half_len = st.m(0.5 * O.height); s->axis = O.axis;
            geom.shapes.push_back(std::unique_ptr<Shape>(s));
        }
    }
}

inline const char* axis_name(int a) { return a == 0 ? "x" : a == 1 ? "y" : "z"; }

// One line per material and object, so the expansion can be checked by eye and in a log.
inline void print(const Structure& st, FILE* out) {
    std::fprintf(out, "[STRUCT] %s  (fnv1a64 %016llx): units %s, %zu materials, %zu layers, %zu objects, reach %.6g nm from the centre\n",
                 st.path.c_str(), (unsigned long long)st.hash, st.units.c_str(), st.materials.size() - 1, st.layers.size(), st.objects.size(), st.reach_nm());
    for (const auto& l : st.layers) std::fprintf(out, "[STRUCT]   layer %-14s z %.6g .. %.6g %s\n", l.first.c_str(), l.second.first, l.second.second, st.units.c_str());
    for (size_t m = 1; m < st.materials.size(); ++m) {
        const Material& M = st.materials[m];
        if (M.kind == Material::Eps) std::fprintf(out, "[STRUCT]   material %-12s eps %.17g\n", M.name.c_str(), M.eps);
        else if (M.kind == Material::File) std::fprintf(out, "[STRUCT]   material %-12s file %s\n", M.name.c_str(), M.file.c_str());
        else std::fprintf(out, "[STRUCT]   material %-12s drude eps_inf %.17g  wp %.17g  gamma %.17g rad/s\n", M.name.c_str(), M.eps_inf, M.wp, M.gamma);
    }
    for (const Object& O : st.objects) {
        std::fprintf(out, "[STRUCT]   object %-14s %-9s %-10s center (%.6g, %.6g, %.6g)", O.name.c_str(), O.shape.c_str(),
                     st.materials[O.mat].name.c_str(), O.c[0], O.c[1], O.c[2]);
        if (O.shape == "sphere") std::fprintf(out, "  radius %.6g", O.radius);
        else if (O.shape == "ellipsoid") std::fprintf(out, "  semi_axes (%.6g, %.6g, %.6g)", O.v[0], O.v[1], O.v[2]);
        else if (O.shape == "box") std::fprintf(out, "  size (%.6g, %.6g, %.6g)", O.v[0], O.v[1], O.v[2]);
        else if (O.shape == "polygon") std::fprintf(out, "  %zu vertices  z %.6g .. %.6g", O.poly.size() / 2, O.z0, O.z1);
        else if (O.shape == "via") std::fprintf(out, "  radius %.6g  z %.6g .. %.6g", O.radius, O.z0, O.z1);
        else std::fprintf(out, "  radius %.6g  height %.6g  axis %s", O.radius, O.height, axis_name(O.axis));
        std::fprintf(out, "  reach %.6g %s\n", O.reach(), st.units.c_str());
    }
}

}  // namespace structure
}  // namespace fdtd
