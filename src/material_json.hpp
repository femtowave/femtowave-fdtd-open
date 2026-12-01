#pragma once

#include "ccpr.hpp"
#include "json_mini.hpp"

#include <cstdint>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace fdtd {

struct MaterialJson {
    ccpr::Poles poles;
    bool is_drude = false;
    double wp = 0.0, gamma = 0.0;

    ccpr::Poles pole_set() const {
        return is_drude ? ccpr::drude_poles(poles.eps_inf, wp, gamma) : poles;
    }
};

namespace material_json_detail {
[[noreturn]] inline void fail(const std::string& message) {
    throw std::runtime_error("FATAL: material JSON: " + message);
}

inline double number(const json::Value& v, const char* key) {
    if (v.kind != json::Value::Number || !std::isfinite(v.num))
        fail(std::string(key) + " must contain finite numbers");
    return v.num;
}

inline const json::Value& required(const json::Value& object, const char* key, json::Value::Kind kind) {
    const auto* v = object.get(key);
    if (!v) fail(std::string("missing ") + key);
    if (v->kind != kind) fail(std::string("invalid type for ") + key);
    return *v;
}

inline void read_pair(const json::Value& pole, const char* key, double& re, double& im, bool conjugate) {
    const auto& pair = required(pole, key, json::Value::Array).arr;
    if (pair.size() != 2) fail(std::string(key) + " must be [real, imaginary]");
    re = number(pair[0], key);
    im = number(pair[1], key);
    if (conjugate) im = -im;
}
}  // namespace material_json_detail

// The CLI boundary reports the exception and treats it as fatal.
inline MaterialJson parse_material_json(const std::string& text) {
    using namespace material_json_detail;
    json::Value root;
    std::string err;
    if (!json::parse(text, root, err)) fail(err);
    if (root.kind != json::Value::Object) fail("expected a material object");
    const auto& model = required(root, "model", json::Value::String).str;
    if (model != "drude" && model != "pole_residue") fail("unknown model " + model);

    MaterialJson material;
    material.is_drude = model == "drude";
    material.poles.eps_inf = number(required(root, "eps_inf", json::Value::Number), "eps_inf");
    for (const auto& kv : root.obj) {
        const auto& key = kv.first;
        if (key == "name" || key == "note") {
            if (kv.second.kind != json::Value::String) fail("invalid type for " + key);
        } else if (key != "model" && key != "eps_inf" && key != "convention" &&
                   !(material.is_drude ? key == "omega_p_rad_s" || key == "gamma_rad_s" : key == "poles")) {
            fail("unknown key " + key);
        }
    }
    bool conjugate = false;
    if (!material.is_drude || root.get("convention")) {
        const auto& convention = required(root, "convention", json::Value::String).str;
        if (convention != "project" && convention != "tidy3d") fail("convention must be tidy3d or project");
        conjugate = convention == "tidy3d";
    }
    if (material.is_drude) {
        material.wp = number(required(root, "omega_p_rad_s", json::Value::Number), "omega_p_rad_s");
        material.gamma = number(required(root, "gamma_rad_s", json::Value::Number), "gamma_rad_s");
        return material;
    }

    // Convert the tidy3d representation to the project loss convention once.
    const auto& poles = required(root, "poles", json::Value::Array).arr;
    if (poles.empty() || poles.size() > FDTD_CQ_MAXP) fail("invalid pole count");
    for (const auto& pole : poles) {
        if (pole.kind != json::Value::Object) fail("expected a pole object");
        for (const auto& kv : pole.obj)
            if (kv.first != "a" && kv.first != "c") fail("unknown pole key " + kv.first);
        const int m = material.poles.np++;
        read_pair(pole, "a", material.poles.ar[m], material.poles.ai[m], conjugate);
        read_pair(pole, "c", material.poles.cr[m], material.poles.ci[m], conjugate);
    }
    return material;
}

inline MaterialJson load_material_json(const char* path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) material_json_detail::fail("cannot open material file " + std::string(path));
    const auto length = file.tellg();
    if (length <= 0 || length > (1 << 20)) material_json_detail::fail("unreasonable file size");
    std::string text(static_cast<std::size_t>(length), '\0');
    if (!file.seekg(0) || !file.read(text.data(), static_cast<std::streamsize>(length)))
        material_json_detail::fail("could not read the whole material file");
    return parse_material_json(text);
}

using MaterialId = std::uint8_t;

// IDs are assigned in insertion order across constant and dispersive entries.
template<std::size_t K = 4> class MaterialTable {
public:
    struct Entry {
        bool dispersive;
        MaterialJson material;  // poles.eps_inf also stores a constant entry's relative permittivity
    };

    MaterialId add_constant(double eps_r) {
        MaterialJson material;
        material.poles.eps_inf = eps_r;
        return append({false, material});
    }

    MaterialId add_dispersive(const MaterialJson& material) {
        if (dispersive_count_ == K) throw std::length_error("material table: dispersive capacity exceeded");
        const auto id = append({true, material});
        ++dispersive_count_;
        return id;
    }

    const Entry& at(MaterialId id) const { return entries_.at(id); }

private:
    MaterialId append(const Entry& entry) {
        if (entries_.size() > std::numeric_limits<MaterialId>::max())
            throw std::length_error("material table: material ID capacity exceeded");
        const auto id = static_cast<MaterialId>(entries_.size());
        entries_.push_back(entry);
        return id;
    }

    std::vector<Entry> entries_;
    std::size_t dispersive_count_ = 0;
};

}  // namespace fdtd
