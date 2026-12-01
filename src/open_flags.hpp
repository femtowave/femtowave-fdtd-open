// open_flags.hpp: the open-space scene's command-line flags (docs/manual.md 4.1), translated by the driver (src/fdtd.cu)
// into the positional arguments and FDTD_* variables the scene has always read. The scene's code is untouched, so a run
// started with flags is byte-identical to the positional run it stands for. Host only; tested by
// tests/unit/open_flags_test.cc.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace fdtd_flags {

// Open-space flags (docs/manual.md 4.1). The scene itself reads positional arguments and FDTD_* variables; this
// function turns the flags into exactly those, so the scene's code is untouched and a flag run is byte-identical to the
// positional run it stands for. Returns false with a message on a bad value. `rest` receives the remaining arguments
// (--structure FILE, --design FILE and anything unknown, which the scene judges as before).
struct OpenFlags { bool any = false, dx_given = false, obj_given = false; std::string nmax = "30000", obj = "1", gridn = "100", nfreq = "50", radius = "20.0", core, dx = "1.0"; };
inline bool translate_open_flags(const std::vector<char*>& in, std::vector<char*>& rest, std::vector<std::string>& store, std::string& err) {
    OpenFlags f;
    auto setv = [&](const char* name, const char* v) { setenv(name, v, 1); };   // the same variables a shell user would set
    for (size_t i = 0; i < in.size(); ++i) {
        const char* a = in[i];
        // a value must follow and must not itself be a flag (review of PR #124: "--nmax --grid-n" must not eat --grid-n)
        auto need = [&](std::string& dst) -> bool {
            if (i + 1 >= in.size() || std::strncmp(in[i + 1], "--", 2) == 0) { err = std::string(a) + " needs a value"; return false; }
            dst = in[++i]; f.any = true; return true; };
        std::string v;
        if (!std::strcmp(a, "--nmax")) { if (!need(f.nmax)) return false; }
        else if (!std::strcmp(a, "--grid-n")) { if (!need(f.gridn)) return false; }
        else if (!std::strcmp(a, "--nfreq")) { if (!need(f.nfreq)) return false; }
        else if (!std::strcmp(a, "--radius-nm")) { if (!need(f.radius)) return false; }
        else if (!std::strcmp(a, "--core-radius-nm")) { if (!need(f.core)) return false; }
        else if (!std::strcmp(a, "--dx-nm")) { if (!need(f.dx)) return false; f.dx_given = true; }
        else if (!std::strcmp(a, "--object")) {
            if (!need(v)) return false;
            f.obj_given = true;
            if (v == "drude" || v == "1") f.obj = "1"; else if (v == "shell" || v == "2") f.obj = "2";
            else if (v == "dielectric" || v == "3") f.obj = "3"; else if (v == "vacuum" || v == "4") f.obj = "4";
            else if (v == "structure" || v == "5") f.obj = "5";
            else { err = "--object must be drude, shell, dielectric, vacuum or structure (or 1-5), got " + v; return false; }
        }
        else if (!std::strcmp(a, "--lmin-nm")) { if (!need(v)) return false; setv("FDTD_LAMBDA_MIN_NM", v.c_str()); }
        else if (!std::strcmp(a, "--lmax-nm")) { if (!need(v)) return false; setv("FDTD_LAMBDA_MAX_NM", v.c_str()); }
        else if (!std::strcmp(a, "--pml-nm")) { if (!need(v)) return false; setv("FDTD_PML_NM", v.c_str()); }
        else if (!std::strcmp(a, "--pml-cells")) { if (!need(v)) return false; setv("FDTD_PML_CELLS", v.c_str()); }
        else if (!std::strcmp(a, "--time-fs")) { if (!need(v)) return false; setv("FDTD_TIME_FS", v.c_str()); }
        else if (!std::strcmp(a, "--material-json")) { if (!need(v)) return false; setv("FDTD_MATERIAL_JSON", v.c_str()); }
        else rest.push_back(in[i]);
    }
    // --structure FILE: with no flags and no positionals it alone starts the translation (the structure object with the
    // defaults); with flags it implies the structure object unless --object was given explicitly
    bool has_struct = false;
    for (size_t i = 0; i + 1 < rest.size(); ++i) if (!std::strcmp(rest[i], "--structure")) has_struct = true;
    bool has_positional = false;
    for (size_t i = 1; i < rest.size(); ++i) {   // rest[0] is argv[0]; scene-owned file values are not positionals
        if (!std::strcmp(rest[i], "--structure") || !std::strcmp(rest[i], "--design")) { ++i; continue; }
        if (std::strncmp(rest[i], "--", 2) != 0) { has_positional = true; break; }   // "-1" counts as a positional
    }
    if (!f.any && !(has_struct && !has_positional)) return true;   // the positional form, or nothing: untouched
    if (has_positional) { err = "the open-space scene takes either the flags (--nmax ...) or the positional arguments, not both"; return false; }
    if (has_struct && !f.obj_given) f.obj = "5";
    // positional order of the scene: nmax scene gridN nfreq radius_nm [core_radius_nm [dx_nm]]. Only as many as the flags
    // need are emitted, so that a flag run hands the scene the same argv as the usual positional run (e.g. the examples'
    // five arguments). The sixth must lie in (0, radius): half the radius when --dx-nm is given without --core-radius-nm.
    store = {f.nmax, f.obj, f.gridn, f.nfreq, f.radius};
    const bool dx_given = f.dx_given, core_given = !f.core.empty();
    if (core_given || dx_given) {
        if (!core_given) { char b[64]; std::snprintf(b, sizeof b, "%.17g", 0.5 * std::atof(f.radius.c_str())); f.core = b; }
        store.push_back(f.core);
        if (dx_given) store.push_back(f.dx);
    }
    std::vector<char*> pos; for (std::string& x : store) pos.push_back(const_cast<char*>(x.c_str()));
    // rest[0] is argv[0]; the positionals go right after it, the remaining flags (--structure ...) after them
    std::vector<char*> merged; merged.push_back(rest[0]);
    merged.insert(merged.end(), pos.begin(), pos.end());
    merged.insert(merged.end(), rest.begin() + 1, rest.end());
    rest.swap(merged);
    return true;
}

}  // namespace fdtd_flags
