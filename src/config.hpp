#pragma once
// =============================================================================
// Config: the single source of truth for the open-space run parameters.
//
// 1. Programmatic construction: callers (Python bindings, sweeps, optimisation loops) fill a struct directly
//    instead of assembling a command line.
// 2. Errors are returned, never handled by exit() or printing inside the library. parse_argv() only produces the
//    error text; the caller decides whether and where to print it.
//
// The argv interface is kept exactly: defaults, validation conditions, error texts, and the order in which
// argc>=8 is checked before argc>=7, so existing reference invocations behave identically.
// =============================================================================

#include <cstdio>
#include <cstdlib>
#include <string>

namespace fdtd {

// Numeric values match the solver's scene codes (1..4).
enum class Scene {
    DrudeParticle      = 1,   // solid Drude sphere
    DrudeShellCore     = 2,   // Drude shell + dielectric core
    DielectricParticle = 3,   // non-dispersive dielectric sphere (eps=2.25, n=1.5)
    Vacuum             = 4,   // no scatterer at all
    Structure          = 5    // the objects of a structure file (--structure FILE, docs/structure_file.md)
};

struct Config {
    // ---- settable from argv ----
    int    nmax            = 30000;
    Scene  scene           = Scene::DrudeParticle;
    int    gridN           = 100;
    int    nfreq           = 50;
    double radius_nm       = 20.0;
    double core_radius_nm  = 12.0;
    double dy_nm           = 1.0;   // grid spacing dx = dy = dz (argv: dx_nm; the field name says dy)

    // ---- fixed values, not settable from argv ----
    // timing_mode can be overridden by the FDTD_TIMING environment variable.
    int    timing_mode     = 1;
    int    probe_every     = 500;
    bool   probe_enabled   = true;

    int scene_code() const { return static_cast<int>(scene); }
};

// Returns true on success; on failure `err` holds the message.
// want_usage is set when the caller should print the usage text (argc>=9 or argc<2).
inline bool parse_argv(int argc, char** argv, Config& cfg,
                       std::string& err, bool& want_usage) {
    err.clear();
    want_usage = false;
    char buf[512];

    if (argc >= 2) {
        cfg.nmax = std::atoi(argv[1]);
        if (cfg.nmax <= 0) {
            std::snprintf(buf, sizeof buf, "Invalid nmax: %s\n", argv[1]);
            err = buf; return false;
        }
    }
    if (argc >= 3) {
        switch (std::atoi(argv[2])) {
            case 1: cfg.scene = Scene::DrudeParticle;      break;
            case 2: cfg.scene = Scene::DrudeShellCore;     break;
            case 3: cfg.scene = Scene::DielectricParticle; break;
            case 4: cfg.scene = Scene::Vacuum;             break;
            case 5: cfg.scene = Scene::Structure;          break;
            default:
                std::snprintf(buf, sizeof buf,
                    "Invalid scene case: %s (use 1=solid Drude sphere, 2=Drude shell + dielectric core, 3=dielectric sphere, 4=vacuum, 5=structure file)\n",
                    argv[2]);
                err = buf; return false;
        }
    }
    if (argc >= 4) {
        cfg.gridN = std::atoi(argv[3]);
        if (cfg.gridN <= 0) {
            std::snprintf(buf, sizeof buf, "Invalid grid size: %s\n", argv[3]);
            err = buf; return false;
        }
    }
    if (argc >= 5) {
        cfg.nfreq = std::atoi(argv[4]);
        if (cfg.nfreq <= 1) {
            std::snprintf(buf, sizeof buf, "Invalid nfreq: %s\n", argv[4]);
            err = buf; return false;
        }
    }
    if (argc >= 6) {
        cfg.radius_nm = std::atof(argv[5]);
        if (!(cfg.radius_nm > 0.0)) {
            std::snprintf(buf, sizeof buf, "Invalid radius_nm: %s\n", argv[5]);
            err = buf; return false;
        }
    }
    // argc>=8 (dx_nm) is handled before argc>=7 (core_radius_nm). The order decides which error is reported
    // first, so it is kept as is.
    if (argc >= 8) {
        cfg.dy_nm = std::atof(argv[7]);
        if (!(cfg.dy_nm > 0.0)) {
            std::snprintf(buf, sizeof buf, "Invalid dx_nm: %s\n", argv[7]);
            err = buf; return false;
        }
    }
    if (argc >= 7) {
        cfg.core_radius_nm = std::atof(argv[6]);
        if (!(cfg.core_radius_nm > 0.0) || cfg.core_radius_nm >= cfg.radius_nm) {
            std::snprintf(buf, sizeof buf,
                "Invalid core_radius_nm: %s (must be > 0 and < radius_nm)\n", argv[6]);
            err = buf; return false;
        }
    }
    if (argc >= 9 || argc < 2) {
        want_usage = true;
        if (argc >= 9) return false;     // only too many arguments is a failure
    }
    return true;
}

inline std::string usage_text(const char* prog) {
    char buf[512];
    std::snprintf(buf, sizeof buf,
        "usage: %s <nmax> <scene 1|2|3|4|5> <gridN> <nfreq> [radius_nm] [core_radius_nm] [dx_nm] [--structure FILE]\n"
        "  scene: 1=Drude sphere 2=Drude shell+core 3=dielectric sphere 4=vacuum 5=--structure FILE (radius_nm: enclosing radius)\n"
        "  defaults: 30000 1 100 50 20.0 12.0 1.0\n", prog);
    return std::string(buf);
}

}  // namespace fdtd
