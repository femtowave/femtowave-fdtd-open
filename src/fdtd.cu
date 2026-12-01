// =============================================================================
// femtowave driver: one executable, several scenes (--scene pbc | pbc-oblique | openspace).
//
// Frames. The scenes compute in the core frame, the textbook one: propagation along +z, incident E along +x and H
// along +y (pbc-oblique: along +z with s/p polarisation). Users give the direction and polarization in the user
// frame, whose default is the same (+z, E along x). This file takes --direction and --polarization out of argv,
// builds the rotation with frame.hpp, rewrites the scene arguments into the core frame, prints the core <-> user
// axis map, and afterwards relabels axis-dependent outputs back (the PBC E^2 map). The default orientation is the
// identity for every scene and needs no mapping; otherwise scene messages use core axes.
//
// Switching scenes is a compile-time scene policy plus a run-time choice; one source tree may be instantiated
// twice. The kernels of the two solvers are deliberately NOT merged: the PBC speed comes from its few fused
// kernels, and forcing a common kernel set would slow it down.
//
// In the single-TU build the scene .cu files are #included here, which avoids duplicate inline definitions from
// the shared headers and link-order problems at the cost of compile time.
//
// FDTD_DEFAULT_SCENE_*: the acceptance scripts (verify.sh / verify_pbc.sh) call the binary without --scene. A
// compile-time default scene lets them verify this binary unchanged.
// =============================================================================

#define FDTD_SCENE_NO_MAIN

// -----------------------------------------------------------------------------
// Precision is a second compile-time axis, orthogonal to the scene. `real_t` is one type shared by both solvers.
// Build profiles (tools/build_v1.sh):
//   production (-DFDTD_USE_FLOAT): all scenes, chosen with --scene                 -> bin/femtowave
//   fp64: all scenes, chosen with --scene                                           -> bin/femtowave_fp64
//   open-space fp64 validation build: -DFDTD_SCENE_EXCLUDE_PBC (for the acceptance scripts)
//                                                                                   -> bin/femtowave_fp64_open
// -----------------------------------------------------------------------------
// Separate compilation + link (-DFDTD_SCENE_LINK_TUS): each solver is its own TU (compiled with
// -DFDTD_SCENE_NO_MAIN) and this file only declares their entry points. Putting both scenes in one TU leaves the
// results bit-identical but changes code generation and makes PBC measurably slower (about 4.6 %); separate TUs
// are meant to give each scene the same code as when compiled alone.
// -----------------------------------------------------------------------------
#ifdef FDTD_SCENE_LINK_TUS
namespace fdtd_scene_pbc  { int scene_main(int argc, char **argv); }
namespace fdtd_scene_open { int scene_main(int argc, char **argv); }
#ifdef FDTD_SCENE_WITH_BLOCH
namespace fdtd_scene_bloch { int scene_main(int argc, char **argv); }   // PBC oblique incidence (Bloch-periodic)
#endif
#ifdef FDTD_SCENE_WITH_WG
namespace fdtd_scene_wg { int scene_main(int argc, char **argv); }      // dielectric waveguide with mode injection
#endif
#else
#ifndef FDTD_SCENE_EXCLUDE_PBC
#include "scene_pbc.cu"
#endif

// Both solvers define some macros with the same name, and macros ignore namespaces. Undefine the colliding ones
// between the two includes so the second file uses its own definition.
// The only macro both .cu files #define themselves is CUDA_CHECK. Do NOT undefine anything else: FDTD_ARG,
// FDTD_AUDIT etc. come from shared headers, whose include guards make the second include a no-op, so undefining
// them would remove them for the second solver and break its compilation.
#ifdef CUDA_CHECK
#undef CUDA_CHECK
#endif

#ifndef FDTD_SCENE_EXCLUDE_OPEN
#include "scene_openspace.cu"
#endif
#endif  // FDTD_SCENE_LINK_TUS

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "frame.hpp"
#include "open_flags.hpp"   // open space: --nmax --object ... -> the scene's positional arguments (docs/manual.md 4.1)

namespace {

void usage(const char* exe) {
    std::fprintf(stderr,
        "usage: %s --scene {pbc|pbc-oblique|openspace|waveguide} [--direction +z] [--polarization x] [scene args...]\n"
        "  pbc          a periodic structure (x-y), normal incidence; flags\n"
        "  pbc-oblique  a periodic structure (x-y), oblique incidence, Bloch-periodic complex fields; flags, cell units (docs/pbc_oblique.md)\n"
        "  openspace    an object in free space (six-face CPML + TF/SF); flags: --nmax --object {drude|shell|dielectric|vacuum|structure}\n"
        "               --grid-n --nfreq --radius-nm [--core-radius-nm] [--dx-nm] [--lmin-nm --lmax-nm] [--pml-nm|--pml-cells] [--time-fs]\n"
        "               [--material-json FILE] [--structure FILE]; the older positional form nmax scene gridN nfreq radius_nm [core] [dx] still works\n"
        "  waveguide    a waveguide along +z fed by its own guided mode (six-face CPML, TF/SF mode source); flags, cell units"
        " (docs/waveguide.md; only in builds with -DFDTD_SCENE_WITH_WG)\n"
        "  --direction    propagation axis: +x -x +y -y +z -z (default +z)\n"
        "  --polarization E-field axis for pbc and openspace (default: the first axis perpendicular to the direction, x for +z)\n", exe);
}

}  // namespace

int main(int argc, char** argv) {
    const char* scene = nullptr;
#ifdef FDTD_DEFAULT_SCENE_PBC
    scene = "pbc";
#endif
#ifdef FDTD_DEFAULT_SCENE_OPEN
    scene = "openspace";
#endif

    // Take --scene, --direction and --polarization out of the argument list; everything else goes to the scene.
    std::vector<char*> fwd;
    fwd.push_back(argv[0]);
    std::string dir_s = "+z", pol_s;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--scene") == 0 && i + 1 < argc) { scene = argv[++i]; continue; }
        if (std::strcmp(argv[i], "--direction") == 0 && i + 1 < argc) { dir_s = argv[++i]; continue; }
        if (std::strcmp(argv[i], "--polarization") == 0 && i + 1 < argc) { pol_s = argv[++i]; continue; }
        // --auto-shutoff LEVEL (0 = off): the same in every scene; handed to the scenes as FDTD_AUTO_SHUTOFF
        // (src/auto_shutoff.cuh, docs/autostop.md section 8). Set both ways, the flag decides.
        if (std::strcmp(argv[i], "--auto-shutoff") == 0 && i + 1 < argc) { setenv("FDTD_AUTO_SHUTOFF", argv[++i], 1); continue; }
        fwd.push_back(argv[i]);
    }

    if (scene == nullptr) { usage(argv[0]); return 2; }

    // open space: flags -> the scene's positional arguments and FDTD_* variables (see translate_open_flags)
    std::vector<std::string> open_store;
    if (std::strcmp(scene, "openspace") == 0) {
        for (size_t i = 1; i < fwd.size(); ++i) {
            if (std::strcmp(fwd[i], "--z-interface-axis") == 0) {
                std::fprintf(stderr, "FATAL: unknown option --z-interface-axis for --scene openspace\n");
                return 2;
            }
        }
        std::vector<char*> rest; std::string err;
        if (!fdtd_flags::translate_open_flags(fwd, rest, open_store, err)) { std::fprintf(stderr, "FATAL: %s\n", err.c_str()); return 2; }
        fwd.swap(rest);
    }

    // z grading (--dz-fine-nm, --z-grading-ratio, --z-fine-pad) exists for --scene pbc only (default layout).
    // Any other scene refuses it explicitly instead of ignoring or misreading the flags.
    if (std::strcmp(scene, "pbc") != 0)
        for (size_t i = 1; i < fwd.size(); ++i)
            if (std::strcmp(fwd[i], "--dz-fine-nm") == 0 || std::strcmp(fwd[i], "--z-grading-ratio") == 0 ||
                std::strcmp(fwd[i], "--z-fine-pad") == 0) {
                std::fprintf(stderr, "FATAL: %s: z grading is implemented for --scene pbc only (not for --scene %s)%s\n", fwd[i], scene,
                             std::strcmp(scene, "openspace") == 0
                                 ? "; the open-space scene grades x, y and z with FDTD_NU_FINE_NM (docs/manual.md)" : "");
                return 2;
            }

    // The waveguide scene (only in builds with -DFDTD_SCENE_WITH_WG) has no frame translation yet: it runs in the core
    // frame (propagation +z) and refuses --direction / --polarization rather than ignoring them.
    if (std::strcmp(scene, "waveguide") == 0 && (dir_s != "+z" || !pol_s.empty())) {
        std::fprintf(stderr, "FATAL: --scene waveguide runs along +z only and selects its mode itself; --direction / --polarization are not accepted\n");
        return 2;
    }

    // The structure file (docs/structure_file.md) is read by --scene openspace and --scene pbc in this version, in the
    // default frame (light along +z, E along x): its coordinates are not rotated, so another direction or polarization is
    // refused.
    for (size_t i = 1; i < fwd.size(); ++i)
        if (std::strcmp(fwd[i], "--structure") == 0) {
            if (std::strcmp(scene, "openspace") != 0 && std::strcmp(scene, "pbc") != 0) {
                std::fprintf(stderr, "FATAL: --structure is read by --scene openspace and --scene pbc only in this version (not by --scene %s)\n", scene); return 2; }
            if (dir_s != "+z" || (!pol_s.empty() && pol_s != "x")) {
                std::fprintf(stderr, "FATAL: --structure runs in the default frame only in this version (--direction +z, --polarization x)\n"); return 2; }
        }

    // --design FILE (docs/inverse_design_m1.md) is read by --scene openspace only, in the default frame.
    for (size_t i = 1; i < fwd.size(); ++i)
        if (std::strcmp(fwd[i], "--design") == 0) {
            if (std::strcmp(scene, "openspace") != 0) {
                std::fprintf(stderr, "FATAL: --design is read by --scene openspace only in this version (not by --scene %s)\n", scene); return 2; }
            if (dir_s != "+z" || (!pol_s.empty() && pol_s != "x")) {
                std::fprintf(stderr, "FATAL: --design runs in the default frame only in this version (--direction +z, --polarization x)\n"); return 2; }
        }

    // ---- user frame -> core frame (frame.hpp); nothing is rewritten when the frame is the identity ----
    const bool bloch = std::strcmp(scene, "pbc-oblique") == 0;
    fdtd_frame::Frame frame;
    fdtd_frame::Args args;
    fdtd_frame::Post post;
    std::vector<std::string> tmpfiles;
    std::vector<std::string> keep;
    std::vector<char*> fwd2;
    try {
        int d[3], p[3];
        if (!fdtd_frame::parse_axis(dir_s, d)) throw std::runtime_error("--direction must be one of +x -x +y -y +z -z");
        if (bloch) {
            if (!pol_s.empty()) throw std::runtime_error("--scene pbc-oblique takes --pol s|p (relative to the plane of incidence), not --polarization");
            const int ad = d[0] ? 0 : d[1] ? 1 : 2;                 // reference axis: y for +-z, z for +-x, x for +-y
                                                                    // (identity for +z)
            p[0] = p[1] = p[2] = 0; p[(ad + 2) % 3] = 1;
        } else if (pol_s.empty()) {
            fdtd_frame::default_pol(d, p);
        } else {
            int q[3]; if (!fdtd_frame::parse_axis(pol_s, q)) throw std::runtime_error("--polarization must be x, y or z");
            for (int a = 0; a < 3; ++a) p[a] = q[a] < 0 ? -q[a] : q[a];
        }
        // All three cores travel along core +z. pbc and openspace have E along core +x: make_x(d, p) (rows p, d x p, d).
        // pbc-oblique has a reference axis on core y: make(d, p) (rows p x d, p, d).
        const bool open_scene = std::strcmp(scene, "openspace") == 0;
        const bool pbc_scene = std::strcmp(scene, "pbc") == 0;
        const bool wg_scene = std::strcmp(scene, "waveguide") == 0;   // E along core x as well; only +z reaches here
        frame = (pbc_scene || open_scene || wg_scene) ? fdtd_frame::make_x(d, p) : fdtd_frame::make(d, p);
        if (!frame.identity()) {
            for (char* a : fwd) args.v.push_back(a);
            if (std::strcmp(scene, "pbc") == 0) fdtd_frame::translate_pbc(frame, args, post, tmpfiles);
            else if (bloch) fdtd_frame::translate_bloch(frame, args);
            else if (std::strcmp(scene, "openspace") == 0) fdtd_frame::translate_open(frame);
            keep = args.v;
            for (auto& s : keep) fwd2.push_back(&s[0]);
            fwd = fwd2;
            std::printf("[frame] user direction %s, %s %s -> core frame (propagation %s%s); core argv:", dir_s.c_str(),
                        bloch ? "reference axis" : "polarization", fdtd_frame::axis_name(p[0] ? 0 : p[1] ? 1 : 2), "+z",
                        bloch ? "" : ", E along x");
            for (size_t i = 1; i < keep.size(); ++i) std::printf(" %s", keep[i].c_str());
            std::printf("\n");
            std::printf("[frame] core x = user %c%s, core y = user %c%s, core z = user %c%s; the scene's own messages below use core axes\n",
                        frame.sgn(0) > 0 ? '+' : '-', fdtd_frame::axis_name(frame.src(0)), frame.sgn(1) > 0 ? '+' : '-', fdtd_frame::axis_name(frame.src(1)),
                        frame.sgn(2) > 0 ? '+' : '-', fdtd_frame::axis_name(frame.src(2)));
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FATAL: %s\n", e.what()); return 2;
    }
    struct Cleanup { std::vector<std::string>& t; ~Cleanup() { for (auto& f : t) std::remove(f.c_str()); } } cleanup{tmpfiles};

    if (std::strcmp(scene, "pbc") == 0) {
#if defined(FDTD_SCENE_EXCLUDE_PBC) && !defined(FDTD_SCENE_LINK_TUS)
        std::fprintf(stderr, "scene 'pbc' is not compiled into this executable"
                             " (this binary was built with -DFDTD_SCENE_EXCLUDE_PBC; "
                             "for PBC use bin/femtowave or bin/femtowave_fp64)\n");
        return 2;
#else
        const int rc = fdtd_scene_pbc::scene_main((int)fwd.size(), fwd.data());
        if (!frame.identity() && !post.e2map.empty()) fdtd_frame::relabel_e2map(frame, post.e2map);
        return rc;
#endif
    }
    if (std::strcmp(scene, "openspace") == 0) {
#if defined(FDTD_SCENE_EXCLUDE_OPEN) && !defined(FDTD_SCENE_LINK_TUS)
        std::fprintf(stderr, "scene 'openspace' is not compiled into this executable\n");
        return 2;
#else
        return fdtd_scene_open::scene_main((int)fwd.size(), fwd.data());
#endif
    }

    if (std::strcmp(scene, "pbc-oblique") == 0) {
#if defined(FDTD_SCENE_LINK_TUS) && defined(FDTD_SCENE_WITH_BLOCH)
        return fdtd_scene_bloch::scene_main((int)fwd.size(), fwd.data());
#else
        std::fprintf(stderr, "scene 'pbc-oblique' is not compiled into this executable (use bin/femtowave or bin/femtowave_fp64)\n");
        return 2;
#endif
    }

    if (std::strcmp(scene, "waveguide") == 0) {
#if defined(FDTD_SCENE_LINK_TUS) && defined(FDTD_SCENE_WITH_WG)
        return fdtd_scene_wg::scene_main((int)fwd.size(), fwd.data());
#else
        std::fprintf(stderr, "scene 'waveguide' is not compiled into this executable (build with -DFDTD_SCENE_WITH_WG; docs/waveguide.md)\n");
        return 2;
#endif
    }

    // An unknown scene must be an error; never pick one silently (an acceptance test checks this).
    std::fprintf(stderr, "unknown scene: %s\n", scene);
    usage(argv[0]);
    return 2;
}
