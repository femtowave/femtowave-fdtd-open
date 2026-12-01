// =====================================================================================================================
// frame.hpp -- the user's coordinate frame and the solvers' core frame.
//
// Every femtowave solver ("core") is written for one standard set-up, the textbook frame: light travelling along +z.
//   * --scene pbc and --scene openspace inject the plane wave along +z with E along +x and H along +y.
//   * --scene pbc-oblique travels along +z and takes s or p polarisation relative to the plane of incidence (its own
//     --pol flag), so it has no E axis to map; it uses a reference axis instead.
// The user may ask for any axis-aligned propagation direction and, for pbc / openspace, any polarisation axis:
//     --direction  +x | -x | +y | -y | +z | -z          (default +z)
//     --polarization x | y | z                          (default: the first axis perpendicular to the direction, x for +z)
// A proper rotation R (det = +1) takes user vectors to core vectors, v_core = R v_user (d = direction, p = pol.):
//     pbc, openspace   make_x(d, p): rows p, d x p, d      so d -> +z_core, p -> +x_core
//     pbc-oblique      make(d, p):   rows p x d, p, d      so d -> +z_core, p -> +y_core (p = the reference axis)
// The default orientation (+z, x; for pbc-oblique +z with reference axis y) gives R = identity for every scene.
// The solver runs unchanged in its core frame; this layer rewrites what the user typed (per-axis sizes, positions,
// vectors, symmetry planes) into the core frame before the scene starts, and rewrites the orientation-dependent output
// (field maps) back into the user frame after it returns.
// Scalar results (R, T, A, cross-sections) do not depend on the frame and are passed through untouched.
//
// When R is the identity the arguments are passed through byte for byte, so a core-frame run is bit-identical to a run
// without this layer.
// =====================================================================================================================
#pragma once
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fdtd_frame {

struct Frame {
    int R[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};   // v_core[a] = sum_b R[a][b] v_user[b]
    int d[3] = {0, 0, 1}, p[3] = {0, 1, 0};            // user direction and polarisation / reference axis (unit axis vectors)
    bool identity() const {
        for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) if (R[a][b] != (a == b)) return false;
        return true;
    }
    // the user axis that becomes core axis a, and the sign: v_core[a] = sign * v_user[src]
    int src(int a) const { for (int b = 0; b < 3; ++b) if (R[a][b]) return b; return -1; }
    int sgn(int a) const { return R[a][src(a)]; }
    void to_core(const double u[3], double c[3]) const { for (int a = 0; a < 3; ++a) c[a] = R[a][src(a)] * u[src(a)]; }
};

inline const char* axis_name(int a) { return a == 0 ? "x" : a == 1 ? "y" : "z"; }

// "+x", "-y", "z", "x" -> unit axis vector
inline bool parse_axis(const std::string& s, int v[3]) {
    std::string t = s; int sign = 1;
    if (!t.empty() && (t[0] == '+' || t[0] == '-')) { sign = (t[0] == '-') ? -1 : 1; t = t.substr(1); }
    if (t.size() != 1 || t[0] < 'x' || t[0] > 'z') return false;
    v[0] = v[1] = v[2] = 0; v[t[0] - 'x'] = sign; return true;
}

// Rotation for a core with a reference axis on y (pbc-oblique): rows p x d, p, d, so that d -> +z_core and
// p -> +y_core. With d = +z, p = y it is the identity.
inline Frame make(const int d[3], const int p[3]) {
    int dp = d[0] * p[0] + d[1] * p[1] + d[2] * p[2];
    if (dp != 0) throw std::runtime_error("--polarization must be perpendicular to --direction");
    Frame f;
    const int q[3] = {p[1] * d[2] - p[2] * d[1], p[2] * d[0] - p[0] * d[2], p[0] * d[1] - p[1] * d[0]};   // p x d
    for (int b = 0; b < 3; ++b) { f.R[0][b] = q[b]; f.R[1][b] = p[b]; f.R[2][b] = d[b]; f.d[b] = d[b]; f.p[b] = p[b]; }
    return f;
}

// Rotation for a core whose E axis is x (pbc and openspace): rows p, d x p, d, so that d -> +z_core and p -> +x_core.
// With the default d = +z, p = x it is the identity.
inline Frame make_x(const int d[3], const int p[3]) {
    int dp = d[0] * p[0] + d[1] * p[1] + d[2] * p[2];
    if (dp != 0) throw std::runtime_error("--polarization must be perpendicular to --direction");
    Frame f;
    const int q[3] = {d[1] * p[2] - d[2] * p[1], d[2] * p[0] - d[0] * p[2], d[0] * p[1] - d[1] * p[0]};   // d x p
    for (int b = 0; b < 3; ++b) { f.R[0][b] = p[b]; f.R[1][b] = q[b]; f.R[2][b] = d[b]; f.d[b] = d[b]; f.p[b] = p[b]; }
    return f;
}

// the default polarisation axis: the first of x, y, z perpendicular to the direction
inline void default_pol(const int d[3], int p[3]) {
    for (int a = 0; a < 3; ++a) if (d[a] == 0) { p[0] = p[1] = p[2] = 0; p[a] = 1; return; }
}

inline std::string fmt(double v) { if (v == 0) v = 0; char b[64]; std::snprintf(b, sizeof b, "%.17g", v); return b; }   // no "-0"

// ---- argument helpers ----
struct Args {
    std::vector<std::string> v;   // v[0] = program name
    int find(const std::string& k) const { for (size_t i = 1; i < v.size(); ++i) if (v[i] == k) return (int)i; return -1; }
    bool has(const std::string& k) const { return find(k) >= 0; }
    std::string get(const std::string& k, const std::string& def) const { int i = find(k); return (i >= 0 && i + 1 < (int)v.size()) ? v[i + 1] : def; }
};

// Per-axis flags: the user's value for user axis b goes to the core flag of the axis a with R[a][b] != 0.
// names[3] = the flag for x, y, z. Only flags that were given are moved; the others keep their defaults.
inline void permute_axis_flags(const Frame& f, Args& A, const char* const names[3]) {
    std::string val[3]; bool given[3];
    for (size_t i = 1; i < A.v.size(); ++i)
        for (int b = 0; b < 3; ++b)
            if (A.v[i] == names[b] && (i + 1 >= A.v.size() || A.v[i + 1].rfind("--", 0) == 0))
                throw std::runtime_error(std::string("option ") + names[b] + " needs a value");
    for (int b = 0; b < 3; ++b) { int i = A.find(names[b]); given[b] = (i >= 0 && i + 1 < (int)A.v.size()); if (given[b]) val[b] = A.v[i + 1]; }
    std::vector<std::string> out; out.push_back(A.v[0]);
    for (size_t i = 1; i < A.v.size(); ++i) {
        bool is_axis = false; for (int b = 0; b < 3; ++b) if (A.v[i] == names[b]) is_axis = true;
        if (is_axis && i + 1 < A.v.size()) { ++i; continue; }
        out.push_back(A.v[i]);
    }
    for (int a = 0; a < 3; ++a) { const int b = f.src(a); if (given[b]) { out.push_back(names[a]); out.push_back(val[b]); } }
    A.v = out;
}

// ---------------------------------------------------------------------------------------------------------------------
// Scene translators. Each takes the user's arguments and returns the core-frame arguments. They are only called when the
// frame is not the identity.
// ---------------------------------------------------------------------------------------------------------------------
struct Post {                        // what to rewrite after the scene returns
    std::string e2map;               // pbc substrate |E|^2 map to relabel (empty: nothing)
};

// the two user axes perpendicular to the direction, in increasing order (the columns of a particle file, the
// azimuth plane of pbc-oblique: phi is measured from the first towards the second)
inline void inplane_axes(const Frame& f, int& a1, int& a2) {
    int k = 0, ax[2] = {0, 0}; for (int b = 0; b < 3; ++b) if (f.d[b] == 0) ax[k++] = b; a1 = ax[0]; a2 = ax[1];
}

inline void reject_if_present(const Args& A, const char* flag, const char* why) {
    if (A.has(flag)) throw std::runtime_error(std::string(flag) + " " + why);
}

// --scene pbc: core = propagation +z, E along +x, periodic in x and y.
inline void translate_pbc(const Frame& f, Args& A, Post& post, std::vector<std::string>& tmpfiles) {
    static const char* const N[3] = {"--nx", "--ny", "--nz"};
    static const char* const D[3] = {"--dx-nm", "--dy-nm", "--dz-nm"};
    reject_if_present(A, "--field-monitor-enabled", "is only available in the core frame (--direction +z --polarization x, the default)");
    reject_if_present(A, "--field-monitor-i", "is only available in the core frame (--direction +z --polarization x, the default)");
    reject_if_present(A, "--dz-fine-nm", "(z grading) is only available in the core frame (--direction +z --polarization x, the default)");
    permute_axis_flags(f, A, N);
    permute_axis_flags(f, A, D);
    const int ip = A.find("--particles-file");
    if (ip >= 0 && ip + 1 < (int)A.v.size() && A.v[ip + 1] != "none") {
        const double P = std::atof(A.get("--period-um", "7.0").c_str());
        std::ifstream in(A.v[ip + 1]);
        if (!in) throw std::runtime_error("cannot open --particles-file " + A.v[ip + 1]);
        int a1, a2; inplane_axes(f, a1, a2);
        char name[] = "/tmp/femtowave_particles_XXXXXX";
        const int fd = mkstemp(name); if (fd < 0) throw std::runtime_error("cannot create a temporary particle file");
        FILE* out = fdopen(fd, "w");
        std::fprintf(out, "# core-frame copy of %s (femtowave frame layer)\n", A.v[ip + 1].c_str());
        std::string line;
        while (std::getline(in, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream is(line); double c1, c2, dia;
            if (!(is >> c1 >> c2 >> dia)) continue;
            double u[3] = {0, 0, 0}; u[a1] = c1; u[a2] = c2;
            double c[3]; f.to_core(u, c);
            for (int a = 0; a < 2; ++a) { c[a] = std::fmod(c[a], P); if (c[a] < 0) c[a] += P; }
            std::fprintf(out, "%s %s %s\n", fmt(c[0]).c_str(), fmt(c[1]).c_str(), fmt(dia).c_str());
        }
        std::fclose(out);
        tmpfiles.push_back(name); A.v[ip + 1] = name;
    }
    const std::string outdir = A.has("--output-dir") ? A.get("--output-dir", "") : "output/" + A.get("--case-name", "adm_case");
    post.e2map = outdir + "/substrate_E2map.csv";
}

// --scene pbc: rewrite the |E|^2 map on the core y-z plane (first column k = z index, second column j = y index,
// read into K and I) into user axes.
inline void relabel_e2map(const Frame& f, const std::string& path) {
    std::ifstream in(path); if (!in) return;
    std::vector<std::string> head; std::vector<int> K, I; std::vector<std::string> V; std::string line;
    int kmax = 0, imax = 0;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        if (line[0] == '#' || !std::isdigit((unsigned char)line[0])) { head.push_back(line); continue; }
        int k, i; char val[64];
        if (std::sscanf(line.c_str(), "%d,%d,%63s", &k, &i, val) != 3) { head.push_back(line); continue; }
        K.push_back(k); I.push_back(i); V.push_back(val); kmax = std::max(kmax, k); imax = std::max(imax, i);
    }
    in.close();
    const int bz = f.src(2), by = f.src(1);
    std::ofstream out(path);
    for (auto& h : head) {
        if (h[0] == '#') out << h << "   [core frame; the columns below are in the user frame]\n";
    }
    out << axis_name(bz) << "_index," << axis_name(by) << "_index,E2\n";
    for (size_t n = 0; n < K.size(); ++n) {
        const int k = f.sgn(2) > 0 ? K[n] : kmax + 1 - K[n];
        const int i = f.sgn(1) > 0 ? I[n] : imax + 1 - I[n];
        out << k << "," << i << "," << V[n] << "\n";
    }
}

// --scene openspace: vectors and symmetry planes are given through the environment. The DPW direction and polarisation
// vectors are rotated; each FDTD_SYM_<axis> moves with its axis, so a user plane normal to E becomes the core
// FDTD_SYM_X (PEC) and one normal to H the core FDTD_SYM_Y (PMC). The planes pass through the scatterer centre, so the
// sign of the axis does not matter.
inline void setenv_vec(const Frame& f, const char* name, bool integer) {
    const char* s = std::getenv(name); if (!s) return;
    double u[3];
    if (std::sscanf(s, "%lf,%lf,%lf", &u[0], &u[1], &u[2]) != 3) return;   // the scene reports the malformed value
    double c[3]; f.to_core(u, c);
    std::string v = integer ? std::to_string((long long)std::llround(c[0])) + "," + std::to_string((long long)std::llround(c[1])) + "," + std::to_string((long long)std::llround(c[2]))
                            : fmt(c[0]) + "," + fmt(c[1]) + "," + fmt(c[2]);
    setenv(name, v.c_str(), 1);
}
inline void translate_open(const Frame& f) {
    setenv_vec(f, "FDTD_INCIDENT_DIR", true);
    setenv_vec(f, "FDTD_INCIDENT_POL", false);
    static const char* const SYM[3] = {"FDTD_SYM_X", "FDTD_SYM_Y", "FDTD_SYM_Z"};
    std::string val[3]; bool on[3];
    for (int b = 0; b < 3; ++b) { const char* s = std::getenv(SYM[b]); on[b] = (s != nullptr); if (on[b]) val[b] = s; unsetenv(SYM[b]); }
    for (int a = 0; a < 3; ++a) { const int b = f.src(a); if (on[b]) setenv(SYM[a], val[b].c_str(), 1); }
}

// --scene pbc-oblique: core = propagation +z, periodic in x and y, cell units.
inline void translate_bloch(const Frame& f, Args& A) {
    static const char* const N[3] = {"--nx", "--ny", "--nz"};
    const int Nu[3] = {std::atoi(A.get("--nx", "4").c_str()), std::atoi(A.get("--ny", "4").c_str()), std::atoi(A.get("--nz", "400").c_str())};
    const int bz = f.src(2); const bool flip = f.sgn(2) < 0; const int Nprop = Nu[bz];
    permute_axis_flags(f, A, N);
    int a1, a2; inplane_axes(f, a1, a2);
    for (size_t i = 1; i < A.v.size(); ++i) {
        const std::string k = A.v[i];
        if (k == "--layer" && i + 3 < A.v.size()) {
            if (flip) {   // a layer is the half-open interval [z0, z1); its mirror image is (N - z1, N - z0]. Grid nodes sit on
                          // a half-cell lattice, so [N - z1 + e, N - z0 + e) with e much smaller than half a cell selects exactly
                          // the mirrored nodes, whether or not the user's boundaries fall on nodes.
                const double e = 1e-9, z0 = std::atof(A.v[i + 1].c_str()), z1 = std::atof(A.v[i + 2].c_str());
                A.v[i + 1] = fmt(Nprop - z1 + e); A.v[i + 2] = fmt(Nprop - z0 + e); }
            i += 3;
        } else if (k == "--sphere" && i + 5 < A.v.size()) {
            double u[3] = {std::atof(A.v[i + 1].c_str()), std::atof(A.v[i + 2].c_str()), std::atof(A.v[i + 3].c_str())}, c[3];
            f.to_core(u, c);
            for (int a = 0; a < 3; ++a) if (c[a] < 0) c[a] += Nu[f.src(a)];   // negative -> one period / the length along z
            for (int a = 0; a < 3; ++a) A.v[i + 1 + a] = fmt(c[a]);
            i += 5;
        } else if ((k == "--src-z" || k == "--ref-z" || k == "--trn-z") && i + 1 < A.v.size()) {
            if (flip) A.v[i + 1] = std::to_string(Nprop - std::atoi(A.v[i + 1].c_str()));
            ++i;
        } else if (k == "--phi" && i + 1 < A.v.size()) {
            const double ph = std::atof(A.v[i + 1].c_str()) * M_PI / 180.0;
            double u[3] = {0, 0, 0}; u[a1] = std::cos(ph); u[a2] = std::sin(ph);
            double c[3]; f.to_core(u, c);
            A.v[i + 1] = fmt(std::atan2(c[1], c[0]) * 180.0 / M_PI);
            ++i;
        }
    }
    if (!A.has("--phi")) {   // phi = 0 in the user frame is not phi = 0 in the core frame once the frame is rotated
        double u[3] = {0, 0, 0}; u[a1] = 1.0; double c[3]; f.to_core(u, c);
        A.v.push_back("--phi"); A.v.push_back(fmt(std::atan2(c[1], c[0]) * 180.0 / M_PI));
    }
}

}  // namespace fdtd_frame
