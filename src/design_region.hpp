#pragma once
// =============================================================================
// Design regions, region DFT monitors and current sources of the open-space scene (docs/inverse_design_m1.md):
// the --design FILE reader, the index boxes, the binary file formats and the host model of the DFT convention.
// Host only, no CUDA: the kernels and the launches are in scene_openspace.cu. Unit-tested by tests/host (M1-b).
//
// Conventions (the solver's own, restated here so that Python and the solver agree by construction):
//   * sample (i, k, j) of component Ex / Ez / Ey = the solver's Yee sample of that component at those indices
//     (Ex half a cell off along x, Ez along z, Ey along y; indices 1-based as in the field arrays);
//   * the running DFT of a per-step value x[n]: sum_{n=1}^{nmax} x[n] exp(-i omega n dt), the accumulation the monitors
//     do (k_phase_step advances the phase to exp(-i omega n dt) before the accumulators of step n run);
//   * a region file holds, for every sample of the index box and every design frequency, that DFT of the field after
//     the update of step n, i.e. E at t = n dt.
// Binary files are little-endian, the layout of every array is (i, k, j) C order (j fastest), frequency fastest where a
// frequency index exists.
// =============================================================================

#include "json_mini.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <array>
#include <string>
#include <vector>

namespace fdtd {
namespace design {

struct Region {
    std::string name;
    int i0 = 0, i1 = -1, k0 = 0, k1 = -1, j0 = 0, j1 = -1;   // inclusive index box, 1-based solver indices
    std::string dft_out;                                       // file written at the end of the run ("" = none)
    int ni() const { return i1 - i0 + 1; }
    int nk() const { return k1 - k0 + 1; }
    int nj() const { return j1 - j0 + 1; }
    size_t count() const { return (size_t)ni() * (size_t)nk() * (size_t)nj(); }
    bool valid() const { return ni() >= 1 && nk() >= 1 && nj() >= 1; }
    // flat sample index of (i, k, j) inside the box
    size_t flat(int i, int k, int j) const { return ((size_t)(i - i0) * (size_t)nk() + (size_t)(k - k0)) * (size_t)nj() + (size_t)(j - j0); }
};

struct Spec {
    std::string path;                        // the design file itself
    std::vector<double> wavelengths_nm;      // requested design wavelengths (snapped to the monitor table at setup)
    std::vector<Region> regions;
    int    design_region = -1;               // index into regions, or -1 (no design samples)
    std::string eps_map;                     // eps-map file (relative to the design file's directory), "" = none
    double eps_lo = 1.0, eps_hi = 1.0;       // eps_bounds
    std::string sources;                     // source file, "" = none
    bool   plane_wave = true;                // false: the forward pulse is zeroed (adjoint run)
    std::string dir;                         // directory of the design file (for relative paths)
    std::string resolve(const std::string& f) const { return (f.empty() || f[0] == '/' || dir.empty()) ? f : dir + "/" + f; }
};

// ---- the eps-map file ---------------------------------------------------------------------------------------------
struct EpsMap {
    int ni = 0, nk = 0, nj = 0;
    std::vector<double> ex, ez, ey;          // one value per sample of the box, (i, k, j) C order
};

// ---- the source file ---------------------------------------------------------------------------------------------
struct SourceList {
    int nsrc = 0, K = 0, nsteps = 0;         // nsteps = nmax + 1 entries per basis function (index 0 unused)
    std::vector<int32_t> sample;             // nsrc x 4: comp (0 = Ex, 1 = Ez, 2 = Ey), i, k, j
    std::vector<double>  B;                  // nsrc x K x 2 (re, im): s_p[n] = Re sum_k B_pk phi_k[n]
    std::vector<double>  phi;                // K x nsteps x 2 (re, im)
};

inline bool read_exact(std::FILE* f, void* p, size_t n) { return std::fread(p, 1, n, f) == n; }

inline bool load_eps_map(const std::string& path, EpsMap& out, std::string& err) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "cannot open eps map " + path; return false; }
    char magic[8]; int32_t hdr[5];
    if (!read_exact(f, magic, 8) || std::memcmp(magic, "FWEPSMAP", 8) != 0) { std::fclose(f); err = path + ": not an eps map (magic)"; return false; }
    if (!read_exact(f, hdr, sizeof hdr) || hdr[0] != 1) { std::fclose(f); err = path + ": eps map version must be 1"; return false; }
    out.ni = hdr[1]; out.nk = hdr[2]; out.nj = hdr[3];
    if (out.ni < 1 || out.nk < 1 || out.nj < 1) { std::fclose(f); err = path + ": eps map box is empty"; return false; }
    const size_t n = (size_t)out.ni * (size_t)out.nk * (size_t)out.nj;
    out.ex.resize(n); out.ez.resize(n); out.ey.resize(n);
    const bool ok = read_exact(f, out.ex.data(), n * sizeof(double)) && read_exact(f, out.ez.data(), n * sizeof(double)) &&
                    read_exact(f, out.ey.data(), n * sizeof(double));
    std::fclose(f);
    if (!ok) { err = path + ": eps map is shorter than its header says"; return false; }
    for (size_t q = 0; q < n; ++q)
        if (!(out.ex[q] == out.ex[q]) || !(out.ez[q] == out.ez[q]) || !(out.ey[q] == out.ey[q])) { err = path + ": eps map holds NaN"; return false; }
    return true;
}

inline bool load_sources(const std::string& path, SourceList& out, std::string& err) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "cannot open source file " + path; return false; }
    char magic[8]; int32_t hdr[4];
    if (!read_exact(f, magic, 8) || std::memcmp(magic, "FWSRCLST", 8) != 0) { std::fclose(f); err = path + ": not a source file (magic)"; return false; }
    if (!read_exact(f, hdr, sizeof hdr) || hdr[0] != 1) { std::fclose(f); err = path + ": source file version must be 1"; return false; }
    out.nsrc = hdr[1]; out.K = hdr[2]; out.nsteps = hdr[3];
    if (out.nsrc < 1 || out.K < 1 || out.nsteps < 2) { std::fclose(f); err = path + ": source file counts must be positive"; return false; }
    out.sample.resize((size_t)out.nsrc * 4u);
    out.B.resize((size_t)out.nsrc * (size_t)out.K * 2u);
    out.phi.resize((size_t)out.K * (size_t)out.nsteps * 2u);
    const bool ok = read_exact(f, out.sample.data(), out.sample.size() * sizeof(int32_t)) &&
                    read_exact(f, out.B.data(), out.B.size() * sizeof(double)) &&
                    read_exact(f, out.phi.data(), out.phi.size() * sizeof(double));
    std::fclose(f);
    if (!ok) { err = path + ": source file is shorter than its header says"; return false; }
    for (double v : out.B)   if (!(v == v)) { err = path + ": source amplitudes hold NaN"; return false; }
    for (double v : out.phi) if (!(v == v)) { err = path + ": source basis holds NaN"; return false; }
    for (int p = 0; p < out.nsrc; ++p) {
        const int c = out.sample[(size_t)p * 4u];
        if (c < 0 || c > 2) { err = path + ": component must be 0 (Ex), 1 (Ez) or 2 (Ey)"; return false; }
    }
    {   // the same (component, i, k, j) twice would race in k_add_sources (one non-atomic update per entry): refuse it
        std::vector<std::array<int32_t, 4> > keys((size_t)out.nsrc);
        for (int p = 0; p < out.nsrc; ++p)
            for (int q = 0; q < 4; ++q) keys[(size_t)p][(size_t)q] = out.sample[(size_t)p * 4u + (size_t)q];
        std::sort(keys.begin(), keys.end());
        for (size_t p = 1; p < keys.size(); ++p)
            if (keys[p] == keys[p - 1]) {
                err = path + ": source sample (" + std::to_string(keys[p][0]) + ", " + std::to_string(keys[p][1]) + ", " +
                      std::to_string(keys[p][2]) + ", " + std::to_string(keys[p][3]) + ") is listed twice";
                return false;
            }
    }
    return true;
}

// the time signal of source p at step n (the solver's kernel evaluates the same sum)
inline double source_signal(const SourceList& S, int p, int n) {
    double s = 0.0;
    for (int k = 0; k < S.K; ++k) {
        const double br = S.B[((size_t)p * (size_t)S.K + (size_t)k) * 2u], bi = S.B[((size_t)p * (size_t)S.K + (size_t)k) * 2u + 1u];
        const double pr = S.phi[((size_t)k * (size_t)S.nsteps + (size_t)n) * 2u], pi = S.phi[((size_t)k * (size_t)S.nsteps + (size_t)n) * 2u + 1u];
        s += br * pr - bi * pi;
    }
    return s;
}

// the solver's running DFT of a per-step value x[n], n = 1 .. nmax (x[0] is ignored, like pulse_table[0])
inline std::complex<double> running_dft(const std::vector<double>& x, double omega, double dt) {
    std::complex<double> acc(0.0, 0.0);
    for (size_t n = 1; n < x.size(); ++n) acc += x[n] * std::exp(std::complex<double>(0.0, -omega * (double)n * dt));
    return acc;
}

// ---- the region output file --------------------------------------------------------------------------------------
struct RegionHeader {
    int32_t ni = 0, nk = 0, nj = 0, K = 0, nsteps_run = 0, i0 = 0, k0 = 0, j0 = 0;
    double dx = 0, dy = 0, dz = 0, dt = 0, ic = 0, kc = 0, jc = 0;
};

inline bool write_region_file(const std::string& path, const RegionHeader& h, const std::vector<double>& lambda_nm,
                              const std::vector<double>& omega, const std::vector<int32_t>& nf_index,
                              const std::complex<double>* ex, const std::complex<double>* ez, const std::complex<double>* ey,
                              std::string& err) {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) { err = "cannot write " + path; return false; }
    const int32_t version = 1, reserved = 0;
    bool ok = std::fwrite("FWDFTREG", 1, 8, f) == 8 && std::fwrite(&version, 4, 1, f) == 1;
    const int32_t ints[9] = {h.ni, h.nk, h.nj, h.K, h.nsteps_run, h.i0, h.k0, h.j0, reserved};
    const double dbl[7] = {h.dx, h.dy, h.dz, h.dt, h.ic, h.kc, h.jc};
    ok = ok && std::fwrite(ints, sizeof ints, 1, f) == 1 && std::fwrite(dbl, sizeof dbl, 1, f) == 1;
    ok = ok && std::fwrite(lambda_nm.data(), sizeof(double), (size_t)h.K, f) == (size_t)h.K;
    ok = ok && std::fwrite(omega.data(), sizeof(double), (size_t)h.K, f) == (size_t)h.K;
    ok = ok && std::fwrite(nf_index.data(), sizeof(int32_t), (size_t)h.K, f) == (size_t)h.K;
    const size_t n = (size_t)h.ni * (size_t)h.nk * (size_t)h.nj * (size_t)h.K;
    ok = ok && std::fwrite(ex, sizeof(std::complex<double>), n, f) == n;
    ok = ok && std::fwrite(ez, sizeof(std::complex<double>), n, f) == n;
    ok = ok && std::fwrite(ey, sizeof(std::complex<double>), n, f) == n;
    if (std::fclose(f) != 0) ok = false;
    if (!ok) err = "short write to " + path;
    return ok;
}

// ---- the design file -----------------------------------------------------------------------------------------------
namespace detail {
inline bool get_int(const json::Value* v, int& out) { if (!v || v->kind != json::Value::Number) return false; out = (int)std::lround(v->num); return (double)out == v->num; }
inline bool get_num(const json::Value* v, double& out) { if (!v || v->kind != json::Value::Number) return false; out = v->num; return true; }
inline bool get_str(const json::Value* v, std::string& out) { if (!v || v->kind != json::Value::String) return false; out = v->str; return true; }
inline bool get_box(const json::Value* v, int& a, int& b, const char* what, std::string& err) {
    if (!v || v->kind != json::Value::Array || v->arr.size() != 2 || !get_int(&v->arr[0], a) || !get_int(&v->arr[1], b)) {
        err = std::string("region \"") + what + "\": [lo, hi] integer pair expected"; return false; }
    if (b < a) { err = std::string("region \"") + what + "\": hi < lo"; return false; }
    return true;
}
}  // namespace detail

// Reads design.json. Index boxes are given directly ("i": [i0, i1], "k": [k0, k1], "j": [j0, j1]); the Python package
// converts lengths to indices with the grid it knows. Returns false with the reason in err.
inline bool load(const std::string& path, Spec& out, std::string& err) {
    std::ifstream in(path.c_str());
    if (!in) { err = "cannot open " + path; return false; }
    std::stringstream ss; ss << in.rdbuf();
    json::Value root;
    { std::string perr; if (!json::parse(ss.str(), root, perr)) { err = path + ": " + perr; return false; } }
    if (root.kind != json::Value::Object) { err = path + ": the top level must be an object"; return false; }
    out = Spec();
    out.path = path;
    { const size_t s = path.find_last_of('/'); out.dir = (s == std::string::npos) ? "" : path.substr(0, s); }
    static const char* known[] = {"version", "frequencies_nm", "regions", "design", "sources", "plane_wave"};
    for (const auto& kv : root.obj) {
        bool ok = false; for (const char* k : known) if (kv.first == k) ok = true;
        if (!ok) { err = path + ": unknown key \"" + kv.first + "\""; return false; }
    }
    int version = 1;
    if (root.get("version") && !detail::get_int(root.get("version"), version)) { err = path + ": version must be an integer"; return false; }
    if (version != 1) { err = path + ": version must be 1"; return false; }
    const json::Value* fr = root.get("frequencies_nm");
    if (!fr || fr->kind != json::Value::Array || fr->arr.empty()) { err = path + ": frequencies_nm must be a non-empty array of wavelengths in nm"; return false; }
    for (const auto& v : fr->arr) { double w; if (!detail::get_num(&v, w) || !(w > 0.0)) { err = path + ": frequencies_nm must hold positive numbers"; return false; } out.wavelengths_nm.push_back(w); }
    const json::Value* rg = root.get("regions");
    if (!rg || rg->kind != json::Value::Array || rg->arr.empty()) { err = path + ": regions must be a non-empty array"; return false; }
    for (const auto& r : rg->arr) {
        if (r.kind != json::Value::Object) { err = path + ": every region must be an object"; return false; }
        Region R;
        if (!detail::get_str(r.get("name"), R.name) || R.name.empty()) { err = path + ": a region needs a name"; return false; }
        for (const auto& o : out.regions) if (o.name == R.name) { err = path + ": region name \"" + R.name + "\" is used twice"; return false; }
        std::string berr;
        if (!detail::get_box(r.get("i"), R.i0, R.i1, R.name.c_str(), berr) || !detail::get_box(r.get("k"), R.k0, R.k1, R.name.c_str(), berr) ||
            !detail::get_box(r.get("j"), R.j0, R.j1, R.name.c_str(), berr)) { err = path + ": " + berr; return false; }
        if (r.get("dft_out") && !detail::get_str(r.get("dft_out"), R.dft_out)) { err = path + ": region \"" + R.name + "\": dft_out must be a string"; return false; }
        for (const auto& kv : r.obj)
            if (kv.first != "name" && kv.first != "i" && kv.first != "k" && kv.first != "j" && kv.first != "dft_out") {
                err = path + ": region \"" + R.name + "\": unknown key \"" + kv.first + "\""; return false; }
        out.regions.push_back(R);
    }
    if (const json::Value* d = root.get("design")) {
        if (d->kind != json::Value::Object) { err = path + ": design must be an object"; return false; }
        std::string rname;
        if (!detail::get_str(d->get("region"), rname)) { err = path + ": design.region must name a region"; return false; }
        for (size_t q = 0; q < out.regions.size(); ++q) if (out.regions[q].name == rname) out.design_region = (int)q;
        if (out.design_region < 0) { err = path + ": design.region \"" + rname + "\" is not in regions"; return false; }
        if (!detail::get_str(d->get("eps_map"), out.eps_map) || out.eps_map.empty()) { err = path + ": design.eps_map must be a file name"; return false; }
        const json::Value* b = d->get("eps_bounds");
        if (!b || b->kind != json::Value::Array || b->arr.size() != 2 || !detail::get_num(&b->arr[0], out.eps_lo) || !detail::get_num(&b->arr[1], out.eps_hi) ||
            !(out.eps_lo >= 1.0) || !(out.eps_hi >= out.eps_lo)) { err = path + ": design.eps_bounds must be [lo, hi] with 1 <= lo <= hi"; return false; }
        for (const auto& kv : d->obj)
            if (kv.first != "region" && kv.first != "eps_map" && kv.first != "eps_bounds") { err = path + ": design: unknown key \"" + kv.first + "\""; return false; }
    }
    if (root.get("sources") && (!detail::get_str(root.get("sources"), out.sources) || out.sources.empty())) { err = path + ": sources must be a file name"; return false; }
    if (const json::Value* pw = root.get("plane_wave")) { if (pw->kind != json::Value::Bool) { err = path + ": plane_wave must be true or false"; return false; } out.plane_wave = pw->b; }
    return true;
}

// Snap each requested wavelength to the nearest entry of the monitor table (lambda_nm[1..nfreq]); refuses two requests
// that land on the same entry. Returns the 1-based table indices.
inline bool snap_frequencies(const Spec& S, const double* lambda_nm, int nfreq, std::vector<int32_t>& nf_index, std::string& err) {
    nf_index.clear();
    for (double w : S.wavelengths_nm) {
        int best = 1; double dbest = std::fabs(lambda_nm[1] - w);
        for (int i = 2; i <= nfreq; ++i) { const double d = std::fabs(lambda_nm[i] - w); if (d < dbest) { dbest = d; best = i; } }
        for (int32_t u : nf_index) if (u == best) { err = "two design wavelengths snap to the same monitor frequency (table entry " + std::to_string(best) + "); raise nfreq or move one"; return false; }
        nf_index.push_back(best);
    }
    return true;
}

}  // namespace design
}  // namespace fdtd
