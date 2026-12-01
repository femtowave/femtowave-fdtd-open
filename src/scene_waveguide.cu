// =====================================================================================================================
// femtowave scene "waveguide": a dielectric waveguide along +z, fed by one of its own guided modes (feature F2).
//
// Coordinates (the femtowave convention): light propagates along +z; x and y span the cross-section.
// Units: cell size 1 (dx = dy = dz), c = eps0 = mu0 = 1, dt = S (the Courant number), H scaled by eta0.
// Yee positions of cell (i, j, k), the transverse ones identical to src/mode_solver.hpp:
//     Ex(i+1/2, j, k)      Ey(i, j+1/2, k)      Ez(i, j, k+1/2)
//     Hx(i, j+1/2, k+1/2)  Hy(i+1/2, j, k+1/2)  Hz(i+1/2, j+1/2, k)
// Storage: index (k * Ny + j) * Nx + i (x fastest). Beyond the last sample of every axis the fields are zero, and the
// tangential E on the planes x = 0, y = 0, z = 0 is held at zero: PEC behind a CPML (kappa = 1, alpha = 0, cubic
// grading) of npml cells on all six faces.
//
// Structure (this first version): a z-invariant strip of width w and height h, n_core in n_clad, centred in the
// cross-section. Permittivity is sampled at each component's own position, mirror-symmetric about the centre node,
// with the mean permittivity on a sample that lies exactly on an interface (the rule of examples 7-11).
//
// Mode injection (total-field / scattered-field on the plane k = ks; total field for k >= ks):
//   * the mode (e_t, h_t) is the TE0 of the same cross-section from src/mode_solver.hpp, solved with the k0 that the
//     leapfrog update sees, k0~ = (2/S) sin(k0 S / 2). With beta~ = sqrt(K2), (2) sin(beta / 2) = beta~ is the grid's
//     own propagation constant, so E_t(k) = e_t exp(-i beta k), H_t(k+1/2) = h_t exp(-i beta (k+1/2)) satisfies the
//     discrete update exactly at the design frequency;
//   * the time signal comes from an auxiliary 1-D line with eps1 = K2 / k0~^2 (so its discrete wavenumber is beta at
//     omega0): E_inc(ks, n) = e_t a(n), H_inc(ks-1/2, n+1/2) = h_t (k0~/beta~) b(n+1/2);
//   * the incident fields enter only through the z differences across the plane (the four corrections below).
// At the design frequency the scattered region k < ks receives nothing; away from it the injected profile and the
// line's dispersion are those of omega0, and some power leaks (reported, not hidden).
//
// Monitors: a running DFT of the tangential E on plane k and of the tangential H on k-1/2 and k+1/2, at five
// frequencies around omega0. The host then computes, per plane and frequency, the flux P = 1/2 Re sum E x conj(Hbar)
// (Hbar = mean of the two H planes) and the forward / backward amplitudes of the injected mode (docs/waveguide.md).
//
// The same source builds for the GPU (nvcc) and for the CPU (g++ -x c++): every update is a __host__ __device__
// per-cell function and only the launch layer differs (the pattern of scene_pbc_oblique.cu). The CPU build is how the
// physics is checked without a GPU (.github/ci/wg_scene_checks.sh).
//
// Build alone:          nvcc -O3 -arch=sm_86 -std=c++17 [-DFDTD_USE_FLOAT] -I src src/scene_waveguide.cu
//                       g++  -O2 -std=c++17 -x c++ -I src src/scene_waveguide.cu        (CPU, fp64)
// Linked into femtowave: -DFDTD_SCENE_NO_MAIN, and the driver with -DFDTD_SCENE_WITH_WG: femtowave --scene waveguide
// =====================================================================================================================
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "mode_solver.hpp"

#ifdef __CUDACC__
#include <cuda_runtime.h>
#define HD __host__ __device__ __forceinline__
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(3); } } while (0)
#else
#define HD inline
#endif

namespace fdtd_scene_wg {

#ifdef FDTD_USE_FLOAT
typedef float real;
#else
typedef double real;
#endif

// CPML coefficient profiles along one axis: at the integer positions (used by the derivatives of H, i.e. in the E
// update) and at the half positions (derivatives of E, in the H update). b = exp(-sigma S), c = b - 1; b = 1, c = 0
// outside the absorbing layers.
struct Prof { const real *bI, *cI, *bH, *cH; };

struct Grid {
    int Nx, Ny, Nz;
    real S;
    real *Ex, *Ey, *Ez, *Hx, *Hy, *Hz;
    // CPML memory, one per derivative term: p<field><axis of the derivative>
    // stored only in the two CPML slabs along the axis of the derivative (2 W cells: [0, W) and [N - W, N)); outside,
    // b = 1 and c = +0 exactly (profile()), so psi is +0 there for ever and is neither read nor written
    real *pHxy, *pHxz, *pHyz, *pHyx, *pHzx, *pHzy, *pExy, *pExz, *pEyz, *pEyx, *pEzx, *pEzy;
    int Wx, Wy, Wz;                // slab width per axis (npml; npml - 1 under FDTD_WG_BUG=psi_slab)
    const real *cbx, *cby, *cbz;   // S / eps at the Ex, Ey, Ez positions, index j * Nx + i (z-invariant)
    Prof px, py, pz;
};
HD size_t ID(const Grid& g, int i, int j, int k) { return ((size_t)k * g.Ny + j) * g.Nx + i; }
HD size_t IT(const Grid& g, int i, int j) { return (size_t)j * g.Nx + i; }
// slab index along one axis: low slab 0..W-1, high slab W..2W-1, -1 outside both
HD int SL(int n, int N, int W) { return n < W ? n : (n >= N - W ? n - (N - W) + W : -1); }
HD size_t PX(const Grid& g, int s, int j, int k) { return ((size_t)k * g.Ny + j) * (size_t)(2 * g.Wx) + s; }
HD size_t PY(const Grid& g, int i, int s, int k) { return ((size_t)k * (2 * g.Wy) + s) * g.Nx + i; }
HD size_t PZ(const Grid& g, int i, int j, int s) { return ((size_t)s * g.Ny + j) * g.Nx + i; }

// ---- H half step: H -= S curl E (fields beyond the last sample are zero) ----
HD void cell_H(const Grid& g, int i, int j, int k) {
    const size_t id = ID(g, i, j, k);
    const real ez = g.Ez[id], ey = g.Ey[id], ex = g.Ex[id];
    const real ez_j = j + 1 < g.Ny ? g.Ez[ID(g, i, j + 1, k)] : real(0);
    const real ez_i = i + 1 < g.Nx ? g.Ez[ID(g, i + 1, j, k)] : real(0);
    const real ey_k = k + 1 < g.Nz ? g.Ey[ID(g, i, j, k + 1)] : real(0);
    const real ex_k = k + 1 < g.Nz ? g.Ex[ID(g, i, j, k + 1)] : real(0);
    const real ey_i = i + 1 < g.Nx ? g.Ey[ID(g, i + 1, j, k)] : real(0);
    const real ex_j = j + 1 < g.Ny ? g.Ex[ID(g, i, j + 1, k)] : real(0);
    const int sx = SL(i, g.Nx, g.Wx), sy = SL(j, g.Ny, g.Wy), sz = SL(k, g.Nz, g.Wz);
    // outside its slab a psi is +0 and the field update still adds it: (d + (+0)) is the operation of the full-grid code
    {   // Hx(i, j+1/2, k+1/2): dEz/dy - dEy/dz
        const real dy = ez_j - ez, dz = ey_k - ey;
        real qy = real(0), qz = real(0);
        if (sy >= 0) { const size_t q = PY(g, i, sy, k); g.pHxy[q] = g.py.bH[j] * g.pHxy[q] + g.py.cH[j] * dy; qy = g.pHxy[q]; }
        if (sz >= 0) { const size_t q = PZ(g, i, j, sz); g.pHxz[q] = g.pz.bH[k] * g.pHxz[q] + g.pz.cH[k] * dz; qz = g.pHxz[q]; }
        g.Hx[id] -= g.S * ((dy + qy) - (dz + qz));
    }
    {   // Hy(i+1/2, j, k+1/2): dEx/dz - dEz/dx
        const real dz = ex_k - ex, dx = ez_i - ez;
        real qz = real(0), qx = real(0);
        if (sz >= 0) { const size_t q = PZ(g, i, j, sz); g.pHyz[q] = g.pz.bH[k] * g.pHyz[q] + g.pz.cH[k] * dz; qz = g.pHyz[q]; }
        if (sx >= 0) { const size_t q = PX(g, sx, j, k); g.pHyx[q] = g.px.bH[i] * g.pHyx[q] + g.px.cH[i] * dx; qx = g.pHyx[q]; }
        g.Hy[id] -= g.S * ((dz + qz) - (dx + qx));
    }
    {   // Hz(i+1/2, j+1/2, k): dEy/dx - dEx/dy
        const real dx = ey_i - ey, dy = ex_j - ex;
        real qx = real(0), qy = real(0);
        if (sx >= 0) { const size_t q = PX(g, sx, j, k); g.pHzx[q] = g.px.bH[i] * g.pHzx[q] + g.px.cH[i] * dx; qx = g.pHzx[q]; }
        if (sy >= 0) { const size_t q = PY(g, i, sy, k); g.pHzy[q] = g.py.bH[j] * g.pHzy[q] + g.py.cH[j] * dy; qy = g.pHzy[q]; }
        g.Hz[id] -= g.S * ((dx + qx) - (dy + qy));
    }
}
// ---- E full step: E += (S / eps) curl H; tangential E on the planes x = 0, y = 0, z = 0 stays zero ----
HD void cell_E(const Grid& g, int i, int j, int k) {
    const size_t id = ID(g, i, j, k), it = IT(g, i, j);
    const real hz = g.Hz[id], hy = g.Hy[id], hx = g.Hx[id];
    const int sx = SL(i, g.Nx, g.Wx), sy = SL(j, g.Ny, g.Wy), sz = SL(k, g.Nz, g.Wz);
    if (j > 0 && k > 0) {   // Ex(i+1/2, j, k): dHz/dy - dHy/dz
        const real dy = hz - g.Hz[ID(g, i, j - 1, k)], dz = hy - g.Hy[ID(g, i, j, k - 1)];
        real qy = real(0), qz = real(0);
        if (sy >= 0) { const size_t q = PY(g, i, sy, k); g.pExy[q] = g.py.bI[j] * g.pExy[q] + g.py.cI[j] * dy; qy = g.pExy[q]; }
        if (sz >= 0) { const size_t q = PZ(g, i, j, sz); g.pExz[q] = g.pz.bI[k] * g.pExz[q] + g.pz.cI[k] * dz; qz = g.pExz[q]; }
        g.Ex[id] += g.cbx[it] * ((dy + qy) - (dz + qz));
    }
    if (i > 0 && k > 0) {   // Ey(i, j+1/2, k): dHx/dz - dHz/dx
        const real dz = hx - g.Hx[ID(g, i, j, k - 1)], dx = hz - g.Hz[ID(g, i - 1, j, k)];
        real qz = real(0), qx = real(0);
        if (sz >= 0) { const size_t q = PZ(g, i, j, sz); g.pEyz[q] = g.pz.bI[k] * g.pEyz[q] + g.pz.cI[k] * dz; qz = g.pEyz[q]; }
        if (sx >= 0) { const size_t q = PX(g, sx, j, k); g.pEyx[q] = g.px.bI[i] * g.pEyx[q] + g.px.cI[i] * dx; qx = g.pEyx[q]; }
        g.Ey[id] += g.cby[it] * ((dz + qz) - (dx + qx));
    }
    if (i > 0 && j > 0) {   // Ez(i, j, k+1/2): dHy/dx - dHx/dy
        const real dx = hy - g.Hy[ID(g, i - 1, j, k)], dy = hx - g.Hx[ID(g, i, j - 1, k)];
        real qx = real(0), qy = real(0);
        if (sx >= 0) { const size_t q = PX(g, sx, j, k); g.pEzx[q] = g.px.bI[i] * g.pEzx[q] + g.px.cI[i] * dx; qx = g.pEzx[q]; }
        if (sy >= 0) { const size_t q = PY(g, i, sy, k); g.pEzy[q] = g.py.bI[j] * g.pEzy[q] + g.py.cI[j] * dy; qy = g.pEzy[q]; }
        g.Ez[id] += g.cbz[it] * ((dx + qx) - (dy + qy));
    }
}
// ---- TF/SF corrections on the plane ks (the only place where the incident fields enter) ----
// After the H step (H at ks - 1/2 is a scattered-field sample whose z difference used the total E(ks)):
//     Hx(ks-1) -= S Ey_inc(ks),  Hy(ks-1) += S Ex_inc(ks)
// After the E step (E at ks is a total-field sample whose z difference used the scattered H(ks-1/2)):
//     Ex(ks) += (S/eps_x) Hy_inc(ks-1/2),  Ey(ks) -= (S/eps_y) Hx_inc(ks-1/2)
HD void cell_tfsf_H(const Grid& g, int i, int j, int ks, real a, const real* ex, const real* ey) {
    const size_t id = ID(g, i, j, ks - 1), it = IT(g, i, j);
    g.Hx[id] -= g.S * ey[it] * a;
    g.Hy[id] += g.S * ex[it] * a;
}
HD void cell_tfsf_E(const Grid& g, int i, int j, int ks, real b, const real* hx, const real* hy) {
    const size_t id = ID(g, i, j, ks), it = IT(g, i, j);
    g.Ex[id] += g.cbx[it] * hy[it] * b;
    g.Ey[id] -= g.cby[it] * hx[it] * b;
}
// ---- running DFT on the planes: E at time t (plane k), H at t - S/2 (planes k-1/2 and k+1/2) ----
// acc layout per (plane p, frequency f): 6 components (Ex, Ey, Hx-, Hy-, Hx+, Hy+) x Nx Ny complex (re, im)
HD void cell_dft(const Grid& g, int i, int j, int p, int k, int nf, const double* cw, const double* sw,
                 const double* cwh, const double* swh, double* acc) {
    const size_t it = IT(g, i, j), n2 = (size_t)g.Nx * g.Ny;
    const double v[6] = {(double)g.Ex[ID(g, i, j, k)], (double)g.Ey[ID(g, i, j, k)],
                         (double)g.Hx[ID(g, i, j, k - 1)], (double)g.Hy[ID(g, i, j, k - 1)],
                         (double)g.Hx[ID(g, i, j, k)], (double)g.Hy[ID(g, i, j, k)]};
    for (int f = 0; f < nf; ++f) {
        double* a = acc + ((size_t)(p * nf + f) * 6) * n2 * 2;
        for (int c = 0; c < 6; ++c) {
            // F(t) exp(-i w t): re += F cos, im -= F sin
            const double cc = c < 2 ? cw[f] : cwh[f], ss = c < 2 ? sw[f] : swh[f];
            a[(c * n2 + it) * 2] += v[c] * cc;
            a[(c * n2 + it) * 2 + 1] -= v[c] * ss;
        }
    }
}

// ============================== launch layer (the only GPU / CPU difference) ==============================
#ifdef __CUDACC__
__global__ void k_H(Grid g) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < g.Nx) cell_H(g, i, blockIdx.y, blockIdx.z); }
__global__ void k_E(Grid g) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < g.Nx) cell_E(g, i, blockIdx.y, blockIdx.z); }
__global__ void k_tH(Grid g, int ks, real a, const real* ex, const real* ey) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < g.Nx) cell_tfsf_H(g, i, blockIdx.y, ks, a, ex, ey); }
__global__ void k_tE(Grid g, int ks, real b, const real* hx, const real* hy) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < g.Nx) cell_tfsf_E(g, i, blockIdx.y, ks, b, hx, hy); }
__global__ void k_dft(Grid g, int p, int k, int nf, const double* cw, const double* sw, const double* cwh, const double* swh, double* acc) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < g.Nx) cell_dft(g, i, blockIdx.y, p, k, nf, cw, sw, cwh, swh, acc); }
template <class T> static T* dev(const std::vector<T>& h) { T* d; CK(cudaMalloc(&d, h.size() * sizeof(T))); CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); return d; }
#endif

// ============================== host side ==============================
struct Cfg {
    double dx_um = 0.02, lambda_um = 1.55, w_um = 0.50, h_um = 0.22, n_core = 3.48, n_clad = 1.444;
    int Nx = 120, Ny = 100, Nz = 230, npml = 12, steps = 10000, ks = 50;
    std::vector<int> mon = {30, 80, 180};
    double S = 0.5, bw = 0.05, smax = 2.2;
    std::string out = "waveguide.dat";
};
static Cfg parse(int argc, char** argv) {
    Cfg c;
    for (int a = 1; a < argc; ++a) {
        const std::string k = argv[a];
        auto need = [&](int n) { if (a + n >= argc) throw std::runtime_error("missing value after " + k); };
        auto num = [&]() { need(1); return std::atof(argv[++a]); };
        if (k == "--dx-um") c.dx_um = num();
        else if (k == "--lambda-um") c.lambda_um = num();
        else if (k == "--wg-width-um") c.w_um = num();
        else if (k == "--wg-height-um") c.h_um = num();
        else if (k == "--n-core") c.n_core = num();
        else if (k == "--n-clad") c.n_clad = num();
        else if (k == "--nx") c.Nx = (int)num();
        else if (k == "--ny") c.Ny = (int)num();
        else if (k == "--nz") c.Nz = (int)num();
        else if (k == "--pml") c.npml = (int)num();
        else if (k == "--pml-smax") c.smax = num();
        else if (k == "--steps") c.steps = (int)num();
        else if (k == "--courant") c.S = num();
        else if (k == "--bandwidth") c.bw = num();
        else if (k == "--src-k") c.ks = (int)num();
        else if (k == "--mon-k") {   // comma-separated E-plane indices; the first one must lie upstream of the source
            need(1); c.mon.clear(); std::string s = argv[++a]; size_t p = 0;
            while (p < s.size()) { size_t q = s.find(',', p); if (q == std::string::npos) q = s.size(); c.mon.push_back(std::atoi(s.substr(p, q - p).c_str())); p = q + 1; }
        }
        else if (k == "--out") { need(1); c.out = argv[++a]; }
        else throw std::runtime_error("unknown option " + k + " (docs/waveguide.md lists the flags)");
    }
    if (c.S <= 0 || c.S >= 1.0 / std::sqrt(3.0)) throw std::runtime_error("--courant must be in (0, 1/sqrt(3))");
    if (c.ks <= c.npml + 2 || c.ks >= c.Nz - c.npml - 2) throw std::runtime_error("--src-k must lie between the z CPML layers");
    for (int k : c.mon) if (k <= c.npml + 1 || k >= c.Nz - c.npml - 1 || k == c.ks) throw std::runtime_error("every --mon-k must lie between the z CPML layers and differ from --src-k");
    if (c.mon.empty() || c.mon[0] >= c.ks) throw std::runtime_error("the first --mon-k must lie upstream of the source (k < src-k)");
    return c;
}

// silicon weight along one axis: 1 inside, 1/2 exactly on the edge, 0 outside (mean permittivity on interfaces)
static double wgt(double a, double w) { const double e = 1e-9; return a < w - e ? 1.0 : (a <= w + e ? 0.5 : 0.0); }

static void profile(int N, int npml, double smax, double S, std::vector<real>& bI, std::vector<real>& cI,
                    std::vector<real>& bH, std::vector<real>& cH) {
    bI.assign(N, 1); cI.assign(N, 0); bH.assign(N, 1); cH.assign(N, 0);
    auto sig = [&](double pos) {
        double d = 0;
        if (pos < npml) d = (npml - pos) / npml;
        else if (pos > N - npml) d = (pos - (N - npml)) / npml;
        return smax * d * d * d;
    };
    for (int n = 0; n < N; ++n) {
        const double b0 = std::exp(-sig(n) * S), b1 = std::exp(-sig(n + 0.5) * S);
        bI[n] = (real)b0; cI[n] = (real)(b0 - 1); bH[n] = (real)b1; cH[n] = (real)(b1 - 1);
    }
}

static int run(const Cfg& c) {
    namespace M = fdtd::mode;
    // test only: e_only | h_sign | k0_plain (must make the gates fail); psi_slab (psi slabs one cell too narrow on every
    // face: the innermost CPML cell, where b < 1, loses its psi; must break byte identity with the correct build)
    const char* bug = std::getenv("FDTD_WG_BUG");
    const std::string B = bug ? bug : "";
    if (!B.empty() && B != "e_only" && B != "h_sign" && B != "k0_plain" && B != "psi_slab") throw std::runtime_error("FDTD_WG_BUG must be e_only, h_sign, k0_plain or psi_slab");
    const int Nx = c.Nx, Ny = c.Ny, Nz = c.Nz; const size_t N2 = (size_t)Nx * Ny, N3 = N2 * Nz;
    const double PI = 3.14159265358979323846;
    const double lam = c.lambda_um / c.dx_um, w0 = 2 * PI / lam;          // in cells; omega0 = k0 (c = 1)
    const double k0t = M::k0_fdtd(w0, c.S);                               // the k0 the leapfrog update sees
    const double ec = c.n_core * c.n_core, el = c.n_clad * c.n_clad;
    const double hw = 0.5 * c.w_um / c.dx_um, hh = 0.5 * c.h_um / c.dx_um, cx = 0.5 * Nx, cy = 0.5 * Ny;
    auto eps = [&](double x, double y) { return el + (ec - el) * wgt(std::fabs(x - cx), hw) * wgt(std::fabs(y - cy), hh); };

    // ---- the mode of the cross-section (same sampling, same positions, PEC at the domain edges) ----
    auto t0 = std::chrono::steady_clock::now();
    const M::Grid2D g2 = M::sample_grid(Nx, Ny, 1.0, 1.0, false, eps);
    M::ModeOptions mo; mo.nmodes = 4;
    const auto modes = M::strip_modes(g2, B == "k0_plain" ? w0 : k0t, mo);
    int sel = -1; for (size_t m = 0; m < modes.size(); ++m) if (modes[m].fx >= 0.5) { sel = (int)m; break; }
    if (sel < 0) throw std::runtime_error("no x-polarised guided mode in this cross-section");
    const M::Mode2D& md = modes[sel];
    const double K2 = md.K2, bt = std::sqrt(K2), beta = M::beta_from_K2(K2, 1.0);   // beta in rad / cell
    const double eps1 = K2 / (k0t * k0t);
    std::printf("[WG] grid %d x %d x %d, CPML %d, S %.3f, steps %d; lambda0 %.4f cells; strip %.1f x %.1f cells, n %.4f / %.4f\n",
                Nx, Ny, Nz, c.npml, c.S, c.steps, lam, 2 * hw, 2 * hh, c.n_core, c.n_clad);
    std::printf("[WG] mode TE0: K2 %.10e, beta %.10e rad/cell (n_eff %.8f), residual %.1e, x-pol %.4f, wall fraction %.1e (%.1f s)\n",
                K2, beta, beta / w0, md.residual, md.fx, md.wall_fraction,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    if (!B.empty()) std::printf("[WG] *** TEST ONLY: FDTD_WG_BUG=%s ***\n", B.c_str());

    // ---- fields, CPML, material ----
    std::vector<real> cbx(N2), cby(N2), cbz(N2), ex(N2), ey(N2), hx(N2), hy(N2);
    for (int i = 0; i < Nx; ++i) for (int j = 0; j < Ny; ++j) {
        const size_t it = (size_t)j * Nx + i, q = (size_t)i * Ny + j;   // mode_solver index i * Ny + j
        cbx[it] = (real)(c.S / eps(i + 0.5, j)); cby[it] = (real)(c.S / eps(i, j + 0.5)); cbz[it] = (real)(c.S / eps(i, j));
        ex[it] = (real)md.ex[q]; ey[it] = (real)md.ey[q];
        const double hs = B == "h_sign" ? -1.0 : 1.0;
        hx[it] = (real)(hs * md.hx[q] * k0t / bt); hy[it] = (real)(hs * md.hy[q] * k0t / bt);   // h_t (k0~ / beta~)
    }
    std::vector<real> bIx, cIx, bHx, cHx, bIy, cIy, bHy, cHy, bIz, cIz, bHz, cHz;
    profile(Nx, c.npml, c.smax, c.S, bIx, cIx, bHx, cHx);
    profile(Ny, c.npml, c.smax, c.S, bIy, cIy, bHy, cHy);
    profile(Nz, c.npml, c.smax, c.S, bIz, cIz, bHz, cHz);

    // ---- auxiliary 1-D line: a at integer m (time n), b at m + 1/2 (time n + 1/2); soft source at m0 ----
    const double v1 = 1.0 / std::sqrt(eps1);
    const int m0 = (int)(0.5 * c.steps * c.S * v1) + 50, ms = m0 + 20, L1 = 2 * m0 + 40;
    std::vector<double> la(L1, 0.0), lb(L1, 0.0);
    const double tau = 2.0 / (c.bw * w0), tc = 3 * tau;

    // ---- DFT frequencies (physical omega; the phase uses the sample times) ----
    const double rel[5] = {-0.05, -0.02, 0.0, 0.02, 0.05}; const int nf = 5;
    const int np = (int)c.mon.size();
    std::vector<double> acc((size_t)np * nf * 6 * N2 * 2, 0.0), inc(2 * nf, 0.0);
    std::vector<double> om(nf), cw(nf), sw(nf), cwh(nf), swh(nf);
    for (int f = 0; f < nf; ++f) om[f] = w0 * (1 + rel[f]);

    Grid g; g.Nx = Nx; g.Ny = Ny; g.Nz = Nz; g.S = (real)c.S;
    const int Wpsi = std::max(0, std::max(c.npml, 0) - (B == "psi_slab" ? 1 : 0));
    g.Wx = g.Wy = g.Wz = Wpsi;
    // psi sizes: x-, y-, z-slab arrays (at least 1 element so that W = 0 still allocates)
    const size_t nPX = std::max<size_t>(1, (size_t)(2 * Wpsi) * Ny * Nz), nPY = std::max<size_t>(1, (size_t)Nx * (2 * Wpsi) * Nz),
                 nPZ = std::max<size_t>(1, N2 * (size_t)(2 * Wpsi));
    const size_t psz[12] = {nPY, nPZ, nPZ, nPX, nPX, nPY, nPY, nPZ, nPZ, nPX, nPX, nPY};   // order of F[6..17] below
#ifdef __CUDACC__
    std::vector<real> zero(N3, 0);
    real* F[18]; for (int a = 0; a < 6; ++a) F[a] = dev(zero);
    for (int a = 0; a < 12; ++a) F[6 + a] = dev(std::vector<real>(psz[a], 0));
    g.Ex = F[0]; g.Ey = F[1]; g.Ez = F[2]; g.Hx = F[3]; g.Hy = F[4]; g.Hz = F[5];
    g.pHxy = F[6]; g.pHxz = F[7]; g.pHyz = F[8]; g.pHyx = F[9]; g.pHzx = F[10]; g.pHzy = F[11];
    g.pExy = F[12]; g.pExz = F[13]; g.pEyz = F[14]; g.pEyx = F[15]; g.pEzx = F[16]; g.pEzy = F[17];
    g.cbx = dev(cbx); g.cby = dev(cby); g.cbz = dev(cbz);
    g.px = {dev(bIx), dev(cIx), dev(bHx), dev(cHx)}; g.py = {dev(bIy), dev(cIy), dev(bHy), dev(cHy)}; g.pz = {dev(bIz), dev(cIz), dev(bHz), dev(cHz)};
    const real *dex = dev(ex), *dey = dev(ey), *dhx = dev(hx), *dhy = dev(hy);
    double* dacc = dev(acc);
    // The DFT phase factors of every step, computed on the host once with the same expressions (and the same order
    // within a step) as the per-step loop below, uploaded once: the per-step 40-byte cudaMemcpy calls are gone and the
    // kernels read the same double values. Row n holds cw[nf], sw[nf], cwh[nf], swh[nf].
    const size_t phase_stride = 4 * (size_t)nf;
    std::vector<double> phases((size_t)std::max(c.steps, 0) * phase_stride);
    for (int n = 0; n < c.steps; ++n) {
        const double t = (n + 1) * c.S;
        double* row = phases.data() + (size_t)n * phase_stride;
        for (int f = 0; f < nf; ++f) {
            row[f] = std::cos(om[f] * t); row[nf + f] = std::sin(om[f] * t);
            row[2 * nf + f] = std::cos(om[f] * (t - 0.5 * c.S)); row[3 * nf + f] = std::sin(om[f] * (t - 0.5 * c.S));
        }
    }
    const double* dphases = phases.empty() ? nullptr : dev(phases);
    // 128 threads (four warps) per block instead of one warp: the same thread -> cell mapping and bounds checks, so
    // every cell and DFT sample still has exactly one writer; no arithmetic or summation order changes.
    const dim3 blk(128), grd3((Nx + 127) / 128, Ny, Nz), grd2((Nx + 127) / 128, Ny);
#else
    std::vector<std::vector<real>> F(18);
    for (int a = 0; a < 18; ++a) F[a].assign(a < 6 ? N3 : psz[a - 6], 0);
    g.Ex = F[0].data(); g.Ey = F[1].data(); g.Ez = F[2].data(); g.Hx = F[3].data(); g.Hy = F[4].data(); g.Hz = F[5].data();
    g.pHxy = F[6].data(); g.pHxz = F[7].data(); g.pHyz = F[8].data(); g.pHyx = F[9].data(); g.pHzx = F[10].data(); g.pHzy = F[11].data();
    g.pExy = F[12].data(); g.pExz = F[13].data(); g.pEyz = F[14].data(); g.pEyx = F[15].data(); g.pEzx = F[16].data(); g.pEzy = F[17].data();
    g.cbx = cbx.data(); g.cby = cby.data(); g.cbz = cbz.data();
    g.px = {bIx.data(), cIx.data(), bHx.data(), cHx.data()}; g.py = {bIy.data(), cIy.data(), bHy.data(), cHy.data()};
    g.pz = {bIz.data(), cIz.data(), bHz.data(), cHz.data()};
#endif

    auto t1 = std::chrono::steady_clock::now();
    for (int n = 0; n < c.steps; ++n) {
        // H: n - 1/2 -> n + 1/2 (uses E^n); the line's a is still at time n
        const double a_n = la[ms];
#ifdef __CUDACC__
        k_H<<<grd3, blk>>>(g);
        if (B != "e_only") k_tH<<<grd2, blk>>>(g, c.ks, (real)a_n, dex, dey);
#else
        for (int k = 0; k < Nz; ++k) for (int j = 0; j < Ny; ++j) for (int i = 0; i < Nx; ++i) cell_H(g, i, j, k);
        if (B != "e_only") for (int j = 0; j < Ny; ++j) for (int i = 0; i < Nx; ++i) cell_tfsf_H(g, i, j, c.ks, (real)a_n, ex.data(), ey.data());
#endif
        for (int m = 0; m + 1 < L1; ++m) lb[m] -= c.S * (la[m + 1] - la[m]);
        const double b_h = lb[ms - 1];   // b at ms - 1/2, time n + 1/2
        // E: n -> n + 1 (uses H^{n+1/2})
#ifdef __CUDACC__
        k_E<<<grd3, blk>>>(g);
        k_tE<<<grd2, blk>>>(g, c.ks, (real)b_h, dhx, dhy);
#else
        for (int k = 0; k < Nz; ++k) for (int j = 0; j < Ny; ++j) for (int i = 0; i < Nx; ++i) cell_E(g, i, j, k);
        for (int j = 0; j < Ny; ++j) for (int i = 0; i < Nx; ++i) cell_tfsf_E(g, i, j, c.ks, (real)b_h, hx.data(), hy.data());
#endif
        for (int m = 1; m < L1; ++m) la[m] -= c.S / eps1 * (lb[m] - lb[m - 1]);
        const double t = (n + 1) * c.S;
        la[m0] += std::exp(-((t - tc) / tau) * ((t - tc) / tau)) * std::sin(w0 * t);
        // DFT: E and the line at t = (n+1) S, H at t - S/2
#ifdef __CUDACC__
        {
            const double* row = phases.data() + (size_t)n * phase_stride;
            for (int f = 0; f < nf; ++f) { inc[2 * f] += la[ms] * row[f]; inc[2 * f + 1] -= la[ms] * row[nf + f]; }
            const double* drow = dphases + (size_t)n * phase_stride;
            for (int p = 0; p < np; ++p) k_dft<<<grd2, blk>>>(g, p, c.mon[p], nf, drow, drow + nf, drow + 2 * nf, drow + 3 * nf, dacc);
        }
#else
        for (int f = 0; f < nf; ++f) {
            cw[f] = std::cos(om[f] * t); sw[f] = std::sin(om[f] * t);
            cwh[f] = std::cos(om[f] * (t - 0.5 * c.S)); swh[f] = std::sin(om[f] * (t - 0.5 * c.S));
            inc[2 * f] += la[ms] * cw[f]; inc[2 * f + 1] -= la[ms] * sw[f];
        }
        for (int p = 0; p < np; ++p) for (int j = 0; j < Ny; ++j) for (int i = 0; i < Nx; ++i)
            cell_dft(g, i, j, p, c.mon[p], nf, cw.data(), sw.data(), cwh.data(), swh.data(), acc.data());
#endif
    }
#ifdef __CUDACC__
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(acc.data(), dacc, acc.size() * sizeof(double), cudaMemcpyDeviceToHost));
    if (dphases) CK(cudaFree(const_cast<double*>(dphases)));
#endif
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
    std::printf("[WG] time loop %.1f s (%.1f Mcell-steps/s)\n", secs, (double)N3 * c.steps / secs / 1e6);

    // ---- per plane and frequency: flux and the forward / backward amplitudes of the injected mode ----
    FILE* fo = std::fopen(c.out.c_str(), "w");
    if (!fo) throw std::runtime_error("cannot write " + c.out);
    std::fprintf(fo, "# femtowave waveguide  lambda0_cells=%.10g beta=%.12e K2=%.12e k0t=%.12e n_eff=%.10f cos_half=%.12e wall_fraction=%.3e grid=%dx%dx%d steps=%d S=%.4f ks=%d%s\n",
                 lam, beta, K2, k0t, beta / w0, std::cos(0.5 * beta), md.wall_fraction, Nx, Ny, Nz, c.steps, c.S, c.ks, B.empty() ? "" : (" BUG=" + B).c_str());
    std::fprintf(fo, "# rows: inc rel_freq A_inc_re A_inc_im | plane k rel_freq P a+_re a+_im a-_re a-_im (amplitudes of the unit-power TE0 at plane k)\n");
    for (int f = 0; f < nf; ++f) std::fprintf(fo, "inc %+.3f %.12e %.12e\n", rel[f], inc[2 * f], inc[2 * f + 1]);
    const double ch = std::cos(0.5 * beta);
    for (int p = 0; p < np; ++p)
        for (int f = 0; f < nf; ++f) {
            const double* a = acc.data() + ((size_t)(p * nf + f) * 6) * N2 * 2;
            auto C = [&](int comp, size_t it) { return std::make_pair(a[(comp * N2 + it) * 2], a[(comp * N2 + it) * 2 + 1]); };
            double P = 0, Are = 0, Aim = 0, Bre = 0, Bim = 0;
            for (int i = 0; i < Nx; ++i) for (int j = 0; j < Ny; ++j) {
                const size_t it = (size_t)j * Nx + i, q = (size_t)i * Ny + j;
                const auto Ex = C(0, it), Ey = C(1, it);
                const double hxr = 0.5 * (C(2, it).first + C(4, it).first), hxi = 0.5 * (C(2, it).second + C(4, it).second);
                const double hyr = 0.5 * (C(3, it).first + C(5, it).first), hyi = 0.5 * (C(3, it).second + C(5, it).second);
                P += 0.5 * ((Ex.first * hyr + Ex.second * hyi) - (Ey.first * hxr + Ey.second * hxi));   // 1/2 Re (E x conj Hbar)_z
                Are += 0.5 * (Ex.first * md.hy[q] - Ey.first * md.hx[q]); Aim += 0.5 * (Ex.second * md.hy[q] - Ey.second * md.hx[q]);
                Bre += 0.5 * (md.ex[q] * hyr - md.ey[q] * hxr);          Bim += 0.5 * (md.ex[q] * hyi - md.ey[q] * hxi);
            }
            // forward / backward: A = a+ + a-, Bbar = (a+ - a-) cos(beta / 2) (exact for the mode at omega0)
            const double apr = 0.5 * (Are + Bre / ch), api = 0.5 * (Aim + Bim / ch), amr = 0.5 * (Are - Bre / ch), ami = 0.5 * (Aim - Bim / ch);
            std::fprintf(fo, "plane %d %+.3f %.12e %.12e %.12e %.12e %.12e\n", c.mon[p], rel[f], P, apr, api, amr, ami);
        }
    std::fclose(fo);
    std::printf("[WG] wrote %s\n", c.out.c_str());
    return 0;
}

int scene_main(int argc, char** argv) {
    try { return run(parse(argc, argv)); }
    catch (const std::exception& e) { std::fprintf(stderr, "FATAL: --scene waveguide: %s\n", e.what()); return 2; }
}

}  // namespace fdtd_scene_wg

#ifndef FDTD_SCENE_NO_MAIN
int main(int argc, char** argv) { return fdtd_scene_wg::scene_main(argc, argv); }
#endif
