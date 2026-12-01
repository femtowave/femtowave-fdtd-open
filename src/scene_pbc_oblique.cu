// =====================================================================================================================
// femtowave scene "pbc-oblique": oblique incidence on a structure that is periodic in x and y.
//
// Coordinates (the same convention for every femtowave scene): light propagates along +z; the structure repeats in
// the x-y plane. Bloch-periodic FDTD with a fixed in-plane wavevector k_par = (kx, ky):
//     F(x + Lx, y, z) = F(x, y, z) exp(i kx Lx),   F(x, y + Ly, z) = F(x, y, z) exp(i ky Ly).
// The fields are complex. z is terminated by a CPML (kappa = 1, alpha = 0, cubic grading) backed by PEC.
//
// Source: a soft current sheet on the plane z = src_z,  J(x, y) = pol * exp(i (kx x + ky y)) * g(t), with g a
// Gaussian-modulated sine covering the requested band. Because k_par is fixed, the vacuum angle depends on frequency:
// sin(theta) = |k_par| c / omega. Each output row carries its own angle.
//
// Every run is done twice in one process -- vacuum (normalisation and incident field) and structure -- and
//     R = -S_z[E1 - E0, H1 - H0](reflection plane) / S_z[E0, H0](transmission plane),
//     T =  S_z[E1, H1](transmission plane)          / S_z[E0, H0](transmission plane),
// with plane-integrated flux, so every diffraction order is included.
//
// Units: cell size 1 (dx = dy = dz), c = eps0 = mu0 = 1, dt = S (the Courant number).
// Yee positions of cell (x, y, z):
//     Ex(x+1/2, y, z)      Ey(x, y+1/2, z)      Ez(x, y, z+1/2)
//     Hx(x, y+1/2, z+1/2)  Hy(x+1/2, y, z+1/2)  Hz(x+1/2, y+1/2, z)
// Storage: every component in an Nx * Ny * (Nz + 1) array, index (z * Ny + y) * Nx + x  (x fastest).
// The tangential E components (Ex, Ey) live on integer z; the planes z = 0 and z = Nz are PEC (Ex = Ey = 0 there).
//
// The same source builds for the GPU (nvcc) and for the CPU (g++ -x c++): every update is a __host__ __device__
// per-cell function and only the launch layer differs. The CPU build is how the physics is checked without a GPU
// (the CI does exactly that), and the GPU fp64 build equals the CPU fp64 build to 1e-13 (job 385).
//
// Build alone:          nvcc -O3 -arch=sm_86 -std=c++17 [-DFDTD_USE_FLOAT] scene_pbc_oblique.cu
// Linked into femtowave: -DFDTD_SCENE_NO_MAIN, then  femtowave --scene pbc-oblique <flags>   (docs/pbc_oblique.md)
// =====================================================================================================================
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <stdexcept>
#include <chrono>
#include <limits>
#include <type_traits>
#include "oblique_core.cuh"
#ifdef __CUDACC__
#include <cuda_runtime.h>
#define HD __host__ __device__ __forceinline__
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(3); } } while (0)
#else
#define HD inline
#endif

namespace fdtd_scene_bloch {

#ifdef FDTD_USE_FLOAT
typedef float real;
#else
typedef double real;
#endif

// ---- a minimal complex type that works on host and device ----
struct cr { real re, im; };
HD cr mk(real a, real b) { cr z; z.re = a; z.im = b; return z; }
HD cr operator+(cr a, cr b) { return mk(a.re + b.re, a.im + b.im); }
HD cr operator-(cr a, cr b) { return mk(a.re - b.re, a.im - b.im); }
HD cr operator*(real s, cr a) { return mk(s * a.re, s * a.im); }
HD cr cmul(cr a, cr b) { return mk(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re); }
HD cr cconjmul(cr a, cr b) { return mk(a.re * b.re + a.im * b.im, a.im * b.re - a.re * b.im); }   // a * conj(b)

struct Grid {
    int Nx, Ny, Nz;
    real dt;
    cr phx, phy;                       // Bloch phase across one period: exp(i kx Nx), exp(i ky Ny)
    cr *Ex, *Ey, *Ez, *Hx, *Hy, *Hz;
    cr *pHx, *pHy, *pEx, *pEy;         // CPML auxiliary fields (z derivatives only)
    const real *bE, *cE, *bH, *cH;     // CPML coefficients: E nodes at integer z [Nz+1], H nodes at z+1/2 [Nz]
    const real *cbx, *cby, *cbz;       // dt/eps at every E node (same layout as the fields)
};
HD size_t ID(const Grid& g, int x, int y, int z) { return ((size_t)z * g.Ny + y) * g.Nx + x; }

// neighbours across the periodic faces carry the Bloch phase
HD cr xp(const Grid& g, const cr* F, int x, int y, int z) { return (x + 1 < g.Nx) ? F[ID(g, x + 1, y, z)] : cmul(F[ID(g, 0, y, z)], g.phx); }
HD cr xm(const Grid& g, const cr* F, int x, int y, int z) { return (x > 0) ? F[ID(g, x - 1, y, z)] : cconjmul(F[ID(g, g.Nx - 1, y, z)], g.phx); }
HD cr yp(const Grid& g, const cr* F, int x, int y, int z) { return (y + 1 < g.Ny) ? F[ID(g, x, y + 1, z)] : cmul(F[ID(g, x, 0, z)], g.phy); }
HD cr ym(const Grid& g, const cr* F, int x, int y, int z) { return (y > 0) ? F[ID(g, x, y - 1, z)] : cconjmul(F[ID(g, x, g.Ny - 1, z)], g.phy); }

// ---- H half step: H -= dt * curl E ----
HD void cell_H(const Grid& g, int x, int y, int z) {
    const size_t id = ID(g, x, y, z);
    if (z < g.Nz) {
        {   // Hx(x, y+1/2, z+1/2) = dEz/dy - dEy/dz
            const cr dy = yp(g, g.Ez, x, y, z) - g.Ez[id];
            const cr dz = g.Ey[ID(g, x, y, z + 1)] - g.Ey[id];
            g.pHx[id] = g.bH[z] * g.pHx[id] + g.cH[z] * dz;
            g.Hx[id] = g.Hx[id] - g.dt * (dy - (dz + g.pHx[id]));
        }
        {   // Hy(x+1/2, y, z+1/2) = dEx/dz - dEz/dx
            const cr dz = g.Ex[ID(g, x, y, z + 1)] - g.Ex[id];
            const cr dx = xp(g, g.Ez, x, y, z) - g.Ez[id];
            g.pHy[id] = g.bH[z] * g.pHy[id] + g.cH[z] * dz;
            g.Hy[id] = g.Hy[id] - g.dt * ((dz - dx) + g.pHy[id]);
        }
    }
    {   // Hz(x+1/2, y+1/2, z) = dEy/dx - dEx/dy     (z = 0..Nz; Ex = Ey = 0 on the PEC planes)
        const cr dx = xp(g, g.Ey, x, y, z) - g.Ey[id];
        const cr dy = yp(g, g.Ex, x, y, z) - g.Ex[id];
        g.Hz[id] = g.Hz[id] - g.dt * (dx - dy);
    }
}
// ---- E full step: E += (dt/eps) * curl H ----
HD void cell_E(const Grid& g, int x, int y, int z) {
    const size_t id = ID(g, x, y, z);
    if (z >= 1 && z <= g.Nz - 1) {
        {   // Ex(x+1/2, y, z) = dHz/dy - dHy/dz
            const cr dy = g.Hz[id] - ym(g, g.Hz, x, y, z);
            const cr dz = g.Hy[id] - g.Hy[ID(g, x, y, z - 1)];
            g.pEx[id] = g.bE[z] * g.pEx[id] + g.cE[z] * dz;
            g.Ex[id] = g.Ex[id] + g.cbx[id] * (dy - (dz + g.pEx[id]));
        }
        {   // Ey(x, y+1/2, z) = dHx/dz - dHz/dx
            const cr dz = g.Hx[id] - g.Hx[ID(g, x, y, z - 1)];
            const cr dx = g.Hz[id] - xm(g, g.Hz, x, y, z);
            g.pEy[id] = g.bE[z] * g.pEy[id] + g.cE[z] * dz;
            g.Ey[id] = g.Ey[id] + g.cby[id] * ((dz - dx) + g.pEy[id]);
        }
    }
    if (z < g.Nz) {   // Ez(x, y, z+1/2) = dHy/dx - dHx/dy
        const cr dx = g.Hy[id] - xm(g, g.Hy, x, y, z);
        const cr dy = g.Hx[id] - ym(g, g.Hx, x, y, z);
        g.Ez[id] = g.Ez[id] + g.cbz[id] * (dx - dy);
    }
}
// ---- soft current sheet on the plane z = zs (after the E step, i.e. at t = (n+1) dt) ----
HD void cell_src(const Grid& g, int x, int y, int zs, real amp, const cr* wx, const cr* wy) {
    const size_t id = ID(g, x, y, zs);
    const size_t p = (size_t)y * g.Nx + x;
    g.Ex[id] = g.Ex[id] + amp * wx[p];
    g.Ey[id] = g.Ey[id] + amp * wy[p];
}
// ---- running DFT on the plane z: tangential E at time t; H averaged over z-1/2 and z+1/2, at t - dt/2 ----
struct DC { double re, im; };
// The time phase depends on the frequency and the step only, so it is evaluated once per frequency and step
// (dft_phase) instead of once per lateral sample. The expressions are the ones cell_dft used before, so the
// accumulated values are unchanged; ph holds {wt cos(w t), wt sin(w t), wt cos(w (t - dt/2)), wt sin(w (t - dt/2))}.
HD void dft_phase(const Grid& g, int f, const double* om, double t, double wt, double* ph) {
    const double w = om[f];
    ph[4 * f + 0] = wt * cos(w * t); ph[4 * f + 1] = wt * sin(w * t);
    ph[4 * f + 2] = wt * cos(w * (t - 0.5 * (double)g.dt)); ph[4 * f + 3] = wt * sin(w * (t - 0.5 * (double)g.dt));
}
HD void cell_dft(const Grid& g, int x, int y, int f, int z, int nx_ny, const double* ph,
                 DC* aEx, DC* aEy, DC* aHx, DC* aHy) {
    const size_t id = ID(g, x, y, z), idm = ID(g, x, y, z - 1);
    const size_t o = (size_t)f * nx_ny + (size_t)y * g.Nx + x;
    const double ce = ph[4 * f + 0], se = ph[4 * f + 1], ch = ph[4 * f + 2], sh = ph[4 * f + 3];
    const cr ex = g.Ex[id], ey = g.Ey[id];
    const double hxr = 0.5 * ((double)g.Hx[id].re + (double)g.Hx[idm].re), hxi = 0.5 * ((double)g.Hx[id].im + (double)g.Hx[idm].im);
    const double hyr = 0.5 * ((double)g.Hy[id].re + (double)g.Hy[idm].re), hyi = 0.5 * ((double)g.Hy[id].im + (double)g.Hy[idm].im);
    // accumulate F * exp(+i w t)
    aEx[o].re += ex.re * ce - ex.im * se; aEx[o].im += ex.re * se + ex.im * ce;
    aEy[o].re += ey.re * ce - ey.im * se; aEy[o].im += ey.re * se + ey.im * ce;
    aHx[o].re += hxr * ch - hxi * sh;     aHx[o].im += hxr * sh + hxi * ch;
    aHy[o].re += hyr * ch - hyi * sh;     aHy[o].im += hyr * sh + hyi * ch;
}

// Pair samples use pitched indices and the same monitor arithmetic.
HD void cell_dft(const PairGrid<real>& g, int x, int y, int f, int z, int nx_ny, const double* ph,
                 DC* aEx, DC* aEy, DC* aHx, DC* aHy) {
    const size_t id = ID(g, x, y, z), idm = ID(g, x, y, z - 1);
    const size_t o = (size_t)f * nx_ny + (size_t)y * g.Nx + x;
    const double ce = ph[4 * f + 0], se = ph[4 * f + 1], ch = ph[4 * f + 2], sh = ph[4 * f + 3];
    const auto ex = g.Ex[id], ey = g.Ey[id];
    const double hxr = 0.5 * ((double)g.Hx[id].re + (double)g.Hx[idm].re), hxi = 0.5 * ((double)g.Hx[id].im + (double)g.Hx[idm].im);
    const double hyr = 0.5 * ((double)g.Hy[id].re + (double)g.Hy[idm].re), hyi = 0.5 * ((double)g.Hy[id].im + (double)g.Hy[idm].im);
    // accumulate F * exp(+i w t)
    aEx[o].re += ex.re * ce - ex.im * se; aEx[o].im += ex.re * se + ex.im * ce;
    aEy[o].re += ey.re * ce - ey.im * se; aEy[o].im += ey.re * se + ey.im * ce;
    aHx[o].re += hxr * ch - hxi * sh;     aHx[o].im += hxr * sh + hxi * ch;
    aHy[o].re += hyr * ch - hyi * sh;     aHy[o].im += hyr * sh + hyi * ch;
}

// ---- order-resolved monitor (--monitor orders | order0) ----
// Each tangential plane field F is projected on the diffraction orders q_mn = k_par + (2 pi m / Nx, 2 pi n / Ny):
//     A_mn = sum_{x,y} F(x, y) exp(-i (q_m xc + q_n yc)),   (xc, yc) = the component's Yee position.
// Ex and Hy share (x+1/2, y) and Ey and Hx share (x, y+1/2), so with every bin kept the plane-mean flux is exactly
//     (1/N2) sum_xy 1/2 Re(Ex Hy* - Ey Hx*)  =  (1/N2^2) sum_mn 1/2 Re(Ex_mn Hy_mn* - Ey_mn Hx_mn*)     (discrete Parseval),
// and dropping the bins that are evanescent at the band edge is the only approximation. The projection is separable:
// B_m(y) = sum_x F e^{-i q_m xc}, then A_mn = sum_y B_m(y) e^{-i q_n yc}; the order amplitudes are then time-DFT'd
// with the same phases as the plane DFT. Component c: 0 Ex, 1 Ey, 2 Hx, 3 Hy; H averaged over z as in cell_dft.
struct OrdTab {
    int Mx, My, M, mlo, nlo;
    const DC* tx[2];   // [Mx * Nx]: e^{-i q_m (x + 1/2)} (Ex, Hy) and e^{-i q_m x} (Ey, Hx)
    const DC* ty[2];   // [My * Ny]: e^{-i q_n y} (Ex, Hy) and e^{-i q_n (y + 1/2)} (Ey, Hx)
    const int *om, *on;  // [M]: the retained orders
};
HD int ord_sel(int c) { return (c == 1 || c == 2) ? 1 : 0; }
HD void plane_val(const Grid& g, int c, int x, int y, int z, double& re, double& im) {
    const size_t id = ID(g, x, y, z), idm = ID(g, x, y, z - 1);
    if (c == 0) { re = g.Ex[id].re; im = g.Ex[id].im; }
    else if (c == 1) { re = g.Ey[id].re; im = g.Ey[id].im; }
    else if (c == 2) { re = 0.5 * ((double)g.Hx[id].re + (double)g.Hx[idm].re); im = 0.5 * ((double)g.Hx[id].im + (double)g.Hx[idm].im); }
    else { re = 0.5 * ((double)g.Hy[id].re + (double)g.Hy[idm].re); im = 0.5 * ((double)g.Hy[id].im + (double)g.Hy[idm].im); }
}
HD void ord_proj_x(const Grid& g, const OrdTab& T, int z, int c, int mi, int y, DC* B) {
    const DC* w = T.tx[ord_sel(c)] + (size_t)mi * g.Nx;
    double sr = 0, si = 0;
    for (int x = 0; x < g.Nx; ++x) {
        double fr, fi; plane_val(g, c, x, y, z, fr, fi);
        sr += fr * w[x].re - fi * w[x].im; si += fr * w[x].im + fi * w[x].re;
    }
    DC& o = B[((size_t)c * T.Mx + mi) * g.Ny + y]; o.re = sr; o.im = si;
}
HD void ord_proj_y(const Grid& g, const OrdTab& T, int c, int k, const DC* B, DC* A) {
    const DC* b = B + ((size_t)c * T.Mx + (T.om[k] - T.mlo)) * g.Ny;
    const DC* w = T.ty[ord_sel(c)] + (size_t)(T.on[k] - T.nlo) * g.Ny;
    double sr = 0, si = 0;
    for (int y = 0; y < g.Ny; ++y) { sr += b[y].re * w[y].re - b[y].im * w[y].im; si += b[y].re * w[y].im + b[y].im * w[y].re; }
    DC& o = A[(size_t)c * T.M + k]; o.re = sr; o.im = si;
}
HD void ord_dft(const OrdTab& T, int c, int f, int k, const DC* A, const double* ph, DC* a0, DC* a1, DC* a2, DC* a3) {
    const double cs = ph[4 * f + (c < 2 ? 0 : 2)], sn = ph[4 * f + (c < 2 ? 1 : 3)];
    const DC v = A[(size_t)c * T.M + k];
    DC* a = c == 0 ? a0 : c == 1 ? a1 : c == 2 ? a2 : a3;
    DC& o = a[(size_t)f * T.M + k];
    o.re += v.re * cs - v.im * sn; o.im += v.re * sn + v.im * cs;
}

// ============================== launch layer (the only GPU / CPU difference) ==============================
#ifdef __CUDACC__
__global__ void k_H(Grid g) { int x = blockIdx.x * blockDim.x + threadIdx.x; if (x < g.Nx) cell_H(g, x, blockIdx.y, blockIdx.z); }
__global__ void k_E(Grid g) { int x = blockIdx.x * blockDim.x + threadIdx.x; if (x < g.Nx) cell_E(g, x, blockIdx.y, blockIdx.z); }
__global__ void k_src(Grid g, int zs, real amp, const cr* wx, const cr* wy) {
    int x = blockIdx.x * blockDim.x + threadIdx.x; if (x < g.Nx) cell_src(g, x, blockIdx.y, zs, amp, wx, wy); }
__global__ void k_phase(Grid g, int nf, const double* om, double t, double wt, double* ph) {
    int f = blockIdx.x * blockDim.x + threadIdx.x; if (f < nf) dft_phase(g, f, om, t, wt, ph); }
__global__ void k_dft(Grid g, int z, const double* ph, DC* a0, DC* a1, DC* a2, DC* a3) {
    int x = blockIdx.x * blockDim.x + threadIdx.x; if (x < g.Nx) cell_dft(g, x, blockIdx.y, blockIdx.z, z, g.Nx * g.Ny, ph, a0, a1, a2, a3); }
__global__ void k_pair_dft(PairGrid<real> g, int z, const double* ph, DC* a0, DC* a1, DC* a2, DC* a3) {
    int x = blockIdx.x * blockDim.x + threadIdx.x; if (x < g.Nx) cell_dft(g, x, blockIdx.y, blockIdx.z, z, g.Nx * g.Ny, ph, a0, a1, a2, a3); }
// Narrow lattices share a block across rows. The wide launch retains x-major warps.
__device__ inline void pair_xy(const PairGrid<real>& g, int& x, int& y) {
    const int lane = blockIdx.x * blockDim.x + threadIdx.x;
    if (g.Nx < 32) { x = lane % g.Nx; y = lane / g.Nx; }
    else { x = lane; y = blockIdx.y; }
}
__global__ void k_pair_H(PairGrid<real> g) {
    int x, y; pair_xy(g, x, y);
    if (x < g.Nx && y < g.Ny) pair_H(g, x, y, blockIdx.z);
}
__global__ void k_pair_E(PairGrid<real> g, int zs) {
    int x, y; pair_xy(g, x, y);
    if (x < g.Nx && y < g.Ny) pair_E(g, x, y, blockIdx.z, zs);
}
__global__ void k_pair_src(PairGrid<real> g, int zs, real amp, const Pair<real>* wx, const Pair<real>* wy) {
    int x, y; pair_xy(g, x, y);
    if (x < g.Nx && y < g.Ny) cell_src(g, x, y, zs, amp, wx, wy);
}
__global__ void k_ord_x(Grid g, OrdTab T, int z, DC* B) {
    int y = blockIdx.x * blockDim.x + threadIdx.x; if (y < g.Ny) ord_proj_x(g, T, z, blockIdx.z, blockIdx.y, y, B); }
__global__ void k_ord_y(Grid g, OrdTab T, const DC* B, DC* A) {
    int k = blockIdx.x * blockDim.x + threadIdx.x; if (k < T.M) ord_proj_y(g, T, blockIdx.y, k, B, A); }
__global__ void k_ord_dft(OrdTab T, const DC* A, const double* ph, DC* a0, DC* a1, DC* a2, DC* a3) {
    int k = blockIdx.x * blockDim.x + threadIdx.x; if (k < T.M) ord_dft(T, blockIdx.z, blockIdx.y, k, A, ph, a0, a1, a2, a3); }
template <class T> static T* dalloc(size_t n) { T* p = nullptr; CK(cudaMalloc(&p, n * sizeof(T))); CK(cudaMemset(p, 0, n * sizeof(T))); return p; }
template <class T> static void up(T* d, const std::vector<T>& h) { CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); }
template <class T> static void down(std::vector<T>& h, const T* d) { CK(cudaMemcpy(h.data(), d, h.size() * sizeof(T), cudaMemcpyDeviceToHost)); }
template <class T> static void dfree(T* p) { cudaFree(p); }
static const char* BACKEND = "gpu";
#else
template <class T> static T* dalloc(size_t n) { T* p = new T[n]; std::memset((void*)p, 0, n * sizeof(T)); return p; }
template <class T> static void up(T* d, const std::vector<T>& h) { std::memcpy((void*)d, h.data(), h.size() * sizeof(T)); }
template <class T> static void down(std::vector<T>& h, const T* d) { std::memcpy((void*)h.data(), d, h.size() * sizeof(T)); }
template <class T> static void dfree(T* p) { delete[] p; }
static const char* BACKEND = "cpu";
#endif

// ============================== host driver ==============================
struct Layer { double z0, z1, eps; };
struct Sphere { double cx, cy, cz, r, eps; };
struct Cfg {
    int Nx = 4, Ny = 4, Nz = 400, npml = 30, steps = 8000, nf = 61, zs = -1, zr = -1, zt = -1;
    double taper = 0.0, S = 0.5, lmin = 40, lmax = 100, deg = 0, lref = 60, phi = 0, taufac = 6.75, dxnm = 1.0, smax = 3.2;
    std::string pol = "s", out = "bloch_rt.dat";
    std::string monitor = "plane";   // plane (full-plane DFT, the reference) | orders | order0 (see OrdTab)
    double omargin = 0.0;            // orders: keep bins with Yee transverse symbol <= (1 + margin) x band-edge symbol
    bool oall = false;               // orders: keep every bin (test of the exact identity; same flux as plane)
    std::vector<Layer> layers; std::vector<Sphere> spheres;
};
static bool use_pair_core() {
    const char* core = std::getenv("FDTD_OBLIQUE_CORE");
    if (!core || std::strcmp(core, "legacy") == 0) return false;
    if (std::strcmp(core, "new") == 0) return true;
    throw std::runtime_error("FDTD_OBLIQUE_CORE must be legacy or new");
}

static Cfg parse(int argc, char** argv, bool use_pair) {
    Cfg c;
    for (int a = 1; a < argc; ++a) {
        std::string k = argv[a];
        auto need = [&](int n) { if (a + n >= argc) throw std::runtime_error("missing value for " + k); };
        auto d = [&]() { need(1); return std::atof(argv[++a]); };
        auto i = [&]() { need(1); return std::atoi(argv[++a]); };
        if (k == "--nx") c.Nx = i(); else if (k == "--ny") c.Ny = i(); else if (k == "--nz") c.Nz = i();
        else if (k == "--pml") c.npml = i(); else if (k == "--steps") c.steps = i(); else if (k == "--nf") c.nf = i();
        else if (k == "--src-z") c.zs = i(); else if (k == "--ref-z") c.zr = i(); else if (k == "--trn-z") c.zt = i();
        else if (k == "--courant") c.S = d(); else if (k == "--lmin") c.lmin = d(); else if (k == "--lmax") c.lmax = d();
        else if (k == "--deg") c.deg = d(); else if (k == "--lref") c.lref = d(); else if (k == "--phi") c.phi = d();
        else if (k == "--tau-factor") c.taufac = d(); else if (k == "--dx-nm") c.dxnm = d(); else if (k == "--pml-smax") c.smax = d();
        else if (k == "--taper") c.taper = d();
        else if (k == "--pol") { need(1); c.pol = argv[++a]; }
        else if (k == "--monitor" && use_pair) {
            need(1);
            const std::string monitor = argv[++a];
            if (monitor != "plane")
                throw std::runtime_error("FDTD_OBLIQUE_CORE=new supports only --monitor plane; requested " + monitor);
        }
        else if (k == "--out") { need(1); c.out = argv[++a]; }
        else if (k == "--monitor") { need(1); c.monitor = argv[++a]; }
        else if (k == "--order-margin") c.omargin = d();
        else if (k == "--orders-all") c.oall = true;
        else if (k == "--layer") { need(3); Layer L; L.z0 = std::atof(argv[a + 1]); L.z1 = std::atof(argv[a + 2]); L.eps = std::atof(argv[a + 3]); a += 3; c.layers.push_back(L); }
        else if (k == "--sphere") { need(5); Sphere s; s.cx = std::atof(argv[a + 1]); s.cy = std::atof(argv[a + 2]); s.cz = std::atof(argv[a + 3]);
                                    s.r = std::atof(argv[a + 4]); s.eps = std::atof(argv[a + 5]); a += 5; c.spheres.push_back(s); }
        else throw std::runtime_error("unknown option " + k + " (see docs/pbc_oblique.md)");
    }
    if (c.zs < 0) c.zs = c.npml + 10;
    if (c.zr < 0) c.zr = c.npml + 20;
    if (c.zt < 0) c.zt = c.Nz - c.npml - 10;
    if (c.pol != "s" && c.pol != "p") throw std::runtime_error("--pol must be s or p");
    if (c.monitor != "plane" && c.monitor != "orders" && c.monitor != "order0") throw std::runtime_error("--monitor must be plane, orders or order0");
    if ((c.omargin != 0.0 || c.oall) && c.monitor != "orders") throw std::runtime_error("--order-margin and --orders-all need --monitor orders");
    if (!(c.omargin >= 0.0)) throw std::runtime_error("--order-margin must be >= 0");
    if (!(c.zs > c.npml && c.zr > c.zs && c.zt > c.zr && c.zt < c.Nz - c.npml)) throw std::runtime_error("need pml < src-z < ref-z < trn-z < nz - pml");
    if (c.S <= 0 || c.S >= 1.0 / std::sqrt(3.0)) throw std::runtime_error("--courant must be in (0, 1/sqrt(3))");   // legacy check as on main; the pair core also refuses NaN below
    if (use_pair) {
        const double field_dt = static_cast<real>(c.S);
        if (!(field_dt > 0 && field_dt < 1.0 / std::sqrt(3.0)))
            throw std::runtime_error("--courant is outside the stable range at field precision");
        if (!(c.dxnm > 0 && std::isfinite(c.dxnm)))
            throw std::runtime_error("--dx-nm must be finite and positive");
        if (c.Nx <= 0 || c.Ny <= 0 || c.Nz <= 0 || c.nf <= 0 || c.steps <= 0)
            throw std::runtime_error("new oblique core needs positive grid sizes, frequencies and steps");
        if (c.Nx > std::numeric_limits<int>::max() - 127 || c.Ny > 65535 ||
            c.Nz >= 65535 || c.nf > 65535 ||
            static_cast<size_t>(c.Nx) * c.Ny > std::numeric_limits<int>::max() - 127)
            throw std::runtime_error("new oblique core grid or frequency count exceeds launch limits");
        if (c.monitor != "plane")
            throw std::runtime_error("--monitor " + c.monitor + " is not available with FDTD_OBLIQUE_CORE=new yet (plane only)");
    }
    return c;
}
// relative permittivity at a point; layers are planes of constant z, spheres repeat in x and y (minimum image)
static double eps_at(const Cfg& c, double x, double y, double z, bool structure) {
    double e = 1.0;
    if (!structure) return e;
    for (const auto& L : c.layers) if (z >= L.z0 && z < L.z1) e = L.eps;
    for (const auto& s : c.spheres) {
        double dx = x - s.cx, dy = y - s.cy;
        dx -= c.Nx * std::floor(dx / c.Nx + 0.5); dy -= c.Ny * std::floor(dy / c.Ny + 0.5);
        const double dz = z - s.cz;
        if (dx * dx + dy * dy + dz * dz < s.r * s.r) e = s.eps;
    }
    return e;
}
struct Result { std::vector<DC> a[2][4]; };   // plane (0 = reflection, 1 = transmission) x {Ex, Ey, Hx, Hy}, each [nf][Nx*Ny] (plane) or [nf][M] (orders)
// the retained diffraction orders of --monitor orders / order0 (host side)
struct OrdSet { std::vector<int> m, n; int mlo = 0, mhi = -1, nlo = 0, nhi = -1; size_t size() const { return m.size(); } };
static OrdSet order_set(const Cfg& c, double kx, double ky) {
    OrdSet o;
    const double wmax = 2 * M_PI / c.lmin;
    // Yee vacuum dispersion (dx = 1, dt = S): an order propagates along z at w iff Kx^2 + Ky^2 <= (2 sin(w S / 2) / S)^2,
    // with K = 2 sin(q / 2); the band edge w_max bounds every lower frequency of the run.
    const double Kb = 2 * std::sin(0.5 * wmax * c.S) / c.S * (1 + c.omargin);
    for (int m = -(c.Nx / 2); m < c.Nx - c.Nx / 2; ++m) for (int n = -(c.Ny / 2); n < c.Ny - c.Ny / 2; ++n) {
        const double qx = kx + 2 * M_PI * m / c.Nx, qy = ky + 2 * M_PI * n / c.Ny;
        const double sx = 2 * std::sin(0.5 * qx), sy = 2 * std::sin(0.5 * qy);
        const bool keep = (m == 0 && n == 0) || (c.monitor == "orders" && (c.oall || std::sqrt(sx * sx + sy * sy) <= Kb));
        if (!keep) continue;
        if (o.m.empty()) { o.mlo = o.mhi = m; o.nlo = o.nhi = n; }
        o.mlo = std::min(o.mlo, m); o.mhi = std::max(o.mhi, m); o.nlo = std::min(o.nlo, n); o.nhi = std::max(o.nhi, n);
        o.m.push_back(m); o.n.push_back(n);
    }
    return o;
}

static size_t checked_count(size_t n, size_t count, size_t element_bytes) {
    if (n > std::numeric_limits<size_t>::max() / count / element_bytes)
        throw std::runtime_error("new oblique core allocation size overflow");
    return n * count;
}

template <class G>
static Result run(const Cfg& c, bool structure, double kx, double ky, const std::vector<double>& om, const OrdSet& os, double& secs) {
    const int Nx = c.Nx, Ny = c.Ny, Nz = c.Nz;
    constexpr bool pair_core = std::is_same_v<G, PairGrid<real>>;
    G g{};
    g.Nx = Nx; g.Ny = Ny; g.Nz = Nz; g.dt = (real)c.S;
    using Value = std::remove_pointer_t<decltype(g.Ex)>;
    const size_t N2 = (size_t)Nx * Ny;
    size_t N3 = N2 * (Nz + 1);
    if constexpr (pair_core) {
        g.pitch = (static_cast<size_t>(Nx) + 31) / 32 * 32;
        g.plane = checked_count(g.pitch, Ny, sizeof(Value));
        N3 = checked_count(g.plane, Nz + 1, sizeof(Value));
        checked_count(N2, c.nf, sizeof(DC));
        // Both passes start from zero, so zero-filled E ghosts seed the first H half step.
        g.highEx = dalloc<Value>(2 * (size_t)(Nz + 1) * Ny);
        g.highEy = dalloc<Value>(2 * (size_t)(Nz + 1) * Nx);
        g.lowHx = dalloc<Value>(2 * (size_t)(Nz + 1) * Ny);
        g.lowHy = dalloc<Value>(2 * (size_t)(Nz + 1) * Nx);
    }
    // test only: FDTD_BLOCH_BUG_PHASE=f puts f*kx into the x wrap while the source keeps kx (a reverse test: must fail)
    const double fbug = std::getenv("FDTD_BLOCH_BUG_PHASE") ? std::atof(std::getenv("FDTD_BLOCH_BUG_PHASE")) : 1.0;
    g.phx = {(real)std::cos(fbug * kx * Nx), (real)std::sin(fbug * kx * Nx)};
    g.phy = {(real)std::cos(ky * Ny), (real)std::sin(ky * Ny)};
    if constexpr (pair_core) {
        const char* reverse = std::getenv("FDTD_OBLIQUE_BUG_SEAM_SIGN");
        if (reverse && std::strcmp(reverse, "1") == 0) {
            g.phx.im = -g.phx.im;
            g.phy.im = -g.phy.im;
        }
    }
    g.Ex = dalloc<Value>(N3); g.Ey = dalloc<Value>(N3); g.Ez = dalloc<Value>(N3);
    g.Hx = dalloc<Value>(N3); g.Hy = dalloc<Value>(N3); g.Hz = dalloc<Value>(N3);
    g.pHx = dalloc<Value>(N3); g.pHy = dalloc<Value>(N3); g.pEx = dalloc<Value>(N3); g.pEy = dalloc<Value>(N3);
    // CPML: cubic grading, interfaces at npml - 1 and Nz - npml + 1
    std::vector<real> hbE(Nz + 1), hcE(Nz + 1), hbH(Nz), hcH(Nz);
    const double zlo = c.npml - 1.0, zhi = Nz - c.npml + 1.0;
    auto sig = [&](double z) { double a = std::max(0.0, (zlo - z) / c.npml), b = std::max(0.0, (z - zhi) / c.npml); return c.smax * (a * a * a + b * b * b); };
    for (int z = 0; z <= Nz; ++z) { double b = std::exp(-sig(z) * c.S); hbE[z] = (real)b; hcE[z] = (real)(b - 1); }
    for (int z = 0; z < Nz; ++z) { double b = std::exp(-sig(z + 0.5) * c.S); hbH[z] = (real)b; hcH[z] = (real)(b - 1); }
    real *dbE = dalloc<real>(Nz + 1), *dcE = dalloc<real>(Nz + 1), *dbH = dalloc<real>(Nz), *dcH = dalloc<real>(Nz);
    up(dbE, hbE); up(dcE, hcE); up(dbH, hbH); up(dcH, hcH);
    g.bE = dbE; g.cE = dcE; g.bH = dbH; g.cH = dcH;
    // materials: dt/eps at every E node
    std::vector<real> hx(N3), hy(N3), hz(N3);
    for (int z = 0; z <= Nz; ++z) for (int y = 0; y < Ny; ++y) for (int x = 0; x < Nx; ++x) {
        const size_t id = ID(g, x, y, z);
        hx[id] = (real)(c.S / eps_at(c, x + 0.5, y, z, structure));
        hy[id] = (real)(c.S / eps_at(c, x, y + 0.5, z, structure));
        hz[id] = (real)(c.S / eps_at(c, x, y, z + 0.5, structure));
    }
    real *dcx = dalloc<real>(N3), *dcy = dalloc<real>(N3), *dcz = dalloc<real>(N3);
    up(dcx, hx); up(dcy, hy); up(dcz, hz); g.cbx = dcx; g.cby = dcy; g.cbz = dcz;
    // source sheet: s = z_hat x k_par_hat (E perpendicular to the plane of incidence), p = k_par_hat
    const double ph = c.phi * M_PI / 180.0;
    double Jx, Jy;
    if (c.pol == "s") { Jx = -std::sin(ph); Jy = std::cos(ph); } else { Jx = std::cos(ph); Jy = std::sin(ph); }
    std::vector<Value> hwx(N2), hwy(N2);
    for (int y = 0; y < Ny; ++y) for (int x = 0; x < Nx; ++x) {
        const double ax = kx * (x + 0.5) + ky * y, ay = kx * x + ky * (y + 0.5);
        hwx[(size_t)y * Nx + x] = {(real)(Jx * std::cos(ax)), (real)(Jx * std::sin(ax))};
        hwy[(size_t)y * Nx + x] = {(real)(Jy * std::cos(ay)), (real)(Jy * std::sin(ay))};
    }
    Value *dwx = dalloc<Value>(N2), *dwy = dalloc<Value>(N2); up(dwx, hwx); up(dwy, hwy);
    const int nf = (int)om.size();
    double* dom = dalloc<double>(nf); up(dom, om);
    double* dph = dalloc<double>((size_t)4 * nf);   // per-step DFT phases, see dft_phase
    const bool orders = c.monitor != "plane";
    const size_t nacc = orders ? os.size() : N2;   // accumulator entries per frequency
    DC* acc[2][4];
    for (int p = 0; p < 2; ++p) for (int q = 0; q < 4; ++q) acc[p][q] = dalloc<DC>((size_t)nf * nacc);
    // order-resolved monitor: phase tables, the retained order list and the per-step scratch (B, A)
    OrdTab T{}; DC *dtx[2] = {nullptr, nullptr}, *dty[2] = {nullptr, nullptr}, *dB = nullptr, *dA = nullptr; int *dom_ = nullptr, *don_ = nullptr;
    if (orders) {
        T.Mx = os.mhi - os.mlo + 1; T.My = os.nhi - os.nlo + 1; T.M = (int)os.size(); T.mlo = os.mlo; T.nlo = os.nlo;
        // test only: FDTD_BLOCH_BUG_ORDERS=1 removes the Bloch phase with -kx (a reverse test: the order sums must fail)
        const double kxt = std::getenv("FDTD_BLOCH_BUG_ORDERS") ? -kx : kx;
        for (int s2 = 0; s2 < 2; ++s2) {
            std::vector<DC> hx2((size_t)T.Mx * Nx), hy2((size_t)T.My * Ny);
            const double ox = s2 == 0 ? 0.5 : 0.0, oy = s2 == 0 ? 0.0 : 0.5;
            for (int mi = 0; mi < T.Mx; ++mi) for (int x = 0; x < Nx; ++x) {
                const double a = (kxt + 2 * M_PI * (os.mlo + mi) / Nx) * (x + ox); hx2[(size_t)mi * Nx + x] = DC{std::cos(a), -std::sin(a)}; }
            for (int ni = 0; ni < T.My; ++ni) for (int y = 0; y < Ny; ++y) {
                const double a = (ky + 2 * M_PI * (os.nlo + ni) / Ny) * (y + oy); hy2[(size_t)ni * Ny + y] = DC{std::cos(a), -std::sin(a)}; }
            dtx[s2] = dalloc<DC>(hx2.size()); up(dtx[s2], hx2); dty[s2] = dalloc<DC>(hy2.size()); up(dty[s2], hy2);
            T.tx[s2] = dtx[s2]; T.ty[s2] = dty[s2];
        }
        dom_ = dalloc<int>(os.size()); up(dom_, os.m); don_ = dalloc<int>(os.size()); up(don_, os.n); T.om = dom_; T.on = don_;
        dB = dalloc<DC>((size_t)4 * T.Mx * Ny); dA = dalloc<DC>((size_t)4 * T.M);
    }
    const double wmin = 2 * M_PI / c.lmax, wmax = 2 * M_PI / c.lmin, w0 = 0.5 * (wmin + wmax);
    const double tau = c.taufac / (wmax - wmin), t0 = 5 * tau;
    const int zp[2] = {c.zr, c.zt};
    Grid phase_grid{};
    if constexpr (pair_core) phase_grid.dt = g.dt;
    auto T0 = std::chrono::steady_clock::now();
#ifdef __CUDACC__
    const dim3 b(128), g3((Nx + 127) / 128, Ny, Nz + 1), g2((Nx + 127) / 128, Ny), gd((Nx + 127) / 128, Ny, nf);
    const dim3 pg2 = pair_core && Nx < 32 ? dim3((N2 + 127) / 128) : g2;
    const dim3 pg3(pg2.x, pg2.y, Nz + 1);
#endif
    for (int n = 0; n < c.steps; ++n) {
        const double t = (n + 1) * c.S;
        const real amp = (real)(c.S * std::exp(-std::pow((t - t0) / tau, 2)) * std::sin(w0 * (t - t0)));
        // DFT window: 1, then a raised cosine over the last 'taper' fraction of the run (0 = rectangular)
        double wt = 1.0;
        if (c.taper > 0) { const double u = (double)(n + 1) / c.steps, u0 = 1.0 - c.taper; if (u > u0) wt = 0.5 * (1 + std::cos(M_PI * (u - u0) / c.taper)); }
#ifdef __CUDACC__
        if constexpr (pair_core) {
            k_pair_H<<<pg3, b>>>(g);
            k_pair_E<<<pg3, b>>>(g, c.zs);
            k_pair_src<<<pg2, b>>>(g, c.zs, amp, dwx, dwy);
            k_phase<<<(nf + 127) / 128, b>>>(phase_grid, nf, dom, t, wt, dph);
            for (int p = 0; p < 2; ++p)
                k_pair_dft<<<gd, b>>>(g, zp[p], dph, acc[p][0], acc[p][1], acc[p][2], acc[p][3]);
        } else {
        k_H<<<g3, b>>>(g); k_E<<<g3, b>>>(g); k_src<<<g2, b>>>(g, c.zs, amp, dwx, dwy);
        k_phase<<<(nf + 127) / 128, b>>>(g, nf, dom, t, wt, dph);
        if (!orders) for (int p = 0; p < 2; ++p) k_dft<<<gd, b>>>(g, zp[p], dph, acc[p][0], acc[p][1], acc[p][2], acc[p][3]);
        else for (int p = 0; p < 2; ++p) {
            k_ord_x<<<dim3((Ny + 127) / 128, T.Mx, 4), b>>>(g, T, zp[p], dB);
            k_ord_y<<<dim3((T.M + 127) / 128, 4), b>>>(g, T, dB, dA);
            k_ord_dft<<<dim3((T.M + 127) / 128, nf, 4), b>>>(T, dA, dph, acc[p][0], acc[p][1], acc[p][2], acc[p][3]);
            }
        }
#else
        for (int z = 0; z <= Nz; ++z) for (int y = 0; y < Ny; ++y) for (int x = 0; x < Nx; ++x) {
            if constexpr (pair_core) pair_H(g, x, y, z);
            else cell_H(g, x, y, z);
        }
        for (int z = 0; z <= Nz; ++z) for (int y = 0; y < Ny; ++y) for (int x = 0; x < Nx; ++x) {
            if constexpr (pair_core) pair_E(g, x, y, z, c.zs);
            else cell_E(g, x, y, z);
        }
        for (int y = 0; y < Ny; ++y) for (int x = 0; x < Nx; ++x) cell_src(g, x, y, c.zs, amp, dwx, dwy);
        for (int f = 0; f < nf; ++f) {
            if constexpr (pair_core) dft_phase(phase_grid, f, dom, t, wt, dph);
            else dft_phase(g, f, dom, t, wt, dph);
        }
        if (!orders) for (int p = 0; p < 2; ++p) for (int f = 0; f < nf; ++f) for (int y = 0; y < Ny; ++y) for (int x = 0; x < Nx; ++x)
            cell_dft(g, x, y, f, zp[p], Nx * Ny, dph, acc[p][0], acc[p][1], acc[p][2], acc[p][3]);
        else if constexpr (!pair_core) for (int p = 0; p < 2; ++p) {
            for (int q = 0; q < 4; ++q) for (int mi = 0; mi < T.Mx; ++mi) for (int y = 0; y < Ny; ++y) ord_proj_x(g, T, zp[p], q, mi, y, dB);
            for (int q = 0; q < 4; ++q) for (int k = 0; k < T.M; ++k) ord_proj_y(g, T, q, k, dB, dA);
            for (int q = 0; q < 4; ++q) for (int f = 0; f < nf; ++f) for (int k = 0; k < T.M; ++k) ord_dft(T, q, f, k, dA, dph, acc[p][0], acc[p][1], acc[p][2], acc[p][3]);
        }
#endif
    }
#ifdef __CUDACC__
    CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
#endif
    secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - T0).count();
    Result R;
    for (int p = 0; p < 2; ++p) for (int q = 0; q < 4; ++q) { R.a[p][q].resize((size_t)nf * nacc); down(R.a[p][q], acc[p][q]); dfree(acc[p][q]); }
    Value* fr[] = {g.Ex, g.Ey, g.Ez, g.Hx, g.Hy, g.Hz, g.pHx, g.pHy, g.pEx, g.pEy, dwx, dwy};
    for (Value* p : fr) dfree(p);
    if constexpr (pair_core) {
        dfree(g.highEx); dfree(g.highEy); dfree(g.lowHx); dfree(g.lowHy);
    }
    real* rr[] = {dbE, dcE, dbH, dcH, dcx, dcy, dcz}; for (real* p : rr) dfree(p);
    dfree(dom); dfree(dph);
    if (orders) { for (int s2 = 0; s2 < 2; ++s2) { dfree(dtx[s2]); dfree(dty[s2]); } dfree(dom_); dfree(don_); dfree(dB); dfree(dA); }
    return R;
}
// plane-averaged S_z = 1/2 Re(Ex Hy* - Ey Hx*); with B given, the field set B is subtracted first
static double flux(const Result& A, const Result* B, int plane, int f, size_t N2) {
    double s = 0;
    for (size_t p = 0; p < N2; ++p) {
        const size_t o = (size_t)f * N2 + p;
        DC ex = A.a[plane][0][o], ey = A.a[plane][1][o], hx = A.a[plane][2][o], hy = A.a[plane][3][o];
        if (B) { ex.re -= B->a[plane][0][o].re; ex.im -= B->a[plane][0][o].im; ey.re -= B->a[plane][1][o].re; ey.im -= B->a[plane][1][o].im;
                 hx.re -= B->a[plane][2][o].re; hx.im -= B->a[plane][2][o].im; hy.re -= B->a[plane][3][o].re; hy.im -= B->a[plane][3][o].im; }
        s += 0.5 * ((ex.re * hy.re + ex.im * hy.im) - (ey.re * hx.re + ey.im * hx.im));
    }
    return s / (double)N2;
}
// the same flux from order amplitudes: (1/N2^2) sum over the retained orders (k0..k1-1 of M); exact with every bin kept
static double flux_ord(const Result& A, const Result* B, int plane, int f, size_t M, size_t k0, size_t k1, size_t N2) {
    double s = 0;
    for (size_t k = k0; k < k1; ++k) {
        const size_t o = (size_t)f * M + k;
        DC ex = A.a[plane][0][o], ey = A.a[plane][1][o], hx = A.a[plane][2][o], hy = A.a[plane][3][o];
        if (B) { ex.re -= B->a[plane][0][o].re; ex.im -= B->a[plane][0][o].im; ey.re -= B->a[plane][1][o].re; ey.im -= B->a[plane][1][o].im;
                 hx.re -= B->a[plane][2][o].re; hx.im -= B->a[plane][2][o].im; hy.re -= B->a[plane][3][o].re; hy.im -= B->a[plane][3][o].im; }
        s += 0.5 * ((ex.re * hy.re + ex.im * hy.im) - (ey.re * hx.re + ey.im * hx.im));
    }
    return s / ((double)N2 * (double)N2);
}
// per-order output next to the main file: name.dat -> name_orders.dat
static std::string orders_path(const std::string& out) {
    const size_t dot = out.rfind('.'), slash = out.find_last_of("/\\");
    if (dot == std::string::npos || (slash != std::string::npos && dot < slash)) return out + "_orders.dat";
    return out.substr(0, dot) + "_orders" + out.substr(dot);
}
int scene_main(int argc, char** argv) {
    try {
        const bool pair_core = use_pair_core();
        const Cfg c = parse(argc, argv, pair_core);
        const double kp = std::sin(c.deg * M_PI / 180.0) * 2 * M_PI / c.lref;
        const double kx = kp * std::cos(c.phi * M_PI / 180.0), ky = kp * std::sin(c.phi * M_PI / 180.0);
        std::vector<double> om(c.nf);
        for (int f = 0; f < c.nf; ++f) om[f] = 2 * M_PI / c.lmax + (2 * M_PI / c.lmin - 2 * M_PI / c.lmax) * f / (c.nf > 1 ? c.nf - 1 : 1);
        std::printf("[BLOCH] backend=%s precision=%s  grid %d x %d x %d (z = propagation)  pml %d  S=%.3f  steps %d\n", BACKEND,
                    sizeof(real) == 4 ? "fp32" : "fp64", c.Nx, c.Ny, c.Nz, c.npml, c.S, c.steps);
        std::printf("[BLOCH] k_par=(%.8f, %.8f) per cell (%.4f deg at lambda=%.2f cells, azimuth %.2f deg from x), pol %s%s\n", kx, ky, c.deg, c.lref, c.phi,
                    c.pol.c_str(), std::getenv("FDTD_BLOCH_BUG_PHASE") ? "   *** TEST ONLY: x wrap phase scaled ***" : "");
        std::printf("[BLOCH] planes: source z=%d  reflection z=%d  transmission z=%d; %zu layers, %zu spheres\n", c.zs, c.zr, c.zt, c.layers.size(), c.spheres.size());
        const OrdSet os = order_set(c, kx, ky);
        if (c.monitor != "plane")
            std::printf("[BLOCH] monitor %s: %zu retained orders (m %d..%d, n %d..%d)%s; accumulators %.3g MB per pass\n", c.monitor.c_str(), os.size(),
                        os.mlo, os.mhi, os.nlo, os.nhi, c.oall ? ", every bin (--orders-all)" : "", 2.0 * 4 * c.nf * os.size() * sizeof(DC) / 1e6);
        if (std::getenv("FDTD_BLOCH_BUG_ORDERS")) std::printf("[BLOCH] *** TEST ONLY: order projection uses -kx ***\n");
        double s0 = 0, s1 = 0;
        const auto simulate = pair_core ? run<PairGrid<real>> : run<Grid>;
        const Result V = simulate(c, false, kx, ky, om, os, s0);
        const Result W = simulate(c, true, kx, ky, om, os, s1);
        const size_t N2 = (size_t)c.Nx * c.Ny;
        const double cells = (double)c.Nx * c.Ny * (c.Nz + 1) * c.steps;
        std::printf("[BLOCH] wall: vacuum %.3f s, structure %.3f s  (%.1f Mcell-steps/s)\n", s0, s1, cells / s1 / 1e6);
        FILE* fo = std::fopen(c.out.c_str(), "w");
        if (!fo) throw std::runtime_error("cannot write " + c.out);
        // Line 1 is parsed by tools/o4gate.py (kx=, ky=, pol=, S=) and must keep its form. The metadata lines after it
        // are comments for every reader (np.loadtxt skips them); nothing parses them.
        std::fprintf(fo, "# femtowave pbc-oblique  kx=%.10f ky=%.10f  pol=%s  S=%.4f  grid %dx%dx%d  steps %d  dx_nm=%.6g\n", kx, ky, c.pol.c_str(), c.S, c.Nx, c.Ny, c.Nz, c.steps, c.dxnm);
        std::fprintf(fo, "# k_par=%.10f per cell (fixed; set by deg=%g at lref=%g cells; phi=%g deg from +x towards +y, solver frame)\n", kp, c.deg, c.lref, c.phi);
        std::fprintf(fo, "# per-row angle: sin(theta_vac) = k_par / omega (cell units, c = 1); theta_vac_deg = -1 where k_par > omega (evanescent in vacuum)\n");
        std::fprintf(fo, "# pol=%s: %s\n", c.pol.c_str(), c.pol == "s" ? "E perpendicular to the plane of incidence (source J along z x k_par_hat)"
                                                                          : "E in the plane of incidence (source J along k_par_hat)");
        if (pair_core) {   // the legacy route writes no new header line, whatever --courant is
            const double field_dt = static_cast<real>(c.S);
            std::fprintf(fo, "# dt_code=%.17g dt_field_code=%.17g dt_SI_s=%.17g dt_field_SI_s=%.17g taper=%.17g\n",
                         c.S, field_dt, c.S * (c.dxnm * 1e-9 / 299792458.0),
                         field_dt * (c.dxnm * 1e-9 / 299792458.0), c.taper);
        }
        const bool ord = c.monitor != "plane";
        const size_t M = os.size();
        if (ord) std::fprintf(fo, "# monitor=%s: R and T are sums over %zu retained diffraction orders%s (per-order values in %s)\n", c.monitor.c_str(), M,
                              c.monitor == "order0" ? " (the specular order only)" : "", orders_path(c.out).c_str());
        std::fprintf(fo, "# omega  lambda_cells  lambda_nm  theta_vac_deg(-1=evanescent)  R  T  R+T  S_inc\n");
        for (int f = 0; f < c.nf; ++f) {
            const double Si = ord ? flux_ord(V, nullptr, 1, f, M, 0, M, N2) : flux(V, nullptr, 1, f, N2);
            const double Rr = ord ? -flux_ord(W, &V, 0, f, M, 0, M, N2) / Si : -flux(W, &V, 0, f, N2) / Si;
            const double Tt = ord ? flux_ord(W, nullptr, 1, f, M, 0, M, N2) / Si : flux(W, nullptr, 1, f, N2) / Si;
            const double sn = kp / om[f];
            std::fprintf(fo, "%.12e %.10f %.10f %.6f %.12e %.12e %.12e %.6e\n", om[f], 2 * M_PI / om[f], 2 * M_PI / om[f] * c.dxnm,
                         sn <= 1 ? std::asin(sn) * 180 / M_PI : -1.0, Rr, Tt, Rr + Tt, Si);
        }
        std::fclose(fo);
        std::printf("[BLOCH] wrote %s\n", c.out.c_str());
        if (ord) {
            const std::string po = orders_path(c.out);
            FILE* fp = std::fopen(po.c_str(), "w");
            if (!fp) throw std::runtime_error("cannot write " + po);
            std::fprintf(fp, "# femtowave pbc-oblique orders  kx=%.10f ky=%.10f  pol=%s  monitor=%s  %zu orders  grid %dx%dx%d  steps %d\n", kx, ky, c.pol.c_str(),
                         c.monitor.c_str(), M, c.Nx, c.Ny, c.Nz, c.steps);
            std::fprintf(fp, "# order (m, n): q = k_par + (2 pi m / Nx, 2 pi n / Ny); theta_vac from sin(theta) = |q| / omega as in the main file, -1 where |q| > omega\n");
            std::fprintf(fp, "# R_mn = -S_z(order, reflection plane, structure - vacuum) / S_inc, T_mn = S_z(order, transmission plane) / S_inc; S_inc as in the main file\n");
            std::fprintf(fp, "# omega  m  n  theta_vac_deg  R_mn  T_mn\n");
            for (int f = 0; f < c.nf; ++f) {
                const double Si = flux_ord(V, nullptr, 1, f, M, 0, M, N2);
                for (size_t k = 0; k < M; ++k) {
                    const double qx = kx + 2 * M_PI * os.m[k] / c.Nx, qy = ky + 2 * M_PI * os.n[k] / c.Ny, sn = std::sqrt(qx * qx + qy * qy) / om[f];
                    std::fprintf(fp, "%.12e %d %d %.6f %.12e %.12e\n", om[f], os.m[k], os.n[k], sn <= 1 ? std::asin(sn) * 180 / M_PI : -1.0,
                                 -flux_ord(W, &V, 0, f, M, k, k + 1, N2) / Si, flux_ord(W, nullptr, 1, f, M, k, k + 1, N2) / Si);
                }
            }
            std::fclose(fp);
            std::printf("[BLOCH] wrote %s\n", po.c_str());
        }
    } catch (const std::exception& e) { std::fprintf(stderr, "FATAL: %s\n", e.what()); return 1; }
    return 0;
}

}  // namespace fdtd_scene_bloch

#ifndef FDTD_SCENE_NO_MAIN
int main(int argc, char** argv) { return fdtd_scene_bloch::scene_main(argc, argv); }
#endif
