#include "manual_contract_trace.hpp"
/*
------------------------------------------------------------------------------
Periodic unit-cell scene (--scene pbc)
------------------------------------------------------------------------------
Frame. Everything in this file is written in the CORE frame, the textbook one:
the plane wave travels along +z, the incident E is along +x and the incident
H along +y (E x H = +z). Index i <-> x, j <-> y, k <-> z. H is the true
magnetic field. The driver (src/fdtd.cu with src/frame.hpp) maps other
orientations onto this frame and the outputs back; the default orientation
(+z, E along x) needs no mapping. Every axis, component and index named in
this file refers to the core frame.

Storage. idx3(i, j, k) = (i*(Nz+2) + k)*(Ny+2) + j: y (j) is the fastest
index, then z (k), and x (i) is the slowest.

Domain
  - periodic in x and y (ghost layers i = 0, Nx+1 and j = 0, Ny+1),
    CPML at both z ends (nzPML_1 cells at low k, nzPML_2 at high k)
  - one TF/SF plane at k = inj_lo fed by an auxiliary 1D incident line
    (Exinc/Hyinc); below it (k < inj_lo) is scattered field only
  - reflection/transmission from plane-averaged Ex and Hy at k_ref / k_trn,
    accumulated with a running DFT
  - MG1: optionally split along z into N slab sub-domains on one GPU with explicit halo copies
    (FDTD_PBC_DOMAINS=N or FDTD_PBC_SPLIT=k1,k2,...; see struct PbcDomain and mg_plan_domains); the
    result is bit-identical to the single domain, which is the default (N = 1)
  - MG2: FDTD_PBC_DEVICES=N places domain d on GPU d of the node (one process, one compute stream and
    one copy stream per device, peer halo copies, boundary-planes-first launches so that the halo copy
    overlaps the interior update); bit-identical to MG1 (see "MG2" below struct PbcDomain)

Layouts (--layout)
  - default:   one Drude cylinder per cell, axis along z, radius and height
               from the command line
  - substrate: dielectric spheres resting on a glass half-space (z >= z_surf),
               with total-flux DFT planes in the scattered-field region (k_R)
               and inside the glass (k_T); with
               --mirror 1 the x/y periodic boundaries are replaced by PEC planes
               normal to x (normal to E) and PMC planes normal to y (normal
               to H); normal incidence only

Dispersion: CCPR pole-residue update (default) or PLRC Drude (--disp plrc), both
table-driven by a per-component material id.
------------------------------------------------------------------------------
*/

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "build_options.hpp"



#include <cmath>
#include <ctime>
#include <algorithm>
#include <string>
#include <fstream>
#include <sstream>
#include <iostream>
#include <vector>
#include <cstdint>
#include <filesystem>
#include <chrono>
#include <stdexcept>   // errors are reported by exception, never exit()
#include <cuda_runtime.h>
#include <thrust/complex.h>

// Precision types from precision.hpp (-DFDTD_USE_FLOAT gives real_t = float):
// real_t for fields, acc_t for accumulators, coeff_t for host-side coefficient derivation.
#include "precision.hpp"
using fdtd::real_t;
using fdtd::acc_t;
using fdtd::coeff_t;
#include <type_traits>
// Both fp32 (production) and fp64 builds are supported; the substrate accumulators below are
// precision-generic.
using cfloat = thrust::complex<real_t>;
// Performance options on by default: FDTD_PBC_REMAP (thread-to-cell order of the fused kernels) and
// FDTD_PBC_NOSYNC (no per-step host sync). Define the opt-out macro to get the plain path back.
#ifndef FDTD_PBC_LEGACY_ORDER
#define FDTD_PBC_REMAP
#endif
#ifndef FDTD_PBC_SYNC_EVERY_STEP
#define FDTD_PBC_NOSYNC
#endif
// Complex 2-vector for the substrate DFT-plane accumulators: float2 in fp32, double2 in fp64.
using sub_c2 = std::conditional<std::is_same<real_t, float>::value, float2, double2>::type;
static __host__ __device__ inline sub_c2 make_sub_c2(real_t a, real_t b) { sub_c2 y; y.x = a; y.y = b; return y; }

// -----------------------------------------------------------------------------
// Material-coefficient tables
//   Each E component carries a uint8 material id per cell; the E kernels look up
//   (ca, cb, cc) and the dispersion coefficients (crec, dchi, dxi) in constant memory.
//   All media are non-magnetic: the H update uses the scalars DA/DB.
// -----------------------------------------------------------------------------

struct ExMaterialCoeff {
    real_t ca, cb, cc;
    real_t crec, dchi, dxi;
};

struct EzMaterialCoeff {
    real_t ca, cb, cc;
    real_t crec, dchi, dxi;
};

struct EyMaterialCoeff {
    real_t ca, cb, cc;
    real_t crec, dchi, dxi;
};

enum : uint8_t {
    EX_MAT_AIR = 0,
    EX_MAT_DRUDE = 1,
};

enum : uint8_t {
    EZ_MAT_AIR = 0,
    EZ_MAT_DRUDE = 1,
};

enum : uint8_t {
    EY_MAT_AIR = 0,
    EY_MAT_DRUDE = 1,
};

// 0 = periodic in x and y (default); 1 = mirror mode: PEC planes normal to x (x = 0.5, Nx+0.5),
// PMC planes normal to y (y = 0, Ny). Substrate layout only. Coordinates in cells, as used by the
// material fill: Ex, Hy, Hz of index i sit at x = i, Ey, Ez, Hx at x = i - 0.5; Ey, Hx, Hz of index j
// sit at y = j, Ex, Ez, Hy at y = j - 0.5. So Hx, Ey, Ez of i = 1 lie on the PEC plane x = 0.5 and
// Hx, Hz, Ey of j = Ny on the PMC plane y = Ny.
__constant__ int c_mirror_xy;
__constant__ ExMaterialCoeff c_ex_material_table[4];   // ids: 0 air, 1 drude, 2 glass, 3 particle
__constant__ EzMaterialCoeff c_ez_material_table[4];   // ids: 0 air, 1 drude, 2 glass, 3 particle
__constant__ EyMaterialCoeff c_ey_material_table[4];   // ids: 0 air, 1 drude, 2 glass, 3 particle

// =============================================================================
// CCPR dispersion (same Tustin-discretised coefficients as the open-space scene)
//   psi_m = 2 (1 - alpha_m) Q_m ;  E^{n+1} = ca E^n + cb curl + cc sum Re psi_m ;
//   psi_m' = alpha_m psi_m + g_m (E^n + E^{n+1})
//   pole 0 (real part) lives in psi_plrc_*; poles 1.. (real parts) in pq_re_*[(m-1)*pq_n + id]; imaginary parts in
//   pq_im_*[m*pq_n + id] (only when a complex pole exists).
// =============================================================================
#ifndef FDTD_CQ_MAXP
#define FDTD_CQ_MAXP 8
#endif
__constant__ int    c_pq_np;          // effective poles (a != 0)
__constant__ int    c_pq_real_only;
__constant__ real_t c_pq_crec[FDTD_CQ_MAXP];   // Re alpha
__constant__ real_t c_pq_ai[FDTD_CQ_MAXP];     // Im alpha
__constant__ real_t c_pq_dxi[FDTD_CQ_MAXP];    // Re g
__constant__ real_t c_pq_dchi[FDTD_CQ_MAXP];   // 2 Re g
__constant__ real_t c_pq_gi[FDTD_CQ_MAXP];     // Im g
__constant__ real_t c_pq_gi2[FDTD_CQ_MAXP];    // 2 Im g

// Advance all effective poles of one E sample after E has been updated (e_old = E^n, e_new = E^{n+1}).
__device__ __forceinline__ void pq_update(size_t id, real_t e_old, real_t e_new, real_t *__restrict__ p0,
                                          real_t *__restrict__ pre, real_t *__restrict__ pim, size_t n) {
    for (int m = 0; m < c_pq_np; ++m) {
        real_t *pr_ptr = (m == 0) ? &p0[id] : &pre[(size_t)(m - 1) * n + id];
        const real_t pr = *pr_ptr;
        if (c_pq_real_only) {
            *pr_ptr = c_pq_crec[m] * pr + (c_pq_dchi[m] - c_pq_dxi[m]) * e_new + c_pq_dxi[m] * e_old;
        } else {
            const real_t pi = pim[(size_t)m * n + id];
            *pr_ptr = c_pq_crec[m] * pr + (c_pq_dchi[m] - c_pq_dxi[m]) * e_new + c_pq_dxi[m] * e_old - c_pq_ai[m] * pi;
            pim[(size_t)m * n + id] = c_pq_ai[m] * pr + c_pq_crec[m] * pi + (c_pq_gi2[m] - c_pq_gi[m]) * e_new + c_pq_gi[m] * e_old;
        }
    }
}

// Material JSON reader (--material-json), identical to the one in scene_openspace.cu.
// Accepts a drude model or a pole_residue model; anything missing or unknown is FATAL.
struct CqFile { int np = 0; double eps_inf = 0.0;
                double ar[FDTD_CQ_MAXP] = {}, ai[FDTD_CQ_MAXP] = {},
                       cr[FDTD_CQ_MAXP] = {}, ci[FDTD_CQ_MAXP] = {};
                int is_drude = 0; double wp = 0.0, gamma = 0.0; };

static bool cq_read_number(const char* s, const char* key, double* out) {
    const char* p = std::strstr(s, key);
    if (!p) return false;
    p = std::strchr(p, ':'); if (!p) return false;
    char* end = nullptr; const double v = std::strtod(p + 1, &end);
    if (end == p + 1) return false;
    *out = v; return true;
}

static int cq_load_json(const char* path, CqFile* f) {
    FILE* fp = std::fopen(path, "rb");
    if (!fp) { std::fprintf(stderr, "FATAL: cannot open material file %s\n", path); return 0; }
    std::fseek(fp, 0, SEEK_END); long len = std::ftell(fp); std::fseek(fp, 0, SEEK_SET);
    if (len <= 0 || len > (1 << 20)) { std::fprintf(stderr, "FATAL: material file has an unreasonable size (%ld)\n", len); std::fclose(fp); return 0; }
    std::string buf((size_t)len, '\0');
    if (std::fread(&buf[0], 1, (size_t)len, fp) != (size_t)len) { std::fprintf(stderr, "FATAL: could not read the whole material file\n"); std::fclose(fp); return 0; }
    std::fclose(fp);
    const char* s = buf.c_str();
    if (!cq_read_number(s, "\"eps_inf\"", &f->eps_inf)) { std::fprintf(stderr, "FATAL: material file is missing eps_inf\n"); return 0; }
    if (std::strstr(s, "\"model\"") == nullptr) { std::fprintf(stderr, "FATAL: material file is missing model\n"); return 0; }
    const char* mdl = std::strstr(s, "\"model\"");
    const bool drude = (std::strstr(mdl, "drude") != nullptr) && (std::strstr(mdl, "pole_residue") == nullptr
                        || std::strstr(mdl, "drude") < std::strstr(mdl, "pole_residue"));
    if (drude) {
        f->is_drude = 1;
        if (!cq_read_number(s, "\"omega_p_rad_s\"", &f->wp) ||
            !cq_read_number(s, "\"gamma_rad_s\"",  &f->gamma)) {
            std::fprintf(stderr, "FATAL: drude material file is missing omega_p_rad_s / gamma_rad_s\n"); return 0; }
        return 1;
    }
    // pole_residue: the sign convention must be stated explicitly, and only the two known ones are accepted
    const char* cv = std::strstr(s, "\"convention\"");
    if (!cv) { std::fprintf(stderr, "FATAL: material file is missing convention (tidy3d / project)\n"); return 0; }
    const char* cve = std::strchr(cv, ',');
    const bool tidy = std::strstr(cv, "tidy3d") && (!cve || std::strstr(cv, "tidy3d") < cve);
    const bool proj = std::strstr(cv, "project") && (!cve || std::strstr(cv, "project") < cve);
    if (!tidy && !proj) { std::fprintf(stderr, "FATAL: convention must be tidy3d or project\n"); return 0; }
    // one pole per "a": [re, im] followed by "c": [re, im]
    const char* p = s; int np = 0;
    while ((p = std::strstr(p, "\"a\"")) != nullptr) {
        if (np >= FDTD_CQ_MAXP) { std::fprintf(stderr, "FATAL: number of poles exceeds FDTD_CQ_MAXP=%d\n", FDTD_CQ_MAXP); return 0; }
        const char* lb = std::strchr(p, '['); if (!lb) { std::fprintf(stderr, "FATAL: malformed pole a\n"); return 0; }
        char* e1 = nullptr; const double a0 = std::strtod(lb + 1, &e1);
        const char* cm = std::strchr(e1, ','); if (!cm) { std::fprintf(stderr, "FATAL: pole a is missing its imaginary part\n"); return 0; }
        char* e2 = nullptr; const double a1 = std::strtod(cm + 1, &e2);
        const char* pc = std::strstr(e2, "\"c\""); if (!pc) { std::fprintf(stderr, "FATAL: pole is missing c\n"); return 0; }
        const char* lb2 = std::strchr(pc, '['); if (!lb2) { std::fprintf(stderr, "FATAL: malformed pole c\n"); return 0; }
        char* e3 = nullptr; const double c0 = std::strtod(lb2 + 1, &e3);
        const char* cm2 = std::strchr(e3, ','); if (!cm2) { std::fprintf(stderr, "FATAL: pole c is missing its imaginary part\n"); return 0; }
        char* e4 = nullptr; const double c1 = std::strtod(cm2 + 1, &e4);
        // The only place where the convention is converted (see docs/materials.md): the published
        // (tidy3d) form gives Im(eps) < 0, this project uses Im(eps) > 0, so take the complex conjugate.
        f->ar[np] = a0; f->ai[np] = tidy ? -a1 : a1;
        f->cr[np] = c0; f->ci[np] = tidy ? -c1 : c1;
        ++np; p = e4;
    }
    if (np == 0) { std::fprintf(stderr, "FATAL: material file has no poles\n"); return 0; }
    f->np = np; f->is_drude = 0;
    return 1;
}



static inline double cplx_real(const cfloat& y) { return y.real(); }
static inline double cplx_imag(const cfloat& y) { return y.imag(); }

// CUDA error handling. Library code must never call exit(): this scene can be loaded from a
// Python binding, and exit() would kill the user's interpreter. The error prints one line
// "CUDA error file:line: reason" and then throws; scene_main catches it and returns EXIT_FAILURE,
// so command-line users still see the message and a non-zero exit code.
[[noreturn]] static void pbc_cuda_fail(cudaError_t e, const char *file, int line) {
    char buf__[256];
    std::snprintf(buf__, sizeof(buf__), "CUDA error %s:%d: %s", file, line, cudaGetErrorString(e));
    fprintf(stderr, "%s\n", buf__);
    throw std::runtime_error(buf__);
}
#define CUDA_CHECK(call) do { \
    cudaError_t err__ = (call); \
    if (err__ != cudaSuccess) { \
        pbc_cuda_fail(err__, __FILE__, __LINE__); \
    } \
} while (0)

#include "layout.hpp"
// Linear index of cell (i, j, k) in a field array with one ghost layer on each side.
//   fdtd::idx3(a,b,c,D2,D3) = ((a*(D2+1) + b)*(D3+1)) + c, called here with (i, k, j, Nz+1, Ny+1):
//   idx3(i,j,k) = ((i*(Nz+2) + k)*(Ny+2)) + j
// so y (j) is fastest, then z (k), and x (i) is slowest. Full arrays hold (Nx+2)(Nz+2)(Ny+2) values.
// Passing a different z extent (nzPML_1 / nzPML_2 instead of Nz) indexes the CPML slab arrays.
__host__ __device__ static inline size_t idx3(int i, int j, int k, int Nz, int Ny) {
    return fdtd::idx3((size_t)i, (size_t)k, (size_t)j,
                      (size_t)Nz + 1u, (size_t)Ny + 1u);
}

__device__ __forceinline__ real_t ro_load_1d(const real_t *ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 350)
    return __ldg(ptr);
#else
    return *ptr;
#endif
}

// ---- Optional kernel features, all off unless the macro is defined ----
//   FDTD_PBC_STCS    : store new E values with the streaming (.cs, evict-first) cache hint
//   FDTD_PBC_FASTDIV : replace / and % in the fused kernels by magic-number division
//   FDTD_PBC_LBV15   : alternative __launch_bounds__ for the fused H/E kernels
//   FDTD_PBC_WVOTE   : warp-vote to skip the TF/SF and Drude branches when no lane needs them
//   FDTD_PBC_MATPACK : pack the three E material ids of a cell into one byte
__device__ __forceinline__ void pbc_st_cs(float *p, float v) {
#if defined(__CUDA_ARCH__)
    asm volatile("st.global.cs.f32 [%0], %1;" :: "l"(p), "f"(v));
#else
    *p = v;
#endif
}
__device__ __forceinline__ void pbc_st_cs(double *p, double v) {
#if defined(__CUDA_ARCH__)
    asm volatile("st.global.cs.f64 [%0], %1;" :: "l"(p), "d"(v));
#else
    *p = v;
#endif
}
#ifdef FDTD_PBC_STCS
#define PBC_STORE_E(p, v) pbc_st_cs((p), (v))
#else
#define PBC_STORE_E(p, v) (*(p) = (v))
#endif
// Magic-number division constants: divisors Nz*Ny and Ny (FASTDIV), Ny and Nx plus the z block size JB
// (REMAP). c_fd_y_* is shared by both options.
__constant__ unsigned c_fd_yz_m, c_fd_yz_s, c_fd_y_m, c_fd_y_s;
__constant__ unsigned c_fd_x_m, c_fd_x_s, c_jb, c_jb_log;   // (the padded thread total is a kernel argument since MG1)
// n / d computed as (umulhi(n, m) + n) >> sh with (m, sh) from pbc_fd_magic(d).
__device__ __forceinline__ unsigned pbc_fd_div(unsigned n, unsigned m, unsigned sh) { return (__umulhi(n, m) + n) >> sh; }
static void pbc_fd_magic(unsigned d, unsigned &m, unsigned &sh) {   // valid for n < 2^31 (checked by the caller)
    unsigned l = 0; while ((1ull << l) < d) ++l;
    m = (unsigned)(((1ull << 32) * ((1ull << l) - d)) / d + 1ull); sh = l;
}
#ifdef FDTD_PBC_LBV15
#define PBC_LB_H __launch_bounds__(256, 2)
#define PBC_LB_E
#else
#define PBC_LB_H __launch_bounds__(256, 3)
#define PBC_LB_E __launch_bounds__(128, 6)
#endif

// =============================================================================
// GPU allocations are owned by fdtd::DeviceBuffer (memory.hpp), kept in the pbc_own table.
//
// Kernels never take a DeviceBuffer: wrapping pointers in a struct costs about 2.4-3.4 % in the
// H kernels, so every kernel receives the raw pointer from .data().
// A DeviceBuffer is cudaMalloc* followed by cudaMemset(p, 0, bytes): every field starts at zero.
// =============================================================================
#include "memory.hpp"
#include "monitor.hpp"
#include "source.hpp"
#include "auto_shutoff.cuh"   // --auto-shutoff / FDTD_AUTO_SHUTOFF (docs/autostop.md section 8); off: nothing allocated or launched
#include "geometry.hpp"   // shapes shared with the open-space scene
#include "structure.hpp"  // host only: --structure FILE (docs/structure_file.md)
#include "geom_audit.hpp" // host-only JSON dump of the geometry audit (FDTD_GEOM_AUDIT)
#include "z_anchor_scene.hpp"
#include "grid_axis.hpp"  // host-only per-axis spacing (graded z, --dz-fine-nm)

// The whole scene lives in its own namespace so that it can be linked into one executable with the
// open-space scene, which defines many of the same names (Config, idx3, kernels).
namespace fdtd_scene_pbc {

namespace pbc_own {

inline std::vector<std::unique_ptr<fdtd::IBuffer>>& table() {
    static std::vector<std::unique_ptr<fdtd::IBuffer>> t;
    return t;
}

template <typename T>
inline T* alloc(size_t n, fdtd::MemKind kind) {
    std::unique_ptr<fdtd::DeviceBuffer<T>> b(new fdtd::DeviceBuffer<T>(n, kind));
    T* p = b->data();
#ifdef FDTD_U1B_BUG_FILL
    // Test hook for a reverse test; never set in production. Fills new buffers with 0x3f bytes
    // (about 0.746 as float) instead of zero, so the numerical checks must fail.
    if (n) CUDA_CHECK(cudaMemset(p, 0x3f, n * sizeof(T)));
#endif
    table().push_back(std::move(b));
    return p;
}

// Released explicitly at the end of run_main, not left to static destruction, because the CUDA
// context may already be gone by then.
inline void release_all() { table().clear(); }

}  // namespace pbc_own

// Zero-initialised allocators: u* = managed memory, d* = device memory (both owned by pbc_own),
// h* = pinned host memory (cudaMallocHost; not in pbc_own and not freed explicitly).
static real_t *umalloc_real(size_t n) { return pbc_own::alloc<real_t>(n, fdtd::MemKind::Managed); }

static cfloat *umalloc_cdouble(size_t n) { return pbc_own::alloc<cfloat>(n, fdtd::MemKind::Managed); }


static real_t *dmalloc_real(size_t n) { return pbc_own::alloc<real_t>(n, fdtd::MemKind::Device); }

static uint8_t *dmalloc_u8(size_t n) { return pbc_own::alloc<uint8_t>(n, fdtd::MemKind::Device); }

static double *dmalloc_double(size_t n) { return pbc_own::alloc<double>(n, fdtd::MemKind::Device); }

static cfloat *dmalloc_cdouble(size_t n) { return pbc_own::alloc<cfloat>(n, fdtd::MemKind::Device); }

static cfloat *hmalloc_cdouble(size_t n) {
    cfloat *p = nullptr;
    CUDA_CHECK(cudaMallocHost(reinterpret_cast<void **>(&p), n * sizeof(cfloat)));
    std::memset(p, 0, n * sizeof(cfloat));
    return p;
}

// =============================================================================
// MG1: z-slab domain decomposition (FDTD_PBC_DOMAINS=N, FDTD_PBC_SPLIT=k1,k2,...)
//   Domain d owns the global planes k = k0+1 .. k0+Nz (Nz here is the domain's own extent). Its arrays have
//   the same idx3(i, j, k_loc, Nz, Ny) layout as the single-domain grid with k_loc = k - k0, so k_loc = 0 and
//   k_loc = Nz+1 are ghost planes: at a domain interface they are filled by an explicit halo copy (H after the
//   H kernels: Hx, Hy plane Nz of d -> plane 0 of d+1; E after the E kernels: Ex, Ey plane 1 of d+1 -> plane
//   Nz+1 of d), at the two z ends of the grid they are the untouched zero planes of the single domain.
//   The fused kernels decode the thread with the LOCAL Nz and index all per-k coefficients with the GLOBAL
//   k = k_loc + k0; with one domain (k0 = 0, Nz = Nz_tot) every index and every arithmetic operation is the
//   single-domain one. CPML psi slabs are allocated only in the domain that owns the slab (the split rule
//   keeps the whole low slab in domain 0 and the whole high slab in the last domain).
// =============================================================================
struct PbcDomain {
    int k0 = 0, Nz = 0;           // global offset and number of owned planes
    size_t nall = 0;              // (Nx+2)(Nz+2)(Ny+2)
    size_t cells = 0;             // threads launched for the fused kernels (padded with FDTD_PBC_REMAP)
    real_t *Hx = nullptr, *Hz = nullptr, *Hy = nullptr, *Ex = nullptr, *Ez = nullptr, *Ey = nullptr;
    uint8_t *ex_mat_id = nullptr, *ez_mat_id = nullptr, *ey_mat_id = nullptr;
    real_t *psi_plrc_ex = nullptr, *psi_plrc_ez = nullptr, *psi_plrc_ey = nullptr;
    real_t *psi_Exz_1 = nullptr, *psi_Exz_2 = nullptr, *psi_Eyz_1 = nullptr, *psi_Eyz_2 = nullptr;
    real_t *psi_Hxz_1 = nullptr, *psi_Hxz_2 = nullptr, *psi_Hyz_1 = nullptr, *psi_Hyz_2 = nullptr;
    real_t *pq_re_ex = nullptr, *pq_re_ez = nullptr, *pq_re_ey = nullptr;
    real_t *pq_im_ex = nullptr, *pq_im_ez = nullptr, *pq_im_ey = nullptr;
    size_t pq_n = 1;
    // MG2: the device hosting this domain (CUDA id and index into the PbcDev table); with FDTD_PBC_DEVICES=1
    // every domain has dvi = 0 and dev = the current device, exactly MG1.
    int dev = 0, dvi = 0;
    // MG2, field monitor with several devices: this domain's rows of the three y-z maps live on its own device
    // (D.Nz * Ny values each) and are gathered into the global managed maps at output; nullptr = single device
    // (the global maps are written directly with the k0 row offset, as in MG1).
    cfloat *fm_ey = nullptr, *fm_hy = nullptr, *fm_ex = nullptr;
};
// Reverse-test hook (FDTD_PBC_MG_BUG=local_k): the fused kernels test the CPML ranges with the local k
// instead of the global one. 0 in production; with one domain the two are equal, so nothing changes.

// =============================================================================
// MG2: several GPUs of one node (FDTD_PBC_DEVICES=N, default 1). Device d (CUDA id d) hosts domain d; the
// domain count must equal N (FDTD_PBC_DOMAINS unset -> N domains). Everything a domain's kernels touch lives on
// its device:
//   - its field / material / psi / pole arrays (allocated under cudaSetDevice(d)),
//   - one copy per device of the 1-D incident line (state + coefficients), of den_*, b?_z_?/c?_z_? and of the
//     pulse table, step counter and field-map phase table (struct PbcDev; device 0 keeps the MG1 arrays, the
//     others get device copies), and every __constant__ symbol (set on every device),
//   - the 1-D incident kernels run on EVERY device each step (deterministic, a few hundred threads), so every
//     device holds the same incident line; nothing else is duplicated.
// Streams: one compute stream and one copy stream per device. A halo plane is copied by a pitched peer copy
// issued on the RECEIVING device's copy stream after cudaStreamWaitEvent on the event the sender recorded right
// after the launch that produced the plane; the receiver's compute stream waits for the copy before the kernel
// that reads the ghost plane, and the sender's compute stream waits for it before the kernel that overwrites
// the source plane. Each fused kernel is launched twice per domain with a neighbour: the plane(s) the neighbour
// needs first (H: k_loc = Nz; E: k_loc = 1), event, then the interior, so the copy overlaps the interior update
// (FDTD_PBC_MG_OVERLAP=0 gives one launch per domain, also exact).
// The R/T monitors run on the device owning k_ref; when k_trn lies on another device that device computes the
// transmission-plane block partials (k_monitor_plane_partials_one) and the 4*nblocks doubles are copied over.
// Refused with N > 1: --layout substrate, FDTD_PBC_FASTDIV without REMAP. CUDA-graph capture across the devices
// is opt-in (FDTD_PBC_MG_GRAPH=1); by default a fixed-length run issues the graph-mode launches directly.
// =============================================================================
struct PbcDev {
    int id = 0;                                  // CUDA device id
    cudaStream_t stream{}, cstream{};            // compute stream, halo-copy stream
    // events (all created with cudaEventDisableTiming)
    cudaEvent_t ev_Hb{}, ev_Eb{};                // boundary plane of H / E computed (sender side)
    cudaEvent_t ev_Hh{}, ev_Eh{};                // H halo / E halo copy into this device done (receiver's cstream)
    cudaEvent_t ev_join{};                       // capture join / KTIMING phase end
    // per-device replicas (device 0: the MG1 pointers themselves)
    real_t *Exinc = nullptr, *Hyinc = nullptr, *Exrinc = nullptr, *Hyrinc = nullptr, *Exlinc = nullptr, *Hylinc = nullptr;
    real_t *caexinc = nullptr, *cbexinc = nullptr, *dahyinc = nullptr, *dbhyinc = nullptr;
    real_t *caexr = nullptr, *cbexr = nullptr, *caexl = nullptr, *cbexl = nullptr;
    real_t *dahyr = nullptr, *dbhyr = nullptr, *dahyl = nullptr, *dbhyl = nullptr;
    real_t *den_hx = nullptr, *den_hz = nullptr, *den_hy = nullptr, *den_ex = nullptr, *den_ez = nullptr, *den_ey = nullptr;
    real_t *bh_z_1 = nullptr, *ch_z_1 = nullptr, *bh_z_2 = nullptr, *ch_z_2 = nullptr;
    real_t *be_z_1 = nullptr, *ce_z_1 = nullptr, *be_z_2 = nullptr, *ce_z_2 = nullptr;
    real_t *pulse_table = nullptr;
    int *step_dev = nullptr;
    cfloat *phase_field_table = nullptr;
};
// Sets the current device for the lifetime of the object and restores the previous one.
struct MgDevScope {
    int prev = 0; bool changed = false;
    explicit MgDevScope(int d) { CUDA_CHECK(cudaGetDevice(&prev)); if (d >= 0 && d != prev) { CUDA_CHECK(cudaSetDevice(d)); changed = true; } }   // d < 0: no change
    ~MgDevScope() { if (changed) (void)cudaSetDevice(prev); }
    MgDevScope(const MgDevScope &) = delete; MgDevScope &operator=(const MgDevScope &) = delete;
};
// cudaMemcpyToSymbol on every device of the run (each device has its own copy of the module's __constant__ bank).
template <class T>
static void mg_to_symbol_all(const std::vector<int> &devs, const T &sym, const void *src, size_t n) {
    for (int d : devs) { MgDevScope sc(d); CUDA_CHECK(cudaMemcpyToSymbol(sym, src, n)); }
}

static void prefetch_managed_to_device(void *p, size_t nbytes, int device_id) {
    if (!(p && nbytes)) return;

#ifdef _WIN32
    // Windows/WDDM can throw "invalid device ordinal" here for managed-memory prefetch
    // even when the solver otherwise runs correctly. Skip prefetch on Windows.
    (void)device_id;
    return;
#else
    int dev_count = 0;
    cudaError_t ecount = cudaGetDeviceCount(&dev_count);
    if (ecount != cudaSuccess || dev_count <= 0) {
        cudaGetLastError();
        return;
    }
    if (device_id < 0 || device_id >= dev_count) device_id = 0;

    cudaPointerAttributes attr{};
    cudaError_t err = cudaPointerGetAttributes(&attr, p);
    if (err != cudaSuccess) {
        cudaGetLastError();
        return;
    }
#if CUDART_VERSION >= 10000
    if (attr.type == cudaMemoryTypeManaged)
#else
    if (attr.memoryType == cudaMemoryTypeManaged)
#endif
    {
        // Managed-memory prefetch is an optimization only. On some Ubuntu/WSL setups
        // this can fail with "invalid device ordinal" even though the solver itself is
        // otherwise able to run on GPU 0. Treat prefetch as best-effort and never abort.
#if CUDART_VERSION >= 13000
        cudaMemLocation loc{};
        loc.type = cudaMemLocationTypeDevice;
        loc.id = device_id;
        cudaError_t st = cudaMemPrefetchAsync(p, nbytes, loc, 0u, 0);
#else
        cudaError_t st = cudaMemPrefetchAsync(p, nbytes, device_id, 0);
#endif
        if (st != cudaSuccess) {
            cudaGetLastError();
            return;
        }
    }
#endif
}

static void prefetch_managed_to_cpu(void *p, size_t nbytes) {
    if (!(p && nbytes)) return;

#ifdef _WIN32
    // Symmetric no-op with device prefetch on Windows.
    return;
#else
    cudaPointerAttributes attr{};
    cudaError_t err = cudaPointerGetAttributes(&attr, p);
    if (err != cudaSuccess) {
        cudaGetLastError();
        return;
    }
#if CUDART_VERSION >= 10000
    if (attr.type == cudaMemoryTypeManaged)
#else
    if (attr.memoryType == cudaMemoryTypeManaged)
#endif
    {
        // Best-effort CPU prefetch only. Ignore failures for the same reason as above.
#if CUDART_VERSION >= 13000
        cudaMemLocation loc{};
        loc.type = cudaMemLocationTypeHost;
        loc.id = 0;
        cudaError_t st = cudaMemPrefetchAsync(p, nbytes, loc, 0u, 0);
#else
        cudaError_t st = cudaMemPrefetchAsync(p, nbytes, cudaCpuDeviceId, 0);
#endif
        if (st != cudaSuccess) {
            cudaGetLastError();
            return;
        }
    }
#endif
}

// =============================================================================
// Reflection / transmission monitors
//   Two planes, k_ref (between the TF/SF plane and the object) and k_trn (beyond the object).
//   Ex is taken at plane k; Hy is averaged over k-1 and k so that it sits at the same z as Ex.
//   Per step the planes are reduced to x-y averages (block partial sums, then one finalising block),
//   and the running DFT acts on those averages only (zeroth diffraction order).
// =============================================================================

// Block partial sums over the x-y plane of Ex and Hy at k_ref and k_trn, signed (for the DFT) and
// absolute (for the auto-stop envelope). Shared memory: 8 * blockDim doubles; blockDim a power of two.
__global__ void k_monitor_plane_partials(double *sum_ex_ref_blk,
                                          double *sum_hy_ref_blk,
                                          double *sum_ex_trn_blk,
                                          double *sum_hy_trn_blk,
                                          double *sum_abs_ex_ref_blk,
                                          double *sum_abs_hy_ref_blk,
                                          double *sum_abs_ex_trn_blk,
                                          double *sum_abs_hy_trn_blk,
                                          const real_t *Ex, const real_t *Hy,
                                          int Nx, int Nz, int Ny, int k_ref, int k_trn,
                                          const real_t *Ex_t, const real_t *Hy_t, int Nz_t) {
    // MG1: (Ex, Hy, Nz, k_ref) are the arrays and LOCAL k of the domain owning the reflection plane,
    // (Ex_t, Hy_t, Nz_t, k_trn) those of the domain owning the transmission plane (the same with one domain).
    extern __shared__ double sh[];
    double *sh_ex_ref = sh;
    double *sh_hy_ref = sh + blockDim.x;
    double *sh_ex_trn = sh + 2 * blockDim.x;
    double *sh_hy_trn = sh + 3 * blockDim.x;
    double *sh_abs_ex_ref = sh + 4 * blockDim.x;
    double *sh_abs_hy_ref = sh + 5 * blockDim.x;
    double *sh_abs_ex_trn = sh + 6 * blockDim.x;
    double *sh_abs_hy_trn = sh + 7 * blockDim.x;

    const int tid = threadIdx.x;
    const int plane = Nx * Ny;
    double sum_ex_ref = 0.0, sum_hy_ref = 0.0, sum_ex_trn = 0.0, sum_hy_trn = 0.0;
    double sum_abs_ex_ref = 0.0, sum_abs_hy_ref = 0.0, sum_abs_ex_trn = 0.0, sum_abs_hy_trn = 0.0;

    for (int p = blockIdx.x * blockDim.x + tid; p < plane; p += blockDim.x * gridDim.x) {
        const int i = p / Ny + 1;
        const int j = p % Ny + 1;
        const double ex_ref = (double)Ex[idx3(i, j, k_ref, Nz, Ny)];
        const double hy_ref = 0.5 * ((double)Hy[idx3(i, j, k_ref, Nz, Ny)] + (double)Hy[idx3(i, j, k_ref - 1, Nz, Ny)]);
        const double ex_trn = (double)Ex_t[idx3(i, j, k_trn, Nz_t, Ny)];
        const double hy_trn = 0.5 * ((double)Hy_t[idx3(i, j, k_trn, Nz_t, Ny)] + (double)Hy_t[idx3(i, j, k_trn - 1, Nz_t, Ny)]);
        sum_ex_ref += ex_ref;
        sum_hy_ref += hy_ref;
        sum_ex_trn += ex_trn;
        sum_hy_trn += hy_trn;
        sum_abs_ex_ref += fabs(ex_ref);
        sum_abs_hy_ref += fabs(hy_ref);
        sum_abs_ex_trn += fabs(ex_trn);
        sum_abs_hy_trn += fabs(hy_trn);
    }

    sh_ex_ref[tid] = sum_ex_ref;
    sh_hy_ref[tid] = sum_hy_ref;
    sh_ex_trn[tid] = sum_ex_trn;
    sh_hy_trn[tid] = sum_hy_trn;
    sh_abs_ex_ref[tid] = sum_abs_ex_ref;
    sh_abs_hy_ref[tid] = sum_abs_hy_ref;
    sh_abs_ex_trn[tid] = sum_abs_ex_trn;
    sh_abs_hy_trn[tid] = sum_abs_hy_trn;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sh_ex_ref[tid] += sh_ex_ref[tid + stride];
            sh_hy_ref[tid] += sh_hy_ref[tid + stride];
            sh_ex_trn[tid] += sh_ex_trn[tid + stride];
            sh_hy_trn[tid] += sh_hy_trn[tid + stride];
            sh_abs_ex_ref[tid] += sh_abs_ex_ref[tid + stride];
            sh_abs_hy_ref[tid] += sh_abs_hy_ref[tid + stride];
            sh_abs_ex_trn[tid] += sh_abs_ex_trn[tid + stride];
            sh_abs_hy_trn[tid] += sh_abs_hy_trn[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        sum_ex_ref_blk[blockIdx.x] = sh_ex_ref[0];
        sum_hy_ref_blk[blockIdx.x] = sh_hy_ref[0];
        sum_ex_trn_blk[blockIdx.x] = sh_ex_trn[0];
        sum_hy_trn_blk[blockIdx.x] = sh_hy_trn[0];
        sum_abs_ex_ref_blk[blockIdx.x] = sh_abs_ex_ref[0];
        sum_abs_hy_ref_blk[blockIdx.x] = sh_abs_hy_ref[0];
        sum_abs_ex_trn_blk[blockIdx.x] = sh_abs_ex_trn[0];
        sum_abs_hy_trn_blk[blockIdx.x] = sh_abs_hy_trn[0];
    }
}
// MG2: the same block partial sums for ONE plane (the reflection plane on its owner device, the transmission
// plane on its owner device, when the two live on different GPUs). Per thread the loop visits the same p in the
// same order and adds the same values to each sum as k_monitor_plane_partials does, and the shared-memory tree is
// the same, so each partial equals the combined kernel's one bit for bit; only the other plane's sums are absent.
__global__ void k_monitor_plane_partials_one(double *sum_ex_blk, double *sum_hy_blk,
                                              double *sum_abs_ex_blk, double *sum_abs_hy_blk,
                                              const real_t *Ex, const real_t *Hy,
                                              int Nx, int Nz, int Ny, int k_pl) {
    extern __shared__ double sh[];
    double *sh_ex = sh;
    double *sh_hy = sh + blockDim.x;
    double *sh_abs_ex = sh + 2 * blockDim.x;
    double *sh_abs_hy = sh + 3 * blockDim.x;
    const int tid = threadIdx.x;
    const int plane = Nx * Ny;
    double sum_ex = 0.0, sum_hy = 0.0, sum_abs_ex = 0.0, sum_abs_hy = 0.0;
    for (int p = blockIdx.x * blockDim.x + tid; p < plane; p += blockDim.x * gridDim.x) {
        const int i = p / Ny + 1;
        const int j = p % Ny + 1;
        const double ex = (double)Ex[idx3(i, j, k_pl, Nz, Ny)];
        const double hy = 0.5 * ((double)Hy[idx3(i, j, k_pl, Nz, Ny)] + (double)Hy[idx3(i, j, k_pl - 1, Nz, Ny)]);
        sum_ex += ex;
        sum_hy += hy;
        sum_abs_ex += fabs(ex);
        sum_abs_hy += fabs(hy);
    }
    sh_ex[tid] = sum_ex;
    sh_hy[tid] = sum_hy;
    sh_abs_ex[tid] = sum_abs_ex;
    sh_abs_hy[tid] = sum_abs_hy;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sh_ex[tid] += sh_ex[tid + stride];
            sh_hy[tid] += sh_hy[tid + stride];
            sh_abs_ex[tid] += sh_abs_ex[tid + stride];
            sh_abs_hy[tid] += sh_abs_hy[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        sum_ex_blk[blockIdx.x] = sh_ex[0];
        sum_hy_blk[blockIdx.x] = sh_hy[0];
        sum_abs_ex_blk[blockIdx.x] = sh_abs_ex[0];
        sum_abs_hy_blk[blockIdx.x] = sh_abs_hy[0];
    }
}
// Single block: sums the signed partials and divides by the plane area.
// monitor_plane_avg = {Ex_ref, Hy_ref, Ex_trn, Hy_trn}.
__global__ void k_finalize_monitor_plane_averages(double *monitor_plane_avg,
                                                  const double *sum_ex_ref_blk,
                                                  const double *sum_hy_ref_blk,
                                                  const double *sum_ex_trn_blk,
                                                  const double *sum_hy_trn_blk,
                                                  int nblocks, int plane) {
    extern __shared__ double sh[];
    double *sh_ex_ref = sh;
    double *sh_hy_ref = sh + blockDim.x;
    double *sh_ex_trn = sh + 2 * blockDim.x;
    double *sh_hy_trn = sh + 3 * blockDim.x;
    const int tid = threadIdx.x;
    double sum_ex_ref = 0.0, sum_hy_ref = 0.0, sum_ex_trn = 0.0, sum_hy_trn = 0.0;
    for (int b = tid; b < nblocks; b += blockDim.x) {
        sum_ex_ref += sum_ex_ref_blk[b];
        sum_hy_ref += sum_hy_ref_blk[b];
        sum_ex_trn += sum_ex_trn_blk[b];
        sum_hy_trn += sum_hy_trn_blk[b];
    }
    sh_ex_ref[tid] = sum_ex_ref;
    sh_hy_ref[tid] = sum_hy_ref;
    sh_ex_trn[tid] = sum_ex_trn;
    sh_hy_trn[tid] = sum_hy_trn;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sh_ex_ref[tid] += sh_ex_ref[tid + stride];
            sh_hy_ref[tid] += sh_hy_ref[tid + stride];
            sh_ex_trn[tid] += sh_ex_trn[tid + stride];
            sh_hy_trn[tid] += sh_hy_trn[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        const double area = double(plane);
        monitor_plane_avg[0] = sh_ex_ref[0] / area;
        monitor_plane_avg[1] = sh_hy_ref[0] / area;
        monitor_plane_avg[2] = sh_ex_trn[0] / area;
        monitor_plane_avg[3] = sh_hy_trn[0] / area;
    }
}
// Single block: auto-stop envelope = max of the plane-averaged |Ex|, |Hy| at both monitors and of the
// incident-line |Exinc|, |Hyinc| at the same planes.
__global__ void k_finalize_monitor_envelope(double *monitor_envelope,
                                            const double *sum_abs_ex_ref_blk,
                                            const double *sum_abs_hy_ref_blk,
                                            const double *sum_abs_ex_trn_blk,
                                            const double *sum_abs_hy_trn_blk,
                                            const real_t *Exinc, const real_t *Hyinc,
                                            int nblocks, int plane, int k_ref, int k_trn) {
    extern __shared__ double sh[];
    double *sh_abs_ex_ref = sh;
    double *sh_abs_hy_ref = sh + blockDim.x;
    double *sh_abs_ex_trn = sh + 2 * blockDim.x;
    double *sh_abs_hy_trn = sh + 3 * blockDim.x;
    const int tid = threadIdx.x;
    double sum_abs_ex_ref = 0.0, sum_abs_hy_ref = 0.0, sum_abs_ex_trn = 0.0, sum_abs_hy_trn = 0.0;
    for (int b = tid; b < nblocks; b += blockDim.x) {
        sum_abs_ex_ref += sum_abs_ex_ref_blk[b];
        sum_abs_hy_ref += sum_abs_hy_ref_blk[b];
        sum_abs_ex_trn += sum_abs_ex_trn_blk[b];
        sum_abs_hy_trn += sum_abs_hy_trn_blk[b];
    }
    sh_abs_ex_ref[tid] = sum_abs_ex_ref;
    sh_abs_hy_ref[tid] = sum_abs_hy_ref;
    sh_abs_ex_trn[tid] = sum_abs_ex_trn;
    sh_abs_hy_trn[tid] = sum_abs_hy_trn;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sh_abs_ex_ref[tid] += sh_abs_ex_ref[tid + stride];
            sh_abs_hy_ref[tid] += sh_abs_hy_ref[tid + stride];
            sh_abs_ex_trn[tid] += sh_abs_ex_trn[tid + stride];
            sh_abs_hy_trn[tid] += sh_abs_hy_trn[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        const double area = double(plane);
        const double ex_ref_avg = sh_abs_ex_ref[0] / area;
        const double hy_ref_avg = sh_abs_hy_ref[0] / area;
        const double ex_trn_avg = sh_abs_ex_trn[0] / area;
        const double hy_trn_avg = sh_abs_hy_trn[0] / area;
        const double exinc_ref = fabs((double)Exinc[k_ref]);
        const double hyinc_ref = fabs(0.5 * ((double)Hyinc[k_ref] + (double)Hyinc[k_ref - 1]));
        const double exinc_trn = fabs((double)Exinc[k_trn]);
        const double hyinc_trn = fabs(0.5 * ((double)Hyinc[k_trn] + (double)Hyinc[k_trn - 1]));
        monitor_envelope[0] = fmax(fmax(ex_ref_avg, hy_ref_avg),
                                   fmax(fmax(ex_trn_avg, hy_trn_avg),
                                        fmax(fmax(exinc_ref, hyinc_ref), fmax(exinc_trn, hyinc_trn))));
    }
}
// Running DFT, one thread per frequency (index 1..nfreq): accumulate phase * value for the total fields
// and for the incident line at both planes, then advance phase by wstep = exp(-i w dt).
__global__ void k_accumulate_monitors_from_plane_averages(cfloat *Ex_ref_c, cfloat *Hy_ref_c, cfloat *Ex_trn_c, cfloat *Hy_trn_c,
                                                          cfloat *Ex_inc_ref_c, cfloat *Hy_inc_ref_c, cfloat *Ex_inc_trn_c, cfloat *Hy_inc_trn_c,
                                                          cfloat *phase, const cfloat *wstep,
                                                          const double *monitor_plane_avg,
                                                          const real_t *Exinc, const real_t *Hyinc,
                                                          int Nz, int nfreq, int k_ref, int k_trn) {
    const int nf = blockIdx.x * blockDim.x + threadIdx.x + 1;
    if (nf > nfreq) return;

    const cfloat ph = phase[nf];
    Ex_ref_c[nf]     += ph * (real_t)monitor_plane_avg[0];
    Hy_ref_c[nf]     += ph * (real_t)monitor_plane_avg[1];
    Ex_trn_c[nf]     += ph * (real_t)monitor_plane_avg[2];
    Hy_trn_c[nf]     += ph * (real_t)monitor_plane_avg[3];
    Ex_inc_ref_c[nf] += ph * Exinc[k_ref];
    Hy_inc_ref_c[nf] += ph * (real_t)(0.5 * ((double)Hyinc[k_ref] + (double)Hyinc[k_ref - 1]));
    Ex_inc_trn_c[nf] += ph * Exinc[k_trn];
    Hy_inc_trn_c[nf] += ph * (real_t)(0.5 * ((double)Hyinc[k_trn] + (double)Hyinc[k_trn - 1]));
    phase[nf] = ph * wstep[nf];
}
// ---- Chunked R/T DFT (doc 97) -------------------------------------------------------------------
// The running DFT above keeps the phase as a product phase *= wstep and the sums in real_t; in the fp32
// build both are single precision, and the phase recursion drifts by ~3e-8 per step (1.2e-3 after 40000
// steps, measured in a host model). The chunked path stores the eight per-step samples (four plane
// averages, four incident-line values; double) in a ring of K steps and adds them to double accumulators
// every K steps, with the phase exp(-i w dt (n-1)) evaluated exactly: an anchor sincos in double at the
// first step of the chunk times a host-computed double table exp(-i w dt j), j < K. Same phase convention
// as the running path (phase 1 at n = 1, E and H share the phase). The published cfloat arrays are the
// double accumulators rounded once, after every flush.
// meta[0] = samples in the ring, meta[1] = step of the first sample, meta[2] = reset pending, meta[3] = overflow.
struct PbcDftOut { cfloat *p[8]; };
__global__ void k_pbc_stage_sample(double *ring, int *meta, int K,
                                   const double *sum_ex_ref_blk, const double *sum_hy_ref_blk,
                                   const double *sum_ex_trn_blk, const double *sum_hy_trn_blk,
                                   int nblocks, int plane,
                                   const real_t *Exinc, const real_t *Hyinc, int k_ref, int k_trn,
                                   int step_arg, const int *step_dev) {
    extern __shared__ double sh[];
    double *sh_ex_ref = sh;
    double *sh_hy_ref = sh + blockDim.x;
    double *sh_ex_trn = sh + 2 * blockDim.x;
    double *sh_hy_trn = sh + 3 * blockDim.x;
    const int tid = threadIdx.x;
    double sum_ex_ref = 0.0, sum_hy_ref = 0.0, sum_ex_trn = 0.0, sum_hy_trn = 0.0;
    for (int b = tid; b < nblocks; b += blockDim.x) {
        sum_ex_ref += sum_ex_ref_blk[b];
        sum_hy_ref += sum_hy_ref_blk[b];
        sum_ex_trn += sum_ex_trn_blk[b];
        sum_hy_trn += sum_hy_trn_blk[b];
    }
    sh_ex_ref[tid] = sum_ex_ref;
    sh_hy_ref[tid] = sum_hy_ref;
    sh_ex_trn[tid] = sum_ex_trn;
    sh_hy_trn[tid] = sum_hy_trn;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sh_ex_ref[tid] += sh_ex_ref[tid + stride];
            sh_hy_ref[tid] += sh_hy_ref[tid + stride];
            sh_ex_trn[tid] += sh_ex_trn[tid + stride];
            sh_hy_trn[tid] += sh_hy_trn[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        const double area = double(plane);
        int cnt = meta[0];
        if (meta[2]) { cnt = 0; meta[2] = 0; }
        if (cnt >= K) { meta[3] = 1; return; }            // never expected: the host flushes before the ring is full
        const int step = step_dev ? *step_dev : step_arg;
        if (cnt == 0) meta[1] = step;
        double *smp = ring + size_t(cnt) * 8;
        smp[0] = sh_ex_ref[0] / area;
        smp[1] = sh_hy_ref[0] / area;
        smp[2] = sh_ex_trn[0] / area;
        smp[3] = sh_hy_trn[0] / area;
        smp[4] = (double)Exinc[k_ref];
        smp[5] = 0.5 * ((double)Hyinc[k_ref] + (double)Hyinc[k_ref - 1]);
        smp[6] = (double)Exinc[k_trn];
        smp[7] = 0.5 * ((double)Hyinc[k_trn] + (double)Hyinc[k_trn - 1]);
        meta[0] = cnt + 1;
    }
}
// One thread per (channel, frequency). force = 0: flush only when the ring is full (graph mode, where the
// launch is captured once); force = 1: flush whatever is in the ring (the host decided).
__global__ void k_pbc_dft_flush(double2 *acc, const double *ring, int *meta, int K, int force,
                                const double *wdt, const double2 *ptab, int nfreq, PbcDftOut out) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int cnt = meta[0];
    if (!force && cnt < K) return;
    if (idx >= 8 * nfreq) return;
    const int c = idx / nfreq, nf = idx % nfreq + 1;
    const int m0 = meta[1];
    double sn, cs;
    sincos(wdt[nf] * (double)(m0 - 1), &sn, &cs);
    const double ar = cs, ai = -sn;                         // exp(-i w dt (m0 - 1))
    double sr = 0.0, si = 0.0;
    for (int j = 0; j < cnt; ++j) {
        const double2 p = ptab[(size_t)j * (nfreq + 1) + nf];
        const double pr = ar * p.x - ai * p.y;
        const double pi = ar * p.y + ai * p.x;
        const double v = ring[(size_t)j * 8 + c];
        sr += pr * v;
        si += pi * v;
    }
    double2 a = acc[(size_t)c * (nfreq + 1) + nf];
    a.x += sr; a.y += si;
    acc[(size_t)c * (nfreq + 1) + nf] = a;
    out.p[c][nf] = cfloat((real_t)a.x, (real_t)a.y);
    if (idx == 0) meta[2] = 1;                              // the next stage call starts a new chunk
}
// Synthetic self-test (FDTD_PBC_DFT_SELFTEST=1): feeds known samples through the two kernels above and
// compares with a direct double DFT on the host. Returns the largest relative error.
static double pbc_dft_selftest(int nfreq, int K, double dt, int nsteps);

// Power R and T from the DFT monitors, S_z = 0.5 Re(Ex Hy*) per plane (sign discarded with fabs).
// Reflected field = total - incident at k_ref; transmitted field = total at k_trn. T is normalised
// to the incident flux at k_trn unless use_ref_incident_for_T is set.
static void compute_rt_power_spectra(std::vector<double> &R_P,
                                     std::vector<double> &T_P,
                                     std::vector<double> &inc_strength,
                                     const cfloat *Ex_ref_c, const cfloat *Hy_ref_c,
                                     const cfloat *Ex_trn_c, const cfloat *Hy_trn_c,
                                     const cfloat *Ex_inc_ref_c, const cfloat *Hy_inc_ref_c,
                                     const cfloat *Ex_inc_trn_c, const cfloat *Hy_inc_trn_c,
                                     int nfreq, int use_ref_incident_for_T) {
    const double tiny = 1.0e-30;
    for (int nf = 1; nf <= nfreq; ++nf) {
        cfloat Einc_ref = Ex_inc_ref_c[nf], Hinc_ref = Hy_inc_ref_c[nf];
        cfloat Einc_trn = Ex_inc_trn_c[nf], Hinc_trn = Hy_inc_trn_c[nf];
        cfloat Etot_ref = Ex_ref_c[nf], Htot_ref = Hy_ref_c[nf];
        cfloat Etot_trn = Ex_trn_c[nf], Htot_trn = Hy_trn_c[nf];
        cfloat Eref = Etot_ref - Einc_ref;
        cfloat Href = Htot_ref - Hinc_ref;
        cfloat Etrn = Etot_trn;
        cfloat Htrn = Htot_trn;
        double Sinc_ref = 0.5 * cplx_real(Einc_ref * thrust::conj(Hinc_ref));
        double Sinc_trn = 0.5 * cplx_real(Einc_trn * thrust::conj(Hinc_trn));
        double Sref = 0.5 * cplx_real(Eref * thrust::conj(Href));
        double Strn = 0.5 * cplx_real(Etrn * thrust::conj(Htrn));
        const double Sinc_den_T = use_ref_incident_for_T ? Sinc_ref : Sinc_trn;
        R_P[nf] = fabs(Sref) / fmax(fabs(Sinc_ref), tiny);
        T_P[nf] = fabs(Strn) / fmax(fabs(Sinc_den_T), tiny);
        inc_strength[nf] = fabs(Sinc_ref);
    }
}
// Largest relative change of R or T since the previous check, over the frequencies whose incident
// flux is at least 1e-6 of the strongest one. Returns 1e9 when no frequency qualifies.
static double compute_spectral_delta(const std::vector<double> &R_P,
                                     const std::vector<double> &T_P,
                                     const std::vector<double> &R_P_prev,
                                     const std::vector<double> &T_P_prev,
                                     const std::vector<double> &inc_strength,
                                     int nfreq) {
    const double tiny = 1.0e-30;
    double max_inc = tiny;
    for (int nf = 1; nf <= nfreq; ++nf) max_inc = std::max(max_inc, inc_strength[nf]);
    const double inc_cut = 1.0e-6 * max_inc;
    double delta = 0.0;
    bool any_valid = false;
    for (int nf = 1; nf <= nfreq; ++nf) {
        if (inc_strength[nf] < inc_cut) continue;
        any_valid = true;
        double dR = fabs(R_P[nf] - R_P_prev[nf]) / std::max(fabs(R_P_prev[nf]), 1.0e-12);
        double dT = fabs(T_P[nf] - T_P_prev[nf]) / std::max(fabs(T_P_prev[nf]), 1.0e-12);
        delta = std::max(delta, std::max(dR, dT));
    }
    return any_valid ? delta : 1.0e9;
}


// Stand-alone periodic ghost copies in x and y. Called once before the time loop; during the run the
// fused kernels write the ghosts themselves.
__global__ void k_sync_periodic_E_xy(real_t *Ex, real_t *Ez, real_t *Ey, int Nx, int Nz, int Ny) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    int total1 = (Nz + 2) * (Ny + 2);
    if (tid < total1) {
        int k = tid / (Ny + 2);
        int j = tid % (Ny + 2);
        Ez[idx3(0, j, k, Nz, Ny)]      = Ez[idx3(Nx, j, k, Nz, Ny)];
        Ez[idx3(Nx + 1, j, k, Nz, Ny)] = Ez[idx3(1, j, k, Nz, Ny)];
    }
    int total2 = (Nz + 2) * (Ny + 1);
    if (tid < total2) {
        int k = tid / (Ny + 1);
        int j = tid % (Ny + 1);
        Ey[idx3(0, j, k, Nz, Ny)]      = Ey[idx3(Nx, j, k, Nz, Ny)];
        Ey[idx3(Nx + 1, j, k, Nz, Ny)] = Ey[idx3(1, j, k, Nz, Ny)];
    }
    int total3 = (Nx + 2) * (Nz + 1);
    if (tid < total3) {
        int i = tid / (Nz + 1);
        int k = tid % (Nz + 1);
        Ez[idx3(i, 0, k, Nz, Ny)]      = Ez[idx3(i, Ny, k, Nz, Ny)];
        Ez[idx3(i, Ny + 1, k, Nz, Ny)] = Ez[idx3(i, 1, k, Nz, Ny)];
    }
    int total4 = (Nx + 1) * (Nz + 2);
    if (tid < total4) {
        int i = tid / (Nz + 2);
        int k = tid % (Nz + 2);
        Ex[idx3(i, 0, k, Nz, Ny)]      = Ex[idx3(i, Ny, k, Nz, Ny)];
        Ex[idx3(i, Ny + 1, k, Nz, Ny)] = Ex[idx3(i, 1, k, Nz, Ny)];
    }
}

__global__ void k_sync_periodic_H_xy(real_t *Hx, real_t *Hz, real_t *Hy, int Nx, int Nz, int Ny) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    int total1 = (Nz + 2) * (Ny + 2);
    if (tid < total1) {
        int k = tid / (Ny + 2);
        int j = tid % (Ny + 2);
        Hy[idx3(0, j, k, Nz, Ny)]      = Hy[idx3(Nx, j, k, Nz, Ny)];
        Hy[idx3(Nx + 1, j, k, Nz, Ny)] = Hy[idx3(1, j, k, Nz, Ny)];
    }
    int total2 = (Nz + 2) * (Ny + 1);
    if (tid < total2) {
        int k = tid / (Ny + 1);
        int j = tid % (Ny + 1);
        Hz[idx3(0, j, k, Nz, Ny)]      = Hz[idx3(Nx, j, k, Nz, Ny)];
        Hz[idx3(Nx + 1, j, k, Nz, Ny)] = Hz[idx3(1, j, k, Nz, Ny)];
    }
    int total3 = (Nx + 2) * (Nz + 2);
    if (tid < total3) {
        int i = tid / (Nz + 2);
        int k = tid % (Nz + 2);
        Hx[idx3(i, 0, k, Nz, Ny)]      = Hx[idx3(i, Ny, k, Nz, Ny)];
        Hx[idx3(i, Ny + 1, k, Nz, Ny)] = Hx[idx3(i, 1, k, Nz, Ny)];
        Hz[idx3(i, 0, k, Nz, Ny)]      = Hz[idx3(i, Ny, k, Nz, Ny)];
        Hz[idx3(i, Ny + 1, k, Nz, Ny)] = Hz[idx3(i, 1, k, Nz, Ny)];
    }
}
// =============================================================================
// Auxiliary 1D incident line along z (vacuum): Exinc[k], Hyinc[k] on the same k grid as the 3D domain
// (Hyinc[k] sits between Exinc[k] and Exinc[k+1]). It is extended by two 1D PML segments of pm cells:
// *r (attached after k = Nz+1) and *l (attached before k = 1). The pulse is imposed as a hard source
// Hyinc[kf_src] = -pulse. Both half steps have the same additive form as the 3D update:
// Hyinc += db * (-dEx/dz) and Exinc += cb * (-dHy/dz), with the differences written out.
// =============================================================================
__global__ void k_incident_H_halfstep_parallel(
    real_t *Hyinc, const real_t *Exinc,
    real_t *Hyrinc, const real_t *Exrinc,
    real_t *Hylinc, const real_t *Exlinc,
    const real_t *dahyinc, const real_t *dbhyinc,
    const real_t *dahyr, const real_t *dbhyr,
    const real_t *dahyl, const real_t *dbhyl,
    int Nz, int pm, int *device_step, bool freeze_step)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x + 1;
    // Same stream as all consumers; H does not read the step counter.
    if (k == 1 && device_step && (!freeze_step || *device_step == 0)) ++*device_step;
    if (k <= Nz) {
        Hyinc[k] = ro_load_1d(&dahyinc[k]) * Hyinc[k] + ro_load_1d(&dbhyinc[k]) * (Exinc[k] - Exinc[k + 1]);
    }
    if (k >= 2 && k <= pm - 1) {
        Hyrinc[k] = ro_load_1d(&dahyr[k]) * Hyrinc[k] + ro_load_1d(&dbhyr[k]) * (Exrinc[k] - Exrinc[k + 1]);
        Hylinc[k - 1] = ro_load_1d(&dahyl[k - 1]) * Hylinc[k - 1] + ro_load_1d(&dbhyl[k - 1]) * (Exlinc[k - 1] - Exlinc[k]);
    }
    if (k == 1) {
        Hyrinc[1] = ro_load_1d(&dahyr[1]) * Hyrinc[1] + ro_load_1d(&dbhyr[1]) * (Exinc[Nz + 1] - Exrinc[2]);
    }
    if (k == pm - 1) {
        Hylinc[pm - 1] = ro_load_1d(&dahyl[pm - 1]) * Hylinc[pm - 1] + ro_load_1d(&dbhyl[pm - 1]) * (Exlinc[pm - 1] - Exinc[1]);
    }
}

// E half step of the incident line, including the hard source (the pulse is written into Hyinc[kf_src]
// and also used directly by the neighbouring E updates of this launch).
__global__ void k_incident_E_halfstep_parallel(
    real_t *__restrict__ Exinc, real_t *__restrict__ Hyinc,
    real_t *__restrict__ Exrinc, const real_t *__restrict__ Hyrinc,
    real_t *__restrict__ Exlinc, const real_t *__restrict__ Hylinc,
    const real_t *__restrict__ caexinc, const real_t *__restrict__ cbexinc,
    const real_t *__restrict__ caexr, const real_t *__restrict__ cbexr,
    const real_t *__restrict__ caexl, const real_t *__restrict__ cbexl,
    int Nz, int pm, int kf_src, real_t pulse)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x + 1;
    if (k == kf_src) Hyinc[kf_src] = -pulse;

    if (k >= 2 && k <= Nz) {
        const real_t hy_k  = (k == kf_src)       ? -pulse : Hyinc[k];
        const real_t hy_km = ((k - 1) == kf_src) ? -pulse : Hyinc[k - 1];
        Exinc[k] = ro_load_1d(&caexinc[k]) * Exinc[k] + ro_load_1d(&cbexinc[k]) * (hy_km - hy_k);
    }
    if (k >= 2 && k <= pm - 1) {
        Exrinc[k] = ro_load_1d(&caexr[k]) * Exrinc[k] + ro_load_1d(&cbexr[k]) * (Hyrinc[k - 1] - Hyrinc[k]);
        Exlinc[k] = ro_load_1d(&caexl[k]) * Exlinc[k] + ro_load_1d(&cbexl[k]) * (Hylinc[k - 1] - Hylinc[k]);
    }
    if (k == Nz + 1) {
        const real_t hy_nz = (Nz == kf_src) ? -pulse : Hyinc[Nz];
        Exinc[Nz + 1] = ro_load_1d(&caexinc[Nz + 1]) * Exinc[Nz + 1] + ro_load_1d(&cbexinc[Nz + 1]) * (hy_nz - Hyrinc[1]);
    }
}

// Graph-mode variant: identical, but the pulse is read from a precomputed table at the device-side step.
__global__ void k_incident_E_halfstep_parallel_graph(
    real_t *__restrict__ Exinc, real_t *__restrict__ Hyinc,
    real_t *__restrict__ Exrinc, const real_t *__restrict__ Hyrinc,
    real_t *__restrict__ Exlinc, const real_t *__restrict__ Hylinc,
    const real_t *__restrict__ caexinc, const real_t *__restrict__ cbexinc,
    const real_t *__restrict__ caexr, const real_t *__restrict__ cbexr,
    const real_t *__restrict__ caexl, const real_t *__restrict__ cbexl,
    int Nz, int pm, int kf_src,
    const real_t *__restrict__ pulse_table, const int *__restrict__ step_dev)
{
    const int step = *step_dev;
    const real_t pulse = pulse_table[step];
    int k = blockIdx.x * blockDim.x + threadIdx.x + 1;
    if (k == kf_src) Hyinc[kf_src] = -pulse;

    if (k >= 2 && k <= Nz) {
        const real_t hy_k  = (k == kf_src)       ? -pulse : Hyinc[k];
        const real_t hy_km = ((k - 1) == kf_src) ? -pulse : Hyinc[k - 1];
        Exinc[k] = ro_load_1d(&caexinc[k]) * Exinc[k] + ro_load_1d(&cbexinc[k]) * (hy_km - hy_k);
    }
    if (k >= 2 && k <= pm - 1) {
        Exrinc[k] = ro_load_1d(&caexr[k]) * Exrinc[k] + ro_load_1d(&cbexr[k]) * (Hyrinc[k - 1] - Hyrinc[k]);
        Exlinc[k] = ro_load_1d(&caexl[k]) * Exlinc[k] + ro_load_1d(&cbexl[k]) * (Hylinc[k - 1] - Hylinc[k]);
    }
    if (k == Nz + 1) {
        const real_t hy_nz = (Nz == kf_src) ? -pulse : Hyinc[Nz];
        Exinc[Nz + 1] = ro_load_1d(&caexinc[Nz + 1]) * Exinc[Nz + 1] + ro_load_1d(&cbexinc[Nz + 1]) * (hy_nz - Hyrinc[1]);
    }
}



// -----------------------------------------------------------------------------
// Fused 3D update kernels (one thread per interior cell)
//   Flat thread indices are size_t so that large supercells do not overflow int; the per-axis
//   coordinates stay int. Thread order follows the storage: y fastest, then z, then x (with
//   FDTD_PBC_REMAP, z is additionally blocked, see below).
//   den_* hold 1/(kappa d) per axis (kappa = 1 outside the CPML); CPML is only along z, with psi
//   auxiliaries for the two z-derivative terms of each of H and E.
// -----------------------------------------------------------------------------

// Fused H update: Hx, Hz, Hy in one pass with z-CPML, the TF/SF correction on Hy at k = inj_lo-1
// (and k = inj_hi when use_inj_hi), and the x/y ghost writes (periodic or mirror).
// JB1: a launch over fewer planes than FDTD_PBC_JB uses a z block of 1 (no padded threads); JB1 = false is the main
// decode with the constant JB (the whole-domain launch: the kernel of main, unchanged)
template <bool CPML, bool JB1 = false>
PBC_LB_H __global__ void k_update_H_all_cpml(
    real_t *__restrict__ Hx,
    real_t *__restrict__ Hz,
    real_t *__restrict__ Hy,
    real_t *__restrict__ psi_Hxz_1,
    real_t *__restrict__ psi_Hxz_2,
    real_t *__restrict__ psi_Hyz_1,
    real_t *__restrict__ psi_Hyz_2,
    const real_t *__restrict__ Ex,
    const real_t *__restrict__ Ez,
    const real_t *__restrict__ Ey,
    const real_t *__restrict__ Exinc,
    const real_t *__restrict__ den_hx,
    const real_t *__restrict__ den_hz,
    const real_t *__restrict__ den_hy,
    const real_t *__restrict__ bh_z_1,
    const real_t *__restrict__ ch_z_1,
    const real_t *__restrict__ bh_z_2,
    const real_t *__restrict__ ch_z_2,
    int Nx,
    int Nz,
    int Ny,
    int nzPML_1,
    int nzPML_2,
    int inj_lo,
    int inj_hi,
    int use_inj_hi,
    real_t inv_dz,
    real_t DA,
    real_t DB,
    size_t remap_total,
    int pml1_lo, int pml2_hi, int psi2_base, int kk_base, int inj_lo_g, int inj_hi_g,
    int nz_dec, int k_off)
{
    // MG1: Nz is the extent of this domain (thread decode, array indexing) and every z threshold arrives already
    // shifted into the domain's LOCAL k by the host (pml1_lo = nzPML_1 - k0, pml2_hi = Nz_tot - nzPML_2 + 2 - k0,
    // psi2_base = Nz_tot - nzPML_2 - k0, kk_base = Nz_tot + 1 - k0, inj_lo/inj_hi = inj_lo/inj_hi - k0); the 1-D
    // coefficient arrays den_hz, bh_z_1, ch_z_1 arrive pre-offset by k0; inj_lo_g / inj_hi_g index the 1-D incident
    // line (global). With one domain (k0 = 0) every value equals the single-domain one, so the kernel body has no
    // extra arithmetic at all. remap_total: the padded thread count of this launch (FDTD_PBC_REMAP).
    // MG2: a launch covers the local planes k_off+1 .. k_off+nz_dec only. The thread is decoded exactly as before
    // but with nz_dec in place of Nz (REMAP: the same y-fastest / JB z planes / x / z-block order over a slab of
    // nz_dec planes, padded to a multiple of JB; legacy: y, z, x over Nx*nz_dec*Ny threads), and k_off is added to
    // the decoded k. The per-cell arithmetic depends on (i, j, k) only, never on the thread id, so any launch set
    // that covers every plane once computes every cell bit for bit the same. The whole-domain launch passes
    // nz_dec = Nz, k_off = 0 (the MG1 decode plus one add of zero).
    const size_t yz = (size_t)nz_dec * (size_t)Ny;
    const size_t tid = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    const size_t total = (size_t)Nx * (size_t)nz_dec * (size_t)Ny;
#ifdef FDTD_PBC_REMAP
    if (tid >= remap_total) return;
#else
    (void)remap_total;
    if (tid >= total) return;
#endif

#if defined(FDTD_PBC_REMAP)
    // Thread order: y fastest, then JB consecutive z planes, then x, then the z block (JB1: JB = 1 for a launch over
    // fewer planes than JB -- it would otherwise run JB / nz_dec times its cells in threads that exit).
    // The grid is padded to a multiple of JB in z; threads with k > nz_dec exit.
    const unsigned t32 = (unsigned)tid;
    const unsigned rq = pbc_fd_div(t32, c_fd_y_m, c_fd_y_s);
    const int j = (int)(t32 - rq * (unsigned)Ny) + 1;
    const unsigned jr = JB1 ? 0u : (rq & (c_jb - 1u)), r2 = JB1 ? rq : (rq >> c_jb_log);
    const unsigned iq = pbc_fd_div(r2, c_fd_x_m, c_fd_x_s);
    const int i = (int)(r2 - iq * (unsigned)Nx) + 1;
    const int k_dec = JB1 ? (int)iq + 1 : (int)(iq * c_jb + jr) + 1;
    if (k_dec > nz_dec) return;
    const int k = k_dec + k_off;
#elif defined(FDTD_PBC_FASTDIV)
    // Same order as the plain path (y fastest, then z, then x), with magic-number division.
    // (c_fd_yz_* is the magic pair of Nz*Ny, so this path needs nz_dec == Nz: the host refuses split launches.)
    const unsigned t32 = (unsigned)tid;
    const unsigned iq = pbc_fd_div(t32, c_fd_yz_m, c_fd_yz_s);
    const int i = (int)iq + 1;
    const int rem = (int)(t32 - iq * (unsigned)yz);
    const unsigned jq = pbc_fd_div((unsigned)rem, c_fd_y_m, c_fd_y_s);
    const int k = (int)jq + 1 + k_off;
    const int j = rem - (int)jq * Ny + 1;
#else
    const int i = (int)(tid / yz) + 1;
    const int rem = (int)(tid % yz);
    const int k = rem / Ny + 1 + k_off;
    const int j = rem % Ny + 1;
#endif

    const size_t id = idx3(i, j, k, Nz, Ny);
    const real_t den_hx_i = ro_load_1d(&den_hx[i]);
    const real_t den_hz_k = ro_load_1d(&den_hz[k]);
    const real_t den_hy_j = ro_load_1d(&den_hy[j]);

    // E neighbours: _c = this cell, _xp/_yp/_zp = the next cell along x/y/z
    const real_t ex_c  = Ex[id];
    const real_t ex_zp = Ex[idx3(i, j, k + 1, Nz, Ny)];
    const real_t ex_yp = Ex[idx3(i, j + 1, k, Nz, Ny)];

    const real_t ez_c  = Ez[id];
    const real_t ez_yp = Ez[idx3(i, j + 1, k, Nz, Ny)];
    const real_t ez_xp = Ez[idx3(i + 1, j, k, Nz, Ny)];

    const real_t ey_c  = Ey[id];
    const real_t ey_zp = Ey[idx3(i, j, k + 1, Nz, Ny)];
    const real_t ey_xp = Ey[idx3(i + 1, j, k, Nz, Ny)];
#ifdef FDTD_PBC_HOIST_H
    // speed (H0v, V100): issue the three H loads together with the E loads instead of one at a time between the
    // psi stores below (about -6 % on the H kernel on a V100). The update DA*H + DB*mcurl is then written with the
    // contraction the compiler chooses for the original statement order -- FMUL(DA, H) then FFMA(DB, mcurl, .) --
    // spelled out, because moving the load changes which product nvcc fuses (S1: the plain hoist was not bit-identical).
    const real_t hx_old = Hx[id], hz_old = Hz[id], hy_old = Hy[id];
#define PBC_H_UPDATE(hold, mcurl) __fmaf_rn(DB, (mcurl), __fmul_rn(DA, (hold)))
#else
#define hx_old Hx[id]
#define hz_old Hz[id]
#define hy_old Hy[id]
#define PBC_H_UPDATE(hold, mcurl) (DA * (hold) + DB * (mcurl))
#endif

    // Faraday: dH/dt = -(1/mu) curl E, so H <- DA*H + DB*(-curl E), with the derivatives divided by kappa
    // (den_*) and the CPML psi terms added to the z-derivative parts. Names m... hold the NEGATIVE of the
    // derivative or curl they name.
    // Every sum "a*b + c*d" here and in the E kernel keeps a fixed term order: the order decides which
    // product the compiler fuses into an FMA, and this one reproduces the validated rounding bit for bit.
    // -(curl E)_x = dEy/dz - dEz/dy
    const real_t dEy_dz  = ey_zp - ey_c;      //  dEy/dz
    const real_t mdEz_dy = ez_c - ez_yp;      // -dEz/dy
    real_t mcurlE_x = dEy_dz * den_hz_k + mdEz_dy * den_hy_j;
    // CPML psi is stored per z slab, (Nx+2)(P+2)(Ny+2) values, not on the full grid;
    // idp2 re-bases k so that the high-z slab starts at index 0.
    const size_t idp1 = idx3(i, j, k, nzPML_1, Ny);
    const size_t idp2 = idx3(i, j, k - psi2_base, nzPML_2, Ny);
    if (CPML && k <= pml1_lo - 1) {
        psi_Hxz_1[idp1] = ro_load_1d(&bh_z_1[k]) * psi_Hxz_1[idp1] + ro_load_1d(&ch_z_1[k]) * dEy_dz * inv_dz;
        mcurlE_x += psi_Hxz_1[idp1];
    }
    if (CPML && k >= pml2_hi) {
        const int kk = kk_base - k;
        psi_Hxz_2[idp2] = ro_load_1d(&bh_z_2[kk]) * psi_Hxz_2[idp2] + ro_load_1d(&ch_z_2[kk]) * dEy_dz * inv_dz;
        mcurlE_x += psi_Hxz_2[idp2];
    }
    real_t hx_new = PBC_H_UPDATE(hx_old, mcurlE_x);
    // mirror: Hx = 0 on the PEC plane x=0.5 (i=1, normal H) and on the PMC plane y=Ny (j=Ny, tangential H)
    if (c_mirror_xy && (i == 1 || j == Ny)) hx_new = real_t(0);
    Hx[id] = hx_new;

    // -(curl E)_z = dEx/dy - dEy/dx
    const real_t mdEy_dx = ey_c - ey_xp;      // -dEy/dx
    const real_t dEx_dy  = ex_yp - ex_c;      //  dEx/dy
    const real_t mcurlE_z = mdEy_dx * den_hx_i + dEx_dy * den_hy_j;
    real_t hz_new = PBC_H_UPDATE(hz_old, mcurlE_z);
    if (c_mirror_xy && j == Ny) hz_new = real_t(0);               // mirror: Hz = 0 on the PMC plane y=Ny (tangential H)
    Hz[id] = hz_new;

    // -(curl E)_y = dEz/dx - dEx/dz
    const real_t dEz_dx  = ez_xp - ez_c;      //  dEz/dx
    const real_t mdEx_dz = ex_c - ex_zp;      // -dEx/dz
    real_t mcurlE_y = dEz_dx * den_hx_i + mdEx_dz * den_hz_k;
    if (CPML && k <= pml1_lo - 1) {
        psi_Hyz_1[idp1] = ro_load_1d(&bh_z_1[k]) * psi_Hyz_1[idp1] + ro_load_1d(&ch_z_1[k]) * mdEx_dz * inv_dz;
        mcurlE_y += psi_Hyz_1[idp1];
    }
    if (CPML && k >= pml2_hi) {
        const int kk = kk_base - k;
        psi_Hyz_2[idp2] = ro_load_1d(&bh_z_2[kk]) * psi_Hyz_2[idp2] + ro_load_1d(&ch_z_2[kk]) * mdEx_dz * inv_dz;
        mcurlE_y += psi_Hyz_2[idp2];
    }

    real_t hy_new = PBC_H_UPDATE(hy_old, mcurlE_y);
#ifdef FDTD_PBC_WVOTE
    // skip the branch unless some lane of the warp is on a TF/SF plane
    if (__any_sync(__activemask(), (k == inj_lo - 1) || (use_inj_hi && k == inj_hi))) {
#endif
    // TF/SF: Hy at k = inj_lo-1 (scattered side) reads the total-field Ex at inj_lo; remove its incident part
    // (mdEx_dz used Ex[inj_lo] with a minus sign, hence +). At inj_hi, Hy (scattered side) reads the
    // total-field Ex at inj_hi with a plus sign, hence -.
    if (k == inj_lo - 1) hy_new += DB * Exinc[inj_lo_g] * inv_dz;
    if (use_inj_hi && k == inj_hi) hy_new -= DB * Exinc[inj_hi_g] * inv_dz;
#ifdef FDTD_PBC_WVOTE
    }
#endif
    Hy[id] = hy_new;

    // x/y ghost updates fused into the interior H update.
    // No race: each ghost write uses only this thread's freshly computed value, and no
    // other thread reads a ghost within this kernel.
    // Mirror mode: Hy, Hz (tangential H) even about the PEC plane x=0.5 (ghost i=0 copies i=1); the Hx, Hz
    // ghosts at j=0 are never written and stay 0 (they lie on the PMC plane y=0). The ghosts at i=Nx+1 and
    // j=Ny+1 are not read by the E update.
    if (c_mirror_xy) {
        if (i == 1) {
            Hy[idx3(0, j, k, Nz, Ny)] = hy_new;
            Hz[idx3(0, j, k, Nz, Ny)] = hz_new;
        }
        return;
    }
    if (i == Nx) {
        Hy[idx3(0, j, k, Nz, Ny)] = hy_new;
        Hz[idx3(0, j, k, Nz, Ny)] = hz_new;
    }
    if (i == 1) {
        Hy[idx3(Nx + 1, j, k, Nz, Ny)] = hy_new;
        Hz[idx3(Nx + 1, j, k, Nz, Ny)] = hz_new;
    }
    if (j == Ny) {
        Hx[idx3(i, 0, k, Nz, Ny)] = hx_new;
        Hz[idx3(i, 0, k, Nz, Ny)] = hz_new;
    }
    if (j == 1) {
        Hx[idx3(i, Ny + 1, k, Nz, Ny)] = hx_new;
        Hz[idx3(i, Ny + 1, k, Nz, Ny)] = hz_new;
    }
}

#ifndef FDTD_PBC_HOIST_H
#undef hx_old
#undef hz_old
#undef hy_old
#endif
#undef PBC_H_UPDATE
// Fused E update: Ex, Ey (k >= 2) and Ez with material tables, dispersion, z-CPML, the TF/SF
// correction on Ex at k = inj_lo (and k = inj_hi when use_inj_hi), and the x/y ghost writes.
// MP = false: single real pole (psi_plrc_* only); MP = true: multi-pole / complex CCPR path.
template <bool MP, bool CPML, bool JB1 = false>
PBC_LB_E __global__ void k_update_E_all_plrc_cpml(
    real_t *__restrict__ Ex,
    real_t *__restrict__ Ez,
    real_t *__restrict__ Ey,
    real_t *__restrict__ psi_plrc_ex,
    real_t *__restrict__ psi_plrc_ez,
    real_t *__restrict__ psi_plrc_ey,
    real_t *__restrict__ psi_Exz_1,
    real_t *__restrict__ psi_Exz_2,
    real_t *__restrict__ psi_Eyz_1,
    real_t *__restrict__ psi_Eyz_2,
    const real_t *__restrict__ Hx,
    const real_t *__restrict__ Hz,
    const real_t *__restrict__ Hy,
    const real_t *__restrict__ Hyinc,
    const uint8_t *__restrict__ ex_mat_id,
    const uint8_t *__restrict__ ez_mat_id,
    const uint8_t *__restrict__ ey_mat_id,
    const real_t *__restrict__ den_ex,
    const real_t *__restrict__ den_ez,
    const real_t *__restrict__ den_ey,
    const real_t *__restrict__ be_z_1,
    const real_t *__restrict__ ce_z_1,
    const real_t *__restrict__ be_z_2,
    const real_t *__restrict__ ce_z_2,
    int Nx,
    int Nz,
    int Ny,
    int nzPML_1,
    int nzPML_2,
    int inj_lo,
    int inj_hi,
    int use_inj_hi,
    real_t inv_dz,
    real_t *__restrict__ pq_re_x, real_t *__restrict__ pq_re_z, real_t *__restrict__ pq_re_y,
    real_t *__restrict__ pq_im_x, real_t *__restrict__ pq_im_z, real_t *__restrict__ pq_im_y, size_t pq_n,
    size_t remap_total,
    int pml1_lo, int pml2_hi, int psi2_base, int ii_base, int inj_lo_g, int inj_hi_g, int kmin,
    int nz_dec, int k_off)
{
    // MG1: as in k_update_H_all_cpml, every z threshold arrives shifted into the LOCAL k (pml1_lo = nzPML_1 - k0,
    // pml2_hi = Nz_tot - nzPML_2 + 2 - k0, psi2_base = Nz_tot - nzPML_2 - k0, ii_base = Nz_tot + 2 - k0, kmin = 2 - k0,
    // inj_lo/inj_hi local; inj_lo_g/inj_hi_g index the 1-D line); den_ez, be_z_1, ce_z_1 arrive pre-offset by k0.
    // MG2: (nz_dec, k_off) select the local planes k_off+1 .. k_off+nz_dec, see k_update_H_all_cpml.
    const size_t yz = (size_t)nz_dec * (size_t)Ny;
    const size_t tid = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    const size_t total = (size_t)Nx * (size_t)nz_dec * (size_t)Ny;
#ifdef FDTD_PBC_REMAP
    if (tid >= remap_total) return;
#else
    (void)remap_total;
    if (tid >= total) return;
#endif

#if defined(FDTD_PBC_REMAP)
    const unsigned t32 = (unsigned)tid;
    const unsigned rq = pbc_fd_div(t32, c_fd_y_m, c_fd_y_s);
    const int j = (int)(t32 - rq * (unsigned)Ny) + 1;
    const unsigned jr = JB1 ? 0u : (rq & (c_jb - 1u)), r2 = JB1 ? rq : (rq >> c_jb_log);
    const unsigned iq = pbc_fd_div(r2, c_fd_x_m, c_fd_x_s);
    const int i = (int)(r2 - iq * (unsigned)Nx) + 1;
    const int k_dec = JB1 ? (int)iq + 1 : (int)(iq * c_jb + jr) + 1;
    if (k_dec > nz_dec) return;
    const int k = k_dec + k_off;
#elif defined(FDTD_PBC_FASTDIV)
    const unsigned t32 = (unsigned)tid;
    const unsigned iq = pbc_fd_div(t32, c_fd_yz_m, c_fd_yz_s);
    const int i = (int)iq + 1;
    const int rem = (int)(t32 - iq * (unsigned)yz);
    const unsigned jq = pbc_fd_div((unsigned)rem, c_fd_y_m, c_fd_y_s);
    const int k = (int)jq + 1 + k_off;
    const int j = rem - (int)jq * Ny + 1;
#else
    const int i = (int)(tid / yz) + 1;
    const int rem = (int)(tid % yz);
    const int k = rem / Ny + 1 + k_off;
    const int j = rem % Ny + 1;
#endif

    // (thread-to-cell mapping identical to k_update_H_all_cpml)
    // H neighbours: _c = this cell, _xm/_ym/_zm = the previous cell along x/y/z
    const size_t id = idx3(i, j, k, Nz, Ny);
    const size_t id_xm = idx3(i - 1, j, k, Nz, Ny);
    const size_t id_zm = idx3(i, j, k - 1, Nz, Ny);
    const size_t id_ym = idx3(i, j - 1, k, Nz, Ny);

    const real_t den_ex_i = ro_load_1d(&den_ex[i]);
    const real_t den_ez_k = ro_load_1d(&den_ez[k]);
    const real_t den_ey_j = ro_load_1d(&den_ey[j]);

    const real_t hx_c  = Hx[id];
    const real_t hx_zm = Hx[id_zm];
    const real_t hx_ym = Hx[id_ym];

    const real_t hz_c  = Hz[id];
    const real_t hz_xm = Hz[id_xm];
    const real_t hz_ym = Hz[id_ym];

    const real_t hy_c  = Hy[id];
    const real_t hy_xm = Hy[id_xm];
    const real_t hy_zm = Hy[id_zm];

    // Ampere: dE/dt = (1/eps) curl H (the material tables carry eps, sigma and the dispersion); the derivatives are
    // divided by kappa (den_*), and the CPML psi terms are added to the z-derivative parts.

#ifdef FDTD_PBC_MATPACK
    const uint8_t pbc_mp = ex_mat_id[id];   // packed: Ex bits 0-1, Ey 2-3, Ez 4-5
#endif
    // Ex and Ey (tangential to the z planes) are not updated at k = 1, the outer boundary of the low-z CPML.
    if (k >= kmin) {
#ifdef FDTD_PBC_MATPACK
        const uint8_t ex_mat = pbc_mp & 3u;
#else
        const uint8_t ex_mat = ex_mat_id[id];
#endif
        const ExMaterialCoeff mx = c_ex_material_table[ex_mat];
        const real_t ex_old = Ex[id];
        // (curl H)_x = dHz/dy - dHy/dz, written as (-dHy/dz) + dHz/dy (term order: see the H kernel)
        const real_t mdHy_dz = hy_zm - hy_c;      // -dHy/dz
        const real_t dHz_dy  = hz_c - hz_ym;      //  dHz/dy
#ifdef FDTD_PBC_WVOTE
        const int pbc_wx = __any_sync(__activemask(), ex_mat == EX_MAT_DRUDE);   // any Drude lane in the warp
#else
        const int pbc_wx = 1;
#endif
        const real_t ex_psi_old = (pbc_wx && ex_mat == EX_MAT_DRUDE) ? psi_plrc_ex[id] : real_t(0.0f);

        real_t ex_new = mx.ca * ex_old +
                         mx.cb * (mdHy_dz * den_ez_k + dHz_dy * den_ey_j) +
                         mx.cc * ex_psi_old;
        if (MP && ex_mat == EX_MAT_DRUDE)   // effective poles 1..np-1
            for (int q = 1; q < c_pq_np; ++q) ex_new += mx.cc * pq_re_x[(size_t)(q - 1) * pq_n + id];

        const size_t idp1 = idx3(i, j, k, nzPML_1, Ny);                  // per-slab CPML psi index
        const size_t idp2 = idx3(i, j, k - psi2_base, nzPML_2, Ny);
        if (CPML && k <= pml1_lo) {
            psi_Exz_1[idp1] = ro_load_1d(&be_z_1[k]) * psi_Exz_1[idp1] + ro_load_1d(&ce_z_1[k]) * mdHy_dz * inv_dz;
            ex_new += mx.cb * psi_Exz_1[idp1];
        }
        if (CPML && k >= pml2_hi) {
            const int ii = ii_base - k;
            psi_Exz_2[idp2] = ro_load_1d(&be_z_2[ii]) * psi_Exz_2[idp2] + ro_load_1d(&ce_z_2[ii]) * mdHy_dz * inv_dz;
            ex_new += mx.cb * psi_Exz_2[idp2];
        }
        // TF/SF: Ex at k = inj_lo (total side) reads the scattered-field Hy at inj_lo-1 (with a plus sign in
        // mdHy_dz); add its incident part. At inj_hi, Ex reads the scattered Hy at inj_hi with a minus sign.
        if (k == inj_lo) ex_new += mx.cb * Hyinc[inj_lo_g - 1] * inv_dz;
        if (use_inj_hi && k == inj_hi) ex_new -= mx.cb * Hyinc[inj_hi_g] * inv_dz;

        PBC_STORE_E(&Ex[id], ex_new);
        if (pbc_wx && ex_mat == EX_MAT_DRUDE) {
            if (!MP) psi_plrc_ex[id] = mx.crec * ex_psi_old + (mx.dchi - mx.dxi) * ex_new + mx.dxi * ex_old;
            else pq_update(id, ex_old, ex_new, psi_plrc_ex, pq_re_x, pq_im_x, pq_n);
        }
        if (c_mirror_xy) {   // mirror: Ex (tangential E) even about the PMC planes y=0 and y=Ny
            if (j == Ny) Ex[idx3(i, Ny + 1, k, Nz, Ny)] = ex_new;
            if (j == 1)  Ex[idx3(i, 0, k, Nz, Ny)] = ex_new;
        } else {
            if (j == Ny) Ex[idx3(i, 0, k, Nz, Ny)] = ex_new;
            if (j == 1)  Ex[idx3(i, Ny + 1, k, Nz, Ny)] = ex_new;
        }

#ifdef FDTD_PBC_MATPACK
        const uint8_t ey_mat = (pbc_mp >> 2) & 3u;
#else
        const uint8_t ey_mat = ey_mat_id[id];
#endif
        const EyMaterialCoeff my = c_ey_material_table[ey_mat];
        const real_t ey_old = Ey[id];
        // (curl H)_y = dHx/dz - dHz/dx, written as (-dHz/dx) + dHx/dz
        const real_t mdHz_dx = hz_xm - hz_c;      // -dHz/dx
        const real_t dHx_dz  = hx_c - hx_zm;      //  dHx/dz
        const real_t ey_psi_old = (ey_mat == EY_MAT_DRUDE) ? psi_plrc_ey[id] : real_t(0.0f);

        real_t ey_new = my.ca * ey_old +
                         my.cb * (mdHz_dx * den_ex_i + dHx_dz * den_ez_k) +
                         my.cc * ey_psi_old;
        if (MP && ey_mat == EY_MAT_DRUDE)   // effective poles 1..np-1
            for (int q = 1; q < c_pq_np; ++q) ey_new += my.cc * pq_re_y[(size_t)(q - 1) * pq_n + id];

        if (CPML && k <= pml1_lo) {
            psi_Eyz_1[idp1] = ro_load_1d(&be_z_1[k]) * psi_Eyz_1[idp1] + ro_load_1d(&ce_z_1[k]) * dHx_dz * inv_dz;
            ey_new += my.cb * psi_Eyz_1[idp1];
        }
        if (CPML && k >= pml2_hi) {
            const int ii = ii_base - k;
            psi_Eyz_2[idp2] = ro_load_1d(&be_z_2[ii]) * psi_Eyz_2[idp2] + ro_load_1d(&ce_z_2[ii]) * dHx_dz * inv_dz;
            ey_new += my.cb * psi_Eyz_2[idp2];
        }

        // mirror: Ey = 0 on the PEC plane x=0.5 (i=1, tangential E) and on the PMC plane y=Ny (j=Ny, normal E)
        if (c_mirror_xy && (i == 1 || j == Ny)) ey_new = real_t(0);
        PBC_STORE_E(&Ey[id], ey_new);
        if (ey_mat == EY_MAT_DRUDE) {
            if (!MP) psi_plrc_ey[id] = my.crec * ey_psi_old + (my.dchi - my.dxi) * ey_new + my.dxi * ey_old;
            else pq_update(id, ey_old, ey_new, psi_plrc_ey, pq_re_y, pq_im_y, pq_n);
        }
        if (!c_mirror_xy) {   // in mirror mode the Ey ghost at i=Nx+1 stays 0 (it lies on the PEC plane x=Nx+0.5)
            if (i == Nx) Ey[idx3(0, j, k, Nz, Ny)] = ey_new;
            if (i == 1)  Ey[idx3(Nx + 1, j, k, Nz, Ny)] = ey_new;
        }
    }

#ifdef FDTD_PBC_MATPACK
    const uint8_t ez_mat = (pbc_mp >> 4) & 3u;
#else
    const uint8_t ez_mat = ez_mat_id[id];
#endif
    const EzMaterialCoeff mz = c_ez_material_table[ez_mat];
    const real_t ez_old = Ez[id];
    // (curl H)_z = dHy/dx - dHx/dy, written as dHy/dx + (-dHx/dy)
    const real_t dHy_dx  = hy_c - hy_xm;      //  dHy/dx
    const real_t mdHx_dy = hx_ym - hx_c;      // -dHx/dy
    const real_t ez_psi_old = (ez_mat == EZ_MAT_DRUDE) ? psi_plrc_ez[id] : real_t(0.0f);
    real_t ez_new = mz.ca * ez_old +
                          mz.cb * (dHy_dx * den_ex_i + mdHx_dy * den_ey_j) +
                          mz.cc * ez_psi_old;
    if (MP && ez_mat == EZ_MAT_DRUDE)   // effective poles 1..np-1
        for (int q = 1; q < c_pq_np; ++q) ez_new += mz.cc * pq_re_z[(size_t)(q - 1) * pq_n + id];
    if (c_mirror_xy && i == 1) ez_new = real_t(0);   // mirror: Ez = 0 on the PEC plane x=0.5 (i=1, tangential E)

    PBC_STORE_E(&Ez[id], ez_new);
    if (ez_mat == EZ_MAT_DRUDE) {
        if (!MP) psi_plrc_ez[id] = mz.crec * ez_psi_old + (mz.dchi - mz.dxi) * ez_new + mz.dxi * ez_old;
        else pq_update(id, ez_old, ez_new, psi_plrc_ez, pq_re_z, pq_im_z, pq_n);
    }
    if (c_mirror_xy) {   // mirror: Ez even about the PMC planes y=0, y=Ny; the x ghosts stay 0 (Ez at i=Nx+1 is on the PEC plane)
        if (j == Ny) Ez[idx3(i, Ny + 1, k, Nz, Ny)] = ez_new;
        if (j == 1)  Ez[idx3(i, 0, k, Nz, Ny)] = ez_new;
        return;
    }
    if (i == Nx) Ez[idx3(0, j, k, Nz, Ny)] = ez_new;
    if (i == 1)  Ez[idx3(Nx + 1, j, k, Nz, Ny)] = ez_new;
    if (j == Ny) Ez[idx3(i, 0, k, Nz, Ny)] = ez_new;
    if (j == 1)  Ez[idx3(i, Ny + 1, k, Nz, Ny)] = ez_new;
}




// Single-frequency field monitor (--field-monitor-enabled 1) on the y-z plane i = i_fixed (graph mode: phase
// taken from a table indexed by the device-side step counter). Each map is the running DFT at one frequency,
//     F(j, k) = sum_n F^n(i_fixed, j, k) exp(-i w dt (n - 1)),   n = 1 .. steps actually run,
// with w the grid frequency nearest --field-monitor-freq-thz (default: mid-band); the files hold |F| (no dt factor,
// no normalisation). Components (frame: light along +z, incident E along x, incident H along +y):
//     yz_field_Ex.csv  Ex, co-polarised E        (this kernel, called with the Ex array)
//     yz_field_Ey.csv  Ey, cross-polarised E     (zero in the incident plane wave; only what the structure adds)
//     yz_field_Hy.csv  Hy, co-polarised H        (k_accumulate_hy_yz_singlefreq*)
// The ey kernels only sample the array they are given at (i_fixed, j, k); the Ex map uses them unchanged.
// Lineage: the Ey/Hy pair is the original (Ez, Hz) pair of the frame with light along y, renamed twice
// (CHANGELOG, coordinates); Ey was the cross-polarised E from the start, not a mislabelled Ex.
__global__ void k_accumulate_ey_yz_singlefreq_graph(
    cfloat *Ey_c, const cfloat *__restrict__ phase_table, const int *__restrict__ step_dev,
    const real_t *Ey, int i_fixed, int Nz, int Ny) {
    const cfloat ph = phase_table[*step_dev - 1];
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total = Nz * Ny;
    if (tid >= total) return;
    int k = tid / Ny + 1;
    int j = tid % Ny + 1;
    Ey_c[(k - 1) * Ny + (j - 1)] += cfloat(Ey[idx3(i_fixed, j, k, Nz, Ny)], real_t(0)) * ph;
}

__global__ void k_accumulate_hy_yz_singlefreq_graph(
    cfloat *Hy_c, const cfloat *__restrict__ phase_table, const int *__restrict__ step_dev,
    const real_t *Hy, int i_fixed, int Nz, int Ny) {
    const cfloat ph = phase_table[*step_dev - 1];
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total = Nz * Ny;
    if (tid >= total) return;
    int k = tid / Ny + 1;
    int j = tid % Ny + 1;
    Hy_c[(k - 1) * Ny + (j - 1)] += cfloat(Hy[idx3(i_fixed, j, k, Nz, Ny)], real_t(0)) * ph;
}


struct Config {
    std::string case_name = "adm_case";
    double radius_um = 1.6;
    double height_um = 2.4;
    double period_um = 7.0;
    double n_cm3 = 6.0e17;
    double eps_inf = 11.68;
    double wp = 0.0;
    double gamma = 0.0;
    double fmin_thz = 20.0;
    double fmax_thz = 40.0;
    int nfreq = 500;
    double dx_nm = 40.0;
    double dz_nm = 40.0;
    double dy_nm = 40.0;
    int nx = 0;
    int nz = 0;
    int ny = 0;
    int pml_thickness = 12;
    int src_from_pml = 4;
    int src_to_mon = 3;
    int mon_to_obj = 4;
    int field_monitor_enabled = 0;
    double field_monitor_freq_thz = -1.0;
    int field_monitor_i = -1;
    int nmax = 0;
    int auto_stop_enabled = 1;
    int nmin_auto = -1;
    int check_every = 100;
    int stable_required = 5;
    double spec_tol = 5.0e-4;
    double field_tol = 1.0e-5;
    std::string output_dir = "output/adm_case";
    // Substrate layout (--layout substrate); the default layout ignores these
    std::string layout = "default";
    double n_glass = 1.52, n_particle = 1.546, sigma_particle = 0.0;   // sigma_particle: particle conductivity (S/m)
    int mirror = 0;   // 1 = PEC/PMC mirror planes instead of x/y periodicity
    std::string particles_file = "none";
    int air_top = 30, glass_mon = 15, glass_tail = 15, src_gap = 6;   // layout gaps in cells along z
    // DFT planes: wavelength range and count, sampling stride in steps
    double dft_lmin_nm = 350.0, dft_lmax_nm = 1100.0; int dft_nl = 31, dft_stride = 2;
    int checkpoint_every = 5000;   // write intermediate substrate_flux files every N steps
    double map_lambda_nm = 550.0; int map_enabled = 1;   // |E|^2 map on one y-z plane (fixed x)
    std::string disp = "ccpr";            // dispersion: ccpr (default) | plrc
    std::string material_json = "none";   // material JSON in the open-space format (drude or pole_residue)
    int force_mp = 0;                     // test: run the multi-pole kernel path for a single-pole material
    // Graded z (steps NU1/NU2, default layout only): fine spacing dz_fine_nm on the object and z_fine_pad fine
    // cells on each side of it, geometric ramps (neighbour ratio <= z_grading_ratio <= 1.2) up to --dz-nm. 0 = off.
    double dz_fine_nm = 0.0;
    double z_grading_ratio = 1.2;
    int z_fine_pad = 2;
    std::string structure = "none";       // --structure FILE
    bool require_z_interface_alignment = false;
    bool anchor_z = false;
    bool explicit_z_interface_axis = false;
};

struct GeometryDerived {
    int Nx = 0, Nz = 0, Ny = 0;
    int k_src = 0, k_ref = 0, k_obj_lo = 0, k_obj_hi = 0, k_trn = 0;
    double dx = 0.0, dz = 0.0, dy = 0.0;       // dz: the uniform z spacing (on a graded axis: of its uniform parts)
    double period = 0.0, radius = 0.0, half_height = 0.0;
    double x0 = 0.0, z0 = 0.0, y0 = 0.0;
    fdtd::GridAxis zax;                        // z spacing per index (grid_axis.hpp); uniform: every entry == dz
    double zc = 0.0;                           // graded axis only: object centre along z (m, on the zE/zH scale)
};

static std::string get_flag(int argc, char **argv, const std::string &name, const std::string &def="") {
    for (int i = 1; i < argc - 1; ++i) if (std::string(argv[i]) == name) return argv[i + 1];
    return def;
}
static bool has_flag(int argc, char **argv, const std::string &name) {
    for (int i = 1; i < argc; ++i) if (std::string(argv[i]) == name) return true;
    return false;
}
static double to_double(const std::string &s, double def = 0.0) { return s.empty() ? def : std::atof(s.c_str()); }
static int to_int(const std::string &s, int def = 0) { return s.empty() ? def : std::atoi(s.c_str()); }

// Every option of this scene takes exactly one value. A misspelt or unknown option is an error: silently keeping a
// default would run a different problem from the one asked for.
static void check_cli(int argc, char **argv) {
    static const char* const known[] = {
        "--air-top", "--auto-stop-enabled", "--case-name", "--check-every", "--checkpoint-every", "--dft-lmax-nm",
        "--dft-lmin-nm", "--dft-nl", "--dft-stride", "--disp", "--dy-nm", "--dx-nm", "--dz-fine-nm", "--dz-nm", "--eps-inf",
        "--field-monitor-enabled", "--field-monitor-freq-thz", "--field-monitor-i", "--field-tol", "--fmax-thz",
        "--fmin-thz", "--force-mp", "--gamma", "--structure", "--glass-mon", "--glass-tail", "--height-um", "--layout",
        "--map-enabled", "--map-lambda-nm", "--material-json", "--mirror", "--mon-to-obj", "--n-cm3", "--n-glass",
        "--n-particle", "--nfreq", "--nmax", "--nmin-auto", "--ny", "--nx", "--nz", "--output-dir",
        "--particles-file", "--period-um", "--pml-thickness", "--radius-um", "--require-z-interface-alignment", "--z-interface-axis",
        "--sigma-particle", "--spec-tol",
        "--src-from-pml", "--src-gap", "--src-to-mon", "--stable-required", "--wp", "--z-fine-pad", "--z-grading-ratio"
    };
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a.rfind("--", 0) != 0) throw std::runtime_error("--scene pbc: unexpected argument '" + a + "' (options are --name value)");
        bool ok = false;
        for (const char* k : known) if (a == k) { ok = true; break; }
        if (!ok) throw std::runtime_error("--scene pbc: unknown option " + a);
        if (i + 1 >= argc || std::string(argv[i + 1]).rfind("--", 0) == 0)
            throw std::runtime_error("--scene pbc: option " + a + " needs a value");
        ++i;
    }
}

static void parse_cli(int argc, char **argv, Config &cfg) {
    check_cli(argc, argv);
    cfg.case_name = get_flag(argc, argv, "--case-name", cfg.case_name);
    cfg.radius_um = to_double(get_flag(argc, argv, "--radius-um", "1.6"), 1.6);
    cfg.height_um = to_double(get_flag(argc, argv, "--height-um", "2.4"), 2.4);
    cfg.period_um = to_double(get_flag(argc, argv, "--period-um", "7.0"), 7.0);
    cfg.n_cm3 = to_double(get_flag(argc, argv, "--n-cm3", "6e17"), 6.0e17);
    cfg.eps_inf = to_double(get_flag(argc, argv, "--eps-inf", "11.68"), 11.68);
    cfg.wp = to_double(get_flag(argc, argv, "--wp", "0"), 0.0);
    cfg.gamma = to_double(get_flag(argc, argv, "--gamma", "0"), 0.0);
    cfg.fmin_thz = to_double(get_flag(argc, argv, "--fmin-thz", "20"), 20.0);
    cfg.fmax_thz = to_double(get_flag(argc, argv, "--fmax-thz", "40"), 40.0);
    cfg.nfreq = to_int(get_flag(argc, argv, "--nfreq", "500"), 500);
    cfg.dx_nm = to_double(get_flag(argc, argv, "--dx-nm", "40"), 40.0);
    cfg.dz_nm = to_double(get_flag(argc, argv, "--dz-nm", "40"), 40.0);
    cfg.dy_nm = to_double(get_flag(argc, argv, "--dy-nm", "40"), 40.0);
    cfg.nx = to_int(get_flag(argc, argv, "--nx", "0"), 0);
    cfg.nz = to_int(get_flag(argc, argv, "--nz", "0"), 0);
    cfg.ny = to_int(get_flag(argc, argv, "--ny", "0"), 0);
    cfg.pml_thickness = to_int(get_flag(argc, argv, "--pml-thickness", "12"), 12);
    cfg.src_from_pml = to_int(get_flag(argc, argv, "--src-from-pml", "4"), 4);
    cfg.src_to_mon = to_int(get_flag(argc, argv, "--src-to-mon", "3"), 3);
    cfg.mon_to_obj = to_int(get_flag(argc, argv, "--mon-to-obj", "4"), 4);
    cfg.field_monitor_enabled = to_int(get_flag(argc, argv, "--field-monitor-enabled", "0"), 0);
    cfg.field_monitor_freq_thz = to_double(get_flag(argc, argv, "--field-monitor-freq-thz", "-1"), -1.0);
    cfg.field_monitor_i = to_int(get_flag(argc, argv, "--field-monitor-i", "-1"), -1);
    cfg.nmax = to_int(get_flag(argc, argv, "--nmax", "0"), 0);
    cfg.auto_stop_enabled = to_int(get_flag(argc, argv, "--auto-stop-enabled", "1"), 1);
    cfg.nmin_auto = to_int(get_flag(argc, argv, "--nmin-auto", "-1"), -1);
    cfg.check_every = to_int(get_flag(argc, argv, "--check-every", "100"), 100);
    cfg.stable_required = to_int(get_flag(argc, argv, "--stable-required", "5"), 5);
    cfg.spec_tol = to_double(get_flag(argc, argv, "--spec-tol", "5e-4"), 5.0e-4);
    cfg.field_tol = to_double(get_flag(argc, argv, "--field-tol", "1e-5"), 1.0e-5);
    cfg.output_dir = get_flag(argc, argv, "--output-dir", cfg.output_dir);
    cfg.layout = get_flag(argc, argv, "--layout", "default");
    if (cfg.layout != "default" && cfg.layout != "substrate")
        throw std::runtime_error("--layout accepts default or substrate, got " + cfg.layout);
    cfg.n_glass = to_double(get_flag(argc, argv, "--n-glass", "1.52"), 1.52);
    cfg.n_particle = to_double(get_flag(argc, argv, "--n-particle", "1.546"), 1.546);
    cfg.sigma_particle = to_double(get_flag(argc, argv, "--sigma-particle", "0"), 0.0);
    cfg.mirror = to_int(get_flag(argc, argv, "--mirror", "0"), 0);
    if (cfg.mirror && cfg.layout != "substrate")   // mirror planes are only defined for the substrate layout
        throw std::runtime_error("--mirror 1 requires --layout substrate (normal incidence, mirror-symmetric particles)");
    cfg.particles_file = get_flag(argc, argv, "--particles-file", "none");
    cfg.air_top = to_int(get_flag(argc, argv, "--air-top", "30"), 30);
    cfg.glass_mon = to_int(get_flag(argc, argv, "--glass-mon", "15"), 15);
    cfg.glass_tail = to_int(get_flag(argc, argv, "--glass-tail", "15"), 15);
    cfg.src_gap = to_int(get_flag(argc, argv, "--src-gap", "6"), 6);
    cfg.dft_lmin_nm = to_double(get_flag(argc, argv, "--dft-lmin-nm", "350"), 350.0);
    cfg.dft_lmax_nm = to_double(get_flag(argc, argv, "--dft-lmax-nm", "1100"), 1100.0);
    cfg.dft_nl = to_int(get_flag(argc, argv, "--dft-nl", "31"), 31);
    cfg.dft_stride = to_int(get_flag(argc, argv, "--dft-stride", "2"), 2);
    cfg.checkpoint_every = to_int(get_flag(argc, argv, "--checkpoint-every", "5000"), 5000);
    cfg.map_lambda_nm = to_double(get_flag(argc, argv, "--map-lambda-nm", "550"), 550.0);
    cfg.map_enabled = to_int(get_flag(argc, argv, "--map-enabled", "1"), 1);
    cfg.disp = get_flag(argc, argv, "--disp", "ccpr");
    if (cfg.disp != "ccpr" && cfg.disp != "plrc") throw std::runtime_error("--disp accepts ccpr or plrc, got " + cfg.disp);
    cfg.material_json = get_flag(argc, argv, "--material-json", "none");
    cfg.force_mp = to_int(get_flag(argc, argv, "--force-mp", "0"), 0);
    if (cfg.disp == "plrc" && (cfg.material_json != "none" || cfg.force_mp))
        throw std::runtime_error("--disp plrc supports only the built-in Drude (no --material-json, no --force-mp)");
    if (!has_flag(argc, argv, "--output-dir")) cfg.output_dir = "output/" + cfg.case_name;
    cfg.structure = get_flag(argc, argv, "--structure", "none");
    if (cfg.structure != "none") {   // default layout or substrate layout (objects on the glass)
        if (cfg.layout != "default" && cfg.layout != "substrate")   // explicit allowlist
            throw std::runtime_error("--structure supports the default or the substrate layout only (not --layout " + cfg.layout + ")");
        if (cfg.layout == "substrate")   // --layout substrate --structure: objects only, on the glass
            for (const char *f : {"--particles-file", "--mirror", "--n-particle", "--sigma-particle"})
                if (has_flag(argc, argv, f)) throw std::runtime_error(std::string("--layout substrate --structure refuses ") + f);
        if (cfg.layout == "substrate" && has_flag(argc, argv, "--dz-fine-nm"))
            throw std::runtime_error("z grading (--dz-fine-nm) is implemented for the default layout only");
        if (has_flag(argc, argv, "--radius-um"))
            throw std::runtime_error("--radius-um describes the built-in cylinder; with --structure the objects come from the file");
        if (std::getenv("FDTD_GEOM_AUDIT")) throw std::runtime_error("the geometry audit (FDTD_GEOM_AUDIT) is not implemented with --structure");
    }
    const std::string interface_axis = get_flag(argc, argv, "--z-interface-axis", "legacy");
    if (interface_axis != "legacy" && interface_axis != "anchored")
        throw std::runtime_error("--z-interface-axis accepts anchored or legacy, got " + interface_axis);
    cfg.anchor_z = interface_axis == "anchored";
    cfg.explicit_z_interface_axis = has_flag(argc, argv, "--z-interface-axis");
    const std::string alignment = get_flag(argc, argv, "--require-z-interface-alignment", "0");
    if (alignment != "0" && alignment != "1")
        throw std::runtime_error("--require-z-interface-alignment must be 0 or 1");
    cfg.require_z_interface_alignment = alignment == "1";
    if (cfg.require_z_interface_alignment && (cfg.layout != "default" || cfg.structure == "none"))
        throw std::runtime_error("--require-z-interface-alignment 1 needs --structure in the default layout");
    cfg.dz_fine_nm = to_double(get_flag(argc, argv, "--dz-fine-nm", "0"), 0.0);
    cfg.z_grading_ratio = to_double(get_flag(argc, argv, "--z-grading-ratio", "1.2"), 1.2);
    cfg.z_fine_pad = to_int(get_flag(argc, argv, "--z-fine-pad", "2"), 2);
    const bool grading_opts = has_flag(argc, argv, "--z-grading-ratio") || has_flag(argc, argv, "--z-fine-pad");
    if (cfg.dz_fine_nm < 0.0) throw std::runtime_error("--dz-fine-nm must be > 0 (or 0 = uniform z)");
    if (cfg.dz_fine_nm == 0.0 && grading_opts)
        throw std::runtime_error("--z-grading-ratio / --z-fine-pad need --dz-fine-nm (z grading is off without it)");
    if (cfg.dz_fine_nm > 0.0) {   // what z grading does not support (yet) is refused, never silently run uniform
        if (cfg.layout != "default") throw std::runtime_error("z grading (--dz-fine-nm) is implemented for the default layout only, not --layout " + cfg.layout);
        if (cfg.mirror) throw std::runtime_error("z grading (--dz-fine-nm) is not implemented with --mirror");
        if (cfg.z_fine_pad < 0) throw std::runtime_error("--z-fine-pad must be >= 0");
        if (std::getenv("FDTD_GEOM_AUDIT")) throw std::runtime_error("the geometry audit (FDTD_GEOM_AUDIT) works in uniform cell units; it is not implemented for a graded z axis");
    }
}

struct SubParticle { double x, y, r; };   // in-plane centre x, y (m, from the cell origin), radius (m)
// Substrate layout: z plane indices, glass surface z_surf (m) and the largest particle radius (m).
struct SubLayout { int k_R = 0, k_src = 0, k_ref = 0, k_ptop = 0, k_surf = 0, k_T = 0; double z_surf = 0; double rmax = 0; };
static std::vector<SubParticle> g_sub_particles;
static SubLayout g_sub;
static int g_sub_mirror = 0;   // copy of cfg.mirror for sub_material()

static void sub_read_particles(const Config &cfg) {
    g_sub_particles.clear();
    if (cfg.particles_file == "none") return;
    std::ifstream f(cfg.particles_file);
    if (!f) throw std::runtime_error("cannot open --particles-file " + cfg.particles_file);
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream is(line);
        double x, y, d;                              // one particle per line: x_um y_um diameter_um (core frame)
        if (!(is >> x >> y >> d)) continue;
        g_sub_particles.push_back({x * 1e-6, y * 1e-6, 0.5 * d * 1e-6});
    }
}

// Graded z (default layout, --dz-fine-nm). Along z, in primal intervals dH[k] (between E nodes k and k+1):
//   coarse dz: PML | src_from_pml | k_src (TF/SF) | src_to_mon | k_ref | mon_to_obj   (as in the uniform layout)
//   ramp down (m cells, dz_fine * r^m .. dz_fine * r) | F + 1 fine intervals: pad | object | pad fine E nodes
//   ramp up (m cells) | coarse dz: mon_to_obj | k_trn | src_to_mon + 8 | PML
// The ramps are inserted, so every coarse gap keeps its cell count (and its physical length). The CPML, the TF/SF
// plane, both monitor planes and the whole 1-D line outside the ramps stay on the coarse spacing; the guards below
// refuse any axis where that does not hold (so the scalar inv_dz of the CPML psi terms and of the TF/SF correction,
// and the plain H average of the monitors, stay exact).
static std::vector<fdtd::AxisGuard> pbc_z_guards(const Config &cfg, const GeometryDerived &g) {
    const int P = cfg.pml_thickness;
    return {
        {"CPML (low z)", 0, P}, {"CPML (high z)", g.Nz + 1 - P, g.Nz + 1},
        {"TF/SF plane", g.k_src - 2, g.k_src + 1},
        {"reflection monitor", g.k_ref - 2, g.k_ref + 1}, {"transmission monitor", g.k_trn - 2, g.k_trn + 1},
        {"region between the low CPML and the reflection monitor (1-D line, source)", 0, g.k_ref + 1},
        {"region between the transmission monitor and the high CPML", g.k_trn - 2, g.Nz + 1}};
}

static void derive_graded_z(const Config &cfg, GeometryDerived &g) {
    const double h = cfg.dz_fine_nm * 1.0e-9;
    const std::vector<double> s = fdtd::grading_ramp(h, g.dz, cfg.z_grading_ratio);
    const int m = int(s.size()), p = cfg.z_fine_pad, P = cfg.pml_thickness;
    const int obj_cells = std::max(1, int(std::ceil((2.0 * g.half_height) / h)));
    g.k_src = P + cfg.src_from_pml;
    g.k_ref = g.k_src + cfg.src_to_mon;
    const int a = g.k_ref + cfg.mon_to_obj;              // first interval of the down ramp
    const int F = 2 * p + obj_cells;                     // fine E nodes a+m+1 .. a+m+F
    g.k_obj_lo = a + m + 1 + p;
    g.k_obj_hi = g.k_obj_lo + obj_cells - 1;
    const int e = a + 2 * m + F + 1;                     // first coarse interval after the up ramp
    g.k_trn = e + cfg.mon_to_obj;
    const int nz_req = g.k_trn + cfg.src_to_mon + 8 + P;
    g.Nz = (cfg.nz > 0) ? std::max(cfg.nz, nz_req) : nz_req;
    if (g.k_trn >= g.Nz - P - 1) {
        std::fprintf(stderr, "Invalid layout: transmission monitor collides with lower PML.\n");
        throw std::runtime_error("geometry derivation failed (see the messages above)");
    }
    std::vector<double> dH = fdtd::graded_block_primal(g.Nz, a, F, h, g.dz, s);
    // Test hook for a reverse test (never set in production): move the graded block to the start of the axis, into
    // the low CPML; the guards below must refuse it.
    if (std::getenv("FDTD_NU_BUG_CPML")) std::rotate(dH.begin() + 1, dH.begin() + a, dH.begin() + g.Nz + 1);
    g.zax = fdtd::make_axis_from_primal(dH, g.dz);
    const std::string bad = fdtd::check_axis_guards(g.zax, pbc_z_guards(cfg, g));
    if (!bad.empty()) throw std::runtime_error(bad + "; increase --mon-to-obj or reduce --z-fine-pad");
    if (!(g.zax.max_ratio() <= cfg.z_grading_ratio * (1.0 + 1e-9)))
        throw std::runtime_error("z grading: internal error, neighbour ratio above --z-grading-ratio");
    g.zc = 0.5 * (g.zax.zH[g.k_obj_lo - 1] + g.zax.zH[g.k_obj_hi]);
    g.x0 = 0.5 * double(g.Nx);
    g.y0 = 0.5 * double(g.Ny);
    g.z0 = 0.5 * double(g.k_obj_lo + g.k_obj_hi - 1);   // not used by the graded fill (it uses zc)
}

// ---- --layout substrate --structure FILE ----
static bool g_sub_structure_on = false;
static fdtd::structure::Structure g_sub_structure;
static fdtd::Geometry g_sub_structure_geom;
static std::vector<char> g_sub_structure_fold;
static double g_sub_structure_eps = 1.0;

// Validate every object's material and vertical bounds, including objects
// subsequently hidden by another object. Constant epsilon is relative epsilon.
static void sub_structure_validate(
    const fdtd::structure::Structure &s,
    double H,
    std::vector<unsigned char> &ids,
    double &eps)
{
    if (!std::isfinite(H) || !(H > 0.0))
        throw std::runtime_error(
            "--layout substrate --structure requires finite --height-um > 0");

    ids.assign(s.materials.size(), 0);
    bool have_eps = false;
    eps = 1.0;  // Unused row 3 for an empty structure.

    for (const auto &o : s.objects) {
        if (o.mat < 0 || size_t(o.mat) >= s.materials.size())
            throw std::runtime_error(
                "substrate structure object \"" + o.name +
                "\" has an invalid material index");

        double lo[3], hi[3];
        o.bbox(lo, hi);
        const double zl = s.m(lo[2]), zh = s.m(hi[2]);
        if (!std::isfinite(zl) || !std::isfinite(zh) ||
            zl > zh || zl < 0.0 || zh > H) {
            char b[512];
            std::snprintf(
                b, sizeof b,
                "substrate structure object \"%s\": z_lo=%.17g nm, "
                "z_hi=%.17g nm; required 0 <= z_lo <= z_hi <= "
                "H=%.17g nm (--height-um), measured above glass",
                o.name.c_str(), zl * 1e9, zh * 1e9, H * 1e9);
            throw std::runtime_error(b);
        }

        const auto &M = s.materials[size_t(o.mat)];
        if (M.kind == fdtd::structure::Material::File || M.dispersive())
            throw std::runtime_error(
                "substrate structure object \"" + o.name +
                "\", material \"" + M.name +
                "\": only constant eps is supported; Drude/file material refused");

        // Vacuum is the constant relative permittivity 1. It counts toward
        // the one-distinct-epsilon limit, rather than providing a second
        // material through an implicit exception.
        const double e =
            M.kind == fdtd::structure::Material::Vacuum ? 1.0 : M.eps;
        if (!std::isfinite(e) || !(e > 0.0))
            throw std::runtime_error(
                "substrate structure material \"" + M.name +
                "\": constant eps must be finite and positive");

        if (have_eps && e != eps) {
            char b[512];
            std::snprintf(
                b, sizeof b,
                "substrate structure material \"%s\": eps=%.17g conflicts "
                "with eps=%.17g; at most one distinct constant eps is supported",
                M.name.c_str(), e, eps);
            throw std::runtime_error(b);
        }
        eps = e;
        have_eps = true;
        ids[size_t(o.mat)] = 3;
    }
}

// Use exactly the default structure path's edge criterion and tolerance.
static void sub_structure_make_fold(
    const fdtd::structure::Structure &s,
    const GeometryDerived &g,
    std::vector<char> &fold)
{
    const double Lx = g.Nx * g.dx, Ly = g.Ny * g.dy;
    const double H = 2.0 * g.half_height;
    const double tol = 1e-12 * std::max(Lx, std::max(Ly, H));
    fold.assign(s.objects.size(), 0);
    for (size_t q = 0; q < s.objects.size(); ++q) {
        double lo[3], hi[3];
        s.objects[q].bbox(lo, hi);
        const double xl = s.m(lo[0]), xh = s.m(hi[0]);
        const double yl = s.m(lo[1]), yh = s.m(hi[1]);
        if (xl < -0.5 * Lx + tol || xh > 0.5 * Lx - tol ||
            yl < -0.5 * Ly + tol || yh > 0.5 * Ly - tol)
            fold[q] = 1;
    }
}

static uint8_t sub_structure_sample(
    const fdtd::Geometry &geom,
    const std::vector<char> &fold,
    const GeometryDerived &g,
    double x, double z, double y)
{
    const double Lx = g.Nx * g.dx, Ly = g.Ny * g.dy;
    const double z_surf = (double(g.k_obj_hi) - 0.25) * g.dz;

    // Glass owns the surface itself, including contact points.
    if (z >= z_surf) return 2;

    const double x_c = x - Lx / 2.0;
    const double y_c = y - Ly / 2.0;
    const double z_up = z_surf - z;
    uint8_t m = EX_MAT_AIR;
    for (size_t q = 0; q < geom.shapes.size(); ++q) {
        const fdtd::Shape &sh = *geom.shapes[q];
        bool in = sh.inside(x_c, z_up, y_c);
        if (!in && fold[q])
            for (int a = -1; a <= 1 && !in; ++a)
                for (int b = -1; b <= 1 && !in; ++b)
                    if (a || b)
                        in = sh.inside(
                            x_c + a * Lx, z_up, y_c + b * Ly);
        if (in) m = sh.material;  // Later objects win.
    }
    return m;
}

static void sub_structure_prepare(const Config &cfg)
{
    g_sub_structure_on = false;
    std::string err;
    if (!fdtd::structure::load(cfg.structure, g_sub_structure, err))
        throw std::runtime_error("structure file " + err);

    std::vector<unsigned char> ids;
    sub_structure_validate(
        g_sub_structure, cfg.height_um * 1e-6,
        ids, g_sub_structure_eps);

    g_sub_structure_geom.shapes.clear();
    g_sub_structure_geom.background = EX_MAT_AIR;
    fdtd::structure::add_to_geometry(
        g_sub_structure, ids, g_sub_structure_geom);
    if (g_sub_structure_geom.shapes.size() != g_sub_structure.objects.size())
        throw std::runtime_error(
            "substrate structure: expected one Geometry shape per object");

    fdtd::structure::print(g_sub_structure, stdout);
    g_sub_structure_on = true;
}

// Host-only unit-test hook; g must describe a derived substrate layout.
// Does not depend on or modify production globals.
static uint8_t sub_structure_material_at(
    const fdtd::structure::Structure &s,
    const GeometryDerived &g,
    double x, double z, double y)
{
    std::vector<unsigned char> ids;
    double eps;
    sub_structure_validate(s, 2.0 * g.half_height, ids, eps);
    std::vector<char> fold;
    sub_structure_make_fold(s, g, fold);
    fdtd::Geometry geom;
    geom.background = EX_MAT_AIR;
    fdtd::structure::add_to_geometry(s, ids, geom);
    if (geom.shapes.size() != s.objects.size())
        throw std::runtime_error(
            "substrate structure: expected one Geometry shape per object");
    return sub_structure_sample(geom, fold, g, x, z, y);
}

// Call with the final selected device list before any solver allocation.
static void sub_structure_check_devices(
    const Config &cfg, size_t device_count)
{
    if (cfg.layout == "substrate" && cfg.structure != "none" &&
        device_count != 1)
        throw std::runtime_error(
            "--layout substrate --structure requires exactly one device; got " +
            std::to_string(device_count));
}


static GeometryDerived derive_geometry(const Config &cfg) {
    GeometryDerived g{};
    g.dx = cfg.dx_nm * 1.0e-9;
    g.dz = cfg.dz_nm * 1.0e-9;
    g.dy = cfg.dy_nm * 1.0e-9;
    g.period = cfg.period_um * 1.0e-6;
    g.radius = cfg.radius_um * 1.0e-6;
    g.half_height = 0.5 * cfg.height_um * 1.0e-6;

    g.Nx = (cfg.nx > 0) ? cfg.nx : std::max(8, int(std::round(g.period / g.dx)));
    g.Ny = (cfg.ny > 0) ? cfg.ny : std::max(8, int(std::round(g.period / g.dy)));
    if (cfg.dz_fine_nm > 0.0) { derive_graded_z(cfg, g); return g; }

    // Default layout along z (cells): PML | src_from_pml | k_src (TF/SF) | src_to_mon | k_ref | mon_to_obj
    // | cylinder k_obj_lo..k_obj_hi | mon_to_obj | k_trn | ... | PML. Nz is at least nz_req.
    int obj_cells = std::max(1, int(std::ceil((2.0 * g.half_height) / g.dz)));
    int nz_req = 2 * cfg.pml_thickness + cfg.src_from_pml + cfg.src_to_mon + cfg.mon_to_obj + obj_cells + cfg.mon_to_obj + cfg.src_to_mon + 8;
    g.Nz = (cfg.nz > 0) ? std::max(cfg.nz, nz_req) : nz_req;

    g.k_src = cfg.pml_thickness + cfg.src_from_pml;
    g.k_ref = g.k_src + cfg.src_to_mon;
    g.k_obj_lo = g.k_ref + cfg.mon_to_obj + 1;
    g.k_obj_hi = g.k_obj_lo + obj_cells - 1;
    g.k_trn = g.k_obj_hi + cfg.mon_to_obj;

    if (g.k_trn >= g.Nz - cfg.pml_thickness - 1) {
        std::fprintf(stderr, "Invalid layout: transmission monitor collides with lower PML.\n");
        throw std::runtime_error("geometry derivation failed (see the messages above)");
    }

    // cylinder centre in cell units
    g.x0 = 0.5 * double(g.Nx);
    g.y0 = 0.5 * double(g.Ny);
    g.z0 = 0.5 * double(g.k_obj_lo + g.k_obj_hi - 1);

    if (cfg.layout != "substrate") { g.zax = fdtd::make_uniform_axis(g.Nz, g.dz); return g; }
    // ---- Substrate layout: replaces the z layout above ----
    //   low-k PML | k_R (scattered-field region, pure reflection) | k_src (TF/SF plane) | k_ref (incident ref)
    //   | air gap | particles resting on glass | k_surf glass surface | k_T (in glass) | glass tail
    //   | high-k PML (glass)
    sub_read_particles(cfg);
    g_sub_mirror = cfg.mirror;
    const bool structure_on = cfg.structure != "none";
    if (structure_on && !g_sub_structure_on)
        throw std::runtime_error(
            "substrate structure: preparation must precede geometry derivation");

    double rmax = 0.0;
    for (auto &p : g_sub_particles) rmax = std::max(rmax, p.r);
    const int P = cfg.pml_thickness;
    SubLayout L;
    L.rmax = rmax;
    L.k_R = P + cfg.src_gap;
    L.k_src = L.k_R + cfg.src_gap;
    L.k_ref = L.k_src + 4;
    L.k_ptop = L.k_ref + cfg.air_top;
    L.k_surf = L.k_ptop + int(std::ceil(
        structure_on ? (2.0 * g.half_height) / g.dz
                     : 2.0 * rmax / g.dz));
    L.k_T = L.k_surf + cfg.glass_mon;
    g.Nz = L.k_T + cfg.glass_tail + P;
    L.z_surf = (double(L.k_surf) - 0.25) * g.dz;
    g_sub = L;
    g.k_src = L.k_src;
    g.k_ref = L.k_ref;
    g.k_trn = L.k_T;
    g.k_obj_lo = L.k_ptop;
    g.k_obj_hi = L.k_surf;
    if (structure_on) {
        sub_structure_make_fold(g_sub_structure, g, g_sub_structure_fold);
        size_t nf = 0;
        for (char f : g_sub_structure_fold) if (f) ++nf;
        std::printf(
            "[substrate] structure=%s objects=%zu eps(row 3)=%.17g "
            "H=%.17g nm folded=%zu; x/y from cell centre, z above glass\n",
            cfg.structure.c_str(), g_sub_structure.objects.size(),
            g_sub_structure_eps, 2.0 * g.half_height * 1e9, nf);
    }
    g.zax = fdtd::make_uniform_axis(g.Nz, g.dz);
    return g;
}

// Material id at a sample point (x, y in-plane from the cell origin, z along the propagation axis), in metres:
// 3 = particle (sphere touching the glass surface from above), 2 = glass (z >= z_surf), 0 = air.
static inline uint8_t sub_material(
    double x, double z, double y, const GeometryDerived &g)
{
    if (g_sub_structure_on)
        return sub_structure_sample(
            g_sub_structure_geom, g_sub_structure_fold, g, x, z, y);

    const double Lx = g.Nx * g.dx, Ly = g.Ny * g.dy;
    for (const auto &p : g_sub_particles) {
        const double zc = g_sub.z_surf - p.r;
        const double dz_ = z - zc;
        if (std::fabs(dz_) > p.r) continue;
        double dx_ = x - p.x, dy_ = y - p.y;
        if (!g_sub_mirror) {
            dx_ -= Lx * std::round(dx_ / Lx);
            dy_ -= Ly * std::round(dy_ / Ly);
        }
        if (dx_ * dx_ + dz_ * dz_ + dy_ * dy_ <= p.r * p.r)
            return 3;
    }
    return (z >= g_sub.z_surf) ? 2 : 0;
}

// Default-layout Drude parameters from the carrier density (used when --wp / --gamma are not given):
// empirical electron mobility of silicon vs density (Caughey-Thomas form), effective mass 0.26 m_e.
static double electron_mobility_silicon_cm2_vs(double n_cm3) {
    const double mu_min = 52.2;
    const double mu_max = 1417.0;
    const double n_ref = 9.68e16;
    const double alpha = 0.68;
    return mu_min + (mu_max - mu_min) / (1.0 + std::pow(std::max(n_cm3, 1.0) / n_ref, alpha));
}

static void derive_drude_from_density(const Config &cfg, double &wp, double &gamma, double &tau_s, double &mu_cm2_vs) {
    const double qe = 1.602176634e-19;
    const double epso = 8.854187817e-12;
    const double me = 9.1093837015e-31;
    const double mstar_ratio = 0.26;
    const double mstar = mstar_ratio * me;
    const double n_m3 = cfg.n_cm3 * 1.0e6;
    mu_cm2_vs = electron_mobility_silicon_cm2_vs(cfg.n_cm3);
    const double mu_m2_vs = mu_cm2_vs * 1.0e-4;
    tau_s = mu_m2_vs * mstar / qe;
    gamma = 1.0 / std::max(tau_s, 1.0e-30);
    wp = std::sqrt(n_m3 * qe * qe / (epso * mstar));
}

// point_in_cylinder is used only by the FDTD_U3B_CROSSCHECK build, which checks sample by sample that
// fdtd::CylinderShape (geometry.hpp) classifies every point exactly like this reference test.
// The cylinder axis is along z: x^2 + y^2 <= r^2 and |z| <= h/2.
static_assert((int)EX_MAT_AIR == 0 && (int)EZ_MAT_AIR == 0 && (int)EY_MAT_AIR == 0,
              "the shared geometry layer's background material is 0");
static inline bool point_in_cylinder(double x, double z, double y, const GeometryDerived &g) {
    return (x * x + y * y <= g.radius * g.radius) && (std::fabs(z) <= g.half_height);
}

// E-update coefficients for a lossless dielectric (no dispersion term).
static inline void assign_dielectric_coeff(real_t &ca, real_t &cb, real_t &cc, real_t &space, double dt, double epso, double epsr) {
    ca = 1.0;
    cb = (dt / epso) / epsr;
    cc = 1.0 / epsr;
    space = 0.0;
}

// PLRC coefficients for a Drude medium (eps_inf, wp, gamma): ca, cb, cc of the E update and the
// recursive-convolution constants crec = exp(-gamma dt), dchi0, dxi0.
static inline void assign_drude_coeff(real_t &ca, real_t &cb, real_t &cc, real_t &space,
                                      real_t &crec, real_t &dchi0, real_t &dxi0,
                                      double dt, double epso, double eps_inf, double wp, double gamma) {
    const double y_plrc = gamma * dt;
    const double a_plrc = std::exp(-y_plrc);
    const double one_minus_a = -std::expm1(-y_plrc);
    const double wp_over_gamma_sq = (gamma > 0.0) ? ((wp * wp) / (gamma * gamma)) : 0.0;
    const double chi0 = wp_over_gamma_sq * (y_plrc - one_minus_a);
    const double xi0 = wp_over_gamma_sq * (0.5 * y_plrc + a_plrc - one_minus_a / y_plrc);
    dchi0 = -wp_over_gamma_sq * one_minus_a * one_minus_a;
    dxi0 = -wp_over_gamma_sq * (one_minus_a * (1.0 - a_plrc * (1.0 + y_plrc)) / y_plrc);
    const double den_plrc = eps_inf + chi0 - xi0;
    ca = (eps_inf - xi0) / den_plrc;
    cb = (dt / epso) / den_plrc;
    cc = 1.0 / den_plrc;
    space = 1.0;
    crec = a_plrc;
}


// Single-frequency field monitor (Ey and Hy on the y-z plane i = i_fixed; the Ex map uses the ey kernel with the
// Ex array), non-graph mode (phase passed by value each step; used with auto-stop). Note: this Hy version averages
// over k-1 and k (z = k - 1/2, the z of Ex and Ey); the graph-mode version does not (z = k).
__global__ void k_accumulate_ey_yz_singlefreq(cfloat *Ey_c, cfloat ph, const real_t *Ey, int i_fixed, int Nz, int Ny) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total = Nz * Ny;
    if (tid >= total) return;
    int k = 1 + tid / Ny;
    int j = 1 + tid % Ny;
    Ey_c[tid] += ph * Ey[idx3(i_fixed, j, k, Nz, Ny)];
}

__global__ void k_accumulate_hy_yz_singlefreq(cfloat *Hy_c, cfloat ph, const real_t *Hy, int i_fixed, int Nz, int Ny) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total = Nz * Ny;
    if (tid >= total) return;
    int k = 1 + tid / Ny;
    int j = 1 + tid % Ny;
    Hy_c[tid] += ph * (0.5 * (Hy[idx3(i_fixed, j, k, Nz, Ny)] + Hy[idx3(i_fixed, j, k - 1, Nz, Ny)]));
}

// adm_unitcell_spectra_complex.dat: power R, T, A = 1-R-T and the complex field ratios r = Ex_ref/Ex_inc,
// t = Ex_trn/Ex_inc at the monitor planes; adm_unitcell_monitors_complex.dat: the raw DFT values.
static void write_complex_spectra_outputs(const Config &cfg,
                                          const real_t *freq_thz,
                                          const cfloat *Ex_ref_c, const cfloat *Hy_ref_c,
                                          const cfloat *Ex_trn_c, const cfloat *Hy_trn_c,
                                          const cfloat *Ex_inc_ref_c, const cfloat *Hy_inc_ref_c,
                                          const cfloat *Ex_inc_trn_c, const cfloat *Hy_inc_trn_c,
                                          int nfreq) {
    const double tiny = 1.0e-30;
    std::ofstream sp(cfg.output_dir + "/adm_unitcell_spectra_complex.dat");
    sp << "# freq_thz R_P T_P A_P r_re r_im t_re t_im phi_r_rad phi_t_rad\n";

    std::ofstream mon(cfg.output_dir + "/adm_unitcell_monitors_complex.dat");
    mon << "# freq_thz Ex_ref_re Ex_ref_im Hy_ref_re Hy_ref_im Ex_trn_re Ex_trn_im Hy_trn_re Hy_trn_im Ex_inc_ref_re Ex_inc_ref_im Hy_inc_ref_re Hy_inc_ref_im Ex_inc_trn_re Ex_inc_trn_im Hy_inc_trn_re Hy_inc_trn_im\n";

    for (int nf = 1; nf <= nfreq; ++nf) {
        cfloat Einc_ref = Ex_inc_ref_c[nf], Hinc_ref = Hy_inc_ref_c[nf];
        cfloat Einc_trn = Ex_inc_trn_c[nf], Hinc_trn = Hy_inc_trn_c[nf];
        cfloat Etot_ref = Ex_ref_c[nf], Htot_ref = Hy_ref_c[nf];
        cfloat Etot_trn = Ex_trn_c[nf], Htot_trn = Hy_trn_c[nf];
        cfloat Eref = Etot_ref - Einc_ref;
        cfloat Href = Htot_ref - Hinc_ref;
        cfloat Etrn = Etot_trn;
        cfloat Htrn = Htot_trn;
        const double Sinc_ref = 0.5 * cplx_real(Einc_ref * thrust::conj(Hinc_ref));
        const double Sinc_trn = 0.5 * cplx_real(Einc_trn * thrust::conj(Hinc_trn));
        const double Sref = 0.5 * cplx_real(Eref * thrust::conj(Href));
        const double Strn = 0.5 * cplx_real(Etrn * thrust::conj(Htrn));
        double R_P = std::fabs(Sref) / std::max(std::fabs(Sinc_ref), tiny);
        double T_P = std::fabs(Strn) / std::max(std::fabs(Sinc_trn), tiny);
        double A_P = 1.0 - R_P - T_P;
        cfloat r = Eref / (Einc_ref + cfloat((real_t)tiny, (real_t)0.0));
        cfloat t = Etrn / (Einc_trn + cfloat((real_t)tiny, (real_t)0.0));

        sp << freq_thz[nf] << ' ' << R_P << ' ' << T_P << ' ' << A_P << ' '
           << cplx_real(r) << ' ' << cplx_imag(r) << ' '
           << cplx_real(t) << ' ' << cplx_imag(t) << ' '
           << std::atan2(cplx_imag(r), cplx_real(r)) << ' '
           << std::atan2(cplx_imag(t), cplx_real(t)) << '\n';

        mon << freq_thz[nf] << ' '
            << cplx_real(Etot_ref) << ' ' << cplx_imag(Etot_ref) << ' '
            << cplx_real(Htot_ref) << ' ' << cplx_imag(Htot_ref) << ' '
            << cplx_real(Etot_trn) << ' ' << cplx_imag(Etot_trn) << ' '
            << cplx_real(Htot_trn) << ' ' << cplx_imag(Htot_trn) << ' '
            << cplx_real(Einc_ref) << ' ' << cplx_imag(Einc_ref) << ' '
            << cplx_real(Hinc_ref) << ' ' << cplx_imag(Hinc_ref) << ' '
            << cplx_real(Einc_trn) << ' ' << cplx_imag(Einc_trn) << ' '
            << cplx_real(Hinc_trn) << ' ' << cplx_imag(Hinc_trn) << '\n';
    }
}

// yz_field_{Ex,Ey,Hy}.csv: |running single-frequency DFT| on the plane i = field_i, one row per k = 1..Nz (z, CPML
// included), one column per j = 1..Ny (y). Ex: co-polarised E; Ey: cross-polarised E; Hy: co-polarised H (see the
// kernels above and docs/manual.md section 8). yz_field_meta.txt: the first six lines are unchanged; the component
// lines after them are appended.
static void write_field_outputs(const Config &cfg, int Nz, int Ny, int field_i, double target_freq_thz, double actual_freq_thz,
                                const cfloat *Ey_field_c, const cfloat *Hy_field_c, const cfloat *Ex_field_c,
                                bool graph_mode) {
    if (!cfg.field_monitor_enabled) return;
    std::ofstream fez(cfg.output_dir + "/yz_field_Ey.csv");
    std::ofstream fhz(cfg.output_dir + "/yz_field_Hy.csv");
    std::ofstream fex(cfg.output_dir + "/yz_field_Ex.csv");
    for (int k = 1; k <= Nz; ++k) {
        for (int j = 1; j <= Ny; ++j) {
            const size_t id = (size_t(k - 1) * (size_t)Ny) + (size_t)(j - 1);
            fez << thrust::abs(Ey_field_c[id]);
            fhz << thrust::abs(Hy_field_c[id]);
            fex << thrust::abs(Ex_field_c[id]);
            if (j < Ny) {
                fez << ',';
                fhz << ',';
                fex << ',';
            }
        }
        fez << '\n';
        fhz << '\n';
        fex << '\n';
    }
    std::ofstream meta(cfg.output_dir + "/yz_field_meta.txt");
    meta << "plane: yz\n";
    meta << "x_index: " << field_i << "\n";
    meta << "target_freq_thz: " << target_freq_thz << "\n";
    meta << "actual_freq_thz: " << actual_freq_thz << "\n";
    meta << "Nz: " << Nz << "\nNy: " << Ny << "\n";
    meta << "value: |sum_n F^n exp(-i 2 pi actual_freq dt (n-1))| over the steps run (no dt factor, no normalisation)\n";
    meta << "layout: row k = 1..Nz (z, CPML included), column j = 1..Ny (y)\n";
    meta << "frame: light along +z, incident E along x, incident H along +y\n";
    meta << "yz_field_Ex.csv: Ex, co-polarised E, Yee sample (x, y, z) = (i, j - 1/2, k - 1/2) cells\n";
    meta << "yz_field_Ey.csv: Ey, cross-polarised E, Yee sample (x, y, z) = (i - 1/2, j, k - 1/2) cells\n";
    meta << "yz_field_Hy.csv: Hy, co-polarised H, Yee sample (x, y, z) = (i, j - 1/2, "
         << (graph_mode ? "k) cells" : "k - 1/2) cells, the mean of k - 1 and k") << "\n";
}



// mode_summary.txt: the six strongest local maxima of A = 1 - R - T (T normalised to the incident flux at k_ref).
static void write_mode_summary(const Config &cfg, const real_t *freq_thz,
                               const cfloat *Ex_ref_c, const cfloat *Hy_ref_c,
                               const cfloat *Ex_trn_c, const cfloat *Hy_trn_c,
                               const cfloat *Ex_inc_ref_c, const cfloat *Hy_inc_ref_c,
                               int nfreq) {
    struct Peak { double A; double f; double T; double R; };
    std::vector<double> A(nfreq + 1, 0.0), T(nfreq + 1, 0.0), R(nfreq + 1, 0.0);
    const double tiny = 1.0e-30;
    for (int nf = 1; nf <= nfreq; ++nf) {
        cfloat Einc_ref = Ex_inc_ref_c[nf], Hinc_ref = Hy_inc_ref_c[nf];
        cfloat Etot_ref = Ex_ref_c[nf], Htot_ref = Hy_ref_c[nf];
        cfloat Etot_trn = Ex_trn_c[nf], Htot_trn = Hy_trn_c[nf];
        cfloat Eref = Etot_ref - Einc_ref, Href = Htot_ref - Hinc_ref;
        double Sinc_ref = 0.5 * cplx_real(Einc_ref * thrust::conj(Hinc_ref));
        double Sref = 0.5 * cplx_real(Eref * thrust::conj(Href));
        double Strn = 0.5 * cplx_real(Etot_trn * thrust::conj(Htot_trn));
        R[nf] = std::fabs(Sref) / std::max(std::fabs(Sinc_ref), tiny);
        T[nf] = std::fabs(Strn) / std::max(std::fabs(Sinc_ref), tiny);
        A[nf] = 1.0 - R[nf] - T[nf];
    }
    std::vector<Peak> peaks;
    for (int nf = 2; nf <= nfreq - 1; ++nf) {
        if (A[nf] >= A[nf - 1] && A[nf] >= A[nf + 1]) peaks.push_back({A[nf], freq_thz[nf], T[nf], R[nf]});
    }
    std::sort(peaks.begin(), peaks.end(), [](const Peak &a, const Peak &b){ return a.A > b.A; });
    std::ofstream fp(cfg.output_dir + "/mode_summary.txt");
    fp << "# rank freq_thz A_peak T_at_peak R_at_peak\n";
    int nwrite = std::min<int>(6, peaks.size());
    for (int i = 0; i < nwrite; ++i) {
        fp << (i + 1) << ' ' << peaks[i].f << ' ' << peaks[i].A << ' ' << peaks[i].T << ' ' << peaks[i].R << '\n';
    }
}

static void write_summary(const Config &cfg, const GeometryDerived &g, double wp, double gamma, double tau_s, double mu_cm2_vs,
                          int actual_nsteps, bool auto_stopped) {
    std::ofstream sum(cfg.output_dir + "/solver_summary.txt");
    sum << "case_name: " << cfg.case_name << "\n";
    sum << "solver_type: adm_unitcell_real_fdtd_cuda\n";
    sum << "radius_um: " << cfg.radius_um << "\n";
    sum << "height_um: " << cfg.height_um << "\n";
    sum << "period_um: " << cfg.period_um << "\n";
    sum << "n_cm3: " << cfg.n_cm3 << "\n";
    sum << "eps_inf: " << cfg.eps_inf << "\n";
    sum << "wp_rad_s: " << wp << "\n";
    sum << "gamma_rad_s: " << gamma << "\n";
    sum << "tau_s: " << tau_s << "\n";
    sum << "mobility_cm2_vs: " << mu_cm2_vs << "\n";
    sum << "Nx: " << g.Nx << "\nNz: " << g.Nz << "\nNy: " << g.Ny << "\n";
    sum << "k_src: " << g.k_src << "\nk_ref: " << g.k_ref << "\nk_obj_lo: " << g.k_obj_lo << "\nk_obj_hi: " << g.k_obj_hi << "\nk_trn: " << g.k_trn << "\n";
    sum << "actual_nsteps: " << actual_nsteps << "\n";
    sum << "auto_stopped: " << (auto_stopped ? 1 : 0) << "\n";
    if (g.zax.graded)   // graded z only (a uniform run writes exactly the lines above)
        sum << "z_grading: dz_fine_nm " << cfg.dz_fine_nm << " ratio " << cfg.z_grading_ratio << " pad " << cfg.z_fine_pad
            << " z_length_nm " << g.zax.length() * 1e9 << " (spacings in z_axis.txt)\n";
}

// =============================================================================
// Substrate layout: total-flux plane monitors (all diffraction orders)
//   plane p=0: k_R (scattered-field region, air)   plane p=1: k_T (glass)
//   Ex, Ey at plane k; Hx, Hy averaged over k-1, k (same convention as the R/T monitors above)
//   accumulators: sub_c2 [plane][comp 0..3 = Ex,Ey,Hx,Hy][nf][Nx*Ny, y fastest]; phases for all
//   frequencies of one sample step are staged in shared memory
// =============================================================================
__global__ void k_sub_accum_planes(sub_c2 *__restrict__ acc, const sub_c2 *__restrict__ ph_row,
                                    const real_t *__restrict__ Ex, const real_t *__restrict__ Ey,
                                    const real_t *__restrict__ Hx, const real_t *__restrict__ Hy,
                                    int Nx, int Nz, int Ny, int kR, int kT, int nf,
                                    const real_t *__restrict__ ExT, const real_t *__restrict__ EyT,
                                    const real_t *__restrict__ HxT, const real_t *__restrict__ HyT, int NzT) {
    // MG1: (Ex, Ey, Hx, Hy, Nz, kR) belong to the domain owning plane k_R (local k), (ExT.., NzT, kT) to the
    // domain owning plane k_T (the same arrays with one domain).
    extern __shared__ sub_c2 sph[];
    for (int t = threadIdx.x; t < nf; t += blockDim.x) sph[t] = ph_row[t];
    __syncthreads();
    const int npl = Nx * Ny;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= 2 * npl) return;
    const int p = tid / npl, q = tid % npl;
    const int i = q / Ny + 1, j = q % Ny + 1;
    const int k = (p == 0) ? kR : kT;
    const int Nzp = (p == 0) ? Nz : NzT;
    const real_t *pEx = (p == 0) ? Ex : ExT, *pEy = (p == 0) ? Ey : EyT;
    const real_t *pHx = (p == 0) ? Hx : HxT, *pHy = (p == 0) ? Hy : HyT;
    const size_t id = idx3(i, j, k, Nzp, Ny), idm = idx3(i, j, k - 1, Nzp, Ny);
    real_t v[4];
    v[0] = pEx[id];
    v[1] = pEy[id];
    v[2] = real_t(0.5) * (pHx[id] + pHx[idm]);
    v[3] = real_t(0.5) * (pHy[id] + pHy[idm]);
    const size_t base = (size_t)p * 4 * nf * npl;
    for (int c = 0; c < 4; ++c) {
        sub_c2 *a = acc + base + (size_t)c * nf * npl + q;
        for (int f = 0; f < nf; ++f) {
            sub_c2 y = a[(size_t)f * npl];
            y.x += v[c] * sph[f].x;
            y.y += v[c] * sph[f].y;
            a[(size_t)f * npl] = y;
        }
    }
}

// Incident reference on the 1D line (air) at k_ref (Exinc, and Hyinc averaged over k_ref-1, k_ref),
// and the |E|^2 map (y-z plane at fixed x, i = i_map; single wavelength; Ex, Ez, Ey accumulated separately)
__global__ void k_sub_accum_inc_map(double2 *__restrict__ inc, const sub_c2 *__restrict__ ph_row, int nf,
                                     const real_t *__restrict__ Exinc, const real_t *__restrict__ Hyinc, int jref,
                                     sub_c2 *__restrict__ map, int map_on, int fmap,
                                     const real_t *__restrict__ Ex, const real_t *__restrict__ Ez, const real_t *__restrict__ Ey,
                                     int i_map, int Nz, int Ny, int nf_inc, int k0, int Nz_tot) {
    // MG1: launched once per domain (Ex, Ez, Ey, Nz, k0 = that domain's); the incident-line part runs for
    // tid < nf_inc (nf for the first domain, 0 for the others); the map rows are global, k = k_loc + k0.
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < nf_inc) {
        const double e = Exinc[jref];
        const double h = 0.5 * ((double)Hyinc[jref] + (double)Hyinc[jref - 1]);
        const double c = ph_row[tid].x, s_ = ph_row[tid].y;
        inc[2 * tid].x += e * c;     inc[2 * tid].y += e * s_;
        inc[2 * tid + 1].x += h * c; inc[2 * tid + 1].y += h * s_;
    }
    if (map_on) {
        const int npl = Nz * Ny;
        const size_t npl_tot = (size_t)Nz_tot * Ny;
        if (tid < npl) {
            const int k = tid / Ny + 1, j = tid % Ny + 1;
            const size_t id = idx3(i_map, j, k, Nz, Ny);
            const size_t mt = (size_t)k0 * Ny + tid;   // global map index (== tid with one domain)
            const real_t c = ph_row[fmap].x, s_ = ph_row[fmap].y;
            const real_t e[3] = {Ex[id], Ez[id], Ey[id]};
            for (int q = 0; q < 3; ++q) { map[(size_t)q * npl_tot + mt].x += e[q] * c; map[(size_t)q * npl_tot + mt].y += e[q] * s_; }
        }
    }
}

// Per-frequency reduction: total flux S_z = 0.5 Re(Ex Hy* - Ey Hx*) summed over the plane (+ = along +z,
// i.e. into the glass), plus plane sums of the four components (for the 0th-order flux), plus (audit A2) the
// imaginary part 0.5 Im(Ex Hy* - Ey Hx*) that the host needs for the E/H half-step correction (FDTD_PBC_HALFSTEP).
// Slots 0..8 are computed exactly as before (same expressions, same reduction order).
#define SUB_NOUT 10
__global__ void k_sub_reduce(double *__restrict__ out, const sub_c2 *__restrict__ acc, int npl, int nf) {
    // grid: (nf, 2 planes), 256 threads; out[(p*nf+f)*SUB_NOUT + 0] = flux; +1..8 = Re/Im of sums Ex,Ey,Hx,Hy;
    // +9 = 0.5 Im(Ex Hy* - Ey Hx*) summed over the plane
    const int f = blockIdx.x, p = blockIdx.y;
    __shared__ double sh[SUB_NOUT][256];
    double r[SUB_NOUT] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    const size_t base = (size_t)p * 4 * nf * npl + (size_t)f * npl;
    const size_t cs = (size_t)nf * npl;
    for (int q = threadIdx.x; q < npl; q += blockDim.x) {
        const sub_c2 ex = acc[base + q], ey = acc[base + cs + q], hx = acc[base + 2 * cs + q], hy = acc[base + 3 * cs + q];
        // Re(a b*) = a.x b.x + a.y b.y
        r[0] += 0.5 * (((double)ex.x * hy.x + (double)ex.y * hy.y) - ((double)ey.x * hx.x + (double)ey.y * hx.y));
        r[1] += ex.x; r[2] += ex.y; r[3] += ey.x; r[4] += ey.y; r[5] += hx.x; r[6] += hx.y; r[7] += hy.x; r[8] += hy.y;
        // Im(a b*) = a.y b.x - a.x b.y
        r[9] += 0.5 * (((double)ex.y * hy.x - (double)ex.x * hy.y) - ((double)ey.y * hx.x - (double)ey.x * hx.y));
    }
    for (int c = 0; c < SUB_NOUT; ++c) sh[c][threadIdx.x] = r[c];
    __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1) {
        if (threadIdx.x < st) for (int c = 0; c < SUB_NOUT; ++c) sh[c][threadIdx.x] += sh[c][threadIdx.x + st];
        __syncthreads();
    }
    if (threadIdx.x == 0) for (int c = 0; c < SUB_NOUT; ++c) out[((size_t)p * nf + f) * SUB_NOUT + c] = sh[c][0];
}

static inline size_t u4_ceildiv(size_t a, size_t b) { return (a + b - 1) / b; }

// =============================================================================
// R/T monitors as an fdtd::IDftBackend (monitor.hpp)
//
// Algorithm: reduce the two monitor planes (k_ref, k_trn) over x-y to four scalar averages
// (Ex, Hy at each plane), then run a running DFT on those four scalars plus the incident line.
// Optionally also a single-frequency Ey/Hy field map on the y-z plane i = field_i.
//
// Calling convention (monitor.hpp): accumulate(step, pulse) once per step, finalize() once after
// the loop. Both arguments are unused here: the phase advances by wstep inside the kernel (in graph
// mode the field-map phase is indexed by step_dev instead).
// =============================================================================
struct PbcPlaneAvgRunningDft final : public fdtd::IDftBackend {
    // --- fields (MG1: the R/T planes are read from the domain that owns them, with the LOCAL k) ---
    real_t *Ex_ref_p = nullptr, *Hy_ref_p = nullptr;   // arrays of the domain owning k_ref
    real_t *Ex_trn_p = nullptr, *Hy_trn_p = nullptr;   // arrays of the domain owning k_trn
    int Nz_ref = 0, Nz_trn = 0, k_ref_loc = 0, k_trn_loc = 0;
    const PbcDomain *doms = nullptr; int ndom = 0;     // field maps run over every domain
    real_t *Exinc = nullptr, *Hyinc = nullptr;
    // --- block-reduction scratch ---
    double *sum_ex_ref_blk = nullptr, *sum_hy_ref_blk = nullptr;
    double *sum_ex_trn_blk = nullptr, *sum_hy_trn_blk = nullptr;
    double *sum_abs_ex_ref_blk = nullptr, *sum_abs_hy_ref_blk = nullptr;
    double *sum_abs_ex_trn_blk = nullptr, *sum_abs_hy_trn_blk = nullptr;
    double *monitor_plane_avg = nullptr;
    // --- complex accumulators and phases ---
    cfloat *Ex_ref_c = nullptr, *Hy_ref_c = nullptr, *Ex_trn_c = nullptr, *Hy_trn_c = nullptr;
    cfloat *Ex_inc_ref_c = nullptr, *Hy_inc_ref_c = nullptr;
    cfloat *Ex_inc_trn_c = nullptr, *Hy_inc_trn_c = nullptr;
    cfloat *phase = nullptr, *wstep = nullptr;
    // --- single-frequency field monitor ---
    cfloat *Ey_field_c = nullptr, *Hy_field_c = nullptr, *phase_field_table_dev = nullptr;
    cfloat *Ex_field_c = nullptr;   // co-polarised E map (sampled from Ex with the ey kernels)
    int    *step_dev = nullptr;
    cfloat  phase_field_host{real_t(1), real_t(0)};
    cfloat  wstep_field_host{real_t(1), real_t(0)};
    // Audit B1: FDTD_PBC_MAP_PHASE=exact evaluates the field-map phase exp(-i w dt (n-1)) in double every step
    // instead of the complex<real_t> recursion (drifts in fp32). Unset: unchanged.
    bool    map_exact = false;
    double  map_wdt = 0.0;
    long    map_n = 0;
    // --- geometry and launch configuration ---
    int Nx = 0, Nz = 0, Ny = 0, k_ref = 0, k_trn = 0;
    int nfreq = 0, field_i = 0, monitor_reduce_blocks = 0, threads = 256;
    bool field_monitor_enabled = false;
    bool graph_mode = false;
    cudaStream_t stream{};
    // --- chunked R/T DFT (doc 97); off = the running path above, unchanged ---
    bool chunked = false;
    int K = 64, host_count = 0, flush_check = 0, flush_last = 0, steps_done = 0;
    double *ring = nullptr; int *meta = nullptr; double2 *acc = nullptr; double *wdt = nullptr; double2 *ptab = nullptr;
    int *step_dev_stage = nullptr;   // step_dev in graph mode, nullptr in the stream loop
    // --- MG2: k_trn on another device than k_ref ---
    //   The transmission-plane block partials are computed on the owner device (trn_stream, its compute stream)
    //   into trn_blk_src (4 * monitor_reduce_blocks doubles: ex, hy, |ex|, |hy|) and copied to the monitor device,
    //   where sum_ex_trn_blk .. sum_abs_hy_trn_blk are the four slices of one contiguous buffer.
    bool split_trn = false;
    cudaStream_t trn_stream{};
    cudaEvent_t ev_trn_ready{}, ev_trn_taken{};
    double *trn_blk_src = nullptr;
    bool capturing = false;          // inside a CUDA-graph capture: no cross-step event waits
    int dev_id = -1, trn_dev_id = -1;   // CUDA ids of the monitor device and of the k_trn owner (-1: current device, MG1)
    // --- MG2: field maps per domain on the domain's device ---
    //   fm_stream[d]: compute stream of domain d's device; fm_step[d] / fm_ptab[d]: that device's step counter and
    //   phase table (graph mode). Empty vectors = single device: everything on `stream` with step_dev /
    //   phase_field_table_dev and the global maps (MG1).
    std::vector<cudaStream_t> fm_stream;
    std::vector<const int *> fm_step;
    std::vector<const cfloat *> fm_ptab;
    // MG2 fix (job MG6, 2026-10-02): fm_done[d] is recorded on fm_stream[d] after domain d's field-map kernels. The Hy
    // map at local plane k = 1 reads Hy(k-1) = ghost plane 0, i.e. the H halo of THIS step; the next step's H halo copy
    // into that ghost (issued on the receiver's copy stream as soon as the sender's boundary plane is done) must wait
    // for it, or a slow receiver (the monitor device) sees the next step's plane: yz_field_Hy.csv differed in exactly
    // one row (the first plane of a slab) between two 4-device runs that differed only in kernel speed.
    std::vector<cudaEvent_t> fm_done;

    PbcDftOut outs() const { PbcDftOut o; o.p[0] = Ex_ref_c; o.p[1] = Hy_ref_c; o.p[2] = Ex_trn_c; o.p[3] = Hy_trn_c;
        o.p[4] = Ex_inc_ref_c; o.p[5] = Hy_inc_ref_c; o.p[6] = Ex_inc_trn_c; o.p[7] = Hy_inc_trn_c; return o; }
    void launch_flush(int force) {
        const int nt = 128, nb = (8 * nfreq + nt - 1) / nt;
        k_pbc_dft_flush<<<nb, nt, 0, stream>>>(acc, ring, meta, K, force, wdt, ptab, nfreq, outs());
    }
    // Block partials of both monitor planes into sum_*_blk on the monitor device.
    void launch_partials() {
        if (!split_trn) {
            k_monitor_plane_partials<<<monitor_reduce_blocks, threads, size_t(8) * size_t(threads) * sizeof(double), stream>>>(
                sum_ex_ref_blk, sum_hy_ref_blk, sum_ex_trn_blk, sum_hy_trn_blk,
                sum_abs_ex_ref_blk, sum_abs_hy_ref_blk, sum_abs_ex_trn_blk, sum_abs_hy_trn_blk,
                Ex_ref_p, Hy_ref_p, Nx, Nz_ref, Ny, k_ref_loc, k_trn_loc, Ex_trn_p, Hy_trn_p, Nz_trn);
            return;
        }
        const size_t nb = (size_t)monitor_reduce_blocks;
        // transmission plane on its owner device (after its E update, same stream); the source buffer may be
        // rewritten only after the monitor device has taken the previous step's copy
        if (!capturing) CUDA_CHECK(cudaStreamWaitEvent(trn_stream, ev_trn_taken, 0));
        {
            MgDevScope tsc(trn_dev_id);   // the launch must be issued from the stream's device
            k_monitor_plane_partials_one<<<monitor_reduce_blocks, threads, size_t(4) * size_t(threads) * sizeof(double), trn_stream>>>(
                trn_blk_src, trn_blk_src + nb, trn_blk_src + 2 * nb, trn_blk_src + 3 * nb, Ex_trn_p, Hy_trn_p, Nx, Nz_trn, Ny, k_trn_loc);
            CUDA_CHECK(cudaEventRecord(ev_trn_ready, trn_stream));
        }
        // reflection plane on the monitor device, then the 4 * nb doubles of the transmission plane are fetched
        k_monitor_plane_partials_one<<<monitor_reduce_blocks, threads, size_t(4) * size_t(threads) * sizeof(double), stream>>>(
            sum_ex_ref_blk, sum_hy_ref_blk, sum_abs_ex_ref_blk, sum_abs_hy_ref_blk, Ex_ref_p, Hy_ref_p, Nx, Nz_ref, Ny, k_ref_loc);
        CUDA_CHECK(cudaStreamWaitEvent(stream, ev_trn_ready, 0));
        CUDA_CHECK(cudaMemcpyAsync(sum_ex_trn_blk, trn_blk_src, 4 * nb * sizeof(double), cudaMemcpyDefault, stream));
        CUDA_CHECK(cudaEventRecord(ev_trn_taken, stream));
    }
    void accumulate_chunked(int step) {
        launch_partials();
        k_pbc_stage_sample<<<1, 128, size_t(4) * size_t(128) * sizeof(double), stream>>>(
            ring, meta, K, sum_ex_ref_blk, sum_hy_ref_blk, sum_ex_trn_blk, sum_hy_trn_blk,
            monitor_reduce_blocks, Nx * Ny, Exinc, Hyinc, k_ref, k_trn, step, graph_mode ? step_dev : nullptr);
        if (graph_mode) { launch_flush(0); return; }        // captured once: flushes on the device when full
        ++host_count;
#ifdef FDTD_PBC_DFT_BREAK_TAIL
        const bool at_last = false;   // test hook for a reverse test; never set in production
#else
        const bool at_last = (step == flush_last);
#endif
        if (host_count == K || (flush_check > 0 && step % flush_check == 0) || at_last) {
            launch_flush(1); host_count = 0;
        }
    }
    void finalize_chunked() {
        int pending = graph_mode ? (steps_done % K) : host_count;
#ifdef FDTD_PBC_DFT_BREAK_TAIL
        pending = 0;   // test hook for a reverse test; never set in production: loses the last partial chunk
#endif
        if (pending > 0) { launch_flush(1); host_count = 0; }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        int h_meta[4] = {0, 0, 0, 0};
        CUDA_CHECK(cudaMemcpy(h_meta, meta, sizeof(h_meta), cudaMemcpyDeviceToHost));
        if (h_meta[3]) throw std::runtime_error("PBC chunked DFT: ring overflow (host/device chunk bookkeeping out of step)");
    }

    void accumulate(int step, double pulse) override {
        (void)step; (void)pulse;   // see the calling convention above
        MgDevScope msc(dev_id);    // MG2: every launch below goes to the monitor device's stream (no-op with one device)
        if (chunked) {
            accumulate_chunked(step);
            if (field_monitor_enabled) accumulate_field_map();
            return;
        }
#ifdef FDTD_U4_BREAK_NONGRAPH
        // Test hook for a reverse test; never set in production. Breaks only the non-graph path
        // (no monitor accumulation), so non-graph output must change while graph-mode output
        // must stay bit-identical.
        if (!graph_mode) return;
#endif
        launch_partials();
        k_finalize_monitor_plane_averages<<<1, 128, size_t(4) * size_t(128) * sizeof(double), stream>>>(
            monitor_plane_avg, sum_ex_ref_blk, sum_hy_ref_blk, sum_ex_trn_blk, sum_hy_trn_blk,
            monitor_reduce_blocks, Nx * Ny);
        k_accumulate_monitors_from_plane_averages<<<u4_ceildiv(nfreq, threads), threads, 0, stream>>>(
            Ex_ref_c, Hy_ref_c, Ex_trn_c, Hy_trn_c,
            Ex_inc_ref_c, Hy_inc_ref_c, Ex_inc_trn_c, Hy_inc_trn_c,
            phase, wstep, monitor_plane_avg, Exinc, Hyinc, Nz, nfreq, k_ref, k_trn);
        if (field_monitor_enabled) accumulate_field_map();
    }
    void accumulate_field_map() {
        // MG1: one launch per domain over its local k range; the accumulators are global (row k = 1..Nz_tot),
        // so each domain gets the pointer offset by k0 rows. With one domain this is the original launch.
        // MG2: with several devices each domain's rows are accumulated on its own device (D.fm_*), on that device's
        // compute stream (after its E update), with that device's step counter / phase table; same kernels.
        const bool per_dev = !fm_stream.empty();
        for (int d = 0; d < ndom; ++d) {
            const PbcDomain &D = doms[d];
            const size_t off = (size_t)D.k0 * (size_t)Ny;
            const size_t gplane = u4_ceildiv((size_t)D.Nz * (size_t)Ny, (size_t)threads);
            cudaStream_t s = per_dev ? fm_stream[d] : stream;
            MgDevScope dsc(per_dev ? D.dev : -1);   // launch from the domain's device
            cfloat *a_ey = per_dev ? D.fm_ey : Ey_field_c + off;
            cfloat *a_hy = per_dev ? D.fm_hy : Hy_field_c + off;
            cfloat *a_ex = per_dev ? D.fm_ex : Ex_field_c + off;
            const int *sd = per_dev ? fm_step[d] : step_dev;
            const cfloat *pt = per_dev ? fm_ptab[d] : phase_field_table_dev;
            if (graph_mode) {
                k_accumulate_ey_yz_singlefreq_graph<<<gplane, threads, 0, s>>>(a_ey, pt, sd, D.Ey, field_i, D.Nz, Ny);
                k_accumulate_hy_yz_singlefreq_graph<<<gplane, threads, 0, s>>>(a_hy, pt, sd, D.Hy, field_i, D.Nz, Ny);
                k_accumulate_ey_yz_singlefreq_graph<<<gplane, threads, 0, s>>>(a_ex, pt, sd, D.Ex, field_i, D.Nz, Ny);   // co-polarised Ex map
            } else {
                k_accumulate_ey_yz_singlefreq<<<gplane, threads, 0, s>>>(a_ey, phase_field_host, D.Ey, field_i, D.Nz, Ny);
                k_accumulate_hy_yz_singlefreq<<<gplane, threads, 0, s>>>(a_hy, phase_field_host, D.Hy, field_i, D.Nz, Ny);
                k_accumulate_ey_yz_singlefreq<<<gplane, threads, 0, s>>>(a_ex, phase_field_host, D.Ex, field_i, D.Nz, Ny);   // co-polarised Ex map
            }
            if (per_dev && !fm_done.empty()) CUDA_CHECK(cudaEventRecord(fm_done[d], s));   // ghost plane 0 of this domain is free again
        }
        {
            if (!graph_mode) {
                // The phase is passed by value, so advancing it right after the launches is safe.
                if (map_exact) {
                    ++map_n;
                    const double a = -map_wdt * (double)map_n;
                    phase_field_host = cfloat((real_t)std::cos(a), (real_t)std::sin(a));
                } else {
                    phase_field_host *= wstep_field_host;
                }
            }
        }
    }

#ifndef FDTD_U4_NO_FINALIZE
    // Running DFT: the accumulators already hold the final values when the loop ends, so there is
    // nothing to do. The method must still exist; FDTD_U4_NO_FINALIZE (test hook for a reverse test;
    // never set in production) removes it to check that the build then fails on an abstract class.
    void finalize() override { if (chunked) finalize_chunked(); }
#endif

    const char*     name()   const override { return chunked ? "PBC-PlaneAvgChunkedDFT" : "PBC-PlaneAvgRunningDFT"; }
    fdtd::DftConfig config() const override { fdtd::DftConfig c; c.nfreq = nfreq; return c; }
};

// Default-layout material fill: the Drude cylinder sampled at each E component's Yee position. run_main and the
// geometry audit (FDTD_GEOM_AUDIT) both call it; the maps have the idx3(i, j, k, Nz, Ny) layout (nall entries).
static void fill_default_materials(const GeometryDerived &g, int Nx, int Nz, int Ny,
                                   uint8_t *ex_mat, uint8_t *ez_mat, uint8_t *ey_mat) {
    const fdtd::CylinderShape u3b_cyl__(g.radius, g.half_height, EX_MAT_DRUDE);
    if (g.zax.graded) {   // graded z: the Yee z positions from the axis (E nodes zE, H/Ez nodes zH), relative to zc;
                          // the uniform branch below keeps its original (k - 0.5 - z0) * dz formula bit for bit
        for (int j = 1; j <= Ny; ++j) for (int k = 1; k <= Nz + 1; ++k) for (int i = 1; i <= Nx; ++i)
            ex_mat[idx3(i, j, k, Nz, Ny)] = u3b_cyl__.inside((double(i) - g.x0) * g.dx, g.zax.zE[k] - g.zc,
                                                             (double(j) - 0.5 - g.y0) * g.dy) ? EX_MAT_DRUDE : EX_MAT_AIR;
        for (int j = 1; j <= Ny; ++j) for (int k = 1; k <= Nz; ++k) for (int i = 1; i <= Nx + 1; ++i)
            ez_mat[idx3(i, j, k, Nz, Ny)] = u3b_cyl__.inside((double(i) - 0.5 - g.x0) * g.dx, g.zax.zH[k] - g.zc,
                                                             (double(j) - 0.5 - g.y0) * g.dy) ? EZ_MAT_DRUDE : EZ_MAT_AIR;
        for (int j = 1; j <= Ny; ++j) for (int k = 1; k <= Nz + 1; ++k) for (int i = 1; i <= Nx + 1; ++i)
            ey_mat[idx3(i, j, k, Nz, Ny)] = u3b_cyl__.inside((double(i) - 0.5 - g.x0) * g.dx, g.zax.zE[k] - g.zc,
                                                             (double(j) - g.y0) * g.dy) ? EY_MAT_DRUDE : EY_MAT_AIR;
        return;
    }
    #ifdef FDTD_U3B_CROSSCHECK
    size_t u3b_mis__ = 0, u3b_tot__ = 0;   // cross-check counters; absent from normal builds
    #endif
    for (int j = 1; j <= Ny; ++j) for (int k = 1; k <= Nz + 1; ++k) for (int i = 1; i <= Nx; ++i) {
        size_t id = idx3(i, j, k, Nz, Ny);
        double x = (double(i) - g.x0) * g.dx;
        double z = (double(k) - 0.5 - g.z0) * g.dz;
        double y = (double(j) - 0.5 - g.y0) * g.dy;
        ex_mat[id] = u3b_cyl__.inside(x, z, y) ? EX_MAT_DRUDE : EX_MAT_AIR;
        #ifdef FDTD_U3B_CROSSCHECK
        ++u3b_tot__;
        if (ex_mat[id] != (unsigned char)(point_in_cylinder(x, z, y, g) ? EX_MAT_DRUDE : EX_MAT_AIR)) ++u3b_mis__;
        #endif
    }
    for (int j = 1; j <= Ny; ++j) for (int k = 1; k <= Nz; ++k) for (int i = 1; i <= Nx + 1; ++i) {
        size_t id = idx3(i, j, k, Nz, Ny);
        double x = (double(i) - 0.5 - g.x0) * g.dx;
        double z = (double(k) - g.z0) * g.dz;
        double y = (double(j) - 0.5 - g.y0) * g.dy;
        ez_mat[id] = u3b_cyl__.inside(x, z, y) ? EZ_MAT_DRUDE : EZ_MAT_AIR;
        #ifdef FDTD_U3B_CROSSCHECK
        ++u3b_tot__;
        if (ez_mat[id] != (unsigned char)(point_in_cylinder(x, z, y, g) ? EZ_MAT_DRUDE : EZ_MAT_AIR)) ++u3b_mis__;
        #endif
    }
    for (int j = 1; j <= Ny; ++j) for (int k = 1; k <= Nz + 1; ++k) for (int i = 1; i <= Nx + 1; ++i) {
        size_t id = idx3(i, j, k, Nz, Ny);
        double x = (double(i) - 0.5 - g.x0) * g.dx;
        double z = (double(k) - 0.5 - g.z0) * g.dz;
        double y = (double(j) - g.y0) * g.dy;
        ey_mat[id] = u3b_cyl__.inside(x, z, y) ? EY_MAT_DRUDE : EY_MAT_AIR;
        #ifdef FDTD_U3B_CROSSCHECK
        ++u3b_tot__;
        if (ey_mat[id] != (unsigned char)(point_in_cylinder(x, z, y, g) ? EY_MAT_DRUDE : EY_MAT_AIR)) ++u3b_mis__;
        #endif
    }


    #ifdef FDTD_U3B_CROSSCHECK
    // Both numbers are printed: zero mismatches only mean something if the sample count is non-zero.
    std::printf("[U3-b] cross-check: %zu sample points, %zu mismatches\n", u3b_tot__, u3b_mis__);
    std::fflush(stdout);
    #endif
}

// ===========================================================================
// Geometry audit (FDTD_GEOM_AUDIT=<path>, item B1; format in geom_audit.hpp, checker tools/geom_audit.py).
// run_main calls this after parse_cli / derive_geometry and the z-layout constants, before the first allocation or
// CUDA call, and returns 0 without running anything. The values passed in are run_main's own locals.
// Duplicated here (kernel index expressions cannot be called from the host), each with its source:
//   CPML index ranges and the hi-side profile index (k_update_H_all_cpml / k_update_E_all_plrc_cpml), the grading
//   argument (the CPML profile loops of run_main), the TF/SF planes (the same two kernels), the monitor planes and
//   the H averaging pair (k_monitor_* and the incident DFT kernel), the 1D-line node positions and the hard source
//   Hyinc[kf_src] (k_incident_*), the E update range k >= 2 (k_update_E_all_plrc_cpml).
// Yee positions of this scene (the material fill): Ex (i, j-0.5, k-0.5), Ey (i-0.5, j, k-0.5), Ez (i-0.5, j-0.5, k),
// Hx (i-0.5, j, k), Hy (i, j-0.5, k), Hz (i, j, k-0.5), in cells.
// ===========================================================================
static int geom_audit_pbc(const char *path, const Config &cfg, const GeometryDerived &g, int pm, int nzPML_1,
                          int nzPML_2, int kf_src, int inj_lo, int inj_hi, int use_bottom_tfsf, int k_ref, int k_trn,
                          const fdtd::Line1DPml &pml1d) {
    namespace GA = fdtd::geom_audit;
    using GA::R; using GA::P; using GA::AVG;
    const int Nx = g.Nx, Nz = g.Nz, Ny = g.Ny;
    const bool sub_on = (cfg.layout == "substrate");
    const double zc = 0.5 * double(Nz + 1);   // domain centre along z: E planes k = 1..Nz+1 sit at k-0.5
    const std::string about_z = GA::Writer::about1("z", zc);
    GA::Writer w;
    w.kv("scene", std::string("pbc"));
    w.kv("layout", cfg.layout);
    w.kv("audit_bug", (long long)0);
    w.kv3("N", Nx, Ny, Nz);
    w.kv("dx_nm", g.dx * 1e9);
    w.kv3("centre", g.x0, g.y0, g.z0);   // cylinder centre (the fill subtracts it from the Yee positions)
    w.kv("domain_centre_z", zc);
    w.kv3("sym", 0, 0, 0);
    const int per = (sub_on && cfg.mirror) ? 0 : 1;   // --mirror 1: PEC/PMC planes instead of periodicity
    w.kv3("period", per ? Nx : 0, per ? Ny : 0, 0);
    w.raw("yee", "{\"Ex\":[0,-0.5,-0.5],\"Ey\":[-0.5,0,-0.5],\"Ez\":[-0.5,-0.5,0],\"Hx\":[-0.5,0,0],\"Hy\":[0,-0.5,0],"
                 "\"Hz\":[0,0,-0.5],\"Et\":[null,null,-0.5],\"Ht\":[null,null,0],"
                 "\"Exinc\":[null,null,-0.5],\"Hyinc\":[null,null,0]}");
    w.raw("cpml", "{\"z\":[" + std::to_string(nzPML_1) + "," + std::to_string(nzPML_2) + "]}");
    w.raw("planes", "{\"k_src\":" + std::to_string(g.k_src) + ",\"inj_lo\":" + std::to_string(inj_lo) + ",\"inj_hi\":" +
                    std::to_string(inj_hi) + ",\"use_bottom_tfsf\":" + std::to_string(use_bottom_tfsf) + ",\"k_ref\":" +
                    std::to_string(k_ref) + ",\"k_trn\":" + std::to_string(k_trn) + ",\"k_obj_lo\":" +
                    std::to_string(g.k_obj_lo) + ",\"k_obj_hi\":" + std::to_string(g.k_obj_hi) + "}");
    w.raw("line1d", "{\"pm\":" + std::to_string(pm) + ",\"source_Hyinc\":" + std::to_string(kf_src) +
                    ",\"pbc_endpoint_zeroing\":" + std::string(pml1d.pbc_endpoint_zeroing ? "1" : "0") + "}");

    // E updated for k = 2..Nz (k = 1 and Nz+1 are the z walls); H for k = 1..Nz; x, y: the whole period
    w.sample("update.Ex", "update.Ex", "self", "", "Ex", R(1, Nx), R(1, Ny), R(2, Nz), "", about_z);
    w.sample("update.Ey", "update.Ey", "self", "", "Ey", R(1, Nx), R(1, Ny), R(2, Nz), "", about_z);
    w.sample("update.Hy", "update.Hy", "self", "", "Hy", R(1, Nx), R(1, Ny), R(1, Nz), "", about_z);
    // CPML along z: E lo k <= P1 (k >= 2), hi k >= Nz-P2+2 with ii = Nz+2-k; H lo k <= P1-1, hi kk = Nz+1-k
    {
        std::vector<int> ix; std::vector<double> v;
        for (int k = 2; k <= nzPML_1; ++k) { ix.push_back(k); v.push_back(double(nzPML_1 - k) / double(nzPML_1 - 1)); }
        w.profile("cpml.z.E.lo", "cpml.z.E", "lo", "z", "Et", ix, v, about_z); ix.clear(); v.clear();
        for (int k = Nz - nzPML_2 + 2; k <= Nz; ++k) { const int ii = Nz + 2 - k; ix.push_back(k); v.push_back(double(nzPML_2 - ii) / double(nzPML_2 - 1)); }
        w.profile("cpml.z.E.hi", "cpml.z.E", "hi", "z", "Et", ix, v, about_z); ix.clear(); v.clear();
        for (int k = 1; k <= nzPML_1 - 1; ++k) { ix.push_back(k); v.push_back((double(nzPML_1 - k) - 0.5) / double(nzPML_1 - 1)); }
        w.profile("cpml.z.H.lo", "cpml.z.H", "lo", "z", "Ht", ix, v, about_z); ix.clear(); v.clear();
        for (int k = Nz - nzPML_2 + 2; k <= Nz; ++k) { const int kk = Nz + 1 - k; ix.push_back(k); v.push_back((double(nzPML_2 - kk) - 0.5) / double(nzPML_2 - 1)); }
        w.profile("cpml.z.H.hi", "cpml.z.H", "hi", "z", "Ht", ix, v, about_z);
    }
    // TF/SF planes: Hy at inj_lo-1 (reads Exinc[inj_lo]), Ex at inj_lo (reads Hyinc[inj_lo-1]); the second plane
    // (Hy and Ex at inj_hi, reading Exinc[inj_hi] / Hyinc[inj_hi]) exists in the kernels but is off
    // (use_bottom_tfsf = 0).
    w.sample("tfsf.Hy.z.lo", "tfsf.Hy.z", "lo", "z", "Hy", R(1, Nx), R(1, Ny), P(inj_lo - 1), "", about_z);
    w.sample("tfsf.Hy.z.hi", "tfsf.Hy.z", "hi", "z", "Hy", R(1, Nx), R(1, Ny), P(inj_hi), "", about_z, "inactive: use_bottom_tfsf = 0");
    w.sample("tfsf.Ex.z.lo", "tfsf.Ex.z", "lo", "z", "Ex", R(1, Nx), R(1, Ny), P(inj_lo), "", about_z);
    w.sample("tfsf.Ex.z.hi", "tfsf.Ex.z", "hi", "z", "Ex", R(1, Nx), R(1, Ny), P(inj_hi), "", about_z, "inactive: use_bottom_tfsf = 0");
    w.sample("tfsf.Hy.z.inc.lo", "tfsf.Hy.z.inc", "lo", "z", "Exinc", P(0), P(0), P(inj_lo), "", about_z);
    w.sample("tfsf.Hy.z.inc.hi", "tfsf.Hy.z.inc", "hi", "z", "Exinc", P(0), P(0), P(inj_hi), "", about_z, "inactive: use_bottom_tfsf = 0");
    w.sample("tfsf.Ex.z.inc.lo", "tfsf.Ex.z.inc", "lo", "z", "Hyinc", P(0), P(0), P(inj_lo - 1), "", about_z);
    w.sample("tfsf.Ex.z.inc.hi", "tfsf.Ex.z.inc", "hi", "z", "Hyinc", P(0), P(0), P(inj_hi), "", about_z, "inactive: use_bottom_tfsf = 0");
    // R/T monitor planes: Ex at k, Hy averaged over k-1 and k (one-sided by construction: reflection / transmission)
    const int mk[2] = {k_ref, k_trn};
    const char* mn[2] = {"mon.ref", "mon.trn"};
    for (int m = 0; m < 2; ++m) {
        const std::string t = mn[m];
        w.sample(t + ".Ex", t + ".Ex", "onesided", "z", "Ex", R(1, Nx), R(1, Ny), P(mk[m]), t);
        w.sample(t + ".Hy", t + ".Hy", "onesided", "z", "Hy", R(1, Nx), R(1, Ny), AVG(mk[m] - 1, mk[m]), t);
        w.sample(t + ".Exinc", t + ".Exinc", "onesided", "z", "Exinc", P(0), P(0), P(mk[m]), t);
        w.sample(t + ".Hyinc", t + ".Hyinc", "onesided", "z", "Hyinc", P(0), P(0), AVG(mk[m] - 1, mk[m]), t);
    }
    // 1D incident line: same recurrence and node numbering as the open-space line (Exlinc[i] at i-pm+1, Exrinc[i]
    // at Nz+i, Hy?inc likewise), sigma from source.hpp with this scene's pbc_endpoint_zeroing
    {
        w.sample("line1d.Exinc", "line1d.Exinc", "self", "", "Exinc", P(0), P(0), R(1, Nz + 1), "", about_z);
        w.sample("line1d.Hyinc", "line1d.Hyinc", "self", "", "Hyinc", P(0), P(0), R(1, Nz), "", about_z);
        w.sample("line1d.end.lo", "line1d.end", "lo", "z", "Exinc", P(0), P(0), P(2 - pm), "", about_z);
        w.sample("line1d.end.hi", "line1d.end", "hi", "z", "Exinc", P(0), P(0), P(Nz + pm), "", about_z);
        std::vector<int> ix; std::vector<double> v;
        for (int i = 2; i <= pm - 1; ++i) { ix.push_back(i - pm + 1); v.push_back(pml1d.sig_e_left(i)); }
        w.profile("line1d.pml.E.lo", "line1d.pml.E", "lo", "z", "Exinc", ix, v, about_z); ix.clear(); v.clear();
        for (int i = 2; i <= pm - 1; ++i) { ix.push_back(Nz + i); v.push_back(pml1d.sig_e_right(i)); }
        w.profile("line1d.pml.E.hi", "line1d.pml.E", "hi", "z", "Exinc", ix, v, about_z); ix.clear(); v.clear();
        for (int i = 1; i <= pm - 1; ++i) { ix.push_back(i - pm + 1); v.push_back(pml1d.sig_h_left(i)); }
        w.profile("line1d.pml.H.lo", "line1d.pml.H", "lo", "z", "Hyinc", ix, v, about_z); ix.clear(); v.clear();
        for (int i = 1; i <= pm - 1; ++i) { ix.push_back(Nz + i); v.push_back(pml1d.sig_h_right(i)); }
        w.profile("line1d.pml.H.hi", "line1d.pml.H", "hi", "z", "Hyinc", ix, v, about_z);
        w.sample("line1d.source", "line1d.source", "lo", "z", "Hyinc", P(0), P(0), P(kf_src), "", about_z);
    }
    // scatterer (default layout): the maps of fill_default_materials, non-air points [i, j, k, material]
    if (!sub_on) {
        const size_t nall = size_t(Nx + 2) * size_t(Nz + 2) * size_t(Ny + 2);
        std::vector<uint8_t> ex(nall, 0), ez(nall, 0), ey(nall, 0);
        fill_default_materials(g, Nx, Nz, Ny, ex.data(), ez.data(), ey.data());
        std::vector<int> fx, fz, fy;
        for (int i = 1; i <= Nx + 1; ++i) for (int k = 1; k <= Nz + 1; ++k) for (int j = 1; j <= Ny; ++j) {
            const size_t id = idx3(i, j, k, Nz, Ny);
            if (i <= Nx && ex[id]) { fx.push_back(i); fx.push_back(j); fx.push_back(k); fx.push_back(ex[id]); }
            if (k <= Nz && ez[id]) { fz.push_back(i); fz.push_back(j); fz.push_back(k); fz.push_back(ez[id]); }
            if (ey[id]) { fy.push_back(i); fy.push_back(j); fy.push_back(k); fy.push_back(ey[id]); }
        }
        w.point_list("scatterer.Ex", "scatterer.Ex", "Ex", fx, 4);
        w.point_list("scatterer.Ez", "scatterer.Ez", "Ez", fz, 4);
        w.point_list("scatterer.Ey", "scatterer.Ey", "Ey", fy, 4);
    }
    if (!w.write(path)) { std::fprintf(stderr, "FATAL: cannot write the geometry audit to %s\n", path); return 1; }
    std::printf("[GEOM-AUDIT] pbc: wrote %s (no CUDA call was made)\n", path);
    return 0;
}

static double pbc_dft_selftest(int nfreq, int K, double dt, int nsteps) {
    const double pi = 3.14159265358979323846;
    const int nf1 = nfreq + 1;
    std::vector<double> w(nf1, 0.0);
    for (int nf = 1; nf <= nfreq; ++nf) w[nf] = 2.0 * pi * (20.0 + 20.0 * double(nf - 1) / double(std::max(nfreq - 1, 1))) * 1.0e12 * dt;
    std::vector<double2> tab(size_t(K) * nf1);
    for (int j = 0; j < K; ++j) for (int nf = 0; nf < nf1; ++nf) tab[size_t(j) * nf1 + nf] = make_double2(std::cos(w[nf] * j), -std::sin(w[nf] * j));
    double *d_ring, *d_w, *d_blk[4]; int *d_meta; double2 *d_acc, *d_tab; real_t *d_inc[2]; cfloat *d_out[8];
    CUDA_CHECK(cudaMalloc(&d_ring, size_t(K) * 8 * sizeof(double))); CUDA_CHECK(cudaMalloc(&d_w, nf1 * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_meta, 4 * sizeof(int))); CUDA_CHECK(cudaMemset(d_meta, 0, 4 * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_acc, size_t(8) * nf1 * sizeof(double2))); CUDA_CHECK(cudaMemset(d_acc, 0, size_t(8) * nf1 * sizeof(double2)));
    CUDA_CHECK(cudaMalloc(&d_tab, tab.size() * sizeof(double2)));
    CUDA_CHECK(cudaMemcpy(d_w, w.data(), nf1 * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tab, tab.data(), tab.size() * sizeof(double2), cudaMemcpyHostToDevice));
    for (int q = 0; q < 4; ++q) CUDA_CHECK(cudaMalloc(&d_blk[q], sizeof(double)));
    for (int q = 0; q < 2; ++q) { CUDA_CHECK(cudaMalloc(&d_inc[q], 4 * sizeof(real_t))); CUDA_CHECK(cudaMemset(d_inc[q], 0, 4 * sizeof(real_t))); }
    PbcDftOut o; for (int q = 0; q < 8; ++q) { CUDA_CHECK(cudaMalloc(&d_out[q], nf1 * sizeof(cfloat))); o.p[q] = d_out[q]; }
    // samples: channel c at step n = cos(0.37 n + c) exp(-(n - 300)^2 / 2e4) (one plane block, area 1);
    // channels 4..7 (incident line) read zeros, which checks they add nothing.
    std::vector<std::vector<double>> ref_re(4, std::vector<double>(nf1, 0.0)), ref_im = ref_re;
    int cnt = 0;
    for (int n = 1; n <= nsteps; ++n) {
        double v[4];
        for (int c = 0; c < 4; ++c) {
            v[c] = std::cos(0.37 * n + c) * std::exp(-double(n - 300) * double(n - 300) / 2.0e4);
            CUDA_CHECK(cudaMemcpy(d_blk[c], &v[c], sizeof(double), cudaMemcpyHostToDevice));
            for (int nf = 1; nf <= nfreq; ++nf) { ref_re[c][nf] += std::cos(w[nf] * (n - 1)) * v[c]; ref_im[c][nf] -= std::sin(w[nf] * (n - 1)) * v[c]; }
        }
        k_pbc_stage_sample<<<1, 128, 4 * 128 * sizeof(double)>>>(d_ring, d_meta, K, d_blk[0], d_blk[1], d_blk[2], d_blk[3], 1, 1,
                                                               d_inc[0], d_inc[1], 1, 1, n, nullptr);
        ++cnt;
        const bool last = (n == nsteps), odd = (n % 97 == 0);   // also flush at irregular points (partial chunks)
        if (cnt == K || last || odd) { k_pbc_dft_flush<<<(8 * nfreq + 127) / 128, 128>>>(d_acc, d_ring, d_meta, K, 1, d_w, d_tab, nfreq, o); cnt = 0; }
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<double2> h(size_t(8) * nf1);
    CUDA_CHECK(cudaMemcpy(h.data(), d_acc, h.size() * sizeof(double2), cudaMemcpyDeviceToHost));
    double err = 0.0, scale = 0.0;
    for (int c = 0; c < 4; ++c) for (int nf = 1; nf <= nfreq; ++nf) scale = std::max(scale, std::hypot(ref_re[c][nf], ref_im[c][nf]));
    for (int c = 0; c < 8; ++c) for (int nf = 1; nf <= nfreq; ++nf) {
        const double rr = c < 4 ? ref_re[c][nf] : 0.0, ri = c < 4 ? ref_im[c][nf] : 0.0;
        const double2 a = h[size_t(c) * nf1 + nf];
        err = std::max(err, std::hypot(a.x - rr, a.y - ri) / scale);
    }
    int hm[4]; CUDA_CHECK(cudaMemcpy(hm, d_meta, sizeof(hm), cudaMemcpyDeviceToHost));
    if (hm[3]) err = 1.0;
    if (std::getenv("FDTD_PBC_DFT_SELFTEST_BREAK")) err = std::max(err, 1.0);   // reverse test of the gate itself
    cudaFree(d_ring); cudaFree(d_w); cudaFree(d_meta); cudaFree(d_acc); cudaFree(d_tab);
    for (int q = 0; q < 4; ++q) cudaFree(d_blk[q]);
    for (int q = 0; q < 2; ++q) cudaFree(d_inc[q]);
    for (int q = 0; q < 8; ++q) cudaFree(d_out[q]);
    return err;
}





// MG1 split planner. A split plane s means: domain d ends with global plane s, domain d+1 starts with s+1
// (s = k0 of domain d+1). A plane is refused when a domain boundary between s and s+1 would cut
//   - the low CPML slab plus its first interior plane: s <= nzPML_1 + 1  (domain 0 owns the whole slab),
//   - the high CPML slab: s >= Nz - nzPML_2                              (the last domain owns the whole slab),
//   - the TF/SF pair (inj_lo-1, inj_lo): s == inj_lo - 1 (and (inj_hi-1, inj_hi), (inj_hi, inj_hi+1) if used),
//   - the monitor pairs (k-1, k) of k_ref, k_trn and, in the substrate layout, k_R, k_T: s == k - 1
//     (k_monitor_plane_partials / k_sub_accum_planes read both planes from one array),
//   - the 1-D source neighbourhood: s in {kf_src-1, kf_src, kf_src+1}.
// FDTD_PBC_SPLIT gives the planes explicitly (a refused one throws); otherwise the equal split
// s_d = round(Nz d / ndom) is moved to the nearest allowed plane (alternating +1, -1, +2, ...) or throws.
static std::vector<PbcDomain> mg_plan_domains(int Nz, int nzPML_1, int nzPML_2, int inj_lo, int inj_hi, int use_inj_hi,
                                              int k_ref, int k_trn, int kf_src, bool sub_on, int k_R, int k_T, int ndev,
                                              int Nx_ = 0, int Ny_ = 0) {
    int ndom = ndev;   // MG2: FDTD_PBC_DOMAINS unset -> one domain per device (1 without FDTD_PBC_DEVICES)
    if (const char *e = std::getenv("FDTD_PBC_DOMAINS")) {
        ndom = std::atoi(e);
        if (ndom < 1) throw std::runtime_error("FDTD_PBC_DOMAINS must be >= 1");
        if (ndev > 1 && ndom != ndev && !std::getenv("FDTD_PBC_DOM_DEV"))
            throw std::runtime_error("FDTD_PBC_DEVICES=" + std::to_string(ndev) + " needs FDTD_PBC_DOMAINS=" + std::to_string(ndev) +
                                     " (one domain per device) or FDTD_PBC_DOMAINS unset, got " + std::to_string(ndom));
    }
    std::vector<int> splits;   // s_1 < s_2 < ... < s_{ndom-1}
    bool explicit_split = false;
    if (const char *e = std::getenv("FDTD_PBC_SPLIT")) {
        explicit_split = true;
        std::string s(e); std::replace(s.begin(), s.end(), ',', ' ');
        std::istringstream is(s); int v;
        while (is >> v) splits.push_back(v);
        if (splits.empty()) throw std::runtime_error("FDTD_PBC_SPLIT: no split plane given (expected k1,k2,...)");
        if (std::getenv("FDTD_PBC_DOMAINS") && ndom != int(splits.size()) + 1)
            throw std::runtime_error("FDTD_PBC_SPLIT gives " + std::to_string(splits.size() + 1) + " domains but FDTD_PBC_DOMAINS=" + std::to_string(ndom));
        ndom = int(splits.size()) + 1;
    }
    auto refused = [&](int s) -> std::string {
        if (s <= nzPML_1 + 1) return "inside or next to the low CPML slab (k <= nzPML_1 + 1 = " + std::to_string(nzPML_1 + 1) + ")";
        if (s >= Nz - nzPML_2) return "inside or next to the high CPML slab (k >= Nz - nzPML_2 = " + std::to_string(Nz - nzPML_2) + ")";
        if (s == inj_lo - 1) return "between the TF/SF planes (inj_lo-1, inj_lo) = (" + std::to_string(inj_lo - 1) + ", " + std::to_string(inj_lo) + ")";
        if (use_inj_hi && (s == inj_hi - 1 || s == inj_hi)) return "at the second TF/SF plane inj_hi = " + std::to_string(inj_hi);
        if (s == k_ref - 1) return "between the reflection-monitor planes (k_ref-1, k_ref), k_ref = " + std::to_string(k_ref);
        if (s == k_trn - 1) return "between the transmission-monitor planes (k_trn-1, k_trn), k_trn = " + std::to_string(k_trn);
        if (s >= kf_src - 1 && s <= kf_src + 1) return "next to the 1-D hard source kf_src = " + std::to_string(kf_src);
        if (sub_on && s == k_R - 1) return "between the substrate flux planes (k_R-1, k_R), k_R = " + std::to_string(k_R);
        if (sub_on && s == k_T - 1) return "between the substrate flux planes (k_T-1, k_T), k_T = " + std::to_string(k_T);
        return std::string();
    };



    if (!explicit_split) {
        for (int d = 1; d < ndom; ++d) {
            const int lo = splits.empty() ? 1 : splits.back() + 1;   // keep the planes strictly increasing
            const int target = int(std::lround(double(Nz) * double(d) / double(ndom)));
            int chosen = -1;
            for (int off = 0; off <= Nz && chosen < 0; ++off)
                for (int sgn = +1; sgn >= -1 && chosen < 0; sgn -= 2) {   // target, +1, -1, +2, -2, ...
                    const int s = target + sgn * off;
                    if (s >= lo && s <= Nz - 1 && refused(s).empty()) chosen = s;
                    if (off == 0) break;
                }
            if (chosen < 0) throw std::runtime_error("FDTD_PBC_DOMAINS=" + std::to_string(ndom) + ": no admissible split plane for domain " +
                                                     std::to_string(d) + " (Nz = " + std::to_string(Nz) + "); use fewer domains or FDTD_PBC_SPLIT");
            splits.push_back(chosen);
        }
    }
    for (size_t q = 0; q < splits.size(); ++q) {
        const int s = splits[q];
        if (s < 1 || s > Nz - 1) throw std::runtime_error("FDTD_PBC_SPLIT: plane " + std::to_string(s) + " is outside 1..Nz-1 (Nz = " + std::to_string(Nz) + ")");
        if (q > 0 && s <= splits[q - 1]) throw std::runtime_error("FDTD_PBC_SPLIT: planes must be strictly increasing");
        const std::string why = refused(s);
        if (!why.empty()) throw std::runtime_error("split plane k = " + std::to_string(s) + " refused: a domain boundary would fall " + why);
    }
    std::vector<PbcDomain> dom(ndom);
    for (int d = 0; d < ndom; ++d) {
        dom[d].k0 = (d == 0) ? 0 : splits[d - 1];
        const int kend = (d == ndom - 1) ? Nz : splits[d];
        dom[d].Nz = kend - dom[d].k0;
    }
    return dom;
}

// ---- structure file (--structure FILE) ----
// Material ids: 0 air, 1 the (one) dispersive material (Drude row of the tables: inline drude -> --eps-inf/--wp/--gamma,
// a file -> --material-json), 2 and 3 the first two constant eps values (the rows the substrate layout uses).
// Coordinates: x, y from the centre of the unit cell, z from the centre of the object region (--height-um tall, between
// the monitor gaps), the frame of the default direction. Every object must lie inside the object region in z, so the
// layout of the run is the layout of the built-in cylinder of the same --height-um; laterally, see pbc_structure_check.
static fdtd::structure::Structure g_pstruct;
static bool g_pstruct_on = false;
static std::vector<unsigned char> g_pstruct_ids;
static double g_pstruct_eps[4] = {0, 0, 0, 0};

static void pbc_structure_prepare(int argc, char **argv, Config &cfg) {
    if (cfg.layout == "substrate") {
        sub_structure_prepare(cfg);
        if (cfg.explicit_z_interface_axis && !g_sub_structure.layers.empty())
            std::printf("z-interface-axis: anchoring was not applied (--layout substrate)\n");
        return;
    }
    std::string err;
    if (!fdtd::structure::load(cfg.structure, g_pstruct, err)) throw std::runtime_error("structure file " + err);
    fdtd::structure::print(g_pstruct, stdout);
    g_pstruct_ids.assign(g_pstruct.materials.size(), 0);
    int disp = -1, n_eps = 0;
    std::vector<int> used(g_pstruct.materials.size(), 0);
    for (const auto &o : g_pstruct.objects) {
        const fdtd::structure::Material &M = g_pstruct.materials[(size_t)o.mat];
        if (M.kind == fdtd::structure::Material::Vacuum || used[(size_t)o.mat]) continue;
        used[(size_t)o.mat] = 1;
        if (M.dispersive()) {
            if (disp >= 0) throw std::runtime_error("structure file: two dispersive materials (\"" + g_pstruct.materials[(size_t)disp].name + "\", \"" + M.name + "\"); this version has one");
            disp = o.mat; g_pstruct_ids[(size_t)o.mat] = EX_MAT_DRUDE;
        } else {
            int same = -1;
            for (int q = 2; q < 2 + n_eps; ++q) if (g_pstruct_eps[q] == M.eps) same = q;
            if (same >= 0) { g_pstruct_ids[(size_t)o.mat] = (unsigned char)same; continue; }
            if (n_eps == 2) throw std::runtime_error("structure file: more than two different constant eps values; --scene pbc has two in this version");
            g_pstruct_eps[2 + n_eps] = M.eps; g_pstruct_ids[(size_t)o.mat] = (unsigned char)(2 + n_eps); ++n_eps;
        }
    }
    if (disp >= 0) {
        const fdtd::structure::Material &M = g_pstruct.materials[(size_t)disp];
        for (const char *f : {"--material-json", "--eps-inf", "--wp", "--gamma", "--n-cm3"})
            if (has_flag(argc, argv, f)) throw std::runtime_error(std::string("structure file has a dispersive material; ") + f + " would give the material a second time");
        if (M.kind == fdtd::structure::Material::File) cfg.material_json = M.file;
        else { cfg.eps_inf = M.eps_inf; cfg.wp = M.wp; cfg.gamma = M.gamma; }
    }
    std::printf("[STRUCT] material ids:");
    for (size_t m = 0; m < g_pstruct.materials.size(); ++m) std::printf(" %s=%u", g_pstruct.materials[m].name.c_str(), (unsigned)g_pstruct_ids[m]);
    std::printf("\n");
    g_pstruct_on = true;
}

static double structure_z_h(const GeometryDerived &g, int k) {
    return fdtd::anchor::fill_plane(g.zax, g.zax.graded ? g.zc : g.z0, k);
}

static std::vector<double> resolve_structure_z(const Config &cfg, GeometryDerived &g,
                                const std::vector<fdtd::anchor::NamedFace> &faces) {
    using namespace fdtd::anchor;
    if (faces.empty() || !cfg.anchor_z) return {};
    Request req;
    req.half_height_m = g.half_height;
    req.coarse_m = g.dz;
    req.nz_min = std::max(0, cfg.nz);
    const int tail = cfg.src_to_mon + 8 + cfg.pml_thickness;
    const int start = g.k_ref + cfg.mon_to_obj;
    req.left_coarse = start;
    req.right_coarse = cfg.mon_to_obj + tail;
    if (g.zax.graded) {
        req.fine_m = cfg.dz_fine_nm * 1e-9;
        req.ratio = decimal_ratio(cfg.z_grading_ratio);
        req.ramp_m = fdtd::grading_ramp(req.fine_m, g.dz, cfg.z_grading_ratio);
        req.pad = cfg.z_fine_pad;
        --req.left_coarse;
        ++req.right_coarse;
    }
    for (const auto &face : faces) req.faces_m.push_back(face.z);
    const auto frame = [&]() -> Legacy {
        return {g.zax, g.k_obj_lo - 1, g.k_obj_hi, g.zax.graded ? g.zc : g.z0,
                pbc_z_guards(cfg, g)};
    };
    const bool axis_only = std::getenv("FDTD_NU_AXIS_ONLY") != nullptr;
    Trace trace;
    const Plan chosen = plan(req, frame(), {4096, 256}, trace,
                             axis_only && std::getenv("FDTD_O3_FORCE_CONSTRUCTION"));
    const bool graded = g.zax.graded;
    if (!chosen.reused) {
        g.Nz = int(chosen.widths.size()) - 2;
        g.k_obj_lo = int(chosen.first) + 1;
        g.k_obj_hi = int(chosen.last);
        g.k_trn = g.k_obj_hi + cfg.mon_to_obj;
        if (graded) g.k_trn += int(req.ramp_m.size()) + cfg.z_fine_pad + 1;
        if (graded) {
            const Tick coarse = chosen.widths.front();
            std::vector<double> widths;
            widths.reserve(chosen.widths.size());
            for (Tick ticks : chosen.widths)
                widths.push_back(ticks == coarse ? g.dz : metres(product(2, ticks)));
            g.zax = fdtd::make_axis_from_primal(widths, g.dz);
            g.zc = metres(chosen.origin_half);
        } else {
            g.dz = metres(product(2, chosen.widths.front()));
            g.zax = fdtd::make_uniform_axis(g.Nz, g.dz);
            g.z0 = metres(chosen.origin_half) / g.dz;
        }
    }
    if (g.k_trn >= g.Nz - cfg.pml_thickness - 1)
        throw std::runtime_error("z-interface-axis: transmission monitor collides with high z CPML");

    // Reverse controls are confined to axis-only runs and corrupt the frame used by fill.
    if (axis_only && std::getenv("FDTD_O3_BUG_ORIGIN")) {
        if (graded) g.zc += 0.25 * g.zax.min_spacing();
        else g.z0 += 0.25;
    }
    if (axis_only && std::getenv("FDTD_O3_BUG_SPACING"))
        g.zax.dH[g.k_obj_lo] *= 1.5;
    check_realized(req, frame(), chosen, faces);

    const auto widths = std::minmax_element(g.zax.dH.begin(), g.zax.dH.end());
    std::printf("[z-interface-axis] anchored %s origin_nm=%.17g Nz=%d object_zH=%d..%d "
                "width_nm=%.17g..%.17g max_ratio=%.17g CPML_nm=%.17g "
                "source_nm=%.17g reflection_nm=%.17g transmission_nm=%.17g\n",
                chosen.reused ? "reused" : "rebuilt", (graded ? g.zc : g.z0 * g.dz) * 1e9,
                g.Nz, g.k_obj_lo - 1, g.k_obj_hi, *widths.first * 1e9, *widths.second * 1e9,
                g.zax.max_ratio(), cfg.pml_thickness * g.dz * 1e9, structure_z_h(g, g.k_src) * 1e9,
                structure_z_h(g, g.k_ref) * 1e9, structure_z_h(g, g.k_trn) * 1e9);
    // Keep the validated grid for updates and monitors. Only Ez samples on
    // assigned zH planes use the declared coordinate for material membership.
    std::vector<double> material_z_h;
    if (!(axis_only && std::getenv("FDTD_O3_BUG_NO_FACE_SNAP"))) {
        material_z_h.resize(g.Nz + 1);
        for (int k = 1; k <= g.Nz; ++k) material_z_h[k] = structure_z_h(g, k);
    }
    for (std::size_t i = 0; i < faces.size(); ++i) {
        const int k = int(chosen.face_indices[i]);
        const double plane = structure_z_h(g, k);
        // check_realized already verified this residual against the geometry tolerance.
        if (!material_z_h.empty()) material_z_h[k] = faces[i].z;
        for (const auto &name : faces[i].layers)
            std::printf("[z-interface-axis] layer=\"%s\" face_nm=%.17g zH=%d plane_nm=%.17g residual_m=%.17g\n",
                        name.c_str(), faces[i].z * 1e9, k, plane * 1e9, plane - faces[i].z);
    }
    return material_z_h;
}

// Named-layer boundaries are compared to zH in the same object-centred frame as the material fill.
static void check_structure_z_interfaces(const GeometryDerived &g) {
    // Allow roundoff when subtracting accumulated absolute grid coordinates.
    const double tol = 1e-12 * g.zax.length();
    for (const auto &layer : g_pstruct.layers) {
        for (double face : {layer.second.first, layer.second.second}) {
            const double z = g_pstruct.m(face);
            bool aligned = false;
            for (int k = g.k_obj_lo - 1; k <= g.k_obj_hi && !aligned; ++k) {
                const double plane = structure_z_h(g, k);
                aligned = std::fabs(plane - z) <= tol;
            }
            if (!aligned) {
                char b[400];
                std::snprintf(b, sizeof b,
                              "structure layer interface is not representable on a zH plane: layer \"%s\" at %.10g nm; adjust z spacing or --height-um",
                              layer.first.c_str(), z * 1e9);
                throw std::runtime_error(b);
            }
        }
    }
}

// Objects inside the object region in z (refused otherwise). Laterally an object may cross the cell edge: such an object
// is folded periodically (its images one period away are tested too), so a film wider than the cell and a particle across
// the edge both come out periodic. An object inside the cell is never folded (its maps are those of the plain test).
static std::vector<char> g_pstruct_fold;
static void pbc_structure_check(const GeometryDerived &g) {
    const double Lx = g.Nx * g.dx, Ly = g.Ny * g.dy, H = 2.0 * g.half_height;
    const double tol = 1e-12 * std::max(Lx, std::max(Ly, H));
    g_pstruct_fold.assign(g_pstruct.objects.size(), 0);
    int nf = 0;
    for (size_t q = 0; q < g_pstruct.objects.size(); ++q) {
        const auto &o = g_pstruct.objects[q];
        double lo[3], hi[3]; o.bbox(lo, hi);
        const double xl = g_pstruct.m(lo[0]), xh = g_pstruct.m(hi[0]), yl = g_pstruct.m(lo[1]), yh = g_pstruct.m(hi[1]);
        const double zl = g_pstruct.m(lo[2]), zh = g_pstruct.m(hi[2]);
        if (zl < -0.5 * H - tol || zh > 0.5 * H + tol) {
            char b[400]; std::snprintf(b, sizeof b, "structure object \"%s\" reaches z %.6g..%.6g nm; the object region (--height-um) is %.6g nm about its centre",
                                       o.name.c_str(), zl * 1e9, zh * 1e9, H * 1e9);
            throw std::runtime_error(b);
        }
        if (xl < -0.5 * Lx + tol || xh > 0.5 * Lx - tol || yl < -0.5 * Ly + tol || yh > 0.5 * Ly - tol) { g_pstruct_fold[q] = 1; ++nf; }
    }
    std::printf("[STRUCT] unit cell %.6g x %.6g nm, object region %.6g nm; %d of %zu objects reach the cell edge and are folded periodically\n",
                Lx * 1e9, Ly * 1e9, H * 1e9, nf, g_pstruct.objects.size());
}

// Sample at the same Yee positions as fill_default_materials, relative to the object centre.
// The structure's material IDs and last-object-wins order apply on either z grid.
static void fill_structure_materials(const GeometryDerived &g, const std::vector<double> &material_z_h,
                                     int Nx, int Nz, int Ny, uint8_t *ex_mat, uint8_t *ez_mat, uint8_t *ey_mat) {
    fdtd::Geometry geom; geom.background = EX_MAT_AIR;
    fdtd::structure::add_to_geometry(g_pstruct, g_pstruct_ids, geom);   // one shape per object, in object order
    const double Lx = g.Nx * g.dx, Ly = g.Ny * g.dy;
    auto at = [&](double x, double z, double y) -> uint8_t {
        uint8_t m = EX_MAT_AIR;
        for (size_t q = 0; q < geom.shapes.size(); ++q) {
            const fdtd::Shape &sh = *geom.shapes[q];
            bool in = sh.inside(x, z, y);
            if (!in && g_pstruct_fold[q])
                for (int a = -1; a <= 1 && !in; ++a) for (int b = -1; b <= 1 && !in; ++b)
                    if (a || b) in = sh.inside(x + a * Lx, z, y + b * Ly);
            if (in) m = sh.material;
        }
        return m;
    };
    auto z_e = [&](int k) { return g.zax.graded ? g.zax.zE[k] - g.zc : (double(k) - 0.5 - g.z0) * g.dz; };
    for (int j = 1; j <= Ny; ++j) for (int k = 1; k <= Nz + 1; ++k) for (int i = 1; i <= Nx; ++i)
        ex_mat[idx3(i, j, k, Nz, Ny)] = at((double(i) - g.x0) * g.dx, z_e(k), (double(j) - 0.5 - g.y0) * g.dy);
    for (int j = 1; j <= Ny; ++j) for (int k = 1; k <= Nz; ++k) {
        const double z = material_z_h.empty() ? structure_z_h(g, k) : material_z_h[k];
        for (int i = 1; i <= Nx + 1; ++i)
            ez_mat[idx3(i, j, k, Nz, Ny)] = at((double(i) - 0.5 - g.x0) * g.dx, z, (double(j) - 0.5 - g.y0) * g.dy);
    }
    for (int j = 1; j <= Ny; ++j) for (int k = 1; k <= Nz + 1; ++k) for (int i = 1; i <= Nx + 1; ++i)
        ey_mat[idx3(i, j, k, Nz, Ny)] = at((double(i) - 0.5 - g.x0) * g.dx, z_e(k), (double(j) - g.y0) * g.dy);
}





static int run_main(int argc, char **argv) {
    const double pi = 3.14159265358979323846;
    const double c = 2.99792458e8;
    const double epso = 8.854187817e-12;
    const double muo = 4.0 * pi * 1.0e-7;

    Config cfg;
    parse_cli(argc, argv, cfg);
    if (cfg.structure != "none") pbc_structure_prepare(argc, argv, cfg);   // before the Drude parameters are read
    // FDTD_PBC_WALLTIME=1 (doc 97): host wall-clock split setup / time loop / output; syncs the device at the
    // two boundaries only when set, so the default run is unchanged.
    const bool wt_on = std::getenv("FDTD_PBC_WALLTIME") != nullptr;
    const auto wt0 = std::chrono::steady_clock::now();
    auto wt1 = wt0, wt2 = wt0;

#ifdef FDTD_U1D_BUG_ERR
    // Test hook for a reverse test; never set in production. Forces a failing CUDA call to show that
    // the error path prints, is caught, and returns non-zero (no exit, no std::terminate/abort).
    { void *p__ = nullptr; CUDA_CHECK(cudaMalloc(&p__, (size_t)1 << 60)); }
#endif

    try {
        std::filesystem::create_directories(cfg.output_dir);
    } catch (const std::exception &e) {
        std::cerr << "Failed to create output directory: " << cfg.output_dir << " : " << e.what() << std::endl;
        return 2;
    }

    const auto faces = g_pstruct_on
        ? fdtd::anchor::declared_faces(g_pstruct, 0.5 * cfg.height_um * 1.0e-6)
        : std::vector<fdtd::anchor::NamedFace>{};
    GeometryDerived g = derive_geometry(cfg);
    // The default switch is limited to named layers on a graded structure axis.
    if (!cfg.explicit_z_interface_axis)
        cfg.anchor_z = g.zax.graded && !faces.empty();
    std::vector<double> material_z_h;
    if (g_pstruct_on) {
        pbc_structure_check(g);
        material_z_h = resolve_structure_z(cfg, g, faces);
    }
    if (cfg.require_z_interface_alignment && !cfg.anchor_z) check_structure_z_interfaces(g);

    double wp = cfg.wp;
    double gamma = cfg.gamma;
    double tau_s = 0.0, mu_cm2_vs = 0.0;
    if (wp <= 0.0 || gamma <= 0.0) derive_drude_from_density(cfg, wp, gamma, tau_s, mu_cm2_vs);
    else {
        const double qe = 1.602176634e-19;
        const double me = 9.1093837015e-31;
        const double mstar = 0.26 * me;
        tau_s = 1.0 / gamma;
        mu_cm2_vs = (tau_s * qe / mstar) * 1.0e4;
    }

    // Time step: 0.99 of the 3D Courant limit, with the smallest z spacing on a graded axis (uniform: dzmin is
    // g.dz itself, so the expression and its value are unchanged).
    const double dzmin = g.zax.graded ? g.zax.min_spacing() : g.dz;
    const double dt_cfl = 0.99 / (c * std::sqrt(1.0 / (g.dx * g.dx) + 1.0 / (dzmin * dzmin) + 1.0 / (g.dy * g.dy)));
    const double dt = dt_cfl;

    const int Nx = g.Nx, Nz = g.Nz, Ny = g.Ny;
    const int pm = cfg.pml_thickness;
    const int nzPML_1 = cfg.pml_thickness, nzPML_2 = cfg.pml_thickness;
    const int m1d = 4, m = 3, ma = 1;   // grading orders: 1D line PML, 3D CPML sigma/kappa, CPML alpha
    const int kf_src = 8;               // hard-source node on the 1D incident line
    const int inj_lo = g.k_src;         // TF/SF plane
    const int inj_hi = Nz + 1 - inj_lo; // second TF/SF plane, used only when use_bottom_tfsf = 1
    const int k_ref = g.k_ref;
    const int k_trn = g.k_trn;
    const int use_bottom_tfsf = 0;
    const int use_ref_incident_for_T = 0;

    const double wmin = 2.0 * pi * cfg.fmin_thz * 1.0e12;
    const double wmax = 2.0 * pi * cfg.fmax_thz * 1.0e12;
    const double wcenter = 0.5 * (wmin + wmax);
    const double tau = 4.0 / (wmax - wmin);   // Gaussian-modulated sine centred on the band, delayed by 4 tau

    // Default step counts: Nz stands for the propagation time across the domain (in steps of a uniform grid). On a
    // graded axis the steps follow the smallest cell, so the proxy is the z length in smallest cells.
    const int nz_time = g.zax.graded ? int(std::ceil(g.zax.length() / dzmin)) : Nz;
    int nmax_cap = cfg.nmax;
    if (nmax_cap <= 0) nmax_cap = std::max(4000, int(12.0 * tau / dt) + 4 * nz_time + 2 * pm + 400);
    int nmin_auto = cfg.nmin_auto;
    if (nmin_auto < 0) nmin_auto = std::max(1800, int(8.0 * tau / dt) + 2 * nz_time + 2 * pm + 200);
    FDTD_CONTRACT_NUMBER("pbc:--radius-um", cfg.radius_um);
    FDTD_CONTRACT_NUMBER("pbc:--height-um", cfg.height_um);
    FDTD_CONTRACT_NUMBER("pbc:--period-um", cfg.period_um);
    FDTD_CONTRACT_NUMBER("pbc:--fmin-thz", cfg.fmin_thz);
    FDTD_CONTRACT_NUMBER("pbc:--fmax-thz", cfg.fmax_thz);
    FDTD_CONTRACT_NUMBER("pbc:--nfreq", cfg.nfreq);
    FDTD_CONTRACT_NUMBER("pbc:--dx-nm", cfg.dx_nm);
    FDTD_CONTRACT_NUMBER("pbc:--dy-nm", cfg.dy_nm);
    FDTD_CONTRACT_NUMBER("pbc:--dz-nm", cfg.dz_nm);
    FDTD_CONTRACT_NUMBER("pbc:--nx", cfg.nx);
    FDTD_CONTRACT_NUMBER("pbc:--ny", cfg.ny);
    FDTD_CONTRACT_NUMBER("pbc:--nz", cfg.nz);
    FDTD_CONTRACT_NUMBER("pbc:--pml-thickness", cfg.pml_thickness);
    FDTD_CONTRACT_NUMBER("pbc:--src-from-pml", cfg.src_from_pml);
    FDTD_CONTRACT_NUMBER("pbc:--src-to-mon", cfg.src_to_mon);
    FDTD_CONTRACT_NUMBER("pbc:--mon-to-obj", cfg.mon_to_obj);
    FDTD_CONTRACT_NUMBER("pbc:--auto-stop-enabled", cfg.auto_stop_enabled);
    FDTD_CONTRACT_NUMBER("pbc:--nmin-auto", cfg.nmin_auto);
    FDTD_CONTRACT_NUMBER("pbc:--check-every", cfg.check_every);
    FDTD_CONTRACT_NUMBER("pbc:--stable-required", cfg.stable_required);
    FDTD_CONTRACT_NUMBER("pbc:--spec-tol", cfg.spec_tol);
    FDTD_CONTRACT_NUMBER("pbc:--field-tol", cfg.field_tol);
    FDTD_CONTRACT_STRING("pbc:--layout", cfg.layout);
    FDTD_CONTRACT_NUMBER("pbc:--n-glass", cfg.n_glass);
    FDTD_CONTRACT_NUMBER("pbc:--air-top", cfg.air_top);
    FDTD_CONTRACT_NUMBER("pbc:--glass-mon", cfg.glass_mon);
    FDTD_CONTRACT_NUMBER("pbc:--glass-tail", cfg.glass_tail);
    FDTD_CONTRACT_NUMBER("pbc:--src-gap", cfg.src_gap);
    FDTD_CONTRACT_NUMBER("pbc:--dft-lmin-nm", cfg.dft_lmin_nm);
    FDTD_CONTRACT_NUMBER("pbc:--dft-lmax-nm", cfg.dft_lmax_nm);
    FDTD_CONTRACT_NUMBER("pbc:--dft-nl", cfg.dft_nl);
    FDTD_CONTRACT_STRING("pbc:--disp", cfg.disp);
    FDTD_CONTRACT_NUMBER("pbc:--z-grading-ratio", cfg.z_grading_ratio);
    FDTD_CONTRACT_NUMBER("pbc:--z-fine-pad", cfg.z_fine_pad);
    FDTD_CONTRACT_NUMBER("pbc:--dft-stride", cfg.dft_stride);
    FDTD_CONTRACT_NUMBER("pbc:--checkpoint-every", cfg.checkpoint_every);
    FDTD_CONTRACT_NUMBER("pbc:--map-enabled", cfg.map_enabled);
    FDTD_CONTRACT_NUMBER("pbc:--map-lambda-nm", cfg.map_lambda_nm);
    FDTD_CONTRACT_NUMBER("pbc:configured-nmax", cfg.nmax);
    FDTD_CONTRACT_NUMBER("pbc:tau", tau);
    FDTD_CONTRACT_NUMBER("pbc:nz-time", nz_time);
    FDTD_CONTRACT_NUMBER("pbc:pm", pm);
    FDTD_CONTRACT_NUMBER("pbc:derived-nmax", nmax_cap);
    FDTD_CONTRACT_NUMBER("pbc:derived-nmin", nmin_auto);
    FDTD_CONTRACT_NUMBER("pbc:dt", dt);
    FDTD_CONTRACT_NUMBER("pbc:cfl", dt * c * std::sqrt(1.0/(g.dx*g.dx) + 1.0/(dzmin*dzmin) + 1.0/(g.dy*g.dy)));
    if (g.zax.graded) {
        std::printf("[z-grading] Nz=%d: coarse %.6g nm, fine %.6g nm, ratio <= %.6g (max neighbour ratio %.9f), ramp %d cells each side,"
                    " pad %d; object E nodes %d..%d, k_src=%d k_ref=%d k_trn=%d; z length %.6g nm (uniform coarse would need %.1f cells);"
                    " dt=%.9e s from the smallest spacing; step-count proxy %d smallest cells\n",
                    Nz, g.dz * 1e9, cfg.dz_fine_nm, cfg.z_grading_ratio, g.zax.max_ratio(),
                    (g.k_obj_lo - cfg.z_fine_pad - 1) - (g.k_ref + cfg.mon_to_obj), cfg.z_fine_pad, g.k_obj_lo, g.k_obj_hi,
                    g.k_src, g.k_ref, g.k_trn, g.zax.length() * 1e9, g.zax.length() / g.dz, dt, nz_time);
    }
    // z_axis.txt: written for a graded axis; FDTD_NU_AXIS_ONLY=1 also writes it for a uniform one and returns here,
    // before any CUDA call (CI compares it with tools/graded_lattice.py, which builds the axis independently).
    const bool axis_only = std::getenv("FDTD_NU_AXIS_ONLY") != nullptr;
    if (g.zax.graded || axis_only) {
        std::ofstream za(cfg.output_dir + "/z_axis.txt");
        za << "# z axis (graded: --dz-fine-nm): k  dH_nm (E node k to k+1, den_hz)  dE_nm (H node k-1 to k, den_ez)  zE_nm  zH_nm\n";
        char b[160];
        for (int k = 0; k <= Nz + 1; ++k) {
            std::snprintf(b, sizeof(b), "%d %.16e %.16e %.16e %.16e\n", k, g.zax.dH[k] * 1e9, g.zax.dE[k] * 1e9, g.zax.zE[k] * 1e9, g.zax.zH[k] * 1e9);
            za << b;
        }
        za << "# Nz " << Nz << " k_src " << g.k_src << " k_ref " << k_ref << " k_trn " << k_trn << " k_obj_lo " << g.k_obj_lo
           << " k_obj_hi " << g.k_obj_hi << "\n";
        char b2[64]; std::snprintf(b2, sizeof(b2), "%.17g", dt); za << "# dt " << b2 << " nmax " << nmax_cap << "\n";
        if (axis_only && cfg.layout == "default") {
            const size_t nall_ = size_t(Nx + 2) * size_t(Nz + 2) * size_t(Ny + 2);
            std::vector<uint8_t> ex_(nall_, 0), ez_(nall_, 0), ey_(nall_, 0);
            if (g_pstruct_on) {
                fill_structure_materials(g, material_z_h, Nx, Nz, Ny, ex_.data(), ez_.data(), ey_.data());
                std::ofstream material(cfg.output_dir + "/structure_material_column.txt");
                material << "# k Ex Ey Ez (-1 at the last plane, where Ez is absent)\n";
                for (int k = 1; k <= Nz + 1; ++k) {
                    const auto id = idx3((Nx + 1) / 2, (Ny + 1) / 2, k, Nz, Ny);
                    material << k << ' ' << int(ex_[id]) << ' ' << int(ey_[id]) << ' '
                             << (k <= Nz ? int(ez_[id]) : -1) << '\n';
                }
            } else {
                fill_default_materials(g, Nx, Nz, Ny, ex_.data(), ez_.data(), ey_.data());
                za << "# drude_Ex_k";
                for (int k = 1; k <= Nz + 1; ++k) if (ex_[idx3(1, 1, k, Nz, Ny)] == EX_MAT_DRUDE) za << " " << k;
                za << "\n";
            }
        }
    }
    if (axis_only) {
        std::printf("[axis-only] Nx=%d dx_nm=%.17g Ny=%d dy_nm=%.17g\n", Nx, g.dx * 1e9, Ny, g.dy * 1e9);
        std::printf("[z-grading] FDTD_NU_AXIS_ONLY: wrote %s/z_axis.txt (no CUDA call was made)\n", cfg.output_dir.c_str());
        return 0;
    }

    const real_t DA = real_t(1.0f), DB = real_t(dt / muo);
    const double sigmax1d = fdtd::Line1DPml::sigma_max(m1d, muo, epso, g.dz);
    // 1D-line PML conductivity profiles from source.hpp. The PBC incident line is in vacuum, so eps_bg = 1.
    // pbc_endpoint_zeroing = true is not a physical choice; it keeps this scene's validated results bit for bit
    // (the open-space scene does not zero the endpoint).
    fdtd::Line1DPml pml1d;
    pml1d.pm = pm;
    pml1d.m1d = m1d;
    pml1d.sigmax1d = sigmax1d;
    pml1d.muo_over_epso = muo / epso;
    pml1d.eps_bg = 1.0;
    pml1d.pbc_endpoint_zeroing = true;
#ifdef FDTD_U5B_BREAK
    // test hook for a reverse test (proves this header is on the path); never set in production
    pml1d.sigmax1d = sigmax1d * 0.5;
#endif
    // FDTD_LINE1D_BUG=1: test hook for the reverse test of limitations section 3 (never set in production): the
    // absorbing ends of the 1-D incident line get no conductivity, so a pulse that reaches an end comes back.
    if (std::getenv("FDTD_LINE1D_BUG")) {
        pml1d.sigmax1d = 0.0;
        std::printf("[LINE1D] *** TOOTH: FDTD_LINE1D_BUG, the 1-D incident line's absorbing ends are switched off ***\n");
    }
    // 3D CPML along z
    const double sig_z_max = 0.75 * (0.8 * double(m + 1) / (g.dz * std::sqrt(muo / epso)));
    const double alpha_z_max = 0.24, kappa_z_max = 15.0;

    // Geometry audit (item B1): host only, before the first allocation / CUDA call. Unset: nothing changes.
    if (const char *ga = std::getenv("FDTD_GEOM_AUDIT"))
        return geom_audit_pbc(ga, cfg, g, pm, nzPML_1, nzPML_2, kf_src, inj_lo, inj_hi, use_bottom_tfsf, k_ref, k_trn, pml1d);

    size_t nall = size_t(Nx + 2) * size_t(Nz + 2) * size_t(Ny + 2);   // the global grid (host-side maps)
    const bool sub_on = (cfg.layout == "substrate");

    // ---- MG2: devices (FDTD_PBC_DEVICES=N, default 1). devs[q] is the CUDA id of device index q; with one device
    // it is the current device and nothing is ever cudaSetDevice'd (the MG1 path). ----
    int ndev = 1;
    if (const char *e = std::getenv("FDTD_PBC_DEVICES")) {
        ndev = std::atoi(e);
        if (ndev < 1) throw std::runtime_error("FDTD_PBC_DEVICES must be >= 1");
    }
    const bool multi = ndev > 1;
    std::vector<int> devs(ndev, 0);
    {
        int cur = 0; CUDA_CHECK(cudaGetDevice(&cur));
        if (!multi) devs[0] = cur;
        else {
            int cnt = 0; CUDA_CHECK(cudaGetDeviceCount(&cnt));
            if (cnt < ndev) throw std::runtime_error("FDTD_PBC_DEVICES=" + std::to_string(ndev) + " but only " + std::to_string(cnt) +
                                                     " CUDA device(s) are visible (CUDA_VISIBLE_DEVICES?)");
            for (int q = 0; q < ndev; ++q) devs[q] = q;
            if (sub_on) throw std::runtime_error("--layout substrate is not implemented with FDTD_PBC_DEVICES > 1 (first version)");
            CUDA_CHECK(cudaSetDevice(devs[0]));
        }
    }
    // ---- MG1: z-slab domains (FDTD_PBC_DOMAINS / FDTD_PBC_SPLIT; default one domain = the original grid) ----
    std::vector<PbcDomain> dom = mg_plan_domains(Nz, nzPML_1, nzPML_2, inj_lo, inj_hi, use_bottom_tfsf, k_ref, k_trn, kf_src,
                                                 sub_on, g_sub.k_R, g_sub.k_T, ndev, Nx, Ny);
    const int ndom = int(dom.size());
    // FDTD_PBC_DOM_DEV=q0,q1,...: the device index of every domain (including several domains per device);
    // non-decreasing, starting at 0, every device index 0..N-1 used (each device holds one contiguous run of domains).
    // Unset: one domain per device (domain d on device d), exactly MG2.
    std::vector<int> dom_dev;
    if (const char *e = std::getenv("FDTD_PBC_DOM_DEV")) {
        std::string sl(e); std::replace(sl.begin(), sl.end(), ',', ' '); std::istringstream is(sl); int v;
        while (is >> v) dom_dev.push_back(v);
        bool ok = int(dom_dev.size()) == ndom && !dom_dev.empty() && dom_dev[0] == 0 && dom_dev.back() == ndev - 1;
        for (size_t d = 1; ok && d < dom_dev.size(); ++d) ok = dom_dev[d] == dom_dev[d - 1] || dom_dev[d] == dom_dev[d - 1] + 1;
        if (!ok) throw std::runtime_error("FDTD_PBC_DOM_DEV must list " + std::to_string(ndom) + " device indices, non-decreasing in steps of 0 or 1 from 0 to " +
                                          std::to_string(ndev - 1) + " (got \"" + std::string(e) + "\")");
    }
    if (multi && ndom != ndev && dom_dev.empty())
        throw std::runtime_error("FDTD_PBC_DEVICES=" + std::to_string(ndev) + " needs exactly " + std::to_string(ndev) + " domains, FDTD_PBC_SPLIT gives " + std::to_string(ndom) +
                                 " (or FDTD_PBC_DOM_DEV)");
    for (int d = 0; d < ndom; ++d) { dom[d].dvi = !multi ? 0 : dom_dev.empty() ? d : dom_dev[d]; dom[d].dev = devs[dom[d].dvi]; }
    if (!dom_dev.empty()) { std::string m; for (int d = 0; d < ndom; ++d) m += (d ? "," : "") + std::to_string(dom[d].dvi); std::printf("[mg] domain -> device index: [%s]\n", m.c_str()); }
    // Reverse-test hooks for the multi-domain gates (never set in production): skip_h_halo drops the H halo
    // copies; local_k makes the fused kernels test the CPML ranges with the local k; no_wait (MG2) drops the
    // cudaStreamWaitEvent before every halo copy (the copy may read a plane the neighbour has not finished) and
    // the wait of the consuming kernel on the copy (it may read a ghost plane not yet arrived).
    // All are no-ops with one domain (no_wait also with one device).
    bool mg_bug_skip_h_halo = false, mg_bug_local_k = false, mg_bug_no_wait = false;
    if (const char *e = std::getenv("FDTD_PBC_MG_BUG")) {
        if (!std::strcmp(e, "skip_h_halo")) mg_bug_skip_h_halo = true;
        else if (!std::strcmp(e, "local_k")) mg_bug_local_k = true;
        else if (!std::strcmp(e, "no_wait")) mg_bug_no_wait = true;
        else throw std::runtime_error("FDTD_PBC_MG_BUG must be skip_h_halo, local_k or no_wait");
        std::printf("[mg] bug=%s\n", e);
    }
    // MG2 options: FDTD_PBC_MG_OVERLAP=0/1 (default 1: boundary planes first, halo copy overlaps the interior);
    // FDTD_PBC_MG_GRAPH=0/1 (default 0: with several devices the fixed-length run issues the graph-mode launches
    // directly instead of capturing a multi-device graph); FDTD_PBC_MG_COPY=peer|uva (default peer:
    // cudaMemcpy3DPeerAsync; uva: cudaMemcpy2DAsync with cudaMemcpyDefault -- also used under graph capture).
    bool mg_overlap = true, mg_graph_capture = false, mg_copy_uva = false;
    if (const char *e = std::getenv("FDTD_PBC_MG_OVERLAP")) mg_overlap = std::atoi(e) != 0;
    if (const char *e = std::getenv("FDTD_PBC_MG_GRAPH")) mg_graph_capture = std::atoi(e) != 0;
    if (const char *e = std::getenv("FDTD_PBC_MG_COPY")) {
        if (!std::strcmp(e, "uva")) mg_copy_uva = true;
        else if (!std::strcmp(e, "peer")) mg_copy_uva = false;
        else throw std::runtime_error("FDTD_PBC_MG_COPY must be peer or uva");
    }
    if (mg_graph_capture) mg_copy_uva = true;
    {
        std::string s0 = "[", s1 = "[";
        for (int d = 0; d < ndom; ++d) { s0 += (d ? "," : "") + std::to_string(dom[d].k0); s1 += (d ? "," : "") + std::to_string(dom[d].Nz); }
        std::printf("[mg] domains=%d  split k0=%s]  Nz=%s]\n", ndom, s0.c_str(), s1.c_str());
    }
#if defined(FDTD_PBC_FASTDIV) && !defined(FDTD_PBC_REMAP)
    if (ndom > 1) throw std::runtime_error("FDTD_PBC_FASTDIV (single magic divisor Nz*Ny) is not implemented for FDTD_PBC_DOMAINS > 1");
#endif
    // ---- MG2: peer access between the devices that exchange data (neighbouring domains; the k_trn owner and the
    // k_ref owner for the monitor partials). canAccessPeer must be 1 both ways. ----
    std::vector<int> peer_ok(size_t(ndev) * ndev, 1);
    if (multi) {
        for (int a = 0; a < ndev; ++a) for (int b = 0; b < ndev; ++b) {
            if (a == b) continue;
            int ok = 0; CUDA_CHECK(cudaDeviceCanAccessPeer(&ok, devs[a], devs[b])); peer_ok[size_t(a) * ndev + b] = ok;
        }
    }
    {
        std::string mtx;
        for (int a = 0; a < ndev; ++a) { mtx += (a ? " ; " : ""); for (int b = 0; b < ndev; ++b) mtx += (b ? "," : "") + std::to_string(peer_ok[size_t(a) * ndev + b]); }
        std::string ids; for (int q = 0; q < ndev; ++q) ids += (q ? "," : "") + std::to_string(devs[q]);
        std::printf("[mg] devices=%d  ids=[%s]  canAccessPeer=[%s]  copy=%s\n", ndev, ids.c_str(), mtx.c_str(), multi ? (mg_copy_uva ? "uva" : "peer") : "d2d");
        std::printf("[mg] overlap=%s  graph=%s\n", (multi && mg_overlap) ? "on" : "off",
                    !multi ? (cfg.auto_stop_enabled ? "n/a (stream loop)" : "capture") : mg_graph_capture ? "capture" : (cfg.auto_stop_enabled ? "n/a (stream loop)" : "direct launches"));
    }
    auto mg_enable_peer = [&](int a, int b) {   // device indices; enables a <-> b
        if (a == b) return;
        if (!peer_ok[size_t(a) * ndev + b] || !peer_ok[size_t(b) * ndev + a])
            throw std::runtime_error("FDTD_PBC_DEVICES: devices " + std::to_string(devs[a]) + " and " + std::to_string(devs[b]) +
                                     " cannot access each other's memory (cudaDeviceCanAccessPeer = 0); use a node whose GPUs are peers");
        for (int q = 0; q < 2; ++q) {
            const int me = q ? b : a, other = q ? a : b;
            MgDevScope sc(devs[me]);
            const cudaError_t e = cudaDeviceEnablePeerAccess(devs[other], 0);
            if (e == cudaErrorPeerAccessAlreadyEnabled) { (void)cudaGetLastError(); continue; }
            CUDA_CHECK(e);
        }
    };
    if (multi) for (int d = 0; d + 1 < ndom; ++d) mg_enable_peer(dom[d].dvi, dom[d + 1].dvi);
    // The domain that owns a plane (global k in k0+1 .. k0+Nz) and the plane's local index.
    auto mg_owner = [&](int k) -> int {
        for (int d = 0; d < ndom; ++d) if (k >= dom[d].k0 + 1 && k <= dom[d].k0 + dom[d].Nz) return d;
        throw std::runtime_error("MG1: plane k = " + std::to_string(k) + " is owned by no domain");
    };
    // MG2: the R/T monitors (block partials, plane averages, DFT accumulators, envelope) live on the device of the
    // domain owning k_ref; the k_trn owner only computes its plane's partials when it is another device.
    const int mon_dvi = dom[mg_owner(k_ref)].dvi, trn_dvi = dom[mg_owner(k_trn)].dvi;
    const int mon_dev = devs[mon_dvi];
    if (multi && trn_dvi != mon_dvi) mg_enable_peer(trn_dvi, mon_dvi);
    if (multi) std::printf("[mg] monitors on device %d (k_ref owner); k_trn owner device %d%s\n", mon_dev, devs[trn_dvi],
                           trn_dvi != mon_dvi ? " (partials copied per step)" : "");

    // Substrate layout: no Drude cell exists, so the dispersion psi is never touched (the kernel reads it only
    //   if mat == DRUDE) and gets a 1-element allocation.
    // CPML psi is stored per z slab in every layout, (Nx+2)(P+2)(Ny+2) values per slab; only the domain owning a
    //   slab allocates it (the others get 1 element -- except with the local_k bug hook, which makes every domain
    //   touch the slab arrays, so they are then allocated everywhere to keep the hook in bounds).
    const size_t npsi1 = size_t(Nx + 2) * size_t(nzPML_1 + 2) * size_t(Ny + 2);
    const size_t npsi2 = size_t(Nx + 2) * size_t(nzPML_2 + 2) * size_t(Ny + 2);
    for (int d = 0; d < ndom; ++d) {
        PbcDomain &D = dom[d];
        MgDevScope dsc(D.dev);   // MG2: every array of domain d on device d
        D.nall = size_t(Nx + 2) * size_t(D.Nz + 2) * size_t(Ny + 2);
        D.Hx = dmalloc_real(D.nall); D.Hz = dmalloc_real(D.nall); D.Hy = dmalloc_real(D.nall);
        D.Ex = dmalloc_real(D.nall); D.Ez = dmalloc_real(D.nall); D.Ey = dmalloc_real(D.nall);
        D.ex_mat_id = dmalloc_u8(D.nall); D.ez_mat_id = dmalloc_u8(D.nall); D.ey_mat_id = dmalloc_u8(D.nall);
        const size_t nplrc_d = sub_on ? size_t(1) : D.nall;
        D.psi_plrc_ex = dmalloc_real(nplrc_d); D.psi_plrc_ez = dmalloc_real(nplrc_d); D.psi_plrc_ey = dmalloc_real(nplrc_d);
        const size_t np1 = (d == 0 || mg_bug_local_k) ? npsi1 : size_t(1);
        const size_t np2 = (d == ndom - 1 || mg_bug_local_k) ? npsi2 : size_t(1);
        D.psi_Exz_1 = dmalloc_real(np1); D.psi_Exz_2 = dmalloc_real(np2); D.psi_Eyz_1 = dmalloc_real(np1); D.psi_Eyz_2 = dmalloc_real(np2);
        D.psi_Hxz_1 = dmalloc_real(np1); D.psi_Hxz_2 = dmalloc_real(np2); D.psi_Hyz_1 = dmalloc_real(np1); D.psi_Hyz_2 = dmalloc_real(np2);
    }
    if (sub_on) std::printf("[substrate] cells=%zu  field+mat bytes=%.3f GB  psi bytes=%.3f GB\n", nall,
                double(nall) * (6.0 * sizeof(real_t) + 3.0) / 1e9, double(4 * (npsi1 + npsi2)) * sizeof(real_t) / 1e9);

    std::vector<uint8_t> h_ex_mat_id(nall, EX_MAT_AIR);
    std::vector<uint8_t> h_ez_mat_id(nall, EZ_MAT_AIR);
    std::vector<uint8_t> h_ey_mat_id(nall, EY_MAT_AIR);

    // Material tables, rows 0 (air) and 1 (Drude, PLRC coefficients). With --disp ccpr the Drude row is
    // overwritten below; the substrate layout fills rows 2 and 3.
    ExMaterialCoeff h_ex_material_table[4]{};
    real_t ex_air_space_dummy = real_t(0.0f);
    assign_dielectric_coeff(h_ex_material_table[EX_MAT_AIR].ca, h_ex_material_table[EX_MAT_AIR].cb, h_ex_material_table[EX_MAT_AIR].cc,
                            ex_air_space_dummy, dt, epso, 1.0);
    h_ex_material_table[EX_MAT_AIR].crec = real_t(0.0f);
    h_ex_material_table[EX_MAT_AIR].dchi = real_t(0.0f);
    h_ex_material_table[EX_MAT_AIR].dxi = real_t(0.0f);
    real_t ex_drude_space_dummy = real_t(0.0f);
    assign_drude_coeff(h_ex_material_table[EX_MAT_DRUDE].ca, h_ex_material_table[EX_MAT_DRUDE].cb, h_ex_material_table[EX_MAT_DRUDE].cc,
                       ex_drude_space_dummy,
                       h_ex_material_table[EX_MAT_DRUDE].crec, h_ex_material_table[EX_MAT_DRUDE].dchi, h_ex_material_table[EX_MAT_DRUDE].dxi,
                       dt, epso, cfg.eps_inf, wp, gamma);
    mg_to_symbol_all(devs, c_ex_material_table, h_ex_material_table, sizeof(h_ex_material_table));

    EzMaterialCoeff h_ez_material_table[4]{};
    real_t ez_air_space_dummy = real_t(0.0f);
    assign_dielectric_coeff(h_ez_material_table[EZ_MAT_AIR].ca, h_ez_material_table[EZ_MAT_AIR].cb, h_ez_material_table[EZ_MAT_AIR].cc,
                            ez_air_space_dummy, dt, epso, 1.0);
    h_ez_material_table[EZ_MAT_AIR].crec = real_t(0.0f);
    h_ez_material_table[EZ_MAT_AIR].dchi = real_t(0.0f);
    h_ez_material_table[EZ_MAT_AIR].dxi = real_t(0.0f);
    real_t ez_drude_space_dummy = real_t(0.0f);
    assign_drude_coeff(h_ez_material_table[EZ_MAT_DRUDE].ca, h_ez_material_table[EZ_MAT_DRUDE].cb, h_ez_material_table[EZ_MAT_DRUDE].cc,
                       ez_drude_space_dummy,
                       h_ez_material_table[EZ_MAT_DRUDE].crec, h_ez_material_table[EZ_MAT_DRUDE].dchi, h_ez_material_table[EZ_MAT_DRUDE].dxi,
                       dt, epso, cfg.eps_inf, wp, gamma);
    mg_to_symbol_all(devs, c_ez_material_table, h_ez_material_table, sizeof(h_ez_material_table));

    EyMaterialCoeff h_ey_material_table[4]{};
    real_t ey_air_space_dummy = real_t(0.0f);
    assign_dielectric_coeff(h_ey_material_table[EY_MAT_AIR].ca, h_ey_material_table[EY_MAT_AIR].cb, h_ey_material_table[EY_MAT_AIR].cc,
                            ey_air_space_dummy, dt, epso, 1.0);
    h_ey_material_table[EY_MAT_AIR].crec = real_t(0.0f);
    h_ey_material_table[EY_MAT_AIR].dchi = real_t(0.0f);
    h_ey_material_table[EY_MAT_AIR].dxi = real_t(0.0f);
    real_t ey_drude_space_dummy = real_t(0.0f);
    assign_drude_coeff(h_ey_material_table[EY_MAT_DRUDE].ca, h_ey_material_table[EY_MAT_DRUDE].cb, h_ey_material_table[EY_MAT_DRUDE].cc,
                       ey_drude_space_dummy,
                       h_ey_material_table[EY_MAT_DRUDE].crec, h_ey_material_table[EY_MAT_DRUDE].dchi, h_ey_material_table[EY_MAT_DRUDE].dxi,
                       dt, epso, cfg.eps_inf, wp, gamma);
    mg_to_symbol_all(devs, c_ey_material_table, h_ey_material_table, sizeof(h_ey_material_table));

    // ---- CCPR coefficients (replace the Drude row of the three tables unless --disp plrc) ----
    //   The built-in Drude is written as two real poles: a = -gamma with c = -wp^2/(2 gamma), and a = 0.
    //   An a = 0 pole has alpha = 1 and only contributes through beta (denE), so it is not stored.
    bool pq_mp = false;
    int pq_np_eff = 0, pq_real_only = 1;
    if (cfg.disp == "ccpr") {
        double eps_inf_d = cfg.eps_inf;
        int np_all = 2;
        double a_re[FDTD_CQ_MAXP] = {}, a_im[FDTD_CQ_MAXP] = {}, c_re[FDTD_CQ_MAXP] = {}, c_im[FDTD_CQ_MAXP] = {};
        a_re[0] = -gamma; a_re[1] = 0.0;
        c_re[0] = -(wp * wp) / (2.0 * gamma); c_re[1] = -c_re[0];
        if (cfg.material_json != "none") {
            CqFile f;
            if (!cq_load_json(cfg.material_json.c_str(), &f)) throw std::runtime_error("material JSON load failed: " + cfg.material_json);
            if (f.is_drude) {
                wp = f.wp; gamma = f.gamma; eps_inf_d = f.eps_inf;
                a_re[0] = -gamma; a_im[0] = 0.0; a_re[1] = 0.0; a_im[1] = 0.0;
                c_re[0] = -(wp * wp) / (2.0 * gamma); c_im[0] = 0.0; c_re[1] = -c_re[0]; c_im[1] = 0.0;
                std::printf("[MATJSON] %s  model=drude  wp=%.17e  gamma=%.17e  eps_inf=%.17e\n", cfg.material_json.c_str(), wp, gamma, eps_inf_d);
            } else {
                eps_inf_d = f.eps_inf; np_all = f.np;
                for (int m = 0; m < f.np; ++m) { a_re[m] = f.ar[m]; a_im[m] = f.ai[m]; c_re[m] = f.cr[m]; c_im[m] = f.ci[m]; }
                std::printf("[MATJSON] %s  model=pole_residue  np=%d  eps_inf=%.17e\n", cfg.material_json.c_str(), f.np, f.eps_inf);
                for (int m = 0; m < f.np; ++m)
                    std::printf("[MATJSON]   pole %d  a=(%.17e,%.17e)  c=(%.17e,%.17e)\n", m, a_re[m], a_im[m], c_re[m], c_im[m]);
            }
        }
        double sum_beta_re = 0.0;
        double h_crec[FDTD_CQ_MAXP] = {}, h_ai[FDTD_CQ_MAXP] = {}, h_gr[FDTD_CQ_MAXP] = {}, h_gi[FDTD_CQ_MAXP] = {};
        for (int m = 0; m < np_all; ++m) {
            const double dr = 1.0 - 0.5 * a_re[m] * dt, di = -0.5 * a_im[m] * dt;
            const double nr = 1.0 + 0.5 * a_re[m] * dt, ni =  0.5 * a_im[m] * dt;
            const double d2 = dr * dr + di * di;
            const double ar = (nr * dr + ni * di) / d2, ai = (ni * dr - nr * di) / d2;
            const double br0 = 0.5 * c_re[m] * dt, bi0 = 0.5 * c_im[m] * dt;
            const double br = (br0 * dr + bi0 * di) / d2, bi = (bi0 * dr - br0 * di) / d2;
            sum_beta_re += br;
            const double am = std::sqrt(ar * ar + ai * ai);
            if (!(am <= 1.0 + 1.0e-12)) throw std::runtime_error("CCPR: |alpha| > 1 (pole not passive)");
            std::printf("   CCPR pole %d: a=(%.10e,%.10e)  alpha=(%.17e,%.17e)  beta=(%.17e,%.17e)%s\n", m, a_re[m], a_im[m], ar, ai, br, bi,
                        (a_re[m] == 0.0 && a_im[m] == 0.0) ? "  [a=0: alpha=1, Q does not feed back -> not stored]" : "");
            if (a_re[m] == 0.0 && a_im[m] == 0.0) continue;
            if (pq_np_eff >= FDTD_CQ_MAXP) throw std::runtime_error("CCPR: too many poles");
            // g = 2 (1 - alpha) beta
            const double omr = 1.0 - ar, omi = -ai;
            h_crec[pq_np_eff] = ar; h_ai[pq_np_eff] = ai;
            h_gr[pq_np_eff] = 2.0 * (omr * br - omi * bi); h_gi[pq_np_eff] = 2.0 * (omr * bi + omi * br);
            if (ai != 0.0 || bi != 0.0) pq_real_only = 0;
            ++pq_np_eff;
        }
        const double denE = eps_inf_d + 2.0 * sum_beta_re;
        if (!(denE > 0.0)) throw std::runtime_error("CCPR: denE <= 0");
        const double ca_d = (eps_inf_d - 2.0 * sum_beta_re) / denE, cb_d = (dt / epso) / denE, cc_d = 1.0 / denE;
        std::printf("CCPR (PBC, M2): np=%d effective=%d real_only=%d  eps_inf=%.9f  denE=%.17e  ca=%.17e  cb=%.17e\n",
                    np_all, pq_np_eff, pq_real_only, eps_inf_d, denE, ca_d, cb_d);
        real_t t_crec[FDTD_CQ_MAXP], t_ai[FDTD_CQ_MAXP], t_dxi[FDTD_CQ_MAXP], t_dchi[FDTD_CQ_MAXP], t_gi[FDTD_CQ_MAXP], t_gi2[FDTD_CQ_MAXP];
        for (int m = 0; m < FDTD_CQ_MAXP; ++m) {
            t_crec[m] = real_t(h_crec[m]); t_ai[m] = real_t(h_ai[m]); t_dxi[m] = real_t(h_gr[m]); t_dchi[m] = real_t(2.0 * h_gr[m]);
            t_gi[m] = real_t(h_gi[m]); t_gi2[m] = real_t(2.0 * h_gi[m]);
        }
        h_ex_material_table[EX_MAT_DRUDE].ca = real_t(ca_d); h_ex_material_table[EX_MAT_DRUDE].cb = real_t(cb_d); h_ex_material_table[EX_MAT_DRUDE].cc = real_t(cc_d);
        h_ez_material_table[EZ_MAT_DRUDE].ca = real_t(ca_d); h_ez_material_table[EZ_MAT_DRUDE].cb = real_t(cb_d); h_ez_material_table[EZ_MAT_DRUDE].cc = real_t(cc_d);
        h_ey_material_table[EY_MAT_DRUDE].ca = real_t(ca_d); h_ey_material_table[EY_MAT_DRUDE].cb = real_t(cb_d); h_ey_material_table[EY_MAT_DRUDE].cc = real_t(cc_d);
        h_ex_material_table[EX_MAT_DRUDE].crec = t_crec[0]; h_ex_material_table[EX_MAT_DRUDE].dxi = t_dxi[0]; h_ex_material_table[EX_MAT_DRUDE].dchi = t_dchi[0];
        h_ez_material_table[EZ_MAT_DRUDE].crec = t_crec[0]; h_ez_material_table[EZ_MAT_DRUDE].dxi = t_dxi[0]; h_ez_material_table[EZ_MAT_DRUDE].dchi = t_dchi[0];
        h_ey_material_table[EY_MAT_DRUDE].crec = t_crec[0]; h_ey_material_table[EY_MAT_DRUDE].dxi = t_dxi[0]; h_ey_material_table[EY_MAT_DRUDE].dchi = t_dchi[0];
        mg_to_symbol_all(devs, c_ex_material_table, h_ex_material_table, sizeof(h_ex_material_table));
        mg_to_symbol_all(devs, c_ez_material_table, h_ez_material_table, sizeof(h_ez_material_table));
        mg_to_symbol_all(devs, c_ey_material_table, h_ey_material_table, sizeof(h_ey_material_table));
        mg_to_symbol_all(devs, c_pq_np, &pq_np_eff, sizeof(int));
        mg_to_symbol_all(devs, c_pq_real_only, &pq_real_only, sizeof(int));
        mg_to_symbol_all(devs, c_pq_crec, t_crec, sizeof(t_crec));
        mg_to_symbol_all(devs, c_pq_ai, t_ai, sizeof(t_ai));
        mg_to_symbol_all(devs, c_pq_dxi, t_dxi, sizeof(t_dxi));
        mg_to_symbol_all(devs, c_pq_dchi, t_dchi, sizeof(t_dchi));
        mg_to_symbol_all(devs, c_pq_gi, t_gi, sizeof(t_gi));
        mg_to_symbol_all(devs, c_pq_gi2, t_gi2, sizeof(t_gi2));
        pq_mp = (pq_np_eff > 1) || !pq_real_only || cfg.force_mp;
        if (pq_np_eff == 0) throw std::runtime_error("CCPR: no effective pole (only a = 0 poles)");
    } else {
        std::printf("Dispersion: PLRC (--disp plrc; v1 / M1 numerics)\n");
    }
    // Extra pole storage only on the multi-pole path, and full-size only in the default layout (the substrate
    // layout has no dispersive cell). re: poles 1..np-1; im: all poles, only if some pole is complex.
    const size_t pq_n = (pq_mp && !sub_on) ? nall : size_t(1);
    const size_t n_re = pq_mp ? pq_n * size_t(std::max(1, pq_np_eff - 1)) : size_t(1);
    const size_t n_im = (pq_mp && !pq_real_only) ? pq_n * size_t(pq_np_eff) : size_t(1);
    for (PbcDomain &D : dom) {   // per domain: the same sizes with the domain's own cell count
        MgDevScope dsc(D.dev);
        D.pq_n = (pq_mp && !sub_on) ? D.nall : size_t(1);
        const size_t n_re_d = pq_mp ? D.pq_n * size_t(std::max(1, pq_np_eff - 1)) : size_t(1);
        const size_t n_im_d = (pq_mp && !pq_real_only) ? D.pq_n * size_t(pq_np_eff) : size_t(1);
        D.pq_re_ex = dmalloc_real(n_re_d); D.pq_re_ez = dmalloc_real(n_re_d); D.pq_re_ey = dmalloc_real(n_re_d);
        D.pq_im_ex = dmalloc_real(n_im_d); D.pq_im_ez = dmalloc_real(n_im_d); D.pq_im_ey = dmalloc_real(n_im_d);
    }
    std::printf("Dispersion path: %s  (extra psi arrays: re %zu, im %zu elements per component)\n",
                cfg.disp == "plrc" ? "PLRC" : (pq_mp ? "CCPR multi-pole (B)" : "CCPR single real pole (A)"), pq_mp ? n_re : size_t(0), pq_mp ? n_im : size_t(0));


    real_t *den_hx = umalloc_real(Nx + 2), *den_hz = umalloc_real(Nz + 2), *den_hy = umalloc_real(Ny + 2);
    real_t *den_ex = umalloc_real(Nx + 2), *den_ez = umalloc_real(Nz + 2), *den_ey = umalloc_real(Ny + 2);
    real_t *sige_z_PML_1 = umalloc_real(nzPML_1 + 1), *alphae_z_PML_1 = umalloc_real(nzPML_1 + 1), *kappae_z_PML_1 = umalloc_real(nzPML_1 + 1), *be_z_1 = umalloc_real(nzPML_1 + 1), *ce_z_1 = umalloc_real(nzPML_1 + 1);
    real_t *sigh_z_PML_1 = umalloc_real(nzPML_1 + 1), *alphah_z_PML_1 = umalloc_real(nzPML_1 + 1), *kappah_z_PML_1 = umalloc_real(nzPML_1 + 1), *bh_z_1 = umalloc_real(nzPML_1 + 1), *ch_z_1 = umalloc_real(nzPML_1 + 1);
    real_t *sige_z_PML_2 = umalloc_real(nzPML_2 + 1), *alphae_z_PML_2 = umalloc_real(nzPML_2 + 1), *kappae_z_PML_2 = umalloc_real(nzPML_2 + 1), *be_z_2 = umalloc_real(nzPML_2 + 1), *ce_z_2 = umalloc_real(nzPML_2 + 1);
    real_t *sigh_z_PML_2 = umalloc_real(nzPML_2 + 1), *alphah_z_PML_2 = umalloc_real(nzPML_2 + 1), *kappah_z_PML_2 = umalloc_real(nzPML_2 + 1), *bh_z_2 = umalloc_real(nzPML_2 + 1), *ch_z_2 = umalloc_real(nzPML_2 + 1);
    real_t *Exinc = dmalloc_real(Nz + 2), *Hyinc = dmalloc_real(Nz + 2), *caexinc = dmalloc_real(Nz + 2), *cbexinc = dmalloc_real(Nz + 2), *dahyinc = dmalloc_real(Nz + 2), *dbhyinc = dmalloc_real(Nz + 2);
    real_t *Exrinc = dmalloc_real(pm + 1), *Exlinc = dmalloc_real(pm + 1), *caexr = dmalloc_real(pm + 1), *cbexr = dmalloc_real(pm + 1), *caexl = dmalloc_real(pm + 1), *cbexl = dmalloc_real(pm + 1);
    real_t *Hyrinc = dmalloc_real(pm + 1), *Hylinc = dmalloc_real(pm + 1), *dahyr = dmalloc_real(pm + 1), *dbhyr = dmalloc_real(pm + 1), *dahyl = dmalloc_real(pm + 1), *dbhyl = dmalloc_real(pm + 1);
    std::vector<real_t> h_caexinc(Nz + 2, real_t(0)), h_cbexinc(Nz + 2, real_t(0)), h_dahyinc(Nz + 2, real_t(0)), h_dbhyinc(Nz + 2, real_t(0));
    std::vector<real_t> h_caexr(pm + 1, real_t(0)), h_cbexr(pm + 1, real_t(0)), h_caexl(pm + 1, real_t(0)), h_cbexl(pm + 1, real_t(0));
    std::vector<real_t> h_dahyr(pm + 1, real_t(0)), h_dbhyr(pm + 1, real_t(0)), h_dahyl(pm + 1, real_t(0)), h_dbhyl(pm + 1, real_t(0));
    real_t *freq_thz = umalloc_real(cfg.nfreq + 1), *omega = umalloc_real(cfg.nfreq + 1);
    real_t *pulse_table_dev = nullptr;
    int *step_dev = nullptr;
    cfloat *phase_field_table_dev = nullptr;
    // MG2: the monitor state below is allocated on the monitor device (mon_dev; the current device with one device)
    cfloat *phase = nullptr, *wstep = nullptr;
    cfloat *Ex_ref_c = nullptr, *Hy_ref_c = nullptr, *Ex_trn_c = nullptr, *Hy_trn_c = nullptr;
    cfloat *Ex_inc_ref_c = nullptr, *Hy_inc_ref_c = nullptr, *Ex_inc_trn_c = nullptr, *Hy_inc_trn_c = nullptr;
    {
        MgDevScope msc(mon_dev);
        phase = dmalloc_cdouble(cfg.nfreq + 1); wstep = dmalloc_cdouble(cfg.nfreq + 1);
        Ex_ref_c = dmalloc_cdouble(cfg.nfreq + 1); Hy_ref_c = dmalloc_cdouble(cfg.nfreq + 1); Ex_trn_c = dmalloc_cdouble(cfg.nfreq + 1); Hy_trn_c = dmalloc_cdouble(cfg.nfreq + 1);
        Ex_inc_ref_c = dmalloc_cdouble(cfg.nfreq + 1); Hy_inc_ref_c = dmalloc_cdouble(cfg.nfreq + 1); Ex_inc_trn_c = dmalloc_cdouble(cfg.nfreq + 1); Hy_inc_trn_c = dmalloc_cdouble(cfg.nfreq + 1);
    }
    std::vector<cfloat> h_phase(cfg.nfreq + 1, cfloat(real_t(0), real_t(0))), h_wstep(cfg.nfreq + 1, cfloat(real_t(0), real_t(0)));
    cfloat *h_Ex_ref_c = hmalloc_cdouble(cfg.nfreq + 1), *h_Hy_ref_c = hmalloc_cdouble(cfg.nfreq + 1), *h_Ex_trn_c = hmalloc_cdouble(cfg.nfreq + 1), *h_Hy_trn_c = hmalloc_cdouble(cfg.nfreq + 1);
    cfloat *h_Ex_inc_ref_c = hmalloc_cdouble(cfg.nfreq + 1), *h_Hy_inc_ref_c = hmalloc_cdouble(cfg.nfreq + 1), *h_Ex_inc_trn_c = hmalloc_cdouble(cfg.nfreq + 1), *h_Hy_inc_trn_c = hmalloc_cdouble(cfg.nfreq + 1);
    cfloat *Ey_field_c = nullptr, *Hy_field_c = nullptr, *Ex_field_c = nullptr;
    if (cfg.field_monitor_enabled) {
        size_t nplane = size_t(Nz) * size_t(Ny);
        Ey_field_c = umalloc_cdouble(nplane);
        Hy_field_c = umalloc_cdouble(nplane);
        Ex_field_c = umalloc_cdouble(nplane);
    }
    std::vector<double> R_P_curr(cfg.nfreq + 1, 0.0), T_P_curr(cfg.nfreq + 1, 0.0), inc_strength(cfg.nfreq + 1, 0.0);
    std::vector<double> R_P_prev(cfg.nfreq + 1, 0.0), T_P_prev(cfg.nfreq + 1, 0.0);
    const int monitor_reduce_blocks = std::max(1, std::min(1024, (Nx * Ny + 255) / 256));
    double *sum_ex_ref_blk = nullptr, *sum_hy_ref_blk = nullptr, *sum_ex_trn_blk = nullptr, *sum_hy_trn_blk = nullptr;
    double *sum_abs_ex_ref_blk = nullptr, *sum_abs_hy_ref_blk = nullptr, *sum_abs_ex_trn_blk = nullptr, *sum_abs_hy_trn_blk = nullptr;
    double *monitor_plane_avg = nullptr, *monitor_envelope_dev = nullptr;
    double *mg_trn_blk_src = nullptr;   // MG2: transmission-plane partials on the k_trn owner (4 * blocks), split case only
    const bool mg_split_trn = multi && (trn_dvi != mon_dvi);
    {
        MgDevScope msc(mon_dev);
        sum_ex_ref_blk = dmalloc_double(monitor_reduce_blocks); sum_hy_ref_blk = dmalloc_double(monitor_reduce_blocks);
        if (!mg_split_trn) {
            sum_ex_trn_blk = dmalloc_double(monitor_reduce_blocks); sum_hy_trn_blk = dmalloc_double(monitor_reduce_blocks);
        }
        sum_abs_ex_ref_blk = dmalloc_double(monitor_reduce_blocks); sum_abs_hy_ref_blk = dmalloc_double(monitor_reduce_blocks);
        if (!mg_split_trn) {
            sum_abs_ex_trn_blk = dmalloc_double(monitor_reduce_blocks); sum_abs_hy_trn_blk = dmalloc_double(monitor_reduce_blocks);
        } else {   // one contiguous buffer: the destination of the per-step copy from the k_trn owner
            double *b = dmalloc_double(size_t(4) * monitor_reduce_blocks);
            sum_ex_trn_blk = b; sum_hy_trn_blk = b + monitor_reduce_blocks;
            sum_abs_ex_trn_blk = b + 2 * (size_t)monitor_reduce_blocks; sum_abs_hy_trn_blk = b + 3 * (size_t)monitor_reduce_blocks;
        }
        monitor_plane_avg = dmalloc_double(4);
        monitor_envelope_dev = dmalloc_double(1);
    }
    if (mg_split_trn) { MgDevScope tsc(devs[trn_dvi]); mg_trn_blk_src = dmalloc_double(size_t(4) * monitor_reduce_blocks); }

    // ---- Material fill ----
    // Default layout: the Drude cylinder, tested with fdtd::CylinderShape::inside() (same squared-distance
    // test as point_in_cylinder). The concrete type is used on purpose, not the fdtd::Geometry container:
    // a virtual call per sample point makes the setup noticeably slower, and for large PBC grids run for few
    // steps the setup is a large share of the run time.
    // Each E component is sampled at its own Yee position (cell units, before subtracting the centre):
    // Ex at (i, j-0.5, k-0.5), Ey at (i-0.5, j, k-0.5), Ez at (i-0.5, j-0.5, k).
    if (!sub_on && g_pstruct_on) {   // structure file: its maps; rows 2 and 3 of the tables = its constant eps values
    fill_structure_materials(g, material_z_h, Nx, Nz, Ny, h_ex_mat_id.data(), h_ez_mat_id.data(), h_ey_mat_id.data());
    for (int c = 2; c <= 3; ++c) {
        if (!(g_pstruct_eps[c] > 0.0)) continue;
        real_t dummy = 0;
        assign_dielectric_coeff(h_ex_material_table[c].ca, h_ex_material_table[c].cb, h_ex_material_table[c].cc, dummy, dt, epso, g_pstruct_eps[c]);
        assign_dielectric_coeff(h_ez_material_table[c].ca, h_ez_material_table[c].cb, h_ez_material_table[c].cc, dummy, dt, epso, g_pstruct_eps[c]);
        assign_dielectric_coeff(h_ey_material_table[c].ca, h_ey_material_table[c].cb, h_ey_material_table[c].cc, dummy, dt, epso, g_pstruct_eps[c]);
        h_ex_material_table[c].crec = h_ex_material_table[c].dchi = h_ex_material_table[c].dxi = 0;
        h_ez_material_table[c].crec = h_ez_material_table[c].dchi = h_ez_material_table[c].dxi = 0;
        h_ey_material_table[c].crec = h_ey_material_table[c].dchi = h_ey_material_table[c].dxi = 0;
        std::printf("[STRUCT] material id %d: eps %.17g\n", c, g_pstruct_eps[c]);
    }
    mg_to_symbol_all(devs, c_ex_material_table, h_ex_material_table, sizeof(h_ex_material_table));
    mg_to_symbol_all(devs, c_ez_material_table, h_ez_material_table, sizeof(h_ez_material_table));
    mg_to_symbol_all(devs, c_ey_material_table, h_ey_material_table, sizeof(h_ey_material_table));
    } else if (!sub_on) {
    fill_default_materials(g, Nx, Nz, Ny, h_ex_mat_id.data(), h_ez_mat_id.data(), h_ey_mat_id.data());
    } else {
    // Substrate layout: glass half-space + dielectric spheres (component-staggered sampling, same offsets as
    // the default fill but measured from the cell origin). Rows 2 (glass) and 3 (particle) of the tables.
    for (int c = 2; c <= 3; ++c) {
        const double epsr = (c == 2) ? cfg.n_glass * cfg.n_glass
                                   : (g_sub_structure_on
                                          ? g_sub_structure_eps
                                          : cfg.n_particle * cfg.n_particle);
        real_t dummy = 0;
        assign_dielectric_coeff(h_ex_material_table[c].ca, h_ex_material_table[c].cb, h_ex_material_table[c].cc, dummy, dt, epso, epsr);
        assign_dielectric_coeff(h_ez_material_table[c].ca, h_ez_material_table[c].cb, h_ez_material_table[c].cc, dummy, dt, epso, epsr);
        assign_dielectric_coeff(h_ey_material_table[c].ca, h_ey_material_table[c].cb, h_ey_material_table[c].cc, dummy, dt, epso, epsr);
        h_ex_material_table[c].crec = h_ex_material_table[c].dchi = h_ex_material_table[c].dxi = 0;
        h_ez_material_table[c].crec = h_ez_material_table[c].dchi = h_ez_material_table[c].dxi = 0;
        h_ey_material_table[c].crec = h_ey_material_table[c].dchi = h_ey_material_table[c].dxi = 0;
        if (c == 3 && cfg.sigma_particle > 0.0) {   // lossy particle: standard conductive (semi-implicit) update
            const double q = cfg.sigma_particle * dt / (2.0 * epso * epsr);
            const real_t ca_ = real_t((1.0 - q) / (1.0 + q)), cb_ = real_t((dt / (epso * epsr)) / (1.0 + q));
            h_ex_material_table[c].ca = h_ez_material_table[c].ca = h_ey_material_table[c].ca = ca_;
            h_ex_material_table[c].cb = h_ez_material_table[c].cb = h_ey_material_table[c].cb = cb_;
            std::printf("[substrate] particle sigma=%.6e S/m  ca=%.9f\n", cfg.sigma_particle, double(ca_));
        }
    }
    mg_to_symbol_all(devs, c_ex_material_table, h_ex_material_table, sizeof(h_ex_material_table));
    mg_to_symbol_all(devs, c_ez_material_table, h_ez_material_table, sizeof(h_ez_material_table));
    mg_to_symbol_all(devs, c_ey_material_table, h_ey_material_table, sizeof(h_ey_material_table));
    { const int m_ = cfg.mirror ? 1 : 0; mg_to_symbol_all(devs, c_mirror_xy, &m_, sizeof(int));
      std::printf("[substrate] boundary x/y: %s\n", m_ ? "MIRROR (PEC at x=0.5,Nx+0.5 ; PMC at y=0,Ny)" : "periodic"); }
    size_t sub_count[3][4] = {{0}};
    for (int j = 1; j <= Ny; ++j) for (int k = 1; k <= Nz + 1; ++k) for (int i = 1; i <= Nx; ++i) {
        size_t id = idx3(i, j, k, Nz, Ny);
        uint8_t m_ = sub_material((double(i) - 0.0) * g.dx, (double(k) - 0.5) * g.dz, (double(j) - 0.5) * g.dy, g);
        h_ex_mat_id[id] = m_; ++sub_count[0][m_];
    }
    for (int j = 1; j <= Ny; ++j) for (int k = 1; k <= Nz; ++k) for (int i = 1; i <= Nx + 1; ++i) {
        size_t id = idx3(i, j, k, Nz, Ny);
        uint8_t m_ = sub_material((double(i) - 0.5) * g.dx, (double(k) - 0.0) * g.dz, (double(j) - 0.5) * g.dy, g);
        h_ez_mat_id[id] = m_; ++sub_count[1][m_];
    }
    for (int j = 1; j <= Ny; ++j) for (int k = 1; k <= Nz + 1; ++k) for (int i = 1; i <= Nx + 1; ++i) {
        size_t id = idx3(i, j, k, Nz, Ny);
        uint8_t m_ = sub_material((double(i) - 0.5) * g.dx, (double(k) - 0.5) * g.dz, (double(j) - 0.0) * g.dy, g);
        h_ey_mat_id[id] = m_; ++sub_count[2][m_];
    }
    {
        double vol_particles = 0.0, proj = 0.0;
        for (auto &p : g_sub_particles) { vol_particles += 4.0 / 3.0 * pi * p.r * p.r * p.r; proj += pi * p.r * p.r; }
        const double cellA = (Nx * g.dx) * (Ny * g.dy);
        std::printf("[substrate] particles=%zu  coverage(projected)=%.5f  sphere volume analytic=%.6e m^3  voxel(Ex)=%.6e m^3\n",
                    g_sub_particles.size(), proj / cellA, vol_particles, double(sub_count[0][3]) * g.dx * g.dz * g.dy);
        std::printf("[substrate] Ex mat counts air=%zu glass=%zu particle=%zu ; Ez particle=%zu ; Ey particle=%zu\n",
                    sub_count[0][0], sub_count[0][2], sub_count[0][3], sub_count[1][3], sub_count[2][3]);
        std::printf("[substrate] layout k_R=%d k_src=%d k_ref=%d k_ptop=%d k_surf=%d k_T=%d Nz=%d  z_surf=%.4f cells  n_glass=%.4f n_particle=%.4f\n",
                    g_sub.k_R, g_sub.k_src, g_sub.k_ref, g_sub.k_ptop, g_sub.k_surf, g_sub.k_T, Nz,
                    g_sub.z_surf / g.dz, cfg.n_glass, cfg.n_particle);
        std::fflush(stdout);
    }


    }   // end of layout switch
    // MG1: upload each domain's slice of the global maps, planes k_loc = 0 .. Nz_d+1 = global k0 .. k0+Nz_d+1
    // (ghost planes included, so the device state equals the single-domain one plane for plane). A slice is
    // Nx+2 runs of (Nz_d+2)(Ny+2) contiguous bytes, one cudaMemcpy2D per array.
    auto mg_upload_u8 = [&](uint8_t *dst, const PbcDomain &D, const std::vector<uint8_t> &src) {
        MgDevScope dsc(D.dev);
        CUDA_CHECK(cudaMemcpy2D(dst, size_t(D.Nz + 2) * size_t(Ny + 2),
                                src.data() + idx3(0, 0, D.k0, Nz, Ny), size_t(Nz + 2) * size_t(Ny + 2),
                                size_t(D.Nz + 2) * size_t(Ny + 2), size_t(Nx + 2), cudaMemcpyHostToDevice));
    };
    for (const PbcDomain &D : dom) {
        mg_upload_u8(D.ex_mat_id, D, h_ex_mat_id);
        mg_upload_u8(D.ez_mat_id, D, h_ez_mat_id);
        mg_upload_u8(D.ey_mat_id, D, h_ey_mat_id);
    }
#ifdef FDTD_PBC_MATPACK
    {   // one packed byte per cell (Ex bits 0-1, Ey 2-3, Ez 4-5), stored in the ex_mat_id buffer
        std::vector<uint8_t> pk(nall);
        for (size_t q = 0; q < nall; ++q) {
            if (h_ex_mat_id[q] > 3 || h_ez_mat_id[q] > 3 || h_ey_mat_id[q] > 3) throw std::runtime_error("MATPACK: material id > 3");
            pk[q] = uint8_t(h_ex_mat_id[q] | (h_ey_mat_id[q] << 2) | (h_ez_mat_id[q] << 4));
        }
        for (const PbcDomain &D : dom) mg_upload_u8(D.ex_mat_id, D, pk);
        std::printf("[speed3] material ids packed into one byte per cell\n");
    }
#endif








    // 1D incident line: lossless vacuum coefficients on k = 1..Nz+1, graded 1D PML on the r/l segments. The line
    // is the same z lattice as the 3D grid: its E update divides by the dual spacing, its H update by the primal
    // one (uniform axis: both are g.dz itself). Its PML segments stay on the coarse spacing (the axis ends are coarse).
    // FDTD_NU_LINE_UNIFORM=1 (diagnostic, graded axis only): keep the line on the coarse uniform spacing, so that
    // R / T measure the reflection of the grading itself (the TF/SF plane and the monitors are on coarse cells).
    const bool line_uniform = g.zax.graded && std::getenv("FDTD_NU_LINE_UNIFORM") != nullptr;
    fdtd::GridAxis lax_uniform;
    if (line_uniform) lax_uniform = fdtd::make_uniform_axis(Nz, g.dz);
    const fdtd::GridAxis &lax = line_uniform ? lax_uniform : g.zax;
    if (line_uniform) std::printf("[z-grading] FDTD_NU_LINE_UNIFORM: the 1-D incident line keeps the uniform %.6g nm spacing\n", g.dz * 1e9);
    for (int k = 1; k <= Nz + 1; ++k) { h_caexinc[k] = real_t(1.0); h_cbexinc[k] = real_t(dt / (epso * lax.dE[k])); }
    for (int k = 1; k <= Nz; ++k) { h_dahyinc[k] = real_t(1.0); h_dbhyinc[k] = real_t(dt / (muo * lax.dH[k])); }
    for (int i = 1; i <= pm; ++i) {
        double sig_u = pml1d.sig_e_right(i);
        double sig_d = pml1d.sig_e_left(i);
        double sig_us = pml1d.sig_h_right(i);
        double sig_ds = pml1d.sig_h_left(i);
        h_caexr[i] = real_t((1.0 - sig_u * dt / (2.0 * epso)) / (1.0 + sig_u * dt / (2.0 * epso)));
        h_cbexr[i] = real_t((dt / (epso * g.dz)) / (1.0 + sig_u * dt / (2.0 * epso)));
        h_caexl[i] = real_t((1.0 - sig_d * dt / (2.0 * epso)) / (1.0 + sig_d * dt / (2.0 * epso)));
        h_cbexl[i] = real_t((dt / (epso * g.dz)) / (1.0 + sig_d * dt / (2.0 * epso)));
        h_dahyr[i] = real_t((1.0 - sig_us * dt / (2.0 * muo)) / (1.0 + sig_us * dt / (2.0 * muo)));
        h_dbhyr[i] = real_t((dt / (muo * g.dz)) / (1.0 + sig_us * dt / (2.0 * muo)));
        h_dahyl[i] = real_t((1.0 - sig_ds * dt / (2.0 * muo)) / (1.0 + sig_ds * dt / (2.0 * muo)));
        h_dbhyl[i] = real_t((dt / (muo * g.dz)) / (1.0 + sig_ds * dt / (2.0 * muo)));
    }

    CUDA_CHECK(cudaMemcpy(caexinc, h_caexinc.data(), (Nz + 2) * sizeof(real_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(cbexinc, h_cbexinc.data(), (Nz + 2) * sizeof(real_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dahyinc, h_dahyinc.data(), (Nz + 2) * sizeof(real_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dbhyinc, h_dbhyinc.data(), (Nz + 2) * sizeof(real_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(caexr, h_caexr.data(), (pm + 1) * sizeof(real_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(cbexr, h_cbexr.data(), (pm + 1) * sizeof(real_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(caexl, h_caexl.data(), (pm + 1) * sizeof(real_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(cbexl, h_cbexl.data(), (pm + 1) * sizeof(real_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dahyr, h_dahyr.data(), (pm + 1) * sizeof(real_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dbhyr, h_dbhyr.data(), (pm + 1) * sizeof(real_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dahyl, h_dahyl.data(), (pm + 1) * sizeof(real_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dbhyl, h_dbhyl.data(), (pm + 1) * sizeof(real_t), cudaMemcpyHostToDevice));
    // CPML profiles along z (sigma, kappa graded with order m, alpha with order ma), for E and for the
    // half-cell-shifted H positions. Index 1 is the outer edge of each slab; slab 2 is stored mirrored
    // (the kernels index it with Nz+2-k for E and Nz+1-k for H).
    for (int k = 1; k <= nzPML_1; ++k) {
        sige_z_PML_1[k] = sig_z_max * std::pow(double(nzPML_1 - k) / double(nzPML_1 - 1), m);
        alphae_z_PML_1[k] = alpha_z_max * std::pow(double(k - 1) / double(nzPML_1 - 1), ma);
        kappae_z_PML_1[k] = 1.0 + (kappa_z_max - 1.0) * std::pow(double(nzPML_1 - k) / double(nzPML_1 - 1), m);
        be_z_1[k] = std::exp(-(sige_z_PML_1[k] / kappae_z_PML_1[k] + alphae_z_PML_1[k]) * dt / epso);
        ce_z_1[k] = ((sige_z_PML_1[k] == 0.0) && (alphae_z_PML_1[k] == 0.0) && (k == nzPML_1)) ? 0.0 : sige_z_PML_1[k] * (be_z_1[k] - 1.0) / (sige_z_PML_1[k] + kappae_z_PML_1[k] * alphae_z_PML_1[k]) / kappae_z_PML_1[k];
    }
    for (int k = 1; k <= nzPML_1 - 1; ++k) {
        sigh_z_PML_1[k] = sig_z_max * std::pow((double(nzPML_1 - k) - 0.5) / double(nzPML_1 - 1), m);
        alphah_z_PML_1[k] = alpha_z_max * std::pow((double(k) - 0.5) / double(nzPML_1 - 1), ma);
        kappah_z_PML_1[k] = 1.0 + (kappa_z_max - 1.0) * std::pow((double(nzPML_1 - k) - 0.5) / double(nzPML_1 - 1), m);
        bh_z_1[k] = std::exp(-(sigh_z_PML_1[k] / kappah_z_PML_1[k] + alphah_z_PML_1[k]) * dt / epso);
        ch_z_1[k] = sigh_z_PML_1[k] * (bh_z_1[k] - 1.0) / (sigh_z_PML_1[k] + kappah_z_PML_1[k] * alphah_z_PML_1[k]) / kappah_z_PML_1[k];
    }
    for (int k = 1; k <= nzPML_2; ++k) {
        sige_z_PML_2[k] = sig_z_max * std::pow(double(nzPML_2 - k) / double(nzPML_2 - 1), m);
        alphae_z_PML_2[k] = alpha_z_max * std::pow(double(k - 1) / double(nzPML_2 - 1), ma);
        kappae_z_PML_2[k] = 1.0 + (kappa_z_max - 1.0) * std::pow(double(nzPML_2 - k) / double(nzPML_2 - 1), m);
        be_z_2[k] = std::exp(-(sige_z_PML_2[k] / kappae_z_PML_2[k] + alphae_z_PML_2[k]) * dt / epso);
        ce_z_2[k] = ((sige_z_PML_2[k] == 0.0) && (alphae_z_PML_2[k] == 0.0) && (k == nzPML_2)) ? 0.0 : sige_z_PML_2[k] * (be_z_2[k] - 1.0) / (sige_z_PML_2[k] + kappae_z_PML_2[k] * alphae_z_PML_2[k]) / kappae_z_PML_2[k];
    }
    for (int k = 1; k <= nzPML_2 - 1; ++k) {
        sigh_z_PML_2[k] = sig_z_max * std::pow((double(nzPML_2 - k) - 0.5) / double(nzPML_2 - 1), m);
        alphah_z_PML_2[k] = alpha_z_max * std::pow((double(k) - 0.5) / double(nzPML_2 - 1), ma);
        kappah_z_PML_2[k] = 1.0 + (kappa_z_max - 1.0) * std::pow((double(nzPML_2 - k) - 0.5) / double(nzPML_2 - 1), m);
        bh_z_2[k] = std::exp(-(sigh_z_PML_2[k] / kappah_z_PML_2[k] + alphah_z_PML_2[k]) * dt / epso);
        ch_z_2[k] = sigh_z_PML_2[k] * (bh_z_2[k] - 1.0) / (sigh_z_PML_2[k] + kappah_z_PML_2[k] * alphah_z_PML_2[k]) / kappah_z_PML_2[k];
    }

    // Inverse cell sizes; along z they include the CPML stretching 1/kappa. den_hz[k] multiplies E[k+1] - E[k] in
    // the H update (primal spacing dH[k]); den_ez[k] multiplies H[k] - H[k-1] in the E update (dual spacing dE[k]).
    // On a uniform axis dH[k] and dE[k] are g.dz itself (same double), so these are the original expressions.
    // FDTD_NU_BUG_DUAL=1 is a test hook for a reverse test (never set in production): the primal spacing is used
    // where the dual belongs (3-D E update only; the incident line stays right).
    const std::vector<double> &zdE = (g.zax.graded && std::getenv("FDTD_NU_BUG_DUAL")) ? g.zax.dH : g.zax.dE;
    for (int i = 1; i <= Nx; ++i) { den_hx[i] = 1.0 / g.dx; den_ex[i] = 1.0 / g.dx; }
    for (int j = 1; j <= Ny; ++j) { den_hy[j] = 1.0 / g.dy; den_ey[j] = 1.0 / g.dy; }
    int ii = nzPML_2 - 1;
    for (int k = 1; k <= Nz; ++k) {
        if (k <= nzPML_1 - 1) den_hz[k] = 1.0 / (kappah_z_PML_1[k] * g.zax.dH[k]);
        else if (k >= Nz + 2 - nzPML_2) { den_hz[k] = 1.0 / (kappah_z_PML_2[ii] * g.zax.dH[k]); --ii; }
        else den_hz[k] = 1.0 / g.zax.dH[k];
    }
    ii = nzPML_2;
    for (int k = 1; k <= Nz; ++k) {
        if (k <= nzPML_1) den_ez[k] = 1.0 / (kappae_z_PML_1[k] * zdE[k]);
        else if (k >= Nz + 2 - nzPML_2) { den_ez[k] = 1.0 / (kappae_z_PML_2[ii] * zdE[k]); --ii; }
        else den_ez[k] = 1.0 / zdE[k];
    }
    if (&zdE != &g.zax.dE) std::printf("[z-grading] FDTD_NU_BUG_DUAL: primal spacing in the E update (reverse-test hook)\n");

    // R/T DFT frequencies (index 1..nfreq, linear in THz) and per-step phase factors exp(-i w dt).
    for (int nf = 1; nf <= cfg.nfreq; ++nf) {
        freq_thz[nf] = cfg.fmin_thz + (cfg.fmax_thz - cfg.fmin_thz) * double(nf - 1) / double(std::max(cfg.nfreq - 1, 1));
        omega[nf] = 2.0 * pi * freq_thz[nf] * 1.0e12;
        h_phase[nf] = cfloat((real_t)1.0, (real_t)0.0);
        h_wstep[nf] = thrust::exp(cfloat((real_t)0.0, (real_t)(-omega[nf] * dt)));
    }
    {
        MgDevScope msc(mon_dev);   // MG2: phase / wstep live on the monitor device
        CUDA_CHECK(cudaMemcpy(phase, h_phase.data(), (cfg.nfreq + 1) * sizeof(cfloat), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(wstep, h_wstep.data(), (cfg.nfreq + 1) * sizeof(cfloat), cudaMemcpyHostToDevice));
    }
    int field_i = (cfg.field_monitor_i >= 1 && cfg.field_monitor_i <= Nx) ? cfg.field_monitor_i : (Nx / 2);
    double target_freq_thz = (cfg.field_monitor_freq_thz > 0.0) ? cfg.field_monitor_freq_thz : (0.5 * (cfg.fmin_thz + cfg.fmax_thz));
    int nf_field = 1;
    double best_err = std::fabs(freq_thz[1] - target_freq_thz);
    for (int nf = 2; nf <= cfg.nfreq; ++nf) {
        double err = std::fabs(freq_thz[nf] - target_freq_thz);
        if (err < best_err) { best_err = err; nf_field = nf; }
    }

    cfloat phase_field_host(1.0, 0.0);
    cfloat wstep_field_host;
    int threads = 256;
    int threads_e = 128;
    // fused-kernel block sizes, overridable by FDTD_PBC_TPB_H / _E; the small kernels use `threads`
    int threads_h = 256;
    if (const char *e = std::getenv("FDTD_PBC_TPB_H")) threads_h = std::atoi(e);
    if (const char *e = std::getenv("FDTD_PBC_TPB_E")) threads_e = std::atoi(e);
    if (std::getenv("FDTD_PBC_TPB_H") || std::getenv("FDTD_PBC_TPB_E")) std::printf("[speed2] tpb H=%d E=%d\n", threads_h, threads_e);
    {   // the fused kernels carry __launch_bounds__ (PBC_LB_H / PBC_LB_E): a larger block cannot launch. Refuse it here with
        // the limit read from the compiled kernels, instead of a launch error later (validation gap 38).
        cudaFuncAttributes ah{}, ae{}, am{};
        CUDA_CHECK(cudaFuncGetAttributes(&ah, k_update_H_all_cpml<true>));   // the CPML instantiations carry the bounds
        CUDA_CHECK(cudaFuncGetAttributes(&ae, k_update_E_all_plrc_cpml<false, true>));
        CUDA_CHECK(cudaFuncGetAttributes(&am, k_update_E_all_plrc_cpml<true, true>));
        const int max_e = std::min(ae.maxThreadsPerBlock, am.maxThreadsPerBlock);
        if (threads_h < 32 || threads_h % 32 || threads_h > ah.maxThreadsPerBlock || threads_e < 32 || threads_e % 32 || threads_e > max_e)
            throw std::runtime_error("FDTD_PBC_TPB_H / FDTD_PBC_TPB_E must be multiples of 32 within the compiled limits (H 32.." +
                                     std::to_string(ah.maxThreadsPerBlock) + ", E 32.." + std::to_string(max_e) + "); got H " +
                                     std::to_string(threads_h) + ", E " + std::to_string(threads_e));
    }
    // threads launched for the fused kernels, per domain (one domain: the original Nx*Nz*Ny or padded total)
    for (PbcDomain &D : dom) D.cells = (size_t)Nx * (size_t)D.Nz * (size_t)Ny;
    unsigned mg_jb = 1;   // MG2: z block size of the REMAP order (1 = legacy order), for the padded count of a split launch
#ifdef FDTD_PBC_REMAP
    {   // z block size JB (power of two, FDTD_PBC_JB, default 64); z is padded to a multiple of JB (per domain)
        unsigned jb = 64; if (const char *e = std::getenv("FDTD_PBC_JB")) jb = (unsigned)std::atoi(e);
        mg_jb = jb;
        unsigned lg = 0; while ((1u << lg) < jb) ++lg; if ((1u << lg) != jb) throw std::runtime_error("FDTD_PBC_JB must be a power of two");
        const unsigned long long nb = (unsigned long long)((Nz + jb - 1) / jb);
        const unsigned long long tot = (unsigned long long)Nx * Ny * jb * nb;
        if (tot >= (1ull << 31)) throw std::runtime_error("FDTD_PBC_REMAP needs < 2^31 threads -- build with -DFDTD_PBC_LEGACY_ORDER for larger grids");
        unsigned my, sy, mx, sx; pbc_fd_magic((unsigned)Ny, my, sy); pbc_fd_magic((unsigned)Nx, mx, sx);
        mg_to_symbol_all(devs, c_fd_y_m, &my, sizeof(unsigned)); mg_to_symbol_all(devs, c_fd_y_s, &sy, sizeof(unsigned));
        mg_to_symbol_all(devs, c_fd_x_m, &mx, sizeof(unsigned)); mg_to_symbol_all(devs, c_fd_x_s, &sx, sizeof(unsigned));
        mg_to_symbol_all(devs, c_jb, &jb, sizeof(unsigned)); mg_to_symbol_all(devs, c_jb_log, &lg, sizeof(unsigned));
        for (PbcDomain &D : dom) {
            const unsigned long long nb_d = (unsigned long long)((D.Nz + jb - 1) / jb);
            const unsigned long long tot_d = (unsigned long long)Nx * Ny * jb * nb_d;
            if (tot_d >= (1ull << 31)) throw std::runtime_error("FDTD_PBC_REMAP needs < 2^31 threads per domain");
            D.cells = (size_t)tot_d;   // passed to the kernels as remap_total (one domain: tot)
        }
        std::printf("[speed2] remap JB=%u  threads=%llu (cells %zu)\n", jb, tot, (size_t)Nx * Nz * Ny);
    }
#endif
#ifdef FDTD_PBC_FASTDIV
    {
        const unsigned long long tot = (unsigned long long)Nx * Nz * Ny;
        if (tot >= (1ull << 31)) throw std::runtime_error("FDTD_PBC_FASTDIV needs Ny*Nx*Nz < 2^31");
        unsigned m1, s1, m2, s2; pbc_fd_magic((unsigned)(Nz * Ny), m1, s1); pbc_fd_magic((unsigned)Ny, m2, s2);
        mg_to_symbol_all(devs, c_fd_yz_m, &m1, sizeof(unsigned)); mg_to_symbol_all(devs, c_fd_yz_s, &s1, sizeof(unsigned));
        mg_to_symbol_all(devs, c_fd_y_m, &m2, sizeof(unsigned));  mg_to_symbol_all(devs, c_fd_y_s, &s2, sizeof(unsigned));
        std::printf("[speed2] fastdiv yz=%d (m=%u s=%u)  y=%d (m=%u s=%u)\n", Nz * Ny, m1, s1, Ny, m2, s2);
    }
#endif
    auto ceildiv = [](size_t a, size_t b){ return (a + b - 1) / b; };
    auto imax = [](int a, int b){ return (a > b) ? a : b; };
    { MgDevScope msc(mon_dev); CUDA_CHECK(cudaMemcpy(&wstep_field_host, wstep + nf_field, sizeof(cfloat), cudaMemcpyDeviceToHost)); }

    // Audit B1: exact field-map phase (FDTD_PBC_MAP_PHASE=exact); w dt recomputed in double from the frequency grid
    // Default since job 445: exact; FDTD_PBC_MAP_PHASE=recursion is the legacy fp32 recursion, bit for bit.
    const bool map_phase_exact = !(std::getenv("FDTD_PBC_MAP_PHASE") && !std::strcmp(std::getenv("FDTD_PBC_MAP_PHASE"), "recursion"));
    const double map_wdt_field = 2.0 * pi * (cfg.fmin_thz + (cfg.fmax_thz - cfg.fmin_thz) * double(nf_field - 1)
                                 / double(std::max(cfg.nfreq - 1, 1))) * 1.0e12 * dt;
    if (map_phase_exact && cfg.field_monitor_enabled)
        std::printf("[PBC-MAP] field-map phase evaluated in double (default; FDTD_PBC_MAP_PHASE=recursion = legacy)\n");
    // Precomputed source pulse for graph mode (same formula as pulse_n in the non-graph loop), the device-side
    // step counter, and (fixed-length runs with a field monitor) the field-map phase per step.
    std::vector<real_t> h_pulse_table(nmax_cap + 1, real_t(0));
    for (int n = 1; n <= nmax_cap; ++n) {
        h_pulse_table[n] = real_t(std::exp(-std::pow((double(n) * dt - 4.0 * tau) / tau, 2.0)) * std::sin(wcenter * (double(n) * dt - 4.0 * tau)));
    }
    pulse_table_dev = pbc_own::alloc<real_t>((size_t)(nmax_cap + 1), fdtd::MemKind::Device);
    CUDA_CHECK(cudaMemcpy(pulse_table_dev, h_pulse_table.data(), (nmax_cap + 1) * sizeof(real_t), cudaMemcpyHostToDevice));
    step_dev = pbc_own::alloc<int>((size_t)1, fdtd::MemKind::Device);
    CUDA_CHECK(cudaMemset(step_dev, 0, sizeof(int)));
    if (!cfg.auto_stop_enabled && cfg.field_monitor_enabled) {
        std::vector<cfloat> h_phase_field_table(nmax_cap, cfloat(real_t(0), real_t(0)));
        cfloat ph((real_t)1.0, (real_t)0.0);
        for (int n = 1; n <= nmax_cap; ++n) {
            h_phase_field_table[n - 1] = ph;
            ph *= wstep_field_host;
        }
        if (map_phase_exact) {   // audit B1: phase in double, rounded once per entry (no recursion drift)
            for (int n = 1; n <= nmax_cap; ++n) {
                const double a = -map_wdt_field * double(n - 1);
                h_phase_field_table[n - 1] = cfloat((real_t)std::cos(a), (real_t)std::sin(a));
            }
        }
        phase_field_table_dev = pbc_own::alloc<cfloat>((size_t)nmax_cap, fdtd::MemKind::Device);
        CUDA_CHECK(cudaMemcpy(phase_field_table_dev, h_phase_field_table.data(), nmax_cap * sizeof(cfloat), cudaMemcpyHostToDevice));
    }

    const real_t inv_dz = real_t(1.0 / g.dz);

    // ---- MG2: per-device state. Device index 0 keeps the arrays allocated above (the MG1 pointers); every other
    // device gets its own zero-initialised incident-line state and device copies of the coefficient tables, the
    // pulse table, the step counter and the field-map phase table (all read every step by that device's kernels).
    // One compute stream and one copy stream per device; the MG1 stream0 is the compute stream of device 0. ----
    std::vector<PbcDev> pdev(ndev);
    auto mg_dup_real = [&](const real_t *src, size_t n, int dev) -> real_t * {   // device copy of a host/managed/device array
        MgDevScope sc(dev);
        real_t *p = dmalloc_real(n);
        CUDA_CHECK(cudaMemcpy(p, src, n * sizeof(real_t), cudaMemcpyDefault));
        return p;
    };
    for (int q = 0; q < ndev; ++q) {
        PbcDev &V = pdev[q];
        V.id = devs[q];
        MgDevScope sc(V.id);
        CUDA_CHECK(cudaStreamCreateWithFlags(&V.stream, cudaStreamNonBlocking));
        if (multi) {
            CUDA_CHECK(cudaStreamCreateWithFlags(&V.cstream, cudaStreamNonBlocking));
            CUDA_CHECK(cudaEventCreateWithFlags(&V.ev_Hb, cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&V.ev_Eb, cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&V.ev_Hh, cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&V.ev_Eh, cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&V.ev_join, cudaEventDisableTiming));
        } else V.cstream = V.stream;
        if (q == 0) {
            V.Exinc = Exinc; V.Hyinc = Hyinc; V.Exrinc = Exrinc; V.Hyrinc = Hyrinc; V.Exlinc = Exlinc; V.Hylinc = Hylinc;
            V.caexinc = caexinc; V.cbexinc = cbexinc; V.dahyinc = dahyinc; V.dbhyinc = dbhyinc;
            V.caexr = caexr; V.cbexr = cbexr; V.caexl = caexl; V.cbexl = cbexl;
            V.dahyr = dahyr; V.dbhyr = dbhyr; V.dahyl = dahyl; V.dbhyl = dbhyl;
            V.den_hx = den_hx; V.den_hz = den_hz; V.den_hy = den_hy; V.den_ex = den_ex; V.den_ez = den_ez; V.den_ey = den_ey;
            V.bh_z_1 = bh_z_1; V.ch_z_1 = ch_z_1; V.bh_z_2 = bh_z_2; V.ch_z_2 = ch_z_2;
            V.be_z_1 = be_z_1; V.ce_z_1 = ce_z_1; V.be_z_2 = be_z_2; V.ce_z_2 = ce_z_2;
            V.pulse_table = pulse_table_dev; V.step_dev = step_dev; V.phase_field_table = phase_field_table_dev;
            continue;
        }
        // incident line state: fresh zero arrays (like device 0's at this point: nothing has run yet)
        V.Exinc = dmalloc_real(Nz + 2); V.Hyinc = dmalloc_real(Nz + 2);
        V.Exrinc = dmalloc_real(pm + 1); V.Hyrinc = dmalloc_real(pm + 1); V.Exlinc = dmalloc_real(pm + 1); V.Hylinc = dmalloc_real(pm + 1);
        // coefficient tables: copies of the final host values
        V.caexinc = mg_dup_real(h_caexinc.data(), Nz + 2, V.id); V.cbexinc = mg_dup_real(h_cbexinc.data(), Nz + 2, V.id);
        V.dahyinc = mg_dup_real(h_dahyinc.data(), Nz + 2, V.id); V.dbhyinc = mg_dup_real(h_dbhyinc.data(), Nz + 2, V.id);
        V.caexr = mg_dup_real(h_caexr.data(), pm + 1, V.id); V.cbexr = mg_dup_real(h_cbexr.data(), pm + 1, V.id);
        V.caexl = mg_dup_real(h_caexl.data(), pm + 1, V.id); V.cbexl = mg_dup_real(h_cbexl.data(), pm + 1, V.id);
        V.dahyr = mg_dup_real(h_dahyr.data(), pm + 1, V.id); V.dbhyr = mg_dup_real(h_dbhyr.data(), pm + 1, V.id);
        V.dahyl = mg_dup_real(h_dahyl.data(), pm + 1, V.id); V.dbhyl = mg_dup_real(h_dbhyl.data(), pm + 1, V.id);
        V.den_hx = mg_dup_real(den_hx, Nx + 2, V.id); V.den_hz = mg_dup_real(den_hz, Nz + 2, V.id); V.den_hy = mg_dup_real(den_hy, Ny + 2, V.id);
        V.den_ex = mg_dup_real(den_ex, Nx + 2, V.id); V.den_ez = mg_dup_real(den_ez, Nz + 2, V.id); V.den_ey = mg_dup_real(den_ey, Ny + 2, V.id);
        V.bh_z_1 = mg_dup_real(bh_z_1, nzPML_1 + 1, V.id); V.ch_z_1 = mg_dup_real(ch_z_1, nzPML_1 + 1, V.id);
        V.bh_z_2 = mg_dup_real(bh_z_2, nzPML_2 + 1, V.id); V.ch_z_2 = mg_dup_real(ch_z_2, nzPML_2 + 1, V.id);
        V.be_z_1 = mg_dup_real(be_z_1, nzPML_1 + 1, V.id); V.ce_z_1 = mg_dup_real(ce_z_1, nzPML_1 + 1, V.id);
        V.be_z_2 = mg_dup_real(be_z_2, nzPML_2 + 1, V.id); V.ce_z_2 = mg_dup_real(ce_z_2, nzPML_2 + 1, V.id);
        V.pulse_table = mg_dup_real(h_pulse_table.data(), (size_t)nmax_cap + 1, V.id);
        V.step_dev = pbc_own::alloc<int>((size_t)1, fdtd::MemKind::Device);
        CUDA_CHECK(cudaMemset(V.step_dev, 0, sizeof(int)));
        if (phase_field_table_dev) {
            V.phase_field_table = pbc_own::alloc<cfloat>((size_t)nmax_cap, fdtd::MemKind::Device);
            CUDA_CHECK(cudaMemcpy(V.phase_field_table, phase_field_table_dev, (size_t)nmax_cap * sizeof(cfloat), cudaMemcpyDefault));
        }
    }
    // field maps with several devices: this domain's rows on its own device (gathered at output)
    if (multi && cfg.field_monitor_enabled) for (PbcDomain &D : dom) {
        MgDevScope sc(D.dev);
        D.fm_ey = dmalloc_cdouble((size_t)D.Nz * Ny); D.fm_hy = dmalloc_cdouble((size_t)D.Nz * Ny); D.fm_ex = dmalloc_cdouble((size_t)D.Nz * Ny);
    }
    // Synchronise every stream of every device (the MG1 cudaStreamSynchronize(stream0) / cudaDeviceSynchronize()).
    auto mg_sync_streams = [&]() {
        for (const PbcDev &V : pdev) { CUDA_CHECK(cudaStreamSynchronize(V.stream)); if (multi) CUDA_CHECK(cudaStreamSynchronize(V.cstream)); }
    };
    auto mg_sync_devices = [&]() {
        for (const PbcDev &V : pdev) { MgDevScope sc(V.id); CUDA_CHECK(cudaDeviceSynchronize()); }
    };

    cudaStream_t stream0 = pdev[0].stream, stream1{}, stream2{}, stream3{};
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream1, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream2, cudaStreamNonBlocking));
    { MgDevScope msc(mon_dev); CUDA_CHECK(cudaStreamCreateWithFlags(&stream3, cudaStreamNonBlocking)); }   // auto-stop reads: monitor device
    double *h_monitor_envelope = nullptr;
    CUDA_CHECK(cudaMallocHost(reinterpret_cast<void **>(&h_monitor_envelope), sizeof(double)));
    *h_monitor_envelope = 0.0;

    int current_device = 0;
    CUDA_CHECK(cudaGetDevice(&current_device));
    // Best-effort prefetch; it is a no-op for buffers that are not managed memory (the field, material and psi
    // arrays are device memory, so this is a formality; kept per domain for symmetry with the original code).
    for (const PbcDomain &D : dom) {
        prefetch_managed_to_device(D.Hx, D.nall * sizeof(real_t), current_device);
        prefetch_managed_to_device(D.Hz, D.nall * sizeof(real_t), current_device);
        prefetch_managed_to_device(D.Hy, D.nall * sizeof(real_t), current_device);
        prefetch_managed_to_device(D.Ex, D.nall * sizeof(real_t), current_device);
        prefetch_managed_to_device(D.Ez, D.nall * sizeof(real_t), current_device);
        prefetch_managed_to_device(D.Ey, D.nall * sizeof(real_t), current_device);
    }
    prefetch_managed_to_device(den_hx, (Nx + 2) * sizeof(real_t), current_device);
    prefetch_managed_to_device(den_hz, (Nz + 2) * sizeof(real_t), current_device);
    prefetch_managed_to_device(den_hy, (Ny + 2) * sizeof(real_t), current_device);
    prefetch_managed_to_device(den_ex, (Nx + 2) * sizeof(real_t), current_device);
    prefetch_managed_to_device(den_ez, (Nz + 2) * sizeof(real_t), current_device);
    prefetch_managed_to_device(den_ey, (Ny + 2) * sizeof(real_t), current_device);
    prefetch_managed_to_device(sige_z_PML_1, (nzPML_1 + 1) * sizeof(real_t), current_device);
    prefetch_managed_to_device(alphae_z_PML_1, (nzPML_1 + 1) * sizeof(real_t), current_device);
    prefetch_managed_to_device(kappae_z_PML_1, (nzPML_1 + 1) * sizeof(real_t), current_device);
    prefetch_managed_to_device(be_z_1, (nzPML_1 + 1) * sizeof(real_t), current_device);
    prefetch_managed_to_device(ce_z_1, (nzPML_1 + 1) * sizeof(real_t), current_device);
    prefetch_managed_to_device(sigh_z_PML_1, (nzPML_1 + 1) * sizeof(real_t), current_device);
    prefetch_managed_to_device(alphah_z_PML_1, (nzPML_1 + 1) * sizeof(real_t), current_device);
    prefetch_managed_to_device(kappah_z_PML_1, (nzPML_1 + 1) * sizeof(real_t), current_device);
    prefetch_managed_to_device(bh_z_1, (nzPML_1 + 1) * sizeof(real_t), current_device);
    prefetch_managed_to_device(ch_z_1, (nzPML_1 + 1) * sizeof(real_t), current_device);
    prefetch_managed_to_device(sige_z_PML_2, (nzPML_2 + 1) * sizeof(real_t), current_device);
    prefetch_managed_to_device(alphae_z_PML_2, (nzPML_2 + 1) * sizeof(real_t), current_device);
    prefetch_managed_to_device(kappae_z_PML_2, (nzPML_2 + 1) * sizeof(real_t), current_device);
    prefetch_managed_to_device(be_z_2, (nzPML_2 + 1) * sizeof(real_t), current_device);
    prefetch_managed_to_device(ce_z_2, (nzPML_2 + 1) * sizeof(real_t), current_device);
    prefetch_managed_to_device(sigh_z_PML_2, (nzPML_2 + 1) * sizeof(real_t), current_device);
    prefetch_managed_to_device(alphah_z_PML_2, (nzPML_2 + 1) * sizeof(real_t), current_device);
    prefetch_managed_to_device(kappah_z_PML_2, (nzPML_2 + 1) * sizeof(real_t), current_device);
    prefetch_managed_to_device(bh_z_2, (nzPML_2 + 1) * sizeof(real_t), current_device);
    prefetch_managed_to_device(ch_z_2, (nzPML_2 + 1) * sizeof(real_t), current_device);
    prefetch_managed_to_device(Exinc, (Nz + 2) * sizeof(real_t), current_device);
    prefetch_managed_to_device(Hyinc, (Nz + 2) * sizeof(real_t), current_device);
    prefetch_managed_to_device(caexinc, (Nz + 2) * sizeof(real_t), current_device);
    prefetch_managed_to_device(cbexinc, (Nz + 2) * sizeof(real_t), current_device);
    prefetch_managed_to_device(dahyinc, (Nz + 2) * sizeof(real_t), current_device);
    prefetch_managed_to_device(dbhyinc, (Nz + 2) * sizeof(real_t), current_device);
    prefetch_managed_to_device(Exrinc, (pm + 1) * sizeof(real_t), current_device);
    prefetch_managed_to_device(Exlinc, (pm + 1) * sizeof(real_t), current_device);
    prefetch_managed_to_device(caexr, (pm + 1) * sizeof(real_t), current_device);
    prefetch_managed_to_device(cbexr, (pm + 1) * sizeof(real_t), current_device);
    prefetch_managed_to_device(caexl, (pm + 1) * sizeof(real_t), current_device);
    prefetch_managed_to_device(cbexl, (pm + 1) * sizeof(real_t), current_device);
    prefetch_managed_to_device(Hyrinc, (pm + 1) * sizeof(real_t), current_device);
    prefetch_managed_to_device(Hylinc, (pm + 1) * sizeof(real_t), current_device);
    prefetch_managed_to_device(dahyr, (pm + 1) * sizeof(real_t), current_device);
    prefetch_managed_to_device(dbhyr, (pm + 1) * sizeof(real_t), current_device);
    prefetch_managed_to_device(dahyl, (pm + 1) * sizeof(real_t), current_device);
    prefetch_managed_to_device(dbhyl, (pm + 1) * sizeof(real_t), current_device);
    prefetch_managed_to_device(freq_thz, (cfg.nfreq + 1) * sizeof(real_t), current_device);
    prefetch_managed_to_device(omega, (cfg.nfreq + 1) * sizeof(real_t), current_device);
    prefetch_managed_to_device(phase, (cfg.nfreq + 1) * sizeof(cfloat), current_device);
    prefetch_managed_to_device(wstep, (cfg.nfreq + 1) * sizeof(cfloat), current_device);
    prefetch_managed_to_device(Ex_ref_c, (cfg.nfreq + 1) * sizeof(cfloat), current_device);
    prefetch_managed_to_device(Hy_ref_c, (cfg.nfreq + 1) * sizeof(cfloat), current_device);
    prefetch_managed_to_device(Ex_trn_c, (cfg.nfreq + 1) * sizeof(cfloat), current_device);
    prefetch_managed_to_device(Hy_trn_c, (cfg.nfreq + 1) * sizeof(cfloat), current_device);
    prefetch_managed_to_device(Ex_inc_ref_c, (cfg.nfreq + 1) * sizeof(cfloat), current_device);
    prefetch_managed_to_device(Hy_inc_ref_c, (cfg.nfreq + 1) * sizeof(cfloat), current_device);
    prefetch_managed_to_device(Ex_inc_trn_c, (cfg.nfreq + 1) * sizeof(cfloat), current_device);
    prefetch_managed_to_device(Hy_inc_trn_c, (cfg.nfreq + 1) * sizeof(cfloat), current_device);
    prefetch_managed_to_device(sum_ex_ref_blk, monitor_reduce_blocks * sizeof(double), current_device);
    prefetch_managed_to_device(sum_hy_ref_blk, monitor_reduce_blocks * sizeof(double), current_device);
    prefetch_managed_to_device(sum_ex_trn_blk, monitor_reduce_blocks * sizeof(double), current_device);
    prefetch_managed_to_device(sum_hy_trn_blk, monitor_reduce_blocks * sizeof(double), current_device);
    prefetch_managed_to_device(sum_abs_ex_ref_blk, monitor_reduce_blocks * sizeof(double), current_device);
    prefetch_managed_to_device(sum_abs_hy_ref_blk, monitor_reduce_blocks * sizeof(double), current_device);
    prefetch_managed_to_device(sum_abs_ex_trn_blk, monitor_reduce_blocks * sizeof(double), current_device);
    prefetch_managed_to_device(sum_abs_hy_trn_blk, monitor_reduce_blocks * sizeof(double), current_device);
    prefetch_managed_to_device(monitor_plane_avg, 4 * sizeof(double), current_device);
    if (cfg.field_monitor_enabled) {
        size_t nplane = size_t(Nz) * size_t(Ny);
        prefetch_managed_to_device(Ey_field_c, nplane * sizeof(cfloat), current_device);
        prefetch_managed_to_device(Hy_field_c, nplane * sizeof(cfloat), current_device);
        prefetch_managed_to_device(Ex_field_c, nplane * sizeof(cfloat), current_device);
    }
    mg_sync_devices();
    // MG1: per domain with its local extent (every copy in these kernels stays within one z plane, so the
    // per-domain runs equal the single-domain run restricted to the domain's planes, ghost planes included).
    // MG2: launched on the domain's device (its default stream).
    for (const PbcDomain &D : dom) {
        MgDevScope dsc(D.dev);
        const int Nzd = D.Nz;
        k_sync_periodic_E_xy<<<ceildiv(imax(imax((Nzd + 2)*(Ny + 2), (Nzd + 2)*(Ny + 1)), imax((Nx + 2)*(Nzd + 1), (Nx + 1)*(Nzd + 2))), threads), threads>>>(D.Ex, D.Ez, D.Ey, Nx, Nzd, Ny);
        k_sync_periodic_H_xy<<<ceildiv(imax(imax((Nzd + 2)*(Ny + 2), (Nzd + 2)*(Ny + 1)), (Nx + 2)*(Nzd + 2)), threads), threads>>>(D.Hx, D.Hz, D.Hy, Nx, Nzd, Ny);
    }
    mg_sync_devices();

    // CUDA-graph mode (one captured graph per time step) is used only for fixed-length runs; with auto-stop
    // the plain stream loop is used, since it must read the monitors back every check_every steps.
    const bool use_graph_mode = (!cfg.auto_stop_enabled);
    const char *device_step_env = std::getenv("FDTD_PBC_DEVICE_STEP");
    const bool device_step_on = device_step_env && std::strcmp(device_step_env, "1") == 0;
    const bool device_step_freeze = std::getenv("FDTD_PBC_DEVICE_STEP_FREEZE_TEST") != nullptr;
    if ((device_step_env && !device_step_on) || (device_step_on && !use_graph_mode) ||
        (device_step_freeze && !device_step_on))
        throw std::runtime_error("FDTD_PBC_DEVICE_STEP=1 requires fixed-length execution; freeze hook requires device step");
    if (device_step_on) {
        for (const PbcDev &V : pdev) {
            MgDevScope sc(V.id);
            CUDA_CHECK(cudaMemsetAsync(V.step_dev, 0, sizeof(int), V.stream));
        }
        mg_sync_devices();
        std::printf("[PBC-STEP] device-owned counter, incident-H increment, freeze_test=%d\n", device_step_freeze ? 1 : 0);
    }

    // ---- R/T monitor state collected in one IDftBackend object ----
    PbcPlaneAvgRunningDft u4_monitors;
    {   // MG1: the R/T planes are read from their owning domains with local k; the field maps run over all domains
        const PbcDomain &Dr = dom[mg_owner(k_ref)], &Dt = dom[mg_owner(k_trn)];
        u4_monitors.Ex_ref_p = Dr.Ex; u4_monitors.Hy_ref_p = Dr.Hy; u4_monitors.Nz_ref = Dr.Nz; u4_monitors.k_ref_loc = k_ref - Dr.k0;
        u4_monitors.Ex_trn_p = Dt.Ex; u4_monitors.Hy_trn_p = Dt.Hy; u4_monitors.Nz_trn = Dt.Nz; u4_monitors.k_trn_loc = k_trn - Dt.k0;
        u4_monitors.doms = dom.data(); u4_monitors.ndom = ndom;
    }
    u4_monitors.Exinc = pdev[mon_dvi].Exinc;   // MG2: the monitor device's copy of the incident line
    u4_monitors.Hyinc = pdev[mon_dvi].Hyinc;
    u4_monitors.sum_ex_ref_blk = sum_ex_ref_blk;
    u4_monitors.sum_hy_ref_blk = sum_hy_ref_blk;
    u4_monitors.sum_ex_trn_blk = sum_ex_trn_blk;
    u4_monitors.sum_hy_trn_blk = sum_hy_trn_blk;
    u4_monitors.sum_abs_ex_ref_blk = sum_abs_ex_ref_blk;
    u4_monitors.sum_abs_hy_ref_blk = sum_abs_hy_ref_blk;
    u4_monitors.sum_abs_ex_trn_blk = sum_abs_ex_trn_blk;
    u4_monitors.sum_abs_hy_trn_blk = sum_abs_hy_trn_blk;
    u4_monitors.monitor_plane_avg = monitor_plane_avg;
    u4_monitors.Ex_ref_c = Ex_ref_c;
    u4_monitors.Hy_ref_c = Hy_ref_c;
    u4_monitors.Ex_trn_c = Ex_trn_c;
    u4_monitors.Hy_trn_c = Hy_trn_c;
    u4_monitors.Ex_inc_ref_c = Ex_inc_ref_c;
    u4_monitors.Hy_inc_ref_c = Hy_inc_ref_c;
    u4_monitors.Ex_inc_trn_c = Ex_inc_trn_c;
    u4_monitors.Hy_inc_trn_c = Hy_inc_trn_c;
    u4_monitors.phase = phase;
    u4_monitors.wstep = wstep;
    u4_monitors.Ey_field_c = Ey_field_c;
    u4_monitors.Hy_field_c = Hy_field_c;
    u4_monitors.Ex_field_c = Ex_field_c;
    u4_monitors.phase_field_table_dev = pdev[mon_dvi].phase_field_table;
    u4_monitors.step_dev = pdev[mon_dvi].step_dev;
    u4_monitors.phase_field_host = phase_field_host;
    u4_monitors.wstep_field_host = wstep_field_host;
    u4_monitors.map_exact = map_phase_exact;
    u4_monitors.map_wdt = map_wdt_field;
    u4_monitors.Nx = Nx;
    u4_monitors.Nz = Nz;
    u4_monitors.Ny = Ny;
    u4_monitors.k_ref = k_ref;
    u4_monitors.k_trn = k_trn;
    u4_monitors.field_i = field_i;
    u4_monitors.monitor_reduce_blocks = monitor_reduce_blocks;
    u4_monitors.threads = threads;
    u4_monitors.nfreq = cfg.nfreq;
    u4_monitors.field_monitor_enabled = cfg.field_monitor_enabled;
    u4_monitors.graph_mode = use_graph_mode;
    u4_monitors.stream = pdev[mon_dvi].stream;   // MG2: the monitor device's compute stream (stream0 with one device)
    if (multi) u4_monitors.dev_id = mon_dev;
    if (mg_split_trn) {   // MG2: k_trn on another device: its partials are computed there and copied per step
        u4_monitors.split_trn = true;
        u4_monitors.trn_stream = pdev[trn_dvi].stream;
        u4_monitors.trn_dev_id = devs[trn_dvi];
        u4_monitors.trn_blk_src = mg_trn_blk_src;
        { MgDevScope tsc(devs[trn_dvi]); CUDA_CHECK(cudaEventCreateWithFlags(&u4_monitors.ev_trn_ready, cudaEventDisableTiming)); }
        { MgDevScope msc(mon_dev);       CUDA_CHECK(cudaEventCreateWithFlags(&u4_monitors.ev_trn_taken, cudaEventDisableTiming)); }
    }
    if (multi && cfg.field_monitor_enabled) {   // MG2: field maps per domain on the domain's device
        for (int d = 0; d < ndom; ++d) {
            u4_monitors.fm_stream.push_back(pdev[dom[d].dvi].stream);
            u4_monitors.fm_step.push_back(pdev[dom[d].dvi].step_dev);
            u4_monitors.fm_ptab.push_back(pdev[dom[d].dvi].phase_field_table);
            cudaEvent_t e{}; { MgDevScope fsc(pdev[dom[d].dvi].id); CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming)); }
            u4_monitors.fm_done.push_back(e);
        }
    }
    fdtd::IDftBackend& monitors_iface = u4_monitors;   // callers only need the interface type
    {   // R/T DFT backend (doc 97): FDTD_PBC_DFT=running|chunked; the production build defaults to chunked
#ifdef FDTD_PRODUCTION_CHUNKED
        bool ch = true;
#else
        bool ch = false;
#endif
        if (const char *e = std::getenv("FDTD_PBC_DFT")) {
            if (!std::strcmp(e, "chunked")) ch = true;
            else if (!std::strcmp(e, "running")) ch = false;
            else throw std::runtime_error("FDTD_PBC_DFT must be running or chunked");
        }
        if (ch) {
            int K = 64;
            if (const char *e = std::getenv("FDTD_PBC_DFT_K")) K = std::atoi(e);
            if (K < 1 || K > 4096) throw std::runtime_error("FDTD_PBC_DFT_K must be in 1..4096");
            u4_monitors.chunked = true; u4_monitors.K = K;
            u4_monitors.flush_check = cfg.auto_stop_enabled ? cfg.check_every : 0;
            u4_monitors.flush_last = nmax_cap;
            const int nf1 = cfg.nfreq + 1;
            MgDevScope msc(mon_dev);   // MG2: chunked-DFT state on the monitor device
            u4_monitors.ring = dmalloc_double(size_t(K) * 8);
            u4_monitors.wdt = dmalloc_double(nf1);
            CUDA_CHECK(cudaMalloc(&u4_monitors.meta, 4 * sizeof(int)));
            CUDA_CHECK(cudaMemset(u4_monitors.meta, 0, 4 * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&u4_monitors.acc, size_t(8) * nf1 * sizeof(double2)));
            CUDA_CHECK(cudaMemset(u4_monitors.acc, 0, size_t(8) * nf1 * sizeof(double2)));
            CUDA_CHECK(cudaMalloc(&u4_monitors.ptab, size_t(K) * nf1 * sizeof(double2)));
            std::vector<double> h_wdt(nf1, 0.0); std::vector<double2> h_ptab(size_t(K) * nf1);
            for (int nf = 1; nf <= cfg.nfreq; ++nf) {   // same frequency grid as freq_thz, in double
                const double fthz = cfg.fmin_thz + (cfg.fmax_thz - cfg.fmin_thz) * double(nf - 1) / double(std::max(cfg.nfreq - 1, 1));
                h_wdt[nf] = 2.0 * pi * fthz * 1.0e12 * dt;
            }
            for (int j = 0; j < K; ++j) for (int nf = 0; nf < nf1; ++nf) {
                const double a = h_wdt[nf] * double(j);
                h_ptab[size_t(j) * nf1 + nf] = make_double2(std::cos(a), -std::sin(a));
            }
            CUDA_CHECK(cudaMemcpy(u4_monitors.wdt, h_wdt.data(), nf1 * sizeof(double), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(u4_monitors.ptab, h_ptab.data(), size_t(K) * nf1 * sizeof(double2), cudaMemcpyHostToDevice));
            std::printf("[PBC-DFT] backend chunked K=%d (double phase and accumulators)\n", K);
            if (std::getenv("FDTD_PBC_DFT_SELFTEST")) {
                const double e = pbc_dft_selftest(cfg.nfreq, K, dt, 1000);
                std::printf("[PBC-DFT] selftest max rel err %.3e %s\n", e, e <= 1e-12 ? "PASS" : "FAIL");
                if (!(e <= 1e-12)) throw std::runtime_error("PBC chunked DFT selftest failed");
            }
        }
    }


    // ---- Substrate DFT planes and |E|^2 map (1-element placeholders outside the substrate layout) ----
    //   nf wavelengths linear in nm; the fields are sampled every dft_stride steps with a precomputed
    //   phase table exp(-i w t) per sample.
    const int sub_nf = cfg.dft_nl;
    std::vector<double> sub_lam(sub_nf), sub_w(sub_nf);
    for (int f = 0; f < sub_nf; ++f) {
        sub_lam[f] = cfg.dft_lmin_nm + (cfg.dft_lmax_nm - cfg.dft_lmin_nm) * double(f) / double(std::max(1, sub_nf - 1));
        sub_w[f] = 2.0 * pi * c / (sub_lam[f] * 1e-9);
    }
    int sub_fmap = 0;
    { double best = 1e99; for (int f = 0; f < sub_nf; ++f) if (std::fabs(sub_lam[f] - cfg.map_lambda_nm) < best) { best = std::fabs(sub_lam[f] - cfg.map_lambda_nm); sub_fmap = f; } }
    const int sub_npl = Nx * Ny;
    const int sub_nsamp = nmax_cap / cfg.dft_stride + 2;
    sub_c2 *sub_acc = pbc_own::alloc<sub_c2>(sub_on ? (size_t)2 * 4 * sub_nf * sub_npl : 1, fdtd::MemKind::Device);
    sub_c2 *sub_ph = pbc_own::alloc<sub_c2>(sub_on ? (size_t)sub_nsamp * sub_nf : 1, fdtd::MemKind::Device);
    double2 *sub_inc = pbc_own::alloc<double2>(sub_on ? (size_t)2 * sub_nf : 1, fdtd::MemKind::Device);
    double *sub_out = pbc_own::alloc<double>(sub_on ? (size_t)2 * sub_nf * SUB_NOUT : 1, fdtd::MemKind::Device);
    const int sub_map_on = (sub_on && cfg.map_enabled) ? 1 : 0;
    sub_c2 *sub_map = pbc_own::alloc<sub_c2>(sub_map_on ? (size_t)3 * Nz * Ny : 1, fdtd::MemKind::Device);
    int sub_imap = Nx / 2;
    if (!g_sub_particles.empty()) {   // map on the y-z plane (fixed i) through the centre of the largest particle
        size_t ib = 0; for (size_t q = 1; q < g_sub_particles.size(); ++q) if (g_sub_particles[q].r > g_sub_particles[ib].r) ib = q;
        sub_imap = std::min(Nx, std::max(1, int(std::lround(g_sub_particles[ib].x / g.dx))));
    }
    if (sub_on) {
        std::vector<sub_c2> h(size_t(sub_nsamp) * sub_nf);
        for (int sidx = 0; sidx < sub_nsamp; ++sidx) {
            const double t = double(sidx) * cfg.dft_stride * dt;   // sample at step n = sidx*stride
            for (int f = 0; f < sub_nf; ++f) {
                const double a = -sub_w[f] * t;
                h[size_t(sidx) * sub_nf + f] = make_sub_c2(real_t(std::cos(a)), real_t(std::sin(a)));
            }
        }
        CUDA_CHECK(cudaMemcpy(sub_ph, h.data(), h.size() * sizeof(sub_c2), cudaMemcpyHostToDevice));
    }
    if (sub_on) std::printf("[substrate] DFT planes: nf=%d (%.1f..%.1f nm) stride=%d  acc bytes=%.3f GB  map i=%d at %.1f nm  nsteps=%d dt=%.6e s\n",
                sub_nf, sub_lam.front(), sub_lam.back(), cfg.dft_stride, double(2 * 4 * (size_t)sub_nf * sub_npl) * double(sizeof(sub_c2)) / 1e9,
                sub_imap, sub_lam[sub_fmap], nmax_cap, dt);
    std::fflush(stdout);
    // MG1: the flux planes come from their owning domains (local k); the |E|^2 map kernel runs once per domain
    // (its incident-line part only with the first launch).
    const PbcDomain &sub_DR = dom[sub_on ? mg_owner(g_sub.k_R) : 0], &sub_DT = dom[sub_on ? mg_owner(g_sub.k_T) : 0];
    auto sub_sample = [&](int n) {
        if (!sub_on || n % cfg.dft_stride) return;   // no-op outside the substrate layout
        const sub_c2 *row = sub_ph + size_t(n / cfg.dft_stride) * sub_nf;
        const int tpb = 256;
        k_sub_accum_planes<<<ceildiv((size_t)2 * sub_npl, tpb), tpb, sub_nf * sizeof(sub_c2), stream0>>>(
            sub_acc, row, sub_DR.Ex, sub_DR.Ey, sub_DR.Hx, sub_DR.Hy, Nx, sub_DR.Nz, Ny, g_sub.k_R - sub_DR.k0, g_sub.k_T - sub_DT.k0, sub_nf,
            sub_DT.Ex, sub_DT.Ey, sub_DT.Hx, sub_DT.Hy, sub_DT.Nz);
        for (int d = 0; d < ndom; ++d) {
            const PbcDomain &D = dom[d];
            const int nf_inc = (d == 0) ? sub_nf : 0;
            const size_t nmap = sub_map_on ? (size_t)D.Nz * Ny : 0;
            if (!nf_inc && !nmap) continue;
            k_sub_accum_inc_map<<<ceildiv(std::max((size_t)nf_inc, nmap), (size_t)tpb), tpb, 0, stream0>>>(
                sub_inc, row, sub_nf, Exinc, Hyinc, k_ref, sub_map, sub_map_on, sub_fmap, D.Ex, D.Ez, D.Ey, sub_imap, D.Nz, Ny,
                nf_inc, D.k0, Nz);
        }
    };
    auto sub_write = [&](int n, bool final_) {
        if (!sub_on) return;   // no-op outside the substrate layout
        // Writes substrate_flux.dat (final) or substrate_flux_step<n>.dat (checkpoint): total and zeroth-order
        // T and R per wavelength, normalised to the incident flux density times the number of plane points.
        CUDA_CHECK(cudaStreamSynchronize(stream0));
        k_sub_reduce<<<dim3(sub_nf, 2), 256, 0, stream0>>>(sub_out, sub_acc, sub_npl, sub_nf);
        CUDA_CHECK(cudaStreamSynchronize(stream0));
        std::vector<double> o(size_t(2) * sub_nf * SUB_NOUT);
        // Audit A2: E is sampled at t_n and H at t_n - dt/2 with one phase row, so every accumulated H carries
        // exp(-i w dt/2). FDTD_PBC_HALFSTEP=1 rotates it back on the host (the exact discrete Poynting flux:
        // evanescent orders then carry no power). Unset: every output below is bit-identical to before.
        // The value is a scale s (H rotated by exp(+i s w dt/2)): 1 = the correction, -1 = reverse test (error doubled).
        // Default since job 445: the correction is on (s = 1); FDTD_PBC_HALFSTEP=0 is the legacy output, bit for bit.
        static const double hs_s = std::getenv("FDTD_PBC_HALFSTEP") ? std::atof(std::getenv("FDTD_PBC_HALFSTEP")) : 1.0;
        const bool hs_on = (hs_s != 0.0);
        if (hs_on) std::printf("[PBC-HALFSTEP] substrate planes: H rotated by exp(+i %.6g w dt/2) (default 1; FDTD_PBC_HALFSTEP=0 = legacy)\n", hs_s);
        std::vector<double2> inc(size_t(2) * sub_nf);
        CUDA_CHECK(cudaMemcpy(o.data(), sub_out, o.size() * sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(inc.data(), sub_inc, inc.size() * sizeof(double2), cudaMemcpyDeviceToHost));
        const std::string fn = cfg.output_dir + (final_ ? std::string("/substrate_flux.dat") : ("/substrate_flux_step" + std::to_string(n) + ".dat"));
        std::ofstream fo(fn);
        fo << "# SUBSTRATE total-flux planes  step=" << n << "  Npl=" << sub_npl << "  sign: S_z=0.5Re(ExHy*-EyHx*), +z = into glass\n";
        fo << "lambda_nm T_total R_total T0 R0 Sinc Ptrn Pref\n";
        for (int f = 0; f < sub_nf; ++f) {
            const double er = inc[2 * f].x, ei = inc[2 * f].y, hr = inc[2 * f + 1].x, hi = inc[2 * f + 1].y;
            // half-step rotation: Re(E conj(H e^{i th})) = cos(th) Re(E H*) + sin(th) Im(E H*); th = 0 when off
            const double th = hs_on ? hs_s * 0.5 * sub_w[f] * dt : 0.0, cth = std::cos(th), sth = std::sin(th);
            const double Sinc = hs_on ? 0.5 * (cth * (er * hr + ei * hi) + sth * (ei * hr - er * hi))
                                      : 0.5 * (er * hr + ei * hi);                // incident flux density (+z)
            const double* oR = &o[(size_t(0) * sub_nf + f) * SUB_NOUT];
            const double* oT = &o[(size_t(1) * sub_nf + f) * SUB_NOUT];
            const double Pref = hs_on ? cth * oR[0] + sth * oR[9] : oR[0];
            const double Ptrn = hs_on ? cth * oT[0] + sth * oT[9] : oT[0];
            auto zeroth = [&](const double *q) {   // flux of the plane-averaged fields, per unit cell point
                const double N = double(sub_npl);
                const double exr = q[1] / N, exi = q[2] / N, eyr = q[3] / N, eyi = q[4] / N, hxr = q[5] / N, hxi = q[6] / N, hyr = q[7] / N, hyi = q[8] / N;
                if (hs_on) {   // same rotation on the plane-averaged fields
                    const double re = (exr * hyr + exi * hyi) - (cfg.mirror ? 0.0 : (eyr * hxr + eyi * hxi));
                    const double im = (exi * hyr - exr * hyi) - (cfg.mirror ? 0.0 : (eyi * hxr - eyr * hxi));
                    return 0.5 * (cth * re + sth * im);
                }
                // mirror: Ey and Hx are odd about the mirror planes, so their averages over the full supercell vanish
                if (cfg.mirror) return 0.5 * (exr * hyr + exi * hyi);
                return 0.5 * ((exr * hyr + exi * hyi) - (eyr * hxr + eyi * hxi));
            };
            const double T = Ptrn / (double(sub_npl) * Sinc);
            const double R = -Pref / (double(sub_npl) * Sinc);
            const double T0 = zeroth(oT) / Sinc;
            const double R0 = -zeroth(oR) / Sinc;
            char buf[512];
            std::snprintf(buf, sizeof(buf), "%.3f %.9e %.9e %.9e %.9e %.9e %.9e %.9e\n", sub_lam[f], T, R, T0, R0, Sinc, Ptrn, Pref);
            fo << buf;
        }
        fo.close();
        std::printf("[substrate] wrote %s\n", fn.c_str());
        if (final_ && sub_map_on) {
            const size_t npl = (size_t)Nz * Ny;
            std::vector<sub_c2> m(3 * npl);
            CUDA_CHECK(cudaMemcpy(m.data(), sub_map, m.size() * sizeof(sub_c2), cudaMemcpyDeviceToHost));
            const double e2inc = inc[2 * sub_fmap].x * inc[2 * sub_fmap].x + inc[2 * sub_fmap].y * inc[2 * sub_fmap].y;
            std::ofstream fm(cfg.output_dir + "/substrate_E2map.csv");
            fm << "# |E|^2/|E_inc|^2 on the yz plane i=" << sub_imap << " (x=" << sub_imap * g.dx * 1e6 << " um) lambda_nm=" << sub_lam[sub_fmap]
               << " dz_nm=" << g.dz * 1e9 << " dy_nm=" << g.dy * 1e9 << " k_surf=" << g_sub.k_surf << " z_surf_cells=" << g_sub.z_surf / g.dz << "\n";
            fm << "z_index,y_index,E2\n";
            for (int k = 1; k <= Nz; ++k) for (int j = 1; j <= Ny; ++j) {
                const size_t q = size_t(k - 1) * Ny + (j - 1);
                double e2 = 0; for (int cc = 0; cc < 3; ++cc) e2 += double(m[cc * npl + q].x) * m[cc * npl + q].x + double(m[cc * npl + q].y) * m[cc * npl + q].y;
                char b2[96]; std::snprintf(b2, sizeof(b2), "%d,%d,%.5e\n", k, j, e2 / std::max(e2inc, 1e-300)); fm << b2;
            }
        }
        std::fflush(stdout);
    };
    // ---- MG1/MG2: the fused updates per domain and the halo copies between neighbouring domains ----
    // kb(D): shift applied to the CPML thresholds AND to the low-slab coefficient pointers. The local_k reverse-test
    // hook leaves both unshifted, so every domain applies the low CPML (real coefficients) at its LOCAL k and never the
    // high one (wrong for d > 0; MG1b showed that shifting only the thresholds is invisible within 500 steps because the
    // 1-D coefficient arrays are zero outside the slabs).
    auto kb = [&](const PbcDomain &D) -> int { return mg_bug_local_k ? 0 : D.k0; };
    // Threads of a launch over nzd planes: REMAP Nx*Ny*JB*ceil(nzd/JB) (nzd = D.Nz gives D.cells), legacy Nx*nzd*Ny.
    // z block of a launch over nzd planes: mg_jb, or 1 (the JB1 kernels) for a launch over at most 8 planes (the thread of
    // a cell changes, its arithmetic does not)
    // (only that small: the 24-plane CPML launches of the split-CPML default ran slower with any smaller z block -- V100
    // plain path 1.0059x main with the smallest power of two, 1.0210x with JB1; jobs TBF3, TBF4b. A whole z block of
    // planes keeps the k +- 1 neighbours in cache; narrow monitor slabs and the 1-plane overlap launches
    // gain from JB1.)
    auto mg_jb_of = [&](int nzd) -> unsigned { return (nzd <= 8 && (unsigned)nzd < mg_jb) ? 1u : mg_jb; };   // 1: the JB1 kernels
    auto mg_threads = [&](int nzd) -> size_t {
#ifdef FDTD_PBC_REMAP
        const size_t jb = mg_jb_of(nzd);
        return (size_t)Nx * (size_t)Ny * jb * (size_t)((nzd + jb - 1) / jb);
#else
        (void)mg_jb;
        return (size_t)Nx * (size_t)nzd * (size_t)Ny;
#endif
    };
    // H-field half step of domain D over its local planes k_lo..k_hi (fused kernel: Hx, Hz, Hy, CPML, TF/SF, ghosts),
    // on the compute stream of D's device with that device's copies of the 1-D arrays. (k_lo, k_hi) = (1, D.Nz) is
    // the MG1 launch (nz_dec = D.Nz, k_off = 0).
    // P31: single-GPU CPML specialization (low CPML / interior / high CPML launches; every plane is updated once,
    // with the same expressions, so the outputs are byte-identical). FDTD_PBC_SPLIT_CPML=1 forces it on (one GPU,
    // one domain, else refused), =0 forces it off. Unset: on when the build defines FDTD_PBC_SPLIT_CPML_DEFAULT
    // (tools/build_v1.sh does for sm_70) and the run has one GPU and one domain; off otherwise.
#if defined(FDTD_PBC_FASTDIV) && !defined(FDTD_PBC_REMAP)
    constexpr bool split_cpml_mapping_ok = false;
#else
    constexpr bool split_cpml_mapping_ok = true;
#endif
#ifdef FDTD_PBC_SPLIT_CPML_DEFAULT
    constexpr bool split_cpml_build_default = true;
#else
    constexpr bool split_cpml_build_default = false;
#endif
    const char *split_cpml_env = std::getenv("FDTD_PBC_SPLIT_CPML");
    const bool split_cpml_forced = split_cpml_env && std::atoi(split_cpml_env) != 0;



    if (split_cpml_forced && (ndev != 1 || ndom != 1))
        throw std::runtime_error("FDTD_PBC_SPLIT_CPML requires one GPU and one domain");

    if (split_cpml_forced && !split_cpml_mapping_ok)
        throw std::runtime_error("FDTD_PBC_SPLIT_CPML requires REMAP with FASTDIV");
    const bool split_cpml = split_cpml_env ? split_cpml_forced
                                           : (split_cpml_build_default && split_cpml_mapping_ok && ndev == 1 && ndom == 1);
    auto launch_H_part = [&](const PbcDomain &D, int k_lo, int k_hi, auto cpml) {
        if (k_hi < k_lo) return;
        const PbcDev &V = pdev[D.dvi];
        MgDevScope sc(V.id);   // a kernel launch must be issued from the stream's device
        const int nzd = k_hi - k_lo + 1;
        const size_t tot = mg_threads(nzd);
        auto go = [&](auto jb1) {
        k_update_H_all_cpml<decltype(cpml)::value, decltype(jb1)::value><<<ceildiv(tot, (size_t)threads_h), threads_h, 0, V.stream>>>(
            D.Hx, D.Hz, D.Hy, D.psi_Hxz_1, D.psi_Hxz_2, D.psi_Hyz_1, D.psi_Hyz_2,
            D.Ex, D.Ez, D.Ey, V.Exinc, V.den_hx, V.den_hz + D.k0, V.den_hy,
            V.bh_z_1 + kb(D), V.ch_z_1 + kb(D), V.bh_z_2, V.ch_z_2,
            Nx, D.Nz, Ny, nzPML_1, nzPML_2, inj_lo - D.k0, inj_hi - D.k0, use_bottom_tfsf, inv_dz, DA, DB,
            tot, nzPML_1 - kb(D), Nz - nzPML_2 + 2 - kb(D), Nz - nzPML_2 - kb(D), Nz + 1 - kb(D), inj_lo, inj_hi,
            nzd, k_lo - 1);
        };
        if (mg_jb_of(nzd) == 1u && mg_jb != 1u) go(std::true_type{}); else go(std::false_type{});
    };
    auto launch_H = [&](const PbcDomain &D, int k_lo, int k_hi) {
        if (!split_cpml) { launch_H_part(D, k_lo, k_hi, std::true_type{}); return; }
        const int lo_end = std::min(k_hi, std::max(k_lo - 1, nzPML_1 - kb(D) - 1));
        const int hi_begin = std::max(lo_end + 1, std::min(k_hi + 1, Nz - nzPML_2 + 2 - kb(D)));
        launch_H_part(D, k_lo, lo_end, std::true_type{});
        launch_H_part(D, lo_end + 1, hi_begin - 1, std::false_type{});
        launch_H_part(D, hi_begin, k_hi, std::true_type{});
    };
    // E-field half step (materials, dispersion, CPML, TF/SF, ghosts) of domain D over planes k_lo..k_hi.
    auto launch_E_part = [&](const PbcDomain &D, int k_lo, int k_hi, auto cpml) {
        if (k_hi < k_lo) return;
        const PbcDev &V = pdev[D.dvi];
        MgDevScope sc(V.id);
        const int nzd = k_hi - k_lo + 1;
        const size_t tot = mg_threads(nzd);
        auto go = [&](auto jb1) {
        if (pq_mp) k_update_E_all_plrc_cpml<true, decltype(cpml)::value, decltype(jb1)::value><<<ceildiv(tot, (size_t)threads_e), threads_e, 0, V.stream>>>(
            D.Ex, D.Ez, D.Ey,
            D.psi_plrc_ex, D.psi_plrc_ez, D.psi_plrc_ey,
            D.psi_Exz_1, D.psi_Exz_2, D.psi_Eyz_1, D.psi_Eyz_2,
            D.Hx, D.Hz, D.Hy, V.Hyinc,
            D.ex_mat_id, D.ez_mat_id, D.ey_mat_id,
            V.den_ex, V.den_ez + D.k0, V.den_ey,
            V.be_z_1 + kb(D), V.ce_z_1 + kb(D), V.be_z_2, V.ce_z_2,
            Nx, D.Nz, Ny, nzPML_1, nzPML_2, inj_lo - D.k0, inj_hi - D.k0, use_bottom_tfsf, inv_dz,
            D.pq_re_ex, D.pq_re_ez, D.pq_re_ey, D.pq_im_ex, D.pq_im_ez, D.pq_im_ey, D.pq_n,
            tot, nzPML_1 - kb(D), Nz - nzPML_2 + 2 - kb(D), Nz - nzPML_2 - kb(D), Nz + 2 - kb(D), inj_lo, inj_hi, 2 - D.k0,
            nzd, k_lo - 1);
        else k_update_E_all_plrc_cpml<false, decltype(cpml)::value, decltype(jb1)::value><<<ceildiv(tot, (size_t)threads_e), threads_e, 0, V.stream>>>(
            D.Ex, D.Ez, D.Ey,
            D.psi_plrc_ex, D.psi_plrc_ez, D.psi_plrc_ey,
            D.psi_Exz_1, D.psi_Exz_2, D.psi_Eyz_1, D.psi_Eyz_2,
            D.Hx, D.Hz, D.Hy, V.Hyinc,
            D.ex_mat_id, D.ez_mat_id, D.ey_mat_id,
            V.den_ex, V.den_ez + D.k0, V.den_ey,
            V.be_z_1 + kb(D), V.ce_z_1 + kb(D), V.be_z_2, V.ce_z_2,
            Nx, D.Nz, Ny, nzPML_1, nzPML_2, inj_lo - D.k0, inj_hi - D.k0, use_bottom_tfsf, inv_dz,
            D.pq_re_ex, D.pq_re_ez, D.pq_re_ey, D.pq_im_ex, D.pq_im_ez, D.pq_im_ey, D.pq_n,
            tot, nzPML_1 - kb(D), Nz - nzPML_2 + 2 - kb(D), Nz - nzPML_2 - kb(D), Nz + 2 - kb(D), inj_lo, inj_hi, 2 - D.k0,
            nzd, k_lo - 1);
        };
        if (mg_jb_of(nzd) == 1u && mg_jb != 1u) go(std::true_type{}); else go(std::false_type{});
    };
    auto launch_E = [&](const PbcDomain &D, int k_lo, int k_hi) {
        if (!split_cpml) { launch_E_part(D, k_lo, k_hi, std::true_type{}); return; }
        const int lo_end = std::min(k_hi, std::max(k_lo - 1, nzPML_1 - kb(D)));
        const int hi_begin = std::max(lo_end + 1, std::min(k_hi + 1, Nz - nzPML_2 + 2 - kb(D)));
        launch_E_part(D, k_lo, lo_end, std::true_type{});
        launch_E_part(D, lo_end + 1, hi_begin - 1, std::false_type{});
        launch_E_part(D, hi_begin, k_hi, std::true_type{});
    };





    // 1-D incident line half steps, on every device (each device advances its own identical copy of the line).
    auto launch_inc_H = [&]() {
        for (const PbcDev &V : pdev) {
            MgDevScope sc(V.id);
            k_incident_H_halfstep_parallel<<<ceildiv(std::max(Nz, pm - 1), threads), threads, 0, V.stream>>>(
                V.Hyinc, V.Exinc, V.Hyrinc, V.Exrinc, V.Hylinc, V.Exlinc, V.dahyinc, V.dbhyinc, V.dahyr, V.dbhyr, V.dahyl, V.dbhyl, Nz, pm,
                device_step_on ? V.step_dev : nullptr, device_step_freeze);
        }
    };
    auto launch_inc_E = [&](bool graph_kernels, real_t pulse_n) {
        for (const PbcDev &V : pdev) {
            MgDevScope sc(V.id);
            if (graph_kernels)
                k_incident_E_halfstep_parallel_graph<<<ceildiv(std::max(Nz + 1, pm - 1), threads), threads, 0, V.stream>>>(
                    V.Exinc, V.Hyinc, V.Exrinc, V.Hyrinc, V.Exlinc, V.Hylinc, V.caexinc, V.cbexinc, V.caexr, V.cbexr, V.caexl, V.cbexl,
                    Nz, pm, kf_src, V.pulse_table, V.step_dev);
            else
                k_incident_E_halfstep_parallel<<<ceildiv(std::max(Nz + 1, pm - 1), threads), threads, 0, V.stream>>>(
                    V.Exinc, V.Hyinc, V.Exrinc, V.Hyrinc, V.Exlinc, V.Hylinc, V.caexinc, V.cbexinc, V.caexr, V.cbexr, V.caexl, V.cbexl,
                    Nz, pm, kf_src, pulse_n);
        }
    };
    // One z plane of a domain array is Nx+2 runs of Ny+2 contiguous values with pitch (Nz_d+2)(Ny+2): a 2-D copy on
    // stream s (same device: D2D, as in MG1; other device: cudaMemcpy3DPeerAsync, or cudaMemcpy2DAsync with
    // cudaMemcpyDefault when FDTD_PBC_MG_COPY=uva / under graph capture). Copies the x/y ghosts of the plane too.
    auto mg_copy_plane = [&](real_t *dst, const PbcDomain &Dd, int k_dst, const real_t *src, const PbcDomain &Ds, int k_src, cudaStream_t s) {
        const size_t dpitch = size_t(Dd.Nz + 2) * size_t(Ny + 2) * sizeof(real_t), spitch = size_t(Ds.Nz + 2) * size_t(Ny + 2) * sizeof(real_t);
        const size_t w = size_t(Ny + 2) * sizeof(real_t), h = size_t(Nx + 2);
        real_t *dp = dst + idx3(0, 0, k_dst, Dd.Nz, Ny); const real_t *sp = src + idx3(0, 0, k_src, Ds.Nz, Ny);
        if (Dd.dev == Ds.dev) { CUDA_CHECK(cudaMemcpy2DAsync(dp, dpitch, sp, spitch, w, h, cudaMemcpyDeviceToDevice, s)); return; }
        if (mg_copy_uva)     { CUDA_CHECK(cudaMemcpy2DAsync(dp, dpitch, sp, spitch, w, h, cudaMemcpyDefault, s)); return; }
        cudaMemcpy3DPeerParms pp{};
        pp.srcDevice = Ds.dev; pp.dstDevice = Dd.dev;
        pp.srcPtr = make_cudaPitchedPtr(const_cast<real_t *>(sp), spitch, w, h);
        pp.dstPtr = make_cudaPitchedPtr(dp, dpitch, w, h);
        pp.extent = make_cudaExtent(w, h, 1);
        CUDA_CHECK(cudaMemcpy3DPeerAsync(&pp, s));
    };
    // cross(d, e): domains d and e live on different devices (then events order their streams)
    auto cross = [&](int d, int e) -> bool { return dom[d].dvi != dom[e].dvi; };
    bool mg_capturing = false;   // inside the CUDA-graph capture: no waits on events of the previous step
    // After the H kernels: the E kernel reads Hx and Hy at k-1 (hx_zm, hy_zm; Hz is not read at k-1), so the last
    // owned H plane of domain d becomes ghost plane 0 of domain d+1. (skip_h_halo bug hook: not done.)
    // MG2: issued on the receiver's copy stream after waiting for the sender's boundary-plane event; ev_Hh marks
    // the copy done (waited by the receiver before its E kernel and by the sender before its next H kernel).



    auto halo_H = [&]() {
        if (mg_bug_skip_h_halo) return;
        for (int d = 0; d + 1 < ndom; ++d) {
            const PbcDomain &S = dom[d], &R = dom[d + 1];
            const PbcDev &VS = pdev[S.dvi], &VR = pdev[R.dvi];
            const bool x = cross(d, d + 1);
            cudaStream_t s = x ? VR.cstream : VR.stream;



            if (x && !mg_bug_no_wait) CUDA_CHECK(cudaStreamWaitEvent(s, VS.ev_Hb, 0));
            // receiver-side protection of ghost plane 0: the previous step's field-map kernels of the receiving domain
            // (Hy map reads ghost 0 at its local plane 1) must have finished before this copy overwrites it. Cross-step
            // wait: skipped inside a graph capture (successive graph launches serialise), no-op before the first record.
            if (x && !mg_bug_no_wait && !mg_capturing && !u4_monitors.fm_done.empty())
                CUDA_CHECK(cudaStreamWaitEvent(s, u4_monitors.fm_done[d + 1], 0));
            mg_copy_plane(R.Hx, R, 0, S.Hx, S, S.Nz, s);
            mg_copy_plane(R.Hy, R, 0, S.Hy, S, S.Nz, s);
            if (x) CUDA_CHECK(cudaEventRecord(VR.ev_Hh, s));
        }



    };
    // After the E kernels: the H kernel reads Ex and Ey at k+1 (ex_zp, ey_zp; Ez is not read at k+1), so the first
    // owned E plane of domain d+1 becomes ghost plane Nz_d+1 of domain d. MG2: as above with ev_Eb / ev_Eh.
    auto halo_E = [&]() {
        for (int d = 0; d + 1 < ndom; ++d) {
            const PbcDomain &R = dom[d], &S = dom[d + 1];
            const PbcDev &VS = pdev[S.dvi], &VR = pdev[R.dvi];
            const bool x = cross(d, d + 1);
            cudaStream_t s = x ? VR.cstream : VR.stream;



            if (x && !mg_bug_no_wait) CUDA_CHECK(cudaStreamWaitEvent(s, VS.ev_Eb, 0));
            mg_copy_plane(R.Ex, R, R.Nz + 1, S.Ex, S, 1, s);
            mg_copy_plane(R.Ey, R, R.Nz + 1, S.Ey, S, 1, s);
            if (x) CUDA_CHECK(cudaEventRecord(VR.ev_Eh, s));
        }



    };
    // H phase: every domain in order. With a cross-device neighbour above and overlap on, plane Nz first (the
    // plane the neighbour needs), event, then planes 1..Nz-1; otherwise one launch. Before the launch the stream
    // waits (previous step) for its own E halo to have arrived and for the neighbour to have taken plane Nz.
    auto launch_H_all = [&]() {
        for (int d = 0; d < ndom; ++d) {



            const PbcDomain &D = dom[d];
            const PbcDev &V = pdev[D.dvi];
            const bool up = (d + 1 < ndom) && cross(d, d + 1);
            if (up && !mg_capturing) {
                if (!mg_bug_no_wait) CUDA_CHECK(cudaStreamWaitEvent(V.stream, V.ev_Eh, 0));   // consumer: ghost Nz+1 (Ex, Ey)
                CUDA_CHECK(cudaStreamWaitEvent(V.stream, pdev[dom[d + 1].dvi].ev_Hh, 0));     // source: plane Nz was read
            }
            if (up && mg_overlap && D.Nz >= 2) {
                launch_H(D, D.Nz, D.Nz);
                CUDA_CHECK(cudaEventRecord(V.ev_Hb, V.stream));
                launch_H(D, 1, D.Nz - 1);
            } else {
                launch_H(D, 1, D.Nz);
                if (up) CUDA_CHECK(cudaEventRecord(V.ev_Hb, V.stream));
            }
        }
    };
    // E phase: plane 1 first for a domain with a cross-device neighbour below, event, then planes 2..Nz. Before the
    // launch the stream waits for this step's H halo (ghost plane 0) and for the neighbour below to have taken
    // plane 1 in the previous step.
    auto launch_E_all = [&]() {
        for (int d = 0; d < ndom; ++d) {



            const PbcDomain &D = dom[d];
            const PbcDev &V = pdev[D.dvi];
            const bool dn = (d > 0) && cross(d, d - 1);
            if (dn) {
                if (!mg_bug_skip_h_halo && !mg_bug_no_wait) CUDA_CHECK(cudaStreamWaitEvent(V.stream, V.ev_Hh, 0));   // consumer: ghost 0 (Hx, Hy)
                if (!mg_capturing) CUDA_CHECK(cudaStreamWaitEvent(V.stream, pdev[dom[d - 1].dvi].ev_Eh, 0));   // source: plane 1 was read
            }
            if (dn && mg_overlap && D.Nz >= 2) {
                launch_E(D, 1, 1);
                CUDA_CHECK(cudaEventRecord(V.ev_Eb, V.stream));
                launch_E(D, 2, D.Nz);
            } else {
                launch_E(D, 1, D.Nz);
                if (dn) CUDA_CHECK(cudaEventRecord(V.ev_Eb, V.stream));
            }
        }
    };
    // FDTD_PBC_KTIMING: per-step CUDA-event timing of the H group, E group and monitors (stream loop only).
    // MG2: the events are on device 0's compute stream; before each one that stream waits for the other devices'
    // compute streams (and their halo copies), so the phases are timed across all devices.
    const bool kt_on = (std::getenv("FDTD_PBC_KTIMING") != nullptr) && !use_graph_mode;
    cudaEvent_t kt_ev[4]; double kt_sum[3] = {0, 0, 0}; long kt_n = 0;
    if (kt_on) for (int q = 0; q < 4; ++q) CUDA_CHECK(cudaEventCreate(&kt_ev[q]));
    auto kt_gather = [&]() {   // stream0 waits for every other device's compute and copy stream
        if (!multi) return;
        for (int q = 1; q < ndev; ++q) {
            CUDA_CHECK(cudaEventRecord(pdev[q].ev_join, pdev[q].stream));
            CUDA_CHECK(cudaStreamWaitEvent(stream0, pdev[q].ev_join, 0));
            CUDA_CHECK(cudaStreamWaitEvent(stream0, pdev[q].ev_Hh, 0));
            CUDA_CHECK(cudaStreamWaitEvent(stream0, pdev[q].ev_Eh, 0));
        }
        CUDA_CHECK(cudaStreamWaitEvent(stream0, pdev[0].ev_Hh, 0));
        CUDA_CHECK(cudaStreamWaitEvent(stream0, pdev[0].ev_Eh, 0));
    };
    // One time step on all devices (the MG1 order: 1-D H, 3-D H + H halos, 1-D E, 3-D E + E halos, monitors).
    // graph_kernels: the step-indexed kernels (pulse table, field-map phase table via step_dev), as in the captured
    // graph; otherwise the pulse is passed by value.
    auto mg_step = [&](int n, bool graph_kernels) {
        if (kt_on) CUDA_CHECK(cudaEventRecord(kt_ev[0], stream0));
        launch_inc_H();
        launch_H_all();
        halo_H();
        if (kt_on) { kt_gather(); CUDA_CHECK(cudaEventRecord(kt_ev[1], stream0)); }
        real_t pulse_n = real_t(0);
        if (!graph_kernels) pulse_n = real_t(std::exp(-std::pow((double(n) * dt - 4.0 * tau) / tau, 2.0)) * std::sin(wcenter * (double(n) * dt - 4.0 * tau)));
        launch_inc_E(graph_kernels, pulse_n);
        launch_E_all();
        halo_E();
        if (kt_on) { kt_gather(); CUDA_CHECK(cudaEventRecord(kt_ev[2], stream0)); }
        u4_monitors.accumulate(n, 0.0);
    };

    cudaGraph_t step_graph{};
    cudaGraphExec_t step_graph_exec{};
    // Graph mode: capture one full time step (same launches as the stream loop below). The step-dependent
    // inputs (pulse, field-map phase) are read on the device through step_dev.
    // MG2: with several devices the capture is opt-in (FDTD_PBC_MG_GRAPH=1): every stream of every device is forked
    // from stream0 at the start and joined back at the end, so the whole multi-device step is one graph. By default
    // the same graph-mode launches are issued directly each step (no capture, no per-step host sync).




    const bool mg_use_capture = use_graph_mode && (!multi || mg_graph_capture);

    cudaEvent_t ev_fork{};
    if (mg_use_capture) {
        for (const PbcDev &V : pdev) { MgDevScope sc(V.id); CUDA_CHECK(cudaMemset(V.step_dev, 0, sizeof(int))); }
        CUDA_CHECK(cudaStreamBeginCapture(stream0, cudaStreamCaptureModeGlobal));
        if (multi) {
            CUDA_CHECK(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming));
            CUDA_CHECK(cudaEventRecord(ev_fork, stream0));
            for (const PbcDev &V : pdev) {
                if (V.stream != stream0) CUDA_CHECK(cudaStreamWaitEvent(V.stream, ev_fork, 0));
                CUDA_CHECK(cudaStreamWaitEvent(V.cstream, ev_fork, 0));
            }
        }
        mg_capturing = true; u4_monitors.capturing = true;
        mg_step(0, true);   // captured once; the step number comes from step_dev
        mg_capturing = false; u4_monitors.capturing = false;
        if (multi) {
            for (const PbcDev &V : pdev) {
                if (V.stream != stream0) { CUDA_CHECK(cudaEventRecord(V.ev_join, V.stream)); CUDA_CHECK(cudaStreamWaitEvent(stream0, V.ev_join, 0)); }
                CUDA_CHECK(cudaEventRecord(V.ev_Hb, V.cstream)); CUDA_CHECK(cudaStreamWaitEvent(stream0, V.ev_Hb, 0));
            }
        }
        CUDA_CHECK(cudaStreamEndCapture(stream0, &step_graph));
        CUDA_CHECK(cudaGraphInstantiate(&step_graph_exec, step_graph, nullptr, nullptr, 0));
    }

    std::printf("Starting ADM periodic-cylinder real FDTD run: Nx=%d Nz=%d Ny=%d nfreq=%d nmax=%d\n", Nx, Nz, Ny, cfg.nfreq, nmax_cap);
    std::printf("Geometry: r=%.6g um, h=%.6g um, p=%.6g um\n", cfg.radius_um, cfg.height_um, cfg.period_um);
    std::printf("Material: n=%.6e cm^-3, eps_inf=%.6g, wp=%.6e rad/s, gamma=%.6e rad/s, mu=%.6g cm^2/Vs\n", cfg.n_cm3, cfg.eps_inf, wp, gamma, mu_cm2_vs);
    std::printf("Layout: k_src=%d k_ref=%d k_obj_lo=%d k_obj_hi=%d k_trn=%d\n", g.k_src, g.k_ref, g.k_obj_lo, g.k_obj_hi, g.k_trn);
    std::fflush(stdout);

    // --auto-shutoff LEVEL / FDTD_AUTO_SHUTOFF (src/auto_shutoff.cuh, docs/autostop.md section 8): on by default (level
    // 1e-6) in the stream loop (--auto-stop-enabled 1); --auto-stop-enabled 0 runs exactly nmax steps and launches nothing
    // from it. Every check sums E^2 over the z planes between the CPML slabs of every domain. The field rule stops
    // after the first check past the source at which the sum is <= level * peak. The spectral rule keeps running;
    // the first of the two to trigger stops the run.
    fdtd_shutoff::Rule shut;
    std::vector<fdtd_shutoff::Accum> shut_acc;   // one per device
    {
        std::string err;
        if (!fdtd_shutoff::parse_level(std::getenv("FDTD_AUTO_SHUTOFF"), 1e-6, shut.frac, err)) throw std::runtime_error(err);
        FDTD_CONTRACT_NUMBER("pbc:shutoff-level", shut.frac);
        if (!cfg.auto_stop_enabled) shut.frac = 0.0;   // a fixed-length run
        const int klo = nzPML_1 + 2, khi = Nz - nzPML_2;   // global planes of the region
        if (shut.frac > 0.0 && khi - klo < 2) { std::printf("[SHUTOFF] off: the grid is too small for a region between the CPML slabs\n"); shut.frac = 0.0; }
        if (shut.frac > 0.0) {
            shut.every = std::max(1, cfg.check_every);



            // source off (pulse centred at 4 tau, below e^-25 of its peak after 9 tau) and one more transit of the z
            // length plus the incident line's absorbing layer at the time step's Courant number, plus one interval
            shut.t_clear = (long)std::ceil(9.0 * tau / dt) + (long)std::ceil((nz_time + 2.0 * pm) * dzmin / (c * dt)) + shut.every;
            for (int d = 0; d < ndom; ++d) {
                const int id = pdev[dom[d].dvi].id;
                bool have = false; for (const auto &A : shut_acc) have |= (A.dev == id);
                if (!have) { fdtd_shutoff::Accum A; A.setup(id, (long long)(Nx + 2) * (Ny + 2) * (Nz + 2)); shut_acc.push_back(A); }
            }
            fdtd_shutoff::print_header(shut, "the z planes between the CPML slabs", ndom);
        } else if (cfg.auto_stop_enabled) std::printf("[SHUTOFF] off: the spectral rule alone decides the stop\n");
    }
    // the three E boxes of domain d at a check
    auto shut_boxes = [&](int d, int klo, int khi, const real_t *f[3], fdtd_shutoff::Box b[3]) {
        const PbcDomain &D = dom[d];
        const int g0 = std::max(klo, D.k0 + 1), g1 = std::min(khi, D.k0 + D.Nz);
        for (int c = 0; c < 3; ++c) { b[c] = fdtd_shutoff::Box{}; b[c].i0 = 1; b[c].ni = Nx; b[c].j0 = 1; b[c].nj = Ny; b[c].k0 = g0; b[c].nk = g1 - g0 + 1; }
        if (g1 < g0) { for (int c = 0; c < 3; ++c) b[c].nk = 0; return; }



        {
            f[0] = D.Ex; f[1] = D.Ey; f[2] = D.Ez;
            for (int c = 0; c < 3; ++c) {   // idx3(i, j, g - k0, Nz_d, Ny) = (i (Nz_d + 2) + (g - k0)) (Ny + 2) + j
                b[c].si = (long long)(D.Nz + 2) * (Ny + 2); b[c].sk = Ny + 2; b[c].sj = 1;
                b[c].base = -(long long)D.k0 * (Ny + 2);
            }
        }
    };

    bool auto_stopped = false;
    bool have_prev_spec = false;
    int stable_count = 0;
    int actual_nsteps = nmax_cap;
    double peak_monitor_envelope = 0.0;
    double last_spec_delta = NAN;
    double last_residual_ratio = NAN;

    const bool shut_log = std::getenv("FDTD_AUTO_SHUTOFF_LOG") != nullptr;   // --auto-shutoff: print every check
    std::ofstream autostop_trace;
    if (cfg.auto_stop_enabled) {
        autostop_trace.open(cfg.output_dir + "/autostop_trace.csv");
        if (autostop_trace) {
            autostop_trace << "step,current_envelope,peak_monitor_envelope,last_residual_ratio,last_spec_delta,spec_tol,field_tol,stable_count,stable_required,have_prev_spec,stop_triggered\n";
            autostop_trace.flush();
        } else {
            std::fprintf(stderr, "Warning: could not open %s/autostop_trace.csv for writing\n", cfg.output_dir.c_str());
        }
    }




    if (wt_on) { mg_sync_devices(); wt1 = std::chrono::steady_clock::now(); }
    for (int n = 1; n <= nmax_cap; ++n) {



        if (use_graph_mode) {
            if (mg_use_capture) {
                // every device's step counter, in order before the graph launch on stream0 (one device: MG1)
                if (!device_step_on) for (const PbcDev &V : pdev) CUDA_CHECK(cudaMemcpyAsync(V.step_dev, &n, sizeof(int), cudaMemcpyHostToDevice, stream0));
                CUDA_CHECK(cudaGraphLaunch(step_graph_exec, stream0));
            } else {
                // MG2 default with several devices: the graph-mode launches issued directly, each device's step
                // counter on its own compute stream ahead of its kernels
                if (!device_step_on) for (const PbcDev &V : pdev) CUDA_CHECK(cudaMemcpyAsync(V.step_dev, &n, sizeof(int), cudaMemcpyHostToDevice, V.stream));
                mg_step(n, true);
            }
            sub_sample(n);                                                         // substrate DFT planes
            if (cfg.checkpoint_every > 0 && n % cfg.checkpoint_every == 0 && n != nmax_cap) sub_write(n, false);
            if (sub_on && (n % 2000) == 0) { std::printf("Step %d / %d\n", n, nmax_cap); std::fflush(stdout); }
                actual_nsteps = n;
            continue;
        }
        // Stream loop, one step: 1D line H, 3D H (all domains) + H halos, 1D line E (with the source),
        // 3D E (all domains) + E halos, monitors (mg_step), then the substrate planes.
        mg_step(n, false);
        sub_sample(n);                                                             // substrate DFT planes
        if (kt_on) {
            if (multi) { CUDA_CHECK(cudaEventRecord(pdev[mon_dvi].ev_join, pdev[mon_dvi].stream)); CUDA_CHECK(cudaStreamWaitEvent(stream0, pdev[mon_dvi].ev_join, 0)); }
            CUDA_CHECK(cudaEventRecord(kt_ev[3], stream0));
        }
        if (cfg.checkpoint_every > 0 && n % cfg.checkpoint_every == 0 && n != nmax_cap) sub_write(n, false);
#ifdef FDTD_PBC_NOSYNC
        // Synchronise only when the host needs results: timing, last step, auto-stop checks, checkpoints.
        if (kt_on || n == nmax_cap || (cfg.check_every > 0 && n % cfg.check_every == 0) ||
            (cfg.checkpoint_every > 0 && n % cfg.checkpoint_every == 0))
#endif
        mg_sync_streams();   // MG2: every device's compute and copy stream (one device: stream0)
        if (kt_on) { float a = 0, b = 0, c = 0; CUDA_CHECK(cudaEventElapsedTime(&a, kt_ev[0], kt_ev[1]));
            CUDA_CHECK(cudaEventElapsedTime(&b, kt_ev[1], kt_ev[2])); CUDA_CHECK(cudaEventElapsedTime(&c, kt_ev[2], kt_ev[3]));
            kt_sum[0] += a; kt_sum[1] += b; kt_sum[2] += c; ++kt_n; }

        // Auto-stop: every check_every steps after nmin_auto, stop once the R/T spectra change by less than
        // spec_tol AND the monitor envelope has decayed below field_tol of its peak, stable_required checks in a row.
        bool stop_triggered_this_step = false;
        if (cfg.auto_stop_enabled && n >= nmin_auto && (n % cfg.check_every) == 0) {
            const int reduce_threads = 128;
            MgDevScope msc(mon_dev);   // MG2: the envelope and the accumulators are on the monitor device (stream3 is its stream)
            k_finalize_monitor_envelope<<<1, reduce_threads, size_t(4) * size_t(reduce_threads) * sizeof(double), stream3>>>(
                monitor_envelope_dev,
                sum_abs_ex_ref_blk, sum_abs_hy_ref_blk, sum_abs_ex_trn_blk, sum_abs_hy_trn_blk,
                pdev[mon_dvi].Exinc, pdev[mon_dvi].Hyinc, monitor_reduce_blocks, Nx * Ny, k_ref, k_trn);
            CUDA_CHECK(cudaMemcpyAsync(h_monitor_envelope, monitor_envelope_dev, sizeof(double), cudaMemcpyDeviceToHost, stream3));
            CUDA_CHECK(cudaMemcpyAsync(h_Ex_ref_c, Ex_ref_c, (cfg.nfreq + 1) * sizeof(cfloat), cudaMemcpyDeviceToHost, stream3));
            CUDA_CHECK(cudaMemcpyAsync(h_Hy_ref_c, Hy_ref_c, (cfg.nfreq + 1) * sizeof(cfloat), cudaMemcpyDeviceToHost, stream3));
            CUDA_CHECK(cudaMemcpyAsync(h_Ex_trn_c, Ex_trn_c, (cfg.nfreq + 1) * sizeof(cfloat), cudaMemcpyDeviceToHost, stream3));
            CUDA_CHECK(cudaMemcpyAsync(h_Hy_trn_c, Hy_trn_c, (cfg.nfreq + 1) * sizeof(cfloat), cudaMemcpyDeviceToHost, stream3));
            CUDA_CHECK(cudaMemcpyAsync(h_Ex_inc_ref_c, Ex_inc_ref_c, (cfg.nfreq + 1) * sizeof(cfloat), cudaMemcpyDeviceToHost, stream3));
            CUDA_CHECK(cudaMemcpyAsync(h_Hy_inc_ref_c, Hy_inc_ref_c, (cfg.nfreq + 1) * sizeof(cfloat), cudaMemcpyDeviceToHost, stream3));
            CUDA_CHECK(cudaMemcpyAsync(h_Ex_inc_trn_c, Ex_inc_trn_c, (cfg.nfreq + 1) * sizeof(cfloat), cudaMemcpyDeviceToHost, stream3));
            CUDA_CHECK(cudaMemcpyAsync(h_Hy_inc_trn_c, Hy_inc_trn_c, (cfg.nfreq + 1) * sizeof(cfloat), cudaMemcpyDeviceToHost, stream3));
            CUDA_CHECK(cudaStreamSynchronize(stream3));
            double current_envelope = h_monitor_envelope[0];
            peak_monitor_envelope = std::max(peak_monitor_envelope, current_envelope);
            last_residual_ratio = current_envelope / std::max(peak_monitor_envelope, 1.0e-30);
            compute_rt_power_spectra(R_P_curr, T_P_curr, inc_strength,
                                     h_Ex_ref_c, h_Hy_ref_c, h_Ex_trn_c, h_Hy_trn_c,
                                     h_Ex_inc_ref_c, h_Hy_inc_ref_c, h_Ex_inc_trn_c, h_Hy_inc_trn_c,
                                     cfg.nfreq, use_ref_incident_for_T);
            if (!have_prev_spec) {
                R_P_prev = R_P_curr;
                T_P_prev = T_P_curr;
                have_prev_spec = true;
                stable_count = 0;
            } else {
                last_spec_delta = compute_spectral_delta(R_P_curr, T_P_curr, R_P_prev, T_P_prev, inc_strength, cfg.nfreq);
                if (last_spec_delta < cfg.spec_tol && last_residual_ratio < cfg.field_tol) ++stable_count;
                else stable_count = 0;
                R_P_prev = R_P_curr;
                T_P_prev = T_P_curr;
            }
            const int stop_triggered_now = (have_prev_spec && !std::isnan(last_spec_delta) && stable_count >= cfg.stable_required) ? 1 : 0;
            std::printf("[AUTOSTOP_CHECK] step=%d env=%.9e peak=%.9e residual=%.9e spec_delta=%.9e spec_tol=%.9e field_tol=%.9e stable_count=%d/%d have_prev=%d stop=%d\n",
                        n, current_envelope, peak_monitor_envelope, last_residual_ratio, last_spec_delta,
                        cfg.spec_tol, cfg.field_tol, stable_count, cfg.stable_required, have_prev_spec ? 1 : 0, stop_triggered_now);
            std::fflush(stdout);
            if (autostop_trace) {
                autostop_trace << n << ','
                               << current_envelope << ','
                               << peak_monitor_envelope << ','
                               << last_residual_ratio << ','
                               << last_spec_delta << ','
                               << cfg.spec_tol << ','
                               << cfg.field_tol << ','
                               << stable_count << ','
                               << cfg.stable_required << ','
                               << (have_prev_spec ? 1 : 0) << ','
                               << stop_triggered_now << "\n";
                autostop_trace.flush();
            }
            if (stop_triggered_now) {
                auto_stopped = true;
                actual_nsteps = n;
                stop_triggered_this_step = true;
            }
        }

        if (!stop_triggered_this_step && shut.check_step(n)) {   // --auto-shutoff (docs/autostop.md section 8)
            double S = 0.0;
            for (auto &A : shut_acc) {
                MgDevScope sc(A.dev);
                cudaStream_t st = nullptr;
                for (int d = 0; d < ndom && !st; ++d) if (pdev[dom[d].dvi].id == A.dev) st = pdev[dom[d].dvi].stream;
                for (int d = 0; d < ndom; ++d) if (pdev[dom[d].dvi].id == A.dev) CUDA_CHECK(cudaStreamSynchronize(pdev[dom[d].dvi].stream));
                A.begin(st);
                for (int d = 0; d < ndom; ++d) if (pdev[dom[d].dvi].id == A.dev) {
                    const real_t *f[3] = {}; fdtd_shutoff::Box b[3];
                    shut_boxes(d, nzPML_1 + 2, Nz - nzPML_2, f, b);
                    for (int c3 = 0; c3 < 3; ++c3) A.add<real_t>(f[c3], b[c3], st);
                }
                CUDA_CHECK(cudaGetLastError());
                S += A.finish(st);
            }
            const fdtd_shutoff::Rule::Status st = shut.feed(n, S);
            if (shut_log || (n % (10 * shut.every)) == 0 || st != fdtd_shutoff::Rule::RUNNING) fdtd_shutoff::print_check(shut, n);
            if (st == fdtd_shutoff::Rule::STOPPED) { auto_stopped = true; actual_nsteps = n; stop_triggered_this_step = true; }
            if (st != fdtd_shutoff::Rule::RUNNING) { std::printf("[SHUTOFF] %s\n", fdtd_shutoff::summary(shut, n, nmax_cap).c_str()); std::fflush(stdout); }
        }
        if ((n % 500) == 0 || n == nmax_cap || stop_triggered_this_step) {
            std::printf("Step %d / %d\n", n, nmax_cap);
            std::fflush(stdout);
        }
        if (stop_triggered_this_step) break;
    }
    if (shut.frac > 0.0 && shut.status == fdtd_shutoff::Rule::RUNNING) std::printf("[SHUTOFF] %s\n", fdtd_shutoff::summary(shut, actual_nsteps, nmax_cap).c_str());
    for (auto &A : shut_acc) { MgDevScope sc(A.dev); A.release(); }

    if (device_step_on) {
        mg_sync_devices();
        for (const PbcDev &V : pdev) {
            MgDevScope sc(V.id); int final_step = -1;
            CUDA_CHECK(cudaMemcpy(&final_step, V.step_dev, sizeof(int), cudaMemcpyDeviceToHost));
            if (final_step != actual_nsteps)
                throw std::runtime_error("PBC device step counter mismatch");
            std::printf("[PBC-STEP] device=%d final=%d expected=%d PASS\n", V.id, final_step, actual_nsteps);
        }
    }
    if (wt_on) { mg_sync_devices(); wt2 = std::chrono::steady_clock::now(); }



    u4_monitors.steps_done = actual_nsteps;
    monitors_iface.finalize();   // monitor.hpp calling convention: once after the loop
    sub_write(actual_nsteps, true);                                                // final substrate outputs
    prefetch_managed_to_cpu(freq_thz, (cfg.nfreq + 1) * sizeof(real_t));
    if (cfg.field_monitor_enabled) {
        size_t nplane = size_t(Nz) * size_t(Ny);
        prefetch_managed_to_cpu(Ey_field_c, nplane * sizeof(cfloat));
        prefetch_managed_to_cpu(Hy_field_c, nplane * sizeof(cfloat));
        prefetch_managed_to_cpu(Ex_field_c, nplane * sizeof(cfloat));
    }
    mg_sync_devices();
    if (multi && cfg.field_monitor_enabled) {   // MG2: gather the per-domain map rows into the global maps, in k order
        for (const PbcDomain &D : dom) {
            const size_t off = (size_t)D.k0 * (size_t)Ny, nb = (size_t)D.Nz * (size_t)Ny * sizeof(cfloat);
            CUDA_CHECK(cudaMemcpy(Ey_field_c + off, D.fm_ey, nb, cudaMemcpyDefault));
            CUDA_CHECK(cudaMemcpy(Hy_field_c + off, D.fm_hy, nb, cudaMemcpyDefault));
            CUDA_CHECK(cudaMemcpy(Ex_field_c + off, D.fm_ex, nb, cudaMemcpyDefault));
        }
        mg_sync_devices();
    }
    CUDA_CHECK(cudaMemcpy(h_Ex_ref_c, Ex_ref_c, (cfg.nfreq + 1) * sizeof(cfloat), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_Hy_ref_c, Hy_ref_c, (cfg.nfreq + 1) * sizeof(cfloat), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_Ex_trn_c, Ex_trn_c, (cfg.nfreq + 1) * sizeof(cfloat), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_Hy_trn_c, Hy_trn_c, (cfg.nfreq + 1) * sizeof(cfloat), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_Ex_inc_ref_c, Ex_inc_ref_c, (cfg.nfreq + 1) * sizeof(cfloat), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_Hy_inc_ref_c, Hy_inc_ref_c, (cfg.nfreq + 1) * sizeof(cfloat), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_Ex_inc_trn_c, Ex_inc_trn_c, (cfg.nfreq + 1) * sizeof(cfloat), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_Hy_inc_trn_c, Hy_inc_trn_c, (cfg.nfreq + 1) * sizeof(cfloat), cudaMemcpyDeviceToHost));

    write_complex_spectra_outputs(cfg, freq_thz, h_Ex_ref_c, h_Hy_ref_c, h_Ex_trn_c, h_Hy_trn_c, h_Ex_inc_ref_c, h_Hy_inc_ref_c, h_Ex_inc_trn_c, h_Hy_inc_trn_c, cfg.nfreq);
    if (cfg.field_monitor_enabled) write_field_outputs(cfg, Nz, Ny, field_i, target_freq_thz, freq_thz[nf_field], Ey_field_c, Hy_field_c,
                                                     Ex_field_c, use_graph_mode);
    write_mode_summary(cfg, freq_thz, h_Ex_ref_c, h_Hy_ref_c, h_Ex_trn_c, h_Hy_trn_c, h_Ex_inc_ref_c, h_Hy_inc_ref_c, cfg.nfreq);
    write_summary(cfg, g, wp, gamma, tau_s, mu_cm2_vs, actual_nsteps, auto_stopped);

    std::printf("Saved spectra to %s/adm_unitcell_spectra_complex.dat\n", cfg.output_dir.c_str());
    std::printf("Saved monitors to %s/adm_unitcell_monitors_complex.dat\n", cfg.output_dir.c_str());
    if (cfg.field_monitor_enabled) std::printf("Saved field maps to %s/yz_field_*.csv\n", cfg.output_dir.c_str());

    // -----------------------------------------------------------------------------
    // Cleanup
    // -----------------------------------------------------------------------------
    if (wt_on) {
        const auto wt3 = std::chrono::steady_clock::now();
        auto sec = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) { return std::chrono::duration<double>(b - a).count(); };
        const double tl = sec(wt1, wt2);
        std::printf("[WALLTIME] setup %.3f s  loop %.3f s (%d steps, %.1f us/step, %.1f MCUPS whole loop)  output %.3f s  total %.3f s\n",
                    sec(wt0, wt1), tl, actual_nsteps, 1e6 * tl / std::max(actual_nsteps, 1),
                    double(Nx) * Ny * Nz * actual_nsteps / std::max(tl, 1e-12) / 1e6, sec(wt2, wt3), sec(wt0, wt3));
    }
    {   // build_info.txt (doc 97): the compile-time choices and the device, next to solver_summary.txt
        std::ofstream bi(cfg.output_dir + "/build_info.txt");
        cudaDeviceProp pr{}; int dev = 0, drv = 0; cudaGetDevice(&dev); cudaGetDeviceProperties(&pr, dev); cudaDriverGetVersion(&drv);
        bi << "real_t: " << (sizeof(real_t) == 4 ? "fp32" : "fp64") << "\n";
#ifdef FDTD_BUILD_FASTMATH   // set by tools/build_v1.sh next to --use_fast_math (nvcc does not define a macro for it)
        bi << "fast_math: 1\n";
#else
        bi << "fast_math: not recorded (built without tools/build_v1.sh fp32 flags)\n";
#endif
#ifdef FDTD_PBC_REMAP
        bi << "thread_order: remap (FDTD_PBC_JB=" << (std::getenv("FDTD_PBC_JB") ? std::getenv("FDTD_PBC_JB") : "64") << ")\n";
#else
        bi << "thread_order: legacy\n";
#endif
#ifdef FDTD_PBC_NOSYNC
        bi << "host_sync: only when needed (NOSYNC)\n";
#else
        bi << "host_sync: every step\n";
#endif
        bi << "step_path: " << (use_graph_mode ? "cuda_graph" : "stream") << "\n";
        bi << "rt_dft: " << u4_monitors.name() << " K=" << (u4_monitors.chunked ? u4_monitors.K : 0) << "\n";
        bi << "threads_h: " << threads_h << "\nthreads_e: " << threads_e << "\n";
        bi << "nvcc: " << __CUDACC_VER_MAJOR__ << "." << __CUDACC_VER_MINOR__ << "\ndriver: " << drv << "\n";
        bi << "gpu: " << pr.name << " sm_" << pr.major << pr.minor << " SMs " << pr.multiProcessorCount << "\n";
        bi << "cells: " << Nx << " x " << Ny << " x " << Nz << "\nsteps: " << actual_nsteps << "\n";
        bi << "split_cpml: " << (split_cpml ? 1 : 0)
           << (split_cpml_env ? " (FDTD_PBC_SPLIT_CPML)" : (split_cpml_build_default ? " (build default)" : "")) << "\n";
        bi << "mg_domains: " << ndom << "\n";
        bi << "mg_devices: " << ndev << (multi ? (mg_overlap ? " overlap" : " no-overlap") : "") << "\n";
        bi << "pbc_kernel_flags:"   // the opt-in / sm_70-default kernel flags of tools/build_v1.sh (FDTD_PBC_EXTRA)
#ifdef FDTD_PBC_HOIST_H
           << " HOIST_H"
#endif
#ifdef FDTD_PBC_STCS
           << " STCS"
#endif
#ifdef FDTD_PBC_MATPACK
           << " MATPACK"
#endif
#ifdef FDTD_PBC_SPLIT_CPML_DEFAULT
           << " SPLIT_CPML_DEFAULT"
#endif
           << "\n";
    }
    if (kt_on && kt_n > 0) std::printf("[KTIMING] steps=%ld  H-group %.1f us/step  E-group %.1f us/step  monitors %.1f us/step\n",
                                     kt_n, 1e3 * kt_sum[0] / kt_n, 1e3 * kt_sum[1] / kt_n, 1e3 * kt_sum[2] / kt_n);
    if (step_graph_exec) cudaGraphExecDestroy(step_graph_exec);
    if (step_graph) cudaGraphDestroy(step_graph);



    if (multi) {   // MG2: the per-device streams and events (device 0's compute stream is the MG1 stream0, left as before)
        mg_sync_devices();
        for (PbcDev &V : pdev) {
            (void)cudaStreamDestroy(V.cstream);
            if (V.stream != stream0) (void)cudaStreamDestroy(V.stream);
            (void)cudaEventDestroy(V.ev_Hb); (void)cudaEventDestroy(V.ev_Eb); (void)cudaEventDestroy(V.ev_Hh);
            for (cudaEvent_t e : u4_monitors.fm_done) (void)cudaEventDestroy(e);  u4_monitors.fm_done.clear();
            (void)cudaEventDestroy(V.ev_Eh); (void)cudaEventDestroy(V.ev_join);
        }
        if (ev_fork) (void)cudaEventDestroy(ev_fork);
        if (u4_monitors.split_trn) { (void)cudaEventDestroy(u4_monitors.ev_trn_ready); (void)cudaEventDestroy(u4_monitors.ev_trn_taken); }
        if (kt_on) for (int q = 0; q < 4; ++q) (void)cudaEventDestroy(kt_ev[q]);
        CUDA_CHECK(cudaSetDevice(devs[0]));
    }
    // All buffers from the u*/d* allocators and pbc_own::alloc are owned by pbc_own (DeviceBuffer);
    // never cudaFree them individually, that would be a double free.
    pbc_own::release_all();


    return 0;
}

// =============================================================================
// Scene entry point: runs the solver and turns any exception into "FATAL: ..." and EXIT_FAILURE,
// so command-line users get a message and a non-zero exit code while a library caller
// (e.g. a Python binding) keeps its process alive.
// =============================================================================




int scene_main(int argc, char **argv) {
    if (!fdtd::check_build_options()) return EXIT_FAILURE;



    try {
        return run_main(argc, argv);
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FATAL: %s\n", e.what());
        return EXIT_FAILURE;
    }

}

}  // namespace fdtd_scene_pbc

// Stand-alone entry point. The unified driver defines FDTD_SCENE_NO_MAIN to drop it, so that both
// scenes can live in one executable.
#ifndef FDTD_SCENE_NO_MAIN
int main(int argc, char **argv) { return fdtd_scene_pbc::scene_main(argc, argv); }
#endif
