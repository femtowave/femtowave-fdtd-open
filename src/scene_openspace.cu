#include "manual_contract_trace.hpp"
// Open-space scene (--scene openspace): 3D Yee-grid FDTD of a finite scatterer in free space.
//
// Physics in this file:
//   - CPML on all six faces of the domain
//   - total-field / scattered-field (TF/SF) plane-wave injection on a box around the scatterer
//   - materials by MaterialID: vacuum, non-dispersive dielectrics, and dispersive media (Drude or general
//     pole-residue) updated with a centered-Q ADE on an active list of cells
//   - DFT accumulation on a closed flux box, near-to-far-field (NTFF) transform, and
//     extinction / absorption / scattering spectra
//
// Coordinate frame. Every axis word in this file (x, y, z, Ex, Hy, i, j, k, Nx, dy, ...) refers to the core
// frame the solver computes in, which is the textbook frame and the user's default: the built-in
// (normal-incidence) plane wave propagates along +z, the incident E is along +x and the incident H along +y
// (E x H = +z). The 1D incident line (Exinc, Hyinc) is driven at its low-z end, the default NTFF forward
// direction is +z, the E-plane is x-z and the H-plane is y-z. Index i <-> x, j <-> y, k <-> z.
// The driver (src/fdtd.cu with src/frame.hpp) maps other orientations (--direction / --polarization) onto this
// frame; the default orientation needs no mapping. With FDTD_INCIDENT_DIR the diagonal plane wave takes its
// direction from the environment instead.
//
// Signs: H is the true magnetic field. H updates read H <- DA*H + DB*(-curl E) and E updates
// E <- CA*E + CB*(curl H) + ...; TF/SF incident terms, flux formulas and the NTFF surface currents
// (J = n x H, M = -n x E) use the true signs. The arithmetic is bit-identical to the validated code (only exact
// negations separate the two forms).
//
// Storage: 3D arrays are addressed with idx3(i, k, j, D2, D3) or Shape3::index(i, k, j) (layout.hpp), so x (i)
// is the slowest index, then z (k), and y (j) the fastest. D2 and D3 are the largest index along z and y, not
// the element count, so every extent is D + 1.
//
// Slot order: the three-component vectors of the diagonal plane wave (DPW) struct (m, u, K, pol, J), the DPW
// Lines/Box/inside() arguments and idx/idy/idz slots, and the NTFF direction arrays (g_ff_u, g_ff_e, rh, th_,
// ph_, N, L) are stored in the order (x, z, y): index 0 = x, 1 = z, 2 = y. This is an odd permutation of
// (x, y, z), so a cross product written in slot components carries an extra minus sign.
// The conversions and that sign rule live in one place, src/storage_frame.hpp (fdtd::sframe: to_physical, to_storage,
// cross_storage, face normals, NTFF current terms, polarisation basis), checked by tests/unit/storage_frame_test.cc.
// Host code calls it; device kernels keep their hand-written forms (unchanged SASS) and point to it in comments.
//
// This file is the validated open-boundary path (timestep ordering, CPML, TF/SF). Periodic or Bloch
// boundaries belong in a separate solver (scene_pbc.cu), not in the CPML branch of this one.
//
// MG1b: FDTD_OPEN_DOMAINS=N / FDTD_OPEN_SPLIT splits the grid into x slabs on one GPU (struct Dom, open_domain.hpp),
// bit-identical to the single domain. MG3: FDTD_OPEN_DEVICES=N places slab d on GPU d of the node (struct MgCtx below:
// per-device streams / events / replicated 1-D state and coefficient tables, peer halo copies, boundary-plane-first
// launches so the halo copy overlaps the interior, per-device monitor accumulators merged on device 0), bit-identical
// to FDTD_OPEN_DOMAINS=N on one GPU. With N = 1 nothing is ever cudaSetDevice'd and every launch, copy and stream is
// the MG1b one.
// ---------------------------------------------------------------------------

#include <cstdio>
#include <cstring>
#include "build_options.hpp"



#include <cstdlib>
#include <stdexcept>
#include <memory>
#include <string>
#include <vector>
#include <cmath>
#include <cfloat>
#include <ctime>
#include <complex>
#include <thrust/complex.h>
#include <cublas_v2.h>
#include <type_traits>
#include <vector>
#include <cuda_runtime.h>
#if defined(FDTD_PRODUCTION_CHUNKED) && !defined(FDTD_C32_FP32)
#error "FDTD_PRODUCTION_CHUNKED needs FDTD_C32_FP32: without it the chunked GEMM silently runs in fp64 (job 377 found exactly this)"
#endif
#include <climits>     // must stay at file scope: inside the namespace below these headers break the nvcc/gcc-13 build
#include <algorithm>
#include <chrono>

// ---------------------------------------------------------------------------
// Index helpers (defined in layout.hpp next to Shape3 / View3):
//     idx3(i, k, j, D2, D3) = (i*(D2+1) + k)*(D3+1) + j      (x slowest, then z, y fastest)
// The parameters are size_t, so each int argument is converted at the call site (a negative value wraps).
// Array dimensions in this code base are the largest index, not the element count, hence the +1 on every
// extent. A missing +1 in a hand-written stride compiles and silently gives wrong results.
// ---------------------------------------------------------------------------
#include "layout.hpp"
using fdtd::idx2;
using fdtd::idx3;

// Precision layers (precision.hpp): real_t for field storage and kernel arithmetic, acc_t for the DFT
// accumulators, coeff_t (always double) for the host-side coefficient derivation.
#include "precision.hpp"
#include "config.hpp"

// Library code must not call exit(): this file may be loaded into another process (e.g. through Python
// bindings), where exit() would kill the whole interpreter. CUDA errors throw instead, and the code that
// catches the exception decides what to print.
static void cuda_check(cudaError_t e, const char* file, int line) {
    if (e != cudaSuccess) {
        char buf[512];
        std::snprintf(buf, sizeof buf, "CUDA error %s:%d: %s", file, line, cudaGetErrorString(e));
        throw std::runtime_error(buf);
    }
}
#define CUDA_CHECK(call) cuda_check((call), __FILE__, __LINE__)

// memory.hpp (DeviceBuffer) needs CUDA_CHECK, so it is included after the definition above.
#include "memory.hpp"
#include "monitor.hpp"
#include "auto_shutoff.cuh"   // --auto-shutoff / FDTD_AUTO_SHUTOFF (docs/autostop.md section 8); off: nothing allocated or launched
#include "step_plan.hpp"
#include "boundary_policy.hpp"   // boundary type of each domain face
#include "geom_audit.hpp"        // host-only JSON dump of the geometry audit (FDTD_GEOM_AUDIT)
#include "storage_frame.hpp"     // slot order (x, z, y) <-> physical (x, y, z); cross products in slot order
#include "dispersion_loss.hpp"   // host only: eps'' of a pole-residue set for the volume monitor (item B8)
#include "ntff_gpu.cuh"

// ---------------------------------------------------------------------------
// CUDA_HINT: issue a Unified-Memory performance hint and ignore a failure.
//
// WSL2 rejects UM hints that name a device (cudaMemAdvise SetPreferredLocation / SetAccessedBy,
// cudaMemPrefetchAsync) with "invalid device ordinal", while cudaMallocManaged / cudaMalloc / cudaMemcpy /
// cudaFree work normally. The hints cannot change any computed value, and the pointers they apply to are
// moved to plain device memory by promote_managed_to_device() right afterwards anyway.
//
// Ignoring the return value is not enough: the error would stay in CUDA's last-error state and be picked up
// by the first cudaGetLastError() in the time loop, so it is cleared explicitly. Such argument-validation
// errors are not sticky; the context stays fully usable. On native Linux the hints succeed as before.
// ---------------------------------------------------------------------------
#define CUDA_HINT(call) do { cudaError_t _hint_e = (call); (void)_hint_e; \
                             (void)cudaGetLastError(); } while (0)

// ---------------------------------------------------------------------------
// Memory invariant, machine-checked by audit_ptr_ / FDTD_AUDIT:
//
//   every pointer touched in the time loop must come from cudaMalloc, never from cudaMallocManaged.
//
// Violations are silent. On Windows (WDDM) and WSL managed memory cannot be prefetched, so managed arrays are
// accessed from host memory over PCIe (about 40x slower than device memory for the DFT accumulators), and WSL
// caps managed allocations at 1 GB, far below what cudaMalloc allows, so large grids run out of memory. The
// program still runs, only slowly or not at all on big grids, so a check is needed rather than care.
// The audit list is generated mechanically: all pointer arguments of the kernel launches in the time loop.
//
// Arrays that only need zero initialisation (e.g. the field arrays) are therefore allocated directly on the
// device with dcalloc(); only arrays the host fills go through managed memory and promote_managed_to_device().
// ---------------------------------------------------------------------------
static int audit_ptr_(const char* name, const void* p, int verbose) {
    if (!p) return 0;
    cudaPointerAttributes a{};
    cudaError_t e = cudaPointerGetAttributes(&a, p);
    if (e != cudaSuccess) { (void)cudaGetLastError(); return 0; }
    if (a.type == cudaMemoryTypeManaged) {
        std::fprintf(stderr, "    [managed] %s\n", name);
        return 1;
    }
    if (a.type != cudaMemoryTypeDevice) {
        if (verbose) std::fprintf(stderr, "    [type=%d] %s\n", (int)a.type, name);
        return 1;
    }
    return 0;
}
#define FDTD_AUDIT(p) n_bad += audit_ptr_(#p, (const void*)(p), 1)

template <typename T>
static T* dcalloc(size_t n) {
    T* p = nullptr;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&p), n * sizeof(T)));
    CUDA_CHECK(cudaMemset(p, 0, n * sizeof(T)));
    return p;
}

__constant__ unsigned char c_mat_model[8];
__constant__ unsigned char c_mat_is_drude[8];
__constant__ double c_mat_ca[8];
__constant__ double c_mat_cb[8];
// FDTD_OPEN_EF32 (on by default in the fp32 build since this change; not byte-identical to the earlier default): the
// non-dispersive E update of the open-space scene (k_update_E?_nondispersive and the fused E kernel) computed in float
// instead of double, with the coefficients rounded to float once. -DFDTD_OPEN_E64 restores the double E update (OE_T
// double, the earlier default code). The fp64 build is unchanged.
// EF32 has no division by the grid spacing: the CPML psi term multiplies by RN(1/h) (__frcp_rn) and the TF/SF face
// corrections are written with OE_TFS (same forms as the update). Not byte-identical to the earlier EF32 (__fdiv_rn psi,
// compiler-contracted face sums); the E64 and fp64 builds keep their expressions. Why: a fused kernel that
// uses the same macros reproduces the plain values bit for bit at any grid spacing, without a division in the loop.
#if defined(FDTD_USE_FLOAT) && !defined(FDTD_OPEN_E64) && !defined(FDTD_OPEN_EF32)
#define FDTD_OPEN_EF32
#endif
#if defined(FDTD_OPEN_EF32) && defined(FDTD_OPEN_E64)
#error "FDTD_OPEN_EF32 and FDTD_OPEN_E64 exclude each other"
#endif
#ifdef FDTD_OPEN_EF32
#ifndef FDTD_USE_FLOAT
#error "FDTD_OPEN_EF32 needs the fp32 build (FDTD_USE_FLOAT)"
#endif
__constant__ float c_mat_caf[8];
__constant__ float c_mat_cbf[8];
#define OE_T float
#define OE_CA(m) c_mat_caf[m]
#define OE_CB(m) c_mat_cbf[m]
#else
#define OE_T double
#define OE_CA(m) c_mat_ca[m]
#define OE_CB(m) c_mat_cb[m]
#endif
// The arithmetic of the non-dispersive E update and of the H update (plain and fused kernels): curl term
// OE_CURL(a, b, c, d) = a*b + c*d, update OE_UPD(x, u, y, v) = x*u + y*v, CPML memory OE_PSI(b, p, c, d, h) = b*p + c*d/h
// (EF32: b*p + (c*d)*RN(1/h), no division),
// CPML term OE_ADD(v, m, p) = v + m*p, difference OE_SUB(a, b) = a - b.
// FDTD_OPEN_EF32: written with explicit round-to-nearest intrinsics, so the rounding (which product is fused into an FMA)
// is fixed in the source and does not depend on the compiler's contraction choices; a fused kernel that uses the same
// macros reproduces these values bit for bit. -DFDTD_OPEN_E64 and the fp64 build: the plain C expressions of the earlier
// code (the expansion is the same expression, so those builds are unchanged).
#ifdef FDTD_OPEN_EF32
#define OE_SUB(a, b) __fsub_rn((a), (b))
#define OE_CURL(a, b, c, d) __fmaf_rn((a), (b), __fmul_rn((c), (d)))
#define OE_UPD(x, u, y, v) __fmaf_rn((y), (v), __fmul_rn((x), (u)))
#define OE_PSI(b, p, c, d, h) __fmaf_rn((b), (p), __fmul_rn(__fmul_rn((c), (d)), __frcp_rn(h)))
#define OE_ADD(v, m, p) __fmaf_rn((m), (p), (v))
// TF/SF face correction x*u + y*((a*b + c*d) + inc/h), inc carrying its sign: the same OE_CURL and OE_UPD forms as the
// update, and the incident term as fma(inc, RN(1/h), sum). No division in either (the reciprocal of a kernel argument
// is computed with __frcp_rn, which rounds correctly, so every kernel that uses these macros gets the same value).
#define OE_TFS(x, u, y, a, b, c, d, inc, h) OE_UPD((x), (u), (y), __fmaf_rn((inc), __frcp_rn(h), OE_CURL((a), (b), (c), (d))))
#else
#define OE_SUB(a, b) ((a) - (b))
#define OE_CURL(a, b, c, d) ((a) * (b) + (c) * (d))
#define OE_UPD(x, u, y, v) ((x) * (u) + (y) * (v))
#define OE_PSI(b, p, c, d, h) ((b) * (p) + (c) * (d) / (h))
#define OE_ADD(v, m, p) ((v) + (m) * (p))
#endif
__constant__ double c_mat_cc[8];

// ---------------------------------------------------------------------------
// Dispersive media: centered-Q ADE (CCPR) for a pole-residue permittivity.
//
// Convention (checked against tidy3d 2.12.0 by audit_materials.py):
//     eps(w) = eps_inf - sum_p [ c_p/(j w + a_p) + conj(c_p)/(j w + conj(a_p)) ]
//     each pole is (a, c) = (pole, residue); causal and passive <=> Re(a) <= 0
// A Drude term splits into (a = -gamma, c = -wp^2/(2 gamma)) and (a = 0, c = +wp^2/(2 gamma)).
//
// Update (trapezoidal / Tustin):
//     Q_p^{n+1} = alpha_p Q_p^n + beta_p (E^n + E^{n+1})
//     alpha_p = (1 + a_p dt/2)/(1 - a_p dt/2)      beta_p = (c_p dt/2)/(1 - a_p dt/2)
//     E^{n+1} = ( eps_inf E^n + 2Re(sum Q_p^n) + dE_vac
//                 - 2Re(sum(alpha_p Q_p^n + beta_p E^n)) ) / denE
//     denE    = eps_inf + 2Re(sum beta_p)
//     dE_vac  = (dt/(eps0 eps_bg)) * (curl H + CPML)
//
// Only the P "half" poles are stored and the conjugate half enters as 2Re(): the conjugate state always equals
// the conjugate of the stored one (both start at 0), so storing it would double memory and arithmetic.
//
// In the unfused path the Q update is a separate kernel (k_update_E?_cq_memory) because the TF/SF correction
// kernels (k_correct_E?_tfsf_faces) run between the E update and the Q update, and E^{n+1} is final only after
// them; folding Q into the E kernel would let a dispersive cell on a TF/SF face see an uncorrected E. With the
// particle at the centre and the TF/SF box in vacuum this cannot happen, but the ordering must not rely on it.
// The fused kernels (k_update_E?_drude_fused) do advance Q inside the E kernel and so do rely on it.
#ifndef FDTD_CQ_MAXP
#define FDTD_CQ_MAXP 8
#endif
__constant__ int    c_cq_np;
// All-real poles: Q_im stays exactly 0, so skipping it is bit-identical (adding -0.0*0.0 changes no bit) and
// halves the auxiliary-state traffic. The requirement is identical bits, not "close enough".
__constant__ int    c_cq_real_only;
__constant__ double c_cq_eps_inf;
__constant__ double c_cq_inv_denE;
__constant__ double c_cq_cbvac;
__constant__ double c_cq_alpha_re[FDTD_CQ_MAXP];
__constant__ double c_cq_alpha_im[FDTD_CQ_MAXP];
__constant__ double c_cq_beta_re[FDTD_CQ_MAXP];
__constant__ double c_cq_beta_im[FDTD_CQ_MAXP];

// Minimal pole-residue reader for this project's material JSON schema only. Deliberately not a general parser:
// a general parser would silently accept what it does not understand, and every field here feeds the CFL
// limit and passivity. A missing field is FATAL; there are no default fallbacks.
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
    // pole_residue: the convention must be stated explicitly, and only the two known ones are accepted
    const char* cv = std::strstr(s, "\"convention\"");
    if (!cv) { std::fprintf(stderr, "FATAL: material file is missing convention (tidy3d / project)\n"); return 0; }
    const char* cve = std::strchr(cv, ',');
    const bool tidy = std::strstr(cv, "tidy3d") && (!cve || std::strstr(cv, "tidy3d") < cve);
    const bool proj = std::strstr(cv, "project") && (!cve || std::strstr(cv, "project") < cve);
    if (!tidy && !proj) { std::fprintf(stderr, "FATAL: convention must be tidy3d or project\n"); return 0; }
    // each pole: "a": [re, im] followed by "c": [re, im]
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
        // The only place where the convention is converted (see docs/materials.md): the published (tidy3d)
        // form gives Im(eps) < 0, this project uses Im(eps) > 0, so take the complex conjugate.
        f->ar[np] = a0; f->ai[np] = tidy ? -a1 : a1;
        f->cr[np] = c0; f->ci[np] = tidy ? -c1 : c1;
        ++np; p = e4;
    }
    if (np == 0) { std::fprintf(stderr, "FATAL: material file has no poles\n"); return 0; }
    f->np = np; f->is_drude = 0;
    return 1;
}

// ---------------------------------------------------------------------------
// MG3: the devices of this run. g_mg_devs holds the CUDA ids of every device that runs kernels (one entry, the
// current device, without FDTD_OPEN_DEVICES); every __constant__ upload goes to all of them, because each device has
// its own copy of the module's constant bank. MgDevScope sets the current device for the lifetime of the object and
// restores the previous one; with d < 0 or d == the current device it does nothing, so the single-device path never
// calls cudaSetDevice.
// ---------------------------------------------------------------------------
namespace {   // internal linkage: the PBC scene (MG2) has a struct of the same name in its own translation unit
static std::vector<int> g_mg_devs;
struct MgDevScope {
    int prev = 0; bool changed = false;
    explicit MgDevScope(int d) { if (d < 0) return; CUDA_CHECK(cudaGetDevice(&prev)); if (d != prev) { CUDA_CHECK(cudaSetDevice(d)); changed = true; } }
    ~MgDevScope() { if (changed) (void)cudaSetDevice(prev); }
    MgDevScope(const MgDevScope&) = delete; MgDevScope& operator=(const MgDevScope&) = delete;
};
template <class T>
void mg_to_symbol_all(const T& sym, const void* src, size_t n) {
    if (g_mg_devs.size() <= 1) { CUDA_CHECK(cudaMemcpyToSymbol(sym, src, n)); return; }   // the MG1b call, current device
    for (int d : g_mg_devs) { MgDevScope sc(d); CUDA_CHECK(cudaMemcpyToSymbol(sym, src, n)); }
}
}  // namespace

static void upload_cq_constants(int np, double eps_inf, double denE, double cbvac,
                                const double* ar, const double* ai,
                                const double* br, const double* bi, int real_only) {
    double zr[FDTD_CQ_MAXP] = {}, zi[FDTD_CQ_MAXP] = {}, wr[FDTD_CQ_MAXP] = {}, wi[FDTD_CQ_MAXP] = {};
    for (int m = 0; m < np; ++m) { zr[m] = ar[m]; zi[m] = ai[m]; wr[m] = br[m]; wi[m] = bi[m]; }
    const double inv = 1.0 / denE;
    mg_to_symbol_all(c_cq_np,       &np,    sizeof(int));
    mg_to_symbol_all(c_cq_real_only, &real_only, sizeof(int));
    mg_to_symbol_all(c_cq_eps_inf,  &eps_inf, sizeof(double));
    mg_to_symbol_all(c_cq_inv_denE, &inv,   sizeof(double));
    mg_to_symbol_all(c_cq_cbvac,    &cbvac, sizeof(double));
    mg_to_symbol_all(c_cq_alpha_re, zr, sizeof zr);
    mg_to_symbol_all(c_cq_alpha_im, zi, sizeof zi);
    mg_to_symbol_all(c_cq_beta_re,  wr, sizeof wr);
    mg_to_symbol_all(c_cq_beta_im,  wi, sizeof wi);
}

// ---------------------------------------------------------------------------
// Lifetime of the __constant__ material tables.
//
// These five tables are process-wide global state. For a single run that is fine, but once this file is loaded
// through Python bindings, a second Solver that forgot to upload its tables would silently reuse the previous
// solver's materials: plausible but wrong results, with no error message.
// MaterialTableGuard ties the tables to an object: upload() fills them and the destructor zeroes them, so a
// forgotten upload gives a visibly wrong result (every cell reads as model 0, vacuum) instead of a silent one.
// ---------------------------------------------------------------------------
class MaterialTableGuard {
public:
    MaterialTableGuard() = default;
    MaterialTableGuard(const MaterialTableGuard&)            = delete;
    MaterialTableGuard& operator=(const MaterialTableGuard&) = delete;

    void upload(const unsigned char* model, const unsigned char* is_drude,
                const double* ca, const double* cb, const double* cc) {
        mg_to_symbol_all(c_mat_model,    model,    8 * sizeof(unsigned char));   // MG3: on every device of the run
        mg_to_symbol_all(c_mat_is_drude, is_drude, 8 * sizeof(unsigned char));
        mg_to_symbol_all(c_mat_ca,       ca,       8 * sizeof(double));
        mg_to_symbol_all(c_mat_cb,       cb,       8 * sizeof(double));
        mg_to_symbol_all(c_mat_cc,       cc,       8 * sizeof(double));
#ifdef FDTD_OPEN_EF32
        { float caf[8], cbf[8]; for (int m = 0; m < 8; ++m) { caf[m] = (float)ca[m]; cbf[m] = (float)cb[m]; }
          mg_to_symbol_all(c_mat_caf, caf, sizeof caf); mg_to_symbol_all(c_mat_cbf, cbf, sizeof cbf); }
#endif
        armed_ = true;
    }

    ~MaterialTableGuard() {
        if (!armed_) return;
        const unsigned char x8[8] = {0};
        const double        zd[8] = {0.0};
        std::vector<int> devs = g_mg_devs;   // MG3: zero the table on every device (errors ignored, as before)
        if (devs.size() <= 1) devs.assign(1, -1);
        for (int d : devs) {
            int prev = 0; bool sw = false;
            if (d >= 0 && cudaGetDevice(&prev) == cudaSuccess && prev != d) sw = (cudaSetDevice(d) == cudaSuccess);
            (void)cudaMemcpyToSymbol(c_mat_model,    x8, sizeof x8);
            (void)cudaMemcpyToSymbol(c_mat_is_drude, x8, sizeof x8);
            (void)cudaMemcpyToSymbol(c_mat_ca,       zd, sizeof zd);
            (void)cudaMemcpyToSymbol(c_mat_cb,       zd, sizeof zd);
            (void)cudaMemcpyToSymbol(c_mat_cc,       zd, sizeof zd);
            if (sw) (void)cudaSetDevice(prev);
        }
    }
private:
    bool armed_ = false;
};


enum ModelType {
    MODEL_VACUUM = 0,
    MODEL_DIELECTRIC_CONST = 1,
    MODEL_DRUDE = 2,
    MODEL_DESIGN = 3    // --design: a sample whose eps is its own value (per-sample ca / cb on the design lists); it carries
                        // the Drude flag so the non-dispersive kernels skip it, and k_update_E*_design updates it
};

enum MaterialId {
    MAT_VACUUM = 0,
    MAT_CORE_DIELECTRIC = 1,
    MAT_DRUDE_A = 2,
    MAT_DRUDE_B = 3,
    MAT_DRUDE_C = 4,
    MAT_PASSIVE_INTERFACE = 5,  // vacuum provisional update, then sparse centered-Q correction
    MAT_DESIGN = 5              // --design with an eps map: the design samples (FDTD_PASSIVE_HARMONIC is refused with --design,
                                // so the slot is free); model MODEL_DESIGN, Drude flag set, coefficients per sample
};

enum SceneCase {
    SCENE_DRUDE_PARTICLE = 1,
    SCENE_DRUDE_SHELL_CORE = 2,
    // Two diagnostic scenes, used to isolate the source of a non-decaying residual field.
    SCENE_DIELECTRIC_PARTICLE = 3,   // non-dispersive dielectric sphere (eps = eps_core = 2.25, n = 1.5)
    SCENE_VACUUM = 4,                // no scatterer at all
    SCENE_STRUCTURE = 5              // the objects of a structure file (--structure FILE; g_struct below)
};

struct MaterialDef {
    const char* name;
    ModelType model;
    double eps_r;
    double ca;
    double cb;
    double cc;
};

static int count_active_ex_if(const unsigned char* mat, int Nx, int Nz, int Ny, const unsigned char* predicate) {
    int n = 0;
    for (int j = 1; j <= Ny + 1; ++j) for (int k = 1; k <= Nz + 1; ++k) for (int i = 1; i <= Nx; ++i) {
        unsigned char mid = mat[idx3(i,k,j,Nz+1,Ny+1)];
        if (predicate[mid]) ++n;
    }
    return n;
}

// ie: largest x index of the Ez / Ey lists (Nx + 1 for the whole grid; an x slab that is not the last one stops at
// its last owned plane Nx_d, so the ghost plane Nx_d + 1 is not in its list).
static int count_active_ez_if(const unsigned char* mat, int ie, int Nz, int Ny, const unsigned char* predicate) {
    int n = 0;
    for (int j = 1; j <= Ny + 1; ++j) for (int k = 1; k <= Nz; ++k) for (int i = 1; i <= ie; ++i) {
        unsigned char mid = mat[idx3(i,k,j,Nz,Ny+1)];
        if (predicate[mid]) ++n;
    }
    return n;
}

static int count_active_ey_if(const unsigned char* mat, int ie, int Nz, int Ny, const unsigned char* predicate) {
    int n = 0;
    for (int j = 1; j <= Ny; ++j) for (int k = 1; k <= Nz + 1; ++k) for (int i = 1; i <= ie; ++i) {
        unsigned char mid = mat[idx3(i,k,j,Nz+1,Ny)];
        if (predicate[mid]) ++n;
    }
    return n;
}

static void fill_active_list_ex_if(const unsigned char* mat, int Nx, int Nz, int Ny, const unsigned char* predicate, unsigned int* list) {
    int n = 0;
    for (int j = 1; j <= Ny + 1; ++j) for (int k = 1; k <= Nz + 1; ++k) for (int i = 1; i <= Nx; ++i) {
        unsigned char mid = mat[idx3(i,k,j,Nz+1,Ny+1)];
        if (predicate[mid]) list[n++] = (unsigned int)idx3(i,k,j,Nz+1,Ny+1);
    }
}

static void fill_active_list_ez_if(const unsigned char* mat, int ie, int Nz, int Ny, const unsigned char* predicate, unsigned int* list) {
    int n = 0;
    for (int j = 1; j <= Ny + 1; ++j) for (int k = 1; k <= Nz; ++k) for (int i = 1; i <= ie; ++i) {
        unsigned char mid = mat[idx3(i,k,j,Nz,Ny+1)];
        if (predicate[mid]) list[n++] = (unsigned int)idx3(i,k,j,Nz,Ny+1);
    }
}

static void fill_active_list_ey_if(const unsigned char* mat, int ie, int Nz, int Ny, const unsigned char* predicate, unsigned int* list) {
    int n = 0;
    for (int j = 1; j <= Ny; ++j) for (int k = 1; k <= Nz + 1; ++k) for (int i = 1; i <= ie; ++i) {
        unsigned char mid = mat[idx3(i,k,j,Nz+1,Ny)];
        if (predicate[mid]) list[n++] = (unsigned int)idx3(i,k,j,Nz+1,Ny);
    }
}

__device__ __forceinline__ void decode_ex_id(unsigned int id, int Nz, int Ny, int& i, int& k, int& j) {
    const unsigned int stride_j = (unsigned int)(Ny + 2);
    const unsigned int stride_k = (unsigned int)(Nz + 2) * stride_j;
    i = (int)(id / stride_k);
    unsigned int rem = id - (unsigned int)i * stride_k;
    k = (int)(rem / stride_j);
    j = (int)(rem - (unsigned int)k * stride_j);
}

__device__ __forceinline__ void decode_ez_id(unsigned int id, int Nz, int Ny, int& i, int& k, int& j) {
    const unsigned int stride_j = (unsigned int)(Ny + 2);
    const unsigned int stride_k = (unsigned int)(Nz + 1) * stride_j;
    i = (int)(id / stride_k);
    unsigned int rem = id - (unsigned int)i * stride_k;
    k = (int)(rem / stride_j);
    j = (int)(rem - (unsigned int)k * stride_j);
}

__device__ __forceinline__ void decode_ey_id(unsigned int id, int Nz, int Ny, int& i, int& k, int& j) {
    const unsigned int stride_j = (unsigned int)(Ny + 1);
    const unsigned int stride_k = (unsigned int)(Nz + 2) * stride_j;
    i = (int)(id / stride_k);
    unsigned int rem = id - (unsigned int)i * stride_k;
    k = (int)(rem / stride_j);
    j = (int)(rem - (unsigned int)k * stride_j);
}

static MaterialDef make_vacuum_material(double epso, double dt, double eps_r) {
    MaterialDef m{};
    m.name = "vacuum";
    m.model = MODEL_VACUUM;
    m.eps_r = eps_r;
    m.ca = 1.0;
    m.cb = (dt / epso) / eps_r;
    m.cc = 1.0 / eps_r;
    return m;
}

static MaterialDef make_const_dielectric_material(const char* name, double epso, double dt, double eps_r) {
    MaterialDef m{};
    m.name = name;
    m.model = MODEL_DIELECTRIC_CONST;
    m.eps_r = eps_r;
    m.ca = 1.0;
    m.cb = (dt / epso) / eps_r;
    m.cc = 1.0 / eps_r;
    return m;
}

static MaterialDef make_drude_material(const char* name, double epso, double dt, double eps_bg, double epsr, double chi0, double xi0) {
    MaterialDef m{};
    const double den = epsr + chi0 - xi0;
    m.name = name;
    m.model = MODEL_DRUDE;
    m.eps_r = epsr;
    m.ca = (epsr - xi0) / den;
    m.cb = (dt / (epso * eps_bg)) / den;
    m.cc = 1.0 / den;
    return m;
}

// ===========================================================================
// Geometry layer (geometry.hpp): each shape is a signed distance function (SDF). Besides inside/outside, the
// SDF magnitude and gradient give the fill fraction and interface normal needed for subpixel smoothing.
// ===========================================================================
#include "geometry.hpp"
#include "structure.hpp"     // host only: --structure FILE (scene code 5; docs/structure_file.md)
#include "design_region.hpp" // host only: --design FILE (design regions, region DFT, current sources; docs/inverse_design_m1.md)
#include "source.hpp"
#include "graded_open.hpp"   // host only: graded x/y/z axes of this scene (FDTD_NU_FINE_NM, step NU3)
#include "open_domain.hpp"   // host only: MG1b x-slab plan (FDTD_OPEN_DOMAINS / FDTD_OPEN_SPLIT) and split rule
#include "subpixel.hpp"      // host only: the correction list of the subpixel smoothing (FDTD_SUBPIXEL=1, step SP1)

// The whole solver lives in its own namespace: it is built into one executable together with the other scene,
// and both define many identical global names (Config, idx3, many __global__ kernels). __global__ functions
// are legal inside a namespace; only their mangled names change.
namespace fdtd_scene_open {

#include "passive_harmonic_interface.cuh" // opt-in sparse correction; default has no launches
static std::string g_shutoff_report;   // the shutoff outcome for build_info.txt (empty: not run)

// Symmetry planes; every value is 0 when off, so the default path is unchanged.
// PEC plane at the low-x boundary (i = 1), FDTD_SYM_X=1:
__constant__ int c_tfx = 0;   // TF region starts at x index i = tfsf + c_tfx
__constant__ int c_fbx = 0;   // flag: x index of the z- and y-normal flux-box faces = i + tff*(1-c_fbx); 1 => start at the plane
static int g_sym_x = 0;       // host: FDTD_SYM_X=1
static int g_tfx_delta = 0;   // host copy of c_tfx
// PMC plane at the low-y boundary (j = 1), FDTD_SYM_Y=1:
__constant__ int c_tfy = 0;   // TF region starts at y index j = tfsf + c_tfy
__constant__ int c_fby = 0;   // flag: y index of the z- and x-normal flux-box faces = j + tff*(1-c_fby); 1 => start at the plane
static int g_sym_y = 0;       // host: FDTD_SYM_Y=1
static int g_open_fused = 0;   // 1 with FDTD_OPEN_FUSED=1: one kernel for Hx/Hz/Hy and one for the non-dispersive Ex/Ez/Ey (open_fused.cuh)
                               // (2: stride indexing; 3: stride indexing in the PBC thread order, FDTD_OPEN_JB planes per block)
static unsigned g_open_jb = 64;   // FDTD_OPEN_JB (FUSED=3): consecutive k planes swept along i, a power of two 1..256
static int g_drude_fused = 1;   // 0 with FDTD_DRUDE_UNFUSED=1: separate save-E^n / E-update / Q-update kernels
static int g_passive_harmonic = 0; // opt-in 3D solid-sphere interface trial
static int g_ypmc = 0;        // host: y PMC plane active (FDTD_SYM_Y=1, reverse-test hook FDTD_SYM_BUG_PMC unset)
static int g_tfy_delta = 0;   // host copy of c_tfy

// Geometry types from the shared header geometry.hpp.
using fdtd::Shape;
using fdtd::SphereShape;
using fdtd::CylinderShape;
using fdtd::Geometry;
// The shared geometry layer uses the literal 0 as the background material. Pin MAT_VACUUM == 0 at compile time
// so that reordering the enum fails the build instead of silently filling the domain with another material.
static_assert((int)MAT_VACUUM == 0, "the shared geometry layer assumes the background material is 0");

// Structure file (scene code 5): loaded by scene_main before anything else. g_struct_ids maps each structure material
// to a material id: vacuum 0, the (one) dispersive material MAT_DRUDE_A, the constant eps values 1 (MAT_CORE_DIELECTRIC,
// eps_core), 6 and 7 in the order they are first used. Off (scene codes 1..4): none of this is read.
static fdtd::structure::Structure g_struct;
static bool g_struct_on = false;
static std::vector<unsigned char> g_struct_ids;
static double g_struct_eps[8] = {};          // eps of the constant-eps ids 1, 6, 7 (0 = unused)
static int g_struct_drude = -1;              // index of an inline "drude" material, or -1
static bool structure_check_reach(double radius_nm);   // defined next to scene_main
// --design FILE (docs/inverse_design_m1.md): the design file, its eps map and its source list, read by design_prepare()
// before anything else runs. g_design_on: the flag was given; the other two: the optional parts are present.
static fdtd::design::Spec       g_design;
static bool                     g_design_on = false;
static fdtd::design::EpsMap     g_design_eps;
static bool                     g_design_eps_on = false;
static fdtd::design::SourceList g_design_src;
static bool                     g_design_src_on = false;

// SDF description of the four scenes. Shapes are painted in order: a later shape overwrites earlier ones.
static void build_geometry(Geometry& geom, SceneCase scene_case,
                           double core_radius, double outer_radius) {
    geom.background = MAT_VACUUM;
    geom.shapes.clear();
    if (scene_case == SCENE_DRUDE_PARTICLE) {
        geom.add_sphere(outer_radius, MAT_DRUDE_A);
    } else if (scene_case == SCENE_DRUDE_SHELL_CORE) {
#ifdef FDTD_GEOM_BUG_SHELL
        // FDTD_GEOM_BUG_SHELL: test hook for a reverse test (the spheres are swapped, so the shell covers the
        // core); never defined in production builds.
        geom.add_sphere(core_radius, MAT_CORE_DIELECTRIC);
        geom.add_sphere(outer_radius, MAT_DRUDE_A);
#else
        geom.add_sphere(outer_radius, MAT_DRUDE_A);
        geom.add_sphere(core_radius, MAT_CORE_DIELECTRIC);
#endif
    } else if (scene_case == SCENE_DIELECTRIC_PARTICLE) {
        geom.add_sphere(outer_radius, MAT_CORE_DIELECTRIC);
    }
    else if (scene_case == SCENE_STRUCTURE) {
        fdtd::structure::add_to_geometry(g_struct, g_struct_ids, geom);
    }
    // SCENE_VACUUM: no shapes, so material_at always returns the background
    std::printf("Geometry: %zu shapes (background mat=%u)\n",
                geom.shapes.size(), (unsigned)geom.background);
}

template <typename T>
static T* promote_managed_to_device(T* p, size_t n) {
    T* d = nullptr;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d), n * sizeof(T)));
    CUDA_CHECK(cudaMemcpy(d, p, n * sizeof(T), cudaMemcpyDefault));
    CUDA_CHECK(cudaFree(p));
    return d;
}

// ---------------------------------------------------------------------------
// Memory pattern for arrays the host fills or reads back:
//   allocate managed -> fill on the host -> promote_managed_to_device() -> time loop
//   -> demote_device_to_host() -> post-processing
// Nothing relies on Unified-Memory page migration: on Windows (WDDM) and WSL
// cudaDevAttrConcurrentManagedAccess is 0, so prefetch is impossible and managed arrays would stay in host
// memory and be read over PCIe on every step. The behaviour is the same on Linux, Windows and WSL; only the
// memory location differs, no computation changes.
// ---------------------------------------------------------------------------
template <typename T>
static T* demote_device_to_host(T* d, size_t n) {
    T* h = new T[n];
    CUDA_CHECK(cudaMemcpy(h, d, n * sizeof(T), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d));
    return h;
}

// ============================
// Full-field update kernels
// ============================

__global__ static void k_update_Hx_full(fdtd::real_t* __restrict__ Hx,
    fdtd::Shape3 s_Hx,
    const fdtd::real_t* __restrict__ Ez,
    fdtd::Shape3 s_Ez,
    const fdtd::real_t* __restrict__ Ey,
    fdtd::Shape3 s_Ey,
    fdtd::real_t* __restrict__ psi_Hxz_1,
    fdtd::Shape3 s_psi_Hxz_1,
    fdtd::real_t* __restrict__ psi_Hxz_2,
    fdtd::Shape3 s_psi_Hxz_2,
    fdtd::real_t* __restrict__ psi_Hxy_1,
    fdtd::Shape3 s_psi_Hxy_1,
    fdtd::real_t* __restrict__ psi_Hxy_2,
    fdtd::Shape3 s_psi_Hxy_2,
    const fdtd::real_t* __restrict__ bh_z_1,
    const fdtd::real_t* __restrict__ ch_z_1,
    const fdtd::real_t* __restrict__ bh_z_2,
    const fdtd::real_t* __restrict__ ch_z_2,
    const fdtd::real_t* __restrict__ bh_y_1,
    const fdtd::real_t* __restrict__ ch_y_1,
    const fdtd::real_t* __restrict__ bh_y_2,
    const fdtd::real_t* __restrict__ ch_y_2,
    const fdtd::real_t* __restrict__ den_hz,
    const fdtd::real_t* __restrict__ den_hy,
    fdtd::real_t dz,
    fdtd::real_t dy,
    fdtd::real_t DA,
    fdtd::real_t DB,
    int Nx,
    int Nz,
    int Ny,
    int nzPML_1,
    int nzPML_2,
    int nyPML_1,
    int nyPML_2,
    int i_start)   // MG1b: first local x plane (2 for the whole grid / slab 0, 1 for a later slab: Hx starts at the global i = 2)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int k = blockIdx.y * blockDim.y + threadIdx.y + 1;
    int i = blockIdx.z * blockDim.z + threadIdx.z + i_start;
    if (i <= Nx && k <= Nz && j <= Ny) {
        size_t id = s_Hx.index(i,k,j);
        OE_T v = OE_UPD(DA, Hx[id], DB, OE_CURL(
            OE_SUB(Ey[s_Ey.index(i,k+1,j)], Ey[s_Ey.index(i,k,j)]), den_hz[k],
            OE_SUB(Ez[s_Ez.index(i,k,j)], Ez[s_Ez.index(i,k,j+1)]), den_hy[j]
        ));
        if (k <= nzPML_1 - 1) {
            size_t pid = s_psi_Hxz_1.index(i,k,j);
            OE_T psi = OE_PSI(bh_z_1[k], psi_Hxz_1[pid], ch_z_1[k], OE_SUB(Ey[s_Ey.index(i,k+1,j)], Ey[s_Ey.index(i,k,j)]), dz);
            psi_Hxz_1[pid] = psi;
            v = OE_ADD(v, DB, psi);
        } else if (k >= Nz - nzPML_2 + 2) {
            int kk = Nz - k + 1;
            size_t pid = s_psi_Hxz_2.index(i,kk,j);
            OE_T psi = OE_PSI(bh_z_2[kk], psi_Hxz_2[pid], ch_z_2[kk], OE_SUB(Ey[s_Ey.index(i,k+1,j)], Ey[s_Ey.index(i,k,j)]), dz);
            psi_Hxz_2[pid] = psi;
            v = OE_ADD(v, DB, psi);
        }
        if (j <= nyPML_1 - 1) {
            size_t pid = s_psi_Hxy_1.index(i,k,j);
            OE_T psi = OE_PSI(bh_y_1[j], psi_Hxy_1[pid], ch_y_1[j], OE_SUB(Ez[s_Ez.index(i,k,j)], Ez[s_Ez.index(i,k,j+1)]), dy);
            psi_Hxy_1[pid] = psi;
            v = OE_ADD(v, DB, psi);
        } else if (j >= Ny - nyPML_2 + 2) {
            int jj = Ny - j + 1;
            size_t pid = s_psi_Hxy_2.index(i,k,jj);
            OE_T psi = OE_PSI(bh_y_2[jj], psi_Hxy_2[pid], ch_y_2[jj], OE_SUB(Ez[s_Ez.index(i,k,j)], Ez[s_Ez.index(i,k,j+1)]), dy);
            psi_Hxy_2[pid] = psi;
            v = OE_ADD(v, DB, psi);
        }
        Hx[id] = v;
    }
}

// MG1b, all kernels with an x-CPML (Hz, Hy, Ez*, Ey*): the kernels index with the slab's LOCAL i only, in exactly the
// single-domain form; the host passes everything that depends on the slab pre-shifted (Engine::step):
//   den_hx / den_ex          -> pointer + i0            (den_hx[i] is the global plane i + i0)
//   nxPML_1                  -> nxPML_1 - kb            (low-face test i <= nxPML_1 - 1 / i <= nxPML_1)
//   bh_x_1, ch_x_1 (be, ce)  -> pointer + kb            (low-face coefficients)
//   Nxs                      -> Nx_tot - kb             (high-face test i >= Nxs - nxPML_2 + 2 and mirror ii = Nxs - i + {1,2})
//   E kernels: Nx = Nx_tot - i0, one_l = 1 - i0         (the PEC end planes i == one_l || i == Nx + 1)
// with kb = i0 (or 0 under FDTD_OPEN_MG_BUG=local_i: the slab then applies the low-face CPML with the real
// coefficients at its local i, which changes the result). The low-face psi arrays are indexed by the local i as well:
// the split rule keeps the low CPML inside slab 0 (kb = i0 = 0), and under local_i kb = 0 too, so the local i is the
// psi index in every case where that branch runs. With one domain every pre-shifted value is the single-domain one and
// no per-thread offset arithmetic remains (the SASS of the fp32 production build is instruction-for-instruction the
// mg0b code, up to constant-bank operands).
__global__ static void k_update_Hz_full(fdtd::real_t* __restrict__ Hz,
    fdtd::Shape3 s_Hz,
    const fdtd::real_t* __restrict__ Ex,
    fdtd::Shape3 s_Ex,
    const fdtd::real_t* __restrict__ Ey,
    fdtd::Shape3 s_Ey,
    fdtd::real_t* __restrict__ psi_Hzx_1,
    fdtd::Shape3 s_psi_Hzx_1,
    fdtd::real_t* __restrict__ psi_Hzx_2,
    fdtd::Shape3 s_psi_Hzx_2,
    fdtd::real_t* __restrict__ psi_Hzy_1,
    fdtd::Shape3 s_psi_Hzy_1,
    fdtd::real_t* __restrict__ psi_Hzy_2,
    fdtd::Shape3 s_psi_Hzy_2,
    const fdtd::real_t* __restrict__ bh_x_1,
    const fdtd::real_t* __restrict__ ch_x_1,
    const fdtd::real_t* __restrict__ bh_x_2,
    const fdtd::real_t* __restrict__ ch_x_2,
    const fdtd::real_t* __restrict__ bh_y_1,
    const fdtd::real_t* __restrict__ ch_y_1,
    const fdtd::real_t* __restrict__ bh_y_2,
    const fdtd::real_t* __restrict__ ch_y_2,
    const fdtd::real_t* __restrict__ den_hx,
    const fdtd::real_t* __restrict__ den_hy,
    fdtd::real_t dx,
    fdtd::real_t dy,
    fdtd::real_t DA,
    fdtd::real_t DB,
    int Nx,
    int Nz,
    int Ny,
    int nxPML_1,
    int nxPML_2,
    int nyPML_1,
    int nyPML_2,
    int Nxs)   // MG1b: the global Nx shifted into this slab's local i for the high x-CPML tests (Nx_tot - i0; Nx_tot under FDTD_OPEN_MG_BUG=local_i)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int k = blockIdx.y * blockDim.y + threadIdx.y + 2;
    int i = blockIdx.z * blockDim.z + threadIdx.z + 1;
    if (i <= Nx && k <= Nz && j <= Ny) {
        size_t id = s_Hz.index(i,k,j);
        OE_T v = OE_UPD(DA, Hz[id], DB, OE_CURL(
            OE_SUB(Ey[s_Ey.index(i,k,j)], Ey[s_Ey.index(i+1,k,j)]), den_hx[i],
            OE_SUB(Ex[s_Ex.index(i,k,j+1)], Ex[s_Ex.index(i,k,j)]), den_hy[j]
        ));
        if (i <= nxPML_1 - 1) {
            size_t pid = s_psi_Hzx_1.index(i,k,j);
            OE_T psi = OE_PSI(bh_x_1[i], psi_Hzx_1[pid], ch_x_1[i], OE_SUB(Ey[s_Ey.index(i,k,j)], Ey[s_Ey.index(i+1,k,j)]), dx);
            psi_Hzx_1[pid] = psi;
            v = OE_ADD(v, DB, psi);
        } else if (i >= Nxs - nxPML_2 + 2) {
            int ii = Nxs - i + 1;
            size_t pid = s_psi_Hzx_2.index(ii,k,j);
            OE_T psi = OE_PSI(bh_x_2[ii], psi_Hzx_2[pid], ch_x_2[ii], OE_SUB(Ey[s_Ey.index(i,k,j)], Ey[s_Ey.index(i+1,k,j)]), dx);
            psi_Hzx_2[pid] = psi;
            v = OE_ADD(v, DB, psi);
        }
        if (j <= nyPML_1 - 1) {
            size_t pid = s_psi_Hzy_1.index(i,k,j);
            OE_T psi = OE_PSI(bh_y_1[j], psi_Hzy_1[pid], ch_y_1[j], OE_SUB(Ex[s_Ex.index(i,k,j+1)], Ex[s_Ex.index(i,k,j)]), dy);
            psi_Hzy_1[pid] = psi;
            v = OE_ADD(v, DB, psi);
        } else if (j >= Ny - nyPML_2 + 2) {
            int jj = Ny - j + 1;
            size_t pid = s_psi_Hzy_2.index(i,k,jj);
            OE_T psi = OE_PSI(bh_y_2[jj], psi_Hzy_2[pid], ch_y_2[jj], OE_SUB(Ex[s_Ex.index(i,k,j+1)], Ex[s_Ex.index(i,k,j)]), dy);
            psi_Hzy_2[pid] = psi;
            v = OE_ADD(v, DB, psi);
        }
        Hz[id] = v;
    }
}

// x PMC plane at i = 1: tangential H (Hy, Hz at index i sit at x = i + 1/2) is odd, so the ghost layer i = 0
// holds the negated image of i = 1.
__global__ static void k_xpmc_mirror_H(fdtd::real_t* __restrict__ Hx, fdtd::Shape3 s_Hx,
                                       fdtd::real_t* __restrict__ Hz, fdtd::Shape3 s_Hz, int Nx, int Nz)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int i = blockIdx.y * blockDim.y + threadIdx.y + 1;
    if (i <= Nx && k <= Nz) {
        Hx[s_Hx.index(i,k,0)] = -Hx[s_Hx.index(i,k,1)];
        Hz[s_Hz.index(i,k,0)] = -Hz[s_Hz.index(i,k,1)];
    }
}

template <bool XPMC>   // normal H (Hx) is even across a PMC plane, so with the x PMC plane i = 1 is updated too
__global__ static void k_update_Hy_full(fdtd::real_t* __restrict__ Hy,
    fdtd::Shape3 s_Hy,
    const fdtd::real_t* __restrict__ Ex,
    fdtd::Shape3 s_Ex,
    const fdtd::real_t* __restrict__ Ez,
    fdtd::Shape3 s_Ez,
    fdtd::real_t* __restrict__ psi_Hyx_1,
    fdtd::Shape3 s_psi_Hyx_1,
    fdtd::real_t* __restrict__ psi_Hyx_2,
    fdtd::Shape3 s_psi_Hyx_2,
    fdtd::real_t* __restrict__ psi_Hyz_1,
    fdtd::Shape3 s_psi_Hyz_1,
    fdtd::real_t* __restrict__ psi_Hyz_2,
    fdtd::Shape3 s_psi_Hyz_2,
    const fdtd::real_t* __restrict__ bh_x_1,
    const fdtd::real_t* __restrict__ ch_x_1,
    const fdtd::real_t* __restrict__ bh_x_2,
    const fdtd::real_t* __restrict__ ch_x_2,
    const fdtd::real_t* __restrict__ bh_z_1,
    const fdtd::real_t* __restrict__ ch_z_1,
    const fdtd::real_t* __restrict__ bh_z_2,
    const fdtd::real_t* __restrict__ ch_z_2,
    const fdtd::real_t* __restrict__ den_hx,
    const fdtd::real_t* __restrict__ den_hz,
    fdtd::real_t dx,
    fdtd::real_t dz,
    fdtd::real_t DA,
    fdtd::real_t DB,
    int Nx,
    int Nz,
    int Ny,
    int nxPML_1,
    int nxPML_2,
    int nzPML_1,
    int nzPML_2,
    int Nxs)   // MG1b: the global Nx shifted into this slab's local i for the high x-CPML tests (Nx_tot - i0; Nx_tot under FDTD_OPEN_MG_BUG=local_i)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x + (XPMC ? 1 : 2);
    int k = blockIdx.y * blockDim.y + threadIdx.y + 1;
    int i = blockIdx.z * blockDim.z + threadIdx.z + 1;
    if (i <= Nx && k <= Nz && j <= Ny) {
        size_t id = s_Hy.index(i,k,j);
        OE_T v = OE_UPD(DA, Hy[id], DB, OE_CURL(
            OE_SUB(Ez[s_Ez.index(i+1,k,j)], Ez[s_Ez.index(i,k,j)]), den_hx[i],
            OE_SUB(Ex[s_Ex.index(i,k,j)], Ex[s_Ex.index(i,k+1,j)]), den_hz[k]
        ));
        if (i <= nxPML_1 - 1) {
            size_t pid = s_psi_Hyx_1.index(i,k,j);
            OE_T psi = OE_PSI(bh_x_1[i], psi_Hyx_1[pid], ch_x_1[i], OE_SUB(Ez[s_Ez.index(i+1,k,j)], Ez[s_Ez.index(i,k,j)]), dx);
            psi_Hyx_1[pid] = psi;
            v = OE_ADD(v, DB, psi);
        } else if (i >= Nxs - nxPML_2 + 2) {
            int ii = Nxs - i + 1;
            size_t pid = s_psi_Hyx_2.index(ii,k,j);
            OE_T psi = OE_PSI(bh_x_2[ii], psi_Hyx_2[pid], ch_x_2[ii], OE_SUB(Ez[s_Ez.index(i+1,k,j)], Ez[s_Ez.index(i,k,j)]), dx);
            psi_Hyx_2[pid] = psi;
            v = OE_ADD(v, DB, psi);
        }
        if (k <= nzPML_1 - 1) {
            size_t pid = s_psi_Hyz_1.index(i,k,j);
            OE_T psi = OE_PSI(bh_z_1[k], psi_Hyz_1[pid], ch_z_1[k], OE_SUB(Ex[s_Ex.index(i,k,j)], Ex[s_Ex.index(i,k+1,j)]), dz);
            psi_Hyz_1[pid] = psi;
            v = OE_ADD(v, DB, psi);
        } else if (k >= Nz - nzPML_2 + 2) {
            int kk = Nz - k + 1;
            size_t pid = s_psi_Hyz_2.index(i,kk,j);
            OE_T psi = OE_PSI(bh_z_2[kk], psi_Hyz_2[pid], ch_z_2[kk], OE_SUB(Ex[s_Ex.index(i,k,j)], Ex[s_Ex.index(i,k+1,j)]), dz);
            psi_Hyz_2[pid] = psi;
            v = OE_ADD(v, DB, psi);
        }
        Hy[id] = v;
    }
}


// ===========================================================================
// Kernels index every array through its Shape3 (built once on the host), never through hand-written strides.
// Ey and matid have the same shape, so one linear index `id` serves both.
// ===========================================================================
template <bool XPMC>   // XPMC: PMC plane at i = 1 (low x); tangential E there is updated, not zeroed
__global__ static void k_update_Ex_nondispersive(fdtd::real_t* __restrict__ Ex,
    fdtd::Shape3 s_Ex,
    const fdtd::real_t* __restrict__ Hz,
    fdtd::Shape3 s_Hz,
    const fdtd::real_t* __restrict__ Hy,
    fdtd::Shape3 s_Hy,
    fdtd::real_t* __restrict__ psi_Exz_1,
    fdtd::Shape3 s_psi_Exz_1,
    fdtd::real_t* __restrict__ psi_Exz_2,
    fdtd::Shape3 s_psi_Exz_2,
    fdtd::real_t* __restrict__ psi_Exy_1,
    fdtd::Shape3 s_psi_Exy_1,
    fdtd::real_t* __restrict__ psi_Exy_2,
    fdtd::Shape3 s_psi_Exy_2,
    const unsigned char* __restrict__ matid,
    fdtd::Shape3 s_matid,
    const fdtd::real_t* __restrict__ be_z_1,
    const fdtd::real_t* __restrict__ ce_z_1,
    const fdtd::real_t* __restrict__ be_z_2,
    const fdtd::real_t* __restrict__ ce_z_2,
    const fdtd::real_t* __restrict__ be_y_1,
    const fdtd::real_t* __restrict__ ce_y_1,
    const fdtd::real_t* __restrict__ be_y_2,
    const fdtd::real_t* __restrict__ ce_y_2,
    const fdtd::real_t* __restrict__ den_ez,
    const fdtd::real_t* __restrict__ den_ey,
    fdtd::real_t dz,
    fdtd::real_t dy,
    int Nx,
    int Nz,
    int Ny,
    int nzPML_1,
    int nzPML_2,
    int nyPML_1,
    int nyPML_2)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int k = blockIdx.y * blockDim.y + threadIdx.y + 1;
    int i = blockIdx.z * blockDim.z + threadIdx.z + 1;
    if (i <= Nx && k <= Nz + 1 && j <= Ny + 1) {
        size_t id = s_Ex.index(i,k,j);
        if (k == 1 || k == Nz + 1 || (!XPMC && j == 1) || j == Ny + 1) {
            Ex[id] = 0.0;
            return;
        }
        unsigned char mid = matid[id];
        if (c_mat_is_drude[mid]) return;
        OE_T ca = OE_CA(mid);
        OE_T cb = OE_CB(mid);
        OE_T v = OE_UPD(ca, Ex[id], cb, OE_CURL(
            OE_SUB(Hy[s_Hy.index(i,k-1,j)], Hy[s_Hy.index(i,k,j)]), den_ez[k],
            OE_SUB(Hz[s_Hz.index(i,k,j)], Hz[s_Hz.index(i,k,j-1)]), den_ey[j]
        ));
        if (k <= nzPML_1) {
            size_t pid = s_psi_Exz_1.index(i,k,j);
            OE_T psi = OE_PSI(be_z_1[k], psi_Exz_1[pid], ce_z_1[k], OE_SUB(Hy[s_Hy.index(i,k-1,j)], Hy[s_Hy.index(i,k,j)]), dz);
            psi_Exz_1[pid] = psi;
            v = OE_ADD(v, cb, psi);
        } else if (k >= Nz - nzPML_2 + 2) {
            int kk = Nz - k + 2;
            size_t pid = s_psi_Exz_2.index(i,kk,j);
            OE_T psi = OE_PSI(be_z_2[kk], psi_Exz_2[pid], ce_z_2[kk], OE_SUB(Hy[s_Hy.index(i,k-1,j)], Hy[s_Hy.index(i,k,j)]), dz);
            psi_Exz_2[pid] = psi;
            v = OE_ADD(v, cb, psi);
        }
        if (j <= nyPML_1) {
            size_t pid = s_psi_Exy_1.index(i,k,j);
            OE_T psi = OE_PSI(be_y_1[j], psi_Exy_1[pid], ce_y_1[j], OE_SUB(Hz[s_Hz.index(i,k,j)], Hz[s_Hz.index(i,k,j-1)]), dy);
            psi_Exy_1[pid] = psi;
            v = OE_ADD(v, cb, psi);
        } else if (j >= Ny - nyPML_2 + 2) {
            int jj = Ny - j + 2;
            size_t pid = s_psi_Exy_2.index(i,k,jj);
            OE_T psi = OE_PSI(be_y_2[jj], psi_Exy_2[pid], ce_y_2[jj], OE_SUB(Hz[s_Hz.index(i,k,j)], Hz[s_Hz.index(i,k,j-1)]), dy);
            psi_Exy_2[pid] = psi;
            v = OE_ADD(v, cb, psi);
        }
        Ex[id] = v;
    }
}

template <bool XPMC>   // XPMC: PMC plane at i = 1 (low x); tangential E there is updated, not zeroed
__global__ static void k_update_Ex_drude(fdtd::real_t* __restrict__ Ex,
    const fdtd::real_t* __restrict__ Qre,
    const fdtd::real_t* __restrict__ Qim,
    const fdtd::real_t* __restrict__ Hz,
    fdtd::Shape3 s_Hz,
    const fdtd::real_t* __restrict__ Hy,
    fdtd::Shape3 s_Hy,
    fdtd::real_t* __restrict__ psi_Exz_1,
    fdtd::Shape3 s_psi_Exz_1,
    fdtd::real_t* __restrict__ psi_Exz_2,
    fdtd::Shape3 s_psi_Exz_2,
    fdtd::real_t* __restrict__ psi_Exy_1,
    fdtd::Shape3 s_psi_Exy_1,
    fdtd::real_t* __restrict__ psi_Exy_2,
    fdtd::Shape3 s_psi_Exy_2,
    const unsigned char* __restrict__ matid,
    const unsigned int* __restrict__ activeList,
    const fdtd::real_t* __restrict__ be_z_1,
    const fdtd::real_t* __restrict__ ce_z_1,
    const fdtd::real_t* __restrict__ be_z_2,
    const fdtd::real_t* __restrict__ ce_z_2,
    const fdtd::real_t* __restrict__ be_y_1,
    const fdtd::real_t* __restrict__ ce_y_1,
    const fdtd::real_t* __restrict__ be_y_2,
    const fdtd::real_t* __restrict__ ce_y_2,
    const fdtd::real_t* __restrict__ den_ez,
    const fdtd::real_t* __restrict__ den_ey,
    fdtd::real_t dz,
    fdtd::real_t dy,
    int Nx,
    int Nz,
    int Ny,
    int nzPML_1,
    int nzPML_2,
    int nyPML_1,
    int nyPML_2,
    int nActive)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < nActive) {
        unsigned int uid = activeList[tid];
        size_t id = (size_t)uid;
        int i, k, j;
        decode_ex_id(uid, Nz, Ny, i, k, j);
        if (k == 1 || k == Nz + 1 || (!XPMC && j == 1) || j == Ny + 1) {
            Ex[id] = 0.0;
            return;
        }
        unsigned char mid = matid[id];
        if (!c_mat_is_drude[mid]) return;
        double dE = c_cq_cbvac * (
            (Hy[s_Hy.index(i,k-1,j)] - Hy[s_Hy.index(i,k,j)]) * den_ez[k] +
            (Hz[s_Hz.index(i,k,j)] - Hz[s_Hz.index(i,k,j-1)]) * den_ey[j]
        );
        if (k <= nzPML_1) {
            size_t pid = s_psi_Exz_1.index(i,k,j);
            double psi = be_z_1[k] * psi_Exz_1[pid] + ce_z_1[k] * (Hy[s_Hy.index(i,k-1,j)] - Hy[s_Hy.index(i,k,j)]) / dz;
            psi_Exz_1[pid] = psi;
            dE += c_cq_cbvac * psi;
        } else if (k >= Nz - nzPML_2 + 2) {
            int kk = Nz - k + 2;
            size_t pid = s_psi_Exz_2.index(i,kk,j);
            double psi = be_z_2[kk] * psi_Exz_2[pid] + ce_z_2[kk] * (Hy[s_Hy.index(i,k-1,j)] - Hy[s_Hy.index(i,k,j)]) / dz;
            psi_Exz_2[pid] = psi;
            dE += c_cq_cbvac * psi;
        }
        if (j <= nyPML_1) {
            size_t pid = s_psi_Exy_1.index(i,k,j);
            double psi = be_y_1[j] * psi_Exy_1[pid] + ce_y_1[j] * (Hz[s_Hz.index(i,k,j)] - Hz[s_Hz.index(i,k,j-1)]) / dy;
            psi_Exy_1[pid] = psi;
            dE += c_cq_cbvac * psi;
        } else if (j >= Ny - nyPML_2 + 2) {
            int jj = Ny - j + 2;
            size_t pid = s_psi_Exy_2.index(i,k,jj);
            double psi = be_y_2[jj] * psi_Exy_2[pid] + ce_y_2[jj] * (Hz[s_Hz.index(i,k,j)] - Hz[s_Hz.index(i,k,j-1)]) / dy;
            psi_Exy_2[pid] = psi;
            dE += c_cq_cbvac * psi;
        }
        // Centered-Q ADE solve for E^{n+1}; Q is advanced afterwards in k_update_Ex_cq_memory
        const double e_old = Ex[id];
        double sumQ = 0.0, sumQstar = 0.0;
#pragma unroll
        for (int m = 0; m < FDTD_CQ_MAXP; ++m) {
            if (m >= c_cq_np) break;
            const size_t qid = (size_t)m * (size_t)nActive + (size_t)tid;
            const double qr = Qre[qid];
            sumQ     += qr;
            sumQstar += c_cq_alpha_re[m] * qr + c_cq_beta_re[m] * e_old;
            // All-real poles: Qim is identically 0, so it is neither loaded nor used
            if (!c_cq_real_only) sumQstar -= c_cq_alpha_im[m] * Qim[qid];
        }
        Ex[id] = (c_cq_eps_inf * e_old + 2.0 * sumQ + dE - 2.0 * sumQstar) * c_cq_inv_denE;
    }
}

template <bool XPMC>   // XPMC: PMC plane at i = 1 (low x); tangential E there is updated, not zeroed
__global__ static void k_update_Ez_nondispersive(fdtd::real_t* __restrict__ Ez,
    fdtd::Shape3 s_Ez,
    const fdtd::real_t* __restrict__ Hx,
    fdtd::Shape3 s_Hx,
    const fdtd::real_t* __restrict__ Hy,
    fdtd::Shape3 s_Hy,
    fdtd::real_t* __restrict__ psi_Ezx_1,
    fdtd::Shape3 s_psi_Ezx_1,
    fdtd::real_t* __restrict__ psi_Ezx_2,
    fdtd::Shape3 s_psi_Ezx_2,
    fdtd::real_t* __restrict__ psi_Ezy_1,
    fdtd::Shape3 s_psi_Ezy_1,
    fdtd::real_t* __restrict__ psi_Ezy_2,
    fdtd::Shape3 s_psi_Ezy_2,
    const unsigned char* __restrict__ matid,
    fdtd::Shape3 s_matid,
    const fdtd::real_t* __restrict__ be_x_1,
    const fdtd::real_t* __restrict__ ce_x_1,
    const fdtd::real_t* __restrict__ be_x_2,
    const fdtd::real_t* __restrict__ ce_x_2,
    const fdtd::real_t* __restrict__ be_y_1,
    const fdtd::real_t* __restrict__ ce_y_1,
    const fdtd::real_t* __restrict__ be_y_2,
    const fdtd::real_t* __restrict__ ce_y_2,
    const fdtd::real_t* __restrict__ den_ex,
    const fdtd::real_t* __restrict__ den_ey,
    fdtd::real_t dx,
    fdtd::real_t dy,
    int Nx,
    int Nz,
    int Ny,
    int nxPML_1,
    int nxPML_2,
    int nyPML_1,
    int nyPML_2,
    int iE, int one_l, int Nxs)   // MG1b: iE = last local x plane of this slab's update; one_l = the global plane 1 and Nx = Nx_tot - i0 (i == Nx + 1 is the global
                                  //       plane Nx_tot + 1) in the local i; Nxs = Nx_tot - kb for the high x-CPML tests (see the note before k_update_Hz_full)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int k = blockIdx.y * blockDim.y + threadIdx.y + 1;
    int i = blockIdx.z * blockDim.z + threadIdx.z + 1;
    if (i <= iE && k <= Nz && j <= Ny + 1) {
        size_t id = s_Ez.index(i,k,j);
        if (i == one_l || i == Nx + 1 || (!XPMC && j == 1) || j == Ny + 1) {
            Ez[id] = 0.0;
            return;
        }
        unsigned char mid = matid[id];
        if (c_mat_is_drude[mid]) return;
        OE_T ca = OE_CA(mid);
        OE_T cb = OE_CB(mid);
        OE_T v = OE_UPD(ca, Ez[id], cb, OE_CURL(
            OE_SUB(Hy[s_Hy.index(i,k,j)], Hy[s_Hy.index(i-1,k,j)]), den_ex[i],
            OE_SUB(Hx[s_Hx.index(i,k,j-1)], Hx[s_Hx.index(i,k,j)]), den_ey[j]
        ));
        if (i <= nxPML_1) {
            size_t pid = s_psi_Ezx_1.index(i,k,j);
            OE_T psi = OE_PSI(be_x_1[i], psi_Ezx_1[pid], ce_x_1[i], OE_SUB(Hy[s_Hy.index(i,k,j)], Hy[s_Hy.index(i-1,k,j)]), dx);
            psi_Ezx_1[pid] = psi;
            v = OE_ADD(v, cb, psi);
        } else if (i >= Nxs - nxPML_2 + 2) {
            int ii = Nxs - i + 2;
            size_t pid = s_psi_Ezx_2.index(ii,k,j);
            OE_T psi = OE_PSI(be_x_2[ii], psi_Ezx_2[pid], ce_x_2[ii], OE_SUB(Hy[s_Hy.index(i,k,j)], Hy[s_Hy.index(i-1,k,j)]), dx);
            psi_Ezx_2[pid] = psi;
            v = OE_ADD(v, cb, psi);
        }
        if (j <= nyPML_1) {
            size_t pid = s_psi_Ezy_1.index(i,k,j);
            OE_T psi = OE_PSI(be_y_1[j], psi_Ezy_1[pid], ce_y_1[j], OE_SUB(Hx[s_Hx.index(i,k,j-1)], Hx[s_Hx.index(i,k,j)]), dy);
            psi_Ezy_1[pid] = psi;
            v = OE_ADD(v, cb, psi);
        } else if (j >= Ny - nyPML_2 + 2) {
            int jj = Ny - j + 2;
            size_t pid = s_psi_Ezy_2.index(i,k,jj);
            OE_T psi = OE_PSI(be_y_2[jj], psi_Ezy_2[pid], ce_y_2[jj], OE_SUB(Hx[s_Hx.index(i,k,j-1)], Hx[s_Hx.index(i,k,j)]), dy);
            psi_Ezy_2[pid] = psi;
            v = OE_ADD(v, cb, psi);
        }
        Ez[id] = v;
    }
}

template <bool XPMC>   // XPMC: PMC plane at i = 1 (low x); tangential E there is updated, not zeroed
__global__ static void k_update_Ez_drude(fdtd::real_t* __restrict__ Ez,
    const fdtd::real_t* __restrict__ Qre,
    const fdtd::real_t* __restrict__ Qim,
    const fdtd::real_t* __restrict__ Hx,
    fdtd::Shape3 s_Hx,
    const fdtd::real_t* __restrict__ Hy,
    fdtd::Shape3 s_Hy,
    fdtd::real_t* __restrict__ psi_Ezx_1,
    fdtd::Shape3 s_psi_Ezx_1,
    fdtd::real_t* __restrict__ psi_Ezx_2,
    fdtd::Shape3 s_psi_Ezx_2,
    fdtd::real_t* __restrict__ psi_Ezy_1,
    fdtd::Shape3 s_psi_Ezy_1,
    fdtd::real_t* __restrict__ psi_Ezy_2,
    fdtd::Shape3 s_psi_Ezy_2,
    const unsigned char* __restrict__ matid,
    const unsigned int* __restrict__ activeList,
    const fdtd::real_t* __restrict__ be_x_1,
    const fdtd::real_t* __restrict__ ce_x_1,
    const fdtd::real_t* __restrict__ be_x_2,
    const fdtd::real_t* __restrict__ ce_x_2,
    const fdtd::real_t* __restrict__ be_y_1,
    const fdtd::real_t* __restrict__ ce_y_1,
    const fdtd::real_t* __restrict__ be_y_2,
    const fdtd::real_t* __restrict__ ce_y_2,
    const fdtd::real_t* __restrict__ den_ex,
    const fdtd::real_t* __restrict__ den_ey,
    fdtd::real_t dx,
    fdtd::real_t dy,
    int Nx,
    int Nz,
    int Ny,
    int nxPML_1,
    int nxPML_2,
    int nyPML_1,
    int nyPML_2,
    int nActive,
    int one_l, int Nxs)   // MG1b: one_l = the global plane 1 and Nx = Nx_tot - i0 (i == Nx + 1 is the global plane Nx_tot + 1) in the local i;
                          //       Nxs = Nx_tot - kb for the high x-CPML tests (see the note before k_update_Hz_full)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < nActive) {
        unsigned int uid = activeList[tid];
        size_t id = (size_t)uid;
        int i, k, j;
        decode_ez_id(uid, Nz, Ny, i, k, j);
        if (i == one_l || i == Nx + 1 || (!XPMC && j == 1) || j == Ny + 1) {
            Ez[id] = 0.0;
            return;
        }
        unsigned char mid = matid[id];
        if (!c_mat_is_drude[mid]) return;
        double dE = c_cq_cbvac * (
            (Hy[s_Hy.index(i,k,j)] - Hy[s_Hy.index(i-1,k,j)]) * den_ex[i] +
            (Hx[s_Hx.index(i,k,j-1)] - Hx[s_Hx.index(i,k,j)]) * den_ey[j]
        );
        if (i <= nxPML_1) {
            size_t pid = s_psi_Ezx_1.index(i,k,j);
            double psi = be_x_1[i] * psi_Ezx_1[pid] + ce_x_1[i] * (Hy[s_Hy.index(i,k,j)] - Hy[s_Hy.index(i-1,k,j)]) / dx;
            psi_Ezx_1[pid] = psi;
            dE += c_cq_cbvac * psi;
        } else if (i >= Nxs - nxPML_2 + 2) {
            int ii = Nxs - i + 2;
            size_t pid = s_psi_Ezx_2.index(ii,k,j);
            double psi = be_x_2[ii] * psi_Ezx_2[pid] + ce_x_2[ii] * (Hy[s_Hy.index(i,k,j)] - Hy[s_Hy.index(i-1,k,j)]) / dx;
            psi_Ezx_2[pid] = psi;
            dE += c_cq_cbvac * psi;
        }
        if (j <= nyPML_1) {
            size_t pid = s_psi_Ezy_1.index(i,k,j);
            double psi = be_y_1[j] * psi_Ezy_1[pid] + ce_y_1[j] * (Hx[s_Hx.index(i,k,j-1)] - Hx[s_Hx.index(i,k,j)]) / dy;
            psi_Ezy_1[pid] = psi;
            dE += c_cq_cbvac * psi;
        } else if (j >= Ny - nyPML_2 + 2) {
            int jj = Ny - j + 2;
            size_t pid = s_psi_Ezy_2.index(i,k,jj);
            double psi = be_y_2[jj] * psi_Ezy_2[pid] + ce_y_2[jj] * (Hx[s_Hx.index(i,k,j-1)] - Hx[s_Hx.index(i,k,j)]) / dy;
            psi_Ezy_2[pid] = psi;
            dE += c_cq_cbvac * psi;
        }
        // Centered-Q ADE solve for E^{n+1}; Q is advanced afterwards in k_update_Ez_cq_memory
        const double e_old = Ez[id];
        double sumQ = 0.0, sumQstar = 0.0;
#pragma unroll
        for (int m = 0; m < FDTD_CQ_MAXP; ++m) {
            if (m >= c_cq_np) break;
            const size_t qid = (size_t)m * (size_t)nActive + (size_t)tid;
            const double qr = Qre[qid];
            sumQ     += qr;
            sumQstar += c_cq_alpha_re[m] * qr + c_cq_beta_re[m] * e_old;
            // All-real poles: Qim is identically 0, so it is neither loaded nor used
            if (!c_cq_real_only) sumQstar -= c_cq_alpha_im[m] * Qim[qid];
        }
        Ez[id] = (c_cq_eps_inf * e_old + 2.0 * sumQ + dE - 2.0 * sumQstar) * c_cq_inv_denE;
    }
}

__global__ static void k_update_Ey_nondispersive(fdtd::real_t* __restrict__ Ey,
    fdtd::Shape3 s_Ey,
    const fdtd::real_t* __restrict__ Hx,
    fdtd::Shape3 s_Hx,
    const fdtd::real_t* __restrict__ Hz,
    fdtd::Shape3 s_Hz,
    fdtd::real_t* __restrict__ psi_Eyx_1,
    fdtd::Shape3 s_psi_Eyx_1,
    fdtd::real_t* __restrict__ psi_Eyx_2,
    fdtd::Shape3 s_psi_Eyx_2,
    fdtd::real_t* __restrict__ psi_Eyz_1,
    fdtd::Shape3 s_psi_Eyz_1,
    fdtd::real_t* __restrict__ psi_Eyz_2,
    fdtd::Shape3 s_psi_Eyz_2,
    const unsigned char* __restrict__ matid,
    fdtd::Shape3 s_matid,
    const fdtd::real_t* __restrict__ be_x_1,
    const fdtd::real_t* __restrict__ ce_x_1,
    const fdtd::real_t* __restrict__ be_x_2,
    const fdtd::real_t* __restrict__ ce_x_2,
    const fdtd::real_t* __restrict__ be_z_1,
    const fdtd::real_t* __restrict__ ce_z_1,
    const fdtd::real_t* __restrict__ be_z_2,
    const fdtd::real_t* __restrict__ ce_z_2,
    const fdtd::real_t* __restrict__ den_ex,
    const fdtd::real_t* __restrict__ den_ez,
    fdtd::real_t dx,
    fdtd::real_t dz,
    int Nx,
    int Nz,
    int Ny,
    int nxPML_1,
    int nxPML_2,
    int nzPML_1,
    int nzPML_2,
    int iE, int one_l, int Nxs)   // MG1b: iE = last local x plane of this slab's update; one_l = the global plane 1 and Nx = Nx_tot - i0 (i == Nx + 1 is the global
                                  //       plane Nx_tot + 1) in the local i; Nxs = Nx_tot - kb for the high x-CPML tests (see the note before k_update_Hz_full)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int k = blockIdx.y * blockDim.y + threadIdx.y + 1;
    int i = blockIdx.z * blockDim.z + threadIdx.z + 1;
    if (i <= iE && k <= Nz + 1 && j <= Ny) {
        size_t id = s_Ey.index(i,k,j);
        if (i == one_l || i == Nx + 1 || k == 1 || k == Nz + 1) {
            Ey[id] = 0.0;
            return;
        }
        unsigned char mid = matid[id];
        if (c_mat_is_drude[mid]) return;
        OE_T ca = OE_CA(mid);
        OE_T cb = OE_CB(mid);
        OE_T v = OE_UPD(ca, Ey[id], cb, OE_CURL(
            OE_SUB(Hz[s_Hz.index(i-1,k,j)], Hz[s_Hz.index(i,k,j)]), den_ex[i],
            OE_SUB(Hx[s_Hx.index(i,k,j)], Hx[s_Hx.index(i,k-1,j)]), den_ez[k]
        ));
        if (i <= nxPML_1) {
            size_t pid = s_psi_Eyx_1.index(i,k,j);
            OE_T psi = OE_PSI(be_x_1[i], psi_Eyx_1[pid], ce_x_1[i], OE_SUB(Hz[s_Hz.index(i-1,k,j)], Hz[s_Hz.index(i,k,j)]), dx);
            psi_Eyx_1[pid] = psi;
            v = OE_ADD(v, cb, psi);
        } else if (i >= Nxs - nxPML_2 + 2) {
            int ii = Nxs - i + 2;
            size_t pid = s_psi_Eyx_2.index(ii,k,j);
            OE_T psi = OE_PSI(be_x_2[ii], psi_Eyx_2[pid], ce_x_2[ii], OE_SUB(Hz[s_Hz.index(i-1,k,j)], Hz[s_Hz.index(i,k,j)]), dx);
            psi_Eyx_2[pid] = psi;
            v = OE_ADD(v, cb, psi);
        }
        if (k <= nzPML_1) {
            size_t pid = s_psi_Eyz_1.index(i,k,j);
            OE_T psi = OE_PSI(be_z_1[k], psi_Eyz_1[pid], ce_z_1[k], OE_SUB(Hx[s_Hx.index(i,k,j)], Hx[s_Hx.index(i,k-1,j)]), dz);
            psi_Eyz_1[pid] = psi;
            v = OE_ADD(v, cb, psi);
        } else if (k >= Nz - nzPML_2 + 2) {
            int kk = Nz - k + 2;
            size_t pid = s_psi_Eyz_2.index(i,kk,j);
            OE_T psi = OE_PSI(be_z_2[kk], psi_Eyz_2[pid], ce_z_2[kk], OE_SUB(Hx[s_Hx.index(i,k,j)], Hx[s_Hx.index(i,k-1,j)]), dz);
            psi_Eyz_2[pid] = psi;
            v = OE_ADD(v, cb, psi);
        }
        Ey[id] = v;
    }
}

#include "open_fused.cuh"




static std::vector<int> g_dump_at;   // FDTD_OPEN_DUMP_AT=n1,n2,...: field dumps after these steps (debug)
static bool dump_step(int n) { for (int d : g_dump_at) if (d == n) return true; return false; }
static int next_dump(int n) { int b = 1 << 30; for (int d : g_dump_at) if (d >= n && d < b) b = d; return b; }

__global__ static void k_update_Ey_drude(fdtd::real_t* __restrict__ Ey,
    const fdtd::real_t* __restrict__ Qre,
    const fdtd::real_t* __restrict__ Qim,
    const fdtd::real_t* __restrict__ Hx,
    fdtd::Shape3 s_Hx,
    const fdtd::real_t* __restrict__ Hz,
    fdtd::Shape3 s_Hz,
    fdtd::real_t* __restrict__ psi_Eyx_1,
    fdtd::Shape3 s_psi_Eyx_1,
    fdtd::real_t* __restrict__ psi_Eyx_2,
    fdtd::Shape3 s_psi_Eyx_2,
    fdtd::real_t* __restrict__ psi_Eyz_1,
    fdtd::Shape3 s_psi_Eyz_1,
    fdtd::real_t* __restrict__ psi_Eyz_2,
    fdtd::Shape3 s_psi_Eyz_2,
    const unsigned char* __restrict__ matid,
    const unsigned int* __restrict__ activeList,
    const fdtd::real_t* __restrict__ be_x_1,
    const fdtd::real_t* __restrict__ ce_x_1,
    const fdtd::real_t* __restrict__ be_x_2,
    const fdtd::real_t* __restrict__ ce_x_2,
    const fdtd::real_t* __restrict__ be_z_1,
    const fdtd::real_t* __restrict__ ce_z_1,
    const fdtd::real_t* __restrict__ be_z_2,
    const fdtd::real_t* __restrict__ ce_z_2,
    const fdtd::real_t* __restrict__ den_ex,
    const fdtd::real_t* __restrict__ den_ez,
    fdtd::real_t dx,
    fdtd::real_t dz,
    int Nx,
    int Nz,
    int Ny,
    int nxPML_1,
    int nxPML_2,
    int nzPML_1,
    int nzPML_2,
    int nActive,
    int one_l, int Nxs)   // MG1b: one_l = the global plane 1 and Nx = Nx_tot - i0 (i == Nx + 1 is the global plane Nx_tot + 1) in the local i;
                          //       Nxs = Nx_tot - kb for the high x-CPML tests (see the note before k_update_Hz_full)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < nActive) {
        unsigned int uid = activeList[tid];
        size_t id = (size_t)uid;
        int i, k, j;
        decode_ey_id(uid, Nz, Ny, i, k, j);
        if (i == one_l || i == Nx + 1 || k == 1 || k == Nz + 1) {
            Ey[id] = 0.0;
            return;
        }
        unsigned char mid = matid[id];
        if (!c_mat_is_drude[mid]) return;
        double dE = c_cq_cbvac * (
            (Hz[s_Hz.index(i-1,k,j)] - Hz[s_Hz.index(i,k,j)]) * den_ex[i] +
            (Hx[s_Hx.index(i,k,j)] - Hx[s_Hx.index(i,k-1,j)]) * den_ez[k]
        );
        if (i <= nxPML_1) {
            size_t pid = s_psi_Eyx_1.index(i,k,j);
            double psi = be_x_1[i] * psi_Eyx_1[pid] + ce_x_1[i] * (Hz[s_Hz.index(i-1,k,j)] - Hz[s_Hz.index(i,k,j)]) / dx;
            psi_Eyx_1[pid] = psi;
            dE += c_cq_cbvac * psi;
        } else if (i >= Nxs - nxPML_2 + 2) {
            int ii = Nxs - i + 2;
            size_t pid = s_psi_Eyx_2.index(ii,k,j);
            double psi = be_x_2[ii] * psi_Eyx_2[pid] + ce_x_2[ii] * (Hz[s_Hz.index(i-1,k,j)] - Hz[s_Hz.index(i,k,j)]) / dx;
            psi_Eyx_2[pid] = psi;
            dE += c_cq_cbvac * psi;
        }
        if (k <= nzPML_1) {
            size_t pid = s_psi_Eyz_1.index(i,k,j);
            double psi = be_z_1[k] * psi_Eyz_1[pid] + ce_z_1[k] * (Hx[s_Hx.index(i,k,j)] - Hx[s_Hx.index(i,k-1,j)]) / dz;
            psi_Eyz_1[pid] = psi;
            dE += c_cq_cbvac * psi;
        } else if (k >= Nz - nzPML_2 + 2) {
            int kk = Nz - k + 2;
            size_t pid = s_psi_Eyz_2.index(i,kk,j);
            double psi = be_z_2[kk] * psi_Eyz_2[pid] + ce_z_2[kk] * (Hx[s_Hx.index(i,k,j)] - Hx[s_Hx.index(i,k-1,j)]) / dz;
            psi_Eyz_2[pid] = psi;
            dE += c_cq_cbvac * psi;
        }
        // Centered-Q ADE solve for E^{n+1}; Q is advanced afterwards in k_update_Ey_cq_memory
        const double e_old = Ey[id];
        double sumQ = 0.0, sumQstar = 0.0;
#pragma unroll
        for (int m = 0; m < FDTD_CQ_MAXP; ++m) {
            if (m >= c_cq_np) break;
            const size_t qid = (size_t)m * (size_t)nActive + (size_t)tid;
            const double qr = Qre[qid];
            sumQ     += qr;
            sumQstar += c_cq_alpha_re[m] * qr + c_cq_beta_re[m] * e_old;
            // All-real poles: Qim is identically 0, so it is neither loaded nor used
            if (!c_cq_real_only) sumQstar -= c_cq_alpha_im[m] * Qim[qid];
        }
        Ey[id] = (c_cq_eps_inf * e_old + 2.0 * sumQ + dE - 2.0 * sumQstar) * c_cq_inv_denE;
    }
}



__global__ static void k_save_Ex_old_active(const fdtd::real_t* __restrict__ Ex,
    fdtd::real_t* __restrict__ Ex_old,
    const unsigned int* __restrict__ activeList,
    int nActive)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < nActive) {
        Ex_old[tid] = Ex[(size_t)activeList[tid]];
    }
}

__global__ static void k_save_Ez_old_active(const fdtd::real_t* __restrict__ Ez,
    fdtd::real_t* __restrict__ Ez_old,
    const unsigned int* __restrict__ activeList,
    int nActive)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < nActive) {
        Ez_old[tid] = Ez[(size_t)activeList[tid]];
    }
}

__global__ static void k_save_Ey_old_active(const fdtd::real_t* __restrict__ Ey,
    fdtd::real_t* __restrict__ Ey_old,
    const unsigned int* __restrict__ activeList,
    int nActive)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < nActive) {
        Ey_old[tid] = Ey[(size_t)activeList[tid]];
    }
}

// Fused Drude kernel (default): saves E^n, updates E and advances Q in one pass.
// FDTD_DRUDE_UNFUSED=1 selects the three-kernel path instead:
// k_save_E?_old_active, k_update_E?_drude, k_update_E?_cq_memory.
template <bool XPMC>   // XPMC: PMC plane at i = 1 (low x); tangential E there is updated, not zeroed
__global__ static void k_update_Ex_drude_fused(fdtd::real_t* __restrict__ Ex,
    fdtd::real_t* __restrict__ Qre,
    fdtd::real_t* __restrict__ Qim,
    const fdtd::real_t* __restrict__ Hz,
    fdtd::Shape3 s_Hz,
    const fdtd::real_t* __restrict__ Hy,
    fdtd::Shape3 s_Hy,
    fdtd::real_t* __restrict__ psi_Exz_1,
    fdtd::Shape3 s_psi_Exz_1,
    fdtd::real_t* __restrict__ psi_Exz_2,
    fdtd::Shape3 s_psi_Exz_2,
    fdtd::real_t* __restrict__ psi_Exy_1,
    fdtd::Shape3 s_psi_Exy_1,
    fdtd::real_t* __restrict__ psi_Exy_2,
    fdtd::Shape3 s_psi_Exy_2,
    const unsigned char* __restrict__ matid,
    const unsigned int* __restrict__ activeList,
    const fdtd::real_t* __restrict__ be_z_1,
    const fdtd::real_t* __restrict__ ce_z_1,
    const fdtd::real_t* __restrict__ be_z_2,
    const fdtd::real_t* __restrict__ ce_z_2,
    const fdtd::real_t* __restrict__ be_y_1,
    const fdtd::real_t* __restrict__ ce_y_1,
    const fdtd::real_t* __restrict__ be_y_2,
    const fdtd::real_t* __restrict__ ce_y_2,
    const fdtd::real_t* __restrict__ den_ez,
    const fdtd::real_t* __restrict__ den_ey,
    fdtd::real_t dz,
    fdtd::real_t dy,
    int Nx,
    int Nz,
    int Ny,
    int nzPML_1,
    int nzPML_2,
    int nyPML_1,
    int nyPML_2,
    int nActive)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < nActive) {
        unsigned int uid = activeList[tid];
        size_t id = (size_t)uid;
        int i, k, j;
        decode_ex_id(uid, Nz, Ny, i, k, j);
        if (k == 1 || k == Nz + 1 || (!XPMC && j == 1) || j == Ny + 1) {
            Ex[id] = 0.0;
            return;
        }
        unsigned char mid = matid[id];
        if (!c_mat_is_drude[mid]) return;
        double dE = c_cq_cbvac * (
            (Hy[s_Hy.index(i,k-1,j)] - Hy[s_Hy.index(i,k,j)]) * den_ez[k] +
            (Hz[s_Hz.index(i,k,j)] - Hz[s_Hz.index(i,k,j-1)]) * den_ey[j]
        );
        if (k <= nzPML_1) {
            size_t pid = s_psi_Exz_1.index(i,k,j);
            double psi = be_z_1[k] * psi_Exz_1[pid] + ce_z_1[k] * (Hy[s_Hy.index(i,k-1,j)] - Hy[s_Hy.index(i,k,j)]) / dz;
            psi_Exz_1[pid] = psi;
            dE += c_cq_cbvac * psi;
        } else if (k >= Nz - nzPML_2 + 2) {
            int kk = Nz - k + 2;
            size_t pid = s_psi_Exz_2.index(i,kk,j);
            double psi = be_z_2[kk] * psi_Exz_2[pid] + ce_z_2[kk] * (Hy[s_Hy.index(i,k-1,j)] - Hy[s_Hy.index(i,k,j)]) / dz;
            psi_Exz_2[pid] = psi;
            dE += c_cq_cbvac * psi;
        }
        if (j <= nyPML_1) {
            size_t pid = s_psi_Exy_1.index(i,k,j);
            double psi = be_y_1[j] * psi_Exy_1[pid] + ce_y_1[j] * (Hz[s_Hz.index(i,k,j)] - Hz[s_Hz.index(i,k,j-1)]) / dy;
            psi_Exy_1[pid] = psi;
            dE += c_cq_cbvac * psi;
        } else if (j >= Ny - nyPML_2 + 2) {
            int jj = Ny - j + 2;
            size_t pid = s_psi_Exy_2.index(i,k,jj);
            double psi = be_y_2[jj] * psi_Exy_2[pid] + ce_y_2[jj] * (Hz[s_Hz.index(i,k,j)] - Hz[s_Hz.index(i,k,j-1)]) / dy;
            psi_Exy_2[pid] = psi;
            dE += c_cq_cbvac * psi;
        }
        // Centered-Q ADE solve for E^{n+1}; Q is advanced below in the same thread
        const double e_old = Ex[id];
        double sumQ = 0.0, sumQstar = 0.0;
#pragma unroll
        for (int m = 0; m < FDTD_CQ_MAXP; ++m) {
            if (m >= c_cq_np) break;
            const size_t qid = (size_t)m * (size_t)nActive + (size_t)tid;
            const double qr = Qre[qid];
            sumQ     += qr;
            sumQstar += c_cq_alpha_re[m] * qr + c_cq_beta_re[m] * e_old;
            // All-real poles: Qim is identically 0, so it is neither loaded nor used
            if (!c_cq_real_only) sumQstar -= c_cq_alpha_im[m] * Qim[qid];
        }
        const fdtd::real_t e_new = (fdtd::real_t)((c_cq_eps_inf * e_old + 2.0 * sumQ + dE - 2.0 * sumQstar) * c_cq_inv_denE);
        Ex[id] = e_new;
        // Q^{n+1}, same arithmetic as k_update_Ex_cq_memory with E^n = e_old and E^{n+1} = e_new
        // (here E^{n+1} is taken before any TF/SF correction)
        const double esum = e_old + (double)e_new;
        if (c_cq_real_only) {
#pragma unroll
            for (int m = 0; m < FDTD_CQ_MAXP; ++m) {
                if (m >= c_cq_np) break;
                const size_t qid = (size_t)m * (size_t)nActive + (size_t)tid;
                Qre[qid] = c_cq_alpha_re[m] * Qre[qid] + c_cq_beta_re[m] * esum;
            }
        } else {
#pragma unroll
            for (int m = 0; m < FDTD_CQ_MAXP; ++m) {
                if (m >= c_cq_np) break;
                const size_t qid = (size_t)m * (size_t)nActive + (size_t)tid;
                const double qr = Qre[qid], qi = Qim[qid];
                const double ar = c_cq_alpha_re[m], ai = c_cq_alpha_im[m];
                Qre[qid] = ar * qr - ai * qi + c_cq_beta_re[m] * esum;
                Qim[qid] = ar * qi + ai * qr + c_cq_beta_im[m] * esum;
            }
        }
    }
}

// Fused Drude kernel (default): saves E^n, updates E and advances Q in one pass.
// FDTD_DRUDE_UNFUSED=1 selects the three-kernel path instead:
// k_save_E?_old_active, k_update_E?_drude, k_update_E?_cq_memory.
template <bool XPMC>   // XPMC: PMC plane at i = 1 (low x); tangential E there is updated, not zeroed
__global__ static void k_update_Ez_drude_fused(fdtd::real_t* __restrict__ Ez,
    fdtd::real_t* __restrict__ Qre,
    fdtd::real_t* __restrict__ Qim,
    const fdtd::real_t* __restrict__ Hx,
    fdtd::Shape3 s_Hx,
    const fdtd::real_t* __restrict__ Hy,
    fdtd::Shape3 s_Hy,
    fdtd::real_t* __restrict__ psi_Ezx_1,
    fdtd::Shape3 s_psi_Ezx_1,
    fdtd::real_t* __restrict__ psi_Ezx_2,
    fdtd::Shape3 s_psi_Ezx_2,
    fdtd::real_t* __restrict__ psi_Ezy_1,
    fdtd::Shape3 s_psi_Ezy_1,
    fdtd::real_t* __restrict__ psi_Ezy_2,
    fdtd::Shape3 s_psi_Ezy_2,
    const unsigned char* __restrict__ matid,
    const unsigned int* __restrict__ activeList,
    const fdtd::real_t* __restrict__ be_x_1,
    const fdtd::real_t* __restrict__ ce_x_1,
    const fdtd::real_t* __restrict__ be_x_2,
    const fdtd::real_t* __restrict__ ce_x_2,
    const fdtd::real_t* __restrict__ be_y_1,
    const fdtd::real_t* __restrict__ ce_y_1,
    const fdtd::real_t* __restrict__ be_y_2,
    const fdtd::real_t* __restrict__ ce_y_2,
    const fdtd::real_t* __restrict__ den_ex,
    const fdtd::real_t* __restrict__ den_ey,
    fdtd::real_t dx,
    fdtd::real_t dy,
    int Nx,
    int Nz,
    int Ny,
    int nxPML_1,
    int nxPML_2,
    int nyPML_1,
    int nyPML_2,
    int nActive,
    int one_l, int Nxs)   // MG1b: one_l = the global plane 1 and Nx = Nx_tot - i0 (i == Nx + 1 is the global plane Nx_tot + 1) in the local i;
                          //       Nxs = Nx_tot - kb for the high x-CPML tests (see the note before k_update_Hz_full)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < nActive) {
        unsigned int uid = activeList[tid];
        size_t id = (size_t)uid;
        int i, k, j;
        decode_ez_id(uid, Nz, Ny, i, k, j);
        if (i == one_l || i == Nx + 1 || (!XPMC && j == 1) || j == Ny + 1) {
            Ez[id] = 0.0;
            return;
        }
        unsigned char mid = matid[id];
        if (!c_mat_is_drude[mid]) return;
        double dE = c_cq_cbvac * (
            (Hy[s_Hy.index(i,k,j)] - Hy[s_Hy.index(i-1,k,j)]) * den_ex[i] +
            (Hx[s_Hx.index(i,k,j-1)] - Hx[s_Hx.index(i,k,j)]) * den_ey[j]
        );
        if (i <= nxPML_1) {
            size_t pid = s_psi_Ezx_1.index(i,k,j);
            double psi = be_x_1[i] * psi_Ezx_1[pid] + ce_x_1[i] * (Hy[s_Hy.index(i,k,j)] - Hy[s_Hy.index(i-1,k,j)]) / dx;
            psi_Ezx_1[pid] = psi;
            dE += c_cq_cbvac * psi;
        } else if (i >= Nxs - nxPML_2 + 2) {
            int ii = Nxs - i + 2;
            size_t pid = s_psi_Ezx_2.index(ii,k,j);
            double psi = be_x_2[ii] * psi_Ezx_2[pid] + ce_x_2[ii] * (Hy[s_Hy.index(i,k,j)] - Hy[s_Hy.index(i-1,k,j)]) / dx;
            psi_Ezx_2[pid] = psi;
            dE += c_cq_cbvac * psi;
        }
        if (j <= nyPML_1) {
            size_t pid = s_psi_Ezy_1.index(i,k,j);
            double psi = be_y_1[j] * psi_Ezy_1[pid] + ce_y_1[j] * (Hx[s_Hx.index(i,k,j-1)] - Hx[s_Hx.index(i,k,j)]) / dy;
            psi_Ezy_1[pid] = psi;
            dE += c_cq_cbvac * psi;
        } else if (j >= Ny - nyPML_2 + 2) {
            int jj = Ny - j + 2;
            size_t pid = s_psi_Ezy_2.index(i,k,jj);
            double psi = be_y_2[jj] * psi_Ezy_2[pid] + ce_y_2[jj] * (Hx[s_Hx.index(i,k,j-1)] - Hx[s_Hx.index(i,k,j)]) / dy;
            psi_Ezy_2[pid] = psi;
            dE += c_cq_cbvac * psi;
        }
        // Centered-Q ADE solve for E^{n+1}; Q is advanced below in the same thread
        const double e_old = Ez[id];
        double sumQ = 0.0, sumQstar = 0.0;
#pragma unroll
        for (int m = 0; m < FDTD_CQ_MAXP; ++m) {
            if (m >= c_cq_np) break;
            const size_t qid = (size_t)m * (size_t)nActive + (size_t)tid;
            const double qr = Qre[qid];
            sumQ     += qr;
            sumQstar += c_cq_alpha_re[m] * qr + c_cq_beta_re[m] * e_old;
            // All-real poles: Qim is identically 0, so it is neither loaded nor used
            if (!c_cq_real_only) sumQstar -= c_cq_alpha_im[m] * Qim[qid];
        }
        const fdtd::real_t e_new = (fdtd::real_t)((c_cq_eps_inf * e_old + 2.0 * sumQ + dE - 2.0 * sumQstar) * c_cq_inv_denE);
        Ez[id] = e_new;
        // Q^{n+1}, same arithmetic as k_update_Ez_cq_memory with E^n = e_old and E^{n+1} = e_new
        // (here E^{n+1} is taken before any TF/SF correction)
        const double esum = e_old + (double)e_new;
        if (c_cq_real_only) {
#pragma unroll
            for (int m = 0; m < FDTD_CQ_MAXP; ++m) {
                if (m >= c_cq_np) break;
                const size_t qid = (size_t)m * (size_t)nActive + (size_t)tid;
                Qre[qid] = c_cq_alpha_re[m] * Qre[qid] + c_cq_beta_re[m] * esum;
            }
        } else {
#pragma unroll
            for (int m = 0; m < FDTD_CQ_MAXP; ++m) {
                if (m >= c_cq_np) break;
                const size_t qid = (size_t)m * (size_t)nActive + (size_t)tid;
                const double qr = Qre[qid], qi = Qim[qid];
                const double ar = c_cq_alpha_re[m], ai = c_cq_alpha_im[m];
                Qre[qid] = ar * qr - ai * qi + c_cq_beta_re[m] * esum;
                Qim[qid] = ar * qi + ai * qr + c_cq_beta_im[m] * esum;
            }
        }
    }
}

// Fused Drude kernel (default): saves E^n, updates E and advances Q in one pass.
// FDTD_DRUDE_UNFUSED=1 selects the three-kernel path instead:
// k_save_E?_old_active, k_update_E?_drude, k_update_E?_cq_memory.
__global__ static void k_update_Ey_drude_fused(fdtd::real_t* __restrict__ Ey,
    fdtd::real_t* __restrict__ Qre,
    fdtd::real_t* __restrict__ Qim,
    const fdtd::real_t* __restrict__ Hx,
    fdtd::Shape3 s_Hx,
    const fdtd::real_t* __restrict__ Hz,
    fdtd::Shape3 s_Hz,
    fdtd::real_t* __restrict__ psi_Eyx_1,
    fdtd::Shape3 s_psi_Eyx_1,
    fdtd::real_t* __restrict__ psi_Eyx_2,
    fdtd::Shape3 s_psi_Eyx_2,
    fdtd::real_t* __restrict__ psi_Eyz_1,
    fdtd::Shape3 s_psi_Eyz_1,
    fdtd::real_t* __restrict__ psi_Eyz_2,
    fdtd::Shape3 s_psi_Eyz_2,
    const unsigned char* __restrict__ matid,
    const unsigned int* __restrict__ activeList,
    const fdtd::real_t* __restrict__ be_x_1,
    const fdtd::real_t* __restrict__ ce_x_1,
    const fdtd::real_t* __restrict__ be_x_2,
    const fdtd::real_t* __restrict__ ce_x_2,
    const fdtd::real_t* __restrict__ be_z_1,
    const fdtd::real_t* __restrict__ ce_z_1,
    const fdtd::real_t* __restrict__ be_z_2,
    const fdtd::real_t* __restrict__ ce_z_2,
    const fdtd::real_t* __restrict__ den_ex,
    const fdtd::real_t* __restrict__ den_ez,
    fdtd::real_t dx,
    fdtd::real_t dz,
    int Nx,
    int Nz,
    int Ny,
    int nxPML_1,
    int nxPML_2,
    int nzPML_1,
    int nzPML_2,
    int nActive,
    int one_l, int Nxs)   // MG1b: one_l = the global plane 1 and Nx = Nx_tot - i0 (i == Nx + 1 is the global plane Nx_tot + 1) in the local i;
                          //       Nxs = Nx_tot - kb for the high x-CPML tests (see the note before k_update_Hz_full)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < nActive) {
        unsigned int uid = activeList[tid];
        size_t id = (size_t)uid;
        int i, k, j;
        decode_ey_id(uid, Nz, Ny, i, k, j);
        if (i == one_l || i == Nx + 1 || k == 1 || k == Nz + 1) {
            Ey[id] = 0.0;
            return;
        }
        unsigned char mid = matid[id];
        if (!c_mat_is_drude[mid]) return;
        double dE = c_cq_cbvac * (
            (Hz[s_Hz.index(i-1,k,j)] - Hz[s_Hz.index(i,k,j)]) * den_ex[i] +
            (Hx[s_Hx.index(i,k,j)] - Hx[s_Hx.index(i,k-1,j)]) * den_ez[k]
        );
        if (i <= nxPML_1) {
            size_t pid = s_psi_Eyx_1.index(i,k,j);
            double psi = be_x_1[i] * psi_Eyx_1[pid] + ce_x_1[i] * (Hz[s_Hz.index(i-1,k,j)] - Hz[s_Hz.index(i,k,j)]) / dx;
            psi_Eyx_1[pid] = psi;
            dE += c_cq_cbvac * psi;
        } else if (i >= Nxs - nxPML_2 + 2) {
            int ii = Nxs - i + 2;
            size_t pid = s_psi_Eyx_2.index(ii,k,j);
            double psi = be_x_2[ii] * psi_Eyx_2[pid] + ce_x_2[ii] * (Hz[s_Hz.index(i-1,k,j)] - Hz[s_Hz.index(i,k,j)]) / dx;
            psi_Eyx_2[pid] = psi;
            dE += c_cq_cbvac * psi;
        }
        if (k <= nzPML_1) {
            size_t pid = s_psi_Eyz_1.index(i,k,j);
            double psi = be_z_1[k] * psi_Eyz_1[pid] + ce_z_1[k] * (Hx[s_Hx.index(i,k,j)] - Hx[s_Hx.index(i,k-1,j)]) / dz;
            psi_Eyz_1[pid] = psi;
            dE += c_cq_cbvac * psi;
        } else if (k >= Nz - nzPML_2 + 2) {
            int kk = Nz - k + 2;
            size_t pid = s_psi_Eyz_2.index(i,kk,j);
            double psi = be_z_2[kk] * psi_Eyz_2[pid] + ce_z_2[kk] * (Hx[s_Hx.index(i,k,j)] - Hx[s_Hx.index(i,k-1,j)]) / dz;
            psi_Eyz_2[pid] = psi;
            dE += c_cq_cbvac * psi;
        }
        // Centered-Q ADE solve for E^{n+1}; Q is advanced below in the same thread
        const double e_old = Ey[id];
        double sumQ = 0.0, sumQstar = 0.0;
#pragma unroll
        for (int m = 0; m < FDTD_CQ_MAXP; ++m) {
            if (m >= c_cq_np) break;
            const size_t qid = (size_t)m * (size_t)nActive + (size_t)tid;
            const double qr = Qre[qid];
            sumQ     += qr;
            sumQstar += c_cq_alpha_re[m] * qr + c_cq_beta_re[m] * e_old;
            // All-real poles: Qim is identically 0, so it is neither loaded nor used
            if (!c_cq_real_only) sumQstar -= c_cq_alpha_im[m] * Qim[qid];
        }
        const fdtd::real_t e_new = (fdtd::real_t)((c_cq_eps_inf * e_old + 2.0 * sumQ + dE - 2.0 * sumQstar) * c_cq_inv_denE);
        Ey[id] = e_new;
        // Q^{n+1}, same arithmetic as k_update_Ey_cq_memory with E^n = e_old and E^{n+1} = e_new
        // (here E^{n+1} is taken before any TF/SF correction)
        const double esum = e_old + (double)e_new;
        if (c_cq_real_only) {
#pragma unroll
            for (int m = 0; m < FDTD_CQ_MAXP; ++m) {
                if (m >= c_cq_np) break;
                const size_t qid = (size_t)m * (size_t)nActive + (size_t)tid;
                Qre[qid] = c_cq_alpha_re[m] * Qre[qid] + c_cq_beta_re[m] * esum;
            }
        } else {
#pragma unroll
            for (int m = 0; m < FDTD_CQ_MAXP; ++m) {
                if (m >= c_cq_np) break;
                const size_t qid = (size_t)m * (size_t)nActive + (size_t)tid;
                const double qr = Qre[qid], qi = Qim[qid];
                const double ar = c_cq_alpha_re[m], ai = c_cq_alpha_im[m];
                Qre[qid] = ar * qr - ai * qi + c_cq_beta_re[m] * esum;
                Qim[qid] = ar * qi + ai * qr + c_cq_beta_im[m] * esum;
            }
        }
    }
}

__global__ static void k_update_Ex_cq_memory(
    const fdtd::real_t* __restrict__ Ex, const fdtd::real_t* __restrict__ Ex_prev,
    fdtd::real_t* __restrict__ Qre,
    fdtd::real_t* __restrict__ Qim,
    const unsigned char* __restrict__ matid,
    const unsigned int* __restrict__ activeList,
    int Nz, int Ny, int nActive)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < nActive) {
        unsigned int uid = activeList[tid];
        size_t id = (size_t)uid;
        unsigned char mid = matid[id];
        if (!c_mat_is_drude[mid]) return;
        // Q^{n+1} = alpha Q^n + beta (E^n + E^{n+1}), with E^{n+1} taken after the TF/SF correction
        // (this kernel runs after the correction kernels).
        const double esum = (double)Ex_prev[tid] + (double)Ex[id];
        if (c_cq_real_only) {
#pragma unroll
            for (int m = 0; m < FDTD_CQ_MAXP; ++m) {
                if (m >= c_cq_np) break;
                const size_t qid = (size_t)m * (size_t)nActive + (size_t)tid;
                Qre[qid] = c_cq_alpha_re[m] * Qre[qid] + c_cq_beta_re[m] * esum;
            }
        } else {
#pragma unroll
            for (int m = 0; m < FDTD_CQ_MAXP; ++m) {
                if (m >= c_cq_np) break;
                const size_t qid = (size_t)m * (size_t)nActive + (size_t)tid;
                const double qr = Qre[qid], qi = Qim[qid];
                const double ar = c_cq_alpha_re[m], ai = c_cq_alpha_im[m];
                Qre[qid] = ar * qr - ai * qi + c_cq_beta_re[m] * esum;
                Qim[qid] = ar * qi + ai * qr + c_cq_beta_im[m] * esum;
            }
        }
    }
}

__global__ static void k_update_Ez_cq_memory(
    const fdtd::real_t* __restrict__ Ez, const fdtd::real_t* __restrict__ Ez_prev,
    fdtd::real_t* __restrict__ Qre,
    fdtd::real_t* __restrict__ Qim,
    const unsigned char* __restrict__ matid,
    const unsigned int* __restrict__ activeList,
    int Nz, int Ny, int nActive)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < nActive) {
        unsigned int uid = activeList[tid];
        size_t id = (size_t)uid;
        unsigned char mid = matid[id];
        if (!c_mat_is_drude[mid]) return;
        // Q^{n+1} = alpha Q^n + beta (E^n + E^{n+1}), with E^{n+1} taken after the TF/SF correction
        // (this kernel runs after the correction kernels).
        const double esum = (double)Ez_prev[tid] + (double)Ez[id];
        if (c_cq_real_only) {
#pragma unroll
            for (int m = 0; m < FDTD_CQ_MAXP; ++m) {
                if (m >= c_cq_np) break;
                const size_t qid = (size_t)m * (size_t)nActive + (size_t)tid;
                Qre[qid] = c_cq_alpha_re[m] * Qre[qid] + c_cq_beta_re[m] * esum;
            }
        } else {
#pragma unroll
            for (int m = 0; m < FDTD_CQ_MAXP; ++m) {
                if (m >= c_cq_np) break;
                const size_t qid = (size_t)m * (size_t)nActive + (size_t)tid;
                const double qr = Qre[qid], qi = Qim[qid];
                const double ar = c_cq_alpha_re[m], ai = c_cq_alpha_im[m];
                Qre[qid] = ar * qr - ai * qi + c_cq_beta_re[m] * esum;
                Qim[qid] = ar * qi + ai * qr + c_cq_beta_im[m] * esum;
            }
        }
    }
}

__global__ static void k_update_Ey_cq_memory(
    const fdtd::real_t* __restrict__ Ey, const fdtd::real_t* __restrict__ Ey_prev,
    fdtd::real_t* __restrict__ Qre,
    fdtd::real_t* __restrict__ Qim,
    const unsigned char* __restrict__ matid,
    const unsigned int* __restrict__ activeList,
    int Nz, int Ny, int nActive)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < nActive) {
        unsigned int uid = activeList[tid];
        size_t id = (size_t)uid;
        unsigned char mid = matid[id];
        if (!c_mat_is_drude[mid]) return;
        // Q^{n+1} = alpha Q^n + beta (E^n + E^{n+1}), with E^{n+1} taken after the TF/SF correction
        // (this kernel runs after the correction kernels).
        const double esum = (double)Ey_prev[tid] + (double)Ey[id];
        if (c_cq_real_only) {
#pragma unroll
            for (int m = 0; m < FDTD_CQ_MAXP; ++m) {
                if (m >= c_cq_np) break;
                const size_t qid = (size_t)m * (size_t)nActive + (size_t)tid;
                Qre[qid] = c_cq_alpha_re[m] * Qre[qid] + c_cq_beta_re[m] * esum;
            }
        } else {
#pragma unroll
            for (int m = 0; m < FDTD_CQ_MAXP; ++m) {
                if (m >= c_cq_np) break;
                const size_t qid = (size_t)m * (size_t)nActive + (size_t)tid;
                const double qr = Qre[qid], qi = Qim[qid];
                const double ar = c_cq_alpha_re[m], ai = c_cq_alpha_im[m];
                Qre[qid] = ar * qr - ai * qi + c_cq_beta_re[m] * esum;
                Qim[qid] = ar * qi + ai * qr + c_cq_beta_im[m] * esum;
            }
        }
    }
}





// ============================
// Frequency-domain accumulation kernels
// ============================
__global__ static void k_phase_step(fdtd::cacc_t* __restrict__ phase, const fdtd::cacc_t* __restrict__ wstep,
    fdtd::cacc_t* __restrict__ snc, const fdtd::real_t* __restrict__ pulse_table,
                                    const int* __restrict__ step_dev, int nfreq)
{
    // Reads the same *step_dev as the incident-field kernel, which advanced it to n earlier in this step on
    // the same stream, so this is the current step n.
    const fdtd::real_t pulse = pulse_table[*step_dev];
    int nf = blockIdx.x * blockDim.x + threadIdx.x + 1;
    if (nf <= nfreq) {
        phase[nf] *= wstep[nf];
        snc[nf] += pulse * phase[nf];
    }
}

__global__ static void k_accum_incident_scalars(
    fdtd::cacc_t* __restrict__ Hyinceff_c, fdtd::cacc_t* __restrict__ Hyincefb_c,
    fdtd::cacc_t* __restrict__ Exinceff_c, fdtd::cacc_t* __restrict__ Exincefb_c,
    const fdtd::real_t* __restrict__ Hyinc, const fdtd::real_t* __restrict__ Exinc,
    const fdtd::cacc_t* __restrict__ phase,
    int nfreq, int Nz, int ntff)
{
    int nf = blockIdx.x * blockDim.x + threadIdx.x + 1;
    if (nf <= nfreq) {
        fdtd::cacc_t ph = phase[nf];
        Hyinceff_c[nf] += 0.5 * (Hyinc[Nz - ntff + 2] + Hyinc[Nz - ntff + 1]) * ph;
        Hyincefb_c[nf] += 0.5 * (Hyinc[ntff] + Hyinc[ntff - 1]) * ph;
        Exinceff_c[nf] += Exinc[Nz - ntff + 2] * ph;
        Exincefb_c[nf] += Exinc[ntff] * ph;
    }
}

__global__ static void k_accum_incident_lines_hy(
    fdtd::cacc_t* __restrict__ Hyincefr_c, fdtd::cacc_t* __restrict__ Hyincefl_c,
    const fdtd::real_t* __restrict__ Hyinc, const fdtd::cacc_t* __restrict__ phase,
    int nz_line, int ntff, int nfreq)
{
    int nf = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int k = blockIdx.y * blockDim.y + threadIdx.y + 1;
    if (nf <= nfreq && k <= nz_line) {
        fdtd::cacc_t add = Hyinc[ntff + k - 1] * phase[nf];
        size_t id = idx2(k,nf,nfreq);
        Hyincefr_c[id] += add;
        Hyincefl_c[id] += add;
    }
}

__global__ static void k_accum_incident_lines_ex(
    fdtd::cacc_t* __restrict__ Exincefu_c, fdtd::cacc_t* __restrict__ Exincefd_c,
    const fdtd::real_t* __restrict__ Exinc, const fdtd::cacc_t* __restrict__ phase,
    int nz_line_ex, int ntff, int nfreq)
{
    int nf = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int k = blockIdx.y * blockDim.y + threadIdx.y + 1;
    if (nf <= nfreq && k <= nz_line_ex) {
        fdtd::cacc_t add = Exinc[ntff + k - 1] * phase[nf];
        size_t id = idx2(k,nf,nfreq);
        Exincefu_c[id] += add;
        Exincefd_c[id] += add;
    }
}

// ===========================================================================
// Volume DFT over an arbitrary box.
//
// It differs from the six flux-box kernels only in that the region is 3-D; the indexing and the
// accumulation formula are the same, so it also covers surfaces (one extent equal to 1). That is why
// Region in monitor.hpp uses one type for both surfaces and volumes.
//
// The region is passed as the y, z, x start (j0, k0, i0) and extent (nj, nk, ni);
// the flat cell index c runs with x fastest, matching the field storage.
// Accumulator layout: cell-major, (c, nf), nf 1-based like the other accumulators.
// Memory cost is inherent: cells x nfreq x 16 bytes; the caller must budget it.
//
// drude_only: accumulate only cells whose material is Drude. Only lossy media contribute to the
// absorbed power, and masking in the kernel is much simpler than masking on the host afterwards.
// ===========================================================================
__global__ static void k_accum_volume(
    fdtd::cacc_t* __restrict__ acc,
    const fdtd::real_t* __restrict__ F, fdtd::Shape3 sF,
    const unsigned char* __restrict__ matid, fdtd::Shape3 sMat,
    const fdtd::cacc_t* __restrict__ phase,
    int i0, int k0, int j0, int nc, int nk, int nj,   // MG1b: nc = number of flat cells of this launch (a slab's x range of the region; ni*nk*nj with one slab);
    int nfreq, int drude_only)                        //       i0 = the region's first x index in the slab's local i, acc pre-offset to the launch's first cell
{
    int nf = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int c  = blockIdx.y * blockDim.y + threadIdx.y;
    if (nf > nfreq || c >= nc) return;
    int jj = c % nj;
    int kk = (c / nj) % nk;
    int ii = c / (nj * nk);
    int i = i0 + ii, k = k0 + kk, j = j0 + jj;
    if (drude_only) {
        unsigned char mid = matid[sMat.index(i,k,j)];
        if (!c_mat_is_drude[mid]) return;
    }
    acc[(size_t)c * (size_t)(nfreq + 1) + (size_t)nf] += F[sF.index(i,k,j)] * phase[nf];
}

// ===========================================================================
// --design (docs/inverse_design_m1.md): design samples, current sources and region DFT monitors.
//
// k_update_E?_design: the non-dispersive update of the listed samples with per-sample coefficients ca / cb (double, as
// OE_T is in the default build), the same curl expressions and operand order as k_update_E?_nondispersive. No CPML term:
// the design region is refused inside the CPML. The non-dispersive kernels skip these samples (their material carries
// the Drude flag), the Drude list kernels never see them (build_drude_lists leaves MAT_DESIGN out of the Drude lists).
// k_add_sources: after every E update of the step, E[s] -= cb_s * s_p(n) for each listed sample (a soft current source
// in the Yee sense), s_p(n) = Re sum_k B_pk phi_k[n] with the shared basis tables phi_k (K x nsteps) and the per-source
// complex weights B_pk; n is read from *step_dev (advanced to the current step by k_incident_E_pre).
// k_accum_region: k_accum_volume with a frequency subset: acc[c, q] += F[sample c] * phase[sel[q]] for q < K.
// ===========================================================================
__global__ static void k_update_Ex_design(fdtd::real_t* __restrict__ Ex,
    const fdtd::real_t* __restrict__ Hz, fdtd::Shape3 s_Hz,
    const fdtd::real_t* __restrict__ Hy, fdtd::Shape3 s_Hy,
    const unsigned int* __restrict__ list, const double* __restrict__ ca, const double* __restrict__ cb,
    const fdtd::real_t* __restrict__ den_ez, const fdtd::real_t* __restrict__ den_ey,
    int Nz, int Ny, int n)
{
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    const unsigned int uid = list[t];
    int i, k, j;
    decode_ex_id(uid, Nz, Ny, i, k, j);
    const size_t id = (size_t)uid;
    const double v = ca[t] * Ex[id] + cb[t] * (
        (Hy[s_Hy.index(i,k-1,j)] - Hy[s_Hy.index(i,k,j)]) * den_ez[k] +
        (Hz[s_Hz.index(i,k,j)] - Hz[s_Hz.index(i,k,j-1)]) * den_ey[j]
    );
    Ex[id] = (fdtd::real_t)v;
}

__global__ static void k_update_Ez_design(fdtd::real_t* __restrict__ Ez,
    const fdtd::real_t* __restrict__ Hx, fdtd::Shape3 s_Hx,
    const fdtd::real_t* __restrict__ Hy, fdtd::Shape3 s_Hy,
    const unsigned int* __restrict__ list, const double* __restrict__ ca, const double* __restrict__ cb,
    const fdtd::real_t* __restrict__ den_ex, const fdtd::real_t* __restrict__ den_ey,
    int Nz, int Ny, int n)
{
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    const unsigned int uid = list[t];
    int i, k, j;
    decode_ez_id(uid, Nz, Ny, i, k, j);
    const size_t id = (size_t)uid;
    const double v = ca[t] * Ez[id] + cb[t] * (
        (Hy[s_Hy.index(i,k,j)] - Hy[s_Hy.index(i-1,k,j)]) * den_ex[i] +
        (Hx[s_Hx.index(i,k,j-1)] - Hx[s_Hx.index(i,k,j)]) * den_ey[j]
    );
    Ez[id] = (fdtd::real_t)v;
}

__global__ static void k_update_Ey_design(fdtd::real_t* __restrict__ Ey,
    const fdtd::real_t* __restrict__ Hz, fdtd::Shape3 s_Hz,
    const fdtd::real_t* __restrict__ Hx, fdtd::Shape3 s_Hx,
    const unsigned int* __restrict__ list, const double* __restrict__ ca, const double* __restrict__ cb,
    const fdtd::real_t* __restrict__ den_ex, const fdtd::real_t* __restrict__ den_ez,
    int Nz, int Ny, int n)
{
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    const unsigned int uid = list[t];
    int i, k, j;
    decode_ey_id(uid, Nz, Ny, i, k, j);
    const size_t id = (size_t)uid;
    const double v = ca[t] * Ey[id] + cb[t] * (
        (Hz[s_Hz.index(i-1,k,j)] - Hz[s_Hz.index(i,k,j)]) * den_ex[i] +
        (Hx[s_Hx.index(i,k,j)] - Hx[s_Hx.index(i,k-1,j)]) * den_ez[k]
    );
    Ey[id] = (fdtd::real_t)v;
}

__global__ static void k_add_sources(fdtd::real_t* __restrict__ Ex, fdtd::real_t* __restrict__ Ez, fdtd::real_t* __restrict__ Ey,
    const int* __restrict__ comp, const unsigned int* __restrict__ sid, const double* __restrict__ cb,
    const double* __restrict__ B, const double* __restrict__ phi, int K, int nsteps,
    const int* __restrict__ step_dev, int nsrc)
{
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= nsrc) return;
    const int n = *step_dev;
    if (n < 0 || n >= nsteps) return;
    double sgn = 0.0;
    for (int k = 0; k < K; ++k) {
        const double br = B[((size_t)p * (size_t)K + (size_t)k) * 2u], bi = B[((size_t)p * (size_t)K + (size_t)k) * 2u + 1u];
        const double pr = phi[((size_t)k * (size_t)nsteps + (size_t)n) * 2u], pi = phi[((size_t)k * (size_t)nsteps + (size_t)n) * 2u + 1u];
        sgn += br * pr - bi * pi;
    }
    const double d = cb[p] * sgn;
    fdtd::real_t* E = comp[p] == 0 ? Ex : (comp[p] == 1 ? Ez : Ey);
    const size_t id = (size_t)sid[p];
    E[id] = (fdtd::real_t)((double)E[id] - d);
}

__global__ static void k_accum_region(
    fdtd::cacc_t* __restrict__ acc,
    const fdtd::real_t* __restrict__ F, fdtd::Shape3 sF,
    const fdtd::cacc_t* __restrict__ phase, const int* __restrict__ sel,
    int i0, int k0, int j0, int nc, int nk, int nj, int K)
{
    const int q = blockIdx.x * blockDim.x + threadIdx.x;
    const int c = blockIdx.y * blockDim.y + threadIdx.y;
    if (q >= K || c >= nc) return;
    const int jj = c % nj;
    const int kk = (c / nj) % nk;
    const int ii = c / (nj * nk);
    const int i = i0 + ii, k = k0 + kk, j = j0 + jj;
    acc[(size_t)c * (size_t)K + (size_t)q] += F[sF.index(i,k,j)] * phase[sel[q]];
}

// ============================
// Flux-box running-DFT kernels
// ============================
// Each kernel accumulates one tangential (H, E) pair on two opposite faces of the flux box:
//     k_accum_xy_hxey  (Hy, Ex) on the +-z faces   *eff / *efb   (i, j) = (x, y)
//     k_accum_xy_hyex  (Hx, Ey) on the +-z faces   *eff / *efb   (i, j) = (x, y)
//     k_accum_yz_hxez  (Hy, Ez) on the +-x faces   *efr / *efl   (k, j) = (z, y)
//     k_accum_yz_hzex  (Hz, Ey) on the +-x faces   *efr / *efl   (k, j) = (z, y)
//     k_accum_xz_hzey  (Hz, Ex) on the +-y faces   *efu / *efd   (i, k) = (x, z)
//     k_accum_xz_hyez  (Hx, Ez) on the +-y faces   *efu / *efd   (i, k) = (x, z)
// The xy / yz / xz prefix names the face plane; the h?e? part of the name does not match the fields.
// The faces sit at index ntff (low) and N+2-ntff (high) along the normal, symmetric about the scatterer centre
// (N+2)/2 (the domain's E nodes run 1..N+1); H is half a cell off that
// plane and is averaged over the two cells on either side, so E and H are co-located on the face.
// Tangential indices start at 1 + tff, or at the symmetry plane itself when c_fbx (x) / c_fby (y) is 1.
// Accumulator layout: (face index a, face index b, nf), nf fastest and 1-based.
__global__ static void k_accum_xy_hxey(fdtd::cacc_t* __restrict__ Hyeff_c,
    fdtd::Shape3 s_Hyeff_c,
    fdtd::cacc_t* __restrict__ Hyefb_c,
    fdtd::Shape3 s_Hyefb_c,
    fdtd::cacc_t* __restrict__ Exeff_c,
    fdtd::Shape3 s_Exeff_c,
    fdtd::cacc_t* __restrict__ Exefb_c,
    fdtd::Shape3 s_Exefb_c,
    const fdtd::real_t* __restrict__ Hy,
    fdtd::Shape3 s_Hy,
    const fdtd::real_t* __restrict__ Ex,
    fdtd::Shape3 s_Ex,
    const fdtd::cacc_t* __restrict__ phase,
    int nxf,
    int nyf1,
    int nfreq,
    int Nz,
    int Ny,
    int tff,
    int ntff)
{
    int nf = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
    int i = blockIdx.z * blockDim.z + threadIdx.z + 1;
    if (nf <= nfreq && j <= nyf1 && i <= nxf) {
        fdtd::cacc_t ph = phase[nf];
        size_t id = s_Hyeff_c.index(i,j,nf);
        Hyeff_c[id] += 0.5 * (Hy[s_Hy.index(i+tff*(1-c_fbx),Nz-ntff+2,j+tff*(1-c_fby))] + Hy[s_Hy.index(i+tff*(1-c_fbx),Nz-ntff+1,j+tff*(1-c_fby))]) * ph;
        Hyefb_c[id] += 0.5 * (Hy[s_Hy.index(i+tff*(1-c_fbx),ntff-1,j+tff*(1-c_fby))] + Hy[s_Hy.index(i+tff*(1-c_fbx),ntff,j+tff*(1-c_fby))]) * ph;
        Exeff_c[id] += Ex[s_Ex.index(i+tff*(1-c_fbx),Nz-ntff+2,j+tff*(1-c_fby))] * ph;
        Exefb_c[id] += Ex[s_Ex.index(i+tff*(1-c_fbx),ntff,j+tff*(1-c_fby))] * ph;
    }
}

__global__ static void k_accum_xy_hyex(fdtd::cacc_t* __restrict__ Hxeff_c,
    fdtd::Shape3 s_Hxeff_c,
    fdtd::cacc_t* __restrict__ Hxefb_c,
    fdtd::Shape3 s_Hxefb_c,
    fdtd::cacc_t* __restrict__ Eyeff_c,
    fdtd::Shape3 s_Eyeff_c,
    fdtd::cacc_t* __restrict__ Eyefb_c,
    fdtd::Shape3 s_Eyefb_c,
    const fdtd::real_t* __restrict__ Hx,
    fdtd::Shape3 s_Hx,
    const fdtd::real_t* __restrict__ Ey,
    fdtd::Shape3 s_Ey,
    const fdtd::cacc_t* __restrict__ phase,
    int nxf1,
    int nyf,
    int nfreq,
    int Nz,
    int Ny,
    int tff,
    int ntff)
{
    int nf = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
    int i = blockIdx.z * blockDim.z + threadIdx.z + 1;
    if (nf <= nfreq && j <= nyf && i <= nxf1) {
        fdtd::cacc_t ph = phase[nf];
        size_t id = s_Hxeff_c.index(i,j,nf);
        Hxeff_c[id] += 0.5 * (Hx[s_Hx.index(i+tff*(1-c_fbx),Nz-ntff+2,j+tff*(1-c_fby))] + Hx[s_Hx.index(i+tff*(1-c_fbx),Nz-ntff+1,j+tff*(1-c_fby))]) * ph;
        Hxefb_c[id] += 0.5 * (Hx[s_Hx.index(i+tff*(1-c_fbx),ntff,j+tff*(1-c_fby))] + Hx[s_Hx.index(i+tff*(1-c_fbx),ntff-1,j+tff*(1-c_fby))]) * ph;
        Eyeff_c[id] += Ey[s_Ey.index(i+tff*(1-c_fbx),Nz-ntff+2,j+tff*(1-c_fby))] * ph;
        Eyefb_c[id] += Ey[s_Ey.index(i+tff*(1-c_fbx),ntff,j+tff*(1-c_fby))] * ph;
    }
}

template <int XM>   // MG1b: bit 0 = the -x face, bit 1 = the +x face is gathered by this launch (3 with one slab)
__global__ static void k_accum_yz_hxez(fdtd::cacc_t* __restrict__ Hyefr_c,
    fdtd::Shape3 s_Hyefr_c,
    fdtd::cacc_t* __restrict__ Hyefl_c,
    fdtd::Shape3 s_Hyefl_c,
    fdtd::cacc_t* __restrict__ Ezefr_c,
    fdtd::Shape3 s_Ezefr_c,
    fdtd::cacc_t* __restrict__ Ezefl_c,
    fdtd::Shape3 s_Ezefl_c,
    const fdtd::real_t* __restrict__ Hy,
    fdtd::Shape3 s_Hy,
    const fdtd::real_t* __restrict__ Ez,
    fdtd::Shape3 s_Ez,
    const fdtd::cacc_t* __restrict__ phase,
    int nzf,
    int nyf1,
    int nfreq,
    int Nx,
    int Nz,
    int Ny,
    int tff,
    int ntff)
{
    int nf = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
    int k = blockIdx.z * blockDim.z + threadIdx.z + 1;
    if (nf <= nfreq && j <= nyf1 && k <= nzf) {
        fdtd::cacc_t ph = phase[nf];
        size_t id = s_Hyefr_c.index(k,j,nf);
        if (XM & 2) Hyefr_c[id] += 0.5 * (Hy[s_Hy.index(Nx-ntff+2,k+tff,j+tff*(1-c_fby))] + Hy[s_Hy.index(Nx-ntff+1,k+tff,j+tff*(1-c_fby))]) * ph;
        if (XM & 1) Hyefl_c[id] += 0.5 * (Hy[s_Hy.index(ntff,k+tff,j+tff*(1-c_fby))] + Hy[s_Hy.index(ntff-1,k+tff,j+tff*(1-c_fby))]) * ph;
        if (XM & 2) Ezefr_c[id] += Ez[s_Ez.index(Nx-ntff+2,k+tff,j+tff*(1-c_fby))] * ph;
        if (XM & 1) Ezefl_c[id] += Ez[s_Ez.index(ntff,k+tff,j+tff*(1-c_fby))] * ph;
    }
}

template <int XM>   // MG1b: bit 0 = the -x face, bit 1 = the +x face is gathered by this launch (3 with one slab)
__global__ static void k_accum_yz_hzex(fdtd::cacc_t* __restrict__ Hzefr_c,
    fdtd::Shape3 s_Hzefr_c,
    fdtd::cacc_t* __restrict__ Hzefl_c,
    fdtd::Shape3 s_Hzefl_c,
    fdtd::cacc_t* __restrict__ Eyefr_c,
    fdtd::Shape3 s_Eyefr_c,
    fdtd::cacc_t* __restrict__ Eyefl_c,
    fdtd::Shape3 s_Eyefl_c,
    const fdtd::real_t* __restrict__ Hz,
    fdtd::Shape3 s_Hz,
    const fdtd::real_t* __restrict__ Ey,
    fdtd::Shape3 s_Ey,
    const fdtd::cacc_t* __restrict__ phase,
    int nzf1,
    int nyf,
    int nfreq,
    int Nx,
    int Nz,
    int Ny,
    int tff,
    int ntff)
{
    int nf = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
    int k = blockIdx.z * blockDim.z + threadIdx.z + 1;
    if (nf <= nfreq && j <= nyf && k <= nzf1) {
        fdtd::cacc_t ph = phase[nf];
        size_t id = s_Hzefr_c.index(k,j,nf);
        if (XM & 2) Hzefr_c[id] += 0.5 * (Hz[s_Hz.index(Nx-ntff+2,k+tff,j+tff*(1-c_fby))] + Hz[s_Hz.index(Nx-ntff+1,k+tff,j+tff*(1-c_fby))]) * ph;
        if (XM & 1) Hzefl_c[id] += 0.5 * (Hz[s_Hz.index(ntff,k+tff,j+tff*(1-c_fby))] + Hz[s_Hz.index(ntff-1,k+tff,j+tff*(1-c_fby))]) * ph;
        if (XM & 2) Eyefr_c[id] += Ey[s_Ey.index(Nx-ntff+2,k+tff,j+tff*(1-c_fby))] * ph;
        if (XM & 1) Eyefl_c[id] += Ey[s_Ey.index(ntff,k+tff,j+tff*(1-c_fby))] * ph;
    }
}

__global__ static void k_accum_xz_hzey(fdtd::cacc_t* __restrict__ Hzefu_c,
    fdtd::Shape3 s_Hzefu_c,
    fdtd::cacc_t* __restrict__ Hzefd_c,
    fdtd::Shape3 s_Hzefd_c,
    fdtd::cacc_t* __restrict__ Exefu_c,
    fdtd::Shape3 s_Exefu_c,
    fdtd::cacc_t* __restrict__ Exefd_c,
    fdtd::Shape3 s_Exefd_c,
    const fdtd::real_t* __restrict__ Hz,
    fdtd::Shape3 s_Hz,
    const fdtd::real_t* __restrict__ Ex,
    fdtd::Shape3 s_Ex,
    const fdtd::cacc_t* __restrict__ phase,
    int nxf,
    int nzf1,
    int nfreq,
    int Nz,
    int Ny,
    int tff,
    int ntff)
{
    int nf = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int k = blockIdx.y * blockDim.y + threadIdx.y + 1;
    int i = blockIdx.z * blockDim.z + threadIdx.z + 1;
    if (nf <= nfreq && k <= nzf1 && i <= nxf) {
        fdtd::cacc_t ph = phase[nf];
        size_t id = s_Hzefu_c.index(i,k,nf);
        Hzefu_c[id] += 0.5 * (Hz[s_Hz.index(i+tff*(1-c_fbx),k+tff,Ny-ntff+2)] + Hz[s_Hz.index(i+tff*(1-c_fbx),k+tff,Ny-ntff+1)]) * ph;
        Hzefd_c[id] += 0.5 * (Hz[s_Hz.index(i+tff*(1-c_fbx),k+tff,ntff)] + Hz[s_Hz.index(i+tff*(1-c_fbx),k+tff,ntff-1)]) * ph;
        Exefu_c[id] += Ex[s_Ex.index(i+tff*(1-c_fbx),k+tff,Ny-ntff+2)] * ph;
        Exefd_c[id] += Ex[s_Ex.index(i+tff*(1-c_fbx),k+tff,ntff)] * ph;
    }
}

__global__ static void k_accum_xz_hyez(fdtd::cacc_t* __restrict__ Hxefu_c,
    fdtd::Shape3 s_Hxefu_c,
    fdtd::cacc_t* __restrict__ Hxefd_c,
    fdtd::Shape3 s_Hxefd_c,
    fdtd::cacc_t* __restrict__ Ezefu_c,
    fdtd::Shape3 s_Ezefu_c,
    fdtd::cacc_t* __restrict__ Ezefd_c,
    fdtd::Shape3 s_Ezefd_c,
    const fdtd::real_t* __restrict__ Hx,
    fdtd::Shape3 s_Hx,
    const fdtd::real_t* __restrict__ Ez,
    fdtd::Shape3 s_Ez,
    const fdtd::cacc_t* __restrict__ phase,
    int nxf1,
    int nzf,
    int nfreq,
    int Nz,
    int Ny,
    int tff,
    int ntff)
{
    int nf = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int k = blockIdx.y * blockDim.y + threadIdx.y + 1;
    int i = blockIdx.z * blockDim.z + threadIdx.z + 1;
    if (nf <= nfreq && k <= nzf && i <= nxf1) {
        fdtd::cacc_t ph = phase[nf];
        size_t id = s_Hxefu_c.index(i,k,nf);
        Hxefu_c[id] += 0.5 * (Hx[s_Hx.index(i+tff*(1-c_fbx),k+tff,Ny-ntff+2)] + Hx[s_Hx.index(i+tff*(1-c_fbx),k+tff,Ny-ntff+1)]) * ph;
        Hxefd_c[id] += 0.5 * (Hx[s_Hx.index(i+tff*(1-c_fbx),k+tff,ntff)] + Hx[s_Hx.index(i+tff*(1-c_fbx),k+tff,ntff-1)]) * ph;
        Ezefu_c[id] += Ez[s_Ez.index(i+tff*(1-c_fbx),k+tff,Ny-ntff+2)] * ph;
        Ezefd_c[id] += Ez[s_Ez.index(i+tff*(1-c_fbx),k+tff,ntff)] * ph;
    }
}




// ============================
// TFSF face backup / correction kernels
// ============================
// For each TF/SF face the tangential field component whose curl stencil straddles the boundary is saved
// (backup) before the normal update, then recomputed (correct) from the saved value with the incident
// term added or subtracted, so the TF side sees total fields and the SF side scattered fields.
// The incident wave is the 1-D line along z (Exinc, Hyinc indexed by k; E along x, H along y):
//     z faces k = tfsf-1 / sff: Hy (SF side),  k = tfsf / sff: Ex (TF side)   -- from Exinc, Hyinc
//     y faces j = tfsf-1 / sfu: Hz (SF side)                                  -- from Exinc
//     x faces i = tfsf / sfr:   Ez (TF side)                                  -- from Hyinc
// LO_Y switches the low-y face (j = tfsf-1) and LO_X the low-x face (i = tfsf). false drops the face when a
// symmetry plane shifts the TF region onto the plane (the y PMC plane for LO_Y, the x PEC plane for LO_X).
template <bool LO_Y>   // compile-time switch for the low-y face (j = tfsf-1)
__global__ static void k_backup_Hz_tfsf_faces(const fdtd::real_t* __restrict__ Hz,
    fdtd::Shape3 s_Hz,
    fdtd::real_t* __restrict__ Hzdd,
    fdtd::real_t* __restrict__ Hzuu,
    int tfsf,
    int sff,
    int sfr,
    int sfu,
    int Nz,
    int Ny,
    int ia, int ib)   // MG1b: local x range ia..ib of this launch (tfsf+c_tfx .. sfr-1 cut to the slab, shifted by -i0; the backup arrays and den_hx arrive pre-offset by i0)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x + ia;
    int k = blockIdx.y * blockDim.y + threadIdx.y + tfsf;
    if (i <= ib && k <= sff) {
        if (LO_Y) Hzdd[idx2(i,k,sff)] = Hz[s_Hz.index(i,k,tfsf-1)];
        Hzuu[idx2(i,k,sff)] = Hz[s_Hz.index(i,k,sfu)];
    }
}

__global__ static void k_backup_Hy_tfsf_faces(const fdtd::real_t* __restrict__ Hy,
    fdtd::Shape3 s_Hy,
    fdtd::real_t* __restrict__ Hybb,
    fdtd::real_t* __restrict__ Hyff,
    int tfsf,
    int sff,
    int sfr,
    int sfu,
    int Nz,
    int Ny,
    int ia, int ib)   // MG1b: local x range ia..ib of this launch (tfsf+c_tfx .. sfr-1 cut to the slab, shifted by -i0; the backup arrays and den_hx arrive pre-offset by i0)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x + ia;
    int j = blockIdx.y * blockDim.y + threadIdx.y + tfsf + c_tfy;
    if (i <= ib && j <= sfu) {
        Hybb[idx2(i,j,sfu)] = Hy[s_Hy.index(i,tfsf-1,j)];
        Hyff[idx2(i,j,sfu)] = Hy[s_Hy.index(i,sff,j)];
    }
}

template <bool LO_Y>   // compile-time switch for the low-y face (j = tfsf-1)
__global__ static void k_correct_Hz_tfsf_faces(fdtd::real_t* __restrict__ Hz,
    fdtd::Shape3 s_Hz,
    const fdtd::real_t* __restrict__ Ey,
    fdtd::Shape3 s_Ey,
    const fdtd::real_t* __restrict__ Ex,
    fdtd::Shape3 s_Ex,
    const fdtd::real_t* __restrict__ den_hx,
    const fdtd::real_t* __restrict__ den_hy,
    const fdtd::real_t* __restrict__ Exinc,
    const fdtd::real_t* __restrict__ Hzdd,
    const fdtd::real_t* __restrict__ Hzuu,
    fdtd::real_t DA,
    fdtd::real_t DB,
    fdtd::real_t dz,
    int tfsf,
    int sff,
    int sfr,
    int sfu,
    int Nz,
    int Ny,
    int ia, int ib)   // MG1b: local x range ia..ib of this launch (tfsf+c_tfx .. sfr-1 cut to the slab, shifted by -i0; the backup arrays and den_hx arrive pre-offset by i0)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x + ia;
    int k = blockIdx.y * blockDim.y + threadIdx.y + tfsf;
    if (i <= ib && k <= sff) {
#ifdef FDTD_OPEN_EF32
        if (LO_Y) Hz[s_Hz.index(i,k,tfsf-1)] = OE_TFS(DA, Hzdd[idx2(i,k,sff)], DB,
            OE_SUB(Ey[s_Ey.index(i,k,tfsf-1)], Ey[s_Ey.index(i+1,k,tfsf-1)]), den_hx[i],
            OE_SUB(Ex[s_Ex.index(i,k,tfsf)], Ex[s_Ex.index(i,k,tfsf-1)]), den_hy[tfsf-1], -Exinc[k], dz);
#else
        if (LO_Y) Hz[s_Hz.index(i,k,tfsf-1)] = DA * Hzdd[idx2(i,k,sff)] + DB * (
            (Ey[s_Ey.index(i,k,tfsf-1)] - Ey[s_Ey.index(i+1,k,tfsf-1)]) * den_hx[i] +
            (Ex[s_Ex.index(i,k,tfsf)] - Ex[s_Ex.index(i,k,tfsf-1)]) * den_hy[tfsf-1] -
            Exinc[k] / dz);
#endif
#ifdef FDTD_OPEN_EF32
        Hz[s_Hz.index(i,k,sfu)] = OE_TFS(DA, Hzuu[idx2(i,k,sff)], DB,
            OE_SUB(Ey[s_Ey.index(i,k,sfu)], Ey[s_Ey.index(i+1,k,sfu)]), den_hx[i],
            OE_SUB(Ex[s_Ex.index(i,k,sfu+1)], Ex[s_Ex.index(i,k,sfu)]), den_hy[sfu], Exinc[k], dz);
#else
        Hz[s_Hz.index(i,k,sfu)] = DA * Hzuu[idx2(i,k,sff)] + DB * (
            (Ey[s_Ey.index(i,k,sfu)] - Ey[s_Ey.index(i+1,k,sfu)]) * den_hx[i] +
            (Ex[s_Ex.index(i,k,sfu+1)] - Ex[s_Ex.index(i,k,sfu)]) * den_hy[sfu] +
            Exinc[k] / dz);
#endif
    }
}

__global__ static void k_correct_Hy_tfsf_faces(fdtd::real_t* __restrict__ Hy,
    fdtd::Shape3 s_Hy,
    const fdtd::real_t* __restrict__ Ez,
    fdtd::Shape3 s_Ez,
    const fdtd::real_t* __restrict__ Ex,
    fdtd::Shape3 s_Ex,
    const fdtd::real_t* __restrict__ den_hx,
    const fdtd::real_t* __restrict__ den_hz,
    const fdtd::real_t* __restrict__ Exinc,
    const fdtd::real_t* __restrict__ Hybb,
    const fdtd::real_t* __restrict__ Hyff,
    fdtd::real_t DA,
    fdtd::real_t DB,
    fdtd::real_t dz,
    int tfsf,
    int sff,
    int sfr,
    int sfu,
    int Nz,
    int Ny,
    int ia, int ib)   // MG1b: local x range ia..ib of this launch (tfsf+c_tfx .. sfr-1 cut to the slab, shifted by -i0; the backup arrays and den_hx arrive pre-offset by i0)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x + ia;
    int j = blockIdx.y * blockDim.y + threadIdx.y + tfsf + c_tfy;
    if (i <= ib && j <= sfu) {
#ifdef FDTD_OPEN_EF32
        Hy[s_Hy.index(i,tfsf-1,j)] = OE_TFS(DA, Hybb[idx2(i,j,sfu)], DB,
            OE_SUB(Ez[s_Ez.index(i+1,tfsf-1,j)], Ez[s_Ez.index(i,tfsf-1,j)]), den_hx[i],
            OE_SUB(Ex[s_Ex.index(i,tfsf-1,j)], Ex[s_Ex.index(i,tfsf,j)]), den_hz[tfsf-1], Exinc[tfsf], dz);
#else
        Hy[s_Hy.index(i,tfsf-1,j)] = DA * Hybb[idx2(i,j,sfu)] + DB * (
            (Ez[s_Ez.index(i+1,tfsf-1,j)] - Ez[s_Ez.index(i,tfsf-1,j)]) * den_hx[i] +
            (Ex[s_Ex.index(i,tfsf-1,j)] - Ex[s_Ex.index(i,tfsf,j)]) * den_hz[tfsf-1] +
            Exinc[tfsf] / dz);
#endif
#ifdef FDTD_OPEN_EF32
        Hy[s_Hy.index(i,sff,j)] = OE_TFS(DA, Hyff[idx2(i,j,sfu)], DB,
            OE_SUB(Ez[s_Ez.index(i+1,sff,j)], Ez[s_Ez.index(i,sff,j)]), den_hx[i],
            OE_SUB(Ex[s_Ex.index(i,sff,j)], Ex[s_Ex.index(i,sff+1,j)]), den_hz[sff], -Exinc[sff], dz);
#else
        Hy[s_Hy.index(i,sff,j)] = DA * Hyff[idx2(i,j,sfu)] + DB * (
            (Ez[s_Ez.index(i+1,sff,j)] - Ez[s_Ez.index(i,sff,j)]) * den_hx[i] +
            (Ex[s_Ex.index(i,sff,j)] - Ex[s_Ex.index(i,sff+1,j)]) * den_hz[sff] -
            Exinc[sff] / dz);
#endif
    }
}

__global__ static void k_backup_Ex_tfsf_faces(const fdtd::real_t* __restrict__ Ex,
    fdtd::Shape3 s_Ex,
    fdtd::real_t* __restrict__ Exbb,
    fdtd::real_t* __restrict__ Exff,
    int tfsf,
    int sff,
    int sfr,
    int sfu,
    int Nz,
    int Ny,
    int ia, int ib)   // MG1b: local x range ia..ib of this launch (tfsf+c_tfx .. sfr-1 cut to the slab, shifted by -i0; the backup arrays and den_hx arrive pre-offset by i0)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x + ia;
    int j = blockIdx.y * blockDim.y + threadIdx.y + tfsf + c_tfy;
    if (i <= ib && j <= sfu) {
        Exbb[idx2(i,j,sfu)] = Ex[s_Ex.index(i,tfsf,j)];
        Exff[idx2(i,j,sfu)] = Ex[s_Ex.index(i,sff,j)];
    }
}

template <bool LO_X, bool HI_X>   // compile-time switches for the low-x face (i = tfsf) and the high-x face (i = sfr); MG1b: an x slab launches only the faces it owns
__global__ static void k_backup_Ez_tfsf_faces(const fdtd::real_t* __restrict__ Ez,
    fdtd::Shape3 s_Ez,
    fdtd::real_t* __restrict__ Ezll,
    fdtd::real_t* __restrict__ Ezrr,
    int tfsf,
    int sff,
    int sfr,
    int sfu,
    int Nz,
    int Ny,
    int tl, int rl)   // MG1b: the planes tfsf and sfr in this slab's local i (tfsf - i0, sfr - i0)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x + tfsf;
    int j = blockIdx.y * blockDim.y + threadIdx.y + tfsf + c_tfy;
    if (k <= sff - 1 && j <= sfu) {
        if (LO_X) Ezll[idx2(k,j,sfu)] = Ez[s_Ez.index(tl,k,j)];
        if (HI_X) Ezrr[idx2(k,j,sfu)] = Ez[s_Ez.index(rl,k,j)];
    }
}

__global__ static void k_correct_Ex_tfsf_faces(fdtd::real_t* __restrict__ Ex,
    fdtd::Shape3 s_Ex,
    const fdtd::real_t* __restrict__ Hy,
    fdtd::Shape3 s_Hy,
    const fdtd::real_t* __restrict__ Hz,
    fdtd::Shape3 s_Hz,
    fdtd::real_t ca_bg,
    fdtd::real_t cb_bg,
    const fdtd::real_t* __restrict__ den_ez,
    const fdtd::real_t* __restrict__ den_ey,
    const fdtd::real_t* __restrict__ Hyinc,
    const fdtd::real_t* __restrict__ Exbb,
    const fdtd::real_t* __restrict__ Exff,
    fdtd::real_t dz,
    int tfsf,
    int sff,
    int sfr,
    int sfu,
    int Nz,
    int Ny,
    int ia, int ib)   // MG1b: local x range ia..ib of this launch (tfsf+c_tfx .. sfr-1 cut to the slab, shifted by -i0; the backup arrays and den_hx arrive pre-offset by i0)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x + ia;
    int j = blockIdx.y * blockDim.y + threadIdx.y + tfsf + c_tfy;
    if (i <= ib && j <= sfu) {
#ifdef FDTD_OPEN_EF32
        Ex[s_Ex.index(i,tfsf,j)] = OE_TFS(ca_bg, Exbb[idx2(i,j,sfu)], cb_bg,
            OE_SUB(Hy[s_Hy.index(i,tfsf-1,j)], Hy[s_Hy.index(i,tfsf,j)]), den_ez[tfsf],
            OE_SUB(Hz[s_Hz.index(i,tfsf,j)], Hz[s_Hz.index(i,tfsf,j-1)]), den_ey[j], Hyinc[tfsf-1], dz);
#else
        Ex[s_Ex.index(i,tfsf,j)] = ca_bg * Exbb[idx2(i,j,sfu)] + cb_bg * (
            (Hy[s_Hy.index(i,tfsf-1,j)] - Hy[s_Hy.index(i,tfsf,j)]) * den_ez[tfsf] +
            (Hz[s_Hz.index(i,tfsf,j)] - Hz[s_Hz.index(i,tfsf,j-1)]) * den_ey[j] +
            Hyinc[tfsf-1] / dz);
#endif
#ifdef FDTD_OPEN_EF32
        Ex[s_Ex.index(i,sff,j)] = OE_TFS(ca_bg, Exff[idx2(i,j,sfu)], cb_bg,
            OE_SUB(Hy[s_Hy.index(i,sff-1,j)], Hy[s_Hy.index(i,sff,j)]), den_ez[sff],
            OE_SUB(Hz[s_Hz.index(i,sff,j)], Hz[s_Hz.index(i,sff,j-1)]), den_ey[j], -Hyinc[sff], dz);
#else
        Ex[s_Ex.index(i,sff,j)] = ca_bg * Exff[idx2(i,j,sfu)] + cb_bg * (
            (Hy[s_Hy.index(i,sff-1,j)] - Hy[s_Hy.index(i,sff,j)]) * den_ez[sff] +
            (Hz[s_Hz.index(i,sff,j)] - Hz[s_Hz.index(i,sff,j-1)]) * den_ey[j] -
            Hyinc[sff] / dz);
#endif
    }
}

template <bool LO_X, bool HI_X>   // compile-time switches for the low-x face (i = tfsf) and the high-x face (i = sfr); MG1b: an x slab launches only the faces it owns
__global__ static void k_correct_Ez_tfsf_faces(fdtd::real_t* __restrict__ Ez,
    fdtd::Shape3 s_Ez,
    const fdtd::real_t* __restrict__ Hy,
    fdtd::Shape3 s_Hy,
    const fdtd::real_t* __restrict__ Hx,
    fdtd::Shape3 s_Hx,
    fdtd::real_t ca_bg,
    fdtd::real_t cb_bg,
    const fdtd::real_t* __restrict__ den_ex,
    const fdtd::real_t* __restrict__ den_ey,
    const fdtd::real_t* __restrict__ Hyinc,
    const fdtd::real_t* __restrict__ Ezll,
    const fdtd::real_t* __restrict__ Ezrr,
    fdtd::real_t dx,
    int tfsf,
    int sff,
    int sfr,
    int sfu,
    int Nz,
    int Ny,
    int tl, int rl)   // MG1b: the planes tfsf and sfr in this slab's local i (tfsf - i0, sfr - i0); den_ex stays global (den_ex[tfsf], den_ex[sfr])
{
    int k = blockIdx.x * blockDim.x + threadIdx.x + tfsf;
    int j = blockIdx.y * blockDim.y + threadIdx.y + tfsf + c_tfy;
    if (k <= sff - 1 && j <= sfu) {
#ifdef FDTD_OPEN_EF32
        if (LO_X) Ez[s_Ez.index(tl,k,j)] = OE_TFS(ca_bg, Ezll[idx2(k,j,sfu)], cb_bg,
            OE_SUB(Hy[s_Hy.index(tl,k,j)], Hy[s_Hy.index(tl-1,k,j)]), den_ex[tfsf],
            OE_SUB(Hx[s_Hx.index(tl,k,j-1)], Hx[s_Hx.index(tl,k,j)]), den_ey[j], -Hyinc[k], dx);
#else
        if (LO_X) Ez[s_Ez.index(tl,k,j)] = ca_bg * Ezll[idx2(k,j,sfu)] + cb_bg * (
            (Hy[s_Hy.index(tl,k,j)] - Hy[s_Hy.index(tl-1,k,j)]) * den_ex[tfsf] +
            (Hx[s_Hx.index(tl,k,j-1)] - Hx[s_Hx.index(tl,k,j)]) * den_ey[j] -
            Hyinc[k] / dx);
#endif
#ifdef FDTD_OPEN_EF32
        if (HI_X) Ez[s_Ez.index(rl,k,j)] = OE_TFS(ca_bg, Ezrr[idx2(k,j,sfu)], cb_bg,
            OE_SUB(Hy[s_Hy.index(rl,k,j)], Hy[s_Hy.index(rl-1,k,j)]), den_ex[sfr],
            OE_SUB(Hx[s_Hx.index(rl,k,j-1)], Hx[s_Hx.index(rl,k,j)]), den_ey[j], Hyinc[k], dx);
#else
        if (HI_X) Ez[s_Ez.index(rl,k,j)] = ca_bg * Ezrr[idx2(k,j,sfu)] + cb_bg * (
            (Hy[s_Hy.index(rl,k,j)] - Hy[s_Hy.index(rl-1,k,j)]) * den_ex[sfr] +
            (Hx[s_Hx.index(rl,k,j-1)] - Hx[s_Hx.index(rl,k,j)]) * den_ey[j] +
            Hyinc[k] / dx);
#endif
    }
}


// ============================
// Incident-line update kernels
// ============================

// ---------------------------------------------------------------------------
// 1-D incident line along z (Exinc[1..Nz+1], Hyinc[1..Nz]), extended by the terminating segments
//   Exrinc/Hyrinc beyond the high-z end and Exlinc/Hylinc before the low-z end (each with its own
//   coefficient arrays). Updates with true signs:
//     Hy <- da*Hy + db*(Ex[k] - Ex[k+1])   (-curl E)_y
//     Ex <- ca*Ex + cb*(Hy[k-1] - Hy[k])   (curl H)_x
//   The elements within one half-step do not depend on each other, so one thread updates one element.
//   The two operations with a true dependency run as separate <<<1,1>>> kernels:
//     k_incident_H_tail  -- Exinc[1] reads Hyinc[1] and Hylinc[pm-1] written by this kernel
//     k_incident_E_pre   -- the step_dev increment and Hyinc[4] = pulse (the low-z drive) must precede
//                           the loop that reads Hyinc
//   Thread t is mapped onto consecutive segments (n0..n4 below).
// ---------------------------------------------------------------------------
__global__ static void k_incident_H_halfstep_par(
    fdtd::real_t* __restrict__ Hyinc,
    fdtd::real_t* __restrict__ Exinc,
    fdtd::real_t* __restrict__ Hyrinc,
    fdtd::real_t* __restrict__ Exrinc,
    fdtd::real_t* __restrict__ Hylinc,
    fdtd::real_t* __restrict__ Exlinc,
    const fdtd::real_t* __restrict__ dahyinc,
    const fdtd::real_t* __restrict__ dbhyinc,
    const fdtd::real_t* __restrict__ dahyr,
    const fdtd::real_t* __restrict__ dbhyr,
    const fdtd::real_t* __restrict__ dahyl,
    const fdtd::real_t* __restrict__ dbhyl,
    int Nz, int pm)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    const int n0 = Nz;          // Hyinc[1..Nz]
    const int n1 = pm - 2;      // Hyrinc[2..pm-1]
    const int n2 = 1;           // Hyrinc[1]
    const int n3 = pm - 2;      // Hylinc[1..pm-2]
    const int n4 = 1;           // Hylinc[pm-1]
    if (t < n0) { const int i = t + 1;
        Hyinc[i] = dahyinc[i] * Hyinc[i] + dbhyinc[i] * (Exinc[i] - Exinc[i + 1]); return; }
    t -= n0;
    if (t < n1) { const int i = t + 2;
        Hyrinc[i] = dahyr[i] * Hyrinc[i] + dbhyr[i] * (Exrinc[i] - Exrinc[i + 1]); return; }
    t -= n1;
    if (t < n2) {
        Hyrinc[1] = dahyr[1] * Hyrinc[1] + dbhyr[1] * (Exinc[Nz + 1] - Exrinc[2]); return; }
    t -= n2;
    if (t < n3) { const int i = t + 1;
        Hylinc[i] = dahyl[i] * Hylinc[i] + dbhyl[i] * (Exlinc[i] - Exlinc[i + 1]); return; }
    t -= n3;
    if (t < n4) {
        Hylinc[pm - 1] = dahyl[pm - 1] * Hylinc[pm - 1] + dbhyl[pm - 1] * (Exlinc[pm - 1] - Exinc[1]); return; }
}

__global__ static void k_incident_H_tail(
    fdtd::real_t* __restrict__ Hyinc,
    fdtd::real_t* __restrict__ Exinc,
    fdtd::real_t* __restrict__ Hylinc,
    const fdtd::real_t* __restrict__ caexinc,
    const fdtd::real_t* __restrict__ cbexinc,
    int pm)
{
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    Exinc[1] = caexinc[1] * Exinc[1] + cbexinc[1] * (Hylinc[pm - 1] - Hyinc[1]);
}

__global__ static void k_incident_E_pre(
    fdtd::real_t* __restrict__ Hyinc,
    const fdtd::real_t* __restrict__ pulse_table,
    int* __restrict__ step_dev,
    int Nz)
{
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    const int n__ = *step_dev + 1;
    *step_dev = n__;
    Hyinc[4] = pulse_table[n__];
}

__global__ static void k_incident_E_halfstep_par(
    fdtd::real_t* __restrict__ Hyinc,
    fdtd::real_t* __restrict__ Exinc,
    fdtd::real_t* __restrict__ Hyrinc,
    fdtd::real_t* __restrict__ Exrinc,
    fdtd::real_t* __restrict__ Hylinc,
    fdtd::real_t* __restrict__ Exlinc,
    const fdtd::real_t* __restrict__ caexinc,
    const fdtd::real_t* __restrict__ cbexinc,
    const fdtd::real_t* __restrict__ caexr,
    const fdtd::real_t* __restrict__ cbexr,
    const fdtd::real_t* __restrict__ caexl,
    const fdtd::real_t* __restrict__ cbexl,
    int Nz, int pm)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    const int n0 = Nz - 1;      // Exinc[2..Nz]
    const int n1 = pm - 2;      // Exrinc[2..pm-1]
    const int n2 = 1;           // Exinc[Nz+1]
    const int n3 = pm - 2;      // Exlinc[2..pm-1]
    if (t < n0) { const int i = t + 2;
        Exinc[i] = caexinc[i] * Exinc[i] + cbexinc[i] * (Hyinc[i - 1] - Hyinc[i]); return; }
    t -= n0;
    if (t < n1) { const int i = t + 2;
        Exrinc[i] = caexr[i] * Exrinc[i] + cbexr[i] * (Hyrinc[i - 1] - Hyrinc[i]); return; }
    t -= n1;
    if (t < n2) {
        Exinc[Nz + 1] = caexinc[Nz + 1] * Exinc[Nz + 1] + cbexinc[Nz + 1] * (Hyinc[Nz] - Hyrinc[1]); return; }
    t -= n2;
    if (t < n3) { const int i = t + 2;
        Exlinc[i] = caexl[i] * Exlinc[i] + cbexl[i] * (Hylinc[i - 1] - Hylinc[i]); return; }
}

// Deterministic version. Each block writes its partial to part[blockIdx.x] (no atomicAdd), then ONE
// thread adds the partials in index order. The summation order is therefore fixed, and
// probe_timeseries.csv is reproducible run to run. gridDim.x must be <= the size of part.
static __global__ void k_sumsq_partial(const fdtd::real_t* __restrict__ a, size_t n, fdtd::acc_t* __restrict__ part) {
    size_t t = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    double loc = 0.0;
    for (; t < n; t += stride) { double v = a[t]; loc += v * v; }
    __shared__ double sh[256];
    sh[threadIdx.x] = loc;
    __syncthreads();
    for (int st = blockDim.x >> 1; st > 0; st >>= 1) {
        if (threadIdx.x < st) sh[threadIdx.x] += sh[threadIdx.x + st];
        __syncthreads();
    }
    if (threadIdx.x == 0) part[blockIdx.x] = sh[0];
}
static __global__ void k_sum_fixed_order(const fdtd::acc_t* __restrict__ part, int nb, fdtd::acc_t* out) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    double s = 0.0;
    for (int b = 0; b < nb; ++b) s += part[b];
    *out += s;
}
// out points into the same acc_t probe buffer, hence the same type.
static __global__ void k_pick_one(const fdtd::real_t* __restrict__ a, size_t idx, fdtd::acc_t* out) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *out = (fdtd::acc_t)a[idx];
}

// Type-agnostic: the pointer is only forwarded to cudaMemAdvise (which takes const void*), and
// nbytes is passed explicitly, so there is no sizeof pitfall.
static void set_managed_advise(const void* p, size_t nbytes, int dev, bool read_mostly=false) {
    CUDA_HINT(cudaMemAdvise(p, nbytes, cudaMemAdviseSetPreferredLocation, dev));
    CUDA_HINT(cudaMemAdvise(p, nbytes, cudaMemAdviseSetAccessedBy, cudaCpuDeviceId));
    CUDA_HINT(cudaMemAdvise(p, nbytes, cudaMemAdviseSetAccessedBy, dev));
    if (read_mostly) {
        CUDA_HINT(cudaMemAdvise(p, nbytes, cudaMemAdviseSetReadMostly, dev));
    }
}


// =============================================================================
// MG3: several GPUs of one node (FDTD_OPEN_DEVICES=N, default 1). Device index q (CUDA id q) hosts x slab q; the
// slab count must equal N (FDTD_OPEN_DOMAINS unset -> N slabs, or FDTD_OPEN_SPLIT with N-1 planes). Everything a
// slab's kernels touch lives on its device:
//   - its field / material / psi / Q / Drude-list / TF-SF-backup arrays (allocated under MgDevScope(dev)),
//   - one copy per device of the 1-D incident line (state + coefficients), of the CPML coefficient and den_* arrays,
//     of the pulse table, step counter and monitor phase table (struct MgDev; device index 0 keeps the Simulation's
//     own arrays, the others get device copies made after the promote() calls), and every __constant__ symbol,
//   - the 1-D incident kernels and k_phase_step run on EVERY device each step (deterministic, a few hundred threads),
//     so every device holds the same incident line and phase table; the incident-line DFT runs on device 0 only.
// Streams: one compute stream (device 0: Engine::stream) and one copy stream per device. A halo plane (contiguous:
// x is the slowest index) is copied by a peer copy issued on the RECEIVING device's copy stream after a
// cudaStreamWaitEvent on the event the sender recorded right after the launches that completed the plane; the
// receiver's compute stream waits for the copy before the kernel that reads the ghost plane, and the sender's
// compute stream waits for it (next step) before the kernels that overwrite the source plane. With overlap on
// (FDTD_OPEN_MG_OVERLAP=1, default) the H half step of a slab with a neighbour above computes plane Nx first
// (Hx, Hz + TF/SF correction, Hy + correction, PMC mirror, restricted to that plane), records the event, then the
// rest; the E half step of a slab with a neighbour below computes plane 1 of Ez / Ey (plus the whole Drude lists,
// which cannot be cut by plane) first. The restriction to an x range is done host-side by moving every x-indexed
// pointer / view by s planes and shifting every x threshold by s (the MG1b pre-shift, one more time), so the kernels
// are the MG1b kernels, SASS for SASS.
// Monitors: every slab accumulates into full-size replicas of the running-DFT accumulators on its own device (main
// box, QSCA2 outer box, volume monitor); each element is written by exactly one slab, so after the last step the
// slab's ranges are copied into device 0's accumulators before the host readback (an exact copy). The chunked GEMM
// keeps ONE GEMM on device 0: every slab gathers into its own device's S (same layout, its own p ranges) and at
// every chunk flush the other devices' slices are copied into device 0's S before the GEMM (doc 108 section 4).
// Refused with N > 1: DPW (FDTD_INCIDENT_DIR), FDTD_SYM_X, FDTD_RERUN_AT (as MG1b), fewer visible devices than N,
// FDTD_OPEN_DOMAINS != N, canAccessPeer = 0 between exchanging devices. CUDA-graph capture across the devices is
// opt-in (FDTD_OPEN_MG_GRAPH=1); by default FDTD_GRAPH=1 with N > 1 issues the step launches directly.
// Reverse-test hooks: FDTD_OPEN_MG_BUG=skip_h_halo|local_i (MG1b) | no_wait (drops the cudaStreamWaitEvent before
// every halo copy and the consuming kernel's wait on the copy).
// =============================================================================
struct MgDev {
    int id = 0;                                        // CUDA device id
    int scope = -1;                                    // id for MgDevScope (-1 with one device: never switch)
    cudaStream_t stream = nullptr, cstream = nullptr;  // compute stream (device 0: Engine::stream), halo-copy stream
    // events (cudaEventDisableTiming)
    cudaEvent_t ev_Hb{}, ev_Eb{};                      // boundary plane of H (plane Nx) / E (plane 1) computed (sender side)
    cudaEvent_t ev_Hh{}, ev_Eh{};                      // H halo / E halo copy INTO this device landed (receiver's cstream)
    cudaEvent_t ev_join{};                             // capture join / timing join
    cudaEvent_t ev_gat{}, ev_sfree{};                  // chunked GEMM: this device's gather done / its S slices copied to device 0 (ev_sfree: device 0's context)
    cudaEvent_t ev_prb{}, ev_prb2{};                   // probe: partials done (device q) / partials taken (device 0; device 0's context)
    // per-device replicas (device index 0: the Simulation's own pointers)
    fdtd::real_t *Exinc = nullptr, *Hyinc = nullptr, *Exlinc = nullptr, *Exrinc = nullptr, *Hylinc = nullptr, *Hyrinc = nullptr;
    fdtd::real_t *caexinc = nullptr, *cbexinc = nullptr, *dahyinc = nullptr, *dbhyinc = nullptr;
    fdtd::real_t *caexl = nullptr, *cbexl = nullptr, *caexr = nullptr, *cbexr = nullptr;
    fdtd::real_t *dahyl = nullptr, *dbhyl = nullptr, *dahyr = nullptr, *dbhyr = nullptr;
    fdtd::real_t *pulse_table = nullptr; int* step_dev = nullptr;
    fdtd::real_t *be_x_1 = nullptr, *be_x_2 = nullptr, *be_z_1 = nullptr, *be_z_2 = nullptr, *be_y_1 = nullptr, *be_y_2 = nullptr;
    fdtd::real_t *bh_x_1 = nullptr, *bh_x_2 = nullptr, *bh_z_1 = nullptr, *bh_z_2 = nullptr, *bh_y_1 = nullptr, *bh_y_2 = nullptr;
    fdtd::real_t *ce_x_1 = nullptr, *ce_x_2 = nullptr, *ce_z_1 = nullptr, *ce_z_2 = nullptr, *ce_y_1 = nullptr, *ce_y_2 = nullptr;
    fdtd::real_t *ch_x_1 = nullptr, *ch_x_2 = nullptr, *ch_z_1 = nullptr, *ch_z_2 = nullptr, *ch_y_1 = nullptr, *ch_y_2 = nullptr;
    fdtd::real_t *den_ex = nullptr, *den_ez = nullptr, *den_ey = nullptr, *den_hx = nullptr, *den_hz = nullptr, *den_hy = nullptr;
    fdtd::cacc_t *phase = nullptr, *wstep = nullptr, *snc = nullptr;
    double* d_part = nullptr;                          // probe: 256 per-block partial sums
};
struct MgCtx {
    int ndev = 1; bool multi = false;
    std::vector<MgDev> dev;                            // one per device index q
    bool overlap = true;                               // FDTD_OPEN_MG_OVERLAP (default 1)
    bool copy_uva = false;                             // FDTD_OPEN_MG_COPY=uva (default peer)
    bool graph_capture = false;                        // FDTD_OPEN_MG_GRAPH=1: capture a multi-device graph (FDTD_GRAPH=1 only)
    bool scopy_step = false;                           // FDTD_OPEN_MG_SCOPY=step: chunked S slices copied per step on the copy stream (flush: at the chunk end)
    bool scopy_auto = true;                            // default: step on grids >= 8 M cells, flush below (set from the grid; env overrides)
    bool capturing = false;                            // inside a CUDA-graph capture: no cross-step event waits, UVA copies
    bool bug_no_wait = false;                          // FDTD_OPEN_MG_BUG=no_wait
    bool timing = false;                               // FDTD_TIMING=1: join the devices before the group-timing marks
    std::vector<int> peer_ok;                          // ndev x ndev canAccessPeer matrix
    std::vector<std::pair<int, void*>> owned;          // (device id, pointer) of the replicas allocated here
    ~MgCtx() {
        for (auto& o : owned) { int prev = 0; bool sw = false;
            if (cudaGetDevice(&prev) == cudaSuccess && prev != o.first) sw = (cudaSetDevice(o.first) == cudaSuccess);
            (void)cudaFree(o.second); if (sw) (void)cudaSetDevice(prev); }
        if (multi) for (size_t q = 0; q < dev.size(); ++q) {   // device 0's compute stream is Engine::stream (owned there)
            MgDev& V = dev[q];
            (void)cudaEventDestroy(V.ev_Hb); (void)cudaEventDestroy(V.ev_Eb); (void)cudaEventDestroy(V.ev_Hh); (void)cudaEventDestroy(V.ev_Eh);
            (void)cudaEventDestroy(V.ev_join); (void)cudaEventDestroy(V.ev_gat); (void)cudaEventDestroy(V.ev_sfree);
            (void)cudaEventDestroy(V.ev_prb); (void)cudaEventDestroy(V.ev_prb2);
            (void)cudaStreamDestroy(V.cstream);
            if (q > 0) (void)cudaStreamDestroy(V.stream);
        }
    }
    // Zero-filled device allocation on device index q, owned by this context.
    template <class T> T* alloc(int q, size_t n) {
        MgDevScope sc(dev[q].scope);
        void* p = nullptr; CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T))); CUDA_CHECK(cudaMemset(p, 0, std::max<size_t>(n, 1) * sizeof(T)));
        owned.emplace_back(dev[q].id, p); return static_cast<T*>(p);
    }
    // Copy of a device / managed array (n elements) on device index q.
    template <class T> T* dup(int q, const T* src, size_t n) {
        T* p = alloc<T>(q, n); if (n) CUDA_CHECK(cudaMemcpy(p, src, n * sizeof(T), cudaMemcpyDefault)); return p;
    }
    // Contiguous copy between devices (a halo plane): same device -> D2D (MG1b); other device -> cudaMemcpyPeerAsync,
    // or cudaMemcpyAsync with cudaMemcpyDefault under FDTD_OPEN_MG_COPY=uva and during graph capture.
    void copy_1d(void* dst, int dq, const void* src, int sq, size_t bytes, cudaStream_t s) const {
        if (dev[dq].id == dev[sq].id) { CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, s)); return; }
        if (copy_uva || capturing) { CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDefault, s)); return; }
        CUDA_CHECK(cudaMemcpyPeerAsync(dst, dev[dq].id, src, dev[sq].id, bytes, s));
    }
    // Strided copy (h rows of w bytes) between devices: cudaMemcpy3DPeerAsync with a 2-D extent, or cudaMemcpy2DAsync
    // with cudaMemcpyDefault (uva / capture / same device).
    void copy_2d(void* dst, size_t dpitch, int dq, const void* src, size_t spitch, int sq, size_t w, size_t h, cudaStream_t s) const {
        if (h == 0 || w == 0) return;
        if (dev[dq].id == dev[sq].id || copy_uva || capturing) {
            CUDA_CHECK(cudaMemcpy2DAsync(dst, dpitch, src, spitch, w, h, dev[dq].id == dev[sq].id ? cudaMemcpyDeviceToDevice : cudaMemcpyDefault, s)); return; }
        cudaMemcpy3DPeerParms pp{};
        pp.srcDevice = dev[sq].id; pp.dstDevice = dev[dq].id;
        pp.srcPtr = make_cudaPitchedPtr(const_cast<void*>(src), spitch, w, h);
        pp.dstPtr = make_cudaPitchedPtr(dst, dpitch, w, h);
        pp.extent = make_cudaExtent(w, h, 1);
        CUDA_CHECK(cudaMemcpy3DPeerAsync(&pp, s));
    }
    // Every device's compute and copy stream (the MG1b cudaStreamSynchronize(stream)) / every device (cudaDeviceSynchronize).
    void sync_streams() const { for (const MgDev& V : dev) { CUDA_CHECK(cudaStreamSynchronize(V.stream)); if (multi) CUDA_CHECK(cudaStreamSynchronize(V.cstream)); } }
    void sync_devices() const { for (const MgDev& V : dev) { MgDevScope sc(V.scope); CUDA_CHECK(cudaDeviceSynchronize()); } }
    // stream s (device 0) waits for every other device's compute stream and halo copies (timing / capture join).
    void join_into(cudaStream_t s) const {
        if (!multi) return;
        for (size_t q = 1; q < dev.size(); ++q) {
            CUDA_CHECK(cudaEventRecord(dev[q].ev_join, dev[q].stream)); CUDA_CHECK(cudaStreamWaitEvent(s, dev[q].ev_join, 0));
            CUDA_CHECK(cudaStreamWaitEvent(s, dev[q].ev_Hh, 0)); CUDA_CHECK(cudaStreamWaitEvent(s, dev[q].ev_Eh, 0));
        }
        CUDA_CHECK(cudaStreamWaitEvent(s, dev[0].ev_Hh, 0)); CUDA_CHECK(cudaStreamWaitEvent(s, dev[0].ev_Eh, 0));
    }
};

// ============================
// Main driver
// ============================

// fdtd_main does the work; the real main only turns exceptions into an exit code. A failing
// CUDA_CHECK still prints a message and exits non-zero, but the error is catchable, so a binding
// layer can turn it into a Python exception.
// ===========================================================================
// Volume monitor: DFT of the three E components over an arbitrary box.
//
// Two uses, two kinds of check:
//   A. Region set to the +z face of the flux box (one layer): the Ex accumulator must be bit-identical
//      to Exeff_c. This checks the mechanism: one type really covers surfaces and computes the
//      same thing.
//   B. Region set to the bounding box of the scatterer with the Drude mask: gives the absorbed
//      power, compared with the flux-box ABSX. This checks the physics via an independent path.
//
// Keep A and B separate: a failure of A is a code bug, a gap in B may just be discretization.
// ===========================================================================
// ---------------------------------------------------------------------------
// MG1b: one x slab's share of a flux-box launch set (main box and QSCA2 box; open_domain.hpp has the plan).
// The accumulators stay global; a slab writes the face indices a whose field plane a + tff*(1-c_fbx) it owns and,
// on the +-x faces, the face it owns (both H planes of the two-cell average lie in that slab by the split rule).
// With one slab: a0 = 0, na = nxf, naf = nxf1, xmask = 3 and the launch grids equal Engine::build's gXY1..gYZ2.
// ---------------------------------------------------------------------------
struct DomAcc {
    fdtd::View3<fdtd::real_t> v_Hx, v_Hz, v_Hy, v_Ex, v_Ez, v_Ey;   // the slab's field arrays (slab-local x index)
    int i0 = 0, Nxd = 0;          // owned global x planes i0+1 .. i0+Nxd
    int a0 = 0, na = 0;           // face index a on the nxf faces: a = a0+1 .. a0+na (field plane a + tff*(1-c_fbx))
    int a0f = 0, naf = 0;         // the same on the nxf1 faces
    int xmask = 3;                // bit 0: owns the -x face (planes ntff-1, ntff); bit 1: the +x face (Nx-ntff+1, Nx-ntff+2)
    dim3 gXY1{}, gXY2{}, gYZ1{}, gYZ2{};   // launch grids of the four x-extent face kernels for this slab
    // MG3: the device hosting this slab (index q into the per-device tables; scope = id for MgDevScope, -1 with one
    // device), its compute stream and that device's phase table / step counter. One device: q = 0, scope = -1,
    // stream = the monitor stream, phase / step_dev = the monitor's own.
    int q = 0, scope = -1;
    cudaStream_t stream = nullptr;
    fdtd::cacc_t* phase = nullptr;
    const int* step_dev = nullptr;
};
// MG3: the 24 flux-box accumulators of one device as an array of views, in launch-group order (the table of
// Monitor::build_buffers): group 0 XY1 (nxf x nyf1): Hyeff Hyefb Exeff Exefb; 1 XY2 (nxf1 x nyf): Hxeff Hxefb Eyeff
// Eyefb; 2 XZ1 (nzf x nyf1, +-x faces): Hyefr Hyefl Ezefr Ezefl; 3 XZ2 (nzf1 x nyf, +-x faces): Hzefr Hzefl Eyefr Eyefl;
// 4 YZ1 (nxf x nzf1): Hzefu Hzefd Exefu Exefd; 5 YZ2 (nxf1 x nzf): Hxefu Hxefd Ezefu Ezefd. rep[0] holds device 0's
// (the original) arrays, rep[q] the zero-filled replicas on device q; every launch of a slab uses rep[D.q].
struct AccSet { fdtd::View3<fdtd::cacc_t> v[24]; };
enum { A_Hyeff = 0, A_Hyefb, A_Exeff, A_Exefb, A_Hxeff, A_Hxefb, A_Eyeff, A_Eyefb,
       A_Hyefr, A_Hyefl, A_Ezefr, A_Ezefl, A_Hzefr, A_Hzefl, A_Eyefr, A_Eyefl,
       A_Hzefu, A_Hzefd, A_Exefu, A_Exefd, A_Hxefu, A_Hxefd, A_Ezefu, A_Ezefd };
struct AccExt { int nxf, nxf1, nzf, nzf1, nyf, nyf1, nfreq; };
static void acc_extents(int k, const AccExt& e, int& A, int& B) {   // first-index bound A and second-index bound B of accumulator k
    switch (k / 4) { case 0: A = e.nxf; B = e.nyf1; break; case 1: A = e.nxf1; B = e.nyf; break; case 2: A = e.nzf; B = e.nyf1; break;
                     case 3: A = e.nzf1; B = e.nyf; break; case 4: A = e.nxf; B = e.nzf1; break; default: A = e.nxf1; B = e.nzf; break; }
}
static AccSet acc_replica(MgCtx& mg, int q, const AccSet& base, const AccExt& e) {   // zero-filled replicas on device index q
    AccSet r;
    for (int k = 0; k < 24; ++k) {
        int A = 0, B = 0; acc_extents(k, e, A, B);
        fdtd::cacc_t* p = mg.alloc<fdtd::cacc_t>(q, (size_t)(A + 1) * (size_t)(B + 1) * (size_t)(e.nfreq + 1));
        r.v[k] = fdtd::view3<fdtd::cacc_t>(p, base.v[k].d2, base.v[k].d3);
    }
    return r;
}
// After the last step: copy every element a slab wrote on its device's replica into device 0's arrays. The x-extent
// groups (0, 1, 4, 5) by whole planes of the first index a (a0+1 .. a0+na, or a0f / naf for the nxf1 groups), the +-x
// face groups (2, 3) as whole arrays from the owner (samples 0 and 2 = +x face, xmask bit 1; 1 and 3 = -x face, bit 0).
// Each element belongs to exactly one slab (MG1b), so the merge is a copy and the result equals the one-GPU arrays.
static void acc_merge(const std::vector<AccSet>& rep, const std::vector<DomAcc>& dom, const AccExt& e) {
    for (const DomAcc& D : dom) {
        if (D.q == 0) continue;
        for (int k = 0; k < 24; ++k) {
            int A = 0, B = 0; acc_extents(k, e, A, B);
            const size_t plane = (size_t)(B + 1) * (size_t)(e.nfreq + 1);
            const int g = k / 4; size_t p0 = 0, np = 0;
            if (g == 2 || g == 3) { const bool plus = (k % 4 == 0 || k % 4 == 2); if (!(D.xmask & (plus ? 2 : 1))) continue; p0 = 0; np = (size_t)A + 1; }
            else if (g == 1 || g == 5) { p0 = (size_t)D.a0f + 1; np = (size_t)D.naf; }
            else { p0 = (size_t)D.a0 + 1; np = (size_t)D.na; }
            if (!np) continue;
            CUDA_CHECK(cudaMemcpy(rep[0].v[k].p + p0 * plane, rep[D.q].v[k].p + p0 * plane, np * plane * sizeof(fdtd::cacc_t), cudaMemcpyDefault));
        }
    }
}
// The face kernels keep their single-domain bodies (a = the launch-local face index, as with one slab): the host moves
// the pointers instead, by whole planes of the first index (idx3: slowest index, so a plane is one contiguous block).
// Field arrays: (a0 - i0) x planes on the x-extent faces, -i0 on the +-x faces; the (a, b, nf) accumulators: a0 planes.
// Every shift is 0 with one slab, so the kernels then see exactly the single-domain pointers.
template <class T>
static fdtd::View3<T> shift_x(fdtd::View3<T> v, long planes) { v.p += planes * (long)v.index(1, 0, 0); return v; }
// The +-x face kernels take the owned faces as the template argument XM (compile-time, no per-thread test): launch
// the instantiation of this slab's xmask (nothing when it owns neither face).
#define FDTD_LAUNCH_XM(xmask, kern, grid, blk, strm, ...) do { switch (xmask) { \
    case 1: kern<1><<<grid, blk, 0, strm>>>(__VA_ARGS__); break; \
    case 2: kern<2><<<grid, blk, 0, strm>>>(__VA_ARGS__); break; \
    case 3: kern<3><<<grid, blk, 0, strm>>>(__VA_ARGS__); break; \
    default: break; } } while (0)
static void plan_dom_acc(std::vector<DomAcc>& dom, int Nx, int nxf, int nxf1, int nyf, int nyf1, int nzf, int nzf1,
                         int tff, int ntff, int nfreq, dim3 b) {
    const int toff = tff * (1 - g_sym_x);   // host value of tff*(1-c_fbx)
    for (DomAcc& D : dom) {
        auto rng = [&](int ntot, int& a0, int& na) {
            const int alo = std::max(1, D.i0 + 1 - toff), ahi = std::min(ntot, D.i0 + D.Nxd - toff);
            a0 = alo - 1; na = std::max(0, ahi - alo + 1);
        };
        rng(nxf, D.a0, D.na); rng(nxf1, D.a0f, D.naf);
        const bool lo = (ntff - 1 >= D.i0 + 1) && (ntff <= D.i0 + D.Nxd);
        const bool hi = (Nx - ntff + 1 >= D.i0 + 1) && (Nx - ntff + 2 <= D.i0 + D.Nxd);
        D.xmask = (lo ? 1 : 0) | (hi ? 2 : 0);
        D.gXY1 = dim3((nfreq + b.x - 1)/b.x, (nyf1 + b.y - 1)/b.y, (D.na + b.z - 1)/b.z);
        D.gXY2 = dim3((nfreq + b.x - 1)/b.x, (nyf + b.y - 1)/b.y, (D.naf + b.z - 1)/b.z);
        D.gYZ1 = dim3((nfreq + b.x - 1)/b.x, (nzf1 + b.y - 1)/b.y, (D.na + b.z - 1)/b.z);
        D.gYZ2 = dim3((nfreq + b.x - 1)/b.x, (nzf + b.y - 1)/b.y, (D.naf + b.z - 1)/b.z);
    }
}

struct VolumeDftMonitor {
    cudaStream_t stream = nullptr;   // set by the monitor backend
    bool enabled = false;
    fdtd::Region region;
    bool drude_only = false;
    int  nfreq = 0;

    fdtd::DeviceBuffer<fdtd::cacc_t> bufEx, bufEz, bufEy;
    // MG1b: one entry per x slab (one with a single domain): its field / material arrays and its share of the flat
    // cell range c (x slowest, so a slab's cells are one contiguous c range).
    struct Dom {
        const fdtd::real_t *Ex = nullptr, *Ez = nullptr, *Ey = nullptr;
        fdtd::Shape3 sEx, sEz, sEy;
        const unsigned char *matEx = nullptr, *matEz = nullptr, *matEy = nullptr;
        fdtd::Shape3 sMatEx, sMatEz, sMatEy;
        int i0 = 0, Nxd = 0;      // owned global x planes i0+1 .. i0+Nxd
        int c_off = 0, nc = 0;    // flat cells c_off .. c_off+nc-1 of the region lie in this slab
        int i0_l = 0;             // the region's first x index in this slab's local i (region.i0 with one slab)
        dim3 grid;
        // MG3: the slab's device (index q, MgDevScope id), compute stream and that device's phase table (one device:
        // q = 0, scope = -1, stream / phase = the monitor's)
        int q = 0, scope = -1; cudaStream_t stream = nullptr; const fdtd::cacc_t* phase = nullptr;
    };
    std::vector<Dom> dom;
    const fdtd::cacc_t* phase = nullptr;
    dim3 block;
    // MG3: per-device accumulator replicas (rep?[0] = buf?.data(); rep?[q] = zero-filled on device q), merged by mg_merge()
    std::vector<fdtd::cacc_t*> repEx, repEz, repEy;
    void mg_replicate(MgCtx& mg) {
        repEx.assign(1, bufEx.data()); repEz.assign(1, bufEz.data()); repEy.assign(1, bufEy.data());
        const size_t n = cells() * (size_t)(nfreq + 1);
        for (int q = 1; q < mg.ndev; ++q) { repEx.push_back(mg.alloc<fdtd::cacc_t>(q, n)); repEz.push_back(mg.alloc<fdtd::cacc_t>(q, n)); repEy.push_back(mg.alloc<fdtd::cacc_t>(q, n)); }
    }
    void mg_merge() {   // each slab's c range (rows of nfreq+1) from its replica into device 0's buffers
        if (!enabled || repEx.size() <= 1) return;
        for (const Dom& D : dom) {
            if (D.q == 0 || D.nc == 0) continue;
            const size_t off = (size_t)D.c_off * (size_t)(nfreq + 1), nb = (size_t)D.nc * (size_t)(nfreq + 1) * sizeof(fdtd::cacc_t);
            CUDA_CHECK(cudaMemcpy(repEx[0] + off, repEx[D.q] + off, nb, cudaMemcpyDefault));
            CUDA_CHECK(cudaMemcpy(repEz[0] + off, repEz[D.q] + off, nb, cudaMemcpyDefault));
            CUDA_CHECK(cudaMemcpy(repEy[0] + off, repEy[D.q] + off, nb, cudaMemcpyDefault));
        }
    }

    size_t cells() const { return region.count(); }
    size_t bytes_per_component() const { return cells() * (size_t)(nfreq + 1) * sizeof(fdtd::cacc_t); }

    void setup() {
        if (!enabled) return;
        const size_t n = cells() * (size_t)(nfreq + 1);
        bufEx = fdtd::make_device<fdtd::cacc_t>(n);
        bufEz = fdtd::make_device<fdtd::cacc_t>(n);
        bufEy = fdtd::make_device<fdtd::cacc_t>(n);
        block = dim3(16, 16);
        for (Dom& D : dom) {   // the slab's x range of the region -> its c range (one slab: c = 0 .. cells-1)
            const int ilo = std::max(region.i0, D.i0 + 1), ihi = std::min(region.i1, D.i0 + D.Nxd);
            D.c_off = (ilo - region.i0) * region.nk() * region.nj();
            D.nc    = (ihi >= ilo) ? (ihi - ilo + 1) * region.nk() * region.nj() : 0;
            D.i0_l  = ilo - D.i0;   // the kernel's i = i0_l + (local cell index / (nk*nj)) is the slab-local x index
            D.grid  = dim3((unsigned)((nfreq + 15) / 16), (unsigned)((D.nc + 15) / 16));
        }
        std::printf("Volume monitor: region i[%d..%d] k[%d..%d] j[%d..%d] = %zu cells, "
                    "%s, %.1f MB x3\n",
                    region.i0, region.i1, region.k0, region.k1, region.j0, region.j1,
                    cells(), region.is_surface() ? "surface" : (region.is_volume() ? "volume" : "line"),
                    bytes_per_component() / 1048576.0);
    }

    void accumulate() {
        if (!enabled) return;
        const int nk = region.nk(), nj = region.nj();
        // The kernel runs over the launch's own cells c = 0 .. nc-1: the accumulator pointer starts at the slab's first
        // cell (c_off rows of nfreq+1) and i0_l is the region's first x index in the slab's local i. One slab: c_off = 0,
        // i0_l = region.i0, nc = ni*nk*nj -- the single-domain launch.
        // MG3: on the slab's device (its stream, its device's phase table, its replica of the accumulators); one device:
        // stream / phase / bufE? of this monitor.
        const bool per_dev = !repEx.empty();
        for (const Dom& D : dom) {
            if (D.nc == 0) continue;
            const size_t coff = (size_t)D.c_off * (size_t)(nfreq + 1);
            MgDevScope sc(D.scope);
            cudaStream_t st = per_dev ? D.stream : stream;
            const fdtd::cacc_t* ph = per_dev ? D.phase : phase;
            fdtd::cacc_t* aEx = per_dev ? repEx[D.q] : bufEx.data();
            fdtd::cacc_t* aEz = per_dev ? repEz[D.q] : bufEz.data();
            fdtd::cacc_t* aEy = per_dev ? repEy[D.q] : bufEy.data();
            k_accum_volume<<<D.grid, block, 0, st>>>(aEx + coff, D.Ex, D.sEx, D.matEx, D.sMatEx, ph,
                D.i0_l, region.k0, region.j0, D.nc, nk, nj, nfreq, drude_only ? 1 : 0);
            k_accum_volume<<<D.grid, block, 0, st>>>(aEz + coff, D.Ez, D.sEz, D.matEz, D.sMatEz, ph,
                D.i0_l, region.k0, region.j0, D.nc, nk, nj, nfreq, drude_only ? 1 : 0);
            k_accum_volume<<<D.grid, block, 0, st>>>(aEy + coff, D.Ey, D.sEy, D.matEy, D.sMatEy, ph,
                D.i0_l, region.k0, region.j0, D.nc, nk, nj, nfreq, drude_only ? 1 : 0);
        }
    }
};

// ===========================================================================
// RegionDft (--design): the running DFT of Ex, Ez, Ey over one index box at the K design frequencies (a subset of
// the monitor table), one device, one slab. Accumulators cacc_t (double complex in both builds), layout
// (sample c, q) with q fastest, c in (i, k, j) order. Written to the region's file at the end of the run.
// ===========================================================================
struct RegionDft {
    fdtd::design::Region region;
    int K = 0;
    std::vector<int32_t> nf;             // 1-based monitor table indices of the K frequencies
    fdtd::DeviceBuffer<int> buf_sel;     // the same on the device
    fdtd::DeviceBuffer<fdtd::cacc_t> bufEx, bufEz, bufEy;
    const fdtd::real_t *Ex = nullptr, *Ez = nullptr, *Ey = nullptr;
    fdtd::Shape3 sEx, sEz, sEy;
    dim3 grid, block;
    size_t cells() const { return region.count(); }
    void setup() {
        const size_t n = cells() * (size_t)K;
        if (cells() > 2000000u) throw std::runtime_error("--design: a region of more than 2,000,000 samples per component is not supported in this version");
        bufEx = fdtd::make_device<fdtd::cacc_t>(n); bufEz = fdtd::make_device<fdtd::cacc_t>(n); bufEy = fdtd::make_device<fdtd::cacc_t>(n);
        CUDA_CHECK(cudaMemset(bufEx.data(), 0, n * sizeof(fdtd::cacc_t)));
        CUDA_CHECK(cudaMemset(bufEz.data(), 0, n * sizeof(fdtd::cacc_t)));
        CUDA_CHECK(cudaMemset(bufEy.data(), 0, n * sizeof(fdtd::cacc_t)));
        buf_sel = fdtd::make_device<int>((size_t)K);
        std::vector<int> h(nf.begin(), nf.end());
        CUDA_CHECK(cudaMemcpy(buf_sel.data(), h.data(), (size_t)K * sizeof(int), cudaMemcpyHostToDevice));
        block = dim3(8, 32);
        grid = dim3((unsigned)((K + 7) / 8), (unsigned)((cells() + 31) / 32));
        std::printf("[DESIGN] region \"%s\": i[%d..%d] k[%d..%d] j[%d..%d] = %zu samples per component, %d frequencies, %.1f MB x3\n",
                    region.name.c_str(), region.i0, region.i1, region.k0, region.k1, region.j0, region.j1, cells(), K,
                    cells() * (size_t)K * sizeof(fdtd::cacc_t) / 1048576.0);
    }
    void accumulate(const fdtd::cacc_t* phase, cudaStream_t st) {
        const int nc = (int)cells(), nk = region.nk(), nj = region.nj();
        k_accum_region<<<grid, block, 0, st>>>(bufEx.data(), Ex, sEx, phase, buf_sel.data(), region.i0, region.k0, region.j0, nc, nk, nj, K);
        k_accum_region<<<grid, block, 0, st>>>(bufEz.data(), Ez, sEz, phase, buf_sel.data(), region.i0, region.k0, region.j0, nc, nk, nj, K);
        k_accum_region<<<grid, block, 0, st>>>(bufEy.data(), Ey, sEy, phase, buf_sel.data(), region.i0, region.k0, region.j0, nc, nk, nj, K);
    }
};

// ===========================================================================
// Running DFT of the flux box, wrapped in a backend object (RunningDftFluxBox below).
//
// The caller only sees monitors.accumulate(n, pulse), so the backend can be swapped (e.g. for the
// chunked GEMM backend further down) without touching the time loop. Wrapping the kernels must not
// change the launch order or arguments, so the result is bit-identical to calling them directly.
//
// Members are public and assigned one by one in fdtd_main: the state still lives in fdtd_main's
// locals, and a constructor would need some forty positional arguments, which is far easier to get wrong.
// ===========================================================================

// ---------------------------------------------------------------------------
// Independent Qsca from an outer box.
//
// mon.SCA[nf] = mon.EXT[nf] - mon.ABSX[nf] is obtained by subtraction, so Qext = Qabs + Qsca holds by
// construction and cannot serve as a check.
//
// This box lies outside the TF/SF boundary (scattered field only) and computes directly
//     Psca = oint 0.5 * Re( E x conj(H) ) . n dA      (outward positive)
// It never touches the incident field, so it is numerically independent of EXT/ABSX, and it does not
// depend on the direction of incidence.
//
// n2 is the face index of the outer box; the face E plane AND both H planes of its two-cell average
// (n2 - 1/2, n2 + 1/2) must lie in the scattered-field region between the CPML and the TF/SF boundary.
// With P CPML cells (FDTD_PML_CELLS, default 12) the E nodes 1..P and the H half cells 1..P-1 are CPML and the
// TF/SF box starts at E node P+3 (H at P+2+1/2 is total field), so n2 can only be P+1 or P+2 (13 or 14 by
// default). Audit F: configure() now refuses other values (FDTD_QSCA2_UNCHECKED=1 keeps the old behaviour).
//
// Off by default: with FDTD_QSCA2 unset or <= 0 nothing is allocated, launched or printed.
//
// Face suffixes of the accumulators: *eff / *efb = +z / -z faces, *efr / *efl = +x / -x faces,
// *efu / *efd = +y / -y faces. Face extents: nxf/nxf1 along x, nzf/nzf1 along z, nyf/nyf1 along y
// (the names do not match the axes; the *1 variant is one longer, for components not staggered along
// that axis). With the x PEC plane (g_sym_x) the -x face is dropped and the x extents start at the plane;
// with the y PMC plane (g_sym_y) the same holds for -y and the y extents.
// ---------------------------------------------------------------------------
// NTFF cut frame. Default (false): the fixed frame of the built-in plane wave (forward = +z,
//   E-plane = x-z, H-plane = y-z).
//   In DPW mode: forward = u (propagation), E-plane = span(u, e), H-plane = span(u, u x e), e = polarisation.
//   g_ff_u / g_ff_e are stored in slot order (x, z, y) (index 0 = x, 1 = z, 2 = y), like the DPW vectors,
//   so the defaults {0,1,0} and {1,0,0} are u = +z and e = +x.
// Per-index widths and centred positions of the three axes, for the face integrals and the far field of the outer box
// (graded_open.hpp). Widths: dH (half-node cells) and dE (integer-node cells); on a uniform axis every entry is the
// scalar spacing, so the products below keep the bits of the former dx * dy. Positions (graded only, relative to the
// scatterer centre): pE (integer nodes), pH (half nodes); a uniform grid keeps its (index - centre + offset) * d formula.
// Flux-box edge weight (doc g4). Every flux-box face sums E x H over the tangential E samples; a component that sits
// on integer nodes along a tangential axis has its first and last sample ON the box edge, shared with the adjacent
// face. With H averaged onto the face (the two-cell average of k_accum_*), the box sum is an exact discrete Poynting
// balance (source-free fields give 0 to rounding, any box position gives the same EXT/ABS) only if those edge samples
// carry weight 1/2 (the mean of the "H outside, edges in" and "H inside, edges out" discrete divergence identities).
// Default (FDTD_FLUX_EDGE_W unset): 0.5, the conservative box (jobs 440, 440b, 441). FDTD_FLUX_EDGE_W=1 is the legacy
// full weight of every result before this default changed, bit for bit (x * 1.0 == x in IEEE): a reverse test.
// Any other value: scans. Applies to the main box
// (EXT, ABS, SCA, and the DPW EXT/ABS), to the QSCA2 outer box, and to the near-to-far-field surface integral on the
// same outer box (FDTD_FARFIELD cuts and FDTD_FARFIELD_QUAD, doc ff): there the weight multiplies the area of the edge
// sample of both surface currents (J = n x H, M = -n x E), i.e. the integer-node tangential index becomes a trapezoid
// rule. With the legacy full weight the equivalent surface is 1/2 cell too large along the twelve edges, a first-order
// (1/L) error of the far-field amplitude (Q_sca from the solid-angle integral high by about 0.55 / L_cells for a
// sphere, where L_cells is the half-width of the outer box). A symmetry plane is not an edge: a sample on the
// plane keeps its existing weight (1/2 on the y PMC plane; tangential E is zero on the x PEC plane).
static double flux_edge_w() {
    static double v = -1e300;
    if (v == -1e300) {
        const char* e = std::getenv("FDTD_FLUX_EDGE_W");
        v = e ? std::atof(e) : 0.5;
        if (e) std::printf("[FLUX-EDGE] FDTD_FLUX_EDGE_W=%s: flux-box edge samples weighted %.6g (default 0.5; 1 = legacy)\n", e, v);
        else   std::printf("[FLUX-EDGE] flux-box edge samples weighted 0.5 (default; FDTD_FLUX_EDGE_W=1 = legacy)\n");
    }
    return v;
}
// Weight of sample n (1-based, n = 1..nmax) of an integer-node tangential index; lo_plane: sample 1 lies on a
// symmetry plane (then it is not an edge).
static inline double flux_edge_factor(int n, int nmax, bool lo_plane) {
    const double w = flux_edge_w();
    if (n == nmax) return w;
    if (n == 1 && !lo_plane) return w;
    return 1.0;
}
struct FaceGeom {
    bool graded = false;
    const double *wHx = nullptr, *wEx = nullptr, *wHy = nullptr, *wEy = nullptr, *wHz = nullptr, *wEz = nullptr;
    const double *pHx = nullptr, *pEx = nullptr, *pHy = nullptr, *pEy = nullptr, *pHz = nullptr, *pEz = nullptr;
};
static bool   g_ff_frame = false;
static double g_ff_u[3] = {0, 1, 0}, g_ff_e[3] = {1, 0, 0};
static int geom_pml_cells();   // defined with the geometry helpers below (audit F uses it in configure())
struct ScatteredFluxBox {
    cudaStream_t stream = nullptr;   // set by the monitor backend
    bool on = false;
    int n2 = 0, t2 = 0, nfreq = 0, Nx = 0, Nz = 0, Ny = 0;
    int nxf = 0, nxf1 = 0, nzf = 0, nzf1 = 0, nyf = 0, nyf1 = 0;
    dim3 bAcc3{}, gXY1{}, gXY2{}, gXZ1{}, gXZ2{}, gYZ1{}, gYZ2{};
    fdtd::DeviceBuffer<fdtd::cacc_t> buf_Hyeff2_c; fdtd::View3<fdtd::cacc_t> v_Hyeff2_c; fdtd::cacc_t* Hyeff2_c = nullptr;
    fdtd::DeviceBuffer<fdtd::cacc_t> buf_Hyefb2_c; fdtd::View3<fdtd::cacc_t> v_Hyefb2_c; fdtd::cacc_t* Hyefb2_c = nullptr;
    fdtd::DeviceBuffer<fdtd::cacc_t> buf_Exeff2_c; fdtd::View3<fdtd::cacc_t> v_Exeff2_c; fdtd::cacc_t* Exeff2_c = nullptr;
    fdtd::DeviceBuffer<fdtd::cacc_t> buf_Exefb2_c; fdtd::View3<fdtd::cacc_t> v_Exefb2_c; fdtd::cacc_t* Exefb2_c = nullptr;
    fdtd::DeviceBuffer<fdtd::cacc_t> buf_Hxeff2_c; fdtd::View3<fdtd::cacc_t> v_Hxeff2_c; fdtd::cacc_t* Hxeff2_c = nullptr;
    fdtd::DeviceBuffer<fdtd::cacc_t> buf_Hxefb2_c; fdtd::View3<fdtd::cacc_t> v_Hxefb2_c; fdtd::cacc_t* Hxefb2_c = nullptr;
    fdtd::DeviceBuffer<fdtd::cacc_t> buf_Eyeff2_c; fdtd::View3<fdtd::cacc_t> v_Eyeff2_c; fdtd::cacc_t* Eyeff2_c = nullptr;
    fdtd::DeviceBuffer<fdtd::cacc_t> buf_Eyefb2_c; fdtd::View3<fdtd::cacc_t> v_Eyefb2_c; fdtd::cacc_t* Eyefb2_c = nullptr;
    fdtd::DeviceBuffer<fdtd::cacc_t> buf_Hyefr2_c; fdtd::View3<fdtd::cacc_t> v_Hyefr2_c; fdtd::cacc_t* Hyefr2_c = nullptr;
    fdtd::DeviceBuffer<fdtd::cacc_t> buf_Hyefl2_c; fdtd::View3<fdtd::cacc_t> v_Hyefl2_c; fdtd::cacc_t* Hyefl2_c = nullptr;
    fdtd::DeviceBuffer<fdtd::cacc_t> buf_Ezefr2_c; fdtd::View3<fdtd::cacc_t> v_Ezefr2_c; fdtd::cacc_t* Ezefr2_c = nullptr;
    fdtd::DeviceBuffer<fdtd::cacc_t> buf_Ezefl2_c; fdtd::View3<fdtd::cacc_t> v_Ezefl2_c; fdtd::cacc_t* Ezefl2_c = nullptr;
    fdtd::DeviceBuffer<fdtd::cacc_t> buf_Hzefr2_c; fdtd::View3<fdtd::cacc_t> v_Hzefr2_c; fdtd::cacc_t* Hzefr2_c = nullptr;
    fdtd::DeviceBuffer<fdtd::cacc_t> buf_Hzefl2_c; fdtd::View3<fdtd::cacc_t> v_Hzefl2_c; fdtd::cacc_t* Hzefl2_c = nullptr;
    fdtd::DeviceBuffer<fdtd::cacc_t> buf_Eyefr2_c; fdtd::View3<fdtd::cacc_t> v_Eyefr2_c; fdtd::cacc_t* Eyefr2_c = nullptr;
    fdtd::DeviceBuffer<fdtd::cacc_t> buf_Eyefl2_c; fdtd::View3<fdtd::cacc_t> v_Eyefl2_c; fdtd::cacc_t* Eyefl2_c = nullptr;
    fdtd::DeviceBuffer<fdtd::cacc_t> buf_Hzefu2_c; fdtd::View3<fdtd::cacc_t> v_Hzefu2_c; fdtd::cacc_t* Hzefu2_c = nullptr;
    fdtd::DeviceBuffer<fdtd::cacc_t> buf_Hzefd2_c; fdtd::View3<fdtd::cacc_t> v_Hzefd2_c; fdtd::cacc_t* Hzefd2_c = nullptr;
    fdtd::DeviceBuffer<fdtd::cacc_t> buf_Exefu2_c; fdtd::View3<fdtd::cacc_t> v_Exefu2_c; fdtd::cacc_t* Exefu2_c = nullptr;
    fdtd::DeviceBuffer<fdtd::cacc_t> buf_Exefd2_c; fdtd::View3<fdtd::cacc_t> v_Exefd2_c; fdtd::cacc_t* Exefd2_c = nullptr;
    fdtd::DeviceBuffer<fdtd::cacc_t> buf_Hxefu2_c; fdtd::View3<fdtd::cacc_t> v_Hxefu2_c; fdtd::cacc_t* Hxefu2_c = nullptr;
    fdtd::DeviceBuffer<fdtd::cacc_t> buf_Hxefd2_c; fdtd::View3<fdtd::cacc_t> v_Hxefd2_c; fdtd::cacc_t* Hxefd2_c = nullptr;
    fdtd::DeviceBuffer<fdtd::cacc_t> buf_Ezefu2_c; fdtd::View3<fdtd::cacc_t> v_Ezefu2_c; fdtd::cacc_t* Ezefu2_c = nullptr;
    fdtd::DeviceBuffer<fdtd::cacc_t> buf_Ezefd2_c; fdtd::View3<fdtd::cacc_t> v_Ezefd2_c; fdtd::cacc_t* Ezefd2_c = nullptr;
    std::vector<double> QSCA2;
    std::vector<DomAcc> dom;   // MG1b: the x slabs' shares of the six face launches (planned by plan_domains below)
    // MG3: rep[0] = the 24 views above (device 0), rep[q] = zero-filled replicas on device q; a slab's launches write
    // rep[D.q] on D.stream, mg_merge() copies the slabs' ranges back into rep[0] after the last step.
    std::vector<AccSet> rep;
    AccExt ext() const { AccExt e; e.nxf = nxf; e.nxf1 = nxf1; e.nzf = nzf; e.nzf1 = nzf1; e.nyf = nyf; e.nyf1 = nyf1; e.nfreq = nfreq; return e; }
    void mg_replicate(MgCtx& mg) {
        if (!on) return;
        rep.assign(1, AccSet());
        AccSet& b = rep[0];
        b.v[A_Hyeff] = v_Hyeff2_c; b.v[A_Hyefb] = v_Hyefb2_c; b.v[A_Exeff] = v_Exeff2_c; b.v[A_Exefb] = v_Exefb2_c;
        b.v[A_Hxeff] = v_Hxeff2_c; b.v[A_Hxefb] = v_Hxefb2_c; b.v[A_Eyeff] = v_Eyeff2_c; b.v[A_Eyefb] = v_Eyefb2_c;
        b.v[A_Hyefr] = v_Hyefr2_c; b.v[A_Hyefl] = v_Hyefl2_c; b.v[A_Ezefr] = v_Ezefr2_c; b.v[A_Ezefl] = v_Ezefl2_c;
        b.v[A_Hzefr] = v_Hzefr2_c; b.v[A_Hzefl] = v_Hzefl2_c; b.v[A_Eyefr] = v_Eyefr2_c; b.v[A_Eyefl] = v_Eyefl2_c;
        b.v[A_Hzefu] = v_Hzefu2_c; b.v[A_Hzefd] = v_Hzefd2_c; b.v[A_Exefu] = v_Exefu2_c; b.v[A_Exefd] = v_Exefd2_c;
        b.v[A_Hxefu] = v_Hxefu2_c; b.v[A_Hxefd] = v_Hxefd2_c; b.v[A_Ezefu] = v_Ezefu2_c; b.v[A_Ezefd] = v_Ezefd2_c;
        for (int q = 1; q < mg.ndev; ++q) rep.push_back(acc_replica(mg, q, rep[0], ext()));
    }
    void mg_merge() { if (on && rep.size() > 1) acc_merge(rep, dom, ext()); }

    // configure: FDTD_QSCA2 and the face extents only (host, no allocation); setup() and the geometry audit call it.
    // Returns false (and leaves on == false) when the outer box is not requested.
    bool configure(int Nx_, int Nz_, int Ny_, int nfreq_) {
        const char* e = std::getenv("FDTD_QSCA2");
        if (!e) return false;
        const int v = std::atoi(e);
        if (v <= 0) return false;
        on = true; n2 = v; t2 = n2 - 1;
        {   // audit F: the outer box must sit in the scattered-field shell (see the comment above the struct)
            const int P = geom_pml_cells();
            if ((n2 < P + 1 || n2 > P + 2) && !std::getenv("FDTD_QSCA2_UNCHECKED"))
                throw std::runtime_error("FDTD_QSCA2=" + std::to_string(n2) + " puts the outer box outside the scattered-field shell; "
                                         "valid values with " + std::to_string(P) + " CPML cells: " + std::to_string(P + 1) + " or " +
                                         std::to_string(P + 2) + " (FDTD_QSCA2_UNCHECKED=1 to override)");
        }
        Nx = Nx_; Nz = Nz_; Ny = Ny_; nfreq = nfreq_;
        nxf = Nx - n2 + 1 - t2; nxf1 = Nx - n2 + 2 - t2;
        nzf = Nz - n2 + 1 - t2; nzf1 = Nz - n2 + 2 - t2;
        nyf = Ny - n2 + 1 - t2; nyf1 = Ny - n2 + 2 - t2;
        if (g_sym_x) { nxf = Nx - n2 + 1; nxf1 = Nx - n2 + 2; }   // x extent of the z/y faces starts at the PEC plane
        if (g_sym_y) { nyf = Ny - n2 + 1; nyf1 = Ny - n2 + 2; }   // y extent of the z/x faces starts at the PMC plane
        return true;
    }

    void setup(int Nx_, int Nz_, int Ny_, int nfreq_) {
        if (!configure(Nx_, Nz_, Ny_, nfreq_)) return;
        buf_Hyeff2_c = fdtd::make_device<fdtd::cacc_t>(((size_t)nxf + 1u) * ((size_t)nyf1 + 1u) * ((size_t)nfreq + 1u)); Hyeff2_c = buf_Hyeff2_c.data(); v_Hyeff2_c = fdtd::view3<fdtd::cacc_t>(Hyeff2_c, nyf1, nfreq);
        buf_Hyefb2_c = fdtd::make_device<fdtd::cacc_t>(((size_t)nxf + 1u) * ((size_t)nyf1 + 1u) * ((size_t)nfreq + 1u)); Hyefb2_c = buf_Hyefb2_c.data(); v_Hyefb2_c = fdtd::view3<fdtd::cacc_t>(Hyefb2_c, nyf1, nfreq);
        buf_Exeff2_c = fdtd::make_device<fdtd::cacc_t>(((size_t)nxf + 1u) * ((size_t)nyf1 + 1u) * ((size_t)nfreq + 1u)); Exeff2_c = buf_Exeff2_c.data(); v_Exeff2_c = fdtd::view3<fdtd::cacc_t>(Exeff2_c, nyf1, nfreq);
        buf_Exefb2_c = fdtd::make_device<fdtd::cacc_t>(((size_t)nxf + 1u) * ((size_t)nyf1 + 1u) * ((size_t)nfreq + 1u)); Exefb2_c = buf_Exefb2_c.data(); v_Exefb2_c = fdtd::view3<fdtd::cacc_t>(Exefb2_c, nyf1, nfreq);
        buf_Hxeff2_c = fdtd::make_device<fdtd::cacc_t>(((size_t)nxf1 + 1u) * ((size_t)nyf + 1u) * ((size_t)nfreq + 1u)); Hxeff2_c = buf_Hxeff2_c.data(); v_Hxeff2_c = fdtd::view3<fdtd::cacc_t>(Hxeff2_c, nyf, nfreq);
        buf_Hxefb2_c = fdtd::make_device<fdtd::cacc_t>(((size_t)nxf1 + 1u) * ((size_t)nyf + 1u) * ((size_t)nfreq + 1u)); Hxefb2_c = buf_Hxefb2_c.data(); v_Hxefb2_c = fdtd::view3<fdtd::cacc_t>(Hxefb2_c, nyf, nfreq);
        buf_Eyeff2_c = fdtd::make_device<fdtd::cacc_t>(((size_t)nxf1 + 1u) * ((size_t)nyf + 1u) * ((size_t)nfreq + 1u)); Eyeff2_c = buf_Eyeff2_c.data(); v_Eyeff2_c = fdtd::view3<fdtd::cacc_t>(Eyeff2_c, nyf, nfreq);
        buf_Eyefb2_c = fdtd::make_device<fdtd::cacc_t>(((size_t)nxf1 + 1u) * ((size_t)nyf + 1u) * ((size_t)nfreq + 1u)); Eyefb2_c = buf_Eyefb2_c.data(); v_Eyefb2_c = fdtd::view3<fdtd::cacc_t>(Eyefb2_c, nyf, nfreq);
        buf_Hyefr2_c = fdtd::make_device<fdtd::cacc_t>(((size_t)nzf + 1u) * ((size_t)nyf1 + 1u) * ((size_t)nfreq + 1u)); Hyefr2_c = buf_Hyefr2_c.data(); v_Hyefr2_c = fdtd::view3<fdtd::cacc_t>(Hyefr2_c, nyf1, nfreq);
        buf_Hyefl2_c = fdtd::make_device<fdtd::cacc_t>(((size_t)nzf + 1u) * ((size_t)nyf1 + 1u) * ((size_t)nfreq + 1u)); Hyefl2_c = buf_Hyefl2_c.data(); v_Hyefl2_c = fdtd::view3<fdtd::cacc_t>(Hyefl2_c, nyf1, nfreq);
        buf_Ezefr2_c = fdtd::make_device<fdtd::cacc_t>(((size_t)nzf + 1u) * ((size_t)nyf1 + 1u) * ((size_t)nfreq + 1u)); Ezefr2_c = buf_Ezefr2_c.data(); v_Ezefr2_c = fdtd::view3<fdtd::cacc_t>(Ezefr2_c, nyf1, nfreq);
        buf_Ezefl2_c = fdtd::make_device<fdtd::cacc_t>(((size_t)nzf + 1u) * ((size_t)nyf1 + 1u) * ((size_t)nfreq + 1u)); Ezefl2_c = buf_Ezefl2_c.data(); v_Ezefl2_c = fdtd::view3<fdtd::cacc_t>(Ezefl2_c, nyf1, nfreq);
        buf_Hzefr2_c = fdtd::make_device<fdtd::cacc_t>(((size_t)nzf1 + 1u) * ((size_t)nyf + 1u) * ((size_t)nfreq + 1u)); Hzefr2_c = buf_Hzefr2_c.data(); v_Hzefr2_c = fdtd::view3<fdtd::cacc_t>(Hzefr2_c, nyf, nfreq);
        buf_Hzefl2_c = fdtd::make_device<fdtd::cacc_t>(((size_t)nzf1 + 1u) * ((size_t)nyf + 1u) * ((size_t)nfreq + 1u)); Hzefl2_c = buf_Hzefl2_c.data(); v_Hzefl2_c = fdtd::view3<fdtd::cacc_t>(Hzefl2_c, nyf, nfreq);
        buf_Eyefr2_c = fdtd::make_device<fdtd::cacc_t>(((size_t)nzf1 + 1u) * ((size_t)nyf + 1u) * ((size_t)nfreq + 1u)); Eyefr2_c = buf_Eyefr2_c.data(); v_Eyefr2_c = fdtd::view3<fdtd::cacc_t>(Eyefr2_c, nyf, nfreq);
        buf_Eyefl2_c = fdtd::make_device<fdtd::cacc_t>(((size_t)nzf1 + 1u) * ((size_t)nyf + 1u) * ((size_t)nfreq + 1u)); Eyefl2_c = buf_Eyefl2_c.data(); v_Eyefl2_c = fdtd::view3<fdtd::cacc_t>(Eyefl2_c, nyf, nfreq);
        buf_Hzefu2_c = fdtd::make_device<fdtd::cacc_t>(((size_t)nxf + 1u) * ((size_t)nzf1 + 1u) * ((size_t)nfreq + 1u)); Hzefu2_c = buf_Hzefu2_c.data(); v_Hzefu2_c = fdtd::view3<fdtd::cacc_t>(Hzefu2_c, nzf1, nfreq);
        buf_Hzefd2_c = fdtd::make_device<fdtd::cacc_t>(((size_t)nxf + 1u) * ((size_t)nzf1 + 1u) * ((size_t)nfreq + 1u)); Hzefd2_c = buf_Hzefd2_c.data(); v_Hzefd2_c = fdtd::view3<fdtd::cacc_t>(Hzefd2_c, nzf1, nfreq);
        buf_Exefu2_c = fdtd::make_device<fdtd::cacc_t>(((size_t)nxf + 1u) * ((size_t)nzf1 + 1u) * ((size_t)nfreq + 1u)); Exefu2_c = buf_Exefu2_c.data(); v_Exefu2_c = fdtd::view3<fdtd::cacc_t>(Exefu2_c, nzf1, nfreq);
        buf_Exefd2_c = fdtd::make_device<fdtd::cacc_t>(((size_t)nxf + 1u) * ((size_t)nzf1 + 1u) * ((size_t)nfreq + 1u)); Exefd2_c = buf_Exefd2_c.data(); v_Exefd2_c = fdtd::view3<fdtd::cacc_t>(Exefd2_c, nzf1, nfreq);
        buf_Hxefu2_c = fdtd::make_device<fdtd::cacc_t>(((size_t)nxf1 + 1u) * ((size_t)nzf + 1u) * ((size_t)nfreq + 1u)); Hxefu2_c = buf_Hxefu2_c.data(); v_Hxefu2_c = fdtd::view3<fdtd::cacc_t>(Hxefu2_c, nzf, nfreq);
        buf_Hxefd2_c = fdtd::make_device<fdtd::cacc_t>(((size_t)nxf1 + 1u) * ((size_t)nzf + 1u) * ((size_t)nfreq + 1u)); Hxefd2_c = buf_Hxefd2_c.data(); v_Hxefd2_c = fdtd::view3<fdtd::cacc_t>(Hxefd2_c, nzf, nfreq);
        buf_Ezefu2_c = fdtd::make_device<fdtd::cacc_t>(((size_t)nxf1 + 1u) * ((size_t)nzf + 1u) * ((size_t)nfreq + 1u)); Ezefu2_c = buf_Ezefu2_c.data(); v_Ezefu2_c = fdtd::view3<fdtd::cacc_t>(Ezefu2_c, nzf, nfreq);
        buf_Ezefd2_c = fdtd::make_device<fdtd::cacc_t>(((size_t)nxf1 + 1u) * ((size_t)nzf + 1u) * ((size_t)nfreq + 1u)); Ezefd2_c = buf_Ezefd2_c.data(); v_Ezefd2_c = fdtd::view3<fdtd::cacc_t>(Ezefd2_c, nzf, nfreq);
        bAcc3 = dim3(16, 4, 4);
        gXY1 = dim3((nfreq + bAcc3.x - 1)/bAcc3.x, (nyf1 + bAcc3.y - 1)/bAcc3.y, (nxf  + bAcc3.z - 1)/bAcc3.z);
        gXY2 = dim3((nfreq + bAcc3.x - 1)/bAcc3.x, (nyf  + bAcc3.y - 1)/bAcc3.y, (nxf1 + bAcc3.z - 1)/bAcc3.z);
        gXZ1 = dim3((nfreq + bAcc3.x - 1)/bAcc3.x, (nyf1 + bAcc3.y - 1)/bAcc3.y, (nzf  + bAcc3.z - 1)/bAcc3.z);
        gXZ2 = dim3((nfreq + bAcc3.x - 1)/bAcc3.x, (nyf  + bAcc3.y - 1)/bAcc3.y, (nzf1 + bAcc3.z - 1)/bAcc3.z);
        gYZ1 = dim3((nfreq + bAcc3.x - 1)/bAcc3.x, (nzf1 + bAcc3.y - 1)/bAcc3.y, (nxf  + bAcc3.z - 1)/bAcc3.z);
        gYZ2 = dim3((nfreq + bAcc3.x - 1)/bAcc3.x, (nzf  + bAcc3.y - 1)/bAcc3.y, (nxf1 + bAcc3.z - 1)/bAcc3.z);
        QSCA2.assign((size_t)nfreq + 1u, 0.0);
        const double mb = 24.0 * (double)(nxf + 1) * (double)(nyf1 + 1) * (double)(nfreq + 1)
                        * (double)sizeof(fdtd::cacc_t) / 1048576.0;
        std::printf("QSCA2: outer box n2=%d t2=%d  faces (%d,%d)/(%d,%d)/(%d,%d)  about %.0f MB\n",
                    n2, t2, nxf, nyf1, nzf, nyf1, nxf, nzf1, mb);
        std::fflush(stdout);
    }

    // MG1b: the slabs' shares of the six faces with this box's (t2, n2); dom_in carries the field views and i0 / Nxd.
    void plan_domains(const std::vector<DomAcc>& dom_in) {
        if (!on) return;
        dom = dom_in;
        plan_dom_acc(dom, Nx, nxf, nxf1, nyf, nyf1, nzf, nzf1, t2, n2, nfreq, bAcc3);
    }

    // Views are taken by value (pointer + two ints), exactly as the k_accum_* callers use them, so no
    // const-qualification differences are introduced.
    // Same six kernels and phase table as the main flux box, only with (t2, n2) and other accumulators.
    // MG1b: one launch set per x slab (one slab: the six launches as before, in the same order).
    void accumulate(fdtd::cacc_t* phase) {
        if (!on) return;
        // The kernels keep their single-domain bodies: the accumulators start at the slab's first face index a0 (a0f) and
        // the field views at the plane that its local a = 1 addresses (a0 - i0 on the x-extent faces, -i0 on the +-x
        // faces); the +-x kernels are instantiated for the owned faces. One slab: every shift is 0 and xmask = 3.
        // MG3: on the slab's device: its stream, its device's phase table and accumulator replicas rep[D.q] (one
        // device: rep[0] = the views above, D.stream = stream, D.phase = phase).
        for (const DomAcc& D : dom) {
        const long sx = D.a0 - D.i0, sxf = D.a0f - D.i0, sxx = -D.i0;
        MgDevScope sc(D.scope);
        const AccSet& R = rep[D.q]; cudaStream_t st = D.stream; fdtd::cacc_t* ph = D.phase ? D.phase : phase;
        if (D.na)    k_accum_xy_hxey<<<D.gXY1, bAcc3, 0, st>>>(FDTD_ARG(shift_x(R.v[A_Hyeff], D.a0)), FDTD_ARG(shift_x(R.v[A_Hyefb], D.a0)), FDTD_ARG(shift_x(R.v[A_Exeff], D.a0)), FDTD_ARG(shift_x(R.v[A_Exefb], D.a0)), FDTD_ARG(shift_x(D.v_Hy, sx)), FDTD_ARG(shift_x(D.v_Ex, sx)), ph, D.na,  nyf1, nfreq, Nz, Ny, t2, n2);
        if (D.naf)   k_accum_xy_hyex<<<D.gXY2, bAcc3, 0, st>>>(FDTD_ARG(shift_x(R.v[A_Hxeff], D.a0f)), FDTD_ARG(shift_x(R.v[A_Hxefb], D.a0f)), FDTD_ARG(shift_x(R.v[A_Eyeff], D.a0f)), FDTD_ARG(shift_x(R.v[A_Eyefb], D.a0f)), FDTD_ARG(shift_x(D.v_Hx, sxf)), FDTD_ARG(shift_x(D.v_Ey, sxf)), ph, D.naf, nyf,  nfreq, Nz, Ny, t2, n2);
        FDTD_LAUNCH_XM(D.xmask, k_accum_yz_hxez, gXZ1, bAcc3, st, FDTD_ARG(R.v[A_Hyefr]), FDTD_ARG(R.v[A_Hyefl]), FDTD_ARG(R.v[A_Ezefr]), FDTD_ARG(R.v[A_Ezefl]), FDTD_ARG(shift_x(D.v_Hy, sxx)), FDTD_ARG(shift_x(D.v_Ez, sxx)), ph, nzf,  nyf1, nfreq, Nx, Nz, Ny, t2, n2);
        FDTD_LAUNCH_XM(D.xmask, k_accum_yz_hzex, gXZ2, bAcc3, st, FDTD_ARG(R.v[A_Hzefr]), FDTD_ARG(R.v[A_Hzefl]), FDTD_ARG(R.v[A_Eyefr]), FDTD_ARG(R.v[A_Eyefl]), FDTD_ARG(shift_x(D.v_Hz, sxx)), FDTD_ARG(shift_x(D.v_Ey, sxx)), ph, nzf1, nyf,  nfreq, Nx, Nz, Ny, t2, n2);
        if (D.na)    k_accum_xz_hzey<<<D.gYZ1, bAcc3, 0, st>>>(FDTD_ARG(shift_x(R.v[A_Hzefu], D.a0)), FDTD_ARG(shift_x(R.v[A_Hzefd], D.a0)), FDTD_ARG(shift_x(R.v[A_Exefu], D.a0)), FDTD_ARG(shift_x(R.v[A_Exefd], D.a0)), FDTD_ARG(shift_x(D.v_Hz, sx)), FDTD_ARG(shift_x(D.v_Ex, sx)), ph, D.na,  nzf1, nfreq, Nz, Ny, t2, n2);
        if (D.naf)   k_accum_xz_hyez<<<D.gYZ2, bAcc3, 0, st>>>(FDTD_ARG(shift_x(R.v[A_Hxefu], D.a0f)), FDTD_ARG(shift_x(R.v[A_Hxefd], D.a0f)), FDTD_ARG(shift_x(R.v[A_Ezefu], D.a0f)), FDTD_ARG(shift_x(R.v[A_Ezefd], D.a0f)), FDTD_ARG(shift_x(D.v_Hx, sxf)), FDTD_ARG(shift_x(D.v_Ez, sxf)), ph, D.naf, nzf,  nfreq, Nz, Ny, t2, n2);
        }
    }

    // oint 0.5*Re(E x conj(H)).n dA. The face terms are combined exactly as for ABSX, only the final
    // sign is opposite: ABSX measures net inflow, this measures net outflow.
    // The normalization must be computed per frequency: |snc[nf]|^2 is the source spectral power at
    // that frequency, so snc is passed in (not a single sn_amp2 value) and evaluated inside the loop.
    // The last three arguments are for the E/H half-step correction (s_hs = halfstep_phase_scale(),
    // passed by the caller; 1 when FDTD_HALFSTEP_PHASE is unset (correction on by default), and the block is
    // skipped only when it is 0, i.e. FDTD_HALFSTEP_PHASE=0).
    void report(double dx, double dz, double dy, const FaceGeom& fg, double eta, const fdtd::cacc_t* snc,
                double pi_, double radius, const double* lambda_nm, const double* SCA_derived,
                double s_hs, double dt, double clight) {
        if (!on) return;
        // solver index of face sample i (x), j (y), k (z) of this box (k_accum_*: + t2, or none on a symmetry plane)
        auto Ix = [&](int i_) { return (size_t)(i_ + (g_sym_x ? 0 : t2)); };
        auto Jy = [&](int j_) { return (size_t)(j_ + (g_sym_y ? 0 : t2)); };
        auto Kz = [&](int k_) { return (size_t)(k_ + t2); };
        auto AT = [](const std::vector<fdtd::cacc_t>& v, int B, int F, int i, int k, int nf) -> fdtd::cacc_t {
            return v[((size_t)i * ((size_t)B + 1u) + (size_t)k) * ((size_t)F + 1u) + (size_t)nf];
        };
        std::vector<fdtd::cacc_t> h_Hyeff((size_t)(nxf + 1) * (size_t)(nyf1 + 1) * (size_t)(nfreq + 1)); CUDA_CHECK(cudaMemcpy(h_Hyeff.data(), Hyeff2_c, h_Hyeff.size() * sizeof(fdtd::cacc_t), cudaMemcpyDeviceToHost));
        std::vector<fdtd::cacc_t> h_Hyefb((size_t)(nxf + 1) * (size_t)(nyf1 + 1) * (size_t)(nfreq + 1)); CUDA_CHECK(cudaMemcpy(h_Hyefb.data(), Hyefb2_c, h_Hyefb.size() * sizeof(fdtd::cacc_t), cudaMemcpyDeviceToHost));
        std::vector<fdtd::cacc_t> h_Exeff((size_t)(nxf + 1) * (size_t)(nyf1 + 1) * (size_t)(nfreq + 1)); CUDA_CHECK(cudaMemcpy(h_Exeff.data(), Exeff2_c, h_Exeff.size() * sizeof(fdtd::cacc_t), cudaMemcpyDeviceToHost));
        std::vector<fdtd::cacc_t> h_Exefb((size_t)(nxf + 1) * (size_t)(nyf1 + 1) * (size_t)(nfreq + 1)); CUDA_CHECK(cudaMemcpy(h_Exefb.data(), Exefb2_c, h_Exefb.size() * sizeof(fdtd::cacc_t), cudaMemcpyDeviceToHost));
        std::vector<fdtd::cacc_t> h_Hxeff((size_t)(nxf1 + 1) * (size_t)(nyf + 1) * (size_t)(nfreq + 1)); CUDA_CHECK(cudaMemcpy(h_Hxeff.data(), Hxeff2_c, h_Hxeff.size() * sizeof(fdtd::cacc_t), cudaMemcpyDeviceToHost));
        std::vector<fdtd::cacc_t> h_Hxefb((size_t)(nxf1 + 1) * (size_t)(nyf + 1) * (size_t)(nfreq + 1)); CUDA_CHECK(cudaMemcpy(h_Hxefb.data(), Hxefb2_c, h_Hxefb.size() * sizeof(fdtd::cacc_t), cudaMemcpyDeviceToHost));
        std::vector<fdtd::cacc_t> h_Eyeff((size_t)(nxf1 + 1) * (size_t)(nyf + 1) * (size_t)(nfreq + 1)); CUDA_CHECK(cudaMemcpy(h_Eyeff.data(), Eyeff2_c, h_Eyeff.size() * sizeof(fdtd::cacc_t), cudaMemcpyDeviceToHost));
        std::vector<fdtd::cacc_t> h_Eyefb((size_t)(nxf1 + 1) * (size_t)(nyf + 1) * (size_t)(nfreq + 1)); CUDA_CHECK(cudaMemcpy(h_Eyefb.data(), Eyefb2_c, h_Eyefb.size() * sizeof(fdtd::cacc_t), cudaMemcpyDeviceToHost));
        std::vector<fdtd::cacc_t> h_Hyefr((size_t)(nzf + 1) * (size_t)(nyf1 + 1) * (size_t)(nfreq + 1)); CUDA_CHECK(cudaMemcpy(h_Hyefr.data(), Hyefr2_c, h_Hyefr.size() * sizeof(fdtd::cacc_t), cudaMemcpyDeviceToHost));
        std::vector<fdtd::cacc_t> h_Hyefl((size_t)(nzf + 1) * (size_t)(nyf1 + 1) * (size_t)(nfreq + 1)); CUDA_CHECK(cudaMemcpy(h_Hyefl.data(), Hyefl2_c, h_Hyefl.size() * sizeof(fdtd::cacc_t), cudaMemcpyDeviceToHost));
        std::vector<fdtd::cacc_t> h_Ezefr((size_t)(nzf + 1) * (size_t)(nyf1 + 1) * (size_t)(nfreq + 1)); CUDA_CHECK(cudaMemcpy(h_Ezefr.data(), Ezefr2_c, h_Ezefr.size() * sizeof(fdtd::cacc_t), cudaMemcpyDeviceToHost));
        std::vector<fdtd::cacc_t> h_Ezefl((size_t)(nzf + 1) * (size_t)(nyf1 + 1) * (size_t)(nfreq + 1)); CUDA_CHECK(cudaMemcpy(h_Ezefl.data(), Ezefl2_c, h_Ezefl.size() * sizeof(fdtd::cacc_t), cudaMemcpyDeviceToHost));
        std::vector<fdtd::cacc_t> h_Hzefr((size_t)(nzf1 + 1) * (size_t)(nyf + 1) * (size_t)(nfreq + 1)); CUDA_CHECK(cudaMemcpy(h_Hzefr.data(), Hzefr2_c, h_Hzefr.size() * sizeof(fdtd::cacc_t), cudaMemcpyDeviceToHost));
        std::vector<fdtd::cacc_t> h_Hzefl((size_t)(nzf1 + 1) * (size_t)(nyf + 1) * (size_t)(nfreq + 1)); CUDA_CHECK(cudaMemcpy(h_Hzefl.data(), Hzefl2_c, h_Hzefl.size() * sizeof(fdtd::cacc_t), cudaMemcpyDeviceToHost));
        std::vector<fdtd::cacc_t> h_Eyefr((size_t)(nzf1 + 1) * (size_t)(nyf + 1) * (size_t)(nfreq + 1)); CUDA_CHECK(cudaMemcpy(h_Eyefr.data(), Eyefr2_c, h_Eyefr.size() * sizeof(fdtd::cacc_t), cudaMemcpyDeviceToHost));
        std::vector<fdtd::cacc_t> h_Eyefl((size_t)(nzf1 + 1) * (size_t)(nyf + 1) * (size_t)(nfreq + 1)); CUDA_CHECK(cudaMemcpy(h_Eyefl.data(), Eyefl2_c, h_Eyefl.size() * sizeof(fdtd::cacc_t), cudaMemcpyDeviceToHost));
        std::vector<fdtd::cacc_t> h_Hzefu((size_t)(nxf + 1) * (size_t)(nzf1 + 1) * (size_t)(nfreq + 1)); CUDA_CHECK(cudaMemcpy(h_Hzefu.data(), Hzefu2_c, h_Hzefu.size() * sizeof(fdtd::cacc_t), cudaMemcpyDeviceToHost));
        std::vector<fdtd::cacc_t> h_Hzefd((size_t)(nxf + 1) * (size_t)(nzf1 + 1) * (size_t)(nfreq + 1)); CUDA_CHECK(cudaMemcpy(h_Hzefd.data(), Hzefd2_c, h_Hzefd.size() * sizeof(fdtd::cacc_t), cudaMemcpyDeviceToHost));
        std::vector<fdtd::cacc_t> h_Exefu((size_t)(nxf + 1) * (size_t)(nzf1 + 1) * (size_t)(nfreq + 1)); CUDA_CHECK(cudaMemcpy(h_Exefu.data(), Exefu2_c, h_Exefu.size() * sizeof(fdtd::cacc_t), cudaMemcpyDeviceToHost));
        std::vector<fdtd::cacc_t> h_Exefd((size_t)(nxf + 1) * (size_t)(nzf1 + 1) * (size_t)(nfreq + 1)); CUDA_CHECK(cudaMemcpy(h_Exefd.data(), Exefd2_c, h_Exefd.size() * sizeof(fdtd::cacc_t), cudaMemcpyDeviceToHost));
        std::vector<fdtd::cacc_t> h_Hxefu((size_t)(nxf1 + 1) * (size_t)(nzf + 1) * (size_t)(nfreq + 1)); CUDA_CHECK(cudaMemcpy(h_Hxefu.data(), Hxefu2_c, h_Hxefu.size() * sizeof(fdtd::cacc_t), cudaMemcpyDeviceToHost));
        std::vector<fdtd::cacc_t> h_Hxefd((size_t)(nxf1 + 1) * (size_t)(nzf + 1) * (size_t)(nfreq + 1)); CUDA_CHECK(cudaMemcpy(h_Hxefd.data(), Hxefd2_c, h_Hxefd.size() * sizeof(fdtd::cacc_t), cudaMemcpyDeviceToHost));
        std::vector<fdtd::cacc_t> h_Ezefu((size_t)(nxf1 + 1) * (size_t)(nzf + 1) * (size_t)(nfreq + 1)); CUDA_CHECK(cudaMemcpy(h_Ezefu.data(), Ezefu2_c, h_Ezefu.size() * sizeof(fdtd::cacc_t), cudaMemcpyDeviceToHost));
        std::vector<fdtd::cacc_t> h_Ezefd((size_t)(nxf1 + 1) * (size_t)(nzf + 1) * (size_t)(nfreq + 1)); CUDA_CHECK(cudaMemcpy(h_Ezefd.data(), Ezefd2_c, h_Ezefd.size() * sizeof(fdtd::cacc_t), cudaMemcpyDeviceToHost));
        // -------------------------------------------------------------------
        // E/H half-step time correction for the outer box (on by default, like the main box; FDTD_HALFSTEP_PHASE=0 disables it).
        //
        // At accumulate() time E is at t_n and H at t_n - dt/2, and the outer box shares phase[nf]
        // with the main box (RunningDftFluxBox::accumulate passes the same pointer), so the 12 H
        // accumulators of the outer box carry exactly the same e^{-i w dt/2} offset. It is multiplied
        // back here so that the outer box uses the same time convention as the corrected main box.
        //
        // s_hs defaults to 1.0 (FDTD_HALFSTEP_PHASE unset: correction on); only with s_hs == 0.0
        // (FDTD_HALFSTEP_PHASE=0) is no multiplication done.
        // -------------------------------------------------------------------
        if (s_hs != 0.0) {
            std::printf("HALFSTEP(QSCA2): all 12 outer-box H accumulators are also multiplied by exp(+i*%.6g*omega*dt/2)\n", s_hs);
            std::vector<fdtd::cacc_t>* hblk[12] = {
                &h_Hyeff, &h_Hyefb, &h_Hxeff, &h_Hxefb,
                &h_Hyefr, &h_Hyefl, &h_Hzefr, &h_Hzefl,
                &h_Hzefu, &h_Hzefd, &h_Hxefu, &h_Hxefd };
            // (first-dimension bound, second view dimension), matching the allocations in setup()
            const int nb1[12] = { nxf,  nxf,  nxf1, nxf1, nzf,  nzf,  nzf1, nzf1, nxf,  nxf,  nxf1, nxf1 };
            const int nb2[12] = { nyf1, nyf1, nyf,  nyf,  nyf1, nyf1, nyf,  nyf,  nzf1, nzf1, nzf,  nzf  };
            for (int nf = 1; nf <= nfreq; ++nf) {
                const double w  = 2.0 * pi_ * clight / (lambda_nm[nf] * 1.0e-9);
                const double th = 0.5 * s_hs * w * dt;
                const fdtd::cacc_t ph(std::cos(th), std::sin(th));
                for (int b = 0; b < 12; ++b)
                    for (int i = 1; i <= nb1[b]; ++i)
                        for (int k = 1; k <= nb2[b]; ++k)
                            (*hblk[b])[((size_t)i * ((size_t)nb2[b] + 1u) + (size_t)k)
                                       * ((size_t)nfreq + 1u) + (size_t)nf] *= ph;
            }
            std::fflush(stdout);
        }
        // ===================================================================
        // Near-to-far-field (NTFF) angular distribution from the outer box.
        //
        // Naming: the existing `ntff` / `tff` in this file are NOT near-to-far-field; they are the
        // flux-box index offsets. Far-field code uses the ff_ prefix.
        //
        // Switch FDTD_FARFIELD=<n_theta>: unset or <= 0 means not a single floating-point operation
        // here, and the time loop is untouched either way.
        //
        // This block runs after the half-step phase scaling above, so it uses the corrected H.
        //
        // Sample positions, in cells relative to the centre, in slot order (x, z, y) with
        // (I, J, K) = (x, z, y) indices (the Yee positions also used when filling MaterialGrid).
        // The letters J, K and the face indices Jf/Jb (z), Ir/Il (x), Ku/Kd (y) do not match their axes.
        //     Ex @ (I-ic+0.5, J-kc,     K-jc)
        //     Ez @ (I-ic,     J-kc+0.5, K-jc)
        //     Ey @ (I-ic,     J-kc,     K-jc+0.5)
        //     ic = (Nx+2)/2, kc = (Nz+2)/2, jc = (Ny+2)/2   (1 on the x PEC / y PMC plane)
        // On each face H has already been averaged along the normal onto the E plane, so each face
        // has two sub-lattices, each with co-located (E, H). The two sub-lattices are summed
        // separately, without interpolation.
        //
        // Surface currents with the true fields: J = n x H -> N, M = -n x E -> L.
        // The direction vectors rh, th_, ph_ and the potentials N, L are stored in slot order (x, z, y)
        // (index 0 = x, 1 = z, 2 = y), like the DPW vectors. That order is an odd permutation of
        // (x, y, z), so a cross product written in slot components needs an extra minus sign.
        //
        // Phase convention: the DFT kernel phase is multiplied by e^{-i w dt} each step, so the phasors
        // follow e^{+i w t}; the far-field factor is e^{+i k r.r'}. FDTD_FARFIELD_SIGN = -1 flips this
        // sign for a reverse test.
        // ===================================================================
        {
            const char* ff_env = std::getenv("FDTD_FARFIELD");
            const int ff_nth = ff_env ? std::atoi(ff_env) : 0;
            const char* ff_gpu_env=std::getenv("FDTD_NTFF_GPU");
            if(ff_gpu_env && (std::strcmp(ff_gpu_env,"1")!=0 || ff_nth<=0 || g_mg_devs.size()>1))
                throw std::runtime_error("FDTD_NTFF_GPU=1 requires active far field and a single GPU");
            if (ff_nth > 0) {
                const auto ff_start=std::chrono::steady_clock::now();
                std::unique_ptr<fdtd::ntff_gpu::Projection> ff_gpu;
                if(ff_gpu_env)ff_gpu.reset(new fdtd::ntff_gpu::Projection(g_sym_x,g_sym_y,
                    std::getenv("FDTD_SYM_BUG_FF")?-1.0:1.0));
                bool ff_collect=false;
                // ---- frequency: FDTD_FARFIELD_NF, else the one with the largest |SCA_derived| ----
                int ff_nf = 0;
                { const char* e = std::getenv("FDTD_FARFIELD_NF");
                  if (e) ff_nf = std::atoi(e);
                  if (ff_nf < 1 || ff_nf > nfreq) {
                      double best = -1.0;
                      for (int nf = 1; nf <= nfreq; ++nf)
                          if (std::fabs(SCA_derived[nf]) > best) { best = std::fabs(SCA_derived[nf]); ff_nf = nf; }
                  } }
                // ---- sign of the phase factor; test hook for a reverse test (unset = +1 = correct) ----
                double ff_sgn = 1.0;
                { const char* e = std::getenv("FDTD_FARFIELD_SIGN"); if (e) ff_sgn = std::atof(e); }

                const double ff_lam = lambda_nm[ff_nf] * 1.0e-9;
                const double ff_k   = 2.0 * pi_ * ff_sgn / ff_lam;
                const double ic = g_sym_x ? 1.0 : ((double)Nx + 2.0) / 2.0;   // with the x PEC plane the origin is on the plane
                const double kc = ((double)Nz + 2.0) / 2.0;
                const double jc = g_sym_y ? 1.0 : ((double)Ny + 2.0) / 2.0;   // likewise for the y PMC plane
                const int Jf = Nz - n2 + 2, Jb = n2;      // z index of the +z / -z faces
                const int Ir = Nx - n2 + 2, Il = n2;      // x index of the +x / -x faces
                const int Ku = Ny - n2 + 2, Kd = n2;      // y index of the +y / -y faces

                // N and L for a given direction r, over the surface actually simulated (half or quarter
                // of it with symmetry planes). The cut output and the solid-angle integral below both
                // call this, so there is only one copy of the face loops.
                auto ff_NL_half = [&](const double rh[3], fdtd::cacc_t N[3], fdtd::cacc_t L[3]) {
            for (int c = 0; c < 3; ++c) { N[c] = fdtd::cacc_t(0.0,0.0); L[c] = fdtd::cacc_t(0.0,0.0); }

            // phase factor of r.r' (r' given in cells, multiplied by the cell size, then by k);
            // the macro arguments YD, ZD, XD are the x, z, y offsets (slot order; the names do not match)
            // (the arguments are physical positions in m: PXH / PXE etc. below; uniform: offset in cells * spacing, the
            //  former (YD)*dx with the same bits)
            #define FF_PH(YD,ZD,XD) \
                ( [&]{ const double _d = ff_k * ((YD)*rh[0] + (ZD)*rh[1] + (XD)*rh[2]); \
                       return fdtd::cacc_t(std::cos(_d), std::sin(_d)); }() )
            // one sub-lattice contribution: N component CJ gets SJ*H, L component CM gets SM*E
            // (CJ, CM are slot indices: 0 = x, 1 = z, 2 = y)
            #define FF_ADD(HV,EV,YD,ZD,XD,DA,CJ,SJ,CM,SM) do { \
                if(ff_collect) { ff_gpu->add((YD),(ZD),(XD),(DA),(CJ),(SJ),(CM),(SM),(HV),(EV)); break; } \
                const fdtd::cacc_t _p = FF_PH(YD,ZD,XD) * (DA); \
                N[CJ] += (SJ) * (HV) * _p; \
                L[CM] += (SM) * (EV) * _p; } while (0)

            // Slot and sign of each surface-current term, J = n x H and M = -n x E, from src/storage_frame.hpp
            // (compile-time constants, exactly +-1.0; the comments at each face list the same terms by hand).
            // Name: face (zf/zb = +z/-z, xr/xl = +x/-x, yu/yd = +y/-y) + sub-lattice (A/B) + J or M.
            namespace sf = fdtd::sframe;
            constexpr sf::SlotSign zfAJ = sf::ntff_J(sf::FACE_ZHI, sf::AXIS_Y), zfAM = sf::ntff_M(sf::FACE_ZHI, sf::AXIS_X);
            constexpr sf::SlotSign zbAJ = sf::ntff_J(sf::FACE_ZLO, sf::AXIS_Y), zbAM = sf::ntff_M(sf::FACE_ZLO, sf::AXIS_X);
            constexpr sf::SlotSign zfBJ = sf::ntff_J(sf::FACE_ZHI, sf::AXIS_X), zfBM = sf::ntff_M(sf::FACE_ZHI, sf::AXIS_Y);
            constexpr sf::SlotSign zbBJ = sf::ntff_J(sf::FACE_ZLO, sf::AXIS_X), zbBM = sf::ntff_M(sf::FACE_ZLO, sf::AXIS_Y);
            constexpr sf::SlotSign xrAJ = sf::ntff_J(sf::FACE_XHI, sf::AXIS_Y), xrAM = sf::ntff_M(sf::FACE_XHI, sf::AXIS_Z);
            constexpr sf::SlotSign xlAJ = sf::ntff_J(sf::FACE_XLO, sf::AXIS_Y), xlAM = sf::ntff_M(sf::FACE_XLO, sf::AXIS_Z);
            constexpr sf::SlotSign xrBJ = sf::ntff_J(sf::FACE_XHI, sf::AXIS_Z), xrBM = sf::ntff_M(sf::FACE_XHI, sf::AXIS_Y);
            constexpr sf::SlotSign xlBJ = sf::ntff_J(sf::FACE_XLO, sf::AXIS_Z), xlBM = sf::ntff_M(sf::FACE_XLO, sf::AXIS_Y);
            constexpr sf::SlotSign yuAJ = sf::ntff_J(sf::FACE_YHI, sf::AXIS_Z), yuAM = sf::ntff_M(sf::FACE_YHI, sf::AXIS_X);
            constexpr sf::SlotSign ydAJ = sf::ntff_J(sf::FACE_YLO, sf::AXIS_Z), ydAM = sf::ntff_M(sf::FACE_YLO, sf::AXIS_X);
            constexpr sf::SlotSign yuBJ = sf::ntff_J(sf::FACE_YHI, sf::AXIS_X), yuBM = sf::ntff_M(sf::FACE_YHI, sf::AXIS_Z);
            constexpr sf::SlotSign ydBJ = sf::ntff_J(sf::FACE_YLO, sf::AXIS_X), ydBM = sf::ntff_M(sf::FACE_YLO, sf::AXIS_Z);
            // cell face areas of the +-z, +-x and +-y faces: the product of the two tangential widths of each sample
            // (FaceGeom; uniform: dx*dy, dz*dy, dx*dz with the same bits), times the flux-box edge weight of the
            // integer-node tangential index (flux_edge_factor, FDTD_FLUX_EDGE_W; default 0.5, 1 = legacy)
            // positions along x / y / z of half (H) and integer (E) nodes, relative to the centre (FaceGeom)
            auto PXH = [&](int I_) { return fg.graded ? fg.pHx[I_] : ((double)I_-ic+0.5)*dx; };
            auto PXE = [&](int I_) { return fg.graded ? fg.pEx[I_] : ((double)I_-ic)*dx; };
            auto PZH = [&](int J_) { return fg.graded ? fg.pHz[J_] : ((double)J_-kc+0.5)*dz; };
            auto PZE = [&](int J_) { return fg.graded ? fg.pEz[J_] : ((double)J_-kc)*dz; };
            auto PYH = [&](int K_) { return fg.graded ? fg.pHy[K_] : ((double)K_-jc+0.5)*dy; };
            auto PYE = [&](int K_) { return fg.graded ? fg.pEy[K_] : ((double)K_-jc)*dy; };

            // ---------- +-z faces: n = +-z (front = +z, back = -z) ----------
            // Sub-lattice A: (Ex, Hy) @ (I-ic+0.5, J-kc, K-jc)
            //   n x H:  z x y = -x     => J_x = -Hy(front) / +Hy(back)     (slot 0)
            //  -n x E: -(z x x) = -y   => M_y = -Ex(front) / +Ex(back)     (slot 2)
            // On the y PMC plane (j == 1) the cells get half weight.
            for (int i = 1; i <= nxf; ++i) for (int j = 1; j <= nyf1; ++j) {
                const int I = i + (g_sym_x ? 0 : t2), K = j + (g_sym_y ? 0 : t2);
                FF_ADD(AT(h_Hyeff,nyf1,nfreq,i,j,ff_nf), AT(h_Exeff,nyf1,nfreq,i,j,ff_nf),
                       PXH(I), PZE(Jf), PYE(K), flux_edge_factor(j, nyf1, g_sym_y) * (g_sym_y && j == 1 ? 0.5 : 1.0) * (fg.wHx[I]*fg.wEy[K]), zfAJ.slot, zfAJ.sign, zfAM.slot, zfAM.sign);
                FF_ADD(AT(h_Hyefb,nyf1,nfreq,i,j,ff_nf), AT(h_Exefb,nyf1,nfreq,i,j,ff_nf),
                       PXH(I), PZE(Jb), PYE(K), flux_edge_factor(j, nyf1, g_sym_y) * (g_sym_y && j == 1 ? 0.5 : 1.0) * (fg.wHx[I]*fg.wEy[K]), zbAJ.slot, zbAJ.sign, zbAM.slot, zbAM.sign);
            }
            // Sub-lattice B: (Ey, Hx) @ (I-ic, J-kc, K-jc+0.5)
            //   n x H:  z x x = +y     => J_y = +Hx(front) / -Hx(back)     (slot 2)
            //  -n x E: -(z x y) = +x   => M_x = +Ey(front) / -Ey(back)     (slot 0)
            for (int i = 1; i <= nxf1; ++i) for (int j = 1; j <= nyf; ++j) {
                const int I = i + (g_sym_x ? 0 : t2), K = j + (g_sym_y ? 0 : t2);
                FF_ADD(AT(h_Hxeff,nyf,nfreq,i,j,ff_nf), AT(h_Eyeff,nyf,nfreq,i,j,ff_nf),
                       PXE(I), PZE(Jf), PYH(K), flux_edge_factor(i, nxf1, g_sym_x) * (fg.wEx[I]*fg.wHy[K]), zfBJ.slot, zfBJ.sign, zfBM.slot, zfBM.sign);
                FF_ADD(AT(h_Hxefb,nyf,nfreq,i,j,ff_nf), AT(h_Eyefb,nyf,nfreq,i,j,ff_nf),
                       PXE(I), PZE(Jb), PYH(K), flux_edge_factor(i, nxf1, g_sym_x) * (fg.wEx[I]*fg.wHy[K]), zbBJ.slot, zbBJ.sign, zbBM.slot, zbBM.sign);
            }
            // ---------- +-x faces: n = +-x (right = +x, left = -x; the -x face is absent with the x PEC plane) ----------
            // Sub-lattice A: (Ez, Hy) @ (I-ic, J-kc+0.5, K-jc)
            //   n x H:  x x y = +z     => J_z = +Hy(right) / -Hy(left)     (slot 1)
            //  -n x E: -(x x z) = +y   => M_y = +Ez(right) / -Ez(left)     (slot 2)
            // On the y PMC plane (j == 1) the cells get half weight.
            for (int k = 1; k <= nzf; ++k) for (int j = 1; j <= nyf1; ++j) {
                const int J = k + t2, K = j + (g_sym_y ? 0 : t2);
                FF_ADD(AT(h_Hyefr,nyf1,nfreq,k,j,ff_nf), AT(h_Ezefr,nyf1,nfreq,k,j,ff_nf),
                       PXE(Ir), PZH(J), PYE(K), flux_edge_factor(j, nyf1, g_sym_y) * (g_sym_y && j == 1 ? 0.5 : 1.0) * (fg.wHz[J]*fg.wEy[K]), xrAJ.slot, xrAJ.sign, xrAM.slot, xrAM.sign);
                if (!g_sym_x) FF_ADD(AT(h_Hyefl,nyf1,nfreq,k,j,ff_nf), AT(h_Ezefl,nyf1,nfreq,k,j,ff_nf),
                       PXE(Il), PZH(J), PYE(K), flux_edge_factor(j, nyf1, g_sym_y) * (g_sym_y && j == 1 ? 0.5 : 1.0) * (fg.wHz[J]*fg.wEy[K]), xlAJ.slot, xlAJ.sign, xlAM.slot, xlAM.sign);
            }
            // Sub-lattice B: (Ey, Hz) @ (I-ic, J-kc, K-jc+0.5)
            //   n x H:  x x z = -y     => J_y = -Hz(right) / +Hz(left)     (slot 2)
            //  -n x E: -(x x y) = -z   => M_z = -Ey(right) / +Ey(left)     (slot 1)
            for (int k = 1; k <= nzf1; ++k) for (int j = 1; j <= nyf; ++j) {
                const int J = k + t2, K = j + (g_sym_y ? 0 : t2);
                FF_ADD(AT(h_Hzefr,nyf,nfreq,k,j,ff_nf), AT(h_Eyefr,nyf,nfreq,k,j,ff_nf),
                       PXE(Ir), PZE(J), PYH(K), flux_edge_factor(k, nzf1, false) * (fg.wEz[J]*fg.wHy[K]), xrBJ.slot, xrBJ.sign, xrBM.slot, xrBM.sign);
                if (!g_sym_x) FF_ADD(AT(h_Hzefl,nyf,nfreq,k,j,ff_nf), AT(h_Eyefl,nyf,nfreq,k,j,ff_nf),
                       PXE(Il), PZE(J), PYH(K), flux_edge_factor(k, nzf1, false) * (fg.wEz[J]*fg.wHy[K]), xlBJ.slot, xlBJ.sign, xlBM.slot, xlBM.sign);
            }
            // ---------- +-y faces: n = +-y (up = +y, down = -y; the -y face is absent with the y PMC plane) ----------
            // Sub-lattice A: (Ex, Hz) @ (I-ic+0.5, J-kc, K-jc)
            //   n x H:  y x z = +x     => J_x = +Hz(up) / -Hz(down)        (slot 0)
            //  -n x E: -(y x x) = +z   => M_z = +Ex(up) / -Ex(down)        (slot 1)
            for (int i = 1; i <= nxf; ++i) for (int k = 1; k <= nzf1; ++k) {
                const int I = i + (g_sym_x ? 0 : t2), J = k + t2;
                FF_ADD(AT(h_Hzefu,nzf1,nfreq,i,k,ff_nf), AT(h_Exefu,nzf1,nfreq,i,k,ff_nf),
                       PXH(I), PZE(J), PYE(Ku), flux_edge_factor(k, nzf1, false) * (fg.wHx[I]*fg.wEz[J]), yuAJ.slot, yuAJ.sign, yuAM.slot, yuAM.sign);
                if (!g_sym_y) FF_ADD(AT(h_Hzefd,nzf1,nfreq,i,k,ff_nf), AT(h_Exefd,nzf1,nfreq,i,k,ff_nf),
                       PXH(I), PZE(J), PYE(Kd), flux_edge_factor(k, nzf1, false) * (fg.wHx[I]*fg.wEz[J]), ydAJ.slot, ydAJ.sign, ydAM.slot, ydAM.sign);
            }
            // Sub-lattice B: (Ez, Hx) @ (I-ic, J-kc+0.5, K-jc)
            //   n x H:  y x x = -z     => J_z = -Hx(up) / +Hx(down)        (slot 1)
            //  -n x E: -(y x z) = -x   => M_x = -Ez(up) / +Ez(down)        (slot 0)
            for (int i = 1; i <= nxf1; ++i) for (int k = 1; k <= nzf; ++k) {
                const int I = i + (g_sym_x ? 0 : t2), J = k + t2;
                FF_ADD(AT(h_Hxefu,nzf,nfreq,i,k,ff_nf), AT(h_Ezefu,nzf,nfreq,i,k,ff_nf),
                       PXE(I), PZH(J), PYE(Ku), flux_edge_factor(i, nxf1, g_sym_x) * (fg.wEx[I]*fg.wHz[J]), yuBJ.slot, yuBJ.sign, yuBM.slot, yuBM.sign);
                if (!g_sym_y) FF_ADD(AT(h_Hxefd,nzf,nfreq,i,k,ff_nf), AT(h_Ezefd,nzf,nfreq,i,k,ff_nf),
                       PXE(I), PZH(J), PYE(Kd), flux_edge_factor(i, nxf1, g_sym_x) * (fg.wEx[I]*fg.wHz[J]), ydBJ.slot, ydBJ.sign, ydBM.slot, ydBM.sign);
            }
            #undef FF_ADD
            #undef FF_PH
                };
                if(ff_gpu) {
                    const double origin[3]={0.0,0.0,0.0};fdtd::cacc_t unusedN[3],unusedL[3];
                    ff_collect=true;ff_NL_half(origin,unusedN,unusedL);ff_collect=false;
                    ff_gpu->upload();
                }
                // With symmetry planes, the full-surface potentials are the sum over the mirror images of the
                // simulated part; R reflects the direction and the vector components (slot 0 for the x
                // PEC plane, slot 2 for the y PMC plane). Without symmetry this is just ff_NL_half.
                // FDTD_SYM_BUG_FF: test hook for a reverse test (wrong image sign); never set in production.
                const double ff_bug = std::getenv("FDTD_SYM_BUG_FF") ? -1.0 : 1.0;
                auto ff_NL = [&](const double rh[3], fdtd::cacc_t N[3], fdtd::cacc_t L[3]) {
                    if(ff_gpu) { ff_gpu->next(rh,N,L);return; }
                    if (!g_sym_x && !g_sym_y) { ff_NL_half(rh, N, L); return; }
                    for (int c = 0; c < 3; ++c) { N[c] = fdtd::cacc_t(0.0,0.0); L[c] = fdtd::cacc_t(0.0,0.0); }
                    for (int sx = 0; sx <= (g_sym_x ? 1 : 0); ++sx) for (int sy = 0; sy <= (g_sym_y ? 1 : 0); ++sy) {
                        const double r2[3] = { sx ? -rh[0] : rh[0], rh[1], sy ? -rh[2] : rh[2] };
                        fdtd::cacc_t Nh[3], Lh[3];
                        ff_NL_half(r2, Nh, Lh);
                        double fN = 1.0, fL = 1.0;
                        if (sx) { fN *= -1.0 * ff_bug; }   // PEC x-plane: N_img = -R N_h(R r), L_img = +R L_h(R r)
                        if (sy) { fL *= -1.0; }            // PMC y-plane: N_img = +R N_h(R r), L_img = -R L_h(R r)
                        for (int c = 0; c < 3; ++c) {
                            const double rs = ((c == fdtd::sframe::SLOT_X && sx) || (c == fdtd::sframe::SLOT_Y && sy)) ? -1.0 : 1.0;
                            N[c] += (fN * rs) * Nh[c];
                            L[c] += (fL * rs) * Lh[c];
                        }
                    }
                };

                std::printf("# FARFIELD  n2=%d  n_theta=%d  nf=%d  lambda_nm=%.4f  sign=%+.1f\n",
                            n2, ff_nth, ff_nf, lambda_nm[ff_nf], ff_sgn);
                std::printf("# plane 'E' = the x-z plane (contains the incident E and k; Mie |S2|)\n");
                std::printf("# plane 'H' = the z-y plane (contains the incident H and k; Mie |S1|)\n");
                std::printf("# plane  theta_deg  absF  reF_theta  imF_theta  reF_phi  imF_phi\n");

                double ff_f0[2] = { 0.0, 0.0 };   // |F| at theta = 0 for each of the two planes (self-check)

                if(ff_gpu) {
                    std::vector<fdtd::ntff_gpu::Direction> directions;
                    for(int pl=0;pl<2;++pl)for(int it=0;it<ff_nth;++it) {
                        const double th=pi_*(double)it/(double)(ff_nth-1>0?ff_nth-1:1);
                        const double st=std::sin(th),ct=std::cos(th);
                        fdtd::ntff_gpu::Direction d{};
                        if(pl==0) { d.v[0]=st;d.v[1]=ct;d.v[2]=0.0; }
                        else { d.v[0]=0.0;d.v[1]=ct;d.v[2]=st; }
                        if(g_ff_frame) {
                            const double* U=g_ff_u;const double* E_=g_ff_e;double A[3];
                            if(pl==0) { A[0]=E_[0];A[1]=E_[1];A[2]=E_[2]; }
                            else fdtd::sframe::cross_storage(U,E_,A);
                            for(int q=0;q<3;++q)d.v[q]=ct*U[q]+st*A[q];
                        }
                        directions.push_back(d);
                    }
                    ff_gpu->prepare(directions,ff_k);
                }
                for (int pl = 0; pl < 2; ++pl) {
                    for (int it = 0; it < ff_nth; ++it) {
                        const double th = pi_ * (double)it / (double)(ff_nth - 1 > 0 ? ff_nth - 1 : 1);
                        const double st = std::sin(th), ct = std::cos(th);
                        // Fixed frame: the incident line is driven at the low-z end (Hyinc[4] = pulse),
                        // so k // +z, E // x, H // y. theta is measured from the forward direction (+z).
                        // Components below are in slot order (x, z, y):
                        //   pl=0 (E-plane = x-z): r=(st, ct, 0)   theta=(ct, -st, 0)   => phi = +y
                        //   pl=1 (H-plane = y-z): r=(0, ct, st)   theta=(0, -st, ct)   => phi = -x
                        // (literals kept; tests/unit/storage_frame_test.cc checks them with fdtd::sframe::cross_storage)
                        double rh[3], th_[3], ph_[3];
                        if (pl == 0) { rh[0]=st; rh[1]=ct; rh[2]=0.0;  th_[0]=ct; th_[1]=-st; th_[2]=0.0; }
                        else         { rh[0]=0.0; rh[1]=ct; rh[2]=st;  th_[0]=0.0; th_[1]=-st; th_[2]=ct; }
                        if (g_ff_frame) {   // same construction, in the incidence frame: A = e (E-plane) or u x e (H-plane)
                            const double* U = g_ff_u; const double* E_ = g_ff_e;
                            double A[3];
                            if (pl == 0) { A[0] = E_[0]; A[1] = E_[1]; A[2] = E_[2]; }
                            else fdtd::sframe::cross_storage(U, E_, A);   // u x e in slot order (det(P) = -1 applied there)
                            for (int q = 0; q < 3; ++q) { rh[q] = ct * U[q] + st * A[q]; th_[q] = -st * U[q] + ct * A[q]; }
                        }
                        // phi = r x theta (right-handed spherical basis). The components are in slot order (x, z, y),
                        // an odd permutation of (x, y, z); cross_storage applies the resulting minus sign.
                        fdtd::sframe::cross_storage(rh, th_, ph_);

                        fdtd::cacc_t N[3], L[3];
                        ff_NL(rh, N, L);

                        // ---- project onto theta / phi to get the far-field amplitude ----
                        //   E_theta = -(ik/4pi)( L_phi + eta N_theta )
                        //   E_phi   = +(ik/4pi)( L_theta - eta N_phi )
                        fdtd::cacc_t Nt(0.0,0.0), Np(0.0,0.0), Lt(0.0,0.0), Lp(0.0,0.0);
                        for (int c = 0; c < 3; ++c) {
                            Nt += N[c] * th_[c]; Np += N[c] * ph_[c];
                            Lt += L[c] * th_[c]; Lp += L[c] * ph_[c];
                        }
                        const fdtd::cacc_t ik4(0.0, ff_k / (4.0 * pi_));
                        const fdtd::cacc_t Fth = -ik4 * (Lp + eta * Nt);
                        const fdtd::cacc_t Fph =  ik4 * (Lt - eta * Np);
                        const double aF = std::sqrt((Fth*thrust::conj(Fth)).real()
                                                  + (Fph*thrust::conj(Fph)).real());
                        if (it == 0) ff_f0[pl] = aF;
                        std::printf("FF %c %10.4f %16.8e %16.8e %16.8e %16.8e %16.8e\n",
                                    pl == 0 ? 'E' : 'H', th * 180.0 / pi_, aF,
                                    Fth.real(), Fth.imag(), Fph.real(), Fph.imag());
                    }
                }
                // ---- reference-free self-check: Mie identity S1(0) = S2(0) ----
                // Forward scattering does not depend on the scattering plane, so both planes must give the
                // same |F| at theta = 0. It catches flipped normals, wrong component pairing, a wrong phase
                // origin and wrong sub-lattice offsets. If it fails, nothing else here can be trusted.
                {
                    const double a = ff_f0[0], b = ff_f0[1];
                    const double den = (std::fabs(a) + std::fabs(b)) * 0.5;
                    const double rel = (den > 0.0) ? std::fabs(a - b) / den : 0.0;
                    std::printf("# FARFIELD_SELFCHECK  |F|(E,0)=%.8e  |F|(H,0)=%.8e  rel_diff=%.3e"
                                "   (Mie identity S1(0)=S2(0), independent of the reference solution)\n", a, b, rel);
                }
                std::fflush(stdout);

                // ===============================================================
                // Solid-angle integral => an independent Q_sca (FDTD_FARFIELD_QUAD=<Nth>[x<Nphi>]).
                //
                // Uses the same ff_NL as the cuts above. The sphere is parametrized with theta measured
                // from the third slot of the (x, z, y) order, i.e. from +y. The integral covers the
                // whole sphere, so it does not depend on where "forward" points, and the cut convention is
                // deliberately not reused.
                // rh2, th2 are the textbook spherical basis (polar axis = slot 2 = y) written in slot components;
                // ph2 is r x theta, which in the odd slot order (x, z, y) is minus the textbook expression.
                // Gauss-Legendre in cos(theta), midpoint rule in phi.
                //
                // Normalization as in QSCA2:
                //   norm   = (eta * |snc[nf]|^2 / 2) * (pi * radius^2)
                //   Q_NTFF = [ (1/(2*eta)) * oint |F|^2 dOmega ] / norm
                // ===============================================================
                if (const char* qe = std::getenv("FDTD_FARFIELD_QUAD")) {
                    int Nth = std::atoi(qe), Nph = 0;
                    // find the 'x' by hand instead of std::strchr, to avoid depending on <cstring>
                    for (const char* pq = qe; *pq; ++pq) if (*pq == 'x') { Nph = std::atoi(pq + 1); break; }
                    if (Nth > 0) {
                        if (Nph <= 0) Nph = 2 * Nth;
                        // ---- Gauss-Legendre nodes/weights, computed by Newton iteration (no table) ----
                        std::vector<double> gx(Nth), gw(Nth);
                        for (int i = 0; i < Nth; ++i) {
                            double y = std::cos(pi_ * ((double)i + 0.75) / ((double)Nth + 0.5)), pp = 0.0, y1;
                            for (int it2 = 0; it2 < 100; ++it2) {
                                double p1 = 1.0, p2 = 0.0;
                                for (int k = 0; k < Nth; ++k) {
                                    double p3 = p2; p2 = p1;
                                    p1 = ((2.0 * k + 1.0) * y * p2 - (double)k * p3) / ((double)k + 1.0);
                                }
                                pp = (double)Nth * (y * p1 - p2) / (y * y - 1.0);
                                y1 = y; y = y1 - p1 / pp;
                                if (std::fabs(y - y1) < 1e-15) break;
                            }
                            gx[i] = y; gw[i] = 2.0 / ((1.0 - y * y) * pp * pp);
                        }
                        const double dphi = 2.0 * pi_ / (double)Nph;
                        if(ff_gpu) {
                            std::vector<fdtd::ntff_gpu::Direction> directions;
                            for(int i=0;i<Nth;++i) {
                                const double ct2=gx[i],st2=std::sqrt(1.0-ct2*ct2);
                                for(int jp=0;jp<Nph;++jp) {
                                    const double phv=dphi*((double)jp+0.5);
                                    const double cp=std::cos(phv),sp=std::sin(phv);
                                    directions.push_back({{st2*cp,st2*sp,ct2}});
                                }
                            }
                            ff_gpu->prepare(directions,ff_k);
                        }
                        double acc = 0.0;
                        for (int i = 0; i < Nth; ++i) {
                            const double ct2 = gx[i], st2 = std::sqrt(1.0 - ct2 * ct2);
                            for (int jp = 0; jp < Nph; ++jp) {
                                const double phv = dphi * ((double)jp + 0.5);
                                const double cp = std::cos(phv), sp = std::sin(phv);
                                double rh2[3]  = { st2 * cp, st2 * sp, ct2 };
                                double th2[3]  = { ct2 * cp, ct2 * sp, -st2 };
                                // r x theta; negated because the slot order is odd. Kept as the closed form (a cross_storage
                                // call would round differently); tests/unit/storage_frame_test.cc checks it against
                                // fdtd::sframe::cross_storage(rh2, th2).
                                double ph2[3]  = { sp,       -cp,       0.0 };
                                fdtd::cacc_t N2[3], L2[3];
                                ff_NL(rh2, N2, L2);
                                fdtd::cacc_t Nt2(0.0,0.0), Np2(0.0,0.0), Lt2(0.0,0.0), Lp2(0.0,0.0);
                                for (int c = 0; c < 3; ++c) {
                                    Nt2 += N2[c] * th2[c]; Np2 += N2[c] * ph2[c];
                                    Lt2 += L2[c] * th2[c]; Lp2 += L2[c] * ph2[c];
                                }
                                const fdtd::cacc_t ik4b(0.0, ff_k / (4.0 * pi_));
                                const fdtd::cacc_t Fth2 = -ik4b * (Lp2 + eta * Nt2);
                                const fdtd::cacc_t Fph2 =  ik4b * (Lt2 - eta * Np2);
                                acc += gw[i] * dphi * ((Fth2 * thrust::conj(Fth2)).real()
                                                     + (Fph2 * thrust::conj(Fph2)).real());
                            }
                        }
                        // Unnormalized integral (an analytic-dipole test checks it against (k^2/4pi eps0)^2 * 8pi/3)
                        std::printf("# FARFIELD_QUAD  nf=%d  lambda_nm=%.4f  Nth=%d  Nphi=%d\n",
                                    ff_nf, lambda_nm[ff_nf], Nth, Nph);
                        std::printf("QUAD_INTEGRAL %d %d %.10e\n", Nth, Nph, acc);
                        // normalization: the same expression as QSCA2
                        double sn2q = (snc[ff_nf] * thrust::conj(snc[ff_nf])).real();
                        if (sn2q <= DBL_MIN) sn2q = DBL_MIN;
                        const double normq = (eta * sn2q / 2.0) * (pi_ * radius * radius);
                        std::printf("QUAD_QSCA %d %d %.10e\n", Nth, Nph, (acc / (2.0 * eta)) / normq);
                        std::fflush(stdout);
                    }
                }
                // Release GPU workspace before stopping the inclusive NTFF timer.
                ff_gpu.reset();
                if(std::getenv("FDTD_NTFF_TIMING")) {
                    const double sec=std::chrono::duration<double>(std::chrono::steady_clock::now()-ff_start).count();
                    std::printf("[NTFF-TIME] backend=%s wall_s=%.9f\n",ff_gpu_env?"gpu-zgemm":"cpu",sec);
                }

            }
        }
        std::printf("# QSCA2  n2=%d\n# lambda_nm  Qsca_outer  Qsca_derived  rel_diff\n", n2);
        double worst = 0.0, scal = 0.0;
        for (int nf = 1; nf <= nfreq; ++nf) if (std::fabs(SCA_derived[nf]) > scal) scal = std::fabs(SCA_derived[nf]);
        for (int nf = 1; nf <= nfreq; ++nf) {
            // per-frequency normalization, the same expression as for the main flux box
            double sn2 = (snc[nf] * thrust::conj(snc[nf])).real();
            if (sn2 <= DBL_MIN) sn2 = DBL_MIN;
            const double norm = (eta * sn2 / 2.0) * (pi_ * radius * radius);
            double jf = 0.0, jb = 0.0, jr = 0.0, jl = 0.0, ju = 0.0, jd = 0.0;
            for (int i = 1; i <= nxf;  ++i) for (int j = 1; j <= nyf1; ++j) {
                jf += flux_edge_factor(j, nyf1, g_sym_y) * (g_sym_y && j == 1 ? 0.5 : 1.0) * fg.wHx[Ix(i)]*fg.wEy[Jy(j)]*0.5*(AT(h_Exeff,nyf1,nfreq,i,j,nf) * thrust::conj(AT(h_Hyeff,nyf1,nfreq,i,j,nf))).real();   // half weight on the y PMC plane (j == 1)
                jb -= flux_edge_factor(j, nyf1, g_sym_y) * (g_sym_y && j == 1 ? 0.5 : 1.0) * fg.wHx[Ix(i)]*fg.wEy[Jy(j)]*0.5*(AT(h_Exefb,nyf1,nfreq,i,j,nf) * thrust::conj(AT(h_Hyefb,nyf1,nfreq,i,j,nf))).real();
            }
            for (int i = 1; i <= nxf1; ++i) for (int j = 1; j <= nyf;  ++j) {
                jf -= flux_edge_factor(i, nxf1, g_sym_x) * fg.wEx[Ix(i)]*fg.wHy[Jy(j)]*0.5*(AT(h_Eyeff,nyf,nfreq,i,j,nf) * thrust::conj(AT(h_Hxeff,nyf,nfreq,i,j,nf))).real();
                jb += flux_edge_factor(i, nxf1, g_sym_x) * fg.wEx[Ix(i)]*fg.wHy[Jy(j)]*0.5*(AT(h_Eyefb,nyf,nfreq,i,j,nf) * thrust::conj(AT(h_Hxefb,nyf,nfreq,i,j,nf))).real();
            }
#ifdef FDTD_QSCA2_BUG_SIGN
            jf = -jf;   // test hook for a reverse test: flips the +z face sign; never defined in production
#endif
            for (int k = 1; k <= nzf;  ++k) for (int j = 1; j <= nyf1; ++j) {
                jr -= flux_edge_factor(j, nyf1, g_sym_y) * (g_sym_y && j == 1 ? 0.5 : 1.0) * fg.wHz[Kz(k)]*fg.wEy[Jy(j)]*0.5*(AT(h_Ezefr,nyf1,nfreq,k,j,nf) * thrust::conj(AT(h_Hyefr,nyf1,nfreq,k,j,nf))).real();
                if (!g_sym_x) jl += flux_edge_factor(j, nyf1, g_sym_y) * (g_sym_y && j == 1 ? 0.5 : 1.0) * fg.wHz[Kz(k)]*fg.wEy[Jy(j)]*0.5*(AT(h_Ezefl,nyf1,nfreq,k,j,nf) * thrust::conj(AT(h_Hyefl,nyf1,nfreq,k,j,nf))).real();
            }
            for (int k = 1; k <= nzf1; ++k) for (int j = 1; j <= nyf;  ++j) {
                jr += flux_edge_factor(k, nzf1, false) * fg.wEz[Kz(k)]*fg.wHy[Jy(j)]*0.5*(AT(h_Eyefr,nyf,nfreq,k,j,nf) * thrust::conj(AT(h_Hzefr,nyf,nfreq,k,j,nf))).real();
                if (!g_sym_x) jl -= flux_edge_factor(k, nzf1, false) * fg.wEz[Kz(k)]*fg.wHy[Jy(j)]*0.5*(AT(h_Eyefl,nyf,nfreq,k,j,nf) * thrust::conj(AT(h_Hzefl,nyf,nfreq,k,j,nf))).real();   // no -x face with the x PEC plane
            }
            for (int i = 1; i <= nxf;  ++i) for (int k = 1; k <= nzf1; ++k) {
                ju -= flux_edge_factor(k, nzf1, false) * fg.wHx[Ix(i)]*fg.wEz[Kz(k)]*0.5*(AT(h_Exefu,nzf1,nfreq,i,k,nf) * thrust::conj(AT(h_Hzefu,nzf1,nfreq,i,k,nf))).real();
                if (!g_sym_y) jd += flux_edge_factor(k, nzf1, false) * fg.wHx[Ix(i)]*fg.wEz[Kz(k)]*0.5*(AT(h_Exefd,nzf1,nfreq,i,k,nf) * thrust::conj(AT(h_Hzefd,nzf1,nfreq,i,k,nf))).real();   // no -y face with the y PMC plane
            }
            for (int i = 1; i <= nxf1; ++i) for (int k = 1; k <= nzf;  ++k) {
                ju += flux_edge_factor(i, nxf1, g_sym_x) * fg.wEx[Ix(i)]*fg.wHz[Kz(k)]*0.5*(AT(h_Ezefu,nzf,nfreq,i,k,nf) * thrust::conj(AT(h_Hxefu,nzf,nfreq,i,k,nf))).real();
                if (!g_sym_y) jd -= flux_edge_factor(i, nxf1, g_sym_x) * fg.wEx[Ix(i)]*fg.wHz[Kz(k)]*0.5*(AT(h_Ezefd,nzf,nfreq,i,k,nf) * thrust::conj(AT(h_Hxefd,nzf,nfreq,i,k,nf))).real();
            }
            // ABSX is -(sum)/norm (net inflow); scattered power is net outflow, hence +(sum)/norm here.
            // Each symmetry plane halves the simulated surface, so the result is doubled per plane.
            QSCA2[nf] = (jf + jb + jr + jl + ju + jd) / norm;
            if (!std::getenv("FDTD_SYM_BUG_Q2")) {   // FDTD_SYM_BUG_Q2: test hook for a reverse test; never set in production
                if (g_sym_x) QSCA2[nf] *= 2.0;
                if (g_sym_y) QSCA2[nf] *= 2.0;
            }
            const double rd = (scal > 0.0) ? std::fabs(QSCA2[nf] - SCA_derived[nf]) / scal : 0.0;
            if (rd > worst) worst = rd;
            std::printf("%12.4f %16.8e %16.8e %12.4e\n", lambda_nm[nf], QSCA2[nf], SCA_derived[nf], rd);
        }
        std::printf("QSCA2_SUMMARY n2=%d  max_abs_Qsca_outer=%.8e  max_rel_diff_vs_derived=%.8e\n",
                    n2, [&]{ double m=0.0; for (int nf=1; nf<=nfreq; ++nf) if (std::fabs(QSCA2[nf])>m) m=std::fabs(QSCA2[nf]); return m; }(), worst);
        std::fflush(stdout);
    }
};

struct RunningDftFluxBox final : public fdtd::IDftBackend {
    // The volume monitor lives in the same backend, so the caller still makes one accumulate() call.
    VolumeDftMonitor volume;
    // --design: the region DFT monitors (empty without --design); the same accumulate_tail() call runs them
    std::vector<RegionDft*> regions;
    // independent-Qsca outer box (off by default)
    ScatteredFluxBox sca2;

    // --- phase table and incident field ---
    fdtd::cacc_t* phase = nullptr;
    fdtd::cacc_t* wstep = nullptr;
    fdtd::cacc_t* snc = nullptr;
    fdtd::cacc_t* Hyinceff_c = nullptr;
    fdtd::cacc_t* Hyincefb_c = nullptr;
    fdtd::cacc_t* Exinceff_c = nullptr;
    fdtd::cacc_t* Exincefb_c = nullptr;
    fdtd::real_t* Hyinc = nullptr;
    fdtd::real_t* Exinc = nullptr;
    const fdtd::real_t* pulse_table = nullptr;   // device-side pulse table
    const int* step_dev = nullptr;               // device-side step counter
    cudaStream_t stream = nullptr;
    fdtd::cacc_t* Hyincefr_c = nullptr;
    fdtd::cacc_t* Hyincefl_c = nullptr;
    fdtd::cacc_t* Exincefu_c = nullptr;
    fdtd::cacc_t* Exincefd_c = nullptr;
    // --- accumulator and field views (shapes come from the single layout definition) ---
    fdtd::View3<fdtd::cacc_t> v_Hyeff_c;
    fdtd::View3<fdtd::cacc_t> v_Hyefb_c;
    fdtd::View3<fdtd::cacc_t> v_Exeff_c;
    fdtd::View3<fdtd::cacc_t> v_Exefb_c;
    fdtd::View3<fdtd::real_t> v_Hy;
    fdtd::View3<fdtd::real_t> v_Ex;
    fdtd::View3<fdtd::cacc_t> v_Hxeff_c;
    fdtd::View3<fdtd::cacc_t> v_Hxefb_c;
    fdtd::View3<fdtd::cacc_t> v_Eyeff_c;
    fdtd::View3<fdtd::cacc_t> v_Eyefb_c;
    fdtd::View3<fdtd::real_t> v_Hx;
    fdtd::View3<fdtd::real_t> v_Ey;
    fdtd::View3<fdtd::cacc_t> v_Hyefr_c;
    fdtd::View3<fdtd::cacc_t> v_Hyefl_c;
    fdtd::View3<fdtd::cacc_t> v_Ezefr_c;
    fdtd::View3<fdtd::cacc_t> v_Ezefl_c;
    fdtd::View3<fdtd::real_t> v_Ez;
    fdtd::View3<fdtd::cacc_t> v_Hzefr_c;
    fdtd::View3<fdtd::cacc_t> v_Hzefl_c;
    fdtd::View3<fdtd::cacc_t> v_Eyefr_c;
    fdtd::View3<fdtd::cacc_t> v_Eyefl_c;
    fdtd::View3<fdtd::real_t> v_Hz;
    fdtd::View3<fdtd::cacc_t> v_Hzefu_c;
    fdtd::View3<fdtd::cacc_t> v_Hzefd_c;
    fdtd::View3<fdtd::cacc_t> v_Exefu_c;
    fdtd::View3<fdtd::cacc_t> v_Exefd_c;
    fdtd::View3<fdtd::cacc_t> v_Hxefu_c;
    fdtd::View3<fdtd::cacc_t> v_Hxefd_c;
    fdtd::View3<fdtd::cacc_t> v_Ezefu_c;
    fdtd::View3<fdtd::cacc_t> v_Ezefd_c;
    // MG1b: the x slabs' field views and shares of the six faces (one entry with a single domain; the v_H? / v_E?
    // members above stay the first slab's views for the code that still names them). plan_domains() fills the
    // ranges and the per-slab launch grids from nxf.., tff, ntff once those are set.
    std::vector<DomAcc> dom;
    void plan_domains() {
        plan_dom_acc(dom, Nx, nxf, nxf1, nyf, nyf1, nzf, nzf1, tff, ntff, nfreq, bAcc3);
        if (!dom.empty()) { v_Hx = dom[0].v_Hx; v_Hz = dom[0].v_Hz; v_Hy = dom[0].v_Hy; v_Ex = dom[0].v_Ex; v_Ez = dom[0].v_Ez; v_Ey = dom[0].v_Ey; }
        sca2.plan_domains(dom);
    }
    // MG3: the devices (nullptr until bind_monitors; one entry with one device). rep[0] = the 24 views above (device 0),
    // rep[q] = zero-filled replicas on device q, written by the slabs hosted there and merged back by mg_merge().
    MgCtx* mg = nullptr;
    std::vector<AccSet> rep;
    AccExt ext() const { AccExt e; e.nxf = nxf; e.nxf1 = nxf1; e.nzf = nzf; e.nzf1 = nzf1; e.nyf = nyf; e.nyf1 = nyf1; e.nfreq = nfreq; return e; }
    void mg_replicate(MgCtx& m) {
        mg = &m;
        rep.assign(1, AccSet());
        AccSet& b = rep[0];
        b.v[A_Hyeff] = v_Hyeff_c; b.v[A_Hyefb] = v_Hyefb_c; b.v[A_Exeff] = v_Exeff_c; b.v[A_Exefb] = v_Exefb_c;
        b.v[A_Hxeff] = v_Hxeff_c; b.v[A_Hxefb] = v_Hxefb_c; b.v[A_Eyeff] = v_Eyeff_c; b.v[A_Eyefb] = v_Eyefb_c;
        b.v[A_Hyefr] = v_Hyefr_c; b.v[A_Hyefl] = v_Hyefl_c; b.v[A_Ezefr] = v_Ezefr_c; b.v[A_Ezefl] = v_Ezefl_c;
        b.v[A_Hzefr] = v_Hzefr_c; b.v[A_Hzefl] = v_Hzefl_c; b.v[A_Eyefr] = v_Eyefr_c; b.v[A_Eyefl] = v_Eyefl_c;
        b.v[A_Hzefu] = v_Hzefu_c; b.v[A_Hzefd] = v_Hzefd_c; b.v[A_Exefu] = v_Exefu_c; b.v[A_Exefd] = v_Exefd_c;
        b.v[A_Hxefu] = v_Hxefu_c; b.v[A_Hxefd] = v_Hxefd_c; b.v[A_Ezefu] = v_Ezefu_c; b.v[A_Ezefd] = v_Ezefd_c;
        for (int q = 1; q < m.ndev; ++q) rep.push_back(acc_replica(m, q, rep[0], ext()));
        sca2.mg_replicate(m);
    }
    // After the last step: the slabs' ranges of the main box (unless the chunked backend owns it), of the outer box
    // (unless its chunked child does) and of the volume monitor into device 0's arrays.
    void mg_merge(bool main_box, bool outer_box) {
        if (!mg || !mg->multi) return;
        if (main_box && rep.size() > 1) acc_merge(rep, dom, ext());
        if (outer_box) sca2.mg_merge();
        volume.mg_merge();
    }
    // --- geometry and frequency sizes ---
    int nfreq = 0;
    int Nz = 0;
    int ntff = 0;
    int nz_line = 0;
    int nz_line_ex = 0;
    int nxf = 0;
    int nyf1 = 0;
    int Ny = 0;
    int tff = 0;
    int nxf1 = 0;
    int nyf = 0;
    int nzf = 0;
    int Nx = 0;
    int nzf1 = 0;
    // --- launch configuration ---
    dim3 gNf;
    dim3 gIncHx;
    dim3 bAcc2;
    dim3 gIncEy;
    dim3 gXY1;
    dim3 bAcc3;
    dim3 gXY2;
    dim3 gXZ1;
    dim3 gXZ2;
    dim3 gYZ1;
    dim3 gYZ2;

    // Split into common (phase table + incident line) / fluxbox (six flux-box kernels) / tail (outer box +
    // volume). The launch order is the same as a single function; the chunked backend replaces only fluxbox.
    void accumulate_common(double pulse) {
        (void)pulse;   // the pulse comes from the device-side table; the argument stays for the IDftBackend interface
        k_phase_step<<<gNf, 128, 0, stream>>>(phase, wstep, snc, pulse_table, step_dev, nfreq);
        k_accum_incident_scalars<<<gNf, 128, 0, stream>>>(Hyinceff_c, Hyincefb_c, Exinceff_c, Exincefb_c, Hyinc, Exinc, phase, nfreq, Nz, ntff);
        k_accum_incident_lines_hy<<<gIncHx, bAcc2, 0, stream>>>(Hyincefr_c, Hyincefl_c, Hyinc, phase, nz_line, ntff, nfreq);
        k_accum_incident_lines_ex<<<gIncEy, bAcc2, 0, stream>>>(Exincefu_c, Exincefd_c, Exinc, phase, nz_line_ex, ntff, nfreq);
        // MG3: every other device advances its own copy of the phase table (same kernel, same wstep, same step counter,
        // so the same values), on its compute stream ahead of the slab's accumulation kernels; the incident-line DFT
        // and snc stay on device 0 (the replica's snc is a scratch array).
        if (mg && mg->multi) for (int q = 1; q < mg->ndev; ++q) {
            const MgDev& V = mg->dev[q]; MgDevScope sc(V.scope);
            k_phase_step<<<gNf, 128, 0, V.stream>>>(V.phase, V.wstep, V.snc, V.pulse_table, V.step_dev, nfreq);
        }
    }
    // MG1b: one launch set per x slab into the shared accumulators (one slab: the six launches as before, in order).
    void accumulate_fluxbox() {
        // The kernels keep their single-domain bodies: the accumulators start at the slab's first face index a0 (a0f) and
        // the field views at the plane that its local a = 1 addresses (a0 - i0 on the x-extent faces, -i0 on the +-x
        // faces); the +-x kernels are instantiated for the owned faces. One slab: every shift is 0 and xmask = 3.
        // MG3: on the slab's device: its stream, its device's phase table and accumulator replicas rep[D.q] (one device:
        // rep[0] = the views above, D.stream = stream, D.phase = phase).
        for (const DomAcc& D : dom) {
        const long sx = D.a0 - D.i0, sxf = D.a0f - D.i0, sxx = -D.i0;
        MgDevScope sc(D.scope);
        const AccSet& R = rep[D.q]; cudaStream_t st = D.stream; fdtd::cacc_t* ph = D.phase;
        if (D.na)    k_accum_xy_hxey<<<D.gXY1, bAcc3, 0, st>>>(FDTD_ARG(shift_x(R.v[A_Hyeff], D.a0)), FDTD_ARG(shift_x(R.v[A_Hyefb], D.a0)), FDTD_ARG(shift_x(R.v[A_Exeff], D.a0)), FDTD_ARG(shift_x(R.v[A_Exefb], D.a0)), FDTD_ARG(shift_x(D.v_Hy, sx)), FDTD_ARG(shift_x(D.v_Ex, sx)), ph, D.na, nyf1, nfreq, Nz, Ny, tff, ntff);
        if (D.naf)   k_accum_xy_hyex<<<D.gXY2, bAcc3, 0, st>>>(FDTD_ARG(shift_x(R.v[A_Hxeff], D.a0f)), FDTD_ARG(shift_x(R.v[A_Hxefb], D.a0f)), FDTD_ARG(shift_x(R.v[A_Eyeff], D.a0f)), FDTD_ARG(shift_x(R.v[A_Eyefb], D.a0f)), FDTD_ARG(shift_x(D.v_Hx, sxf)), FDTD_ARG(shift_x(D.v_Ey, sxf)), ph, D.naf, nyf, nfreq, Nz, Ny, tff, ntff);
        FDTD_LAUNCH_XM(D.xmask, k_accum_yz_hxez, gXZ1, bAcc3, st, FDTD_ARG(R.v[A_Hyefr]), FDTD_ARG(R.v[A_Hyefl]), FDTD_ARG(R.v[A_Ezefr]), FDTD_ARG(R.v[A_Ezefl]), FDTD_ARG(shift_x(D.v_Hy, sxx)), FDTD_ARG(shift_x(D.v_Ez, sxx)), ph, nzf, nyf1, nfreq, Nx, Nz, Ny, tff, ntff);
        FDTD_LAUNCH_XM(D.xmask, k_accum_yz_hzex, gXZ2, bAcc3, st, FDTD_ARG(R.v[A_Hzefr]), FDTD_ARG(R.v[A_Hzefl]), FDTD_ARG(R.v[A_Eyefr]), FDTD_ARG(R.v[A_Eyefl]), FDTD_ARG(shift_x(D.v_Hz, sxx)), FDTD_ARG(shift_x(D.v_Ey, sxx)), ph, nzf1, nyf, nfreq, Nx, Nz, Ny, tff, ntff);
        if (D.na)    k_accum_xz_hzey<<<D.gYZ1, bAcc3, 0, st>>>(FDTD_ARG(shift_x(R.v[A_Hzefu], D.a0)), FDTD_ARG(shift_x(R.v[A_Hzefd], D.a0)), FDTD_ARG(shift_x(R.v[A_Exefu], D.a0)), FDTD_ARG(shift_x(R.v[A_Exefd], D.a0)), FDTD_ARG(shift_x(D.v_Hz, sx)), FDTD_ARG(shift_x(D.v_Ex, sx)), ph, D.na, nzf1, nfreq, Nz, Ny, tff, ntff);
        if (D.naf)   k_accum_xz_hyez<<<D.gYZ2, bAcc3, 0, st>>>(FDTD_ARG(shift_x(R.v[A_Hxefu], D.a0f)), FDTD_ARG(shift_x(R.v[A_Hxefd], D.a0f)), FDTD_ARG(shift_x(R.v[A_Ezefu], D.a0f)), FDTD_ARG(shift_x(R.v[A_Ezefd], D.a0f)), FDTD_ARG(shift_x(D.v_Hx, sxf)), FDTD_ARG(shift_x(D.v_Ez, sxf)), ph, D.naf, nzf, nfreq, Nz, Ny, tff, ntff);
        }
    }
    void accumulate_tail() {
        // the outer box uses the same kernels and phase table with (t2, n2) and its own accumulators
        sca2.stream = stream; volume.stream = stream;
        sca2.accumulate(phase);
        volume.accumulate();
        for (RegionDft* r : regions) r->accumulate(phase, stream);
    }
    void accumulate(int step, double pulse) override {
        (void)step;   // a running DFT needs no step number: the phase table advances itself
        accumulate_common(pulse);
        accumulate_fluxbox();
        accumulate_tail();
    }

    // Running DFT: the accumulators already hold the final values when the loop ends, so there is
    // nothing to do, but the method must exist (see the calling contract in monitor.hpp).
    void finalize() override {}

    const char*     name()   const override { return "RunningDFT"; }
    fdtd::DftConfig config() const override { fdtd::DftConfig c; c.nfreq = nfreq; return c; }
};

// ---------------------------------------------------------------------------
// Snapshot rerun test.
//
// A capture/restore round trip only shows that copying is correct, not that continuing after a
// restore gives the same result, which is the property adjoint methods rely on.
//
// Method: two passes in the same process.
//   Pass 1: steps 1..nmax, capture at step K.
//   Pass 2: fresh allocation and geometry (clean initial state) -> restore(K) -> run K+1..nmax.
// The spectra written by the two passes must be bit-identical.
// ---------------------------------------------------------------------------
struct RerunTest {
    int  at_step = 0;
    bool have    = false;
    fdtd::Snapshot snap;
};

// ===========================================================================
// Per-group step timing. Like the debug probe, this is not simulation state, so it is kept out of
// the state registry and snapshot / restore does not include it.
// ===========================================================================
struct StepTiming {
    int   timing_mode = 0;                       // run_opts.group_timing
    // ScopedEvent creates the event on construction, destroys it on destruction, and converts to cudaEvent_t
    fdtd::ScopedEvent ev_inc_h_start, ev_inc_h_stop;
    fdtd::ScopedEvent ev_h_start, ev_h_stop;
    fdtd::ScopedEvent ev_inc_e_start, ev_inc_e_stop;
    fdtd::ScopedEvent ev_e_start, ev_e_stop;
    fdtd::ScopedEvent ev_acc_start, ev_acc_stop;
    float  ms_group = 0.0f;
    double t_inc_h_ms = 0.0, t_h_ms = 0.0;
    double t_inc_e_ms = 0.0, t_e_ms = 0.0, t_acc_ms = 0.0;

    // mark() records only when timing_mode is on.
    // Events must be recorded on the stream that does the work. Recording on the legacy default
    // stream would act as a device-wide barrier: results unchanged, but the measured times would be.
    cudaStream_t stream = nullptr;
    void mark(cudaEvent_t e) const {
        if (timing_mode) CUDA_CHECK(cudaEventRecord(e, stream));
    }
    void accum(double& dst, cudaEvent_t a, cudaEvent_t b) {
        CUDA_CHECK(cudaEventElapsedTime(&ms_group, a, b));
        dst += (double)ms_group;
    }
    void collect_H() {
        if (!timing_mode) return;
        CUDA_CHECK(cudaDeviceSynchronize());
        accum(t_inc_h_ms, ev_inc_h_start, ev_inc_h_stop);
        accum(t_h_ms,     ev_h_start,     ev_h_stop);
    }
    void collect_E() {
        if (!timing_mode) return;
        CUDA_CHECK(cudaDeviceSynchronize());
        accum(t_inc_e_ms, ev_inc_e_start, ev_inc_e_stop);
        accum(t_e_ms,     ev_e_start,     ev_e_stop);
        accum(t_acc_ms,   ev_acc_start,   ev_acc_stop);
    }
};


// --- chunked DFT: add the GEMM result into the four accumulators of k_accum_xy_hxey ---
template<class CT>
__global__ static void k_scatter_xy_hxey(fdtd::cacc_t* __restrict__ Hyeff_c,
    fdtd::Shape3 s_Hyeff_c,
    fdtd::cacc_t* __restrict__ Hyefb_c,
    fdtd::Shape3 s_Hyefb_c,
    fdtd::cacc_t* __restrict__ Exeff_c,
    fdtd::Shape3 s_Exeff_c,
    fdtd::cacc_t* __restrict__ Exefb_c,
    fdtd::Shape3 s_Exefb_c,
    const fdtd::real_t* __restrict__ Hy,
    fdtd::Shape3 s_Hy,
    const fdtd::real_t* __restrict__ Ex,
    fdtd::Shape3 s_Ex,
    const fdtd::cacc_t* __restrict__ phase,
    int nxf,
    int nyf1,
    int nfreq,
    int Nz,
    int Ny,
    int tff,
    int ntff, const CT* __restrict__ Cr,
                                     const CT* __restrict__ Ci, int Fn)
{
    int nf = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
    int i = blockIdx.z * blockDim.z + threadIdx.z + 1;
    (void)phase;
    if (nf <= nfreq && j <= nyf1 && i <= nxf) {
        const size_t P = (size_t)nxf * (size_t)nyf1;
        const size_t p = (size_t)(i-1) * (size_t)nyf1 + (size_t)(j-1);
        const size_t id = s_Hyeff_c.index(i,j,nf);
        const int f = nf - 1;
        Hyeff_c[id] += fdtd::cacc_t((double)Cr[((size_t)0*P + p)*(size_t)Fn + f], (double)Ci[((size_t)0*P + p)*(size_t)Fn + f]);
        Hyefb_c[id] += fdtd::cacc_t((double)Cr[((size_t)1*P + p)*(size_t)Fn + f], (double)Ci[((size_t)1*P + p)*(size_t)Fn + f]);
        Exeff_c[id] += fdtd::cacc_t((double)Cr[((size_t)2*P + p)*(size_t)Fn + f], (double)Ci[((size_t)2*P + p)*(size_t)Fn + f]);
        Exefb_c[id] += fdtd::cacc_t((double)Cr[((size_t)3*P + p)*(size_t)Fn + f], (double)Ci[((size_t)3*P + p)*(size_t)Fn + f]);
    }
}

// --- chunked DFT: add the GEMM result into the four accumulators of k_accum_xy_hyex ---
template<class CT>
__global__ static void k_scatter_xy_hyex(fdtd::cacc_t* __restrict__ Hxeff_c,
    fdtd::Shape3 s_Hxeff_c,
    fdtd::cacc_t* __restrict__ Hxefb_c,
    fdtd::Shape3 s_Hxefb_c,
    fdtd::cacc_t* __restrict__ Eyeff_c,
    fdtd::Shape3 s_Eyeff_c,
    fdtd::cacc_t* __restrict__ Eyefb_c,
    fdtd::Shape3 s_Eyefb_c,
    const fdtd::real_t* __restrict__ Hx,
    fdtd::Shape3 s_Hx,
    const fdtd::real_t* __restrict__ Ey,
    fdtd::Shape3 s_Ey,
    const fdtd::cacc_t* __restrict__ phase,
    int nxf1,
    int nyf,
    int nfreq,
    int Nz,
    int Ny,
    int tff,
    int ntff, const CT* __restrict__ Cr,
                                     const CT* __restrict__ Ci, int Fn)
{
    int nf = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
    int i = blockIdx.z * blockDim.z + threadIdx.z + 1;
    (void)phase;
    if (nf <= nfreq && j <= nyf && i <= nxf1) {
        const size_t P = (size_t)nxf1 * (size_t)nyf;
        const size_t p = (size_t)(i-1) * (size_t)nyf + (size_t)(j-1);
        const size_t id = s_Hxeff_c.index(i,j,nf);
        const int f = nf - 1;
        Hxeff_c[id] += fdtd::cacc_t((double)Cr[((size_t)0*P + p)*(size_t)Fn + f], (double)Ci[((size_t)0*P + p)*(size_t)Fn + f]);
        Hxefb_c[id] += fdtd::cacc_t((double)Cr[((size_t)1*P + p)*(size_t)Fn + f], (double)Ci[((size_t)1*P + p)*(size_t)Fn + f]);
        Eyeff_c[id] += fdtd::cacc_t((double)Cr[((size_t)2*P + p)*(size_t)Fn + f], (double)Ci[((size_t)2*P + p)*(size_t)Fn + f]);
        Eyefb_c[id] += fdtd::cacc_t((double)Cr[((size_t)3*P + p)*(size_t)Fn + f], (double)Ci[((size_t)3*P + p)*(size_t)Fn + f]);
    }
}

// --- chunked DFT: add the GEMM result into the four accumulators of k_accum_yz_hxez ---
template<class CT>
__global__ static void k_scatter_yz_hxez(fdtd::cacc_t* __restrict__ Hyefr_c,
    fdtd::Shape3 s_Hyefr_c,
    fdtd::cacc_t* __restrict__ Hyefl_c,
    fdtd::Shape3 s_Hyefl_c,
    fdtd::cacc_t* __restrict__ Ezefr_c,
    fdtd::Shape3 s_Ezefr_c,
    fdtd::cacc_t* __restrict__ Ezefl_c,
    fdtd::Shape3 s_Ezefl_c,
    const fdtd::real_t* __restrict__ Hy,
    fdtd::Shape3 s_Hy,
    const fdtd::real_t* __restrict__ Ez,
    fdtd::Shape3 s_Ez,
    const fdtd::cacc_t* __restrict__ phase,
    int nzf,
    int nyf1,
    int nfreq,
    int Nx,
    int Nz,
    int Ny,
    int tff,
    int ntff, const CT* __restrict__ Cr,
                                     const CT* __restrict__ Ci, int Fn)
{
    int nf = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
    int k = blockIdx.z * blockDim.z + threadIdx.z + 1;
    (void)phase;
    if (nf <= nfreq && j <= nyf1 && k <= nzf) {
        const size_t P = (size_t)nzf * (size_t)nyf1;
        const size_t p = (size_t)(k-1) * (size_t)nyf1 + (size_t)(j-1);
        const size_t id = s_Hyefr_c.index(k,j,nf);
        const int f = nf - 1;
        Hyefr_c[id] += fdtd::cacc_t((double)Cr[((size_t)0*P + p)*(size_t)Fn + f], (double)Ci[((size_t)0*P + p)*(size_t)Fn + f]);
        Hyefl_c[id] += fdtd::cacc_t((double)Cr[((size_t)1*P + p)*(size_t)Fn + f], (double)Ci[((size_t)1*P + p)*(size_t)Fn + f]);
        Ezefr_c[id] += fdtd::cacc_t((double)Cr[((size_t)2*P + p)*(size_t)Fn + f], (double)Ci[((size_t)2*P + p)*(size_t)Fn + f]);
        Ezefl_c[id] += fdtd::cacc_t((double)Cr[((size_t)3*P + p)*(size_t)Fn + f], (double)Ci[((size_t)3*P + p)*(size_t)Fn + f]);
    }
}

// --- chunked DFT: add the GEMM result into the four accumulators of k_accum_yz_hzex ---
template<class CT>
__global__ static void k_scatter_yz_hzex(fdtd::cacc_t* __restrict__ Hzefr_c,
    fdtd::Shape3 s_Hzefr_c,
    fdtd::cacc_t* __restrict__ Hzefl_c,
    fdtd::Shape3 s_Hzefl_c,
    fdtd::cacc_t* __restrict__ Eyefr_c,
    fdtd::Shape3 s_Eyefr_c,
    fdtd::cacc_t* __restrict__ Eyefl_c,
    fdtd::Shape3 s_Eyefl_c,
    const fdtd::real_t* __restrict__ Hz,
    fdtd::Shape3 s_Hz,
    const fdtd::real_t* __restrict__ Ey,
    fdtd::Shape3 s_Ey,
    const fdtd::cacc_t* __restrict__ phase,
    int nzf1,
    int nyf,
    int nfreq,
    int Nx,
    int Nz,
    int Ny,
    int tff,
    int ntff, const CT* __restrict__ Cr,
                                     const CT* __restrict__ Ci, int Fn)
{
    int nf = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
    int k = blockIdx.z * blockDim.z + threadIdx.z + 1;
    (void)phase;
    if (nf <= nfreq && j <= nyf && k <= nzf1) {
        const size_t P = (size_t)nzf1 * (size_t)nyf;
        const size_t p = (size_t)(k-1) * (size_t)nyf + (size_t)(j-1);
        const size_t id = s_Hzefr_c.index(k,j,nf);
        const int f = nf - 1;
        Hzefr_c[id] += fdtd::cacc_t((double)Cr[((size_t)0*P + p)*(size_t)Fn + f], (double)Ci[((size_t)0*P + p)*(size_t)Fn + f]);
        Hzefl_c[id] += fdtd::cacc_t((double)Cr[((size_t)1*P + p)*(size_t)Fn + f], (double)Ci[((size_t)1*P + p)*(size_t)Fn + f]);
        Eyefr_c[id] += fdtd::cacc_t((double)Cr[((size_t)2*P + p)*(size_t)Fn + f], (double)Ci[((size_t)2*P + p)*(size_t)Fn + f]);
        Eyefl_c[id] += fdtd::cacc_t((double)Cr[((size_t)3*P + p)*(size_t)Fn + f], (double)Ci[((size_t)3*P + p)*(size_t)Fn + f]);
    }
}

// --- chunked DFT: add the GEMM result into the four accumulators of k_accum_xz_hzey ---
template<class CT>
__global__ static void k_scatter_xz_hzey(fdtd::cacc_t* __restrict__ Hzefu_c,
    fdtd::Shape3 s_Hzefu_c,
    fdtd::cacc_t* __restrict__ Hzefd_c,
    fdtd::Shape3 s_Hzefd_c,
    fdtd::cacc_t* __restrict__ Exefu_c,
    fdtd::Shape3 s_Exefu_c,
    fdtd::cacc_t* __restrict__ Exefd_c,
    fdtd::Shape3 s_Exefd_c,
    const fdtd::real_t* __restrict__ Hz,
    fdtd::Shape3 s_Hz,
    const fdtd::real_t* __restrict__ Ex,
    fdtd::Shape3 s_Ex,
    const fdtd::cacc_t* __restrict__ phase,
    int nxf,
    int nzf1,
    int nfreq,
    int Nz,
    int Ny,
    int tff,
    int ntff, const CT* __restrict__ Cr,
                                     const CT* __restrict__ Ci, int Fn)
{
    int nf = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int k = blockIdx.y * blockDim.y + threadIdx.y + 1;
    int i = blockIdx.z * blockDim.z + threadIdx.z + 1;
    (void)phase;
    if (nf <= nfreq && k <= nzf1 && i <= nxf) {
        const size_t P = (size_t)nxf * (size_t)nzf1;
        const size_t p = (size_t)(i-1) * (size_t)nzf1 + (size_t)(k-1);
        const size_t id = s_Hzefu_c.index(i,k,nf);
        const int f = nf - 1;
        Hzefu_c[id] += fdtd::cacc_t((double)Cr[((size_t)0*P + p)*(size_t)Fn + f], (double)Ci[((size_t)0*P + p)*(size_t)Fn + f]);
        Hzefd_c[id] += fdtd::cacc_t((double)Cr[((size_t)1*P + p)*(size_t)Fn + f], (double)Ci[((size_t)1*P + p)*(size_t)Fn + f]);
        Exefu_c[id] += fdtd::cacc_t((double)Cr[((size_t)2*P + p)*(size_t)Fn + f], (double)Ci[((size_t)2*P + p)*(size_t)Fn + f]);
        Exefd_c[id] += fdtd::cacc_t((double)Cr[((size_t)3*P + p)*(size_t)Fn + f], (double)Ci[((size_t)3*P + p)*(size_t)Fn + f]);
    }
}

// --- chunked DFT: add the GEMM result into the four accumulators of k_accum_xz_hyez ---
template<class CT>
__global__ static void k_scatter_xz_hyez(fdtd::cacc_t* __restrict__ Hxefu_c,
    fdtd::Shape3 s_Hxefu_c,
    fdtd::cacc_t* __restrict__ Hxefd_c,
    fdtd::Shape3 s_Hxefd_c,
    fdtd::cacc_t* __restrict__ Ezefu_c,
    fdtd::Shape3 s_Ezefu_c,
    fdtd::cacc_t* __restrict__ Ezefd_c,
    fdtd::Shape3 s_Ezefd_c,
    const fdtd::real_t* __restrict__ Hx,
    fdtd::Shape3 s_Hx,
    const fdtd::real_t* __restrict__ Ez,
    fdtd::Shape3 s_Ez,
    const fdtd::cacc_t* __restrict__ phase,
    int nxf1,
    int nzf,
    int nfreq,
    int Nz,
    int Ny,
    int tff,
    int ntff, const CT* __restrict__ Cr,
                                     const CT* __restrict__ Ci, int Fn)
{
    int nf = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int k = blockIdx.y * blockDim.y + threadIdx.y + 1;
    int i = blockIdx.z * blockDim.z + threadIdx.z + 1;
    (void)phase;
    if (nf <= nfreq && k <= nzf && i <= nxf1) {
        const size_t P = (size_t)nxf1 * (size_t)nzf;
        const size_t p = (size_t)(i-1) * (size_t)nzf + (size_t)(k-1);
        const size_t id = s_Hxefu_c.index(i,k,nf);
        const int f = nf - 1;
        Hxefu_c[id] += fdtd::cacc_t((double)Cr[((size_t)0*P + p)*(size_t)Fn + f], (double)Ci[((size_t)0*P + p)*(size_t)Fn + f]);
        Hxefd_c[id] += fdtd::cacc_t((double)Cr[((size_t)1*P + p)*(size_t)Fn + f], (double)Ci[((size_t)1*P + p)*(size_t)Fn + f]);
        Ezefu_c[id] += fdtd::cacc_t((double)Cr[((size_t)2*P + p)*(size_t)Fn + f], (double)Ci[((size_t)2*P + p)*(size_t)Fn + f]);
        Ezefd_c[id] += fdtd::cacc_t((double)Cr[((size_t)3*P + p)*(size_t)Fn + f], (double)Ci[((size_t)3*P + p)*(size_t)Fn + f]);
    }
}
// ===========================================================================
// Chunked (GEMM) DFT backend for the flux box.
//
// The gather / scatter kernels are derived from this file's own k_accum_* kernels.
//
// Mechanism:
//   running: every step   X[m][f] += s_m(n)*ph_f(n)          traffic M*F*32 B / step
//   chunked: every step   S[t][m] = s_m(n)                    traffic M*4..8 B / step
//            every T steps X[m][f] += sum_t S[t][m]*W[f][t]   one GEMM
//
// W must be built with the same recurrence as k_phase_step: the closed-form phase drifts by about
// 5e-13, which is more than the backend-equivalence check tolerates.
//
// Half-step phase: apply_halfstep_phase acts on the monitor's own accumulators, and the chunked backend
// writes into the same buffers through base, so the correction applies automatically (a dedicated
// check guards this).
//
// The outer box (sca2) and the volume monitor still use the running path; see accumulate_tail().
//
// The default backend is running; chunked is a separate profile.
// ===========================================================================
#ifdef FDTD_C32_FP32
using c32_t = float;
#else
using c32_t = double;
#endif

__global__ static void k_c32_buildW(double* __restrict__ Wr, double* __restrict__ Wi,
                                    const fdtd::cacc_t* __restrict__ ph0,
                                    const fdtd::cacc_t* __restrict__ wstep,
                                    int F, int len)
{
    int f = blockIdx.x * blockDim.x + threadIdx.x;            // 0-based
    if (f < F) {
        fdtd::cacc_t p = ph0[f + 1], w = wstep[f + 1];        // the phase table is 1-based
        for (int t = 0; t < len; ++t) {
            p *= w;                       // exactly the same operation as k_phase_step
#ifdef FDTD_C32_BUG_SHIFT
            // Test hook for a reverse test: shifts the time index by one. Never defined in production
            // builds; it exists to prove that the backend-equivalence check catches a real bug.
            const int ts = (t > 0) ? (t - 1) : 0;
            Wr[(size_t)ts * F + f] = p.real();  Wi[(size_t)ts * F + f] = p.imag();
#else
            Wr[(size_t)t * F + f] = p.real();   Wi[(size_t)t * F + f] = p.imag();
#endif
        }
    }
}
#ifdef FDTD_C32_FP32
// FDTD_C32_ACC (fp32 build): the chunk GEMM with compensated (float-float) accumulation instead of SGEMM's fp32 sums.
// Ablation (dft_ablate.sh, run 44039484777):
// the vacuum-null floor of the SGEMM path (8.2e-7 at chunk 64, 7.2e-6 at 1024; all-double 1.31e-7) comes from the fp32
// accumulation, not from W or C rounded to float. W = Wh + Wl (fp32), each product split exactly (TwoProd by FMA), the
// running sum carried as hi + residual (TwoSum); C written in double. Output layout as cuBLAS: C[f + F * m].
__device__ __forceinline__ void c32acc_two_sum(float a, float b, float& s, float& e) {
    s = __fadd_rn(a, b); const float v = __fsub_rn(s, a);
    e = __fadd_rn(__fsub_rn(a, __fsub_rn(s, v)), __fsub_rn(b, v));
}
__device__ __forceinline__ void c32acc_add(float x, float wh, float wl, float& hi, float& res) {
    const float p = __fmul_rn(x, wh), pe = __fmaf_rn(x, wh, -p);
    float nx, e; c32acc_two_sum(hi, p, nx, e);
    const float q = __fmaf_rn(x, wl, pe);
    res = __fadd_rn(res, __fadd_rn(e, q)); hi = nx;
}
__global__ static void k_c32acc_split(const double* __restrict__ wr, const double* __restrict__ wi, float4* __restrict__ w, int n) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < n) { const double r = wr[j], i = wi[j]; const float rh = __double2float_rn(r), ih = __double2float_rn(i);
                 w[j] = make_float4(rh, __double2float_rn(r - (double)rh), ih, __double2float_rn(i - (double)ih)); }
}
// block (16, 8): each thread 4 m x 4 f; tiles BM 64 x BF 32, BT 32 steps through shared memory
__global__ __launch_bounds__(128) static void k_c32acc_gemm(const float4* __restrict__ w, const float* __restrict__ s, long ldS,
                                                            int F, int M, int len, double* __restrict__ cr, double* __restrict__ ci) {
    constexpr int BM = 64, BF = 32, BT = 32;
    __shared__ float ss[BT][BM];
    __shared__ float4 ww[BT][BF];
    const int tx = threadIdx.x, ty = threadIdx.y, tid = ty * 16 + tx;
    const int m0 = blockIdx.x * BM, f0 = blockIdx.y * BF;
    float rh[4][4] = {}, rl[4][4] = {}, ih[4][4] = {}, il[4][4] = {};
    for (int base = 0; base < len; base += BT) {
        for (int j = tid; j < BT * BM; j += 128) { const int t = j / BM, m = m0 + j % BM;
            ss[t][j % BM] = (base + t < len && m < M) ? s[(size_t)(base + t) * ldS + m] : 0.0f; }
        for (int j = tid; j < BT * BF; j += 128) { const int t = j / BF, f = f0 + j % BF;
            ww[t][j % BF] = (base + t < len && f < F) ? w[(size_t)(base + t) * F + f] : make_float4(0, 0, 0, 0); }
        __syncthreads();
        const int count = min(BT, len - base);
#pragma unroll 2
        for (int t = 0; t < count; ++t) {
            float x[4];
#pragma unroll
            for (int b = 0; b < 4; ++b) x[b] = ss[t][tx + 16 * b];
#pragma unroll
            for (int a = 0; a < 4; ++a) { const float4 v = ww[t][ty + 8 * a];
#pragma unroll
                for (int b = 0; b < 4; ++b) { c32acc_add(x[b], v.x, v.y, rh[a][b], rl[a][b]); c32acc_add(x[b], v.z, v.w, ih[a][b], il[a][b]); } }
        }
        __syncthreads();
    }
#pragma unroll
    for (int a = 0; a < 4; ++a) { const int f = f0 + ty + 8 * a;
#pragma unroll
        for (int b = 0; b < 4; ++b) { const int m = m0 + tx + 16 * b;
            if (m < M && f < F) { const size_t j = (size_t)m * F + f; cr[j] = (double)rh[a][b] + (double)rl[a][b]; ci[j] = (double)ih[a][b] + (double)il[a][b]; } } }
}
#endif
__global__ static void k_c32_d2c(c32_t* __restrict__ d, const double* __restrict__ s, size_t n){
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; if (i < n) d[i] = (c32_t)s[i]; }


// ---------------------------------------------------------------------------
// All six face gathers in one kernel: blockIdx.z selects the face, and the grid is the per-dimension
//   maximum over the six faces. Merging saves five kernel launches (about 3 us each) per step.
//   Samples are written to slot (step - 1) % Tch of the chunk buffer; face g starts at offset off.
// ---------------------------------------------------------------------------
struct GatherFace348 {
    const fdtd::real_t* H; fdtd::Shape3 sH;
    const fdtd::real_t* E; fdtd::Shape3 sE;
    int A;          // outer bound (the blockIdx.y dimension); MG1b: the number of a values of this slab
    int B;          // inner bound (the blockIdx.x dimension)
    size_t off;     // Soff[g]; MG1b: plus a0 * B, the slab's first (a, b) slot of the face group
    size_t P;       // (a, b) count of the whole face group = the stride between the four samples (A * B with one slab)
    // MG1b: H and E arrive pre-offset by the host so that the slab's local a indexes the slab's own arrays:
    // (a0 - i0) x planes on the x-extent faces, -i0 x planes on the +-x faces.
};
// XM (MG1b): the +-x faces (g = 2, 3) this launch gathers: bit 0 = the -x face, bit 1 = the +x face (3 with one slab).



#define MONITOR_LOAD(p, s, i, k, j) ((p)[(s).index((i), (k), (j))])

template<class ST, int XM, bool Alternate = false>
__global__ static void k_gather_all348(
    GatherFace348 f0, GatherFace348 f1, GatherFace348 f2,
    GatherFace348 f3, GatherFace348 f4, GatherFace348 f5,
    int Nx, int Nz, int Ny, int tff, int ntff, ST* __restrict__ Sbase,
    const int* __restrict__ step_dev, int Tch, size_t Mtot_)
{
    const int g = blockIdx.z;
    GatherFace348 f;
    switch (g) { case 0: f = f0; break; case 1: f = f1; break; case 2: f = f2; break;
                 case 3: f = f3; break; case 4: f = f4; break; default: f = f5; break; }
    const int b = blockIdx.x * blockDim.x + threadIdx.x + 1;
    const int a = blockIdx.y * blockDim.y + threadIdx.y + 1;
    if (!(b <= f.B && a <= f.A)) return;
    const size_t P = f.P;
    const size_t p = (size_t)(a - 1) * (size_t)f.B + (size_t)(b - 1);
#ifndef FDTD_C32_BUG_SLOT
    const int slot = (*step_dev - 1) % Tch;   // chunk boundaries are absolute (step 1 starts slot 0)
#else
    const int slot = (*step_dev) % Tch;       // test hook for a reverse test: off by one step
#endif
    ST* __restrict__ S = Sbase + (size_t)slot * Mtot_ + f.off;
    switch (g) {
    case 0:   // xy_hxey, (Hy, Ex) on the +-z faces: a = i (x), b = j (y)
        S[(size_t)0*P + p] = (ST)(0.5 * (MONITOR_LOAD(f.H, f.sH, a+tff*(1-c_fbx),Nz-ntff+2,b+tff*(1-c_fby)) + MONITOR_LOAD(f.H, f.sH, a+tff*(1-c_fbx),Nz-ntff+1,b+tff*(1-c_fby))));
        S[(size_t)1*P + p] = (ST)(0.5 * (MONITOR_LOAD(f.H, f.sH, a+tff*(1-c_fbx),ntff-1,b+tff*(1-c_fby)) + MONITOR_LOAD(f.H, f.sH, a+tff*(1-c_fbx),ntff,b+tff*(1-c_fby))));
        S[(size_t)2*P + p] = (ST)(MONITOR_LOAD(f.E, f.sE, a+tff*(1-c_fbx),Nz-ntff+2,b+tff*(1-c_fby)));
        S[(size_t)3*P + p] = (ST)(MONITOR_LOAD(f.E, f.sE, a+tff*(1-c_fbx),ntff,b+tff*(1-c_fby)));
        break;
    case 1:   // xy_hyex, (Hx, Ey) on the +-z faces: a = i (x), b = j (y)
        S[(size_t)0*P + p] = (ST)(0.5 * (MONITOR_LOAD(f.H, f.sH, a+tff*(1-c_fbx),Nz-ntff+2,b+tff*(1-c_fby)) + MONITOR_LOAD(f.H, f.sH, a+tff*(1-c_fbx),Nz-ntff+1,b+tff*(1-c_fby))));
        S[(size_t)1*P + p] = (ST)(0.5 * (MONITOR_LOAD(f.H, f.sH, a+tff*(1-c_fbx),ntff,b+tff*(1-c_fby)) + MONITOR_LOAD(f.H, f.sH, a+tff*(1-c_fbx),ntff-1,b+tff*(1-c_fby))));
        S[(size_t)2*P + p] = (ST)(MONITOR_LOAD(f.E, f.sE, a+tff*(1-c_fbx),Nz-ntff+2,b+tff*(1-c_fby)));
        S[(size_t)3*P + p] = (ST)(MONITOR_LOAD(f.E, f.sE, a+tff*(1-c_fbx),ntff,b+tff*(1-c_fby)));
        break;
    case 2:   // yz_hxez, (Hy, Ez) on the +-x faces: a = k (z), b = j (y)
        if (XM & 2) S[(size_t)0*P + p] = (ST)(0.5 * (MONITOR_LOAD(f.H, f.sH, Nx-ntff+2,a+tff,b+tff*(1-c_fby)) + MONITOR_LOAD(f.H, f.sH, Nx-ntff+1,a+tff,b+tff*(1-c_fby))));
        if (XM & 1) S[(size_t)1*P + p] = (ST)(0.5 * (MONITOR_LOAD(f.H, f.sH, ntff,a+tff,b+tff*(1-c_fby)) + MONITOR_LOAD(f.H, f.sH, ntff-1,a+tff,b+tff*(1-c_fby))));
        if (XM & 2) S[(size_t)2*P + p] = (ST)(MONITOR_LOAD(f.E, f.sE, Nx-ntff+2,a+tff,b+tff*(1-c_fby)));
        if (XM & 1) S[(size_t)3*P + p] = (ST)(MONITOR_LOAD(f.E, f.sE, ntff,a+tff,b+tff*(1-c_fby)));
        break;
    case 3:   // yz_hzex, (Hz, Ey) on the +-x faces: a = k (z), b = j (y)   (v6: XM guards belong here, not on case 0)
        if (XM & 2) S[(size_t)0*P + p] = (ST)(0.5 * (MONITOR_LOAD(f.H, f.sH, Nx-ntff+2,a+tff,b+tff*(1-c_fby)) + MONITOR_LOAD(f.H, f.sH, Nx-ntff+1,a+tff,b+tff*(1-c_fby))));
        if (XM & 1) S[(size_t)1*P + p] = (ST)(0.5 * (MONITOR_LOAD(f.H, f.sH, ntff,a+tff,b+tff*(1-c_fby)) + MONITOR_LOAD(f.H, f.sH, ntff-1,a+tff,b+tff*(1-c_fby))));
        if (XM & 2) S[(size_t)2*P + p] = (ST)(MONITOR_LOAD(f.E, f.sE, Nx-ntff+2,a+tff,b+tff*(1-c_fby)));
        if (XM & 1) S[(size_t)3*P + p] = (ST)(MONITOR_LOAD(f.E, f.sE, ntff,a+tff,b+tff*(1-c_fby)));
        break;
    case 4:   // xz_hzey, (Hz, Ex) on the +-y faces: a = i (x), b = k (z)
        S[(size_t)0*P + p] = (ST)(0.5 * (MONITOR_LOAD(f.H, f.sH, a+tff*(1-c_fbx),b+tff,Ny-ntff+2) + MONITOR_LOAD(f.H, f.sH, a+tff*(1-c_fbx),b+tff,Ny-ntff+1)));
        S[(size_t)1*P + p] = (ST)(0.5 * (MONITOR_LOAD(f.H, f.sH, a+tff*(1-c_fbx),b+tff,ntff) + MONITOR_LOAD(f.H, f.sH, a+tff*(1-c_fbx),b+tff,ntff-1)));
        S[(size_t)2*P + p] = (ST)(MONITOR_LOAD(f.E, f.sE, a+tff*(1-c_fbx),b+tff,Ny-ntff+2));
        S[(size_t)3*P + p] = (ST)(MONITOR_LOAD(f.E, f.sE, a+tff*(1-c_fbx),b+tff,ntff));
        break;
    default:  // xz_hyez, (Hx, Ez) on the +-y faces: a = i (x), b = k (z)
        S[(size_t)0*P + p] = (ST)(0.5 * (MONITOR_LOAD(f.H, f.sH, a+tff*(1-c_fbx),b+tff,Ny-ntff+2) + MONITOR_LOAD(f.H, f.sH, a+tff*(1-c_fbx),b+tff,Ny-ntff+1)));
        S[(size_t)1*P + p] = (ST)(0.5 * (MONITOR_LOAD(f.H, f.sH, a+tff*(1-c_fbx),b+tff,ntff) + MONITOR_LOAD(f.H, f.sH, a+tff*(1-c_fbx),b+tff,ntff-1)));
        S[(size_t)2*P + p] = (ST)(MONITOR_LOAD(f.E, f.sE, a+tff*(1-c_fbx),b+tff,Ny-ntff+2));
        S[(size_t)3*P + p] = (ST)(MONITOR_LOAD(f.E, f.sE, a+tff*(1-c_fbx),b+tff,ntff));
        break;
    }
}

#undef MONITOR_LOAD





// Chunked-GEMM DFT backend for the flux box. Each step the tangential (H, E) pairs of the six face groups are
// gathered into the signal buffer S (T steps per chunk); at the end of a chunk the DFT of the whole chunk is two
// GEMMs per face group (real and imaginary part of the phase matrix W), whose results are scattered into the same
// accumulators the running backend uses. The phase table, the incident-line DFT and the volume monitor stay with
// the running backend `base`.
// T chosen by the last parent setup; a rerun's second pass (reuse_T) must use the first pass's T.
static int g_c32_T_pinned = 0;
struct ChunkedGemmFluxBox final : public fdtd::IDftBackend {
    RunningDftFluxBox* base = nullptr;
    bool graph_mode = false;   // CUDA-graph mode: the loop issues the ph0 copy / flush around cudaGraphLaunch
    bool reuse_T    = false;   // take T from g_c32_T_pinned
    // With QSCA2 on, the outer box is a gather-only child that shares this backend's step, phase and stream.
    bool child = false;                            // true for the outer-box instance
    int  force_T = 0;                              // child: same T as the parent
    std::unique_ptr<RunningDftFluxBox>  oadapt;    // parent: adapter describing the outer box
    std::unique_ptr<ChunkedGemmFluxBox> outer;     // parent: the child
    cudaStream_t stream = nullptr;   // the running backend's stream (every per-step launch goes on one stream)

    static const int NG = 6;
    int  T = 256, pos = 0, F = 0;
    bool ready = false;
    long Pg[NG] = {0}, Mg[NG] = {0}, Soff[NG] = {0}, Mtot = 0, Mmax = 0;
    dim3 bGat;   // the gather grid is per slab (gather_body)

    fdtd::DeviceBuffer<c32_t>       buf_S,  buf_Cr, buf_Ci;
    fdtd::DeviceBuffer<double>      buf_Wr, buf_Wi, buf_Wd_r, buf_Wd_i;
    fdtd::DeviceBuffer<double>      buf_Ad_r, buf_Ad_i;   // FDTD_C32_ACC: double C
    fdtd::DeviceBuffer<float4>      buf_Wsp;              // FDTD_C32_ACC: W split into hi / lo (re, im)
    bool acc = false;                                     // FDTD_C32_ACC=1: compensated accumulation (fp32 build)
    fdtd::DeviceBuffer<fdtd::cacc_t> buf_ph0;
    c32_t *S = nullptr, *Cr = nullptr, *Ci = nullptr;
    double *Wr = nullptr, *Wi = nullptr;
    c32_t  *Wc_r = nullptr, *Wc_i = nullptr;      // float copies of W, used only when c32_t is float
    fdtd::cacc_t* ph0 = nullptr;
    cublasHandle_t cb = nullptr;
    // --- MG3: several devices. S_rep[q] = the signal buffer of device index q (S_rep[0] = S, device 0); a slab gathers
    //     into its own device's buffer, its own p ranges, with its device's step counter. Before every GEMM the other
    //     devices' slices are copied into S (device 0): all slots of the chunk at the flush (default), or the slot of
    //     each step on device 0's copy stream right after the gathers (FDTD_OPEN_MG_SCOPY=step). The GEMM and the
    //     scatter run on device 0 only, exactly as with one GPU, so the result is bit-identical (doc 108 section 4).
    //     The parent instance does the event / copy bookkeeping for itself and for its outer-box child.
    MgCtx* mg = nullptr;
    std::vector<c32_t*> S_rep;
    struct SRect { size_t off, w, rows, pitch; };   // a slab's slice of one slot: rows runs of w elements, pitch apart, from off
    void mg_srects(const DomAcc& D, std::vector<SRect>& r) const {
        r.clear();
        const size_t Bg[NG] = { (size_t)base->nyf1, (size_t)base->nyf, (size_t)base->nyf1, (size_t)base->nyf, (size_t)base->nzf1, (size_t)base->nzf };
        for (int g = 0; g < NG; ++g) {
            const size_t P = (size_t)Pg[g];
            if (g == 2 || g == 3) {   // +-x faces: samples 0, 2 (+x, xmask bit 1) / 1, 3 (-x, bit 0), whole P each
                if (D.xmask & 2) r.push_back(SRect{(size_t)Soff[g], P, 2, 2 * P});
                if (D.xmask & 1) r.push_back(SRect{(size_t)Soff[g] + P, P, 2, 2 * P});
            } else {                  // x-extent faces: p = (a-1)*B + (b-1), a = a0+1 .. a0+na, in each of the 4 samples
                const int a0 = (g == 1 || g == 5) ? D.a0f : D.a0, na = (g == 1 || g == 5) ? D.naf : D.na;
                if (na) r.push_back(SRect{(size_t)Soff[g] + (size_t)a0 * Bg[g], (size_t)na * Bg[g], 4, P});
            }
        }
    }
    // Copy the slices of every other device into device 0's S: slots 0 .. len-1 (slot < 0) on stream s, or the one
    // slot `slot` (per-step mode).
    void mg_copy_slices(int slot, int len, cudaStream_t s) {
        if (!mg || !mg->multi) return;
        std::vector<SRect> rs; const size_t sz = sizeof(c32_t);
        for (const DomAcc& D : base->dom) {
            if (D.q == 0) continue;
            mg_srects(D, rs);
            for (const SRect& r : rs) {
                if (slot >= 0) {
                    mg->copy_2d(S_rep[0] + (size_t)slot * Mtot + r.off, r.pitch * sz, 0, S_rep[D.q] + (size_t)slot * Mtot + r.off, r.pitch * sz, D.q, r.w * sz, r.rows, s);
                } else {
                    for (size_t row = 0; row < r.rows; ++row)
                        mg->copy_2d(S_rep[0] + r.off + row * r.pitch, (size_t)Mtot * sz, 0, S_rep[D.q] + r.off + row * r.pitch, (size_t)Mtot * sz, D.q, r.w * sz, (size_t)len, s);
                }
            }
        }
    }
    // Parent only. Before the gathers of a step: source protection (a device may not overwrite S slots that device 0
    // has not copied yet); after them: record "gather done" and, in per-step mode, copy this slot on device 0's copy
    // stream. Under graph capture nothing is recorded or waited: successive graph launches serialise on stream 0.
    void mg_before_gather() {
        if (!mg || !mg->multi || graph_mode) return;
        for (const DomAcc& D : base->dom) {
            if (D.q == 0) continue;
            if (mg->scopy_step || pos == 0) { MgDevScope sc(D.scope); CUDA_CHECK(cudaStreamWaitEvent(D.stream, mg->dev[D.q].ev_sfree, 0)); }
        }
    }
    void mg_after_gather() {
        if (!mg || !mg->multi || graph_mode) return;
        for (const DomAcc& D : base->dom) {
            if (D.q == 0) continue;
            MgDevScope sc(D.scope); CUDA_CHECK(cudaEventRecord(mg->dev[D.q].ev_gat, D.stream));
        }
        if (!mg->scopy_step) return;
        cudaStream_t cs = mg->dev[0].cstream;
        for (const DomAcc& D : base->dom) if (D.q != 0) CUDA_CHECK(cudaStreamWaitEvent(cs, mg->dev[D.q].ev_gat, 0));
        mg_copy_slices(pos, 0, cs);
        if (outer) outer->mg_copy_slices(pos, 0, cs);
        for (const DomAcc& D : base->dom) if (D.q != 0) CUDA_CHECK(cudaEventRecord(mg->dev[D.q].ev_sfree, cs));
    }
    // Parent only, at the flush (on `stream`, device 0): make device 0's S (and the child's) complete for this chunk.
    void mg_flush_slices(int len) {
        if (!mg || !mg->multi) return;
        if (mg->scopy_step) {   // the per-step copies (copy stream) must have landed; in graph mode they ran on `stream`
            if (!graph_mode) for (const DomAcc& D : base->dom) if (D.q != 0) CUDA_CHECK(cudaStreamWaitEvent(stream, mg->dev[D.q].ev_sfree, 0));
            return;
        }
        if (!graph_mode) for (const DomAcc& D : base->dom) if (D.q != 0) CUDA_CHECK(cudaStreamWaitEvent(stream, mg->dev[D.q].ev_gat, 0));
        mg_copy_slices(-1, len, stream);
        if (outer) outer->mg_copy_slices(-1, len, stream);
        if (!graph_mode) for (const DomAcc& D : base->dom) if (D.q != 0) CUDA_CHECK(cudaEventRecord(mg->dev[D.q].ev_sfree, stream));
    }

    void setup() {
        stream = base->stream;
        mg = base->mg;
        F = base->nfreq;
        if (const char* e = std::getenv("FDTD_C32_T")) { int v = std::atoi(e); if (v > 0) T = v; }
        const long P[NG] = { (long)base->nxf  * base->nyf1, (long)base->nxf1 * base->nyf,
                             (long)base->nzf  * base->nyf1, (long)base->nzf1 * base->nyf,
                             (long)base->nxf  * base->nzf1, (long)base->nxf1 * base->nzf };
        Mtot = 0;
        for (int g = 0; g < NG; ++g) { Pg[g] = P[g]; Mg[g] = 4 * P[g]; Soff[g] = Mtot; Mtot += Mg[g];
                                       if (Mg[g] > Mmax) Mmax = Mg[g]; }
#ifdef FDTD_PRODUCTION_CHUNKED
        // Production build: T = 1024 (the fastest chunk length that passes the 1e-6 accuracy gate) when its buffers
        // fit in 25% of the free GPU memory, otherwise 256.
        if (!std::getenv("FDTD_C32_T")) {
            size_t fr = 0, tt = 0;
            if (cudaMemGetInfo(&fr, &tt) != cudaSuccess) { (void)cudaGetLastError(); fr = 0; }
            const double need = (double)Mtot * 1024.0 * sizeof(c32_t) + 4.0 * F * 1024.0 * sizeof(double);
            T = (need < 0.25 * (double)fr) ? 1024 : 256;
            std::printf("[PROD] chunk length T=%d  (1024 when its buffers fit in 25%% of free GPU memory: need %.0f MB, free %.0f MB; FDTD_C32_T overrides)\n",
                        T, need / 1048576.0, (double)fr / 1048576.0);
        }
#endif
        if (reuse_T && g_c32_T_pinned > 0) T = g_c32_T_pinned;
        if (force_T > 0) T = force_T;                              // child
        if (!child) g_c32_T_pinned = T;
        buf_S  = fdtd::make_device<c32_t>((size_t)Mtot * T);   S  = buf_S.data();
        S_rep.assign(1, S);   // MG3: the other devices' signal buffers (same size, zero-filled)
        if (mg && mg->multi) for (int q = 1; q < mg->ndev; ++q) S_rep.push_back(mg->alloc<c32_t>(q, (size_t)Mtot * T));
        buf_Cr = fdtd::make_device<c32_t>((size_t)F * Mmax);   Cr = buf_Cr.data();
        buf_Ci = fdtd::make_device<c32_t>((size_t)F * Mmax);   Ci = buf_Ci.data();
        buf_Wr = fdtd::make_device<double>((size_t)F * T);     Wr = buf_Wr.data();
        buf_Wi = fdtd::make_device<double>((size_t)F * T);     Wi = buf_Wi.data();
        buf_ph0 = fdtd::make_device<fdtd::cacc_t>((size_t)F + 1); ph0 = buf_ph0.data();
        if (!std::is_same<c32_t, double>::value) {
            buf_Wd_r = fdtd::make_device<double>((size_t)F * T);
            buf_Wd_i = fdtd::make_device<double>((size_t)F * T);
            Wc_r = (c32_t*)buf_Wd_r.data(); Wc_i = (c32_t*)buf_Wd_i.data();
        }
#ifdef FDTD_C32_FP32
#ifdef FDTD_PRODUCTION_CHUNKED
        acc = true;   // production default since the GPU gate dft_acc_gate.sh (run 44049094805); FDTD_C32_ACC=0 restores SGEMM
#endif
        if (const char* a = std::getenv("FDTD_C32_ACC")) acc = std::atoi(a) != 0;
        if (acc) {
            buf_Ad_r = fdtd::make_device<double>((size_t)F * Mmax); buf_Ad_i = fdtd::make_device<double>((size_t)F * Mmax);
            buf_Wsp = fdtd::make_device<float4>((size_t)F * T);
            std::printf("[C32] compensated (float-float) chunk accumulation, C in double (FDTD_C32_ACC=0: SGEMM)\n");
        }
#endif
        bGat = dim3(32, 8);
        if (cublasCreate(&cb) != CUBLAS_STATUS_SUCCESS) {
            std::fprintf(stderr, "FATAL: cublasCreate failed\n"); std::exit(EXIT_FAILURE); }
        if (cublasSetStream(cb, stream) != CUBLAS_STATUS_SUCCESS) {
            std::fprintf(stderr, "FATAL: cublasSetStream failed\n"); std::exit(EXIT_FAILURE); }
        std::printf("C32: T=%d  Mtot=%ld  signal buffer %.1f MB  C scratch %.1f MB  inner=%s\n",
                    T, Mtot, (double)Mtot * T * sizeof(c32_t) / 1048576.0,
                    2.0 * F * Mmax * sizeof(c32_t) / 1048576.0,
                    std::is_same<c32_t, double>::value ? "fp64 DGEMM" : acc ? "fp32 compensated" : "fp32 SGEMM");
        ready = true;
        if (!child) setup_outer();
    }
    // Build the adapter and the child for the outer box when QSCA2 is on (FDTD_QSCA2_RUNNING keeps it running).
    void setup_outer() {
        ScatteredFluxBox& q = base->sca2;
        if (!q.on || std::getenv("FDTD_QSCA2_RUNNING")) return;
        oadapt.reset(new RunningDftFluxBox());
        RunningDftFluxBox& a = *oadapt;
        a.stream = base->stream; a.nfreq = base->nfreq; a.phase = base->phase; a.wstep = base->wstep; a.step_dev = base->step_dev;
        a.v_Hx = base->v_Hx; a.v_Hz = base->v_Hz; a.v_Hy = base->v_Hy; a.v_Ex = base->v_Ex; a.v_Ez = base->v_Ez; a.v_Ey = base->v_Ey;
        a.v_Hyeff_c = q.v_Hyeff2_c; a.v_Hyefb_c = q.v_Hyefb2_c; a.v_Exeff_c = q.v_Exeff2_c; a.v_Exefb_c = q.v_Exefb2_c;
        a.v_Hxeff_c = q.v_Hxeff2_c; a.v_Hxefb_c = q.v_Hxefb2_c; a.v_Eyeff_c = q.v_Eyeff2_c; a.v_Eyefb_c = q.v_Eyefb2_c;
        a.v_Hyefr_c = q.v_Hyefr2_c; a.v_Hyefl_c = q.v_Hyefl2_c; a.v_Ezefr_c = q.v_Ezefr2_c; a.v_Ezefl_c = q.v_Ezefl2_c;
        a.v_Hzefr_c = q.v_Hzefr2_c; a.v_Hzefl_c = q.v_Hzefl2_c; a.v_Eyefr_c = q.v_Eyefr2_c; a.v_Eyefl_c = q.v_Eyefl2_c;
        a.v_Hzefu_c = q.v_Hzefu2_c; a.v_Hzefd_c = q.v_Hzefd2_c; a.v_Exefu_c = q.v_Exefu2_c; a.v_Exefd_c = q.v_Exefd2_c;
        a.v_Hxefu_c = q.v_Hxefu2_c; a.v_Hxefd_c = q.v_Hxefd2_c; a.v_Ezefu_c = q.v_Ezefu2_c; a.v_Ezefd_c = q.v_Ezefd2_c;
        a.nxf = q.nxf; a.nxf1 = q.nxf1; a.nzf = q.nzf; a.nzf1 = q.nzf1; a.nyf = q.nyf; a.nyf1 = q.nyf1;
        a.Nx = q.Nx; a.Nz = q.Nz; a.Ny = q.Ny; a.tff = q.t2; a.ntff = q.n2;
        a.gXY1 = q.gXY1; a.gXY2 = q.gXY2; a.gXZ1 = q.gXZ1; a.gXZ2 = q.gXZ2; a.gYZ1 = q.gYZ1; a.gYZ2 = q.gYZ2; a.bAcc3 = q.bAcc3;
        a.dom = q.dom;   // MG1b: the slabs' shares of the outer box's faces (planned with t2 / n2 by sca2.plan_domains)
        a.mg = base->mg;   // MG3: the devices (the child allocates its own per-device S)
        outer.reset(new ChunkedGemmFluxBox());
        outer->child = true; outer->force_T = T; outer->base = &a;
        std::printf("[PROD-3 S2] QSCA2 outer box on the chunked GEMM backend (FDTD_QSCA2_RUNNING=1 keeps the running outer box)\n");
        outer->setup();
    }
    void gather() { gather_body(); }

    void gemm_chunk(int len) {
        const c32_t one = (c32_t)1, zero = (c32_t)0;
        for (int g = 0; g < NG; ++g) {
            const c32_t* B = S + Soff[g];
            bool dacc = false;
#ifdef FDTD_C32_FP32
            if (acc) {   // FDTD_C32_ACC: compensated accumulation into double C (W split once per chunk in flush)
                k_c32acc_gemm<<<dim3((unsigned)((Mg[g] + 63) / 64), (unsigned)((F + 31) / 32)), dim3(16, 8), 0, stream>>>(
                    buf_Wsp.data(), (const float*)B, (long)Mtot, F, (int)Mg[g], len, buf_Ad_r.data(), buf_Ad_i.data());
                dacc = true;
            } else
#endif
            if (std::is_same<c32_t, double>::value) {
                cublasDgemm(cb, CUBLAS_OP_N, CUBLAS_OP_T, F, (int)Mg[g], len,
                            (const double*)&one, Wr, F, (const double*)B, (int)Mtot,
                            (const double*)&zero, (double*)Cr, F);
                cublasDgemm(cb, CUBLAS_OP_N, CUBLAS_OP_T, F, (int)Mg[g], len,
                            (const double*)&one, Wi, F, (const double*)B, (int)Mtot,
                            (const double*)&zero, (double*)Ci, F);
            } else {
                cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_T, F, (int)Mg[g], len,
                            (const float*)&one, (const float*)Wc_r, F, (const float*)B, (int)Mtot,
                            (const float*)&zero, (float*)Cr, F);
                cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_T, F, (int)Mg[g], len,
                            (const float*)&one, (const float*)Wc_i, F, (const float*)B, (int)Mtot,
                            (const float*)&zero, (float*)Ci, F);
            }
            if (g == 0) { if (dacc) k_scatter_xy_hxey<<<base->gXY1, base->bAcc3, 0, stream>>>(FDTD_ARG(base->v_Hyeff_c), FDTD_ARG(base->v_Hyefb_c), FDTD_ARG(base->v_Exeff_c), FDTD_ARG(base->v_Exefb_c), FDTD_ARG(base->v_Hy), FDTD_ARG(base->v_Ex), base->phase, base->nxf, base->nyf1, base->nfreq, base->Nz, base->Ny, base->tff, base->ntff, buf_Ad_r.data(), buf_Ad_i.data(), F); else k_scatter_xy_hxey<<<base->gXY1, base->bAcc3, 0, stream>>>(FDTD_ARG(base->v_Hyeff_c), FDTD_ARG(base->v_Hyefb_c), FDTD_ARG(base->v_Exeff_c), FDTD_ARG(base->v_Exefb_c), FDTD_ARG(base->v_Hy), FDTD_ARG(base->v_Ex), base->phase, base->nxf, base->nyf1, base->nfreq, base->Nz, base->Ny, base->tff, base->ntff, Cr, Ci, F); }
            if (g == 1) { if (dacc) k_scatter_xy_hyex<<<base->gXY2, base->bAcc3, 0, stream>>>(FDTD_ARG(base->v_Hxeff_c), FDTD_ARG(base->v_Hxefb_c), FDTD_ARG(base->v_Eyeff_c), FDTD_ARG(base->v_Eyefb_c), FDTD_ARG(base->v_Hx), FDTD_ARG(base->v_Ey), base->phase, base->nxf1, base->nyf, base->nfreq, base->Nz, base->Ny, base->tff, base->ntff, buf_Ad_r.data(), buf_Ad_i.data(), F); else k_scatter_xy_hyex<<<base->gXY2, base->bAcc3, 0, stream>>>(FDTD_ARG(base->v_Hxeff_c), FDTD_ARG(base->v_Hxefb_c), FDTD_ARG(base->v_Eyeff_c), FDTD_ARG(base->v_Eyefb_c), FDTD_ARG(base->v_Hx), FDTD_ARG(base->v_Ey), base->phase, base->nxf1, base->nyf, base->nfreq, base->Nz, base->Ny, base->tff, base->ntff, Cr, Ci, F); }
            if (g == 2) { if (dacc) k_scatter_yz_hxez<<<base->gXZ1, base->bAcc3, 0, stream>>>(FDTD_ARG(base->v_Hyefr_c), FDTD_ARG(base->v_Hyefl_c), FDTD_ARG(base->v_Ezefr_c), FDTD_ARG(base->v_Ezefl_c), FDTD_ARG(base->v_Hy), FDTD_ARG(base->v_Ez), base->phase, base->nzf, base->nyf1, base->nfreq, base->Nx, base->Nz, base->Ny, base->tff, base->ntff, buf_Ad_r.data(), buf_Ad_i.data(), F); else k_scatter_yz_hxez<<<base->gXZ1, base->bAcc3, 0, stream>>>(FDTD_ARG(base->v_Hyefr_c), FDTD_ARG(base->v_Hyefl_c), FDTD_ARG(base->v_Ezefr_c), FDTD_ARG(base->v_Ezefl_c), FDTD_ARG(base->v_Hy), FDTD_ARG(base->v_Ez), base->phase, base->nzf, base->nyf1, base->nfreq, base->Nx, base->Nz, base->Ny, base->tff, base->ntff, Cr, Ci, F); }
            if (g == 3) { if (dacc) k_scatter_yz_hzex<<<base->gXZ2, base->bAcc3, 0, stream>>>(FDTD_ARG(base->v_Hzefr_c), FDTD_ARG(base->v_Hzefl_c), FDTD_ARG(base->v_Eyefr_c), FDTD_ARG(base->v_Eyefl_c), FDTD_ARG(base->v_Hz), FDTD_ARG(base->v_Ey), base->phase, base->nzf1, base->nyf, base->nfreq, base->Nx, base->Nz, base->Ny, base->tff, base->ntff, buf_Ad_r.data(), buf_Ad_i.data(), F); else k_scatter_yz_hzex<<<base->gXZ2, base->bAcc3, 0, stream>>>(FDTD_ARG(base->v_Hzefr_c), FDTD_ARG(base->v_Hzefl_c), FDTD_ARG(base->v_Eyefr_c), FDTD_ARG(base->v_Eyefl_c), FDTD_ARG(base->v_Hz), FDTD_ARG(base->v_Ey), base->phase, base->nzf1, base->nyf, base->nfreq, base->Nx, base->Nz, base->Ny, base->tff, base->ntff, Cr, Ci, F); }
            if (g == 4) { if (dacc) k_scatter_xz_hzey<<<base->gYZ1, base->bAcc3, 0, stream>>>(FDTD_ARG(base->v_Hzefu_c), FDTD_ARG(base->v_Hzefd_c), FDTD_ARG(base->v_Exefu_c), FDTD_ARG(base->v_Exefd_c), FDTD_ARG(base->v_Hz), FDTD_ARG(base->v_Ex), base->phase, base->nxf, base->nzf1, base->nfreq, base->Nz, base->Ny, base->tff, base->ntff, buf_Ad_r.data(), buf_Ad_i.data(), F); else k_scatter_xz_hzey<<<base->gYZ1, base->bAcc3, 0, stream>>>(FDTD_ARG(base->v_Hzefu_c), FDTD_ARG(base->v_Hzefd_c), FDTD_ARG(base->v_Exefu_c), FDTD_ARG(base->v_Exefd_c), FDTD_ARG(base->v_Hz), FDTD_ARG(base->v_Ex), base->phase, base->nxf, base->nzf1, base->nfreq, base->Nz, base->Ny, base->tff, base->ntff, Cr, Ci, F); }
            if (g == 5) { if (dacc) k_scatter_xz_hyez<<<base->gYZ2, base->bAcc3, 0, stream>>>(FDTD_ARG(base->v_Hxefu_c), FDTD_ARG(base->v_Hxefd_c), FDTD_ARG(base->v_Ezefu_c), FDTD_ARG(base->v_Ezefd_c), FDTD_ARG(base->v_Hx), FDTD_ARG(base->v_Ez), base->phase, base->nxf1, base->nzf, base->nfreq, base->Nz, base->Ny, base->tff, base->ntff, buf_Ad_r.data(), buf_Ad_i.data(), F); else k_scatter_xz_hyez<<<base->gYZ2, base->bAcc3, 0, stream>>>(FDTD_ARG(base->v_Hxefu_c), FDTD_ARG(base->v_Hxefd_c), FDTD_ARG(base->v_Ezefu_c), FDTD_ARG(base->v_Ezefd_c), FDTD_ARG(base->v_Hx), FDTD_ARG(base->v_Ez), base->phase, base->nxf1, base->nzf, base->nfreq, base->Nz, base->Ny, base->tff, base->ntff, Cr, Ci, F); }
        }
    }

    void flush() {
        if (pos == 0) return;
        const int len = pos;
        if (!child) mg_flush_slices(len);   // MG3: the other devices' slices of this chunk into device 0's S (and the child's)
        k_c32_buildW<<<(F + 127) / 128, 128, 0, stream>>>(Wr, Wi, ph0, base->wstep, F, len);
#ifdef FDTD_C32_FP32
        if (acc) k_c32acc_split<<<(F * len + 255) / 256, 256, 0, stream>>>(Wr, Wi, buf_Wsp.data(), F * len); else
#endif
        if (!std::is_same<c32_t, double>::value) {
            k_c32_d2c<<<((size_t)F * len + 255) / 256, 256, 0, stream>>>(Wc_r, Wr, (size_t)F * len);
            k_c32_d2c<<<((size_t)F * len + 255) / 256, 256, 0, stream>>>(Wc_i, Wi, (size_t)F * len);
        }
        gemm_chunk(len);
        pos = 0;
        if (outer) { outer->pos = len; outer->flush(); }   // the child's chunk is the same length, same W recurrence
    }

    // In graph mode the loop calls before_step() / after_step() around the graph launch.
    void chunk_begin() {
        CUDA_CHECK(cudaMemcpyAsync(ph0, base->phase, (size_t)(F + 1) * sizeof(fdtd::cacc_t),
                                   cudaMemcpyDeviceToDevice, stream));
        if (outer) outer->chunk_begin();
    }
    void before_step() { if (pos == 0) chunk_begin(); }
    void after_step()  {
        // MG3, graph mode with per-step slice copies: the graph launch on `stream` joined every device, so the slot's
        // slices are copied on `stream` itself before the next launch (nothing to wait for).
        if (graph_mode && mg && mg->multi && mg->scopy_step) { mg_copy_slices(pos, 0, stream); if (outer) outer->mg_copy_slices(pos, 0, stream); }
        if (++pos == T) flush();
    }
    void accumulate(int step, double pulse) override {
        (void)step;
        if (!graph_mode && pos == 0) {  // chunk start: W is built from the phase at this moment (before k_phase_step)
            // Asynchronous copy on the same stream: a synchronous copy cannot be captured into a CUDA graph and
            // forces a full cross-stream sync. On the same stream its order relative to k_phase_step is unchanged.
            CUDA_CHECK(cudaMemcpyAsync(ph0, base->phase, (size_t)(F + 1) * sizeof(fdtd::cacc_t),
                                       cudaMemcpyDeviceToDevice, stream));
            if (outer) outer->chunk_begin();
        }
        base->accumulate_common(pulse);          // k_phase_step + the three incident-line kernels (as in running)
        mg_before_gather();                      // MG3: S source protection (no-op with one device)
        gather();
        if (outer) outer->gather();
        mg_after_gather();                       // MG3: gather-done events, per-step slice copies (no-op with one device)
        if (outer) { base->volume.stream = stream; base->volume.accumulate();   // outer box done by the child
                     for (RegionDft* r : base->regions) r->accumulate(base->phase, stream); }
        else base->accumulate_tail();            // running path for the outer box (sca2) and the volume monitor
        if (!graph_mode) after_step();
    }
    // MG1b: one gather launch per x slab; each slab writes its own p range of the shared S (the x-extent faces by
    // its a range, the +-x faces by their owner), so the GEMM sees the same S as with one domain. The kernel keeps
    // the single-domain body: the host moves the field pointers to the plane its local a = 1 addresses, folds the
    // slab's first slot a0 * B into off, passes the face group's full (a, b) count as P and instantiates the +-x
    // faces it owns (XM). One slab: no shift, P = A * B, XM = 3 -- the single-domain launch.
    void gather_body() {
        for (const DomAcc& D : base->dom) {
            auto mkf__ = [](const fdtd::real_t* H, fdtd::Shape3 sH,
                            const fdtd::real_t* E, fdtd::Shape3 sE,
                            int A_, int B_, size_t off_, int Atot_, int a0_) {
                GatherFace348 f; f.H = H; f.sH = sH; f.E = E; f.sE = sE;
                f.A = A_; f.B = B_; f.off = off_ + (size_t)a0_ * (size_t)B_; f.P = (size_t)Atot_ * (size_t)B_; return f; };
            // One launch gathers all six face groups (blockIdx.z selects the group).
            auto* Sb__ = S;   // the time-slot offset within the chunk is applied on the device from *step_dev
            const long sx__ = D.a0 - D.i0, sxf__ = D.a0f - D.i0, sxx__ = -D.i0;   // x-plane shifts of the field views
            const int nxz__ = D.xmask ? base->nzf : 0, nxz1__ = D.xmask ? base->nzf1 : 0;   // +-x faces: only their owner



            GatherFace348 f0__ = mkf__(FDTD_ARG(shift_x(D.v_Hy, sx__)),  FDTD_ARG(shift_x(D.v_Ex, sx__)),  D.na,   base->nyf1, Soff[0], base->nxf,  D.a0);
            GatherFace348 f1__ = mkf__(FDTD_ARG(shift_x(D.v_Hx, sxf__)), FDTD_ARG(shift_x(D.v_Ey, sxf__)), D.naf,  base->nyf,  Soff[1], base->nxf1, D.a0f);
            GatherFace348 f2__ = mkf__(FDTD_ARG(shift_x(D.v_Hy, sxx__)), FDTD_ARG(shift_x(D.v_Ez, sxx__)), nxz__,  base->nyf1, Soff[2], base->nzf,  0);
            GatherFace348 f3__ = mkf__(FDTD_ARG(shift_x(D.v_Hz, sxx__)), FDTD_ARG(shift_x(D.v_Ey, sxx__)), nxz1__, base->nyf,  Soff[3], base->nzf1, 0);
            GatherFace348 f4__ = mkf__(FDTD_ARG(shift_x(D.v_Hz, sx__)),  FDTD_ARG(shift_x(D.v_Ex, sx__)),  D.na,   base->nzf1, Soff[4], base->nxf,  D.a0);
            GatherFace348 f5__ = mkf__(FDTD_ARG(shift_x(D.v_Hx, sxf__)), FDTD_ARG(shift_x(D.v_Ez, sxf__)), D.naf,  base->nzf,  Soff[5], base->nxf1, D.a0f);
            const GatherFace348* fs__[NG] = { &f0__, &f1__, &f2__, &f3__, &f4__, &f5__ };
            unsigned gx__ = 0, gy__ = 0;
            for (int q__ = 0; q__ < NG; ++q__) {   // the same per-face grid as before ((B+31)/32, (A+7)/8), maximum over the six
                gx__ = std::max(gx__, (unsigned)((fs__[q__]->B + 31) / 32));
                gy__ = std::max(gy__, (unsigned)((fs__[q__]->A + 7) / 8)); }
            if (gy__ == 0) continue;   // a slab that owns no face sample
            const dim3 g__(gx__, gy__, 6);
            // MG3: on the slab's device, into that device's S with that device's step counter (one device: S, base->step_dev, stream)
            MgDevScope sc__(D.scope);
            cudaStream_t st__ = D.stream; const int* sd__ = D.step_dev;
            if (D.q < (int)S_rep.size()) Sb__ = S_rep[D.q];
            switch (D.xmask) {   // no +-x face owned: f2 / f3 have A = 0, so the <3> instantiation gathers nothing there
            case 1:  k_gather_all348<c32_t, 1><<<g__, bGat, 0, st__>>>(f0__, f1__, f2__, f3__, f4__, f5__,
                         base->Nx, base->Nz, base->Ny, base->tff, base->ntff, Sb__, sd__, T, (size_t)Mtot); break;
            case 2:  k_gather_all348<c32_t, 2><<<g__, bGat, 0, st__>>>(f0__, f1__, f2__, f3__, f4__, f5__,
                         base->Nx, base->Nz, base->Ny, base->tff, base->ntff, Sb__, sd__, T, (size_t)Mtot); break;
            default: k_gather_all348<c32_t, 3><<<g__, bGat, 0, st__>>>(f0__, f1__, f2__, f3__, f4__, f5__,
                         base->Nx, base->Nz, base->Ny, base->tff, base->ntff, Sb__, sd__, T, (size_t)Mtot); break;
            }
        }
    }
    void finalize() override {
        // FDTD_C32_BUG_OUTER: test hook for a reverse test (drops the child's last partial chunk);
        // never set in production.
        if (outer && pos > 0 && std::getenv("FDTD_C32_BUG_OUTER")) {
            std::printf("[PROD-3 S2] *** TOOTH: outer box last chunk dropped ***\n"); outer.reset(); }
        flush(); base->finalize(); }
    const char*     name()   const override {
        return std::is_same<c32_t, double>::value ? "chunked-gemm(fluxbox) fp64-DGEMM"
                                                  : "chunked-gemm(fluxbox) fp32-SGEMM"; }
    fdtd::DftConfig config() const override {
        fdtd::DftConfig c = base->config(); c.chunk_length = T; return c; }
};

// ===========================================================================
// Oblique incidence: discrete plane wave (DPW) with a general TF/SF surface
//   Tan & Potter, IEEE TAP 58(8):2641 (2010). Opt-in: FDTD_INCIDENT_DIR="mx,my,mz" (integers, core frame x, y, z).
//   When it is unset nothing in this namespace runs and the step uses the normal-incidence TF/SF kernels.
//
//   Doubled coordinates (x, y, z) of the Yee components, with i, j, k the x, y, z cell indices
//   (derived from the update stencils):
//     Ex=(2i+1,2j,2k)    Ey=(2i,2j+1,2k)    Ez=(2i,2j,2k+1)
//     Hx=(2i,2j+1,2k+1)  Hy=(2i+1,2j,2k+1)  Hz=(2i+1,2j+1,2k)
//   A plane wave along an integer direction m depends only on P = m . (doubled coords). The 3D update restricted
//   to such fields is a 1D recurrence in P with neighbours P +- m_a: the same arithmetic as the 3D kernels, so
//   the incident field is an exact solution of the discrete equations (leakage is rounding only).
//   TF box in doubled coords: x in [2 tfsf, 2 sfr], z in [2 tfsf, 2 sff], y in [2 tfsf, 2 sfu]
//   (the same TF/SF surface as at normal incidence; see k_correct_* above).
//   The 1D updates use the true-H form of the 3D kernels: H <- DA*H + DB*(-curl E), E <- ca*E + cb*(curl H).
//
//   Storage convention in this namespace: every three-component quantity (m, u, K, pol, J, the Box limits, the
//   arguments of inside() and Lines::at(), src_idx, the idx/idy/idz slots and the Slab fields) is in slot
//   order (x, z, y): index 0 = x, 1 = z, 2 = y. The component slots are EX, EZ, EY, HX, HZ, HY. (x, z, y) is an
//   odd permutation of (x, y, z), so a cross product written in slot components changes sign.
//   Host code converts with src/storage_frame.hpp (fdtd::sframe); the kernels below keep their hand-written
//   stencils (their SASS is pinned) and tests/unit/storage_frame_test.cc re-types them against that header.
// ===========================================================================
namespace dpw {
enum { EX = 0, EZ = 1, EY = 2, HX = 3, HZ = 4, HY = 5 };
struct Box { int x0, x1, z0, z1, y0, y1; };   // doubled-coordinate TF box, inclusive
// Is the doubled-coordinate point (X, Z, Y) inside the TF box? Host and device (the host builds the surface lists).
__host__ __device__ __forceinline__ bool inside(const Box& b, int X, int Z, int Y) {
    return X >= b.x0 && X <= b.x1 && Z >= b.z0 && Z <= b.z1 && Y >= b.y0 && Y <= b.y1;
}
struct Lines {   // the six 1D lattice arrays (device pointers) and the P mapping, passed by value
    fdtd::real_t* f[6];
    long long base;      // array index = P - base
    int mx, mz, my;      // components of m: P = mx*X + mz*Z + my*Y
    __device__ __forceinline__ fdtd::real_t at(int c, int X, int Z, int Y) const {
        return f[c][(long long)mx * X + (long long)mz * Z + (long long)my * Y - base];
    }
};

// ---- 1D recurrence: H half step (same arithmetic as k_update_H*_full in the background) ----
//   idx, idy, idz hold 1/dx, 1/dz, 1/dy (slot order x, z, y: idy and idz do not match their axes); the
//   lattice is cubic, so they are equal. A neighbour one cell away along axis a sits at P +- m_a.
__global__ static void k_dpw_H(Lines L, long long n, fdtd::real_t DA, fdtd::real_t DB,
                               fdtd::real_t idx, fdtd::real_t idy, fdtd::real_t idz, int reach) {
    long long p = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (p < reach || p >= n - reach) return;
    const int mx = L.mx, mz = L.mz, my = L.my;
    fdtd::real_t *Ex = L.f[EX], *Ez = L.f[EZ], *Ey = L.f[EY], *Hx = L.f[HX], *Hz = L.f[HZ], *Hy = L.f[HY];
    // Hx: (Ey(k+1)-Ey(k))/dz + (Ez(j)-Ez(j+1))/dy = -(curl E)_x ; Ey(k+1) sits at P+mz, Ey(k) at P-mz, ...
    // For a field linear in P the three brackets are -2 m x E' in slot order, i.e. -2 fdtd::sframe::cross_storage(m, E')
    // (checked in tests/unit/storage_frame_test.cc, which re-types these lines; device code does not call the header).
    { double v = DA * Hx[p] + DB * ((Ey[p + mz] - Ey[p - mz]) * idy + (Ez[p - my] - Ez[p + my]) * idz); Hx[p] = (fdtd::real_t)v; }
    { double v = DA * Hz[p] + DB * ((Ey[p - mx] - Ey[p + mx]) * idx + (Ex[p + my] - Ex[p - my]) * idz); Hz[p] = (fdtd::real_t)v; }
    { double v = DA * Hy[p] + DB * ((Ez[p + mx] - Ez[p - mx]) * idx + (Ex[p - mz] - Ex[p + mz]) * idy); Hy[p] = (fdtd::real_t)v; }
}
// ---- 1D recurrence: E half step (E <- ca*E + cb*(curl H)) + soft sheet source ----
//   sx, sz, sy: lattice indices of the source sheets of Ex, Ez, Ey. jx, jz, jy: the J components added there,
//   in slot order (x, z, y): jx is J_x (added to Ex) and jy is J_y (added to Ey).
__global__ static void k_dpw_E(Lines L, long long n, fdtd::real_t ca, fdtd::real_t cb,
                               fdtd::real_t idx, fdtd::real_t idy, fdtd::real_t idz, int reach,
                               long long sx, long long sz, long long sy,
                               fdtd::real_t jx, fdtd::real_t jz, fdtd::real_t jy,
                               const double* __restrict__ ptab, const int* __restrict__ step_dev) {
    long long p = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (p < reach || p >= n - reach) return;
    const double pulse = ptab[*step_dev];   // k_incident_E_pre has already advanced *step_dev to n
    const int mx = L.mx, mz = L.mz, my = L.my;
    // brackets = +2 fdtd::sframe::cross_storage(m, H') for a field linear in P (tests/unit/storage_frame_test.cc)
    fdtd::real_t *Ex = L.f[EX], *Ez = L.f[EZ], *Ey = L.f[EY], *Hx = L.f[HX], *Hz = L.f[HZ], *Hy = L.f[HY];
    { double v = ca * Ex[p] + cb * ((Hy[p - mz] - Hy[p + mz]) * idy + (Hz[p + my] - Hz[p - my]) * idz);
      if (p == sx) v += jx * pulse; Ex[p] = (fdtd::real_t)v; }
    { double v = ca * Ez[p] + cb * ((Hy[p + mx] - Hy[p - mx]) * idx + (Hx[p - my] - Hx[p + my]) * idz);
      if (p == sz) v += jz * pulse; Ez[p] = (fdtd::real_t)v; }
    { double v = ca * Ey[p] + cb * ((Hz[p - mx] - Hz[p + mx]) * idx + (Hx[p + mz] - Hx[p - mz]) * idy);
      if (p == sy) v += jy * pulse; Ey[p] = (fdtd::real_t)v; }
}
// NOTE: k_dpw_E reads H only and writes E only; k_dpw_H reads E only and writes H only
// => no intra-kernel races (same structure as the 3D update).

// ---- general TF/SF correction, H components (additive, after the 3D H update) ----
//   For a component F at point p and a stencil neighbour G at point q (M = 1 inside the TF box, 0 outside):
//   the neighbour value in F's region is G_stored(q) + (M_F(p) - M_G(q)) * G_inc(q). Only points whose
//   stencil straddles the surface change. i0/k0/j0 and ni/nk/nj are the x/z/y start and extent; threads run
//   fastest along j (y), the fastest storage index.
__global__ static void k_dpw_correct_H(fdtd::real_t* __restrict__ Hx, fdtd::Shape3 s_Hx,
                                       fdtd::real_t* __restrict__ Hz, fdtd::Shape3 s_Hz,
                                       fdtd::real_t* __restrict__ Hy, fdtd::Shape3 s_Hy,
                                       Lines L, Box b, fdtd::real_t DB,
                                       fdtd::real_t idx, fdtd::real_t idy, fdtd::real_t idz,
                                       int i0, int k0, int j0, int ni, int nk, int nj) {
    const int j = j0 + blockIdx.x * blockDim.x + threadIdx.x;
    const int k = k0 + blockIdx.y * blockDim.y + threadIdx.y;
    const int i = i0 + blockIdx.z * blockDim.z + threadIdx.z;
    if (j >= j0 + nj || k >= k0 + nk || i >= i0 + ni) return;
    const int X = 2 * i, Z = 2 * k, Y = 2 * j;
    {   // Hx at (x, y, z) = (X, Y+1, Z+1): (Ey(k+1)-Ey(k))/dz + (Ez(j)-Ez(j+1))/dy
        const int m = inside(b, X, Z + 1, Y + 1);
        const int a1 = m - inside(b, X, Z, Y + 1), a2 = m - inside(b, X, Z + 2, Y + 1);
        const int a3 = m - inside(b, X, Z + 1, Y + 2), a4 = m - inside(b, X, Z + 1, Y);
        if (a1 != 0 || a2 != 0 || a3 != 0 || a4 != 0) {
            const double t = ((double)a2 * L.at(EY, X, Z + 2, Y + 1) - (double)a1 * L.at(EY, X, Z, Y + 1)) * idy
                           + ((double)a4 * L.at(EZ, X, Z + 1, Y) - (double)a3 * L.at(EZ, X, Z + 1, Y + 2)) * idz;
            Hx[s_Hx.index(i, k, j)] += (fdtd::real_t)(DB * t);
        }
    }
    {   // Hz at (X+1, Y+1, Z): (Ey(i)-Ey(i+1))/dx + (Ex(j+1)-Ex(j))/dy
        const int m = inside(b, X + 1, Z, Y + 1);
        const int a1 = m - inside(b, X + 2, Z, Y + 1), a2 = m - inside(b, X, Z, Y + 1);
        const int a3 = m - inside(b, X + 1, Z, Y), a4 = m - inside(b, X + 1, Z, Y + 2);
        if (a1 != 0 || a2 != 0 || a3 != 0 || a4 != 0) {
            const double t = ((double)a2 * L.at(EY, X, Z, Y + 1) - (double)a1 * L.at(EY, X + 2, Z, Y + 1)) * idx
                           + ((double)a4 * L.at(EX, X + 1, Z, Y + 2) - (double)a3 * L.at(EX, X + 1, Z, Y)) * idz;
            Hz[s_Hz.index(i, k, j)] += (fdtd::real_t)(DB * t);
        }
    }
    {   // Hy at (X+1, Y, Z+1): (Ez(i+1)-Ez(i))/dx + (Ex(k)-Ex(k+1))/dz
        const int m = inside(b, X + 1, Z + 1, Y);
        const int a1 = m - inside(b, X, Z + 1, Y), a2 = m - inside(b, X + 2, Z + 1, Y);
        const int a3 = m - inside(b, X + 1, Z + 2, Y), a4 = m - inside(b, X + 1, Z, Y);
        if (a1 != 0 || a2 != 0 || a3 != 0 || a4 != 0) {
            const double t = ((double)a2 * L.at(EZ, X + 2, Z + 1, Y) - (double)a1 * L.at(EZ, X, Z + 1, Y)) * idx
                           + ((double)a4 * L.at(EX, X + 1, Z, Y) - (double)a3 * L.at(EX, X + 1, Z + 2, Y)) * idy;
            Hy[s_Hy.index(i, k, j)] += (fdtd::real_t)(DB * t);
        }
    }
}
// ---- general TF/SF correction, E components (additive, after the 3D E update; background cb) ----
__global__ static void k_dpw_correct_E(fdtd::real_t* __restrict__ Ex, fdtd::Shape3 s_Ex,
                                       fdtd::real_t* __restrict__ Ez, fdtd::Shape3 s_Ez,
                                       fdtd::real_t* __restrict__ Ey, fdtd::Shape3 s_Ey,
                                       Lines L, Box b, fdtd::real_t cb,
                                       fdtd::real_t idx, fdtd::real_t idy, fdtd::real_t idz,
                                       int i0, int k0, int j0, int ni, int nk, int nj) {
    const int j = j0 + blockIdx.x * blockDim.x + threadIdx.x;
    const int k = k0 + blockIdx.y * blockDim.y + threadIdx.y;
    const int i = i0 + blockIdx.z * blockDim.z + threadIdx.z;
    if (j >= j0 + nj || k >= k0 + nk || i >= i0 + ni) return;
    const int X = 2 * i, Z = 2 * k, Y = 2 * j;
    {   // Ex at (x, y, z) = (X+1, Y, Z): (Hy(k-1)-Hy(k))/dz + (Hz(j)-Hz(j-1))/dy ; Hy(k) at Z+1, Hz(j) at Y+1
        const int m = inside(b, X + 1, Z, Y);
        const int a1 = m - inside(b, X + 1, Z + 1, Y), a2 = m - inside(b, X + 1, Z - 1, Y);
        const int a3 = m - inside(b, X + 1, Z, Y - 1), a4 = m - inside(b, X + 1, Z, Y + 1);
        if (a1 != 0 || a2 != 0 || a3 != 0 || a4 != 0) {
            const double t = ((double)a2 * L.at(HY, X + 1, Z - 1, Y) - (double)a1 * L.at(HY, X + 1, Z + 1, Y)) * idy
                           + ((double)a4 * L.at(HZ, X + 1, Z, Y + 1) - (double)a3 * L.at(HZ, X + 1, Z, Y - 1)) * idz;
            Ex[s_Ex.index(i, k, j)] += (fdtd::real_t)(cb * t);
        }
    }
    {   // Ez at (X, Y, Z+1): (Hy(i)-Hy(i-1))/dx + (Hx(j-1)-Hx(j))/dy
        const int m = inside(b, X, Z + 1, Y);
        const int a1 = m - inside(b, X - 1, Z + 1, Y), a2 = m - inside(b, X + 1, Z + 1, Y);
        const int a3 = m - inside(b, X, Z + 1, Y + 1), a4 = m - inside(b, X, Z + 1, Y - 1);
        if (a1 != 0 || a2 != 0 || a3 != 0 || a4 != 0) {
            const double t = ((double)a2 * L.at(HY, X + 1, Z + 1, Y) - (double)a1 * L.at(HY, X - 1, Z + 1, Y)) * idx
                           + ((double)a4 * L.at(HX, X, Z + 1, Y - 1) - (double)a3 * L.at(HX, X, Z + 1, Y + 1)) * idz;
            Ez[s_Ez.index(i, k, j)] += (fdtd::real_t)(cb * t);
        }
    }
    {   // Ey at (X, Y+1, Z): (Hz(i-1)-Hz(i))/dx + (Hx(k)-Hx(k-1))/dz
        const int m = inside(b, X, Z, Y + 1);
        const int a1 = m - inside(b, X + 1, Z, Y + 1), a2 = m - inside(b, X - 1, Z, Y + 1);
        const int a3 = m - inside(b, X, Z - 1, Y + 1), a4 = m - inside(b, X, Z + 1, Y + 1);
        if (a1 != 0 || a2 != 0 || a3 != 0 || a4 != 0) {
            const double t = ((double)a2 * L.at(HZ, X - 1, Z, Y + 1) - (double)a1 * L.at(HZ, X + 1, Z, Y + 1)) * idx
                           + ((double)a4 * L.at(HX, X, Z + 1, Y + 1) - (double)a3 * L.at(HX, X, Z - 1, Y + 1)) * idy;
            Ey[s_Ey.index(i, k, j)] += (fdtd::real_t)(cb * t);
        }
    }
}
// Component C (0 = Hx, 1 = Hz, 2 = Hy) of k_dpw_correct_H over its static surface list of (i, k, j) cells;
// each arm is the same code as the corresponding block of k_dpw_correct_H.
template <int C>
__global__ static void k_dpw_correct_H_list(fdtd::real_t* __restrict__ Hx, fdtd::Shape3 s_Hx,
                                       fdtd::real_t* __restrict__ Hz, fdtd::Shape3 s_Hz,
                                       fdtd::real_t* __restrict__ Hy, fdtd::Shape3 s_Hy,
                                       Lines L, Box b, fdtd::real_t DB,
                                       fdtd::real_t idx, fdtd::real_t idy, fdtd::real_t idz,
                                       const int4* __restrict__ lst, int nl) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nl) return;
    const int4 c4 = lst[tid];
    const int i = c4.x, k = c4.y, j = c4.z;
    const int X = 2 * i, Z = 2 * k, Y = 2 * j;
    if (C == 0){   // Hx at (x, y, z) = (X, Y+1, Z+1): (Ey(k+1)-Ey(k))/dz + (Ez(j)-Ez(j+1))/dy
        const int m = inside(b, X, Z + 1, Y + 1);
        const int a1 = m - inside(b, X, Z, Y + 1), a2 = m - inside(b, X, Z + 2, Y + 1);
        const int a3 = m - inside(b, X, Z + 1, Y + 2), a4 = m - inside(b, X, Z + 1, Y);
        if (a1 != 0 || a2 != 0 || a3 != 0 || a4 != 0) {
            const double t = ((double)a2 * L.at(EY, X, Z + 2, Y + 1) - (double)a1 * L.at(EY, X, Z, Y + 1)) * idy
                           + ((double)a4 * L.at(EZ, X, Z + 1, Y) - (double)a3 * L.at(EZ, X, Z + 1, Y + 2)) * idz;
            Hx[s_Hx.index(i, k, j)] += (fdtd::real_t)(DB * t);
        }
    }
    else if (C == 1){   // Hz at (X+1, Y+1, Z): (Ey(i)-Ey(i+1))/dx + (Ex(j+1)-Ex(j))/dy
        const int m = inside(b, X + 1, Z, Y + 1);
        const int a1 = m - inside(b, X + 2, Z, Y + 1), a2 = m - inside(b, X, Z, Y + 1);
        const int a3 = m - inside(b, X + 1, Z, Y), a4 = m - inside(b, X + 1, Z, Y + 2);
        if (a1 != 0 || a2 != 0 || a3 != 0 || a4 != 0) {
            const double t = ((double)a2 * L.at(EY, X, Z, Y + 1) - (double)a1 * L.at(EY, X + 2, Z, Y + 1)) * idx
                           + ((double)a4 * L.at(EX, X + 1, Z, Y + 2) - (double)a3 * L.at(EX, X + 1, Z, Y)) * idz;
            Hz[s_Hz.index(i, k, j)] += (fdtd::real_t)(DB * t);
        }
    }
    else{   // Hy at (X+1, Y, Z+1): (Ez(i+1)-Ez(i))/dx + (Ex(k)-Ex(k+1))/dz
        const int m = inside(b, X + 1, Z + 1, Y);
        const int a1 = m - inside(b, X, Z + 1, Y), a2 = m - inside(b, X + 2, Z + 1, Y);
        const int a3 = m - inside(b, X + 1, Z + 2, Y), a4 = m - inside(b, X + 1, Z, Y);
        if (a1 != 0 || a2 != 0 || a3 != 0 || a4 != 0) {
            const double t = ((double)a2 * L.at(EZ, X + 2, Z + 1, Y) - (double)a1 * L.at(EZ, X, Z + 1, Y)) * idx
                           + ((double)a4 * L.at(EX, X + 1, Z, Y) - (double)a3 * L.at(EX, X + 1, Z + 2, Y)) * idy;
            Hy[s_Hy.index(i, k, j)] += (fdtd::real_t)(DB * t);
        }
    }
}
// Component C (0 = Ex, 1 = Ez, 2 = Ey) of k_dpw_correct_E over its static surface list of (i, k, j) cells;
// each arm is the same code as the corresponding block of k_dpw_correct_E.
template <int C>
__global__ static void k_dpw_correct_E_list(fdtd::real_t* __restrict__ Ex, fdtd::Shape3 s_Ex,
                                       fdtd::real_t* __restrict__ Ez, fdtd::Shape3 s_Ez,
                                       fdtd::real_t* __restrict__ Ey, fdtd::Shape3 s_Ey,
                                       Lines L, Box b, fdtd::real_t cb,
                                       fdtd::real_t idx, fdtd::real_t idy, fdtd::real_t idz,
                                       const int4* __restrict__ lst, int nl) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nl) return;
    const int4 c4 = lst[tid];
    const int i = c4.x, k = c4.y, j = c4.z;
    const int X = 2 * i, Z = 2 * k, Y = 2 * j;
    // Ex at (x, y, z) = (X+1, Y, Z): (Hy(k-1)-Hy(k))/dz + (Hz(j)-Hz(j-1))/dy ; Hy(k) at Z+1, Hz(j) at Y+1
    if (C == 0){
        const int m = inside(b, X + 1, Z, Y);
        const int a1 = m - inside(b, X + 1, Z + 1, Y), a2 = m - inside(b, X + 1, Z - 1, Y);
        const int a3 = m - inside(b, X + 1, Z, Y - 1), a4 = m - inside(b, X + 1, Z, Y + 1);
        if (a1 != 0 || a2 != 0 || a3 != 0 || a4 != 0) {
            const double t = ((double)a2 * L.at(HY, X + 1, Z - 1, Y) - (double)a1 * L.at(HY, X + 1, Z + 1, Y)) * idy
                           + ((double)a4 * L.at(HZ, X + 1, Z, Y + 1) - (double)a3 * L.at(HZ, X + 1, Z, Y - 1)) * idz;
            Ex[s_Ex.index(i, k, j)] += (fdtd::real_t)(cb * t);
        }
    }
    else if (C == 1){   // Ez at (X, Y, Z+1): (Hy(i)-Hy(i-1))/dx + (Hx(j-1)-Hx(j))/dy
        const int m = inside(b, X, Z + 1, Y);
        const int a1 = m - inside(b, X - 1, Z + 1, Y), a2 = m - inside(b, X + 1, Z + 1, Y);
        const int a3 = m - inside(b, X, Z + 1, Y + 1), a4 = m - inside(b, X, Z + 1, Y - 1);
        if (a1 != 0 || a2 != 0 || a3 != 0 || a4 != 0) {
            const double t = ((double)a2 * L.at(HY, X + 1, Z + 1, Y) - (double)a1 * L.at(HY, X - 1, Z + 1, Y)) * idx
                           + ((double)a4 * L.at(HX, X, Z + 1, Y - 1) - (double)a3 * L.at(HX, X, Z + 1, Y + 1)) * idz;
            Ez[s_Ez.index(i, k, j)] += (fdtd::real_t)(cb * t);
        }
    }
    else{   // Ey at (X, Y+1, Z): (Hz(i-1)-Hz(i))/dx + (Hx(k)-Hx(k-1))/dz
        const int m = inside(b, X, Z, Y + 1);
        const int a1 = m - inside(b, X + 1, Z, Y + 1), a2 = m - inside(b, X - 1, Z, Y + 1);
        const int a3 = m - inside(b, X, Z - 1, Y + 1), a4 = m - inside(b, X, Z + 1, Y + 1);
        if (a1 != 0 || a2 != 0 || a3 != 0 || a4 != 0) {
            const double t = ((double)a2 * L.at(HZ, X - 1, Z, Y + 1) - (double)a1 * L.at(HZ, X + 1, Z, Y + 1)) * idx
                           + ((double)a4 * L.at(HX, X, Z + 1, Y + 1) - (double)a3 * L.at(HX, X, Z - 1, Y + 1)) * idy;
            Ey[s_Ey.index(i, k, j)] += (fdtd::real_t)(cb * t);
        }
    }
}
// ---- leakage probe: max |E| in the scattered-field region vs in the total-field box (outside the CPML) ----
__device__ __forceinline__ void atomic_max_pos(float* a, float v) {   // v >= 0: int order == float order
    atomicMax(reinterpret_cast<int*>(a), __float_as_int(v));
}
__global__ static void k_dpw_leak(const fdtd::real_t* __restrict__ Ex, fdtd::Shape3 s_Ex,
                                  const fdtd::real_t* __restrict__ Ez, fdtd::Shape3 s_Ez,
                                  const fdtd::real_t* __restrict__ Ey, fdtd::Shape3 s_Ey,
                                  Box b, int lo, int hx, int hz, int hy, float* out /* [0]=sf [1]=tf */) {
    const int j = lo + blockIdx.x * blockDim.x + threadIdx.x;
    const int k = lo + blockIdx.y * blockDim.y + threadIdx.y;
    const int i = lo + blockIdx.z * blockDim.z + threadIdx.z;
    if (i > hx || k > hz || j > hy) return;
    const int X = 2 * i, Z = 2 * k, Y = 2 * j;
    const float ex = fabsf((float)Ex[s_Ex.index(i, k, j)]), ez = fabsf((float)Ez[s_Ez.index(i, k, j)]), ey = fabsf((float)Ey[s_Ey.index(i, k, j)]);
    atomic_max_pos(&out[inside(b, X + 1, Z, Y) ? 1 : 0], ex);
    atomic_max_pos(&out[inside(b, X, Z + 1, Y) ? 1 : 0], ez);
    atomic_max_pos(&out[inside(b, X, Z, Y + 1) ? 1 : 0], ey);
}

// ---- running DFT of the 1D lattice over the P range the flux box needs; layout a[c][p * (nfreq+1) + nf] ----
struct Acc6 { fdtd::cacc_t* a[6]; };
__global__ static void k_dpw_accum(Lines L, Acc6 A, long long Pa, long long nP,
                                   const fdtd::cacc_t* __restrict__ phase, int nfreq) {
    const long long t = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (t >= nP * (long long)nfreq) return;
    const long long p = t / nfreq; const int nf = (int)(t % nfreq) + 1;
    const fdtd::cacc_t ph = phase[nf];
    const long long ia = (Pa + p) - L.base;
    const size_t o = (size_t)p * (size_t)(nfreq + 1) + (size_t)nf;
    for (int c = 0; c < 6; ++c) A.a[c][o] += (double)L.f[c][ia] * ph;
}

// The DPW source: 1D lattice, coefficients, TF box and the correction work lists.
// All 3-vectors are stored in slot order (x, z, y), index 0 = x: the defaults m = (0, 1, 0) and pol = (1, 0, 0)
// mean propagation along +z with E along x (m is a placeholder: the DPW runs only when FDTD_INCIDENT_DIR sets it;
// pol is the default when FDTD_INCIDENT_POL is not given).
struct Source {
    bool enabled = false;
    int m[3] = {0, 1, 0};   // integer direction
    // pol: requested polarization; J: its discrete-transverse part (unit); u = m/|m|; K: discrete wave vector
    double pol[3] = {1, 0, 0}, J[3] = {0, 0, 0}, u[3] = {0, 1, 0}, K[3] = {0, 0, 0}, k0 = 0;
    fdtd::DeviceBuffer<fdtd::real_t> buf[6];
    Lines L{};
    long long n = 0, src_idx[3] = {0, 0, 0};   // lattice length; source-sheet index for Ex, Ez, Ey
    int reach = 0;
    Box box{};
    // correction region in cell indices, (x, z, y) order: ci0/cni along x, ck0/cnk along z, cj0/cnj along y
    int ci0 = 0, ck0 = 0, cj0 = 0, cni = 0, cnk = 0, cnj = 0;
    fdtd::real_t DA = 1, DB = 0, ca = 1, cb = 0, idx = 0, idy = 0, idz = 0;   // idx, idy, idz = 1/dx, 1/dz, 1/dy (slot order, not axis names)
    fdtd::real_t DB3 = 0, cb3 = 0;   // unscaled, for the 3D correction
    double bug_dt_scale = 1.0;       // FDTD_DPW_BUG_DT: test hook for a reverse test (scales the 1D coefficients)
    int leak_every = 0; int leak_lo = 0, leak_hx = 0, leak_hz = 0, leak_hy = 0;
    fdtd::DeviceBuffer<float> buf_leak; float* d_leak = nullptr; float leak_sf = 0, leak_tf = 0;
    cudaStream_t stream = nullptr;
    // Pulse table on the device, indexed by *step_dev, so the kernel arguments do not change from step to step
    // (required for CUDA-graph replay).
    fdtd::DeviceBuffer<double> buf_ptab; const double* ptab = nullptr; const int* step_dev = nullptr;
    // Same host expression as the pulse in Engine::step, so the table values are bitwise identical to it.
    void build_pulse(int nmax, double dt, double tau, double wcenter, const int* sd) {
        std::vector<double> h((size_t)nmax + 2u, 0.0);
        // FDTD_DPW_BUG_PTAB: test hook for a reverse test (shifts the table); never set in production.
        int sh = 0; if (const char* b = std::getenv("FDTD_DPW_BUG_PTAB")) sh = std::atoi(b);
        for (int q = 0; q <= nmax; ++q) {
            const int n = q + sh;
            h[(size_t)q] = std::exp(-std::pow(((double)n * dt - 4.0 * tau) / tau, 2.0)) * std::sin(wcenter * ((double)n * dt - 4.0 * tau));
        }
        buf_ptab = fdtd::make_device<double>(h.size()); ptab = buf_ptab.data();
        CUDA_CHECK(cudaMemcpy(buf_ptab.data(), h.data(), h.size() * sizeof(double), cudaMemcpyHostToDevice));
        step_dev = sd;
        if (sh) std::printf("[DPW] *** TOOTH: pulse table shifted by %d steps ***\n", sh);
    }
    long long pneed_lo = 0, pneed_hi = 0;   // P range of every component point in cells [tfsf-2, hi+2]
    // Incident-field DFT on the 1D lattice (for the flux-box post-processing in finalize_flux_and_c4)
    fdtd::DeviceBuffer<fdtd::cacc_t> acc_buf[6]; Acc6 acc{}; long long Pa = 0, nP = 0;
    const fdtd::cacc_t* phase = nullptr; int nfreq = 0;
    void setup_dft(const fdtd::cacc_t* ph, int nf) {
        phase = ph; nfreq = nf; Pa = pneed_lo; nP = pneed_hi - pneed_lo + 1;
        for (int c = 0; c < 6; ++c) {
            acc_buf[c] = fdtd::make_device<fdtd::cacc_t>((size_t)nP * (size_t)(nf + 1));
            CUDA_CHECK(cudaMemset(acc_buf[c].data(), 0, (size_t)nP * (size_t)(nf + 1) * sizeof(fdtd::cacc_t)));
            acc.a[c] = acc_buf[c].data();
        }
        std::printf("[DPW] incident DFT on the 1D lattice: %lld P values x %d frequencies x 6 components (%.1f MB)\n",
                    nP, nf, 6.0 * nP * (nf + 1) * sizeof(fdtd::cacc_t) / 1048576.0);
    }
    void accumulate() {
        if (!phase) return;
        const long long tot = nP * (long long)nfreq;
        k_dpw_accum<<<(unsigned)((tot + 255) / 256), 256, 0, stream>>>(L, acc, Pa, nP, phase, nfreq);
    }

    // The environment variables give vectors as x,y,z (core frame). The three-component arrays of this struct are
    // stored in slot order (x, z, y) (index 0 = x); the two readers below convert.
    static bool parse3i(const char* s, int* v) { int a[3]; if (!s || std::sscanf(s, "%d,%d,%d", &a[0], &a[1], &a[2]) != 3) return false; fdtd::sframe::to_storage(a, v); return true; }
    static bool parse3d(const char* s, double* v) { double a[3]; if (!s || std::sscanf(s, "%lf,%lf,%lf", &a[0], &a[1], &a[2]) != 3) return false; fdtd::sframe::to_storage(a, v); return true; }

    // place: the index geometry only (host, no allocation); configure() and the geometry audit call it.
    //   box      TF box in doubled coordinates, (x, z, y) order
    //   ci0..    correction region [tfsf-2, hi+2] in cell indices
    //   leak_*   region of the leakage probe (k_dpw_leak): lo = pml+1 on every axis, hi = N-pml-1
    void place(int tfsf, int sff, int sfr, int sfu, int Nx, int Nz, int Ny, int pml) {
        box = Box{2 * tfsf, 2 * sfr, 2 * tfsf, 2 * sff, 2 * tfsf, 2 * sfu};
        ci0 = tfsf - 2; ck0 = tfsf - 2; cj0 = tfsf - 2;
        cni = sfr + 2 - ci0 + 1; cnk = sff + 2 - ck0 + 1; cnj = sfu + 2 - cj0 + 1;
        leak_lo = pml + 1; leak_hx = Nx - pml - 1; leak_hz = Nz - pml - 1; leak_hy = Ny - pml - 1;
    }

    // Returns false if not requested; throws on invalid requests. Arguments are (x, z, y) ordered as well:
    // sfr, sff, sfu are the upper TF limits along x, z, y.
    bool configure(int tfsf, int sff, int sfr, int sfu, int Nx, int Nz, int Ny, int nmax, int pml,
                   double dx, double dz, double dy, double dt, double c, double wcenter,
                   double DA_, double DB_, double ca_, double cb_) {
        const char* s = std::getenv("FDTD_INCIDENT_DIR");
        if (!s) return false;
        if (!parse3i(s, m) || (m[0] == 0 && m[1] == 0 && m[2] == 0))
            throw std::runtime_error("FDTD_INCIDENT_DIR must be three integers, not all zero, e.g. 1,2,0");
        if (std::fabs(dx - dz) > 1e-12 * dx || std::fabs(dx - dy) > 1e-12 * dx)
            throw std::runtime_error("FDTD_INCIDENT_DIR needs dx == dy == dz (integer directions are defined on a cubic lattice)");
        if (const char* p = std::getenv("FDTD_INCIDENT_POL")) { if (!parse3d(p, pol)) throw std::runtime_error("FDTD_INCIDENT_POL must be three numbers"); }
        if (const char* bgs = std::getenv("FDTD_DPW_BUG_DT")) bug_dt_scale = std::atof(bgs);   // reverse-test hook
        if (const char* le = std::getenv("FDTD_LEAKPROBE")) leak_every = std::atoi(le);
        enabled = true;
        const double mn = std::sqrt(double(m[0]) * m[0] + double(m[1]) * m[1] + double(m[2]) * m[2]);
        for (int a = 0; a < 3; ++a) u[a] = m[a] / mn;
        // discrete dispersion at the centre frequency: (sin(w dt/2)/(c dt))^2 = sum sin^2(k u_a d/2)/d^2,
        // solved for k0 by bisection; K is the discrete wave vector, J the part of pol transverse to K
        const double lhs = std::pow(std::sin(wcenter * dt / 2) / (c * dt), 2);
        auto f = [&](double j) { double r = 0; for (int a = 0; a < 3; ++a) r += std::pow(std::sin(j * u[a] * dx / 2) / dx, 2); return r - lhs; };
        double lo_ = 1e-12 / dx, hi_ = 3.14159265358979 / dx;
        if (f(hi_) < 0) throw std::runtime_error("DPW: centre frequency above the lattice cut-off");
        for (int it = 0; it < 200; ++it) { double mid = 0.5 * (lo_ + hi_); (f(mid) > 0 ? hi_ : lo_) = mid; }
        k0 = 0.5 * (lo_ + hi_);
        double Kn = 0; for (int a = 0; a < 3; ++a) { K[a] = 2 * std::sin(k0 * u[a] * dx / 2) / dx; Kn += K[a] * K[a]; } Kn = std::sqrt(Kn);
        double pk = 0; for (int a = 0; a < 3; ++a) pk += pol[a] * K[a] / Kn;
        double jn = 0; for (int a = 0; a < 3; ++a) { J[a] = pol[a] - pk * K[a] / Kn; jn += J[a] * J[a]; } jn = std::sqrt(jn);
        if (jn < 1e-3) throw std::runtime_error("FDTD_INCIDENT_POL is (nearly) parallel to the propagation direction");
        for (int a = 0; a < 3; ++a) J[a] /= jn;
        // TF box (doubled coordinates, (x, z, y) order), correction region and leak-probe region: place()
        place(tfsf, sff, sfr, sfu, Nx, Nz, Ny, pml);
        // P range needed: all component points of the cell region [tfsf-2, hi+2] (cx1, cz1, cy1 are the x, z, y
        // upper limits), found from the corners of the region
        long long pmin = LLONG_MAX, pmax = LLONG_MIN;
        const int c0 = tfsf - 2, cx1 = sfr + 2, cz1 = sff + 2, cy1 = sfu + 2;
        for (int X : {2 * c0 - 1, 2 * cx1 + 2}) for (int Z : {2 * c0 - 1, 2 * cz1 + 2}) for (int Y : {2 * c0 - 1, 2 * cy1 + 2}) {
            long long P = (long long)m[0] * X + (long long)m[1] * Z + (long long)m[2] * Y;
            pmin = std::min(pmin, P); pmax = std::max(pmax, P); }
        pneed_lo = pmin; pneed_hi = pmax;
        const int mmax = std::max(std::abs(m[0]), std::max(std::abs(m[1]), std::abs(m[2])));
        reach = mmax;
        const long long margin_src = 4LL * mmax + 8;                   // source sheet behind the needed range
        const long long travel = 2LL * mmax * (long long)(nmax + 2) + 16;  // light cone of the 1D stencil
        const long long psrc = pmin - margin_src;
        const long long lo = psrc - travel, hi = pmax + travel;
        L.base = lo; n = hi - lo + 1;   // the lattice is long enough that its ends are never reached in nmax steps
        L.mx = m[0]; L.mz = m[1]; L.my = m[2];
        for (int cpt = 0; cpt < 6; ++cpt) {
            buf[cpt] = fdtd::make_device<fdtd::real_t>((size_t)n);
            CUDA_CHECK(cudaMemset(buf[cpt].data(), 0, (size_t)n * sizeof(fdtd::real_t)));
            L.f[cpt] = buf[cpt].data();
        }
        // E component a (0 = Ex, 1 = Ez, 2 = Ey) lives on P = m . offset_a (mod 2): put its source sheet on the
        // first P of that parity at or below psrc
        const int off[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
        for (int a = 0; a < 3; ++a) {
            const long long par = ((long long)m[0] * off[a][0] + (long long)m[1] * off[a][1] + (long long)m[2] * off[a][2]) & 1LL;
            long long P = psrc; if (((P % 2) + 2) % 2 != par) P -= 1;
            src_idx[a] = P - L.base;
        }
        DA = (fdtd::real_t)DA_; DB = (fdtd::real_t)(DB_ * bug_dt_scale);
        ca = (fdtd::real_t)ca_; cb = (fdtd::real_t)(cb_ * bug_dt_scale);
        DB3 = (fdtd::real_t)DB_; cb3 = (fdtd::real_t)cb_;
        idx = (fdtd::real_t)(1.0 / dx); idy = (fdtd::real_t)(1.0 / dz); idz = (fdtd::real_t)(1.0 / dy);
        if (ci0 < 2 || ck0 < 2 || cj0 < 2 || sfr + 3 > Nx || sff + 3 > Nz || sfu + 3 > Ny)
            throw std::runtime_error("DPW: TF box too close to the domain edge for the correction stencil");
        build_shell();
        build_lists();
        if (leak_every > 0) { buf_leak = fdtd::make_device<float>(2); d_leak = buf_leak.data(); CUDA_CHECK(cudaMemset(d_leak, 0, 2 * sizeof(float))); }
        {   // printed as physical (x, y, z)
            int mp[3]; double up[3], pp[3], Jp[3];
            fdtd::sframe::to_physical(m, mp); fdtd::sframe::to_physical(u, up);
            fdtd::sframe::to_physical(pol, pp); fdtd::sframe::to_physical(J, Jp);
            std::printf("[DPW] direction m=(%d,%d,%d)  u=(%.6f,%.6f,%.6f)  theta_from_z=%.4f deg  phi_from_x(in xy)=%.4f deg\n",
                        mp[0], mp[1], mp[2], up[0], up[1], up[2], std::acos(up[2]) * 180 / 3.14159265358979,
                        std::atan2(up[1], up[0]) * 180 / 3.14159265358979);
            std::printf("[DPW] pol request=(%.4f,%.4f,%.4f) -> discrete-transverse J=(%.6f,%.6f,%.6f) at k0*dx=%.6f\n",
                        pp[0], pp[1], pp[2], Jp[0], Jp[1], Jp[2], k0 * dx);
        }
        std::printf("[DPW] 1D lattice: %lld points (P %lld..%lld), source sheet P=%lld, stencil reach %d, TF box doubled x[%d,%d] z[%d,%d] y[%d,%d]%s\n",
                    n, lo, hi, psrc, reach, box.x0, box.x1, box.z0, box.z1, box.y0, box.y1,
                    bug_dt_scale != 1.0 ? "   *** TOOTH: 1D coefficients scaled ***" : "");
        std::fflush(stdout);
        return true;
    }
    // Only cells next to the TF surface need the correction, so the slab kernels run over six disjoint slabs that
    // form a T-cell shell (T = 4) of the correction region instead of the whole region.
    struct Slab { int i0, k0, j0, ni, nk, nj; };   // (x, z, y) order; filled from ci0/ck0/cj0
    Slab slab[6]; int nslab = 0;
    void build_shell() {
        // FDTD_DPW_BUG_SHELL: test hook for a reverse test (lower-x slab 1 cell thick); never set in production.
        const int T = 4, bug = std::getenv("FDTD_DPW_BUG_SHELL") ? 1 : 0;
        const int i1 = ci0 + cni - 1, k1 = ck0 + cnk - 1, j1 = cj0 + cnj - 1;
        if (cni < 2 * T + 1 || cnk < 2 * T + 1 || cnj < 2 * T + 1) {   // tiny box: one slab = whole region
            slab[0] = Slab{ci0, ck0, cj0, cni, cnk, cnj}; nslab = 1; return; }
        nslab = 0;
        slab[nslab++] = Slab{ci0, ck0, cj0, bug ? 1 : T, cnk, cnj};              // x low
        slab[nslab++] = Slab{i1 - T + 1, ck0, cj0, T, cnk, cnj};                 // x high
        const int ii0 = ci0 + T, nii = cni - 2 * T;
        slab[nslab++] = Slab{ii0, ck0, cj0, nii, T, cnj};                        // z low
        slab[nslab++] = Slab{ii0, k1 - T + 1, cj0, nii, T, cnj};                 // z high
        const int kk0 = ck0 + T, nkk = cnk - 2 * T;
        slab[nslab++] = Slab{ii0, kk0, cj0, nii, nkk, T};                        // y low
        slab[nslab++] = Slab{ii0, kk0, j1 - T + 1, nii, nkk, T};                 // y high
        long long cells = 0; for (int q = 0; q < nslab; ++q) cells += (long long)slab[q].ni * slab[q].nk * slab[q].nj;
        std::printf("[DPW] PROD-3 S1: TF/SF correction on a %d-cell shell: %lld of %lld cells%s\n", T, cells,
                    (long long)cni * cnk * cnj, bug ? "   *** TOOTH: lower-x slab 1 cell thick ***" : "");
    }
    // Static per-component surface lists (built from the same slabs): only the (i, k, j) cells whose stencil
    // straddles the TF surface, with the same tests as the kernels. Default; FDTD_DPW_SLABS=1 uses the slab kernels.
    // Lists 0..2 are Hx, Hz, Hy; 3..5 are Ex, Ez, Ey.
    fdtd::DeviceBuffer<int4> lst_buf[6]; const int4* lst[6] = {nullptr}; int nl[6] = {0}; bool use_list = true;
    // collect_lists: the host part of build_lists (no allocation); the geometry audit calls it too.
    void collect_lists(std::vector<int4> hH[3], std::vector<int4> hE[3]) const {
        for (int q = 0; q < nslab; ++q) {
          const Slab& y = slab[q];
          for (int i = y.i0; i < y.i0 + y.ni; ++i) for (int k = y.k0; k < y.k0 + y.nk; ++k) for (int j = y.j0; j < y.j0 + y.nj; ++j) {
            const int X = 2 * i, Z = 2 * k, Y = 2 * j;
            {
                const int m = inside(box, X, Z + 1, Y + 1);
                const int a1 = m - inside(box, X, Z, Y + 1), a2 = m - inside(box, X, Z + 2, Y + 1);
                const int a3 = m - inside(box, X, Z + 1, Y + 2), a4 = m - inside(box, X, Z + 1, Y);
                if (a1 != 0 || a2 != 0 || a3 != 0 || a4 != 0) hH[0].push_back(make_int4(i, k, j, 0));
            }
            {
                const int m = inside(box, X + 1, Z, Y + 1);
                const int a1 = m - inside(box, X + 2, Z, Y + 1), a2 = m - inside(box, X, Z, Y + 1);
                const int a3 = m - inside(box, X + 1, Z, Y), a4 = m - inside(box, X + 1, Z, Y + 2);
                if (a1 != 0 || a2 != 0 || a3 != 0 || a4 != 0) hH[1].push_back(make_int4(i, k, j, 0));
            }
            {
                const int m = inside(box, X + 1, Z + 1, Y);
                const int a1 = m - inside(box, X, Z + 1, Y), a2 = m - inside(box, X + 2, Z + 1, Y);
                const int a3 = m - inside(box, X + 1, Z + 2, Y), a4 = m - inside(box, X + 1, Z, Y);
                if (a1 != 0 || a2 != 0 || a3 != 0 || a4 != 0) hH[2].push_back(make_int4(i, k, j, 0));
            }
            {
                const int m = inside(box, X + 1, Z, Y);
                const int a1 = m - inside(box, X + 1, Z + 1, Y), a2 = m - inside(box, X + 1, Z - 1, Y);
                const int a3 = m - inside(box, X + 1, Z, Y - 1), a4 = m - inside(box, X + 1, Z, Y + 1);
                if (a1 != 0 || a2 != 0 || a3 != 0 || a4 != 0) hE[0].push_back(make_int4(i, k, j, 0));
            }
            {
                const int m = inside(box, X, Z + 1, Y);
                const int a1 = m - inside(box, X - 1, Z + 1, Y), a2 = m - inside(box, X + 1, Z + 1, Y);
                const int a3 = m - inside(box, X, Z + 1, Y + 1), a4 = m - inside(box, X, Z + 1, Y - 1);
                if (a1 != 0 || a2 != 0 || a3 != 0 || a4 != 0) hE[1].push_back(make_int4(i, k, j, 0));
            }
            {
                const int m = inside(box, X, Z, Y + 1);
                const int a1 = m - inside(box, X + 1, Z, Y + 1), a2 = m - inside(box, X - 1, Z, Y + 1);
                const int a3 = m - inside(box, X, Z - 1, Y + 1), a4 = m - inside(box, X, Z + 1, Y + 1);
                if (a1 != 0 || a2 != 0 || a3 != 0 || a4 != 0) hE[2].push_back(make_int4(i, k, j, 0));
            }
          }
        }
    }
    void build_lists() {
        use_list = !std::getenv("FDTD_DPW_SLABS");
        std::vector<int4> hH[3], hE[3];
        collect_lists(hH, hE);
        long long tot = 0;
        for (int c = 0; c < 6; ++c) {
            const std::vector<int4>& h = c < 3 ? hH[c] : hE[c - 3];
            nl[c] = (int)h.size(); tot += nl[c];
            if (nl[c] > 0) {
                lst_buf[c] = fdtd::make_device<int4>(h.size()); lst[c] = lst_buf[c].data();
                CUDA_CHECK(cudaMemcpy(lst_buf[c].data(), h.data(), h.size() * sizeof(int4), cudaMemcpyHostToDevice));
            }
        }
        std::printf("[DPW] SPEED-2: TF/SF correction on surface lists: Hx %d Hz %d Hy %d Ex %d Ez %d Ey %d (%lld entries)%s\n",
                    nl[0], nl[1], nl[2], nl[3], nl[4], nl[5], tot, use_list ? "" : "   FDTD_DPW_SLABS=1: slab kernels used");
    }
    void step_H(fdtd::real_t* Hx, fdtd::Shape3 sHx, fdtd::real_t* Hz, fdtd::Shape3 sHz, fdtd::real_t* Hy, fdtd::Shape3 sHy) {
        if (use_list) {
            if (nl[0]) k_dpw_correct_H_list<0><<<(nl[0] + 255) / 256, 256, 0, stream>>>(Hx, sHx, Hz, sHz, Hy, sHy, L, box, DB3, idx, idy, idz, lst[0], nl[0]);
            if (nl[1]) k_dpw_correct_H_list<1><<<(nl[1] + 255) / 256, 256, 0, stream>>>(Hx, sHx, Hz, sHz, Hy, sHy, L, box, DB3, idx, idy, idz, lst[1], nl[1]);
            if (nl[2]) k_dpw_correct_H_list<2><<<(nl[2] + 255) / 256, 256, 0, stream>>>(Hx, sHx, Hz, sHz, Hy, sHy, L, box, DB3, idx, idy, idz, lst[2], nl[2]);
            k_dpw_H<<<(unsigned)((n + 255) / 256), 256, 0, stream>>>(L, n, DA, DB, idx, idy, idz, reach);
            return;
        }
        dim3 b(32, 4, 2);
        for (int q = 0; q < nslab; ++q) {
            const Slab& y = slab[q]; dim3 g((y.nj + 31) / 32, (y.nk + 3) / 4, (y.ni + 1) / 2);
            k_dpw_correct_H<<<g, b, 0, stream>>>(Hx, sHx, Hz, sHz, Hy, sHy, L, box, DB3, idx, idy, idz, y.i0, y.k0, y.j0, y.ni, y.nk, y.nj);
        }
        k_dpw_H<<<(unsigned)((n + 255) / 256), 256, 0, stream>>>(L, n, DA, DB, idx, idy, idz, reach);
    }
    void step_E(fdtd::real_t* Ex, fdtd::Shape3 sEx, fdtd::real_t* Ez, fdtd::Shape3 sEz, fdtd::real_t* Ey, fdtd::Shape3 sEy, double pulse) {
        (void)pulse;   // the value comes from ptab[*step_dev] (graph-replayable)
        if (use_list) {
            if (nl[3]) k_dpw_correct_E_list<0><<<(nl[3] + 255) / 256, 256, 0, stream>>>(Ex, sEx, Ez, sEz, Ey, sEy, L, box, cb3, idx, idy, idz, lst[3], nl[3]);
            if (nl[4]) k_dpw_correct_E_list<1><<<(nl[4] + 255) / 256, 256, 0, stream>>>(Ex, sEx, Ez, sEz, Ey, sEy, L, box, cb3, idx, idy, idz, lst[4], nl[4]);
            if (nl[5]) k_dpw_correct_E_list<2><<<(nl[5] + 255) / 256, 256, 0, stream>>>(Ex, sEx, Ez, sEz, Ey, sEy, L, box, cb3, idx, idy, idz, lst[5], nl[5]);
            k_dpw_E<<<(unsigned)((n + 255) / 256), 256, 0, stream>>>(L, n, ca, cb, idx, idy, idz, reach,
                src_idx[0], src_idx[1], src_idx[2], (fdtd::real_t)J[0], (fdtd::real_t)J[1], (fdtd::real_t)J[2], ptab, step_dev);
            return;
        }
        dim3 b(32, 4, 2);
        for (int q = 0; q < nslab; ++q) {
            const Slab& y = slab[q]; dim3 g((y.nj + 31) / 32, (y.nk + 3) / 4, (y.ni + 1) / 2);
            k_dpw_correct_E<<<g, b, 0, stream>>>(Ex, sEx, Ez, sEz, Ey, sEy, L, box, cb3, idx, idy, idz, y.i0, y.k0, y.j0, y.ni, y.nk, y.nj);
        }
        k_dpw_E<<<(unsigned)((n + 255) / 256), 256, 0, stream>>>(L, n, ca, cb, idx, idy, idz, reach,
            src_idx[0], src_idx[1], src_idx[2], (fdtd::real_t)J[0], (fdtd::real_t)J[1], (fdtd::real_t)J[2], ptab, step_dev);
    }
    void probe(int step, const fdtd::real_t* Ex, fdtd::Shape3 sEx, const fdtd::real_t* Ez, fdtd::Shape3 sEz, const fdtd::real_t* Ey, fdtd::Shape3 sEy) {
        if (leak_every <= 0 || step % leak_every) return;
        const int nx = leak_hx - leak_lo + 1, nz = leak_hz - leak_lo + 1, ny = leak_hy - leak_lo + 1;
        dim3 b(32, 4, 2), g((ny + 31) / 32, (nz + 3) / 4, (nx + 1) / 2);
        k_dpw_leak<<<g, b, 0, stream>>>(Ex, sEx, Ez, sEz, Ey, sEy, box, leak_lo, leak_hx, leak_hz, leak_hy, d_leak);
    }
    void report(const char* tag) {
        if (leak_every <= 0) return;
        float h[2] = {0, 0};
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpy(h, d_leak, sizeof(h), cudaMemcpyDeviceToHost));
        leak_sf = h[0]; leak_tf = h[1];
        std::printf("[DPW-LEAK] %s  max|E| scattered-field shell = %.6e   total-field box = %.6e   ratio = %.6e\n",
                    tag, (double)h[0], (double)h[1], h[1] > 0 ? (double)h[0] / h[1] : -1.0);
        std::fflush(stdout);
    }
};
}   // namespace dpw

static dpw::Source* g_dpw = nullptr;   // read by finalize_flux_and_c4

// ===========================================================================
// Engine: the per-step kernel sequence (Engine::step) and its launch configurations.
// step() returns an fdtd::StepContext (step_plan.hpp) plus a run status. StepContext is an aggregate with
// default values, so fields can be added without breaking callers.
// ===========================================================================
struct StepResult {
    fdtd::StepContext ctx{};
    fdtd::RunStatus   status = fdtd::RunStatus::Completed;
};

struct Grid; struct MaterialGrid; struct Boundary; struct Source;
struct Materials; struct Fields; struct StepTiming; struct Monitor;
struct Dom;   // MG1b: one x slab (defined after MaterialGrid)



struct DesignDev; // --design: design lists, sources (defined after MaterialGrid)

struct Engine {
    // Every launch of the per-step path goes on this one stream: CUDA-graph capture records only the work of one
    // stream. It is a blocking stream, so it still synchronizes implicitly with setup/output code on the default
    // stream.
    fdtd::ScopedStream stream;
    // Builds the 29 launch configurations below.
    void build(Grid& grid, MaterialGrid& rho, Source& src, Monitor& mon);
    // 3D field updates (three H, three E)
    dim3 b3{}, gHx{}, gHz{}, gHy{};
    dim3 gEx{}, gEz{}, gEy{};
    // Unused: no kernel is launched with these.
    dim3 gClampEx{}, gClampEz{}, gClampEy{};
    // Drude point lists
    dim3 bDrude{}, gExDrude{}, gEzDrude{}, gEyDrude{};
    // TF/SF face corrections
    dim3 bTfsf{}, gTfsfHz{}, gTfsfHx{}, gTfsfEz{};
    // running DFT accumulation
    dim3 gNf{}, bAcc2{}, gIncHx{}, gIncEy{};
    dim3 bAcc3{}, gXY1{}, gXY2{}, gXZ1{};
    dim3 gXZ2{}, gYZ1{}, gYZ2{};

    // MG1b: per-slab launch configurations (the same formulas as build() with the slab's own Nx and Drude counts;
    // with one slab they equal gHx.. above), the halo copies and the bug hooks.
    void build_domain(Dom& D, const Source& src) const;
    std::vector<Dom>* p_dom = nullptr;      // the x slabs (one with a single domain), set by bind_domains()
    bool mg_bug_skip_h_halo = false;        // FDTD_OPEN_MG_BUG=skip_h_halo: the H halo copies are not done
    void bind_domains(std::vector<Dom>& d) { p_dom = &d; }
    void halo_H() const;   // after every H kernel: Hy, Hz plane Nx_d of slab d -> ghost plane 0 of slab d+1
    void halo_E() const;   // after every E kernel: Ey, Ez plane 1 of slab d+1 -> ghost plane Nx_d+1 of slab d
    // MG3: the devices (streams, events, per-device replicas of the 1-D arrays); one entry with one device
    MgCtx* p_mg = nullptr;
    // Collaborators, set by bind(). Pointers rather than reference members: the Engine is declared (and its dim3s
    // assigned) before the monitors exist.
    const Grid*         p_grid = nullptr;
    const MaterialGrid* p_rho  = nullptr;
    const Boundary*     p_bnd  = nullptr;
    const Source*       p_src  = nullptr;
    const Materials*    p_mats = nullptr;
    fdtd::IDftBackend*  p_monitors = nullptr;
    StepTiming*         p_tim  = nullptr;
    dpw::Source*        p_dpw  = nullptr;   // oblique-incidence DPW source; non-null only when FDTD_INCIDENT_DIR is set
    const DesignDev*    p_des  = nullptr;   // --design: design samples and current sources; null without --design
    void bind(const Grid& g, const MaterialGrid& r, const Boundary& b, const Source& sc,
              const Materials& m, fdtd::IDftBackend& mo, StepTiming& t) {
        p_grid = &g; p_rho = &r; p_bnd = &b; p_src = &sc;
        p_mats = &m; p_monitors = &mo; p_tim = &t;
    }
    StepResult step(const fdtd::StepContext& in);
    const fdtd_shutoff::Rule* p_sh = nullptr;









};

// ===========================================================================
// Fields: the simulation state that changes every step.
//
// All other buffers (Boundary, Monitor, Source, MaterialGrid) are computed at setup and read-only afterwards.
// So saving/restoring a run means serializing these buffers, and one inverse-design iteration means rebuilding
// MaterialGrid and zeroing these, leaving everything else untouched.
// ===========================================================================
struct Grid;       // needed by build_views(), defined after Fields
struct Boundary;   // same

struct Fields {
    void allocate(Grid& grid);   // the six fields and their three element counts
    void allocate_dispersive(MaterialGrid& rho, Materials& mats);
    // View3s are derived (pointer + two strides), computed once at setup by build_views() (defined out of class
    // further down) and read-only afterwards.
    fdtd::View3<fdtd::real_t> v_Ex;
    fdtd::View3<fdtd::real_t> v_Ez;
    fdtd::View3<fdtd::real_t> v_Ey;
    fdtd::View3<fdtd::real_t> v_Hx;
    fdtd::View3<fdtd::real_t> v_Hz;
    fdtd::View3<fdtd::real_t> v_Hy;
    fdtd::View3<fdtd::real_t> v_psi_Exz_1;
    fdtd::View3<fdtd::real_t> v_psi_Exz_2;
    fdtd::View3<fdtd::real_t> v_psi_Exy_1;
    fdtd::View3<fdtd::real_t> v_psi_Exy_2;
    fdtd::View3<fdtd::real_t> v_psi_Ezx_1;
    fdtd::View3<fdtd::real_t> v_psi_Ezx_2;
    fdtd::View3<fdtd::real_t> v_psi_Ezy_1;
    fdtd::View3<fdtd::real_t> v_psi_Ezy_2;
    fdtd::View3<fdtd::real_t> v_psi_Eyx_1;
    fdtd::View3<fdtd::real_t> v_psi_Eyx_2;
    fdtd::View3<fdtd::real_t> v_psi_Eyz_1;
    fdtd::View3<fdtd::real_t> v_psi_Eyz_2;
    fdtd::View3<fdtd::real_t> v_psi_Hxz_1;
    fdtd::View3<fdtd::real_t> v_psi_Hxz_2;
    fdtd::View3<fdtd::real_t> v_psi_Hxy_1;
    fdtd::View3<fdtd::real_t> v_psi_Hxy_2;
    fdtd::View3<fdtd::real_t> v_psi_Hzx_1;
    fdtd::View3<fdtd::real_t> v_psi_Hzx_2;
    fdtd::View3<fdtd::real_t> v_psi_Hzy_1;
    fdtd::View3<fdtd::real_t> v_psi_Hzy_2;
    fdtd::View3<fdtd::real_t> v_psi_Hyx_1;
    fdtd::View3<fdtd::real_t> v_psi_Hyx_2;
    fdtd::View3<fdtd::real_t> v_psi_Hyz_1;
    fdtd::View3<fdtd::real_t> v_psi_Hyz_2;
    void build_views(const Grid& grid, const Boundary& bnd);
    // Element counts of the E arrays (their allocation sizes).
    size_t nExTot = 0, nEzTot = 0, nEyTot = 0;
    // E/H
    fdtd::DeviceBuffer<fdtd::real_t> buf_Ex, buf_Ez, buf_Ey, buf_Hx;
    fdtd::DeviceBuffer<fdtd::real_t> buf_Hz, buf_Hy;
    fdtd::real_t *Ex = nullptr, *Ez = nullptr, *Ey = nullptr, *Hx = nullptr;
    fdtd::real_t *Hz = nullptr, *Hy = nullptr;
    // CPML memory variables (psi)
    fdtd::DeviceBuffer<fdtd::real_t> buf_psi_Exz_1, buf_psi_Exz_2, buf_psi_Exy_1, buf_psi_Exy_2;
    fdtd::DeviceBuffer<fdtd::real_t> buf_psi_Ezx_1, buf_psi_Ezx_2, buf_psi_Ezy_1, buf_psi_Ezy_2;
    fdtd::DeviceBuffer<fdtd::real_t> buf_psi_Eyx_1, buf_psi_Eyx_2, buf_psi_Eyz_1, buf_psi_Eyz_2;
    fdtd::DeviceBuffer<fdtd::real_t> buf_psi_Hxz_1, buf_psi_Hxz_2, buf_psi_Hxy_1, buf_psi_Hxy_2;
    fdtd::DeviceBuffer<fdtd::real_t> buf_psi_Hzx_1, buf_psi_Hzx_2, buf_psi_Hzy_1, buf_psi_Hzy_2;
    fdtd::DeviceBuffer<fdtd::real_t> buf_psi_Hyx_1, buf_psi_Hyx_2, buf_psi_Hyz_1, buf_psi_Hyz_2;
    fdtd::real_t *psi_Exz_1 = nullptr, *psi_Exz_2 = nullptr, *psi_Exy_1 = nullptr, *psi_Exy_2 = nullptr;
    fdtd::real_t *psi_Ezx_1 = nullptr, *psi_Ezx_2 = nullptr, *psi_Ezy_1 = nullptr, *psi_Ezy_2 = nullptr;
    fdtd::real_t *psi_Eyx_1 = nullptr, *psi_Eyx_2 = nullptr, *psi_Eyz_1 = nullptr, *psi_Eyz_2 = nullptr;
    fdtd::real_t *psi_Hxz_1 = nullptr, *psi_Hxz_2 = nullptr, *psi_Hxy_1 = nullptr, *psi_Hxy_2 = nullptr;
    fdtd::real_t *psi_Hzx_1 = nullptr, *psi_Hzx_2 = nullptr, *psi_Hzy_1 = nullptr, *psi_Hzy_2 = nullptr;
    fdtd::real_t *psi_Hyx_1 = nullptr, *psi_Hyx_2 = nullptr, *psi_Hyz_1 = nullptr, *psi_Hyz_2 = nullptr;
    // E of the previous step, saved at Drude points for the unfused centered-Q update
    fdtd::DeviceBuffer<fdtd::real_t> buf_Ex_prev, buf_Ez_prev, buf_Ey_prev;
    fdtd::real_t *Ex_prev = nullptr, *Ez_prev = nullptr, *Ey_prev = nullptr;
    // Centered-Q ADE state Q^n at the Drude points: Qy_* for Ex, Qz_* for Ez, Qx_* for Ey (the letters of
    // Qy_* and Qx_* do not match their components).
    fdtd::DeviceBuffer<fdtd::real_t> buf_Qx_re, buf_Qx_im, buf_Qz_re, buf_Qz_im;
    fdtd::DeviceBuffer<fdtd::real_t> buf_Qy_re, buf_Qy_im;
    fdtd::real_t *Qx_re = nullptr, *Qx_im = nullptr, *Qz_re = nullptr, *Qz_im = nullptr;
    fdtd::real_t *Qy_re = nullptr, *Qy_im = nullptr;
    // Backups of the fields on the TF/SF faces (taken before the update, used by the corrections).
    fdtd::DeviceBuffer<fdtd::real_t> buf_Exbb, buf_Exff, buf_Ezll, buf_Ezrr;
    fdtd::DeviceBuffer<fdtd::real_t> buf_Hzdd, buf_Hzuu, buf_Hybb, buf_Hyff;
    fdtd::real_t *Exbb = nullptr, *Exff = nullptr, *Ezll = nullptr, *Ezrr = nullptr;
    fdtd::real_t *Hzdd = nullptr, *Hzuu = nullptr, *Hybb = nullptr, *Hyff = nullptr;
};

// ===========================================================================
// Monitor: all accumulators of the flux-box running DFT, the frequency table and the phase table.
//
// Allocated at setup and then accumulated by kernels. Its content changes during a run, but it is accumulated
// data, not state: one inverse-design iteration zeroes it together with Fields.
//
// jf/jb/jr/jl/ju/jd are the flux integrals over the six faces (EXT[nf] = -(jf+...+jd)/...), not face positions.
//
// Face suffixes: f/b = high/low z face, r/l = high/low x face, u/d = high/low y face.
// Sizes: nxf/nxf1 count along x, nzf/nzf1 along z, nyf/nyf1 along y.
// The *inc*_c arrays are the incident-line values (Exinc*, Hyinc*).
// ===========================================================================
struct Monitor {
    void build_buffers(Grid& grid, Source& src, fdtd::coeff_t pi, fdtd::coeff_t c);   // frequencies, 24 accumulators
    void promote();   // moves phase / wstep to the device
    // Host copies of the accumulators after they are copied back from the device (owned here, next to the data).
    std::unique_ptr<fdtd::cacc_t[]> host_Exefb_c;
    std::unique_ptr<fdtd::cacc_t[]> host_Exefd_c;
    std::unique_ptr<fdtd::cacc_t[]> host_Exeff_c;
    std::unique_ptr<fdtd::cacc_t[]> host_Exefu_c;
    std::unique_ptr<fdtd::cacc_t[]> host_Exincefb_c;
    std::unique_ptr<fdtd::cacc_t[]> host_Exincefd_c;
    std::unique_ptr<fdtd::cacc_t[]> host_Exinceff_c;
    std::unique_ptr<fdtd::cacc_t[]> host_Exincefu_c;
    std::unique_ptr<fdtd::cacc_t[]> host_Ezefd_c;
    std::unique_ptr<fdtd::cacc_t[]> host_Ezefl_c;
    std::unique_ptr<fdtd::cacc_t[]> host_Ezefr_c;
    std::unique_ptr<fdtd::cacc_t[]> host_Ezefu_c;
    std::unique_ptr<fdtd::cacc_t[]> host_Eyefb_c;
    std::unique_ptr<fdtd::cacc_t[]> host_Eyeff_c;
    std::unique_ptr<fdtd::cacc_t[]> host_Eyefl_c;
    std::unique_ptr<fdtd::cacc_t[]> host_Eyefr_c;
    std::unique_ptr<fdtd::cacc_t[]> host_Hxefb_c;
    std::unique_ptr<fdtd::cacc_t[]> host_Hxefd_c;
    std::unique_ptr<fdtd::cacc_t[]> host_Hxeff_c;
    std::unique_ptr<fdtd::cacc_t[]> host_Hxefu_c;
    std::unique_ptr<fdtd::cacc_t[]> host_Hzefd_c;
    std::unique_ptr<fdtd::cacc_t[]> host_Hzefl_c;
    std::unique_ptr<fdtd::cacc_t[]> host_Hzefr_c;
    std::unique_ptr<fdtd::cacc_t[]> host_Hzefu_c;
    std::unique_ptr<fdtd::cacc_t[]> host_Hyefb_c;
    std::unique_ptr<fdtd::cacc_t[]> host_Hyeff_c;
    std::unique_ptr<fdtd::cacc_t[]> host_Hyefl_c;
    std::unique_ptr<fdtd::cacc_t[]> host_Hyefr_c;
    std::unique_ptr<fdtd::cacc_t[]> host_Hyincefb_c;
    std::unique_ptr<fdtd::cacc_t[]> host_Hyinceff_c;
    std::unique_ptr<fdtd::cacc_t[]> host_Hyincefl_c;
    std::unique_ptr<fdtd::cacc_t[]> host_Hyincefr_c;
    std::unique_ptr<fdtd::cacc_t[]> host_phase;
    std::unique_ptr<fdtd::cacc_t[]> host_snc;
    std::unique_ptr<fdtd::cacc_t[]> host_wstep;
    // View3s of the accumulators, filled by build_views() (defined out of class further down).
    fdtd::View3<fdtd::cacc_t> v_Exefb_c;
    fdtd::View3<fdtd::cacc_t> v_Exefd_c;
    fdtd::View3<fdtd::cacc_t> v_Exeff_c;
    fdtd::View3<fdtd::cacc_t> v_Exefu_c;
    fdtd::View3<fdtd::cacc_t> v_Ezefd_c;
    fdtd::View3<fdtd::cacc_t> v_Ezefl_c;
    fdtd::View3<fdtd::cacc_t> v_Ezefr_c;
    fdtd::View3<fdtd::cacc_t> v_Ezefu_c;
    fdtd::View3<fdtd::cacc_t> v_Eyefb_c;
    fdtd::View3<fdtd::cacc_t> v_Eyeff_c;
    fdtd::View3<fdtd::cacc_t> v_Eyefl_c;
    fdtd::View3<fdtd::cacc_t> v_Eyefr_c;
    fdtd::View3<fdtd::cacc_t> v_Hxefb_c;
    fdtd::View3<fdtd::cacc_t> v_Hxefd_c;
    fdtd::View3<fdtd::cacc_t> v_Hxeff_c;
    fdtd::View3<fdtd::cacc_t> v_Hxefu_c;
    fdtd::View3<fdtd::cacc_t> v_Hzefd_c;
    fdtd::View3<fdtd::cacc_t> v_Hzefl_c;
    fdtd::View3<fdtd::cacc_t> v_Hzefr_c;
    fdtd::View3<fdtd::cacc_t> v_Hzefu_c;
    fdtd::View3<fdtd::cacc_t> v_Hyefb_c;
    fdtd::View3<fdtd::cacc_t> v_Hyeff_c;
    fdtd::View3<fdtd::cacc_t> v_Hyefl_c;
    fdtd::View3<fdtd::cacc_t> v_Hyefr_c;
    void build_views();
    int ntff = 0, nfreq = 0, tff = 0;
    int nxf = 0, nxf1 = 0, nzf = 0, nzf1 = 0, nyf = 0, nyf1 = 0;
    double jf = 0.0, jb = 0.0, jr = 0.0, jl = 0.0, ju = 0.0, jd = 0.0;   // flux integrals of the six faces
    fdtd::DeviceBuffer<double> buf_ABSX, buf_EXT, buf_SCA, buf_lambda_nm;
    fdtd::DeviceBuffer<double> buf_omega, buf_wave;
    fdtd::DeviceBuffer<fdtd::cacc_t> buf_Exefb_c, buf_Exefd_c, buf_Exeff_c, buf_Exefu_c;
    fdtd::DeviceBuffer<fdtd::cacc_t> buf_Exincefb_c, buf_Exincefd_c, buf_Exinceff_c, buf_Exincefu_c;
    fdtd::DeviceBuffer<fdtd::cacc_t> buf_Ezefd_c, buf_Ezefl_c, buf_Ezefr_c, buf_Ezefu_c;
    fdtd::DeviceBuffer<fdtd::cacc_t> buf_Eyefb_c, buf_Eyeff_c, buf_Eyefl_c, buf_Eyefr_c;
    fdtd::DeviceBuffer<fdtd::cacc_t> buf_Hxefb_c, buf_Hxefd_c, buf_Hxeff_c, buf_Hxefu_c;
    fdtd::DeviceBuffer<fdtd::cacc_t> buf_Hzefd_c, buf_Hzefl_c, buf_Hzefr_c, buf_Hzefu_c;
    fdtd::DeviceBuffer<fdtd::cacc_t> buf_Hyefb_c, buf_Hyeff_c, buf_Hyefl_c, buf_Hyefr_c;
    fdtd::DeviceBuffer<fdtd::cacc_t> buf_Hyincefb_c, buf_Hyinceff_c, buf_Hyincefl_c, buf_Hyincefr_c;
    fdtd::DeviceBuffer<fdtd::cacc_t> buf_phase, buf_snc, buf_wstep;
    double *ABSX = nullptr, *EXT = nullptr, *SCA = nullptr, *lambda_nm = nullptr;
    double *omega = nullptr, *wave = nullptr;
    fdtd::cacc_t *Exefb_c = nullptr, *Exefd_c = nullptr, *Exeff_c = nullptr, *Exefu_c = nullptr;
    fdtd::cacc_t *Exincefb_c = nullptr, *Exincefd_c = nullptr, *Exinceff_c = nullptr, *Exincefu_c = nullptr;
    fdtd::cacc_t *Ezefd_c = nullptr, *Ezefl_c = nullptr, *Ezefr_c = nullptr, *Ezefu_c = nullptr;
    fdtd::cacc_t *Eyefb_c = nullptr, *Eyeff_c = nullptr, *Eyefl_c = nullptr, *Eyefr_c = nullptr;
    fdtd::cacc_t *Hxefb_c = nullptr, *Hxefd_c = nullptr, *Hxeff_c = nullptr, *Hxefu_c = nullptr;
    fdtd::cacc_t *Hzefd_c = nullptr, *Hzefl_c = nullptr, *Hzefr_c = nullptr, *Hzefu_c = nullptr;
    fdtd::cacc_t *Hyefb_c = nullptr, *Hyeff_c = nullptr, *Hyefl_c = nullptr, *Hyefr_c = nullptr;
    fdtd::cacc_t *Hyincefb_c = nullptr, *Hyinceff_c = nullptr, *Hyincefl_c = nullptr, *Hyincefr_c = nullptr;
    fdtd::cacc_t *phase = nullptr, *snc = nullptr, *wstep = nullptr;
};

// ===========================================================================
// Boundary: all CPML coefficients. Computed once at setup and read-only afterwards, so an inverse-design
// iteration does not rebuild it. Each face has a kind (PML / Periodic / PEC / PMC); a symmetry plane is PEC or PMC
// plus a halved domain, not a separate subsystem. In the open-space scene all six faces are CPML.
// Suffix _1 = low face, _2 = high face.
// ===========================================================================
struct Boundary {
    void build(Grid& grid, Materials& mats, Fields& fld, fdtd::coeff_t epso, fdtd::coeff_t muo);   // six-face CPML
    // MG1b: the CPML psi arrays of one x slab (grid.Nx = the slab's extent). The x-face psi arrays (nxPML+1 layers,
    // indexed by the global i) are allocated in full only where lo_x / hi_x say the slab owns that face (a dummy
    // element elsewhere); with one slab both are true and the sizes are the single-domain ones.
    void alloc_psi(const Grid& grid, Fields& fld, bool lo_x, bool hi_x);
    void place_faces();   // PML_thickness and the per-face thickness (host; also used by the geometry audit)
    void advise(Grid& grid, int dev);   // memory placement hints for den_*
    void promote();
    // Kind of each face; here all six are CPML (openspace_policy()). It uses no device memory, is not in the
    // registry and is not passed to any kernel: it only decides what is computed at setup.
    fdtd::BoundaryPolicy policy = fdtd::openspace_policy();
    // Thickness of face f (fdtd::Face, boundary_policy.hpp).
    int& thickness(int f) {
        switch (f) {
            case fdtd::XLO: return nxPML_1;  case fdtd::XHI: return nxPML_2;
            case fdtd::ZLO: return nzPML_1;  case fdtd::ZHI: return nzPML_2;
            case fdtd::YLO: return nyPML_1;  default:        return nyPML_2;
        }
    }
    int PML_thickness = 0;
    int nxPML_1 = 0, nxPML_2 = 0, nzPML_1 = 0, nzPML_2 = 0, nyPML_1 = 0, nyPML_2 = 0;
    fdtd::DeviceBuffer<double> buf_alphae_x_PML_1, buf_alphae_x_PML_2, buf_alphae_z_PML_1, buf_alphae_z_PML_2;
    fdtd::DeviceBuffer<double> buf_alphae_y_PML_1, buf_alphae_y_PML_2, buf_alphah_x_PML_1, buf_alphah_x_PML_2;
    fdtd::DeviceBuffer<double> buf_alphah_z_PML_1, buf_alphah_z_PML_2, buf_alphah_y_PML_1, buf_alphah_y_PML_2;
    fdtd::DeviceBuffer<double> buf_kappae_x_PML_1, buf_kappae_x_PML_2, buf_kappae_z_PML_1, buf_kappae_z_PML_2;
    fdtd::DeviceBuffer<double> buf_kappae_y_PML_1, buf_kappae_y_PML_2, buf_kappah_x_PML_1, buf_kappah_x_PML_2;
    fdtd::DeviceBuffer<double> buf_kappah_z_PML_1, buf_kappah_z_PML_2, buf_kappah_y_PML_1, buf_kappah_y_PML_2;
    fdtd::DeviceBuffer<double> buf_sige_x_PML_1, buf_sige_x_PML_2, buf_sige_z_PML_1, buf_sige_z_PML_2;
    fdtd::DeviceBuffer<double> buf_sige_y_PML_1, buf_sige_y_PML_2, buf_sigh_x_PML_1, buf_sigh_x_PML_2;
    fdtd::DeviceBuffer<double> buf_sigh_z_PML_1, buf_sigh_z_PML_2, buf_sigh_y_PML_1, buf_sigh_y_PML_2;
    fdtd::DeviceBuffer<fdtd::real_t> buf_be_x_1, buf_be_x_2, buf_be_z_1, buf_be_z_2;
    fdtd::DeviceBuffer<fdtd::real_t> buf_be_y_1, buf_be_y_2, buf_bh_x_1, buf_bh_x_2;
    fdtd::DeviceBuffer<fdtd::real_t> buf_bh_z_1, buf_bh_z_2, buf_bh_y_1, buf_bh_y_2;
    fdtd::DeviceBuffer<fdtd::real_t> buf_ce_x_1, buf_ce_x_2, buf_ce_z_1, buf_ce_z_2;
    fdtd::DeviceBuffer<fdtd::real_t> buf_ce_y_1, buf_ce_y_2, buf_ch_x_1, buf_ch_x_2;
    fdtd::DeviceBuffer<fdtd::real_t> buf_ch_z_1, buf_ch_z_2, buf_ch_y_1, buf_ch_y_2;
    fdtd::DeviceBuffer<fdtd::real_t> buf_den_ex, buf_den_ez, buf_den_ey, buf_den_hx;
    fdtd::DeviceBuffer<fdtd::real_t> buf_den_hz, buf_den_hy;
    // host-side intermediate profiles (double)
    double *alphae_x_PML_1 = nullptr, *alphae_x_PML_2 = nullptr, *alphae_z_PML_1 = nullptr, *alphae_z_PML_2 = nullptr;
    double *alphae_y_PML_1 = nullptr, *alphae_y_PML_2 = nullptr, *alphah_x_PML_1 = nullptr, *alphah_x_PML_2 = nullptr;
    double *alphah_z_PML_1 = nullptr, *alphah_z_PML_2 = nullptr, *alphah_y_PML_1 = nullptr, *alphah_y_PML_2 = nullptr;
    double *kappae_x_PML_1 = nullptr, *kappae_x_PML_2 = nullptr, *kappae_z_PML_1 = nullptr, *kappae_z_PML_2 = nullptr;
    double *kappae_y_PML_1 = nullptr, *kappae_y_PML_2 = nullptr, *kappah_x_PML_1 = nullptr, *kappah_x_PML_2 = nullptr;
    double *kappah_z_PML_1 = nullptr, *kappah_z_PML_2 = nullptr, *kappah_y_PML_1 = nullptr, *kappah_y_PML_2 = nullptr;
    double *sige_x_PML_1 = nullptr, *sige_x_PML_2 = nullptr, *sige_z_PML_1 = nullptr, *sige_z_PML_2 = nullptr;
    double *sige_y_PML_1 = nullptr, *sige_y_PML_2 = nullptr, *sigh_x_PML_1 = nullptr, *sigh_x_PML_2 = nullptr;
    double *sigh_z_PML_1 = nullptr, *sigh_z_PML_2 = nullptr, *sigh_y_PML_1 = nullptr, *sigh_y_PML_2 = nullptr;
    // passed to the kernels
    fdtd::real_t *be_x_1 = nullptr, *be_x_2 = nullptr, *be_z_1 = nullptr, *be_z_2 = nullptr;
    fdtd::real_t *be_y_1 = nullptr, *be_y_2 = nullptr, *bh_x_1 = nullptr, *bh_x_2 = nullptr;
    fdtd::real_t *bh_z_1 = nullptr, *bh_z_2 = nullptr, *bh_y_1 = nullptr, *bh_y_2 = nullptr;
    fdtd::real_t *ce_x_1 = nullptr, *ce_x_2 = nullptr, *ce_z_1 = nullptr, *ce_z_2 = nullptr;
    fdtd::real_t *ce_y_1 = nullptr, *ce_y_2 = nullptr, *ch_x_1 = nullptr, *ch_x_2 = nullptr;
    fdtd::real_t *ch_z_1 = nullptr, *ch_z_2 = nullptr, *ch_y_1 = nullptr, *ch_y_2 = nullptr;
    fdtd::real_t *den_ex = nullptr, *den_ez = nullptr, *den_ey = nullptr, *den_hx = nullptr;
    fdtd::real_t *den_hz = nullptr, *den_hy = nullptr;
};

// ===========================================================================
// Grid: the space and time discretization. Immutable after construction.
// The PML thickness is not here: it is a property of the boundary (see Boundary).
// ===========================================================================
struct Grid {
    int from(const fdtd::Config& cfg, double dy_nm_cfg, fdtd::coeff_t c);   // builds the grid from the Config
    int    Nx = 0, Nz = 0, Ny = 0;   // cells per axis
    int    gridN = 0;                // cube edge from the CLI (Nx = Ny = Nz = gridN)
    double dx = 0.0, dz = 0.0, dy = 0.0;   // graded grid: the coarse spacing (all of the CPML, TF/SF, flux boxes)
    double dt = 0.0;                 // = courant * dx / c (dx = dy = dz); graded: courant * hmin / c
    int    nmax = 0;                 // number of steps; nmax*dt is the time window
    // ---- graded grid (step NU3, FDTD_NU_FINE_NM; graded_open.hpp). Uniform: graded = false, hmin == dx and every
    //      per-index width below is the scalar spacing itself, so expressions that read them keep their bits. ----
    bool   graded = false;
    double hmin = 0.0;               // smallest spacing on any axis (uniform: dx)
    fdtd::GridAxis xax, yax, zax;    // per-index primal dH / dual dE widths (graded_open.hpp axis convention)
    fdtd::OpenGrading gx;            // graded layout (the same on the three axes: Nx = Ny = Nz, one fine block)
    // Positions relative to the scatterer centre (m): integer (E) and half (H) nodes of each axis; graded only.
    std::vector<double> pEx, pHx, pEy, pHy, pEz, pHz;
};

// ===========================================================================
// Source: normal-incidence TF/SF injection and its auxiliary 1D incident line.
// Core frame: incidence along +z (the line is driven at its low-z end), E along x, H along y (Exinc, Hyinc on
// the line).
//
// The absorbing layers at both ends of the 1D line (pm/m1d, the *l/*r coefficients) live here too: they belong
// to the auxiliary line, not to the boundary of the 3D domain.
// ===========================================================================
struct Source {
    void build_lines(Grid& grid, Materials& mats, fdtd::coeff_t epso, fdtd::coeff_t muo);   // 1D line + coefficients
    void allocate_faces(Grid& grid, Fields& fld);   // TF/SF box and the face backups
    void place_box(const Grid& grid);   // TF/SF box indices only (host; also used by the geometry audit)
    fdtd::Line1DPml line_pml(const Grid& grid, double eps_bg, fdtd::coeff_t epso, fdtd::coeff_t muo, double dline);   // 1D-line PML
    // memory placement hints for the line coefficients, and the move to the device
    void advise(Grid& grid, int dev);
    void promote();
    // TF/SF surface in the 3D domain: low index tfsf on every axis; high index sfr (x), sff (z), sfu (y)
    int tfsf = 0, sff = 0, sfr = 0, sfu = 0;
    // Scalar spacings of the TF/SF incident terms (kernel arguments) and of the 1D line: grid.dz / grid.dx on a
    // uniform grid and on the legacy graded layout (the same doubles as before); the fine spacing with FDTD_NU_INNER.
    double dfz = 0.0, dfx = 0.0;
    bool inner = false;
    // absorbing layers at the two ends of the 1D incident line (along z)
    int pm = 0, m1d = 0;
    int nz_line = 0, nz_line_ex = 0;
    fdtd::DeviceBuffer<fdtd::real_t> buf_Exinc, buf_Hyinc;
    fdtd::DeviceBuffer<fdtd::real_t> buf_Exlinc, buf_Exrinc, buf_Hylinc, buf_Hyrinc;
    fdtd::DeviceBuffer<fdtd::real_t> buf_caexinc, buf_cbexinc, buf_dahyinc, buf_dbhyinc;
    fdtd::DeviceBuffer<fdtd::real_t> buf_caexl, buf_cbexl, buf_caexr, buf_cbexr;
    fdtd::DeviceBuffer<fdtd::real_t> buf_dahyl, buf_dbhyl, buf_dahyr, buf_dbhyr;
    fdtd::real_t *Exinc = nullptr, *Hyinc = nullptr;
    fdtd::real_t *Exlinc = nullptr, *Exrinc = nullptr, *Hylinc = nullptr, *Hyrinc = nullptr;
    fdtd::real_t *caexinc = nullptr, *cbexinc = nullptr, *dahyinc = nullptr, *dbhyinc = nullptr;
    fdtd::real_t *caexl = nullptr, *cbexl = nullptr, *caexr = nullptr, *cbexr = nullptr;
    fdtd::real_t *dahyl = nullptr, *dbhyl = nullptr, *dahyr = nullptr, *dbhyr = nullptr;
    // time waveform, derived from the wavelength band (tau = 4/(wmax-wmin)); not set by the user
    double wmax = 0.0, wmin = 0.0, wcenter = 0.0, tau = 0.0, sn_amp2 = 0.0;
    // Pulse values and the step counter live on the device, so the kernel arguments are the same every step,
    // which CUDA-graph capture requires (the PBC scene does the same with pulse_table_dev / step_dev).
    void build_pulse_table(const Grid& grid);
    fdtd::DeviceBuffer<fdtd::real_t> buf_pulse_table;
    fdtd::real_t* pulse_table = nullptr;
    fdtd::DeviceBuffer<int> buf_step_dev;
    int* step_dev = nullptr;
};

// ===========================================================================
// Materials: the material table and the update coefficients.
//
// DA/DB belong here: DB = dt/mu0 is a material constant (the E coefficients ca/cb are in materials[] too).
// epso/muo are named constants, not state, and are not here; the geometry (radius, centre) belongs to
// MaterialGrid.
// ===========================================================================
struct Materials {
    int build(Grid& grid, fdtd::coeff_t epso, fdtd::coeff_t c);   // material table and centered-Q coefficients
    // H update coefficients of the whole domain (DA = 1, DB = dt/mu0)
    double DA = 0.0, DB = 0.0;
    // per-material coefficients, and the host tables uploaded to constant memory
    MaterialDef   materials[8];
    unsigned char h_mat_model[8] = {}, h_mat_is_drude[8] = {};
    double h_mat_ca[8] = {}, h_mat_cb[8] = {}, h_mat_cc[8] = {};
    // physical parameters
    double eps_bg = 0.0, eps_core = 0.0, wp = 0.0, epsr = 0.0, rd = 0.0;
    // PLRC recursion coefficients (only some are still used by the centered-Q scheme; kept for comparison)
    double chi0 = 0.0, xi0 = 0.0, dchi0 = 0.0, dxi0 = 0.0, Cret = 0.0;
    double y_plrc = 0.0, a_plrc = 0.0, one_minus_a = 0.0, wp_over_gamma_sq = 0.0;
    // host coefficients of the centered-Q ADE (one pole of each conjugate pair; the conjugate enters as 2 Re)
    int    cq_np = 0, cq_real_only = 0;
    double cq_denE = 1.0, cq_cbvac = 0.0;
    double cq_ar[FDTD_CQ_MAXP] = {}, cq_ai[FDTD_CQ_MAXP] = {};
    double cq_br[FDTD_CQ_MAXP] = {}, cq_bi[FDTD_CQ_MAXP] = {};
    // the poles themselves (a, c after the convention conversion), host only: the volume monitor's eps'' (item B8)
    double cq_pa_re[FDTD_CQ_MAXP] = {}, cq_pa_im[FDTD_CQ_MAXP] = {}, cq_pc_re[FDTD_CQ_MAXP] = {}, cq_pc_im[FDTD_CQ_MAXP] = {};
};

struct PassiveInterfaceComponent {
    int n = 0;
    fdtd::DeviceBuffer<unsigned int> buf_list;
    fdtd::DeviceBuffer<PassiveHarmonicCoeff> buf_coeff;
    fdtd::DeviceBuffer<fdtd::real_t> buf_old, buf_Qre, buf_Qim;
    unsigned int* list = nullptr;
    PassiveHarmonicCoeff* coeff = nullptr;
    fdtd::real_t *old = nullptr, *Qre = nullptr, *Qim = nullptr;

    void build(const std::vector<unsigned int>& ids,
               const std::vector<PassiveHarmonicCoeff>& values) {
        n = (int)ids.size();
        if (n == 0) return;
        buf_list = fdtd::make_managed<unsigned int>((size_t)n);
        buf_coeff = fdtd::make_managed<PassiveHarmonicCoeff>((size_t)n);
        list = buf_list.data(); coeff = buf_coeff.data();
        std::memcpy(list, ids.data(), (size_t)n * sizeof(unsigned int));
        std::memcpy(coeff, values.data(), (size_t)n * sizeof(PassiveHarmonicCoeff));
        buf_old = fdtd::make_device<fdtd::real_t>((size_t)n);
        buf_Qre = fdtd::make_device<fdtd::real_t>((size_t)3 * (size_t)n);
        buf_Qim = fdtd::make_device<fdtd::real_t>((size_t)3 * (size_t)n);
        old = buf_old.data(); Qre = buf_Qre.data(); Qim = buf_Qim.data();
    }
    void promote() {
        if (!n) return;
        buf_list.promote_to_device(); list = buf_list.data();
        buf_coeff.promote_to_device(); coeff = buf_coeff.data();
    }
};

struct MaterialGrid {
    void allocate(Grid& grid);   // the three material maps (one per E component)
    // fill(): material maps from the geometry's signed distance function; build_drude_lists(): Drude point lists
    void fill(Grid& grid, double ic, double kc, double jc, const Geometry& geom);
    void build_drude_lists(Grid& grid, Materials& mats, Fields& fld, bool last_x = true);   // MG1b: last_x = the slab owns the plane Nx+1
    bool build_passive_interface(const Grid& grid, const Materials& mats,
                                 double ic, double kc, double jc, double radius);
    void advise(Grid& grid, Materials& mats, Fields& fld, int dev);   // memory placement hints
    void promote();
    // View3s of the material maps, filled by build_views() (defined out of class further down).
    fdtd::View3<const unsigned char> v_matEx;
    fdtd::View3<const unsigned char> v_matEz;
    fdtd::View3<const unsigned char> v_matEy;
    void build_views(const Grid& grid);
    fdtd::DeviceBuffer<unsigned char> buf_matEx, buf_matEz, buf_matEy;
    fdtd::DeviceBuffer<unsigned int>  buf_drudeExList, buf_drudeEzList, buf_drudeEyList;
    unsigned char *matEx = nullptr, *matEz = nullptr, *matEy = nullptr;
    unsigned int  *drudeExList = nullptr, *drudeEzList = nullptr, *drudeEyList = nullptr;
    int nDrudeEx = 0, nDrudeEz = 0, nDrudeEy = 0;
    PassiveInterfaceComponent passiveEx, passiveEz, passiveEy;
    // subpixel smoothing (FDTD_SUBPIXEL=1): the correction list on the device (src/subpixel.hpp); sp_n = 0 when off
    fdtd::DeviceBuffer<int> buf_sp_rowp; fdtd::DeviceBuffer<int4> buf_sp_tgt, buf_sp_src; fdtd::DeviceBuffer<double> buf_sp_coef;
    const int* sp_rowp = nullptr; const int4* sp_tgt = nullptr; const int4* sp_src = nullptr; const double* sp_coef = nullptr;
    int sp_n = 0; double sp_dt_eps0 = 0.0;
};

// ===========================================================================
// DesignDev (--design): the device side of the design samples and the current sources (docs/inverse_design_m1.md).
// Lists hold the flat array index of each sample (as the Drude lists do), in the order of the design box (i slowest,
// j fastest), so entry t of a list and of its coefficient arrays is sample t of the eps map. Built once at setup,
// read-only afterwards (not simulation state: not in the registry).
// ===========================================================================
struct DesignDev {
    bool on = false;                  // design samples present (an eps map was given)
    int nEx = 0, nEz = 0, nEy = 0;
    fdtd::DeviceBuffer<unsigned int> buf_listEx, buf_listEz, buf_listEy;
    fdtd::DeviceBuffer<double> buf_caEx, buf_cbEx, buf_caEz, buf_cbEz, buf_caEy, buf_cbEy;
    // sources
    bool src_on = false;
    int nsrc = 0, K = 0, nsteps = 0;
    fdtd::DeviceBuffer<int> buf_src_comp;
    fdtd::DeviceBuffer<unsigned int> buf_src_id;
    fdtd::DeviceBuffer<double> buf_src_cb, buf_src_B, buf_src_phi;
    dim3 bList{256, 1, 1};
    dim3 gEx() const { return dim3((unsigned)((nEx + 255) / 256)); }
    dim3 gEz() const { return dim3((unsigned)((nEz + 255) / 256)); }
    dim3 gEy() const { return dim3((unsigned)((nEy + 255) / 256)); }
    dim3 gSrc() const { return dim3((unsigned)((nsrc + 255) / 256)); }
};

// ===========================================================================
// MG1b: one x slab of the open-space grid (plan in open_domain.hpp). It owns the global planes i0+1 .. i0+Nx and
// carries a copy of the Grid with Nx replaced by its extent (so Fields::allocate / build_views, MaterialGrid and
// the launch formulas run unchanged on the slab), its fields and material maps, and its launch configurations.
// With one domain the slab is the whole grid and points at the Simulation's own fld / rho objects, so the
// single-domain path allocates, indexes and launches exactly as before.
// ===========================================================================
struct Dom {
    int i0 = 0, Nx = 0;                 // owned global x planes i0+1 .. i0+Nx
    bool last = false;                  // owns the high x end (its Ez / Ey plane Nx+1 is the global Nx+1)
    Grid gd;                            // the global Grid with Nx = this slab's extent
    Fields* fld = nullptr;              // slab 0: Simulation::fld; the others: own_fld
    MaterialGrid* rho = nullptr;        // slab 0: Simulation::rho; the others: own_rho
    std::unique_ptr<Fields> own_fld;
    std::unique_ptr<MaterialGrid> own_rho;
    int kb = 0;                         // shift of the x-CPML thresholds and low-face coefficient pointers into the local i (= i0;
                                        // 0 under FDTD_OPEN_MG_BUG=local_i, which then applies the low-face CPML at the local i)
    // launch configurations (Engine::build_domain)
    dim3 gHx{}, gHz{}, gHy{}, gEx{}, gEz{}, gEy{};
    dim3 gExDrude{}, gEzDrude{}, gEyDrude{};
    dim3 gTfsfHz{}, gTfsfHx{};          // x-extent TF/SF face kernels over the LOCAL i = tf_ia .. tf_ib (none when tf_ia > tf_ib)
    int  tf_ia = 0, tf_ib = -1;         // (the global range tfsf+c_tfx .. sfr-1 cut to the slab, minus i0)
    size_t tf_off_k = 0, tf_off_j = 0;  // offsets of the global 2-D backup arrays (idx2 with sff / sfu) to this slab's i0
    int  ez_mask = 0;                   // TF/SF x faces owned (Ez at tfsf: bit 0, at sfr: bit 1)
    // MG3: the device hosting this slab: index q into MgCtx::dev (= d with several devices, 0 otherwise), MgDevScope id
    // (-1 with one device) and its compute stream (Engine::stream with one device).
    int q = 0, scope = -1;
    cudaStream_t stream = nullptr;
};





// ===========================================================================
// Subpixel smoothing of a dielectric sphere (FDTD_SUBPIXEL=1, step SP1; src/subpixel.hpp): after the three E updates,
// one thread per target sample adds (dt / eps0) sum_q coef[q] curl(H)_{src[q]} to its E. H is not changed during the E
// half step, so every curl here is exactly the one the solver's update used (same stencils, same den arrays). The
// targets lie inside the TF region, away from the TF/SF faces and the CPML (the scene checks it). Slots: 0 Ex, 1 Ez,
// 2 Ey; int4 = (slot, i, k, j).
// ===========================================================================
__global__ static void k_subpixel_correct(fdtd::real_t* __restrict__ Ex, fdtd::Shape3 s_Ex,
    fdtd::real_t* __restrict__ Ez, fdtd::Shape3 s_Ez, fdtd::real_t* __restrict__ Ey, fdtd::Shape3 s_Ey,
    const fdtd::real_t* __restrict__ Hx, fdtd::Shape3 s_Hx, const fdtd::real_t* __restrict__ Hz, fdtd::Shape3 s_Hz,
    const fdtd::real_t* __restrict__ Hy, fdtd::Shape3 s_Hy,
    const fdtd::real_t* __restrict__ den_ex, const fdtd::real_t* __restrict__ den_ez, const fdtd::real_t* __restrict__ den_ey,
    const int* __restrict__ rowp, const int4* __restrict__ tgt, const int4* __restrict__ src, const double* __restrict__ coef,
    int ntgt, double dt_eps0)
{
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= ntgt) return;
    double v = 0.0;
    for (int q = rowp[t]; q < rowp[t + 1]; ++q) {
        const int4 s = src[q];
        const int i = s.y, k = s.z, j = s.w;
        double c;
        if (s.x == 0)      c = ((double)Hy[s_Hy.index(i,k-1,j)] - (double)Hy[s_Hy.index(i,k,j)]) * den_ez[k] +
                               ((double)Hz[s_Hz.index(i,k,j)] - (double)Hz[s_Hz.index(i,k,j-1)]) * den_ey[j];
        else if (s.x == 1) c = ((double)Hy[s_Hy.index(i,k,j)] - (double)Hy[s_Hy.index(i-1,k,j)]) * den_ex[i] +
                               ((double)Hx[s_Hx.index(i,k,j-1)] - (double)Hx[s_Hx.index(i,k,j)]) * den_ey[j];
        else               c = ((double)Hz[s_Hz.index(i-1,k,j)] - (double)Hz[s_Hz.index(i,k,j)]) * den_ex[i] +
                               ((double)Hx[s_Hx.index(i,k,j)] - (double)Hx[s_Hx.index(i,k-1,j)]) * den_ez[k];
        v += coef[q] * c;
    }
    const int4 g = tgt[t];
    if (g.x == 0)      Ex[s_Ex.index(g.y, g.z, g.w)] += (fdtd::real_t)(dt_eps0 * v);
    else if (g.x == 1) Ez[s_Ez.index(g.y, g.z, g.w)] += (fdtd::real_t)(dt_eps0 * v);
    else               Ey[s_Ey.index(g.y, g.z, g.w)] += (fdtd::real_t)(dt_eps0 * v);
}

// ===========================================================================
// Engine::step(): one time step n.
//   1D incident line H -> 3D H (+ TF/SF corrections) -> 1D incident line E -> 3D E (+ Drude, TF/SF corrections)
//   -> DFT accumulation.
// Local references with the collaborators' names (grid, rho, bnd, ...) keep the body readable.
// The <true>/<false> template variants select the symmetry-plane kernels (PMC plane at low y, TF region shifted
// by a symmetry plane). In DPW mode the normal-incidence TF/SF kernels are skipped and dpw::Source applies the
// general TF/SF corrections instead.
// ===========================================================================
inline StepResult Engine::step(const fdtd::StepContext& in) {
    const Grid&         grid     = *p_grid;
    const Boundary&     bnd      = *p_bnd;
    const Source&       src      = *p_src;
    const Materials&    mats     = *p_mats;
    fdtd::IDftBackend&  monitors = *p_monitors;
    StepTiming&         tim      = *p_tim;
    std::vector<Dom>&   dom      = *p_dom;
    MgCtx&              mg       = *p_mg;
    const int n = in.step;
    double pulse = 0.0;
    const int ndom = (int)dom.size();
    // MG3: two slabs live on different devices (then events order their streams); never with one device
    auto cross = [&](int d, int e) -> bool { return dom[d].q != dom[e].q; };
    const bool cap = mg.capturing;

    // -----------------------------------------------------------------------------------------------------------
    // MG3: the H half step of slab D restricted to its local x planes ia .. ib (1 <= ia <= ib <= Nx_d), in the MG1b
    // launch order: Hx, [TF/SF backups of Hz / Hy], Hz, Hz correction, Hy, Hy correction, PMC mirror. The MG1b
    // kernels decode i from blockIdx.z with a fixed start of 1 (Hx: i_start), so the range is selected host-side by
    // moving every x-indexed pointer / view by s = ia - 1 planes (shift_x, exactly as MG1b moves them by i0 for the
    // monitors), shifting every x threshold by s (nxPML_1 - s, Nxs - s; the high-face mirror index ii = Nxs - i + 1
    // is then unchanged, so the psi_*x_2 arrays, indexed by ii, are NOT moved) and passing n = ib - ia + 1 as the
    // guard. Per thread the arithmetic and every memory address are those of the whole-slab launch (which is the
    // call with ia = 1, ib = Nx_d: s = 0, n = Nx_d, the MG1b launch argument for argument); the kernels are per-cell
    // with no reductions, so the set of launches that covers each plane once gives every cell bit for bit.
    // The x-extent TF/SF face kernels take the intersection of their range with ia .. ib; the mirror takes the
    // shifted views and n. All pointers of the 1-D coefficient arrays and of the incident line are the ones of the
    // slab's device (V.*; device 0: the Boundary / Source arrays themselves).
    // -----------------------------------------------------------------------------------------------------------
    auto h_update = [&](Dom& D, int ia, int ib, bool with_backup) {
        if (ib < ia) return;
        Fields& fld = *D.fld;
        const MgDev& V = mg.dev[D.q];
        cudaStream_t st = D.stream;
        const int Nxd = D.gd.Nx; (void)Nxd;
        const int s = ia - 1, cnt = ib - ia + 1;
        // Pre-shifted into the slab's local i (all equal to the single-domain values when i0 = 0): den_hx starts at
        // the slab's first plane; the x-CPML thresholds and the low-face coefficient arrays are shifted by kb (= i0, or 0
        // under FDTD_OPEN_MG_BUG=local_i, which then applies the low-face CPML with real coefficients at the local i).
        const fdtd::real_t* den_hx_l = V.den_hx + D.i0;
        const fdtd::real_t* bh_x_1_l = V.bh_x_1 + D.kb; const fdtd::real_t* ch_x_1_l = V.ch_x_1 + D.kb;
        const int nxPML_1_l = bnd.nxPML_1 - D.kb, Nxs = grid.Nx - D.kb;
        auto sv = [&](fdtd::View3<fdtd::real_t> v) { return shift_x(v, (long)s); };
        auto gz = [&](int c) { return (unsigned)((c + (int)b3.z - 1) / (int)b3.z); };
        // FDTD_OPEN_FUSED: a whole-slab launch (ia = 1, ib = Nx_d, s = 0) runs k_update_H_fused after the TF/SF backups
        // instead of the three component kernels (open_fused.cuh)
        const bool fz = g_open_fused && ia == 1 && ib == D.gd.Nx;
        if (!fz) {   // Hx over max(ia, first plane) .. ib; the first Hx plane is the global i = 2 (local 2 in slab 0, 1 elsewhere)
            const int a = std::max(ia, D.i0 > 0 ? 1 : 2);
            if (a <= ib) {
                const dim3 g((grid.Ny + b3.x - 1)/b3.x, (grid.Nz + b3.y - 1)/b3.y, gz(ib - a + 1));
                k_update_Hx_full<<<g, b3, 0, st>>>(FDTD_ARG(fld.v_Hx), FDTD_ARG(fld.v_Ez), FDTD_ARG(fld.v_Ey),
                    FDTD_ARG(fld.v_psi_Hxz_1), FDTD_ARG(fld.v_psi_Hxz_2), FDTD_ARG(fld.v_psi_Hxy_1), FDTD_ARG(fld.v_psi_Hxy_2),
                    V.bh_z_1, V.ch_z_1, V.bh_z_2, V.ch_z_2,
                    V.bh_y_1, V.ch_y_1, V.bh_y_2, V.ch_y_2,
                    V.den_hz, V.den_hy, grid.dz, grid.dy, mats.DA, mats.DB,
                    ib, grid.Nz, grid.Ny, bnd.nzPML_1, bnd.nzPML_2, bnd.nyPML_1, bnd.nyPML_2, a);
                CUDA_CHECK(cudaGetLastError());
            }
        }
        // the x-extent TF/SF face kernels over this launch's part of the slab's local range tf_ia .. tf_ib
        const int ta = std::max(D.tf_ia, ia), tb = std::min(D.tf_ib, ib), ntf = std::max(0, tb - ta + 1);
        const bool tf = !p_dpw && (ta <= tb);
        const dim3 gHzT((ntf + bTfsf.x - 1)/bTfsf.x, (src.sff - src.tfsf + 1 + bTfsf.y - 1)/bTfsf.y);
        const dim3 gHxT((ntf + bTfsf.x - 1)/bTfsf.x, (src.sfu - src.tfsf + 1 - g_tfy_delta + bTfsf.y - 1)/bTfsf.y);
        if (with_backup && !p_dpw && D.tf_ia <= D.tf_ib) {   // the backups cover the slab's whole range (before any H update of it)
        {   // <true> includes the low-y TF/SF face (Hz at j = tfsf-1); it is absent when the y PMC plane
            // (FDTD_SYM_Y) moves the TF region to the plane. The template parameter is LO_Y.
            if (g_tfy_delta == 0) k_backup_Hz_tfsf_faces<true><<<D.gTfsfHz, bTfsf, 0, st>>>(FDTD_ARG(fld.v_Hz), fld.Hzdd + D.tf_off_k, fld.Hzuu + D.tf_off_k, src.tfsf, src.sff, src.sfr, src.sfu, grid.Nz, grid.Ny, D.tf_ia, D.tf_ib);
            else k_backup_Hz_tfsf_faces<false><<<D.gTfsfHz, bTfsf, 0, st>>>(FDTD_ARG(fld.v_Hz), fld.Hzdd + D.tf_off_k, fld.Hzuu + D.tf_off_k, src.tfsf, src.sff, src.sfr, src.sfu, grid.Nz, grid.Ny, D.tf_ia, D.tf_ib);
        }
        k_backup_Hy_tfsf_faces<<<D.gTfsfHx, bTfsf, 0, st>>>(FDTD_ARG(fld.v_Hy), fld.Hybb + D.tf_off_j, fld.Hyff + D.tf_off_j, src.tfsf, src.sff, src.sfr, src.sfu, grid.Nz, grid.Ny, D.tf_ia, D.tf_ib);
        }
        CUDA_CHECK(cudaGetLastError());

        if (fz) {
            OsHFArgs A{};
            A.Hx = fld.v_Hx.p; A.sHx = fld.v_Hx.shape(); A.Hz = fld.v_Hz.p; A.sHz = fld.v_Hz.shape(); A.Hy = fld.v_Hy.p; A.sHy = fld.v_Hy.shape();
            A.Ex = fld.v_Ex.p; A.sEx = fld.v_Ex.shape(); A.Ey = fld.v_Ey.p; A.sEy = fld.v_Ey.shape(); A.Ez = fld.v_Ez.p; A.sEz = fld.v_Ez.shape();
            A.pHxz1 = fld.v_psi_Hxz_1.p; A.spHxz1 = fld.v_psi_Hxz_1.shape(); A.pHxz2 = fld.v_psi_Hxz_2.p; A.spHxz2 = fld.v_psi_Hxz_2.shape();
            A.pHxy1 = fld.v_psi_Hxy_1.p; A.spHxy1 = fld.v_psi_Hxy_1.shape(); A.pHxy2 = fld.v_psi_Hxy_2.p; A.spHxy2 = fld.v_psi_Hxy_2.shape();
            A.pHzx1 = fld.v_psi_Hzx_1.p; A.spHzx1 = fld.v_psi_Hzx_1.shape(); A.pHzx2 = fld.v_psi_Hzx_2.p; A.spHzx2 = fld.v_psi_Hzx_2.shape();
            A.pHzy1 = fld.v_psi_Hzy_1.p; A.spHzy1 = fld.v_psi_Hzy_1.shape(); A.pHzy2 = fld.v_psi_Hzy_2.p; A.spHzy2 = fld.v_psi_Hzy_2.shape();
            A.pHyx1 = fld.v_psi_Hyx_1.p; A.spHyx1 = fld.v_psi_Hyx_1.shape(); A.pHyx2 = fld.v_psi_Hyx_2.p; A.spHyx2 = fld.v_psi_Hyx_2.shape();
            A.pHyz1 = fld.v_psi_Hyz_1.p; A.spHyz1 = fld.v_psi_Hyz_1.shape(); A.pHyz2 = fld.v_psi_Hyz_2.p; A.spHyz2 = fld.v_psi_Hyz_2.shape();
            A.bh_x_1 = bh_x_1_l; A.ch_x_1 = ch_x_1_l; A.bh_x_2 = V.bh_x_2; A.ch_x_2 = V.ch_x_2;
            A.bh_y_1 = V.bh_y_1; A.ch_y_1 = V.ch_y_1; A.bh_y_2 = V.bh_y_2; A.ch_y_2 = V.ch_y_2;
            A.bh_z_1 = V.bh_z_1; A.ch_z_1 = V.ch_z_1; A.bh_z_2 = V.bh_z_2; A.ch_z_2 = V.ch_z_2;
            A.den_hx = den_hx_l; A.den_hy = V.den_hy; A.den_hz = V.den_hz;
            A.dx = grid.dx; A.dy = grid.dy; A.dz = grid.dz; A.DA = mats.DA; A.DB = mats.DB;
            A.Nx = cnt; A.Nz = grid.Nz; A.Ny = grid.Ny;
            A.nxPML_1 = nxPML_1_l; A.nxPML_2 = bnd.nxPML_2; A.nyPML_1 = bnd.nyPML_1; A.nyPML_2 = bnd.nyPML_2; A.nzPML_1 = bnd.nzPML_1; A.nzPML_2 = bnd.nzPML_2;
            A.Nxs = Nxs; A.hx_i_start = D.i0 > 0 ? 1 : 2;
            const dim3 g((grid.Ny + b3.x - 1)/b3.x, (grid.Nz + b3.y - 1)/b3.y, gz(cnt));
            if (g_open_fused == 3) {   // the PBC thread order over the same cells (cnt x Nz x Ny)
                const OsRemap R{g_open_jb, (unsigned)cnt, (unsigned)grid.Ny, (unsigned)grid.Nz};
                const size_t tot = (size_t)R.J * R.jb * R.I * ((R.K + R.jb - 1) / R.jb);
                const unsigned nb = (unsigned)((tot + 255) / 256);
                if (tot > 0xFFFFFF00ull) { if (g_ypmc) k_update_H_fused<true, true><<<g, b3, 0, st>>>(A); else k_update_H_fused<false, true><<<g, b3, 0, st>>>(A); }   // 32-bit thread ids: the FUSED=2 launch
                else if (g_ypmc) k_update_H_fused_rm<true><<<nb, 256, 0, st>>>(A, R); else k_update_H_fused_rm<false><<<nb, 256, 0, st>>>(A, R);
            }
            else if (g_open_fused == 2) { if (g_ypmc) k_update_H_fused<true, true><<<g, b3, 0, st>>>(A); else k_update_H_fused<false, true><<<g, b3, 0, st>>>(A); }
            else { if (g_ypmc) k_update_H_fused<true, false><<<g, b3, 0, st>>>(A); else k_update_H_fused<false, false><<<g, b3, 0, st>>>(A); }
            CUDA_CHECK(cudaGetLastError());
        }
        if (!fz) {   const dim3 g((grid.Ny + b3.x - 1)/b3.x, ((grid.Nz - 1) + b3.y - 1)/b3.y, gz(cnt));
            k_update_Hz_full<<<g, b3, 0, st>>>(FDTD_ARG(sv(fld.v_Hz)), FDTD_ARG(sv(fld.v_Ex)), FDTD_ARG(sv(fld.v_Ey)),
            FDTD_ARG(sv(fld.v_psi_Hzx_1)), FDTD_ARG(fld.v_psi_Hzx_2), FDTD_ARG(sv(fld.v_psi_Hzy_1)), FDTD_ARG(sv(fld.v_psi_Hzy_2)),
            bh_x_1_l + s, ch_x_1_l + s, V.bh_x_2, V.ch_x_2,
            V.bh_y_1, V.ch_y_1, V.bh_y_2, V.ch_y_2,
            den_hx_l + s, V.den_hy, grid.dx, grid.dy, mats.DA, mats.DB,
            cnt, grid.Nz, grid.Ny, nxPML_1_l - s, bnd.nxPML_2, bnd.nyPML_1, bnd.nyPML_2, Nxs - s);
        }
        CUDA_CHECK(cudaGetLastError());

        if (tf) {   // <true>: with the low-y face (see the backup above)
            if (g_tfy_delta == 0) k_correct_Hz_tfsf_faces<true><<<gHzT, bTfsf, 0, st>>>(
            FDTD_ARG(fld.v_Hz), FDTD_ARG(fld.v_Ey), FDTD_ARG(fld.v_Ex), den_hx_l, V.den_hy, V.Exinc, fld.Hzdd + D.tf_off_k, fld.Hzuu + D.tf_off_k,
            mats.DA, mats.DB, src.dfz, src.tfsf, src.sff, src.sfr, src.sfu, grid.Nz, grid.Ny, ta, tb);
            else k_correct_Hz_tfsf_faces<false><<<gHzT, bTfsf, 0, st>>>(
            FDTD_ARG(fld.v_Hz), FDTD_ARG(fld.v_Ey), FDTD_ARG(fld.v_Ex), den_hx_l, V.den_hy, V.Exinc, fld.Hzdd + D.tf_off_k, fld.Hzuu + D.tf_off_k,
            mats.DA, mats.DB, src.dfz, src.tfsf, src.sff, src.sfr, src.sfu, grid.Nz, grid.Ny, ta, tb);
        }
        CUDA_CHECK(cudaGetLastError());

        if (!fz) {   // <true>: PMC plane at low y (g_ypmc); the normal H (Hy) is even there, so j = 1 is updated too
            const dim3 g(((grid.Ny - 1 + g_ypmc) + b3.x - 1)/b3.x, (grid.Nz + b3.y - 1)/b3.y, gz(cnt));
            if (g_ypmc) k_update_Hy_full<true><<<g, b3, 0, st>>>(FDTD_ARG(sv(fld.v_Hy)), FDTD_ARG(sv(fld.v_Ex)), FDTD_ARG(sv(fld.v_Ez)),
            FDTD_ARG(sv(fld.v_psi_Hyx_1)), FDTD_ARG(fld.v_psi_Hyx_2), FDTD_ARG(sv(fld.v_psi_Hyz_1)), FDTD_ARG(sv(fld.v_psi_Hyz_2)),
            bh_x_1_l + s, ch_x_1_l + s, V.bh_x_2, V.ch_x_2,
            V.bh_z_1, V.ch_z_1, V.bh_z_2, V.ch_z_2,
            den_hx_l + s, V.den_hz, grid.dx, grid.dz, mats.DA, mats.DB,
            cnt, grid.Nz, grid.Ny, nxPML_1_l - s, bnd.nxPML_2, bnd.nzPML_1, bnd.nzPML_2, Nxs - s);
            else k_update_Hy_full<false><<<g, b3, 0, st>>>(FDTD_ARG(sv(fld.v_Hy)), FDTD_ARG(sv(fld.v_Ex)), FDTD_ARG(sv(fld.v_Ez)),
            FDTD_ARG(sv(fld.v_psi_Hyx_1)), FDTD_ARG(fld.v_psi_Hyx_2), FDTD_ARG(sv(fld.v_psi_Hyz_1)), FDTD_ARG(sv(fld.v_psi_Hyz_2)),
            bh_x_1_l + s, ch_x_1_l + s, V.bh_x_2, V.ch_x_2,
            V.bh_z_1, V.ch_z_1, V.bh_z_2, V.ch_z_2,
            den_hx_l + s, V.den_hz, grid.dx, grid.dz, mats.DA, mats.DB,
            cnt, grid.Nz, grid.Ny, nxPML_1_l - s, bnd.nxPML_2, bnd.nzPML_1, bnd.nzPML_2, Nxs - s);
        }
        CUDA_CHECK(cudaGetLastError());
        if (tf) k_correct_Hy_tfsf_faces<<<gHxT, bTfsf, 0, st>>>(
            FDTD_ARG(fld.v_Hy), FDTD_ARG(fld.v_Ez), FDTD_ARG(fld.v_Ex), den_hx_l, V.den_hz, V.Exinc, fld.Hybb + D.tf_off_j, fld.Hyff + D.tf_off_j,
            mats.DA, mats.DB, src.dfz, src.tfsf, src.sff, src.sfr, src.sfu, grid.Nz, grid.Ny, ta, tb);
        CUDA_CHECK(cudaGetLastError());
        if (p_dpw) {   // DPW: general TF/SF correction with E_inc^n, then advance the 1D lattice H to n+1/2 (single slab only)
            p_dpw->step_H(FDTD_ARG(fld.v_Hx), FDTD_ARG(fld.v_Hz), FDTD_ARG(fld.v_Hy));
            CUDA_CHECK(cudaGetLastError());
        }
        if (g_ypmc) {   // image of Hx, Hz across the y PMC plane into j = 0 (after every H modification of this step)
            k_xpmc_mirror_H<<<dim3((grid.Nz + 15)/16, (cnt + 15)/16), dim3(16,16), 0, st>>>(FDTD_ARG(sv(fld.v_Hx)), FDTD_ARG(sv(fld.v_Hz)), cnt, grid.Nz);
            CUDA_CHECK(cudaGetLastError());
        }
    };

    // -----------------------------------------------------------------------------------------------------------
    // MG3: the E half step of slab D. mode 0 = the whole slab in the MG1b order; mode 1 = the boundary part (the
    // planes the neighbour below needs: Ez / Ey at local plane 1, plus the whole Drude lists, which are not cut by
    // plane; the TF/SF backups and, unfused, the Ez / Ey save / Q updates); mode 2 = the rest (Ex, Ez / Ey planes
    // 2 .. iE, the TF/SF corrections). No E kernel reads another E component or another E cell (the E updates read
    // H only; the corrections read H, the incident line and the backups; the Drude kernels write Drude cells, which
    // the non-dispersive kernels skip), so modes 1 + 2 write every cell with the same operations on the same inputs
    // as mode 0.
    // -----------------------------------------------------------------------------------------------------------
    auto e_update = [&](Dom& D, int mode) {
        Fields& fld = *D.fld;
        const MaterialGrid& rho = *D.rho;
        const MgDev& V = mg.dev[D.q];
        cudaStream_t st = D.stream;
        const int Nxd = D.gd.Nx;
        // Pre-shifted into the slab's local i (see the H half step): den_ex, the low-face CPML coefficients and the
        // thresholds; Nxb + 1 is the global plane Nx+1 and one_l the global plane 1 (the PEC ends of Ez / Ey), iE the
        // last plane of this slab's Ez / Ey update (Nx_d + 1 only in the last slab).
        const fdtd::real_t* den_ex_l = V.den_ex + D.i0;
        const fdtd::real_t* be_x_1_l = V.be_x_1 + D.kb; const fdtd::real_t* ce_x_1_l = V.ce_x_1 + D.kb;
        const int nxPML_1_l = bnd.nxPML_1 - D.kb, Nxs = grid.Nx - D.kb, Nxb = grid.Nx - D.i0, one_l = 1 - D.i0;
        const int iE = Nxd + (D.last ? 1 : 0);
        const bool doX = (mode != 1), doZY = true;
        // x range of the Ez / Ey plane kernels in this mode and its shift (see h_update)
        const int ia = (mode == 2) ? 2 : 1, ib = (mode == 1) ? 1 : iE;
        const int s = ia - 1, cnt = ib - ia + 1;
        auto sv = [&](fdtd::View3<fdtd::real_t> v) { return shift_x(v, (long)s); };
        auto svm = [&](fdtd::View3<const unsigned char> v) { return shift_x(v, (long)s); };
        auto gz = [&](int c) { return (unsigned)((c + (int)b3.z - 1) / (int)b3.z); };
        const bool drude_lists = (mode != 2);   // the list kernels run once: whole slab (mode 0) or boundary part (mode 1)
        if (!g_drude_fused) {   // save E^n at the Drude points; the fused kernels do not need it
        if (doX && rho.nDrudeEx > 0) k_save_Ex_old_active<<<D.gExDrude, bDrude, 0, st>>>(fld.Ex, fld.Ex_prev, rho.drudeExList, rho.nDrudeEx);
        if (drude_lists && rho.nDrudeEz > 0) k_save_Ez_old_active<<<D.gEzDrude, bDrude, 0, st>>>(fld.Ez, fld.Ez_prev, rho.drudeEzList, rho.nDrudeEz);
        if (drude_lists && rho.nDrudeEy > 0) k_save_Ey_old_active<<<D.gEyDrude, bDrude, 0, st>>>(fld.Ey, fld.Ey_prev, rho.drudeEyList, rho.nDrudeEy);
        }
        if (g_passive_harmonic && mode == 0) {
            const auto& px = rho.passiveEx; const auto& pz = rho.passiveEz; const auto& py = rho.passiveEy;
            if (px.n) k_save_Ex_old_active<<<(px.n + bDrude.x - 1)/bDrude.x, bDrude, 0, st>>>(fld.Ex, px.old, px.list, px.n);
            if (pz.n) k_save_Ez_old_active<<<(pz.n + bDrude.x - 1)/bDrude.x, bDrude, 0, st>>>(fld.Ez, pz.old, pz.list, pz.n);
            if (py.n) k_save_Ey_old_active<<<(py.n + bDrude.x - 1)/bDrude.x, bDrude, 0, st>>>(fld.Ey, py.old, py.list, py.n);
        }
        CUDA_CHECK(cudaGetLastError());

        if (!p_dpw && mode != 2) {   // the backups: before any E update of the slab (modes 0 and 1)
        if (D.tf_ia <= D.tf_ib) k_backup_Ex_tfsf_faces<<<D.gTfsfHx, bTfsf, 0, st>>>(FDTD_ARG(fld.v_Ex), fld.Exbb + D.tf_off_j, fld.Exff + D.tf_off_j, src.tfsf, src.sff, src.sfr, src.sfu, grid.Nz, grid.Ny, D.tf_ia, D.tf_ib);
        // <true> includes the low-x TF/SF face (Ez at i = tfsf); it is absent when the x PEC plane (FDTD_SYM_X)
        // moves the TF region to the plane. The template parameter is LO_X.
        // MG1b: <LO_X, HI_X> = the faces this slab owns (the low one also needs g_tfx_delta == 0); one slab: <g_tfx_delta == 0, true>
        if (D.ez_mask) {
        const bool lo_x = (g_tfx_delta == 0) && (D.ez_mask & 1), hi_x = (D.ez_mask & 2) != 0;
        if (lo_x && hi_x)  k_backup_Ez_tfsf_faces<true, true><<<gTfsfEz, bTfsf, 0, st>>>(FDTD_ARG(fld.v_Ez), fld.Ezll, fld.Ezrr, src.tfsf, src.sff, src.sfr, src.sfu, grid.Nz, grid.Ny, src.tfsf - D.i0, src.sfr - D.i0);
        else if (hi_x)     k_backup_Ez_tfsf_faces<false, true><<<gTfsfEz, bTfsf, 0, st>>>(FDTD_ARG(fld.v_Ez), fld.Ezll, fld.Ezrr, src.tfsf, src.sff, src.sfr, src.sfu, grid.Nz, grid.Ny, src.tfsf - D.i0, src.sfr - D.i0);
        else if (lo_x)     k_backup_Ez_tfsf_faces<true, false><<<gTfsfEz, bTfsf, 0, st>>>(FDTD_ARG(fld.v_Ez), fld.Ezll, fld.Ezrr, src.tfsf, src.sff, src.sfr, src.sfu, grid.Nz, grid.Ny, src.tfsf - D.i0, src.sfr - D.i0);
        }
        }
        CUDA_CHECK(cudaGetLastError());

        // FDTD_OPEN_FUSED: mode 0 (the whole slab) runs k_update_E_fused here instead of the three non-dispersive kernels;
        // the Drude list kernels and the TF/SF corrections follow in their per-component order (open_fused.cuh)
        const bool fz = g_open_fused && mode == 0 && cnt > 0;
        if (fz) {
            OsEFArgs A{};
            A.Ex = fld.v_Ex.p; A.sEx = fld.v_Ex.shape(); A.Ez = fld.v_Ez.p; A.sEz = fld.v_Ez.shape(); A.Ey = fld.v_Ey.p; A.sEy = fld.v_Ey.shape();
            A.Hx = fld.v_Hx.p; A.sHx = fld.v_Hx.shape(); A.Hy = fld.v_Hy.p; A.sHy = fld.v_Hy.shape(); A.Hz = fld.v_Hz.p; A.sHz = fld.v_Hz.shape();
            A.pExz1 = fld.v_psi_Exz_1.p; A.spExz1 = fld.v_psi_Exz_1.shape(); A.pExz2 = fld.v_psi_Exz_2.p; A.spExz2 = fld.v_psi_Exz_2.shape();
            A.pExy1 = fld.v_psi_Exy_1.p; A.spExy1 = fld.v_psi_Exy_1.shape(); A.pExy2 = fld.v_psi_Exy_2.p; A.spExy2 = fld.v_psi_Exy_2.shape();
            A.pEzx1 = fld.v_psi_Ezx_1.p; A.spEzx1 = fld.v_psi_Ezx_1.shape(); A.pEzx2 = fld.v_psi_Ezx_2.p; A.spEzx2 = fld.v_psi_Ezx_2.shape();
            A.pEzy1 = fld.v_psi_Ezy_1.p; A.spEzy1 = fld.v_psi_Ezy_1.shape(); A.pEzy2 = fld.v_psi_Ezy_2.p; A.spEzy2 = fld.v_psi_Ezy_2.shape();
            A.pEyx1 = fld.v_psi_Eyx_1.p; A.spEyx1 = fld.v_psi_Eyx_1.shape(); A.pEyx2 = fld.v_psi_Eyx_2.p; A.spEyx2 = fld.v_psi_Eyx_2.shape();
            A.pEyz1 = fld.v_psi_Eyz_1.p; A.spEyz1 = fld.v_psi_Eyz_1.shape(); A.pEyz2 = fld.v_psi_Eyz_2.p; A.spEyz2 = fld.v_psi_Eyz_2.shape();
            A.mEx = rho.v_matEx.p; A.smEx = rho.v_matEx.shape(); A.mEz = rho.v_matEz.p; A.smEz = rho.v_matEz.shape(); A.mEy = rho.v_matEy.p; A.smEy = rho.v_matEy.shape();
            A.be_x_1 = be_x_1_l; A.ce_x_1 = ce_x_1_l; A.be_x_2 = V.be_x_2; A.ce_x_2 = V.ce_x_2;
            A.be_y_1 = V.be_y_1; A.ce_y_1 = V.ce_y_1; A.be_y_2 = V.be_y_2; A.ce_y_2 = V.ce_y_2;
            A.be_z_1 = V.be_z_1; A.ce_z_1 = V.ce_z_1; A.be_z_2 = V.be_z_2; A.ce_z_2 = V.ce_z_2;
            A.den_ex = den_ex_l; A.den_ey = V.den_ey; A.den_ez = V.den_ez;
            A.dx = grid.dx; A.dy = grid.dy; A.dz = grid.dz;
            A.Nxd = Nxd; A.Nxb = Nxb; A.iE = cnt; A.one_l = one_l; A.Nxs = Nxs; A.Nz = grid.Nz; A.Ny = grid.Ny;
            A.nxPML_1 = nxPML_1_l; A.nxPML_2 = bnd.nxPML_2; A.nyPML_1 = bnd.nyPML_1; A.nyPML_2 = bnd.nyPML_2; A.nzPML_1 = bnd.nzPML_1; A.nzPML_2 = bnd.nzPML_2;
            const dim3 g(((grid.Ny + 1) + b3.x - 1)/b3.x, ((grid.Nz + 1) + b3.y - 1)/b3.y, gz(std::max(Nxd, cnt)));
            if (g_open_fused == 3) {   // the PBC thread order over the 3-D launch's cells (max(Nxd, cnt) x (Nz + 1) x (Ny + 1))
                const OsRemap R{g_open_jb, (unsigned)std::max(Nxd, cnt), (unsigned)(grid.Ny + 1), (unsigned)(grid.Nz + 1)};
                const size_t tot = (size_t)R.J * R.jb * R.I * ((R.K + R.jb - 1) / R.jb);
                const unsigned nb = (unsigned)((tot + 255) / 256);
                if (tot > 0xFFFFFF00ull) { if (g_ypmc) k_update_E_fused<true, true><<<g, b3, 0, st>>>(A); else k_update_E_fused<false, true><<<g, b3, 0, st>>>(A); }   // 32-bit thread ids: the FUSED=2 launch
                else if (g_ypmc) k_update_E_fused_rm<true><<<nb, 256, 0, st>>>(A, R); else k_update_E_fused_rm<false><<<nb, 256, 0, st>>>(A, R);
            }
            else if (g_open_fused == 2) { if (g_ypmc) k_update_E_fused<true, true><<<g, b3, 0, st>>>(A); else k_update_E_fused<false, true><<<g, b3, 0, st>>>(A); }
            else { if (g_ypmc) k_update_E_fused<true, false><<<g, b3, 0, st>>>(A); else k_update_E_fused<false, false><<<g, b3, 0, st>>>(A); }
            CUDA_CHECK(cudaGetLastError());
        }
        if (doX) {
        if (!fz) {   // <true>: PMC plane at low y (g_ypmc)
            if (g_ypmc) k_update_Ex_nondispersive<true><<<D.gEx, b3, 0, st>>>(FDTD_ARG(fld.v_Ex), FDTD_ARG(fld.v_Hz), FDTD_ARG(fld.v_Hy),
            FDTD_ARG(fld.v_psi_Exz_1), FDTD_ARG(fld.v_psi_Exz_2), FDTD_ARG(fld.v_psi_Exy_1), FDTD_ARG(fld.v_psi_Exy_2),
            FDTD_ARG(rho.v_matEx),
            V.be_z_1, V.ce_z_1, V.be_z_2, V.ce_z_2,
            V.be_y_1, V.ce_y_1, V.be_y_2, V.ce_y_2,
            V.den_ez, V.den_ey, grid.dz, grid.dy,
            Nxd, grid.Nz, grid.Ny, bnd.nzPML_1, bnd.nzPML_2, bnd.nyPML_1, bnd.nyPML_2);
            else k_update_Ex_nondispersive<false><<<D.gEx, b3, 0, st>>>(FDTD_ARG(fld.v_Ex), FDTD_ARG(fld.v_Hz), FDTD_ARG(fld.v_Hy),
            FDTD_ARG(fld.v_psi_Exz_1), FDTD_ARG(fld.v_psi_Exz_2), FDTD_ARG(fld.v_psi_Exy_1), FDTD_ARG(fld.v_psi_Exy_2),
            FDTD_ARG(rho.v_matEx),
            V.be_z_1, V.ce_z_1, V.be_z_2, V.ce_z_2,
            V.be_y_1, V.ce_y_1, V.be_y_2, V.ce_y_2,
            V.den_ez, V.den_ey, grid.dz, grid.dy,
            Nxd, grid.Nz, grid.Ny, bnd.nzPML_1, bnd.nzPML_2, bnd.nyPML_1, bnd.nyPML_2);
        }
        CUDA_CHECK(cudaGetLastError());
        if (rho.nDrudeEx > 0) {   // PMC <true>/<false>, each fused or unfused
            if (g_ypmc) { if (g_drude_fused) k_update_Ex_drude_fused<true><<<D.gExDrude, bDrude, 0, st>>>(fld.Ex, fld.Qx_re, fld.Qx_im, FDTD_ARG(fld.v_Hz), FDTD_ARG(fld.v_Hy),
            FDTD_ARG(fld.v_psi_Exz_1), FDTD_ARG(fld.v_psi_Exz_2), FDTD_ARG(fld.v_psi_Exy_1), FDTD_ARG(fld.v_psi_Exy_2),
            rho.matEx, rho.drudeExList,
            V.be_z_1, V.ce_z_1, V.be_z_2, V.ce_z_2,
            V.be_y_1, V.ce_y_1, V.be_y_2, V.ce_y_2,
            V.den_ez, V.den_ey, grid.dz, grid.dy,
            Nxd, grid.Nz, grid.Ny, bnd.nzPML_1, bnd.nzPML_2, bnd.nyPML_1, bnd.nyPML_2, rho.nDrudeEx); else k_update_Ex_drude<true><<<D.gExDrude, bDrude, 0, st>>>(fld.Ex, fld.Qx_re, fld.Qx_im, FDTD_ARG(fld.v_Hz), FDTD_ARG(fld.v_Hy),
            FDTD_ARG(fld.v_psi_Exz_1), FDTD_ARG(fld.v_psi_Exz_2), FDTD_ARG(fld.v_psi_Exy_1), FDTD_ARG(fld.v_psi_Exy_2),
            rho.matEx, rho.drudeExList,
            V.be_z_1, V.ce_z_1, V.be_z_2, V.ce_z_2,
            V.be_y_1, V.ce_y_1, V.be_y_2, V.ce_y_2,
            V.den_ez, V.den_ey, grid.dz, grid.dy,
            Nxd, grid.Nz, grid.Ny, bnd.nzPML_1, bnd.nzPML_2, bnd.nyPML_1, bnd.nyPML_2, rho.nDrudeEx); }
            else { if (g_drude_fused) k_update_Ex_drude_fused<false><<<D.gExDrude, bDrude, 0, st>>>(fld.Ex, fld.Qx_re, fld.Qx_im, FDTD_ARG(fld.v_Hz), FDTD_ARG(fld.v_Hy),
            FDTD_ARG(fld.v_psi_Exz_1), FDTD_ARG(fld.v_psi_Exz_2), FDTD_ARG(fld.v_psi_Exy_1), FDTD_ARG(fld.v_psi_Exy_2),
            rho.matEx, rho.drudeExList,
            V.be_z_1, V.ce_z_1, V.be_z_2, V.ce_z_2,
            V.be_y_1, V.ce_y_1, V.be_y_2, V.ce_y_2,
            V.den_ez, V.den_ey, grid.dz, grid.dy,
            Nxd, grid.Nz, grid.Ny, bnd.nzPML_1, bnd.nzPML_2, bnd.nyPML_1, bnd.nyPML_2, rho.nDrudeEx); else k_update_Ex_drude<false><<<D.gExDrude, bDrude, 0, st>>>(fld.Ex, fld.Qx_re, fld.Qx_im, FDTD_ARG(fld.v_Hz), FDTD_ARG(fld.v_Hy),
            FDTD_ARG(fld.v_psi_Exz_1), FDTD_ARG(fld.v_psi_Exz_2), FDTD_ARG(fld.v_psi_Exy_1), FDTD_ARG(fld.v_psi_Exy_2),
            rho.matEx, rho.drudeExList,
            V.be_z_1, V.ce_z_1, V.be_z_2, V.ce_z_2,
            V.be_y_1, V.ce_y_1, V.be_y_2, V.ce_y_2,
            V.den_ez, V.den_ey, grid.dz, grid.dy,
            Nxd, grid.Nz, grid.Ny, bnd.nzPML_1, bnd.nzPML_2, bnd.nyPML_1, bnd.nyPML_2, rho.nDrudeEx); }
        }
        CUDA_CHECK(cudaGetLastError());
        if (!p_dpw && D.tf_ia <= D.tf_ib) k_correct_Ex_tfsf_faces<<<D.gTfsfHx, bTfsf, 0, st>>>(
            FDTD_ARG(fld.v_Ex), FDTD_ARG(fld.v_Hy), FDTD_ARG(fld.v_Hz), mats.materials[MAT_VACUUM].ca, mats.materials[MAT_VACUUM].cb, V.den_ez, V.den_ey, V.Hyinc, fld.Exbb + D.tf_off_j, fld.Exff + D.tf_off_j,
            src.dfz, src.tfsf, src.sff, src.sfr, src.sfu, grid.Nz, grid.Ny, D.tf_ia, D.tf_ib);
        CUDA_CHECK(cudaGetLastError());
        }   // doX

        if (!fz && doZY && cnt > 0) {   // <true>: PMC plane at low y (g_ypmc)
            const dim3 g(((grid.Ny + 1) + b3.x - 1)/b3.x, (grid.Nz + b3.y - 1)/b3.y, gz(cnt));
            if (g_ypmc) k_update_Ez_nondispersive<true><<<g, b3, 0, st>>>(FDTD_ARG(sv(fld.v_Ez)), FDTD_ARG(sv(fld.v_Hx)), FDTD_ARG(sv(fld.v_Hy)),
            FDTD_ARG(sv(fld.v_psi_Ezx_1)), FDTD_ARG(fld.v_psi_Ezx_2), FDTD_ARG(sv(fld.v_psi_Ezy_1)), FDTD_ARG(sv(fld.v_psi_Ezy_2)),
            FDTD_ARG(svm(rho.v_matEz)),
            be_x_1_l + s, ce_x_1_l + s, V.be_x_2, V.ce_x_2,
            V.be_y_1, V.ce_y_1, V.be_y_2, V.ce_y_2,
            den_ex_l + s, V.den_ey, grid.dx, grid.dy,
            Nxb - s, grid.Nz, grid.Ny, nxPML_1_l - s, bnd.nxPML_2, bnd.nyPML_1, bnd.nyPML_2, cnt, one_l - s, Nxs - s);
            else k_update_Ez_nondispersive<false><<<g, b3, 0, st>>>(FDTD_ARG(sv(fld.v_Ez)), FDTD_ARG(sv(fld.v_Hx)), FDTD_ARG(sv(fld.v_Hy)),
            FDTD_ARG(sv(fld.v_psi_Ezx_1)), FDTD_ARG(fld.v_psi_Ezx_2), FDTD_ARG(sv(fld.v_psi_Ezy_1)), FDTD_ARG(sv(fld.v_psi_Ezy_2)),
            FDTD_ARG(svm(rho.v_matEz)),
            be_x_1_l + s, ce_x_1_l + s, V.be_x_2, V.ce_x_2,
            V.be_y_1, V.ce_y_1, V.be_y_2, V.ce_y_2,
            den_ex_l + s, V.den_ey, grid.dx, grid.dy,
            Nxb - s, grid.Nz, grid.Ny, nxPML_1_l - s, bnd.nxPML_2, bnd.nyPML_1, bnd.nyPML_2, cnt, one_l - s, Nxs - s);
        }
        CUDA_CHECK(cudaGetLastError());
        if (drude_lists && rho.nDrudeEz > 0) {   // PMC <true>/<false>, each fused or unfused
            if (g_ypmc) { if (g_drude_fused) k_update_Ez_drude_fused<true><<<D.gEzDrude, bDrude, 0, st>>>(fld.Ez, fld.Qz_re, fld.Qz_im, FDTD_ARG(fld.v_Hx), FDTD_ARG(fld.v_Hy),
            FDTD_ARG(fld.v_psi_Ezx_1), FDTD_ARG(fld.v_psi_Ezx_2), FDTD_ARG(fld.v_psi_Ezy_1), FDTD_ARG(fld.v_psi_Ezy_2),
            rho.matEz, rho.drudeEzList,
            be_x_1_l, ce_x_1_l, V.be_x_2, V.ce_x_2,
            V.be_y_1, V.ce_y_1, V.be_y_2, V.ce_y_2,
            den_ex_l, V.den_ey, grid.dx, grid.dy,
            Nxb, grid.Nz, grid.Ny, nxPML_1_l, bnd.nxPML_2, bnd.nyPML_1, bnd.nyPML_2, rho.nDrudeEz, one_l, Nxs); else k_update_Ez_drude<true><<<D.gEzDrude, bDrude, 0, st>>>(fld.Ez, fld.Qz_re, fld.Qz_im, FDTD_ARG(fld.v_Hx), FDTD_ARG(fld.v_Hy),
            FDTD_ARG(fld.v_psi_Ezx_1), FDTD_ARG(fld.v_psi_Ezx_2), FDTD_ARG(fld.v_psi_Ezy_1), FDTD_ARG(fld.v_psi_Ezy_2),
            rho.matEz, rho.drudeEzList,
            be_x_1_l, ce_x_1_l, V.be_x_2, V.ce_x_2,
            V.be_y_1, V.ce_y_1, V.be_y_2, V.ce_y_2,
            den_ex_l, V.den_ey, grid.dx, grid.dy,
            Nxb, grid.Nz, grid.Ny, nxPML_1_l, bnd.nxPML_2, bnd.nyPML_1, bnd.nyPML_2, rho.nDrudeEz, one_l, Nxs); }
            else { if (g_drude_fused) k_update_Ez_drude_fused<false><<<D.gEzDrude, bDrude, 0, st>>>(fld.Ez, fld.Qz_re, fld.Qz_im, FDTD_ARG(fld.v_Hx), FDTD_ARG(fld.v_Hy),
            FDTD_ARG(fld.v_psi_Ezx_1), FDTD_ARG(fld.v_psi_Ezx_2), FDTD_ARG(fld.v_psi_Ezy_1), FDTD_ARG(fld.v_psi_Ezy_2),
            rho.matEz, rho.drudeEzList,
            be_x_1_l, ce_x_1_l, V.be_x_2, V.ce_x_2,
            V.be_y_1, V.ce_y_1, V.be_y_2, V.ce_y_2,
            den_ex_l, V.den_ey, grid.dx, grid.dy,
            Nxb, grid.Nz, grid.Ny, nxPML_1_l, bnd.nxPML_2, bnd.nyPML_1, bnd.nyPML_2, rho.nDrudeEz, one_l, Nxs); else k_update_Ez_drude<false><<<D.gEzDrude, bDrude, 0, st>>>(fld.Ez, fld.Qz_re, fld.Qz_im, FDTD_ARG(fld.v_Hx), FDTD_ARG(fld.v_Hy),
            FDTD_ARG(fld.v_psi_Ezx_1), FDTD_ARG(fld.v_psi_Ezx_2), FDTD_ARG(fld.v_psi_Ezy_1), FDTD_ARG(fld.v_psi_Ezy_2),
            rho.matEz, rho.drudeEzList,
            be_x_1_l, ce_x_1_l, V.be_x_2, V.ce_x_2,
            V.be_y_1, V.ce_y_1, V.be_y_2, V.ce_y_2,
            den_ex_l, V.den_ey, grid.dx, grid.dy,
            Nxb, grid.Nz, grid.Ny, nxPML_1_l, bnd.nxPML_2, bnd.nyPML_1, bnd.nyPML_2, rho.nDrudeEz, one_l, Nxs); }
        }
        CUDA_CHECK(cudaGetLastError());
        if (!p_dpw && D.ez_mask && mode != 1) {   // <LO_X, HI_X> as for the backup above (den_ex stays global: den_ex[tfsf], den_ex[sfr]);
                                                  // the planes tfsf / sfr are never a slab's plane 1 (split rule), so not in the boundary part
            const bool lo_x = (g_tfx_delta == 0) && (D.ez_mask & 1), hi_x = (D.ez_mask & 2) != 0;
            if (lo_x && hi_x)  k_correct_Ez_tfsf_faces<true, true><<<gTfsfEz, bTfsf, 0, st>>>(
            FDTD_ARG(fld.v_Ez), FDTD_ARG(fld.v_Hy), FDTD_ARG(fld.v_Hx), mats.materials[MAT_VACUUM].ca, mats.materials[MAT_VACUUM].cb, V.den_ex, V.den_ey, V.Hyinc, fld.Ezll, fld.Ezrr,
            src.dfx, src.tfsf, src.sff, src.sfr, src.sfu, grid.Nz, grid.Ny, src.tfsf - D.i0, src.sfr - D.i0);
            else if (hi_x)     k_correct_Ez_tfsf_faces<false, true><<<gTfsfEz, bTfsf, 0, st>>>(
            FDTD_ARG(fld.v_Ez), FDTD_ARG(fld.v_Hy), FDTD_ARG(fld.v_Hx), mats.materials[MAT_VACUUM].ca, mats.materials[MAT_VACUUM].cb, V.den_ex, V.den_ey, V.Hyinc, fld.Ezll, fld.Ezrr,
            src.dfx, src.tfsf, src.sff, src.sfr, src.sfu, grid.Nz, grid.Ny, src.tfsf - D.i0, src.sfr - D.i0);
            else if (lo_x)     k_correct_Ez_tfsf_faces<true, false><<<gTfsfEz, bTfsf, 0, st>>>(
            FDTD_ARG(fld.v_Ez), FDTD_ARG(fld.v_Hy), FDTD_ARG(fld.v_Hx), mats.materials[MAT_VACUUM].ca, mats.materials[MAT_VACUUM].cb, V.den_ex, V.den_ey, V.Hyinc, fld.Ezll, fld.Ezrr,
            src.dfx, src.tfsf, src.sff, src.sfr, src.sfu, grid.Nz, grid.Ny, src.tfsf - D.i0, src.sfr - D.i0);
        }
        CUDA_CHECK(cudaGetLastError());
        if (!fz && doZY && cnt > 0) {
            const dim3 g((grid.Ny + b3.x - 1)/b3.x, ((grid.Nz + 1) + b3.y - 1)/b3.y, gz(cnt));
            k_update_Ey_nondispersive<<<g, b3, 0, st>>>(FDTD_ARG(sv(fld.v_Ey)), FDTD_ARG(sv(fld.v_Hx)), FDTD_ARG(sv(fld.v_Hz)),
            FDTD_ARG(sv(fld.v_psi_Eyx_1)), FDTD_ARG(fld.v_psi_Eyx_2), FDTD_ARG(sv(fld.v_psi_Eyz_1)), FDTD_ARG(sv(fld.v_psi_Eyz_2)),
            FDTD_ARG(svm(rho.v_matEy)),
            be_x_1_l + s, ce_x_1_l + s, V.be_x_2, V.ce_x_2,
            V.be_z_1, V.ce_z_1, V.be_z_2, V.ce_z_2,
            den_ex_l + s, V.den_ez, grid.dx, grid.dz,
            Nxb - s, grid.Nz, grid.Ny, nxPML_1_l - s, bnd.nxPML_2, bnd.nzPML_1, bnd.nzPML_2, cnt, one_l - s, Nxs - s);
        }
        CUDA_CHECK(cudaGetLastError());
        if (drude_lists && rho.nDrudeEy > 0) { if (g_drude_fused) k_update_Ey_drude_fused<<<D.gEyDrude, bDrude, 0, st>>>(fld.Ey, fld.Qy_re, fld.Qy_im, FDTD_ARG(fld.v_Hx), FDTD_ARG(fld.v_Hz),
            FDTD_ARG(fld.v_psi_Eyx_1), FDTD_ARG(fld.v_psi_Eyx_2), FDTD_ARG(fld.v_psi_Eyz_1), FDTD_ARG(fld.v_psi_Eyz_2),
            rho.matEy, rho.drudeEyList,
            be_x_1_l, ce_x_1_l, V.be_x_2, V.ce_x_2,
            V.be_z_1, V.ce_z_1, V.be_z_2, V.ce_z_2,
            den_ex_l, V.den_ez, grid.dx, grid.dz,
            Nxb, grid.Nz, grid.Ny, nxPML_1_l, bnd.nxPML_2, bnd.nzPML_1, bnd.nzPML_2, rho.nDrudeEy, one_l, Nxs); else k_update_Ey_drude<<<D.gEyDrude, bDrude, 0, st>>>(fld.Ey, fld.Qy_re, fld.Qy_im, FDTD_ARG(fld.v_Hx), FDTD_ARG(fld.v_Hz),
            FDTD_ARG(fld.v_psi_Eyx_1), FDTD_ARG(fld.v_psi_Eyx_2), FDTD_ARG(fld.v_psi_Eyz_1), FDTD_ARG(fld.v_psi_Eyz_2),
            rho.matEy, rho.drudeEyList,
            be_x_1_l, ce_x_1_l, V.be_x_2, V.ce_x_2,
            V.be_z_1, V.ce_z_1, V.be_z_2, V.ce_z_2,
            den_ex_l, V.den_ez, grid.dx, grid.dz,
            Nxb, grid.Nz, grid.Ny, nxPML_1_l, bnd.nxPML_2, bnd.nzPML_1, bnd.nzPML_2, rho.nDrudeEy, one_l, Nxs); }
        CUDA_CHECK(cudaGetLastError());
        if (!g_drude_fused) {   // unfused path: separate centered-Q memory update
        if (doX && rho.nDrudeEx > 0) k_update_Ex_cq_memory<<<D.gExDrude, bDrude, 0, st>>>(fld.Ex, fld.Ex_prev, fld.Qx_re, fld.Qx_im, rho.matEx, rho.drudeExList, grid.Nz, grid.Ny, rho.nDrudeEx);
        if (drude_lists && rho.nDrudeEz > 0) k_update_Ez_cq_memory<<<D.gEzDrude, bDrude, 0, st>>>(fld.Ez, fld.Ez_prev, fld.Qz_re, fld.Qz_im, rho.matEz, rho.drudeEzList, grid.Nz, grid.Ny, rho.nDrudeEz);
        if (drude_lists && rho.nDrudeEy > 0) k_update_Ey_cq_memory<<<D.gEyDrude, bDrude, 0, st>>>(fld.Ey, fld.Ey_prev, fld.Qy_re, fld.Qy_im, rho.matEy, rho.drudeEyList, grid.Nz, grid.Ny, rho.nDrudeEy);
        }
        CUDA_CHECK(cudaGetLastError());
        if (rho.sp_n > 0 && mode == 0) {   // subpixel smoothing (FDTD_SUBPIXEL=1, SP1; one slab only): after the three E updates
            k_subpixel_correct<<<(rho.sp_n + 255) / 256, 256, 0, st>>>(FDTD_ARG(fld.v_Ex), FDTD_ARG(fld.v_Ez), FDTD_ARG(fld.v_Ey),
                FDTD_ARG(fld.v_Hx), FDTD_ARG(fld.v_Hz), FDTD_ARG(fld.v_Hy), V.den_ex, V.den_ez, V.den_ey,
                rho.sp_rowp, rho.sp_tgt, rho.sp_src, rho.sp_coef, rho.sp_n, rho.sp_dt_eps0);
            CUDA_CHECK(cudaGetLastError());
        }
        if (p_des && mode == 0) {   // --design (one slab, one device by refusal): the design samples, then the current sources
            const DesignDev& X = *p_des;
            if (X.nEx) k_update_Ex_design<<<X.gEx(), X.bList, 0, st>>>(fld.Ex, fld.v_Hz.p, fld.v_Hz.shape(), fld.v_Hy.p, fld.v_Hy.shape(),
                X.buf_listEx.data(), X.buf_caEx.data(), X.buf_cbEx.data(), V.den_ez, V.den_ey, grid.Nz, grid.Ny, X.nEx);
            if (X.nEz) k_update_Ez_design<<<X.gEz(), X.bList, 0, st>>>(fld.Ez, fld.v_Hx.p, fld.v_Hx.shape(), fld.v_Hy.p, fld.v_Hy.shape(),
                X.buf_listEz.data(), X.buf_caEz.data(), X.buf_cbEz.data(), V.den_ex, V.den_ey, grid.Nz, grid.Ny, X.nEz);
            if (X.nEy) k_update_Ey_design<<<X.gEy(), X.bList, 0, st>>>(fld.Ey, fld.v_Hz.p, fld.v_Hz.shape(), fld.v_Hx.p, fld.v_Hx.shape(),
                X.buf_listEy.data(), X.buf_caEy.data(), X.buf_cbEy.data(), V.den_ex, V.den_ez, grid.Nz, grid.Ny, X.nEy);
            if (X.src_on) k_add_sources<<<X.gSrc(), X.bList, 0, st>>>(fld.Ex, fld.Ez, fld.Ey, X.buf_src_comp.data(), X.buf_src_id.data(),
                X.buf_src_cb.data(), X.buf_src_B.data(), X.buf_src_phi.data(), X.K, X.nsteps, src.step_dev, X.nsrc);
            CUDA_CHECK(cudaGetLastError());
        }
        // DPW: general TF/SF correction with H_inc^{n+1/2}, then advance the 1D lattice E to n+1 (+ source)
        if (p_dpw && mode != 1) {
            p_dpw->step_E(FDTD_ARG(fld.v_Ex), FDTD_ARG(fld.v_Ez), FDTD_ARG(fld.v_Ey), pulse);
            CUDA_CHECK(cudaGetLastError());
        }
        if (g_passive_harmonic && mode == 0) {
            // Vacuum update above supplied the same local curl-H term. Replace
            // those interface slots with the centered-Q material response.
            const auto& px = rho.passiveEx; const auto& pz = rho.passiveEz; const auto& py = rho.passiveEy;
            if (px.n) k_passive_harmonic_correct<<<(px.n + bDrude.x - 1)/bDrude.x, bDrude, 0, st>>>(fld.Ex, px.old, px.Qre, px.Qim, px.list, px.coeff, px.n);
            if (pz.n) k_passive_harmonic_correct<<<(pz.n + bDrude.x - 1)/bDrude.x, bDrude, 0, st>>>(fld.Ez, pz.old, pz.Qre, pz.Qim, pz.list, pz.coeff, pz.n);
            if (py.n) k_passive_harmonic_correct<<<(py.n + bDrude.x - 1)/bDrude.x, bDrude, 0, st>>>(fld.Ey, py.old, py.Qre, py.Qim, py.list, py.coeff, py.n);
            CUDA_CHECK(cudaGetLastError());
        }
    };








        /* 1D incident line (along z): H half step. The parallel kernel plus the one-thread tail give exactly the
           result of a sequential sweep along the line. MG3: on every device (each advances its own identical copy). */
        tim.mark(tim.ev_inc_h_start);
        for (const MgDev& V : mg.dev) {
            MgDevScope sc(V.scope);
            const int nH__ = grid.Nz + 2 * (src.pm - 2) + 2;
            k_incident_H_halfstep_par<<<(nH__ + 255) / 256, 256, 0, V.stream>>>(
                V.Hyinc, V.Exinc, V.Hyrinc, V.Exrinc, V.Hylinc, V.Exlinc,
                V.dahyinc, V.dbhyinc, V.dahyr, V.dbhyr, V.dahyl, V.dbhyl,
                grid.Nz, src.pm);
            k_incident_H_tail<<<1, 1, 0, V.stream>>>(
                V.Hyinc, V.Exinc, V.Hylinc, V.caexinc, V.cbexinc, src.pm);
            CUDA_CHECK(cudaGetLastError());
        }
        tim.mark(tim.ev_inc_h_stop);

        tim.mark(tim.ev_h_start);
        // MG1b: the H half step slab by slab (one slab: the original launch sequence). Every H kernel reads only
        // its own slab's E arrays: Ey / Ez at i+1 come from the ghost plane Nx_d+1 filled by halo_E of the previous step.
        // MG3: on the slab's device; with a neighbour above on another device and overlap on, plane Nx first (the plane
        // the neighbour's copy needs), the event, then the rest. Before the launches the stream waits (previous step)
        // for its own E halo to have landed and for the neighbour's copy to have read plane Nx.
        for (int d = 0; d < ndom; ++d) {



            Dom& D = dom[d];
            const MgDev& V = mg.dev[D.q];
            MgDevScope sc(D.scope);
            const bool up = (d + 1 < ndom) && cross(d, d + 1);
            if (up && !cap) {
                if (!mg.bug_no_wait) CUDA_CHECK(cudaStreamWaitEvent(V.stream, V.ev_Eh, 0));           // consumer: ghost Nx+1 (Ey, Ez)
                CUDA_CHECK(cudaStreamWaitEvent(V.stream, mg.dev[dom[d + 1].q].ev_Hh, 0));           // source: plane Nx was read
            }
            if (up && mg.overlap && D.Nx >= 2) {
                h_update(D, D.Nx, D.Nx, true);
                CUDA_CHECK(cudaEventRecord(V.ev_Hb, V.stream));
                h_update(D, 1, D.Nx - 1, false);
            } else {
                h_update(D, 1, D.Nx, true);
                if (up) CUDA_CHECK(cudaEventRecord(V.ev_Hb, V.stream));
            }
        }   // slabs, H half step
        halo_H();
        if (mg.timing) mg.join_into(stream);   // group timing across devices (diagnostic; no-op with one device)
        tim.mark(tim.ev_h_stop);
        tim.collect_H();

        pulse = std::exp(-std::pow(((double)n * grid.dt - 4.0 * src.tau) / src.tau, 2.0)) * std::sin(src.wcenter * ((double)n * grid.dt - 4.0 * src.tau));
        if (g_design_on && !g_design.plane_wave) pulse = 0.0;   // --design "plane_wave": false: no incident wave (the device table is zeroed at setup)
        tim.mark(tim.ev_inc_e_start);
        for (const MgDev& V : mg.dev) {   // MG3: on every device (each device's step counter advances here)
            MgDevScope sc(V.scope);
            const int nE__ = (grid.Nz - 1) + 2 * (src.pm - 2) + 1;
            k_incident_E_pre<<<1, 1, 0, V.stream>>>(
                V.Hyinc, V.pulse_table, V.step_dev, grid.Nz);
            k_incident_E_halfstep_par<<<(nE__ + 255) / 256, 256, 0, V.stream>>>(
                V.Hyinc, V.Exinc, V.Hyrinc, V.Exrinc, V.Hylinc, V.Exlinc,
                V.caexinc, V.cbexinc, V.caexr, V.cbexr, V.caexl, V.cbexl,
                grid.Nz, src.pm);
            CUDA_CHECK(cudaGetLastError());
        }
        tim.mark(tim.ev_inc_e_stop);

        tim.mark(tim.ev_e_start);
        // MG1b: the E half step slab by slab. Ez / Ey read Hy / Hz at i-1: at the slab's first plane that is the
        // ghost plane 0 filled by halo_H above. MG3: with a neighbour below on another device the stream first waits
        // for this step's H halo (ghost plane 0) and for the neighbour's copy of last step to have read plane 1; with
        // overlap on, the boundary part (plane 1) first, the event, then the rest.
        for (int d = 0; d < ndom; ++d) {



            Dom& D = dom[d];
            const MgDev& V = mg.dev[D.q];
            MgDevScope sc(D.scope);
            const bool dn = (d > 0) && cross(d, d - 1);
            if (dn) {
                if (!mg_bug_skip_h_halo && !mg.bug_no_wait) CUDA_CHECK(cudaStreamWaitEvent(V.stream, V.ev_Hh, 0));   // consumer: ghost 0 (Hy, Hz)
                if (!cap) CUDA_CHECK(cudaStreamWaitEvent(V.stream, mg.dev[dom[d - 1].q].ev_Eh, 0));                 // source: plane 1 was read
            }
            if (dn && mg.overlap) {
                e_update(D, 1);
                CUDA_CHECK(cudaEventRecord(V.ev_Eb, V.stream));
                e_update(D, 2);
            } else {
                e_update(D, 0);
                if (dn) CUDA_CHECK(cudaEventRecord(V.ev_Eb, V.stream));
            }
        }   // slabs, E half step
        halo_E();
        if (mg.timing) mg.join_into(stream);
        tim.mark(tim.ev_e_stop);

        tim.mark(tim.ev_acc_start);



        monitors.accumulate(n, pulse);
        CUDA_CHECK(cudaGetLastError());
        // DPW incident DFT, same phase[] and same step
        if (p_dpw) { p_dpw->accumulate(); CUDA_CHECK(cudaGetLastError()); }
        if (mg.timing) mg.join_into(stream);
        tim.mark(tim.ev_acc_stop);
        tim.collect_E();




    StepResult r;
    r.ctx.step = n; r.ctx.nmax = in.nmax; r.ctx.pulse = pulse;
    return r;
}

// ===========================================================================
// MG1b: halo copies between neighbouring x slabs. An x plane (fixed i) of an array is one contiguous block of
// (D2+1)(D3+1) values (idx3: x slowest), so a plane copy is a plain device-to-device cudaMemcpyAsync on the
// simulation stream (capturable in the CUDA graph); the whole plane goes, y/z ghost columns included.
// Which components cross a slab boundary (verified in the kernels):
//   H kernels read E at i+1: k_update_Hz_full reads Ey(i+1) (also k_correct_Hz_tfsf_faces), k_update_Hy_full reads
//   Ez(i+1) (also k_correct_Hy_tfsf_faces); Hx reads no x neighbour. => halo_E copies Ey and Ez.
//   E kernels read H at i-1: k_update_Ez_* read Hy(i-1) (also k_correct_Ez_tfsf_faces at tfsf-1 / sfr-1, inside the
//   owner by the split rule), k_update_Ey_* read Hz(i-1); Ex reads no x neighbour. => halo_H copies Hy and Hz.
// MG3: between two devices the copy is a peer copy issued on the RECEIVER's copy stream after waiting for the
// sender's boundary event (ev_Hb / ev_Eb); ev_Hh / ev_Eh mark the copy done (waited by the receiver before the
// kernel that reads the ghost and by the sender, next step, before the kernels that overwrite the source plane).
// ===========================================================================
inline void Engine::halo_H() const {
    if (mg_bug_skip_h_halo) return;
    const std::vector<Dom>& dom = *p_dom;
    const MgCtx& mg = *p_mg;
    for (size_t d = 0; d + 1 < dom.size(); ++d) {



        const Fields& a = *dom[d].fld; const Fields& b = *dom[d + 1].fld;
        const size_t pHy = a.v_Hy.index(1, 0, 0), pHz = a.v_Hz.index(1, 0, 0);   // values per x plane
        const bool x = dom[d].q != dom[d + 1].q;
        const MgDev& VS = mg.dev[dom[d].q]; const MgDev& VR = mg.dev[dom[d + 1].q];
        MgDevScope sc(dom[d + 1].scope);
        cudaStream_t s = x ? VR.cstream : stream;
        if (x && !mg.bug_no_wait) CUDA_CHECK(cudaStreamWaitEvent(s, VS.ev_Hb, 0));
        mg.copy_1d(b.Hy, dom[d + 1].q, a.Hy + (size_t)dom[d].Nx * pHy, dom[d].q, pHy * sizeof(fdtd::real_t), s);
        mg.copy_1d(b.Hz, dom[d + 1].q, a.Hz + (size_t)dom[d].Nx * pHz, dom[d].q, pHz * sizeof(fdtd::real_t), s);
        if (x) CUDA_CHECK(cudaEventRecord(VR.ev_Hh, s));
    }
}
inline void Engine::halo_E() const {
    const std::vector<Dom>& dom = *p_dom;
    const MgCtx& mg = *p_mg;
    for (size_t d = 0; d + 1 < dom.size(); ++d) {



        const Fields& a = *dom[d].fld; const Fields& b = *dom[d + 1].fld;
        const size_t pEy = a.v_Ey.index(1, 0, 0), pEz = a.v_Ez.index(1, 0, 0);
        const bool x = dom[d].q != dom[d + 1].q;
        const MgDev& VS = mg.dev[dom[d + 1].q]; const MgDev& VR = mg.dev[dom[d].q];
        MgDevScope sc(dom[d].scope);
        cudaStream_t s = x ? VR.cstream : stream;
        if (x && !mg.bug_no_wait) CUDA_CHECK(cudaStreamWaitEvent(s, VS.ev_Eb, 0));
        mg.copy_1d(a.Ey + (size_t)(dom[d].Nx + 1) * pEy, dom[d].q, b.Ey + pEy, dom[d + 1].q, pEy * sizeof(fdtd::real_t), s);
        mg.copy_1d(a.Ez + (size_t)(dom[d].Nx + 1) * pEz, dom[d].q, b.Ez + pEz, dom[d + 1].q, pEz * sizeof(fdtd::real_t), s);
        if (x) CUDA_CHECK(cudaEventRecord(VR.ev_Eh, s));
    }
}

// ===========================================================================
// Out-of-class build_views() definitions (Fields is declared before Grid and Boundary, so they cannot be in
// the class). view3(p, d2, d3) indexes (i, k, j) = (x, z, y) with y fastest; d2 and d3 are the largest z and
// y indices (for the monitors: the largest second index and nfreq).
// ===========================================================================
inline void Fields::build_views(const Grid& grid, const Boundary& bnd) {
    v_Ex = fdtd::view3<fdtd::real_t>(Ex, grid.Nz+1, grid.Ny+1);
    v_Ez = fdtd::view3<fdtd::real_t>(Ez, grid.Nz, grid.Ny+1);
    v_Ey = fdtd::view3<fdtd::real_t>(Ey, grid.Nz+1, grid.Ny);
    v_Hx = fdtd::view3<fdtd::real_t>(Hx, grid.Nz, grid.Ny);
    v_Hz = fdtd::view3<fdtd::real_t>(Hz, grid.Nz+1, grid.Ny);
    v_Hy = fdtd::view3<fdtd::real_t>(Hy, grid.Nz, grid.Ny+1);
    v_psi_Exz_1 = fdtd::view3<fdtd::real_t>(psi_Exz_1, bnd.nzPML_1, grid.Ny+1);
    v_psi_Exz_2 = fdtd::view3<fdtd::real_t>(psi_Exz_2, bnd.nzPML_2, grid.Ny+1);
    v_psi_Exy_1 = fdtd::view3<fdtd::real_t>(psi_Exy_1, grid.Nz+1, bnd.nyPML_1);
    v_psi_Exy_2 = fdtd::view3<fdtd::real_t>(psi_Exy_2, grid.Nz+1, bnd.nyPML_2);
    v_psi_Ezx_1 = fdtd::view3<fdtd::real_t>(psi_Ezx_1, grid.Nz, grid.Ny+1);
    v_psi_Ezx_2 = fdtd::view3<fdtd::real_t>(psi_Ezx_2, grid.Nz, grid.Ny+1);
    v_psi_Ezy_1 = fdtd::view3<fdtd::real_t>(psi_Ezy_1, grid.Nz, bnd.nyPML_1);
    v_psi_Ezy_2 = fdtd::view3<fdtd::real_t>(psi_Ezy_2, grid.Nz, bnd.nyPML_2);
    v_psi_Eyx_1 = fdtd::view3<fdtd::real_t>(psi_Eyx_1, grid.Nz+1, grid.Ny);
    v_psi_Eyx_2 = fdtd::view3<fdtd::real_t>(psi_Eyx_2, grid.Nz+1, grid.Ny);
    v_psi_Eyz_1 = fdtd::view3<fdtd::real_t>(psi_Eyz_1, bnd.nzPML_1, grid.Ny);
    v_psi_Eyz_2 = fdtd::view3<fdtd::real_t>(psi_Eyz_2, bnd.nzPML_2, grid.Ny);
    v_psi_Hxz_1 = fdtd::view3<fdtd::real_t>(psi_Hxz_1, bnd.nzPML_1-1, grid.Ny);
    v_psi_Hxz_2 = fdtd::view3<fdtd::real_t>(psi_Hxz_2, bnd.nzPML_2-1, grid.Ny);
    v_psi_Hxy_1 = fdtd::view3<fdtd::real_t>(psi_Hxy_1, grid.Nz, bnd.nyPML_1-1);
    v_psi_Hxy_2 = fdtd::view3<fdtd::real_t>(psi_Hxy_2, grid.Nz, bnd.nyPML_2-1);
    v_psi_Hzx_1 = fdtd::view3<fdtd::real_t>(psi_Hzx_1, grid.Nz+1, grid.Ny);
    v_psi_Hzx_2 = fdtd::view3<fdtd::real_t>(psi_Hzx_2, grid.Nz+1, grid.Ny);
    v_psi_Hzy_1 = fdtd::view3<fdtd::real_t>(psi_Hzy_1, grid.Nz+1, bnd.nyPML_1-1);
    v_psi_Hzy_2 = fdtd::view3<fdtd::real_t>(psi_Hzy_2, grid.Nz+1, bnd.nyPML_2-1);
    v_psi_Hyx_1 = fdtd::view3<fdtd::real_t>(psi_Hyx_1, grid.Nz, grid.Ny+1);
    v_psi_Hyx_2 = fdtd::view3<fdtd::real_t>(psi_Hyx_2, grid.Nz, grid.Ny+1);
    v_psi_Hyz_1 = fdtd::view3<fdtd::real_t>(psi_Hyz_1, bnd.nzPML_1-1, grid.Ny+1);
    v_psi_Hyz_2 = fdtd::view3<fdtd::real_t>(psi_Hyz_2, bnd.nzPML_2-1, grid.Ny+1);
}

inline void Monitor::build_views() {
    v_Exefb_c = fdtd::view3<fdtd::cacc_t>(Exefb_c, nyf1, nfreq);
    v_Exefd_c = fdtd::view3<fdtd::cacc_t>(Exefd_c, nzf1, nfreq);
    v_Exeff_c = fdtd::view3<fdtd::cacc_t>(Exeff_c, nyf1, nfreq);
    v_Exefu_c = fdtd::view3<fdtd::cacc_t>(Exefu_c, nzf1, nfreq);
    v_Ezefd_c = fdtd::view3<fdtd::cacc_t>(Ezefd_c, nzf, nfreq);
    v_Ezefl_c = fdtd::view3<fdtd::cacc_t>(Ezefl_c, nyf1, nfreq);
    v_Ezefr_c = fdtd::view3<fdtd::cacc_t>(Ezefr_c, nyf1, nfreq);
    v_Ezefu_c = fdtd::view3<fdtd::cacc_t>(Ezefu_c, nzf, nfreq);
    v_Eyefb_c = fdtd::view3<fdtd::cacc_t>(Eyefb_c, nyf, nfreq);
    v_Eyeff_c = fdtd::view3<fdtd::cacc_t>(Eyeff_c, nyf, nfreq);
    v_Eyefl_c = fdtd::view3<fdtd::cacc_t>(Eyefl_c, nyf, nfreq);
    v_Eyefr_c = fdtd::view3<fdtd::cacc_t>(Eyefr_c, nyf, nfreq);
    v_Hxefb_c = fdtd::view3<fdtd::cacc_t>(Hxefb_c, nyf, nfreq);
    v_Hxefd_c = fdtd::view3<fdtd::cacc_t>(Hxefd_c, nzf, nfreq);
    v_Hxeff_c = fdtd::view3<fdtd::cacc_t>(Hxeff_c, nyf, nfreq);
    v_Hxefu_c = fdtd::view3<fdtd::cacc_t>(Hxefu_c, nzf, nfreq);
    v_Hzefd_c = fdtd::view3<fdtd::cacc_t>(Hzefd_c, nzf1, nfreq);
    v_Hzefl_c = fdtd::view3<fdtd::cacc_t>(Hzefl_c, nyf, nfreq);
    v_Hzefr_c = fdtd::view3<fdtd::cacc_t>(Hzefr_c, nyf, nfreq);
    v_Hzefu_c = fdtd::view3<fdtd::cacc_t>(Hzefu_c, nzf1, nfreq);
    v_Hyefb_c = fdtd::view3<fdtd::cacc_t>(Hyefb_c, nyf1, nfreq);
    v_Hyeff_c = fdtd::view3<fdtd::cacc_t>(Hyeff_c, nyf1, nfreq);
    v_Hyefl_c = fdtd::view3<fdtd::cacc_t>(Hyefl_c, nyf1, nfreq);
    v_Hyefr_c = fdtd::view3<fdtd::cacc_t>(Hyefr_c, nyf1, nfreq);
}

inline void MaterialGrid::build_views(const Grid& grid) {
    v_matEx = fdtd::view3<const unsigned char>(matEx, grid.Nz+1, grid.Ny+1);
    v_matEz = fdtd::view3<const unsigned char>(matEz, grid.Nz, grid.Ny+1);
    v_matEy = fdtd::view3<const unsigned char>(matEy, grid.Nz+1, grid.Ny);
}
// ===========================================================================
// FieldProbe: time-series diagnostic. Every probe_every steps it writes n, sum E^2, sum Q^2 (centered-Q state)
// and one Ex sample to probe_fp. Declared after Fields and MaterialGrid because sample() takes them.
// Not in the registry: it is not simulation state.
// ===========================================================================
struct FieldProbe {
    FILE*   probe_fp = nullptr;
    int     probe_every = 500;
    double* d_probe = nullptr;
    double* d_part = nullptr;          // 256 per-block partial sums
    cudaStream_t stream = nullptr;     // set to eng.stream
    size_t  probe_idx = 0;

    // Keep the short-circuit order: when probe_fp is null, (n % probe_every) must not be evaluated.
    // MG1b: the sums run over every slab's arrays in slab order (with more than one slab the E sums also count the
    // Ey / Ez ghost planes, so sumE2 is a diagnostic there, not the single-domain value); the Ex sample is taken from
    // the slab that owns the probe plane.
    // MG3: with several devices a slab's partial sums run on its own device (its stream, that device's d_part) and the
    // fixed-order sum on `stream` (device 0) reads them through peer access; two events order the two streams.
    void sample(int n, const std::vector<Dom>& dom, int cq_np, const MgCtx& mg) {
        if (!probe_fp) return;
        if ((n % probe_every) != 0) return;
        // Everything runs on `stream`; the sum is a fixed-order reduction (deterministic, unlike atomicAdd).
        const double zero = 0.0;
        auto acc = [&](const Dom& D, const fdtd::real_t* a, size_t cnt) {
            if (!mg.multi) {
                k_sumsq_partial<<<256, 256, 0, stream>>>(a, cnt, d_part);
                k_sum_fixed_order<<<1, 1, 0, stream>>>(d_part, 256, d_probe);
                return;
            }
            const MgDev& V = mg.dev[D.q];
            {   MgDevScope sc(D.scope);
                CUDA_CHECK(cudaStreamWaitEvent(D.stream, V.ev_prb2, 0));   // the previous partials were taken
                k_sumsq_partial<<<256, 256, 0, D.stream>>>(a, cnt, V.d_part);
                CUDA_CHECK(cudaEventRecord(V.ev_prb, D.stream)); }
            CUDA_CHECK(cudaStreamWaitEvent(stream, V.ev_prb, 0));
            k_sum_fixed_order<<<1, 1, 0, stream>>>(V.d_part, 256, d_probe);
            CUDA_CHECK(cudaEventRecord(V.ev_prb2, stream));
        };
        auto read = [&]() {
            double v = 0.0;
            CUDA_CHECK(cudaMemcpyAsync(&v, d_probe, sizeof(double), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            return v;
        };
        CUDA_CHECK(cudaMemcpyAsync(d_probe, &zero, sizeof(double), cudaMemcpyHostToDevice, stream));
        for (const Dom& D : dom) {
        const Fields& fld = *D.fld;
        acc(D, fld.Ex, fld.nExTot);
        acc(D, fld.Ez, fld.nEzTot);
        acc(D, fld.Ey, fld.nEyTot);
        }
        const double sumE2 = read();
        CUDA_CHECK(cudaMemcpyAsync(d_probe, &zero, sizeof(double), cudaMemcpyHostToDevice, stream));
        for (const Dom& D : dom) {
        const Fields& fld = *D.fld; const MaterialGrid& rho = *D.rho;
        if (fld.Qx_re) acc(D, fld.Qx_re, (size_t)cq_np*(size_t)rho.nDrudeEx);
        if (fld.Qx_im) acc(D, fld.Qx_im, (size_t)cq_np*(size_t)rho.nDrudeEx);
        if (fld.Qz_re) acc(D, fld.Qz_re, (size_t)cq_np*(size_t)rho.nDrudeEz);
        if (fld.Qz_im) acc(D, fld.Qz_im, (size_t)cq_np*(size_t)rho.nDrudeEz);
        if (fld.Qy_re) acc(D, fld.Qy_re, (size_t)cq_np*(size_t)rho.nDrudeEy);
        if (fld.Qy_im) acc(D, fld.Qy_im, (size_t)cq_np*(size_t)rho.nDrudeEy);
        }
        const double sumPsi2 = read();
        {   // the probe plane's owner: global Ex index -> (slab, local index); one slab: slab 0, the index itself
            const size_t plane = dom[0].fld->v_Ex.index(1, 0, 0);
            const int ip = (int)(probe_idx / plane);
            size_t d = 0;
            while (d + 1 < dom.size() && ip > dom[d].i0 + dom[d].Nx) ++d;
            // MG3: the owner's array may be on another device (one value, read through peer access after that device's
            // compute stream reached this point)
            if (mg.multi && dom[d].q != 0) { const MgDev& V = mg.dev[dom[d].q]; MgDevScope sc(dom[d].scope);
                CUDA_CHECK(cudaEventRecord(V.ev_prb, dom[d].stream)); CUDA_CHECK(cudaStreamWaitEvent(stream, V.ev_prb, 0)); }
            k_pick_one<<<1, 1, 0, stream>>>(dom[d].fld->Ex, probe_idx - (size_t)dom[d].i0 * plane, d_probe);
        }
        const double eprobe = read();
        std::fprintf(probe_fp, "%d,%.17e,%.17e,%.17e\n", n, sumE2, sumPsi2, eprobe);
        std::fflush(probe_fp);
    }
};

// ===========================================================================
// State registry: every device buffer by name.
// Do not reorder: BufferRegistry::restore() matches the names in registration order (memory.hpp).
// The registry name strings are frozen and keep older member names, so for some buffers they differ from the
// member and do not follow the core-frame axis labels (e.g. "Eybb" is buf_Exbb, "Eyeff_c" is buf_Exeff_c).
// ===========================================================================
static void register_state(fdtd::BufferRegistry& registry, Fields& fld, Boundary& bnd,
                           Monitor& mon, Source& src, MaterialGrid& rho) {
    registry.add("ABSX", &mon.buf_ABSX);
    registry.add("EXT", &mon.buf_EXT);
    registry.add("Ex", &fld.buf_Ex);
    registry.add("Ex_prev", &fld.buf_Ex_prev);
    registry.add("Exbb", &fld.buf_Exbb);
    registry.add("Exefb_c", &mon.buf_Exefb_c);
    registry.add("Exefd_c", &mon.buf_Exefd_c);
    registry.add("Exeff_c", &mon.buf_Exeff_c);
    registry.add("Exefu_c", &mon.buf_Exefu_c);
    registry.add("Exff", &fld.buf_Exff);
    registry.add("Exinc", &src.buf_Exinc);
    registry.add("Exincefb_c", &mon.buf_Exincefb_c);
    registry.add("Exincefd_c", &mon.buf_Exincefd_c);
    registry.add("Exinceff_c", &mon.buf_Exinceff_c);
    registry.add("Exincefu_c", &mon.buf_Exincefu_c);
    registry.add("Exlinc", &src.buf_Exlinc);
    registry.add("Exrinc", &src.buf_Exrinc);
    registry.add("Ez", &fld.buf_Ez);
    registry.add("Ez_prev", &fld.buf_Ez_prev);
    registry.add("Ezefd_c", &mon.buf_Ezefd_c);
    registry.add("Ezefl_c", &mon.buf_Ezefl_c);
    registry.add("Ezefr_c", &mon.buf_Ezefr_c);
    registry.add("Ezefu_c", &mon.buf_Ezefu_c);
    registry.add("Ezll", &fld.buf_Ezll);
    registry.add("Ezrr", &fld.buf_Ezrr);
    registry.add("Ey", &fld.buf_Ey);
    registry.add("Ey_prev", &fld.buf_Ey_prev);
    registry.add("Eyefb_c", &mon.buf_Eyefb_c);
    registry.add("Eyeff_c", &mon.buf_Eyeff_c);
    registry.add("Eyefl_c", &mon.buf_Eyefl_c);
    registry.add("Eyefr_c", &mon.buf_Eyefr_c);
    registry.add("Hx", &fld.buf_Hx);
    registry.add("Hxefb_c", &mon.buf_Hxefb_c);
    registry.add("Hxefd_c", &mon.buf_Hxefd_c);
    registry.add("Hxeff_c", &mon.buf_Hxeff_c);
    registry.add("Hxefu_c", &mon.buf_Hxefu_c);
    registry.add("Hz", &fld.buf_Hz);
    registry.add("Hzdd", &fld.buf_Hzdd);
    registry.add("Hzefd_c", &mon.buf_Hzefd_c);
    registry.add("Hzefl_c", &mon.buf_Hzefl_c);
    registry.add("Hzefr_c", &mon.buf_Hzefr_c);
    registry.add("Hzefu_c", &mon.buf_Hzefu_c);
    registry.add("Hzuu", &fld.buf_Hzuu);
    registry.add("Hy", &fld.buf_Hy);
    registry.add("Hybb", &fld.buf_Hybb);
    registry.add("Hyefb_c", &mon.buf_Hyefb_c);
    registry.add("Hyeff_c", &mon.buf_Hyeff_c);
    registry.add("Hyefl_c", &mon.buf_Hyefl_c);
    registry.add("Hyefr_c", &mon.buf_Hyefr_c);
    registry.add("Hyff", &fld.buf_Hyff);
    registry.add("Hyinc", &src.buf_Hyinc);
    registry.add("Hyincefb_c", &mon.buf_Hyincefb_c);
    registry.add("Hyinceff_c", &mon.buf_Hyinceff_c);
    registry.add("Hyincefl_c", &mon.buf_Hyincefl_c);
    registry.add("Hyincefr_c", &mon.buf_Hyincefr_c);
    registry.add("Hylinc", &src.buf_Hylinc);
    registry.add("Hyrinc", &src.buf_Hyrinc);
    registry.add("SCA", &mon.buf_SCA);
    registry.add("alphae_x_PML_1", &bnd.buf_alphae_x_PML_1);
    registry.add("alphae_x_PML_2", &bnd.buf_alphae_x_PML_2);
    registry.add("alphae_z_PML_1", &bnd.buf_alphae_z_PML_1);
    registry.add("alphae_z_PML_2", &bnd.buf_alphae_z_PML_2);
    registry.add("alphae_y_PML_1", &bnd.buf_alphae_y_PML_1);
    registry.add("alphae_y_PML_2", &bnd.buf_alphae_y_PML_2);
    registry.add("alphah_x_PML_1", &bnd.buf_alphah_x_PML_1);
    registry.add("alphah_x_PML_2", &bnd.buf_alphah_x_PML_2);
    registry.add("alphah_z_PML_1", &bnd.buf_alphah_z_PML_1);
    registry.add("alphah_z_PML_2", &bnd.buf_alphah_z_PML_2);
    registry.add("alphah_y_PML_1", &bnd.buf_alphah_y_PML_1);
    registry.add("alphah_y_PML_2", &bnd.buf_alphah_y_PML_2);
    registry.add("be_x_1", &bnd.buf_be_x_1);
    registry.add("be_x_2", &bnd.buf_be_x_2);
    registry.add("be_z_1", &bnd.buf_be_z_1);
    registry.add("be_z_2", &bnd.buf_be_z_2);
    registry.add("be_y_1", &bnd.buf_be_y_1);
    registry.add("be_y_2", &bnd.buf_be_y_2);
    registry.add("bh_x_1", &bnd.buf_bh_x_1);
    registry.add("bh_x_2", &bnd.buf_bh_x_2);
    registry.add("bh_z_1", &bnd.buf_bh_z_1);
    registry.add("bh_z_2", &bnd.buf_bh_z_2);
    registry.add("bh_y_1", &bnd.buf_bh_y_1);
    registry.add("bh_y_2", &bnd.buf_bh_y_2);
    registry.add("caexinc", &src.buf_caexinc);
    registry.add("caexl", &src.buf_caexl);
    registry.add("caexr", &src.buf_caexr);
    registry.add("cbexinc", &src.buf_cbexinc);
    registry.add("cbexl", &src.buf_cbexl);
    registry.add("cbexr", &src.buf_cbexr);
    registry.add("ce_x_1", &bnd.buf_ce_x_1);
    registry.add("ce_x_2", &bnd.buf_ce_x_2);
    registry.add("ce_z_1", &bnd.buf_ce_z_1);
    registry.add("ce_z_2", &bnd.buf_ce_z_2);
    registry.add("ce_y_1", &bnd.buf_ce_y_1);
    registry.add("ce_y_2", &bnd.buf_ce_y_2);
    registry.add("ch_x_1", &bnd.buf_ch_x_1);
    registry.add("ch_x_2", &bnd.buf_ch_x_2);
    registry.add("ch_z_1", &bnd.buf_ch_z_1);
    registry.add("ch_z_2", &bnd.buf_ch_z_2);
    registry.add("ch_y_1", &bnd.buf_ch_y_1);
    registry.add("ch_y_2", &bnd.buf_ch_y_2);
    registry.add("dahyinc", &src.buf_dahyinc);
    registry.add("dahyl", &src.buf_dahyl);
    registry.add("dahyr", &src.buf_dahyr);
    registry.add("dbhyinc", &src.buf_dbhyinc);
    registry.add("dbhyl", &src.buf_dbhyl);
    registry.add("dbhyr", &src.buf_dbhyr);
    registry.add("den_ex", &bnd.buf_den_ex);
    registry.add("den_ez", &bnd.buf_den_ez);
    registry.add("den_ey", &bnd.buf_den_ey);
    registry.add("den_hx", &bnd.buf_den_hx);
    registry.add("den_hz", &bnd.buf_den_hz);
    registry.add("den_hy", &bnd.buf_den_hy);
    registry.add("drudeExList", &rho.buf_drudeExList);
    registry.add("drudeEzList", &rho.buf_drudeEzList);
    registry.add("drudeEyList", &rho.buf_drudeEyList);
    registry.add("kappae_x_PML_1", &bnd.buf_kappae_x_PML_1);
    registry.add("kappae_x_PML_2", &bnd.buf_kappae_x_PML_2);
    registry.add("kappae_z_PML_1", &bnd.buf_kappae_z_PML_1);
    registry.add("kappae_z_PML_2", &bnd.buf_kappae_z_PML_2);
    registry.add("kappae_y_PML_1", &bnd.buf_kappae_y_PML_1);
    registry.add("kappae_y_PML_2", &bnd.buf_kappae_y_PML_2);
    registry.add("kappah_x_PML_1", &bnd.buf_kappah_x_PML_1);
    registry.add("kappah_x_PML_2", &bnd.buf_kappah_x_PML_2);
    registry.add("kappah_z_PML_1", &bnd.buf_kappah_z_PML_1);
    registry.add("kappah_z_PML_2", &bnd.buf_kappah_z_PML_2);
    registry.add("kappah_y_PML_1", &bnd.buf_kappah_y_PML_1);
    registry.add("kappah_y_PML_2", &bnd.buf_kappah_y_PML_2);
    registry.add("lambda_nm", &mon.buf_lambda_nm);
    registry.add("matEx", &rho.buf_matEx);
    registry.add("matEz", &rho.buf_matEz);
    registry.add("matEy", &rho.buf_matEy);
    registry.add("omega", &mon.buf_omega);
    registry.add("phase", &mon.buf_phase);
    registry.add("Qx_re", &fld.buf_Qx_re);
    registry.add("Qx_im", &fld.buf_Qx_im);
    registry.add("Qz_re", &fld.buf_Qz_re);
    registry.add("Qz_im", &fld.buf_Qz_im);
    registry.add("Qy_re", &fld.buf_Qy_re);
    registry.add("Qy_im", &fld.buf_Qy_im);
    registry.add("psi_Exz_1", &fld.buf_psi_Exz_1);
    registry.add("psi_Exz_2", &fld.buf_psi_Exz_2);
    registry.add("psi_Exy_1", &fld.buf_psi_Exy_1);
    registry.add("psi_Exy_2", &fld.buf_psi_Exy_2);
    registry.add("psi_Ezx_1", &fld.buf_psi_Ezx_1);
    registry.add("psi_Ezx_2", &fld.buf_psi_Ezx_2);
    registry.add("psi_Ezy_1", &fld.buf_psi_Ezy_1);
    registry.add("psi_Ezy_2", &fld.buf_psi_Ezy_2);
    registry.add("psi_Eyx_1", &fld.buf_psi_Eyx_1);
    registry.add("psi_Eyx_2", &fld.buf_psi_Eyx_2);
    registry.add("psi_Eyz_1", &fld.buf_psi_Eyz_1);
    registry.add("psi_Eyz_2", &fld.buf_psi_Eyz_2);
    registry.add("psi_Hxz_1", &fld.buf_psi_Hxz_1);
    registry.add("psi_Hxz_2", &fld.buf_psi_Hxz_2);
    registry.add("psi_Hxy_1", &fld.buf_psi_Hxy_1);
    registry.add("psi_Hxy_2", &fld.buf_psi_Hxy_2);
    registry.add("psi_Hzx_1", &fld.buf_psi_Hzx_1);
    registry.add("psi_Hzx_2", &fld.buf_psi_Hzx_2);
    registry.add("psi_Hzy_1", &fld.buf_psi_Hzy_1);
    registry.add("psi_Hzy_2", &fld.buf_psi_Hzy_2);
    registry.add("psi_Hyx_1", &fld.buf_psi_Hyx_1);
    registry.add("psi_Hyx_2", &fld.buf_psi_Hyx_2);
    registry.add("psi_Hyz_1", &fld.buf_psi_Hyz_1);
    registry.add("psi_Hyz_2", &fld.buf_psi_Hyz_2);
    registry.add("sige_x_PML_1", &bnd.buf_sige_x_PML_1);
    registry.add("sige_x_PML_2", &bnd.buf_sige_x_PML_2);
    registry.add("sige_z_PML_1", &bnd.buf_sige_z_PML_1);
    registry.add("sige_z_PML_2", &bnd.buf_sige_z_PML_2);
    registry.add("sige_y_PML_1", &bnd.buf_sige_y_PML_1);
    registry.add("sige_y_PML_2", &bnd.buf_sige_y_PML_2);
    registry.add("sigh_x_PML_1", &bnd.buf_sigh_x_PML_1);
    registry.add("sigh_x_PML_2", &bnd.buf_sigh_x_PML_2);
    registry.add("sigh_z_PML_1", &bnd.buf_sigh_z_PML_1);
    registry.add("sigh_z_PML_2", &bnd.buf_sigh_z_PML_2);
    registry.add("sigh_y_PML_1", &bnd.buf_sigh_y_PML_1);
    registry.add("sigh_y_PML_2", &bnd.buf_sigh_y_PML_2);
    registry.add("snc", &mon.buf_snc);
    registry.add("wave", &mon.buf_wave);
    registry.add("wstep", &mon.buf_wstep);
}

// ===========================================================================
// Half-step phase correction of the H accumulators
//
// Engine::step runs H half step -> E half step -> accumulate, so at accumulation E is at t_n and H at
// t_n - dt/2. All accumulators share one phase table phase[nf]:
//
//     H_acc = sum H(t_n - dt/2) e^{-i w t_n} = e^{-i w dt/2} H_proper
//
// so Re(E x H*) gains a term -sin(w dt/2) Im(E x H*): first order in dt, proportional to the reactive power
// through the flux box. For a lossless scatterer the net real power is zero but the reactive power is not,
// which shows up as spurious absorption. apply_halfstep_phase() multiplies all H accumulators by
// exp(+i s w dt/2), with the factor s from FDTD_HALFSTEP_PHASE (halfstep_phase_scale()):
//   unset   s = 1: correction on (default; the choice changes the physical definition of the measurement)
//   0       off: not a single multiplication is done
//   -1      reverse test: rotates the other way, the first-order term should double
//   other   linear scans
// Only the main flux box and the incident line are corrected here. The outer ScatteredFluxBox applies the same s
// itself in report() (its accumulators are on the device until then).
// ===========================================================================

// PML thickness in cells: FDTD_PML_CELLS, default 12, at least 4. The TF/SF offset and the flux-box offset
// follow as PML+3 and PML+6 (12 / 15 / 18 by default). All three are cell counts, so their physical size
// scales with dx.
// Graded grid (step NU3b, default since t33nu): TF/SF box and flux box inside the fine block, uniform fine incident
// line (graded_open.hpp, open_inner_planes); FDTD_NU_OUTER=1 = the legacy layout of step NU3 (TF/SF and flux box on the
// coarse cells, the incident line graded like the z axis; reproduces t31 bit for bit). Read once.
// Reverse-test hooks (never set in production):
//   FDTD_NU_BUG_LINE=1  the incident line keeps the graded z lattice (the ramps' reflections return in the incident)
//   FDTD_NU_BUG_FACED=1 the TF/SF corrections keep the coarse scalar spacing (wrong on the fine planes: leakage)
static bool nu_inner_env() {
    static int v = -1;
    if (v < 0) { const char* e = std::getenv("FDTD_NU_OUTER"); v = (e && std::atoi(e) != 0) ? 0 : 1; }
    return v == 1;
}
// limitations section 14: FDTD_PML_NM gives the absorbing layer a physical depth; the cell count is ceil(depth / h),
// h = the (coarse) cell size, set by Grid::from before any placement reads the count. Unset: the 12-cell default.
static double g_pml_spacing = 0.0;
static int geom_pml_cells() {
    static int v = -1;
    if (v < 0 && std::getenv("FDTD_PML_NM")) {
        const double nm = std::atof(std::getenv("FDTD_PML_NM"));
        if (std::getenv("FDTD_PML_CELLS")) { std::fprintf(stderr, "FATAL: set FDTD_PML_NM or FDTD_PML_CELLS, not both\n"); std::exit(EXIT_FAILURE); }
        if (!(g_pml_spacing > 0.0)) { std::fprintf(stderr, "FATAL: internal error: the PML depth was read before the grid spacing\n"); std::exit(EXIT_FAILURE); }
        if (!(nm > 0.0)) { std::fprintf(stderr, "FATAL: FDTD_PML_NM must be a positive depth in nm\n"); std::exit(EXIT_FAILURE); }
        v = std::max(4, (int)std::ceil(nm * 1.0e-9 / g_pml_spacing - 1e-9));
        std::printf("[GEOM] FDTD_PML_NM=%g -> %d cells of %.6g nm (depth %.6g nm): PML=%d tfsf=%d ntff=%d\n",
                    nm, v, g_pml_spacing * 1e9, v * g_pml_spacing * 1e9, v, v + 3, v + 6);
    }
    if (v < 0) { const char* e = std::getenv("FDTD_PML_CELLS");
                 v = e ? std::atoi(e) : 12;
                 if (v < 4) { std::fprintf(stderr, "FATAL: FDTD_PML_CELLS must be at least 4, got %d\n", v); std::exit(EXIT_FAILURE); }
                 if (e) std::printf("[GEOM] FDTD_PML_CELLS=%d -> PML=%d tfsf=%d ntff=%d\n", v, v, v+3, v+6); }
    return v;
}

// Set when a pole-residue material was loaded. The volume absorption monitor then takes eps'' from the loaded
// poles (src/dispersion_loss.hpp) instead of the single-pole Drude formula.
static bool g_matjson_pole_residue = false;

static double halfstep_phase_scale() {
    // Default 1.0 (correction on): H carries a systematic phase e^{-i w dt/2} relative to E (see above).
    // FDTD_HALFSTEP_PHASE=0 turns the correction off completely.
    static double v = -1e300;
    if (v == -1e300) { const char* e = std::getenv("FDTD_HALFSTEP_PHASE");
                       v = e ? std::atof(e) : 1.0; }
    return v;
}

static void apply_halfstep_phase(Monitor& mon, const Grid& grid,
                                 fdtd::coeff_t pi, fdtd::coeff_t c) {
    const double s_hs = halfstep_phase_scale();
    if (s_hs == 0.0) return;
    std::printf("HALFSTEP: H accumulators multiplied by exp(+i*%.6g*omega*dt/2) (on by default; FDTD_HALFSTEP_PHASE=0 disables it)\n", s_hs);
    // (accumulator, first-index limit, second view3 dimension) for every H accumulator, matching the flux loops
    // in finalize_flux_and_c4
    struct Blk { fdtd::cacc_t* p; int n1; int d2; };
    const Blk blks[12] = {
        { mon.Hyeff_c, mon.nxf,  mon.nyf1 }, { mon.Hyefb_c, mon.nxf,  mon.nyf1 },
        { mon.Hxeff_c, mon.nxf1, mon.nyf  }, { mon.Hxefb_c, mon.nxf1, mon.nyf  },
        { mon.Hyefr_c, mon.nzf,  mon.nyf1 }, { mon.Hyefl_c, mon.nzf,  mon.nyf1 },
        { mon.Hzefr_c, mon.nzf1, mon.nyf  }, { mon.Hzefl_c, mon.nzf1, mon.nyf  },
        { mon.Hzefu_c, mon.nxf,  mon.nzf1 }, { mon.Hzefd_c, mon.nxf,  mon.nzf1 },
        { mon.Hxefu_c, mon.nxf1, mon.nzf  }, { mon.Hxefd_c, mon.nxf1, mon.nzf  },
    };
    for (int nf = 1; nf <= mon.nfreq; ++nf) {
        // omega recomputed from lambda_nm
        const double w  = 2.0 * (double)pi * (double)c / (mon.lambda_nm[nf] * 1.0e-9);
        const double th = 0.5 * s_hs * w * grid.dt;
        const fdtd::cacc_t ph(std::cos(th), std::sin(th));
        for (int b = 0; b < 12; ++b) {
            auto v = fdtd::view3<fdtd::cacc_t>(blks[b].p, blks[b].d2, mon.nfreq);
            for (int a = 1; a <= blks[b].n1; ++a)
                for (int d = 1; d <= blks[b].d2; ++d) v(a, d, nf) *= ph;
        }
        mon.Hyinceff_c[nf] *= ph;
        mon.Hyincefb_c[nf] *= ph;
        for (int k = 1; k <= mon.nzf; ++k) {
            mon.Hyincefr_c[idx2(k, nf, mon.nfreq)] *= ph;
            mon.Hyincefl_c[idx2(k, nf, mon.nfreq)] *= ph;
        }
    }
}

static void finalize_flux_and_c4(const Grid& grid, const Materials& mats, Source& src,
                                 Monitor& mon, RunningDftFluxBox& monitors,
                                 fdtd::coeff_t epso, fdtd::coeff_t muo, fdtd::coeff_t pi,
                                 fdtd::coeff_t c,
                                 double radius, double runtime_sec) {
    int i, k, j, nf;
    double eta;                 // wave impedance of the background medium, set below
    // -------------------------------------------------------------------
    // After the accumulators are copied back (demote), the *_c members are host pointers and the device views
    // v_*_c of the time loop are no longer valid. The post-processing uses these host views instead.
    // -------------------------------------------------------------------
    auto h_Hyeff_c = fdtd::view3<fdtd::cacc_t>(mon.Hyeff_c, mon.nyf1, mon.nfreq);
    auto h_Hyefb_c = fdtd::view3<fdtd::cacc_t>(mon.Hyefb_c, mon.nyf1, mon.nfreq);
    auto h_Exeff_c = fdtd::view3<fdtd::cacc_t>(mon.Exeff_c, mon.nyf1, mon.nfreq);
    auto h_Exefb_c = fdtd::view3<fdtd::cacc_t>(mon.Exefb_c, mon.nyf1, mon.nfreq);
    auto h_Hxeff_c = fdtd::view3<fdtd::cacc_t>(mon.Hxeff_c, mon.nyf, mon.nfreq);
    auto h_Hxefb_c = fdtd::view3<fdtd::cacc_t>(mon.Hxefb_c, mon.nyf, mon.nfreq);
    auto h_Eyeff_c = fdtd::view3<fdtd::cacc_t>(mon.Eyeff_c, mon.nyf, mon.nfreq);
    auto h_Eyefb_c = fdtd::view3<fdtd::cacc_t>(mon.Eyefb_c, mon.nyf, mon.nfreq);
    auto h_Hyefr_c = fdtd::view3<fdtd::cacc_t>(mon.Hyefr_c, mon.nyf1, mon.nfreq);
    auto h_Hyefl_c = fdtd::view3<fdtd::cacc_t>(mon.Hyefl_c, mon.nyf1, mon.nfreq);
    auto h_Ezefr_c = fdtd::view3<fdtd::cacc_t>(mon.Ezefr_c, mon.nyf1, mon.nfreq);
    auto h_Ezefl_c = fdtd::view3<fdtd::cacc_t>(mon.Ezefl_c, mon.nyf1, mon.nfreq);
    auto h_Hzefr_c = fdtd::view3<fdtd::cacc_t>(mon.Hzefr_c, mon.nyf, mon.nfreq);
    auto h_Hzefl_c = fdtd::view3<fdtd::cacc_t>(mon.Hzefl_c, mon.nyf, mon.nfreq);
    auto h_Eyefr_c = fdtd::view3<fdtd::cacc_t>(mon.Eyefr_c, mon.nyf, mon.nfreq);
    auto h_Eyefl_c = fdtd::view3<fdtd::cacc_t>(mon.Eyefl_c, mon.nyf, mon.nfreq);
    auto h_Hzefu_c = fdtd::view3<fdtd::cacc_t>(mon.Hzefu_c, mon.nzf1, mon.nfreq);
    auto h_Hzefd_c = fdtd::view3<fdtd::cacc_t>(mon.Hzefd_c, mon.nzf1, mon.nfreq);
    auto h_Exefu_c = fdtd::view3<fdtd::cacc_t>(mon.Exefu_c, mon.nzf1, mon.nfreq);
    auto h_Exefd_c = fdtd::view3<fdtd::cacc_t>(mon.Exefd_c, mon.nzf1, mon.nfreq);
    auto h_Hxefu_c = fdtd::view3<fdtd::cacc_t>(mon.Hxefu_c, mon.nzf, mon.nfreq);
    auto h_Hxefd_c = fdtd::view3<fdtd::cacc_t>(mon.Hxefd_c, mon.nzf, mon.nfreq);
    auto h_Ezefu_c = fdtd::view3<fdtd::cacc_t>(mon.Ezefu_c, mon.nzf, mon.nfreq);
    auto h_Ezefd_c = fdtd::view3<fdtd::cacc_t>(mon.Ezefd_c, mon.nzf, mon.nfreq);
    CUDA_CHECK(cudaDeviceSynchronize());
    apply_halfstep_phase(mon, grid, pi, c);   // does nothing when FDTD_HALFSTEP_PHASE=0
    std::printf("Run finished in %12.3f s\n", runtime_sec);

    mon.buf_EXT = fdtd::make_managed<double>((size_t)mon.nfreq + 1u); mon.EXT = mon.buf_EXT.data();
    mon.buf_ABSX = fdtd::make_managed<double>((size_t)mon.nfreq + 1u); mon.ABSX = mon.buf_ABSX.data();
    mon.buf_SCA = fdtd::make_managed<double>((size_t)mon.nfreq + 1u); mon.SCA = mon.buf_SCA.data();
    eta = std::sqrt(muo / (epso * mats.eps_bg));

    // Face weights (graded_open.hpp): each sample is weighted by the widths of its cell along the two tangential axes,
    // the primal width dH of a half-node coordinate and the dual width dE of an integer-node coordinate:
    //   z faces  (Ex, Hy) dH_x dE_y   (Ey, Hx) dE_x dH_y      x faces  (Ez, Hy) dH_z dE_y   (Ey, Hz) dE_z dH_y
    //   y faces  (Ex, Hz) dH_x dE_z   (Ez, Hx) dE_x dH_z
    // I(i), J(j), K(k) are the solver indices of face sample (i, j, k) (k_accum_*: i + tff, or i on a symmetry plane).
    // On a uniform axis every width is the scalar spacing itself, so each product and each sum below has the bits of
    // the former grid.dx * grid.dy (etc.) expression. On a graded grid the normal of every face lies in a coarse region
    // (graded_finish), so the plain two-cell H average onto the face stays exact.
    // FDTD_NU_BUG_AREA: test hook for a reverse test (graded grid only, never set in production): every face sample
    // weighted with the coarse spacing (the uniform rule on the graded grid), which the Mie comparison must catch.
    const bool bug_area = grid.graded && std::getenv("FDTD_NU_BUG_AREA") != nullptr;
    std::vector<double> bug_w;
    if (bug_area) {
        bug_w.assign((size_t)std::max(grid.Nx, std::max(grid.Ny, grid.Nz)) + 2u, grid.dx);
        std::printf("[NU] *** TOOTH: FDTD_NU_BUG_AREA, flux-box faces weighted with the coarse spacing ***\n");
    }
    const std::vector<double>& wHx = bug_area ? bug_w : grid.xax.dH; const std::vector<double>& wEx = bug_area ? bug_w : grid.xax.dE;
    const std::vector<double>& wHy = bug_area ? bug_w : grid.yax.dH; const std::vector<double>& wEy = bug_area ? bug_w : grid.yax.dE;
    const std::vector<double>& wHz = bug_area ? bug_w : grid.zax.dH; const std::vector<double>& wEz = bug_area ? bug_w : grid.zax.dE;
    auto I = [&](int i_) { return (size_t)(i_ + (g_sym_x ? 0 : mon.tff)); };
    auto J = [&](int j_) { return (size_t)(j_ + (g_sym_y ? 0 : mon.tff)); };
    auto K = [&](int k_) { return (size_t)(k_ + mon.tff); };
    for (nf = 1; nf <= mon.nfreq; ++nf) {
        src.sn_amp2 = (mon.snc[nf] * thrust::conj(mon.snc[nf])).real();
        if (src.sn_amp2 <= DBL_MIN) src.sn_amp2 = DBL_MIN;
        // Extinction: cross terms between the fields on the flux box and the incident-line fields.
        // With the y PMC plane (FDTD_SYM_Y), points at j == 1 lie on the plane and get weight 1/2; with a symmetry
        // plane the low face on that side (jl for x, jd for y) is not part of the box.
        mon.jf = 0.0; mon.jb = 0.0; mon.jr = 0.0; mon.jl = 0.0; mon.ju = 0.0; mon.jd = 0.0;
        for (i = 1; i <= mon.nxf; ++i) for (j = 1; j <= mon.nyf1; ++j) {
            mon.jf += flux_edge_factor(j, mon.nyf1, g_sym_y) * (g_sym_y && j == 1 ? 0.5 : 1.0) * wHx[I(i)] * wEy[J(j)] * 0.5 * (h_Exeff_c(i,j,nf) * thrust::conj(mon.Hyinceff_c[nf]) + mon.Exinceff_c[nf] * thrust::conj(h_Hyeff_c(i,j,nf))).real();
            mon.jb -= flux_edge_factor(j, mon.nyf1, g_sym_y) * (g_sym_y && j == 1 ? 0.5 : 1.0) * wHx[I(i)] * wEy[J(j)] * 0.5 * (h_Exefb_c(i,j,nf) * thrust::conj(mon.Hyincefb_c[nf]) + mon.Exincefb_c[nf] * thrust::conj(h_Hyefb_c(i,j,nf))).real();
        }
        for (k = 1; k <= mon.nzf; ++k) for (j = 1; j <= mon.nyf1; ++j) {
            mon.jr -= flux_edge_factor(j, mon.nyf1, g_sym_y) * (g_sym_y && j == 1 ? 0.5 : 1.0) * wHz[K(k)] * wEy[J(j)] * 0.5 * (h_Ezefr_c(k,j,nf) * thrust::conj(mon.Hyincefr_c[idx2(k,nf,mon.nfreq)])).real();
            if (!g_sym_x) mon.jl += flux_edge_factor(j, mon.nyf1, g_sym_y) * (g_sym_y && j == 1 ? 0.5 : 1.0) * wHz[K(k)] * wEy[J(j)] * 0.5 * (h_Ezefl_c(k,j,nf) * thrust::conj(mon.Hyincefl_c[idx2(k,nf,mon.nfreq)])).real();
        }
        for (i = 1; i <= mon.nxf; ++i) for (k = 1; k <= mon.nzf1; ++k) {
            mon.ju -= flux_edge_factor(k, mon.nzf1, false) * wHx[I(i)] * wEz[K(k)] * 0.5 * (mon.Exincefu_c[idx2(k,nf,mon.nfreq)] * thrust::conj(h_Hzefu_c(i,k,nf))).real();
            if (!g_sym_y) mon.jd += flux_edge_factor(k, mon.nzf1, false) * wHx[I(i)] * wEz[K(k)] * 0.5 * (mon.Exincefd_c[idx2(k,nf,mon.nfreq)] * thrust::conj(h_Hzefd_c(i,k,nf))).real();
        }
        mon.EXT[nf] = -(mon.jf + mon.jb + mon.jr + mon.jl + mon.ju + mon.jd) / ((eta * src.sn_amp2 / 2.0) * (pi * radius * radius));
        if (g_sym_x) mon.EXT[nf] *= 2.0;   // add the mirror-image half (x symmetry plane)
        if (g_sym_y) mon.EXT[nf] *= 2.0;   // add the mirror-image half (y symmetry plane)

        // Absorption: net inflow of the total-field Poynting flux through the box.
        mon.jf = 0.0; mon.jb = 0.0; mon.jr = 0.0; mon.jl = 0.0; mon.ju = 0.0; mon.jd = 0.0;
        for (i = 1; i <= mon.nxf; ++i) for (j = 1; j <= mon.nyf1; ++j) {
            mon.jf += flux_edge_factor(j, mon.nyf1, g_sym_y) * (g_sym_y && j == 1 ? 0.5 : 1.0) * wHx[I(i)] * wEy[J(j)] * 0.5 * (h_Exeff_c(i,j,nf) * thrust::conj(h_Hyeff_c(i,j,nf))).real();
            mon.jb -= flux_edge_factor(j, mon.nyf1, g_sym_y) * (g_sym_y && j == 1 ? 0.5 : 1.0) * wHx[I(i)] * wEy[J(j)] * 0.5 * (h_Exefb_c(i,j,nf) * thrust::conj(h_Hyefb_c(i,j,nf))).real();
        }
        for (i = 1; i <= mon.nxf1; ++i) for (j = 1; j <= mon.nyf; ++j) {
            mon.jf -= flux_edge_factor(i, mon.nxf1, g_sym_x) * wEx[I(i)] * wHy[J(j)] * 0.5 * (h_Eyeff_c(i,j,nf) * thrust::conj(h_Hxeff_c(i,j,nf))).real();
            mon.jb += flux_edge_factor(i, mon.nxf1, g_sym_x) * wEx[I(i)] * wHy[J(j)] * 0.5 * (h_Eyefb_c(i,j,nf) * thrust::conj(h_Hxefb_c(i,j,nf))).real();
        }
        for (k = 1; k <= mon.nzf; ++k) for (j = 1; j <= mon.nyf1; ++j) {
            mon.jr -= flux_edge_factor(j, mon.nyf1, g_sym_y) * (g_sym_y && j == 1 ? 0.5 : 1.0) * wHz[K(k)] * wEy[J(j)] * 0.5 * (h_Ezefr_c(k,j,nf) * thrust::conj(h_Hyefr_c(k,j,nf))).real();
            if (!g_sym_x) mon.jl += flux_edge_factor(j, mon.nyf1, g_sym_y) * (g_sym_y && j == 1 ? 0.5 : 1.0) * wHz[K(k)] * wEy[J(j)] * 0.5 * (h_Ezefl_c(k,j,nf) * thrust::conj(h_Hyefl_c(k,j,nf))).real();
        }
        for (k = 1; k <= mon.nzf1; ++k) for (j = 1; j <= mon.nyf; ++j) {
            mon.jr += flux_edge_factor(k, mon.nzf1, false) * wEz[K(k)] * wHy[J(j)] * 0.5 * (h_Eyefr_c(k,j,nf) * thrust::conj(h_Hzefr_c(k,j,nf))).real();
            if (!g_sym_x) mon.jl -= flux_edge_factor(k, mon.nzf1, false) * wEz[K(k)] * wHy[J(j)] * 0.5 * (h_Eyefl_c(k,j,nf) * thrust::conj(h_Hzefl_c(k,j,nf))).real();
        }
        for (i = 1; i <= mon.nxf; ++i) for (k = 1; k <= mon.nzf1; ++k) {
            mon.ju -= flux_edge_factor(k, mon.nzf1, false) * wHx[I(i)] * wEz[K(k)] * 0.5 * (h_Exefu_c(i,k,nf) * thrust::conj(h_Hzefu_c(i,k,nf))).real();
            if (!g_sym_y) mon.jd += flux_edge_factor(k, mon.nzf1, false) * wHx[I(i)] * wEz[K(k)] * 0.5 * (h_Exefd_c(i,k,nf) * thrust::conj(h_Hzefd_c(i,k,nf))).real();
        }
        for (i = 1; i <= mon.nxf1; ++i) for (k = 1; k <= mon.nzf; ++k) {
            mon.ju += flux_edge_factor(i, mon.nxf1, g_sym_x) * wEx[I(i)] * wHz[K(k)] * 0.5 * (h_Ezefu_c(i,k,nf) * thrust::conj(h_Hxefu_c(i,k,nf))).real();
            if (!g_sym_y) mon.jd -= flux_edge_factor(i, mon.nxf1, g_sym_x) * wEx[I(i)] * wHz[K(k)] * 0.5 * (h_Ezefd_c(i,k,nf) * thrust::conj(h_Hxefd_c(i,k,nf))).real();
        }
        mon.ABSX[nf] = -(mon.jf + mon.jb + mon.jr + mon.jl + mon.ju + mon.jd) / ((eta * src.sn_amp2 / 2.0) * (pi * radius * radius));
        if (g_sym_x) mon.ABSX[nf] *= 2.0;   // mirror-image half (x symmetry plane)
        if (g_sym_y) mon.ABSX[nf] *= 2.0;   // mirror-image half (y symmetry plane)
        mon.SCA[nf] = mon.EXT[nf] - mon.ABSX[nf];
    }

    // Graded grid only: the ramps' own reflection, measured by the flux box. The incident line is graded like the 3D
    // grid, so the incident field itself carries the (small) reflection of the ramps; at the low-z flux face (coarse,
    // upstream of the ramps) it is split into forward and backward waves with the exact impedance of the coarse Yee
    // lattice at a node, E / (eta H_avg) = 1 / cos(beta dz / 2) with sin(beta dz / 2) = W dz / (2 c),
    // W = (2 / dt) sin(w dt / 2) (H_avg: the two-cell average of the flux box, after the half-step phase correction):
    //     a = (E + eta H_avg / cos) / 2,  b = (E - eta H_avg / cos) / 2,  R = |b|^2 / |a|^2.
    // The high-z face (downstream, only the line's far end can reflect there) gives the floor of the measurement.
    // Written to nu_ramp_reflection.dat (lambda_nm R_low_face R_high_face); tools/graded_open.py predicts R exactly.
    if (grid.graded && !nu_inner_env() && halfstep_phase_scale() == 1.0) {   // inner layout: the incident never crosses a ramp
        std::FILE* fr = std::fopen("nu_ramp_reflection.dat", "w");
        if (fr) {
            std::fprintf(fr, "# lambda_nm  R_low_face (ramps' reflection)  R_high_face (floor)   coarse dz %.17g m, dt %.17g s\n", grid.dz, grid.dt);
            double rmax = 0.0, fmax = 0.0;
            for (nf = 1; nf <= mon.nfreq; ++nf) {
                const double w = 2.0 * (double)pi * (double)c / (mon.lambda_nm[nf] * 1.0e-9);
                const double W = (2.0 / grid.dt) * std::sin(0.5 * w * grid.dt);
                const double s_ = W * grid.dz / (2.0 * (double)c), co = std::sqrt(1.0 - s_ * s_);
                auto refl = [&](fdtd::cacc_t E, fdtd::cacc_t H) {
                    const double er = (double)E.real(), ei = (double)E.imag(), g = eta / co;
                    const double hr = g * (double)H.real(), hi = g * (double)H.imag();
                    const double na = 0.25 * ((er + hr) * (er + hr) + (ei + hi) * (ei + hi));
                    const double nb = 0.25 * ((er - hr) * (er - hr) + (ei - hi) * (ei - hi));
                    return na > 0.0 ? nb / na : 0.0;
                };
                const double rl = refl(mon.Exincefb_c[nf], mon.Hyincefb_c[nf]), rh = refl(mon.Exinceff_c[nf], mon.Hyinceff_c[nf]);
                rmax = std::max(rmax, rl); fmax = std::max(fmax, rh);
                std::fprintf(fr, "%.10e %.10e %.10e\n", mon.lambda_nm[nf], rl, rh);
            }
            std::fclose(fr);
            std::printf("[NU] ramps' own reflection at the low-z flux face: max R %.4e (high-z face, the floor: %.4e) -> nu_ramp_reflection.dat\n", rmax, fmax);
        }
    }

    // DPW mode: EXT/ABS/SCA are recomputed with the incident field taken from the 1D lattice, sampled at exactly
    //   the positions (and with the same H averaging and half-step phase) as the flux box.
    //   EXT uses the scattered-field form  P_ext = -(1/2) Re oint (E_i x H_s* + E_s x H_i*) . n dA,
    //   E_s = E - E_i, H_s = H - H_i. Normalisation: I_inc = |E_i|^2 / (2 eta) at the domain centre;
    //   ABS is only renormalised from the incident-line intensity to I_inc.
    //   inc(cc, I, J, K): incident DFT of component cc (dpw slots EX, EZ, EY, HX, HZ, HY) at cell (I, J, K) =
    //   (x, z, y) indices; OFF holds the doubled-coordinate offsets in the same (x, z, y) order. The f/b faces
    //   are at z = NZ-NT+1 / NT, r/l at x = NY-NT+1 / NT, u/d at y = NX-NT+1 / NT (NY = Nx, NX = Ny). The centre
    //   cell is (jc_, ic_, kc_) = (Nx/2, Nz/2, Ny/2). The letters J, K, NY, NX, jc_, ic_, kc_ do not match
    //   their axes.
    std::vector<fdtd::cacc_t> snc_dpw;
    if (g_dpw && g_dpw->phase) {
        dpw::Source& D = *g_dpw;
        const int NF = mon.nfreq; const size_t stride = (size_t)NF + 1;
        std::vector<std::vector<fdtd::cacc_t>> HA(6, std::vector<fdtd::cacc_t>((size_t)D.nP * stride));
        for (int cc = 0; cc < 6; ++cc)
            CUDA_CHECK(cudaMemcpy(HA[cc].data(), D.acc.a[cc], HA[cc].size() * sizeof(fdtd::cacc_t), cudaMemcpyDeviceToHost));
        static const int OFF[6][3] = {{1,0,0},{0,1,0},{0,0,1},{0,1,1},{1,0,1},{1,1,0}};
        const double s_hs = halfstep_phase_scale();
        snc_dpw.assign(stride, fdtd::cacc_t(0.0, 0.0));
        const int jc_ = grid.Nx / 2, ic_ = grid.Nz / 2, kc_ = grid.Ny / 2;
        std::printf("[DPW-O2] lambda_nm  EXT_normal_line  EXT_dpw  ABS_dpw  SCA_dpw  |E_i|^2\n");
        for (nf = 1; nf <= NF; ++nf) {
            const double w = 2.0 * (double)pi * (double)c / (mon.lambda_nm[nf] * 1.0e-9);
            const double th = 0.5 * s_hs * w * grid.dt;
            const fdtd::cacc_t hph(std::cos(th), std::sin(th));
            auto inc = [&](int cc, int I, int J, int K) -> fdtd::cacc_t {
                const long long P = (long long)D.m[0] * (2 * I + OFF[cc][0]) + (long long)D.m[1] * (2 * J + OFF[cc][1])
                                  + (long long)D.m[2] * (2 * K + OFF[cc][2]);
                const long long p = P - D.Pa;
                if (p < 0 || p >= D.nP) throw std::runtime_error("DPW finalize: P outside the accumulated range");
                const fdtd::cacc_t v = HA[cc][(size_t)p * stride + (size_t)nf];
                return cc >= 3 ? v * hph : v;
            };
            auto havg = [&](int cc, int I1, int J1, int K1, int I2, int J2, int K2) {
                return 0.5 * (inc(cc, I1, J1, K1) + inc(cc, I2, J2, K2)); };
            auto X = [&](fdtd::cacc_t Et, fdtd::cacc_t Ei, fdtd::cacc_t Ht, fdtd::cacc_t Hi) {
                return (Ei * thrust::conj(Ht - Hi) + (Et - Ei) * thrust::conj(Hi)).real(); };
            double e2 = 0; for (int cc = 0; cc < 3; ++cc) e2 += thrust::norm(inc(cc, jc_, ic_, kc_));
            if (e2 <= DBL_MIN) e2 = DBL_MIN;
            const double Iinc = e2 / (2.0 * eta);
            snc_dpw[nf] = fdtd::cacc_t(std::sqrt(e2) / eta, 0.0);   // so that eta*|snc|^2/2 == Iinc (QSCA2 report)
            // X(Et, Ei, Ht, Hi) = Re(Ei conj(Ht - Hi) + (Et - Ei) conj(Hi)) for one tangential pair
            const int T = mon.tff, NT = mon.ntff, NX = grid.Nx, NZ = grid.Nz, NY = grid.Ny;
            double sum = 0.0;
            for (i = 1; i <= mon.nxf; ++i) for (j = 1; j <= mon.nyf1; ++j) { const int I = i + T, K = j + T;
                sum += flux_edge_factor(j, mon.nyf1, false) * grid.dx * grid.dy * 0.5 * X(h_Exeff_c(i,j,nf), inc(0,I,NZ-NT+2,K), h_Hyeff_c(i,j,nf), havg(5,I,NZ-NT+2,K, I,NZ-NT+1,K));
                sum -= flux_edge_factor(j, mon.nyf1, false) * grid.dx * grid.dy * 0.5 * X(h_Exefb_c(i,j,nf), inc(0,I,NT,K),      h_Hyefb_c(i,j,nf), havg(5,I,NT-1,K, I,NT,K)); }
            for (i = 1; i <= mon.nxf1; ++i) for (j = 1; j <= mon.nyf; ++j) { const int I = i + T, K = j + T;
                sum -= flux_edge_factor(i, mon.nxf1, false) * grid.dx * grid.dy * 0.5 * X(h_Eyeff_c(i,j,nf), inc(2,I,NZ-NT+2,K), h_Hxeff_c(i,j,nf), havg(3,I,NZ-NT+2,K, I,NZ-NT+1,K));
                sum += flux_edge_factor(i, mon.nxf1, false) * grid.dx * grid.dy * 0.5 * X(h_Eyefb_c(i,j,nf), inc(2,I,NT,K),      h_Hxefb_c(i,j,nf), havg(3,I,NT,K, I,NT-1,K)); }
            for (k = 1; k <= mon.nzf; ++k) for (j = 1; j <= mon.nyf1; ++j) { const int J = k + T, K = j + T;
                sum -= flux_edge_factor(j, mon.nyf1, false) * grid.dz * grid.dy * 0.5 * X(h_Ezefr_c(k,j,nf), inc(1,NX-NT+2,J,K), h_Hyefr_c(k,j,nf), havg(5,NX-NT+2,J,K, NX-NT+1,J,K));
                sum += flux_edge_factor(j, mon.nyf1, false) * grid.dz * grid.dy * 0.5 * X(h_Ezefl_c(k,j,nf), inc(1,NT,J,K),      h_Hyefl_c(k,j,nf), havg(5,NT,J,K, NT-1,J,K)); }
            for (k = 1; k <= mon.nzf1; ++k) for (j = 1; j <= mon.nyf; ++j) { const int J = k + T, K = j + T;
                sum += flux_edge_factor(k, mon.nzf1, false) * grid.dz * grid.dy * 0.5 * X(h_Eyefr_c(k,j,nf), inc(2,NX-NT+2,J,K), h_Hzefr_c(k,j,nf), havg(4,NX-NT+2,J,K, NX-NT+1,J,K));
                sum -= flux_edge_factor(k, mon.nzf1, false) * grid.dz * grid.dy * 0.5 * X(h_Eyefl_c(k,j,nf), inc(2,NT,J,K),      h_Hzefl_c(k,j,nf), havg(4,NT,J,K, NT-1,J,K)); }
            for (i = 1; i <= mon.nxf; ++i) for (k = 1; k <= mon.nzf1; ++k) { const int I = i + T, J = k + T;
                sum -= flux_edge_factor(k, mon.nzf1, false) * grid.dx * grid.dz * 0.5 * X(h_Exefu_c(i,k,nf), inc(0,I,J,NY-NT+2), h_Hzefu_c(i,k,nf), havg(4,I,J,NY-NT+2, I,J,NY-NT+1));
                sum += flux_edge_factor(k, mon.nzf1, false) * grid.dx * grid.dz * 0.5 * X(h_Exefd_c(i,k,nf), inc(0,I,J,NT),      h_Hzefd_c(i,k,nf), havg(4,I,J,NT, I,J,NT-1)); }
            for (i = 1; i <= mon.nxf1; ++i) for (k = 1; k <= mon.nzf; ++k) { const int I = i + T, J = k + T;
                sum += flux_edge_factor(i, mon.nxf1, false) * grid.dx * grid.dz * 0.5 * X(h_Ezefu_c(i,k,nf), inc(1,I,J,NY-NT+2), h_Hxefu_c(i,k,nf), havg(3,I,J,NY-NT+2, I,J,NY-NT+1));
                sum -= flux_edge_factor(i, mon.nxf1, false) * grid.dx * grid.dz * 0.5 * X(h_Ezefd_c(i,k,nf), inc(1,I,J,NT),      h_Hxefd_c(i,k,nf), havg(3,I,J,NT, I,J,NT-1)); }
            double sn2 = thrust::norm(mon.snc[nf]); if (sn2 <= DBL_MIN) sn2 = DBL_MIN;
            const double ext_line = mon.EXT[nf];
            mon.EXT[nf]  = -sum / (Iinc * (pi * radius * radius));
            mon.ABSX[nf] = mon.ABSX[nf] * ((eta * sn2 / 2.0) / Iinc);
            mon.SCA[nf]  = mon.EXT[nf] - mon.ABSX[nf];
            std::printf("[DPW-O2] %9.3f  %.6e  %.6e  %.6e  %.6e  %.6e\n", mon.lambda_nm[nf], ext_line, mon.EXT[nf], mon.ABSX[nf], mon.SCA[nf], e2);
        }
        std::fflush(stdout);
    }

    // Independent Qsca from the outer box. It is only a stdout table; the .dat columns are unchanged (changing
    // them would invalidate every golden file). In DPW mode the DPW incident amplitude is used.
    FaceGeom fgeo;
    fgeo.graded = grid.graded;
    fgeo.wHx = grid.xax.dH.data(); fgeo.wEx = grid.xax.dE.data(); fgeo.wHy = grid.yax.dH.data(); fgeo.wEy = grid.yax.dE.data();
    fgeo.wHz = grid.zax.dH.data(); fgeo.wEz = grid.zax.dE.data();
    if (grid.graded) { fgeo.pHx = grid.pHx.data(); fgeo.pEx = grid.pEx.data(); fgeo.pHy = grid.pHy.data(); fgeo.pEy = grid.pEy.data();
                       fgeo.pHz = grid.pHz.data(); fgeo.pEz = grid.pEz.data(); }
    monitors.sca2.report(grid.dx, grid.dz, grid.dy, fgeo, eta, snc_dpw.empty() ? mon.snc : snc_dpw.data(), pi, radius,
                         mon.lambda_nm, mon.SCA,
                         halfstep_phase_scale(), grid.dt, (double)c);   // the outer box applies the half-step phase

    // -----------------------------------------------------------------------
    // Volume DFT monitor checks (C4). hx, hz, hy hold the Ex, Ez, Ey DFTs, cells ordered i (x) slowest and
    // j (y) fastest; region.i0/k0/j0 and ni/nk/nj are the x/z/y start and extent.
    // -----------------------------------------------------------------------
    if (monitors.volume.enabled) {
        VolumeDftMonitor& V = monitors.volume;
        const size_t nc = V.cells();
        const size_t nelem = nc * (size_t)(mon.nfreq + 1);
        std::vector<fdtd::cacc_t> hx(nelem), hz(nelem), hy(nelem);
        CUDA_CHECK(cudaMemcpy(hx.data(), V.bufEx.data(), nelem * sizeof(fdtd::cacc_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hz.data(), V.bufEz.data(), nelem * sizeof(fdtd::cacc_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hy.data(), V.bufEy.data(), nelem * sizeof(fdtd::cacc_t), cudaMemcpyDeviceToHost));

        if (V.region.is_surface()) {
            // --- Check A: a single-layer surface region on the front (high-z) flux face must be bit-identical to
            //     Exeff_c (the printed label says Eyeff_c) ---
            size_t nsame = 0, ntot = 0;
            double worst = 0.0;
            for (int i = 1; i <= mon.nxf; ++i) for (int j = 1; j <= mon.nyf1; ++j) for (nf = 1; nf <= mon.nfreq; ++nf) {
                const size_t cc = (size_t)(i - 1) * (size_t)V.region.nj() + (size_t)(j - 1);
                const fdtd::cacc_t a = hx[cc * (size_t)(mon.nfreq + 1) + (size_t)nf];
                const fdtd::cacc_t b = h_Exeff_c(i, j, nf);
                ++ntot;
                if (a.real() == b.real() && a.imag() == b.imag()) ++nsame;
                const double den = thrust::abs(b);
                const double d = thrust::abs(a - b) / (den > 0.0 ? den : 1.0);
                if (d > worst) worst = d;
            }
            std::printf("[C4/A] volume monitor (surface) vs Exeff_c: %zu/%zu bitwise identical, max relative difference %.3e\n",
                        nsame, ntot, worst);
            std::printf("[C4/A] %s\n", (nsame == ntot) ? "PASS bitwise identical" : "FAIL not identical");
        } else {
            // --- Check B: absorbed power from the volume integral vs the flux-box ABSX ---
            // eps'' = wp^2 * gamma / (w * (w^2 + gamma^2))  (optics convention e^{-iwt}, loss positive) for the
            // single-pole Drude; for a pole-residue material the loss of the loaded pole set (src/dispersion_loss.hpp,
            // item B8). FDTD_VOLMON_BUG_EPS2 (reverse-test hook, never set in production) keeps the Drude formula with
            // the built-in constants for a pole-residue material: the silently wrong number the old guard prevented.
            const bool vm_pr = g_matjson_pole_residue && !std::getenv("FDTD_VOLMON_BUG_EPS2");
            if (g_matjson_pole_residue)
                std::printf("[C4/B] eps'' from %s\n", vm_pr ? "the loaded pole set (pole-residue)"
                                                         : "*** TOOTH: the built-in Drude formula (FDTD_VOLMON_BUG_EPS2) ***");
            //
            // The metric must be well conditioned. A pointwise relative difference is meaningless where Qabs is
            // near zero (or slightly negative from noise): the denominator is at the noise floor. So the metrics
            // are scaled by the peak:
            //   peak      both values and their relative difference at the resonance (where absorption matters)
            //   max_dev   max|Qvol - Qflux| / max(Qflux)      global, well conditioned
            //   integral  ratio of the two curves integrated over wavelength (total absorption, insensitive to noise)
            const double dV = grid.dx * grid.dz * grid.dy;
            // Audit D: FDTD_VOLMON_DISCRETE=1 uses the exact discrete absorbed power of the centred-Q (Tustin) update,
            //   P = 0.5 W eps0 Im eps_c(w^) sum |E|^2 dV,  W = (2/dt) sin(w dt/2),  w^ = (2/dt) tan(w dt/2),
            // (the lattice's own loss; the continuous w eps''(w) is high by about 7 (w dt/2)^2 / 6 for a Drude metal).
            // Unset: the continuous formula below, bit-identical to before.
            // Default since job 445: discrete; FDTD_VOLMON_DISCRETE=0 is the legacy continuous formula, bit for bit.
            const bool vm_disc = !(std::getenv("FDTD_VOLMON_DISCRETE") && std::atoi(std::getenv("FDTD_VOLMON_DISCRETE")) == 0);
            std::printf("[C4/B] %s\n", vm_disc ? "W * Im eps_c(w^): exact discrete absorbed power (default; FDTD_VOLMON_DISCRETE=0 = legacy)"
                                             : "FDTD_VOLMON_DISCRETE=0: legacy continuous w eps''(w)");
            std::vector<double> Qvol((size_t)mon.nfreq + 1, 0.0);
            for (nf = 1; nf <= mon.nfreq; ++nf) {
                const double w0 = mon.omega[nf];
                const double w = vm_disc ? (2.0 / grid.dt) * std::tan(0.5 * w0 * grid.dt) : w0;          // argument of eps
                const double wpre = vm_disc ? (2.0 / grid.dt) * std::sin(0.5 * w0 * grid.dt) : w0;       // prefactor
                const double eps2 = vm_pr
                    ? fdtd::cq_loss_eps2(mats.cq_np, mats.cq_pa_re, mats.cq_pa_im, mats.cq_pc_re, mats.cq_pc_im, w)
                    : mats.wp * mats.wp * mats.rd / (w * (w * w + mats.rd * mats.rd));
                double sum2 = 0.0;
                for (size_t cc = 0; cc < nc; ++cc) {
                    const size_t id = cc * (size_t)(mon.nfreq + 1) + (size_t)nf;
                    sum2 += thrust::norm(hx[id]) + thrust::norm(hz[id]) + thrust::norm(hy[id]);
                }
                double sn2 = (mon.snc[nf] * thrust::conj(mon.snc[nf])).real();
                if (sn2 <= DBL_MIN) sn2 = DBL_MIN;
                Qvol[nf] = 0.5 * wpre * epso * eps2 * sum2 * dV
                           / ((eta * sn2 / 2.0) * (pi * radius * radius));
            }
            int    nf_pk = 1;
            double pk    = 0.0;
            for (nf = 1; nf <= mon.nfreq; ++nf) if (mon.ABSX[nf] > pk) { pk = mon.ABSX[nf]; nf_pk = nf; }
            double maxdev = 0.0; double wl_dev = 0.0;
            double I_f = 0.0, I_v = 0.0;
            for (nf = 1; nf <= mon.nfreq; ++nf) {
                const double d = std::fabs(Qvol[nf] - mon.ABSX[nf]);
                if (d > maxdev) { maxdev = d; wl_dev = mon.lambda_nm[nf]; }
                if (nf > 1) {
                    const double h = std::fabs(mon.lambda_nm[nf] - mon.lambda_nm[nf-1]);
                    I_f += 0.5 * h * (mon.ABSX[nf] + mon.ABSX[nf-1]);
                    I_v += 0.5 * h * (Qvol[nf] + Qvol[nf-1]);
                }
            }
            std::printf("# lambda_nm  Qabs_flux  Qabs_volume\n");
            for (nf = 1; nf <= mon.nfreq; ++nf)
                std::printf("%12.4f %14.8e %14.8e\n", mon.lambda_nm[nf], mon.ABSX[nf], Qvol[nf]);
            std::printf("[C4/B] grid.dx=%.3f nm  cells=%zu\n", grid.dx * 1e9, nc);
            std::printf("[C4/B] peak      lambda=%.2f nm  flux=%.6f  volume=%.6f  rel=%+.3f%%\n",
                        mon.lambda_nm[nf_pk], mon.ABSX[nf_pk], Qvol[nf_pk],
                        100.0 * (Qvol[nf_pk] - mon.ABSX[nf_pk]) / mon.ABSX[nf_pk]);
            std::printf("[C4/B] max_dev   %.6f = %.3f%% of peak  @ %.2f nm\n",
                        maxdev, 100.0 * maxdev / pk, wl_dev);
            std::printf("[C4/B] integral  flux=%.6e  volume=%.6e  ratio=%.6f\n", I_f, I_v,
                        (I_f != 0.0) ? I_v / I_f : 0.0);

            // ===============================================================
            // Spatial distribution of the absorbed power (off by default)
            //
            // Switch: FDTD_VOLMON_SHELL (together with FDTD_VOLMON=vol). When unset, none of the floating-point
            // work below is done, so the default path is bit-identical.
            // ===============================================================
            if (std::getenv("FDTD_VOLMON_SHELL")) {
                const int ni = V.region.ni(), nk = V.region.nk(), nj = V.region.nj();
                // The material maps are device pointers after promotion: copy them to the host first.
                // mx, mz, my hold the Ex, Ez, Ey maps; their sizes are nmy, nmz, nmx (size names do not match).
                const size_t nmy = ((size_t)grid.Nx + 1u) * ((size_t)(grid.Nz + 1) + 1u) * ((size_t)(grid.Ny + 1) + 1u);
                const size_t nmz = ((size_t)(grid.Nx + 1) + 1u) * ((size_t)grid.Nz + 1u) * ((size_t)(grid.Ny + 1) + 1u);
                const size_t nmx = ((size_t)(grid.Nx + 1) + 1u) * ((size_t)(grid.Nz + 1) + 1u) * ((size_t)grid.Ny + 1u);
                std::vector<unsigned char> mx(nmy), mz(nmz), my(nmx);
                // MG1b: assembled from the slabs' local maps (each slab's x planes i0 .. i0+Nx_d(+1) go to the same global
                // planes; the overlapping ghost planes carry the same ids). One slab: the whole map, as before.
                for (const VolumeDftMonitor::Dom& VD : V.dom) {
                    const size_t px = nmy / ((size_t)grid.Nx + 1u), pz = nmz / ((size_t)grid.Nx + 2u), py = nmx / ((size_t)grid.Nx + 2u);
                    CUDA_CHECK(cudaMemcpy(mx.data() + (size_t)VD.i0 * px, VD.matEx, ((size_t)VD.Nxd + 1u) * px, cudaMemcpyDefault));
                    CUDA_CHECK(cudaMemcpy(mz.data() + (size_t)VD.i0 * pz, VD.matEz, ((size_t)VD.Nxd + 2u) * pz, cudaMemcpyDefault));
                    CUDA_CHECK(cudaMemcpy(my.data() + (size_t)VD.i0 * py, VD.matEy, ((size_t)VD.Nxd + 2u) * py, cudaMemcpyDefault));
                }
                const unsigned char* MM[3] = { mx.data(), mz.data(), my.data() };
                const fdtd::Shape3  SS[3] = { V.dom[0].sMatEx, V.dom[0].sMatEz, V.dom[0].sMatEy };   // shapes do not depend on Nx
                const std::vector<fdtd::cacc_t>* HH[3] = { &hx, &hz, &hy };
                // Half-cell offset of each component (Ex, Ez, Ey) along x (OY), z (OZ) and y (OX), matching the
                // sampling of MaterialGrid::fill (OY and OX do not match their axes)
                const double OY[3] = {0.5, 0.0, 0.0}, OZ[3] = {0.0, 0.5, 0.0}, OX[3] = {0.0, 0.0, 0.5};
                // Largest valid i (JMAX), k (KMAX), j (IMAX) of each component, matching MaterialGrid::allocate.
                // Out of range counts as not Drude, so such a cell is classified as interface: the conservative side.
                const int JMAX[3] = { grid.Nx, grid.Nx + 1, grid.Nx + 1 };
                const int KMAX[3] = { grid.Nz + 1, grid.Nz, grid.Nz + 1 };
                const int IMAX[3] = { grid.Ny + 1, grid.Ny + 1, grid.Ny };
                auto isD = [&](int cmp, int i, int k, int j) -> bool {
                    if (i < 0 || k < 0 || j < 0) return false;
                    if (i > JMAX[cmp] || k > KMAX[cmp] || j > IMAX[cmp]) return false;
                    return mats.h_mat_is_drude[MM[cmp][SS[cmp].index(i, k, j)]] != 0u;
                };
                // ---- classification + centroid (the centre comes from the Drude cells, not from the parameters) ----
                std::vector<unsigned char> cls((size_t)3 * (size_t)nc, 0u);   // 0 none, 1 interior, 2 interface
                double cx = 0.0, cz = 0.0, cy = 0.0; long nact = 0, nbnd = 0;
                for (int cmp = 0; cmp < 3; ++cmp)
                for (size_t cc = 0; cc < (size_t)nc; ++cc) {
                    const int jj = (int)(cc % (size_t)nj);
                    const int kk = (int)((cc / (size_t)nj) % (size_t)nk);
                    const int ii = (int)(cc / ((size_t)nj * (size_t)nk));
                    const int i = V.region.i0 + ii, k = V.region.k0 + kk, j = V.region.j0 + jj;
                    if (!isD(cmp, i, k, j)) continue;
                    const bool bnd = !(isD(cmp,i+1,k,j) && isD(cmp,i-1,k,j) &&
                                       isD(cmp,i,k+1,j) && isD(cmp,i,k-1,j) &&
                                       isD(cmp,i,k,j+1) && isD(cmp,i,k,j-1));
                    cls[(size_t)cmp * (size_t)nc + cc] = bnd ? 2u : 1u;
                    ++nact; if (bnd) ++nbnd;
                    cx += (double)i + OY[cmp]; cz += (double)k + OZ[cmp]; cy += (double)j + OX[cmp];
                }
                if (nact == 0) {
                    std::printf("[C4/S] no active Drude cells in the region - this diagnostic does not apply, skipping.\n");
                } else {
                cx /= (double)nact; cz /= (double)nact; cy /= (double)nact;
                std::printf("[C4/S] active Drude cells %ld (all three components), interface cells %ld = %.4f%%\n",
                            nact, nbnd, 100.0 * (double)nbnd / (double)nact);
                std::printf("[C4/S] centroid (x, z, y) = (%.4f, %.4f, %.4f)   check: ic=(Nx+2)/2 = %.4f\n",
                            cx, cz, cy, ((double)grid.Nx + 2.0) / 2.0);
                // ---- per frequency: interface vs interior share of sum |E|^2 ----
                std::printf("# VOLSHELL  lambda_nm  Qabs_vol  frac_boundary  frac_interior\n");
                for (nf = 1; nf <= mon.nfreq; ++nf) {
                    double sb = 0.0, si = 0.0;
                    for (int cmp = 0; cmp < 3; ++cmp)
                    for (size_t cc = 0; cc < (size_t)nc; ++cc) {
                        const unsigned char cl = cls[(size_t)cmp * (size_t)nc + cc];
                        if (!cl) continue;
                        const double e2 = thrust::norm((*HH[cmp])[cc * (size_t)(mon.nfreq + 1) + (size_t)nf]);
                        if (cl == 2u) sb += e2; else si += e2;
                    }
                    const double tt = sb + si;
                    std::printf("%12.4f %14.8e %14.8e %14.8e\n", mon.lambda_nm[nf], Qvol[nf],
                                (tt > 0.0) ? sb / tt : 0.0, (tt > 0.0) ? si / tt : 0.0);
                }
                // ---- radial profile at the peak frequency (bin = 0.5 cell) ----
                const double BW = 0.5;
                const int NBIN = (int)(((double)(ni > nk ? ni : nk) * 0.5) / BW) + 4;
                std::vector<double> se2((size_t)NBIN, 0.0); std::vector<long> scn((size_t)NBIN, 0);
                for (int cmp = 0; cmp < 3; ++cmp)
                for (size_t cc = 0; cc < (size_t)nc; ++cc) {
                    if (!cls[(size_t)cmp * (size_t)nc + cc]) continue;
                    const int jj = (int)(cc % (size_t)nj);
                    const int kk = (int)((cc / (size_t)nj) % (size_t)nk);
                    const int ii = (int)(cc / ((size_t)nj * (size_t)nk));
                    const double ay = (double)(V.region.i0 + ii) + OY[cmp] - cx;
                    const double az = (double)(V.region.k0 + kk) + OZ[cmp] - cz;
                    const double ax = (double)(V.region.j0 + jj) + OX[cmp] - cy;
                    const int b = (int)(std::sqrt(ay*ay + az*az + ax*ax) / BW);
                    if (b < 0 || b >= NBIN) continue;
                    se2[(size_t)b] += thrust::norm((*HH[cmp])[cc * (size_t)(mon.nfreq + 1) + (size_t)nf_pk]);
                    ++scn[(size_t)b];
                }
                std::printf("# VOLSHELL_RADIAL  lambda=%.4f nm  (bin=%.2f cell)\n", mon.lambda_nm[nf_pk], BW);
                std::printf("# r_cell_mid  n_cells  sum_E2  mean_E2_per_cell\n");
                for (int b = 0; b < NBIN; ++b) {
                    if (scn[(size_t)b] == 0) continue;
                    std::printf("%10.3f %9ld %16.8e %16.8e\n", ((double)b + 0.5) * BW,
                                scn[(size_t)b], se2[(size_t)b], se2[(size_t)b] / (double)scn[(size_t)b]);
                }
                }
                std::fflush(stdout);
            }
        }
    }
}

// ===========================================================================
// Boundary::build: CPML on all six faces.
//
// Builds the graded CPML profiles for every face: sigma and kappa polynomial of order m = 3 (maximum at the
// outer edge, zero / one at the interface), alpha linear (ma = 1) from 0 at the outer edge to alpha_max at
// the interface; sigma_max is 0.75 of the usual optimum 0.8 (m+1) / (d eta). E points use integer cells
// 1..nPML, H points the half cells 1..nPML-1. From these come the recursive-convolution coefficients
//     b = exp(-(sigma/kappa + alpha) dt / eps0),   c = sigma (b - 1) / (sigma + kappa alpha) / kappa
// and the stretched inverse spacings den_e* / den_h*. Also allocates the psi auxiliary arrays.
// Suffix _1 is the lo face, _2 the hi face.
// ===========================================================================
// ===========================================================================
// Boundary::place_faces: PML thickness (geom_pml_cells) and the thickness of each of the six faces from the
// BoundaryPolicy. Host only, no allocation; build() and the geometry audit both call it.
// ===========================================================================
void Boundary::place_faces() {
    Boundary& bnd = *this;
    bnd.PML_thickness = geom_pml_cells();
    // Per-face thickness comes from the BoundaryPolicy. All six faces are CPML, so each thickness is
    // PML_thickness, except that a mirror-symmetry plane replaces the CPML on its face.
#ifdef FDTD_U2_BUG_FACE
    // Test hook for a reverse test; never defined in production. Marks the z-lo face (fdtd::ZLO) as a kind
    // that is not implemented, so the check below must refuse loudly instead of quietly producing a
    // plausible-looking answer.
    bnd.policy.face[fdtd::ZLO] = fdtd::FaceKind::Periodic;
#endif
    for (int f = 0; f < fdtd::NFACE; ++f) {
        if (bnd.policy.face[f] != fdtd::FaceKind::CPML) {
            // Only CPML is implemented: it is fused into the field kernels, and no kernel exists for the other
            // kinds. Letting one through would give wrong results.
            char buf[192];
            std::snprintf(buf, sizeof(buf),
                          "FATAL: boundary face %s has type %s - only CPML is implemented",
                          fdtd::face_name(f), fdtd::kind_name(bnd.policy.face[f]));
            std::fprintf(stderr, "%s\n", buf);
            throw std::runtime_error(buf);
        }
        // No CPML on x-lo with the x PEC plane (g_sym_x), nor on y-lo with the y PMC plane (g_sym_y).
        bnd.thickness(f) = ((g_sym_x && f == fdtd::XLO) || (g_sym_y && f == fdtd::YLO)) ? 0 : bnd.PML_thickness;
    }
}

void Boundary::build(Grid& grid, Materials& mats, Fields& fld, fdtd::coeff_t epso, fdtd::coeff_t muo) {
    Boundary& bnd = *this;   // alias used throughout the body
    int i, k, j, ii, kk, jj;
    int m, ma;
    double sig_x_max, sig_z_max, sig_y_max;
    double alpha_x_max, alpha_z_max, alpha_y_max;
    double kappa_x_max, kappa_z_max, kappa_y_max;
    m = 3; ma = 1; bnd.place_faces();
    sig_x_max = 0.75 * (0.8 * (double)(m + 1) / (grid.dx * std::sqrt((muo / epso) * mats.eps_bg)));
    sig_z_max = 0.75 * (0.8 * (double)(m + 1) / (grid.dz * std::sqrt((muo / epso) * mats.eps_bg)));
    sig_y_max = 0.75 * (0.8 * (double)(m + 1) / (grid.dy * std::sqrt((muo / epso) * mats.eps_bg)));
    alpha_x_max = 0.24; alpha_z_max = alpha_x_max; alpha_y_max = alpha_x_max;
    kappa_x_max = 15.0; kappa_z_max = 15.0; kappa_y_max = 15.0;
    // The per-face thicknesses were set by place_faces() above.

    bnd.buf_sige_x_PML_1 = fdtd::make_managed<double>((size_t)bnd.nxPML_1 + 1u); bnd.sige_x_PML_1 = bnd.buf_sige_x_PML_1.data(); bnd.buf_alphae_x_PML_1 = fdtd::make_managed<double>((size_t)bnd.nxPML_1 + 1u); bnd.alphae_x_PML_1 = bnd.buf_alphae_x_PML_1.data(); bnd.buf_kappae_x_PML_1 = fdtd::make_managed<double>((size_t)bnd.nxPML_1 + 1u); bnd.kappae_x_PML_1 = bnd.buf_kappae_x_PML_1.data(); bnd.buf_be_x_1 = fdtd::make_managed<fdtd::real_t>((size_t)bnd.nxPML_1 + 1u); bnd.be_x_1 = bnd.buf_be_x_1.data(); bnd.buf_ce_x_1 = fdtd::make_managed<fdtd::real_t>((size_t)bnd.nxPML_1 + 1u); bnd.ce_x_1 = bnd.buf_ce_x_1.data();
    bnd.buf_sigh_x_PML_1 = fdtd::make_managed<double>((size_t)(bnd.nxPML_1 - 1) + 1u); bnd.sigh_x_PML_1 = bnd.buf_sigh_x_PML_1.data(); bnd.buf_alphah_x_PML_1 = fdtd::make_managed<double>((size_t)(bnd.nxPML_1 - 1) + 1u); bnd.alphah_x_PML_1 = bnd.buf_alphah_x_PML_1.data(); bnd.buf_kappah_x_PML_1 = fdtd::make_managed<double>((size_t)(bnd.nxPML_1 - 1) + 1u); bnd.kappah_x_PML_1 = bnd.buf_kappah_x_PML_1.data(); bnd.buf_bh_x_1 = fdtd::make_managed<fdtd::real_t>((size_t)(bnd.nxPML_1 - 1) + 1u); bnd.bh_x_1 = bnd.buf_bh_x_1.data(); bnd.buf_ch_x_1 = fdtd::make_managed<fdtd::real_t>((size_t)(bnd.nxPML_1 - 1) + 1u); bnd.ch_x_1 = bnd.buf_ch_x_1.data();
    bnd.buf_sige_x_PML_2 = fdtd::make_managed<double>((size_t)bnd.nxPML_2 + 1u); bnd.sige_x_PML_2 = bnd.buf_sige_x_PML_2.data(); bnd.buf_alphae_x_PML_2 = fdtd::make_managed<double>((size_t)bnd.nxPML_2 + 1u); bnd.alphae_x_PML_2 = bnd.buf_alphae_x_PML_2.data(); bnd.buf_kappae_x_PML_2 = fdtd::make_managed<double>((size_t)bnd.nxPML_2 + 1u); bnd.kappae_x_PML_2 = bnd.buf_kappae_x_PML_2.data(); bnd.buf_be_x_2 = fdtd::make_managed<fdtd::real_t>((size_t)bnd.nxPML_2 + 1u); bnd.be_x_2 = bnd.buf_be_x_2.data(); bnd.buf_ce_x_2 = fdtd::make_managed<fdtd::real_t>((size_t)bnd.nxPML_2 + 1u); bnd.ce_x_2 = bnd.buf_ce_x_2.data();
    bnd.buf_sigh_x_PML_2 = fdtd::make_managed<double>((size_t)(bnd.nxPML_2 - 1) + 1u); bnd.sigh_x_PML_2 = bnd.buf_sigh_x_PML_2.data(); bnd.buf_alphah_x_PML_2 = fdtd::make_managed<double>((size_t)(bnd.nxPML_2 - 1) + 1u); bnd.alphah_x_PML_2 = bnd.buf_alphah_x_PML_2.data(); bnd.buf_kappah_x_PML_2 = fdtd::make_managed<double>((size_t)(bnd.nxPML_2 - 1) + 1u); bnd.kappah_x_PML_2 = bnd.buf_kappah_x_PML_2.data(); bnd.buf_bh_x_2 = fdtd::make_managed<fdtd::real_t>((size_t)(bnd.nxPML_2 - 1) + 1u); bnd.bh_x_2 = bnd.buf_bh_x_2.data(); bnd.buf_ch_x_2 = fdtd::make_managed<fdtd::real_t>((size_t)(bnd.nxPML_2 - 1) + 1u); bnd.ch_x_2 = bnd.buf_ch_x_2.data();
    bnd.buf_sige_z_PML_1 = fdtd::make_managed<double>((size_t)bnd.nzPML_1 + 1u); bnd.sige_z_PML_1 = bnd.buf_sige_z_PML_1.data(); bnd.buf_alphae_z_PML_1 = fdtd::make_managed<double>((size_t)bnd.nzPML_1 + 1u); bnd.alphae_z_PML_1 = bnd.buf_alphae_z_PML_1.data(); bnd.buf_kappae_z_PML_1 = fdtd::make_managed<double>((size_t)bnd.nzPML_1 + 1u); bnd.kappae_z_PML_1 = bnd.buf_kappae_z_PML_1.data(); bnd.buf_be_z_1 = fdtd::make_managed<fdtd::real_t>((size_t)bnd.nzPML_1 + 1u); bnd.be_z_1 = bnd.buf_be_z_1.data(); bnd.buf_ce_z_1 = fdtd::make_managed<fdtd::real_t>((size_t)bnd.nzPML_1 + 1u); bnd.ce_z_1 = bnd.buf_ce_z_1.data();
    bnd.buf_sigh_z_PML_1 = fdtd::make_managed<double>((size_t)(bnd.nzPML_1 - 1) + 1u); bnd.sigh_z_PML_1 = bnd.buf_sigh_z_PML_1.data(); bnd.buf_alphah_z_PML_1 = fdtd::make_managed<double>((size_t)(bnd.nzPML_1 - 1) + 1u); bnd.alphah_z_PML_1 = bnd.buf_alphah_z_PML_1.data(); bnd.buf_kappah_z_PML_1 = fdtd::make_managed<double>((size_t)(bnd.nzPML_1 - 1) + 1u); bnd.kappah_z_PML_1 = bnd.buf_kappah_z_PML_1.data(); bnd.buf_bh_z_1 = fdtd::make_managed<fdtd::real_t>((size_t)(bnd.nzPML_1 - 1) + 1u); bnd.bh_z_1 = bnd.buf_bh_z_1.data(); bnd.buf_ch_z_1 = fdtd::make_managed<fdtd::real_t>((size_t)(bnd.nzPML_1 - 1) + 1u); bnd.ch_z_1 = bnd.buf_ch_z_1.data();
    bnd.buf_sige_z_PML_2 = fdtd::make_managed<double>((size_t)bnd.nzPML_2 + 1u); bnd.sige_z_PML_2 = bnd.buf_sige_z_PML_2.data(); bnd.buf_alphae_z_PML_2 = fdtd::make_managed<double>((size_t)bnd.nzPML_2 + 1u); bnd.alphae_z_PML_2 = bnd.buf_alphae_z_PML_2.data(); bnd.buf_kappae_z_PML_2 = fdtd::make_managed<double>((size_t)bnd.nzPML_2 + 1u); bnd.kappae_z_PML_2 = bnd.buf_kappae_z_PML_2.data(); bnd.buf_be_z_2 = fdtd::make_managed<fdtd::real_t>((size_t)bnd.nzPML_2 + 1u); bnd.be_z_2 = bnd.buf_be_z_2.data(); bnd.buf_ce_z_2 = fdtd::make_managed<fdtd::real_t>((size_t)bnd.nzPML_2 + 1u); bnd.ce_z_2 = bnd.buf_ce_z_2.data();
    bnd.buf_sigh_z_PML_2 = fdtd::make_managed<double>((size_t)(bnd.nzPML_2 - 1) + 1u); bnd.sigh_z_PML_2 = bnd.buf_sigh_z_PML_2.data(); bnd.buf_alphah_z_PML_2 = fdtd::make_managed<double>((size_t)(bnd.nzPML_2 - 1) + 1u); bnd.alphah_z_PML_2 = bnd.buf_alphah_z_PML_2.data(); bnd.buf_kappah_z_PML_2 = fdtd::make_managed<double>((size_t)(bnd.nzPML_2 - 1) + 1u); bnd.kappah_z_PML_2 = bnd.buf_kappah_z_PML_2.data(); bnd.buf_bh_z_2 = fdtd::make_managed<fdtd::real_t>((size_t)(bnd.nzPML_2 - 1) + 1u); bnd.bh_z_2 = bnd.buf_bh_z_2.data(); bnd.buf_ch_z_2 = fdtd::make_managed<fdtd::real_t>((size_t)(bnd.nzPML_2 - 1) + 1u); bnd.ch_z_2 = bnd.buf_ch_z_2.data();
    bnd.buf_sige_y_PML_1 = fdtd::make_managed<double>((size_t)bnd.nyPML_1 + 1u); bnd.sige_y_PML_1 = bnd.buf_sige_y_PML_1.data(); bnd.buf_alphae_y_PML_1 = fdtd::make_managed<double>((size_t)bnd.nyPML_1 + 1u); bnd.alphae_y_PML_1 = bnd.buf_alphae_y_PML_1.data(); bnd.buf_kappae_y_PML_1 = fdtd::make_managed<double>((size_t)bnd.nyPML_1 + 1u); bnd.kappae_y_PML_1 = bnd.buf_kappae_y_PML_1.data(); bnd.buf_be_y_1 = fdtd::make_managed<fdtd::real_t>((size_t)bnd.nyPML_1 + 1u); bnd.be_y_1 = bnd.buf_be_y_1.data(); bnd.buf_ce_y_1 = fdtd::make_managed<fdtd::real_t>((size_t)bnd.nyPML_1 + 1u); bnd.ce_y_1 = bnd.buf_ce_y_1.data();
    bnd.buf_sigh_y_PML_1 = fdtd::make_managed<double>((size_t)(bnd.nyPML_1 - 1) + 1u); bnd.sigh_y_PML_1 = bnd.buf_sigh_y_PML_1.data(); bnd.buf_alphah_y_PML_1 = fdtd::make_managed<double>((size_t)(bnd.nyPML_1 - 1) + 1u); bnd.alphah_y_PML_1 = bnd.buf_alphah_y_PML_1.data(); bnd.buf_kappah_y_PML_1 = fdtd::make_managed<double>((size_t)(bnd.nyPML_1 - 1) + 1u); bnd.kappah_y_PML_1 = bnd.buf_kappah_y_PML_1.data(); bnd.buf_bh_y_1 = fdtd::make_managed<fdtd::real_t>((size_t)(bnd.nyPML_1 - 1) + 1u); bnd.bh_y_1 = bnd.buf_bh_y_1.data(); bnd.buf_ch_y_1 = fdtd::make_managed<fdtd::real_t>((size_t)(bnd.nyPML_1 - 1) + 1u); bnd.ch_y_1 = bnd.buf_ch_y_1.data();
    bnd.buf_sige_y_PML_2 = fdtd::make_managed<double>((size_t)bnd.nyPML_2 + 1u); bnd.sige_y_PML_2 = bnd.buf_sige_y_PML_2.data(); bnd.buf_alphae_y_PML_2 = fdtd::make_managed<double>((size_t)bnd.nyPML_2 + 1u); bnd.alphae_y_PML_2 = bnd.buf_alphae_y_PML_2.data(); bnd.buf_kappae_y_PML_2 = fdtd::make_managed<double>((size_t)bnd.nyPML_2 + 1u); bnd.kappae_y_PML_2 = bnd.buf_kappae_y_PML_2.data(); bnd.buf_be_y_2 = fdtd::make_managed<fdtd::real_t>((size_t)bnd.nyPML_2 + 1u); bnd.be_y_2 = bnd.buf_be_y_2.data(); bnd.buf_ce_y_2 = fdtd::make_managed<fdtd::real_t>((size_t)bnd.nyPML_2 + 1u); bnd.ce_y_2 = bnd.buf_ce_y_2.data();
    bnd.buf_sigh_y_PML_2 = fdtd::make_managed<double>((size_t)(bnd.nyPML_2 - 1) + 1u); bnd.sigh_y_PML_2 = bnd.buf_sigh_y_PML_2.data(); bnd.buf_alphah_y_PML_2 = fdtd::make_managed<double>((size_t)(bnd.nyPML_2 - 1) + 1u); bnd.alphah_y_PML_2 = bnd.buf_alphah_y_PML_2.data(); bnd.buf_kappah_y_PML_2 = fdtd::make_managed<double>((size_t)(bnd.nyPML_2 - 1) + 1u); bnd.kappah_y_PML_2 = bnd.buf_kappah_y_PML_2.data(); bnd.buf_bh_y_2 = fdtd::make_managed<fdtd::real_t>((size_t)(bnd.nyPML_2 - 1) + 1u); bnd.bh_y_2 = bnd.buf_bh_y_2.data(); bnd.buf_ch_y_2 = fdtd::make_managed<fdtd::real_t>((size_t)(bnd.nyPML_2 - 1) + 1u); bnd.ch_y_2 = bnd.buf_ch_y_2.data();
    bnd.buf_den_hx = fdtd::make_managed<fdtd::real_t>((size_t)grid.Nx + 1u); bnd.den_hx = bnd.buf_den_hx.data(); bnd.buf_den_hz = fdtd::make_managed<fdtd::real_t>((size_t)grid.Nz + 1u); bnd.den_hz = bnd.buf_den_hz.data(); bnd.buf_den_hy = fdtd::make_managed<fdtd::real_t>((size_t)grid.Ny + 1u); bnd.den_hy = bnd.buf_den_hy.data(); bnd.buf_den_ex = fdtd::make_managed<fdtd::real_t>((size_t)grid.Nx + 1u); bnd.den_ex = bnd.buf_den_ex.data(); bnd.buf_den_ez = fdtd::make_managed<fdtd::real_t>((size_t)grid.Nz + 1u); bnd.den_ez = bnd.buf_den_ez.data(); bnd.buf_den_ey = fdtd::make_managed<fdtd::real_t>((size_t)grid.Ny + 1u); bnd.den_ey = bnd.buf_den_ey.data();

    // Profiles and coefficients, x faces first: E points at integer cells, H points at half cells.
    // ce is set to 0 where sigma and alpha both vanish, which would otherwise give 0/0.
    for (i = 1; i <= bnd.nxPML_1; ++i) {
        bnd.sige_x_PML_1[i] = sig_x_max * std::pow((double)(bnd.nxPML_1 - i) / (double)(bnd.nxPML_1 - 1), m);
        bnd.alphae_x_PML_1[i] = alpha_x_max * std::pow((double)(i - 1) / (double)(bnd.nxPML_1 - 1), ma);
        bnd.kappae_x_PML_1[i] = 1.0 + (kappa_x_max - 1.0) * std::pow((double)(bnd.nxPML_1 - i) / (double)(bnd.nxPML_1 - 1), m);
        bnd.be_x_1[i] = std::exp(-(bnd.sige_x_PML_1[i] / bnd.kappae_x_PML_1[i] + bnd.alphae_x_PML_1[i]) * grid.dt / epso);
        bnd.ce_x_1[i] = ((bnd.sige_x_PML_1[i] == 0.0) && (bnd.alphae_x_PML_1[i] == 0.0) && (i == bnd.nxPML_1)) ? 0.0 :
            bnd.sige_x_PML_1[i] * (bnd.be_x_1[i] - 1.0) / (bnd.sige_x_PML_1[i] + bnd.kappae_x_PML_1[i] * bnd.alphae_x_PML_1[i]) / bnd.kappae_x_PML_1[i];
    }
    for (i = 1; i <= bnd.nxPML_1 - 1; ++i) {
        bnd.sigh_x_PML_1[i] = sig_x_max * std::pow((double)(bnd.nxPML_1 - i) - 0.5, m) / std::pow((double)(bnd.nxPML_1 - 1), m);
        bnd.alphah_x_PML_1[i] = alpha_x_max * std::pow(((double)i - 0.5) / (double)(bnd.nxPML_1 - 1), ma);
        bnd.kappah_x_PML_1[i] = 1.0 + (kappa_x_max - 1.0) * std::pow(((double)(bnd.nxPML_1 - i) - 0.5) / (double)(bnd.nxPML_1 - 1), m);
        bnd.bh_x_1[i] = std::exp(-(bnd.sigh_x_PML_1[i] / bnd.kappah_x_PML_1[i] + bnd.alphah_x_PML_1[i]) * grid.dt / epso);
        bnd.ch_x_1[i] = bnd.sigh_x_PML_1[i] * (bnd.bh_x_1[i] - 1.0) / (bnd.sigh_x_PML_1[i] + bnd.kappah_x_PML_1[i] * bnd.alphah_x_PML_1[i]) / bnd.kappah_x_PML_1[i];
    }
    for (i = 1; i <= bnd.nxPML_2; ++i) {
        bnd.sige_x_PML_2[i] = sig_x_max * std::pow((double)(bnd.nxPML_2 - i) / (double)(bnd.nxPML_2 - 1), m);
        bnd.alphae_x_PML_2[i] = alpha_x_max * std::pow((double)(i - 1) / (double)(bnd.nxPML_2 - 1), ma);
        bnd.kappae_x_PML_2[i] = 1.0 + (kappa_x_max - 1.0) * std::pow((double)(bnd.nxPML_2 - i) / (double)(bnd.nxPML_2 - 1), m);
        bnd.be_x_2[i] = std::exp(-(bnd.sige_x_PML_2[i] / bnd.kappae_x_PML_2[i] + bnd.alphae_x_PML_2[i]) * grid.dt / epso);
        bnd.ce_x_2[i] = ((bnd.sige_x_PML_2[i] == 0.0) && (bnd.alphae_x_PML_2[i] == 0.0) && (i == bnd.nxPML_2)) ? 0.0 :
            bnd.sige_x_PML_2[i] * (bnd.be_x_2[i] - 1.0) / (bnd.sige_x_PML_2[i] + bnd.kappae_x_PML_2[i] * bnd.alphae_x_PML_2[i]) / bnd.kappae_x_PML_2[i];
    }
    for (i = 1; i <= bnd.nxPML_2 - 1; ++i) {
        bnd.sigh_x_PML_2[i] = sig_x_max * std::pow(((double)(bnd.nxPML_2 - i) - 0.5) / (double)(bnd.nxPML_2 - 1), m);
        bnd.alphah_x_PML_2[i] = alpha_x_max * std::pow(((double)i - 0.5) / (double)(bnd.nxPML_2 - 1), ma);
        bnd.kappah_x_PML_2[i] = 1.0 + (kappa_x_max - 1.0) * std::pow(((double)(bnd.nxPML_2 - i) - 0.5) / (double)(bnd.nxPML_2 - 1), m);
        bnd.bh_x_2[i] = std::exp(-(bnd.sigh_x_PML_2[i] / bnd.kappah_x_PML_2[i] + bnd.alphah_x_PML_2[i]) * grid.dt / epso);
        bnd.ch_x_2[i] = bnd.sigh_x_PML_2[i] * (bnd.bh_x_2[i] - 1.0) / (bnd.sigh_x_PML_2[i] + bnd.kappah_x_PML_2[i] * bnd.alphah_x_PML_2[i]) / bnd.kappah_x_PML_2[i];
    }
    // z and y faces (same formulas)
    for (k = 1; k <= bnd.nzPML_1; ++k) {
        bnd.sige_z_PML_1[k] = sig_z_max * std::pow((double)(bnd.nzPML_1 - k) / (double)(bnd.nzPML_1 - 1), m);
        bnd.alphae_z_PML_1[k] = alpha_z_max * std::pow((double)(k - 1) / (double)(bnd.nzPML_1 - 1), ma);
        bnd.kappae_z_PML_1[k] = 1.0 + (kappa_z_max - 1.0) * std::pow((double)(bnd.nzPML_1 - k) / (double)(bnd.nzPML_1 - 1), m);
        bnd.be_z_1[k] = std::exp(-(bnd.sige_z_PML_1[k] / bnd.kappae_z_PML_1[k] + bnd.alphae_z_PML_1[k]) * grid.dt / epso);
        bnd.ce_z_1[k] = ((bnd.sige_z_PML_1[k] == 0.0) && (bnd.alphae_z_PML_1[k] == 0.0) && (k == bnd.nzPML_1)) ? 0.0 :
            bnd.sige_z_PML_1[k] * (bnd.be_z_1[k] - 1.0) / (bnd.sige_z_PML_1[k] + bnd.kappae_z_PML_1[k] * bnd.alphae_z_PML_1[k]) / bnd.kappae_z_PML_1[k];
    }
    for (k = 1; k <= bnd.nzPML_1 - 1; ++k) {
        bnd.sigh_z_PML_1[k] = sig_z_max * std::pow(((double)(bnd.nzPML_1 - k) - 0.5) / (double)(bnd.nzPML_1 - 1), m);
        bnd.alphah_z_PML_1[k] = alpha_z_max * std::pow(((double)k - 0.5) / (double)(bnd.nzPML_1 - 1), ma);
        bnd.kappah_z_PML_1[k] = 1.0 + (kappa_z_max - 1.0) * std::pow(((double)(bnd.nzPML_1 - k) - 0.5) / (double)(bnd.nzPML_1 - 1), m);
        bnd.bh_z_1[k] = std::exp(-(bnd.sigh_z_PML_1[k] / bnd.kappah_z_PML_1[k] + bnd.alphah_z_PML_1[k]) * grid.dt / epso);
        bnd.ch_z_1[k] = bnd.sigh_z_PML_1[k] * (bnd.bh_z_1[k] - 1.0) / (bnd.sigh_z_PML_1[k] + bnd.kappah_z_PML_1[k] * bnd.alphah_z_PML_1[k]) / bnd.kappah_z_PML_1[k];
    }
    for (k = 1; k <= bnd.nzPML_2; ++k) {
        bnd.sige_z_PML_2[k] = sig_z_max * std::pow((double)(bnd.nzPML_2 - k) / (double)(bnd.nzPML_2 - 1), m);
        bnd.alphae_z_PML_2[k] = alpha_z_max * std::pow((double)(k - 1) / (double)(bnd.nzPML_2 - 1), ma);
        bnd.kappae_z_PML_2[k] = 1.0 + (kappa_z_max - 1.0) * std::pow((double)(bnd.nzPML_2 - k) / (double)(bnd.nzPML_2 - 1), m);
        bnd.be_z_2[k] = std::exp(-(bnd.sige_z_PML_2[k] / bnd.kappae_z_PML_2[k] + bnd.alphae_z_PML_2[k]) * grid.dt / epso);
        bnd.ce_z_2[k] = ((bnd.sige_z_PML_2[k] == 0.0) && (bnd.alphae_z_PML_2[k] == 0.0) && (k == bnd.nzPML_2)) ? 0.0 :
            bnd.sige_z_PML_2[k] * (bnd.be_z_2[k] - 1.0) / (bnd.sige_z_PML_2[k] + bnd.kappae_z_PML_2[k] * bnd.alphae_z_PML_2[k]) / bnd.kappae_z_PML_2[k];
    }
    for (k = 1; k <= bnd.nzPML_2 - 1; ++k) {
        bnd.sigh_z_PML_2[k] = sig_z_max * std::pow(((double)(bnd.nzPML_2 - k) - 0.5) / (double)(bnd.nzPML_2 - 1), m);
        bnd.alphah_z_PML_2[k] = alpha_z_max * std::pow(((double)k - 0.5) / (double)(bnd.nzPML_2 - 1), ma);
        bnd.kappah_z_PML_2[k] = 1.0 + (kappa_z_max - 1.0) * std::pow(((double)(bnd.nzPML_2 - k) - 0.5) / (double)(bnd.nzPML_2 - 1), m);
        bnd.bh_z_2[k] = std::exp(-(bnd.sigh_z_PML_2[k] / bnd.kappah_z_PML_2[k] + bnd.alphah_z_PML_2[k]) * grid.dt / epso);
        bnd.ch_z_2[k] = bnd.sigh_z_PML_2[k] * (bnd.bh_z_2[k] - 1.0) / (bnd.sigh_z_PML_2[k] + bnd.kappah_z_PML_2[k] * bnd.alphah_z_PML_2[k]) / bnd.kappah_z_PML_2[k];
    }
    for (j = 1; j <= bnd.nyPML_1; ++j) {
        bnd.sige_y_PML_1[j] = sig_y_max * std::pow((double)(bnd.nyPML_1 - j) / (double)(bnd.nyPML_1 - 1), m);
        bnd.alphae_y_PML_1[j] = alpha_y_max * std::pow((double)(j - 1) / (double)(bnd.nyPML_1 - 1), ma);
        bnd.kappae_y_PML_1[j] = 1.0 + (kappa_y_max - 1.0) * std::pow((double)(bnd.nyPML_1 - j) / (double)(bnd.nyPML_1 - 1), m);
        bnd.be_y_1[j] = std::exp(-(bnd.sige_y_PML_1[j] / bnd.kappae_y_PML_1[j] + bnd.alphae_y_PML_1[j]) * grid.dt / epso);
        bnd.ce_y_1[j] = ((bnd.sige_y_PML_1[j] == 0.0) && (bnd.alphae_y_PML_1[j] == 0.0) && (j == bnd.nyPML_1)) ? 0.0 :
            bnd.sige_y_PML_1[j] * (bnd.be_y_1[j] - 1.0) / (bnd.sige_y_PML_1[j] + bnd.kappae_y_PML_1[j] * bnd.alphae_y_PML_1[j]) / bnd.kappae_y_PML_1[j];
    }
    for (j = 1; j <= bnd.nyPML_1 - 1; ++j) {
        bnd.sigh_y_PML_1[j] = sig_y_max * std::pow(((double)(bnd.nyPML_1 - j) - 0.5) / (double)(bnd.nyPML_1 - 1), m);
        bnd.alphah_y_PML_1[j] = alpha_y_max * std::pow(((double)j - 0.5) / (double)(bnd.nyPML_1 - 1), ma);
        bnd.kappah_y_PML_1[j] = 1.0 + (kappa_y_max - 1.0) * std::pow(((double)(bnd.nyPML_1 - j) - 0.5) / (double)(bnd.nyPML_1 - 1), m);
        bnd.bh_y_1[j] = std::exp(-(bnd.sigh_y_PML_1[j] / bnd.kappah_y_PML_1[j] + bnd.alphah_y_PML_1[j]) * grid.dt / epso);
        bnd.ch_y_1[j] = bnd.sigh_y_PML_1[j] * (bnd.bh_y_1[j] - 1.0) / (bnd.sigh_y_PML_1[j] + bnd.kappah_y_PML_1[j] * bnd.alphah_y_PML_1[j]) / bnd.kappah_y_PML_1[j];
    }
    for (j = 1; j <= bnd.nyPML_2; ++j) {
        bnd.sige_y_PML_2[j] = sig_y_max * std::pow((double)(bnd.nyPML_2 - j) / (double)(bnd.nyPML_2 - 1), m);
        bnd.alphae_y_PML_2[j] = alpha_y_max * std::pow((double)(j - 1) / (double)(bnd.nyPML_2 - 1), ma);
        bnd.kappae_y_PML_2[j] = 1.0 + (kappa_y_max - 1.0) * std::pow((double)(bnd.nyPML_2 - j) / (double)(bnd.nyPML_2 - 1), m);
        bnd.be_y_2[j] = std::exp(-(bnd.sige_y_PML_2[j] / bnd.kappae_y_PML_2[j] + bnd.alphae_y_PML_2[j]) * grid.dt / epso);
        bnd.ce_y_2[j] = ((bnd.sige_y_PML_2[j] == 0.0) && (bnd.alphae_y_PML_2[j] == 0.0) && (j == bnd.nyPML_2)) ? 0.0 :
            bnd.sige_y_PML_2[j] * (bnd.be_y_2[j] - 1.0) / (bnd.sige_y_PML_2[j] + bnd.kappae_y_PML_2[j] * bnd.alphae_y_PML_2[j]) / bnd.kappae_y_PML_2[j];
    }
    for (j = 1; j <= bnd.nyPML_2 - 1; ++j) {
        bnd.sigh_y_PML_2[j] = sig_y_max * std::pow(((double)(bnd.nyPML_2 - j) - 0.5) / (double)(bnd.nyPML_2 - 1), m);
        bnd.alphah_y_PML_2[j] = alpha_y_max * std::pow(((double)j - 0.5) / (double)(bnd.nyPML_2 - 1), ma);
        bnd.kappah_y_PML_2[j] = 1.0 + (kappa_y_max - 1.0) * std::pow(((double)(bnd.nyPML_2 - j) - 0.5) / (double)(bnd.nyPML_2 - 1), m);
        bnd.bh_y_2[j] = std::exp(-(bnd.sigh_y_PML_2[j] / bnd.kappah_y_PML_2[j] + bnd.alphah_y_PML_2[j]) * grid.dt / epso);
        bnd.ch_y_2[j] = bnd.sigh_y_PML_2[j] * (bnd.bh_y_2[j] - 1.0) / (bnd.sigh_y_PML_2[j] + bnd.kappah_y_PML_2[j] * bnd.alphah_y_PML_2[j]) / bnd.kappah_y_PML_2[j];
    }

    // Stretched inverse spacings: 1/(kappa d) inside a PML, 1/d in the interior. The hi-side profile is
    // indexed from its outer edge, so its counter (ii / jj / kk) runs backwards.
    // Per index (graded_open.hpp): den_h?[n] multiplies the H-update difference across the half-node cell n, i.e. it
    // divides by the primal width dH[n] (E nodes n and n+1); den_e?[n] multiplies the E-update difference across the
    // integer-node cell n, i.e. it divides by the dual width dE[n] (H nodes n-1 and n). On a uniform axis every dH[n]
    // and dE[n] is the scalar spacing itself (same double), so these are the original expressions and values.
    // FDTD_NU_BUG_DUAL=x|y|z: test hook for a reverse test (graded grid only, never set in production): the primal
    // width where the dual belongs, in the E update of that axis.
    const char* bug_dual = grid.graded ? std::getenv("FDTD_NU_BUG_DUAL") : nullptr;
    if (bug_dual) std::printf("[NU] *** TOOTH: FDTD_NU_BUG_DUAL=%s, primal width in the %s E update ***\n", bug_dual, bug_dual);
    const std::vector<double>& dxE = (bug_dual && bug_dual[0] == 'x') ? grid.xax.dH : grid.xax.dE;
    const std::vector<double>& dyE = (bug_dual && bug_dual[0] == 'y') ? grid.yax.dH : grid.yax.dE;
    const std::vector<double>& dzE = (bug_dual && bug_dual[0] == 'z') ? grid.zax.dH : grid.zax.dE;
    ii = bnd.nxPML_2 - 1;
    for (i = 1; i <= grid.Nx; ++i) {
        if (i <= bnd.nxPML_1 - 1) bnd.den_hx[i] = 1.0 / (bnd.kappah_x_PML_1[i] * grid.xax.dH[i]);
        else if (i >= grid.Nx + 2 - bnd.nxPML_2) { bnd.den_hx[i] = 1.0 / (bnd.kappah_x_PML_2[ii] * grid.xax.dH[i]); ii--; }
        else bnd.den_hx[i] = 1.0 / grid.xax.dH[i];
    }
    kk = bnd.nzPML_2 - 1;
    for (k = 1; k <= grid.Nz; ++k) {
        if (k <= bnd.nzPML_1 - 1) bnd.den_hz[k] = 1.0 / (bnd.kappah_z_PML_1[k] * grid.zax.dH[k]);
        else if (k >= grid.Nz + 2 - bnd.nzPML_2) { bnd.den_hz[k] = 1.0 / (bnd.kappah_z_PML_2[kk] * grid.zax.dH[k]); kk--; }
        else bnd.den_hz[k] = 1.0 / grid.zax.dH[k];
    }
    jj = bnd.nyPML_2 - 1;
    for (j = 1; j <= grid.Ny; ++j) {
        if (j <= bnd.nyPML_1 - 1) bnd.den_hy[j] = 1.0 / (bnd.kappah_y_PML_1[j] * grid.yax.dH[j]);
        else if (j >= grid.Ny + 2 - bnd.nyPML_2) { bnd.den_hy[j] = 1.0 / (bnd.kappah_y_PML_2[jj] * grid.yax.dH[j]); jj--; }
        else bnd.den_hy[j] = 1.0 / grid.yax.dH[j];
    }
    ii = bnd.nxPML_2;
    for (i = 1; i <= grid.Nx; ++i) {
        if (i <= bnd.nxPML_1) bnd.den_ex[i] = 1.0 / (bnd.kappae_x_PML_1[i] * dxE[i]);
        else if (i >= grid.Nx + 2 - bnd.nxPML_2) { bnd.den_ex[i] = 1.0 / (bnd.kappae_x_PML_2[ii] * dxE[i]); ii--; }
        else bnd.den_ex[i] = 1.0 / dxE[i];
    }
    kk = bnd.nzPML_2;
    for (k = 1; k <= grid.Nz; ++k) {
        if (k <= bnd.nzPML_1) bnd.den_ez[k] = 1.0 / (bnd.kappae_z_PML_1[k] * dzE[k]);
        else if (k >= grid.Nz + 2 - bnd.nzPML_2) { bnd.den_ez[k] = 1.0 / (bnd.kappae_z_PML_2[kk] * dzE[k]); kk--; }
        else bnd.den_ez[k] = 1.0 / dzE[k];
    }
    jj = bnd.nyPML_2;
    for (j = 1; j <= grid.Ny; ++j) {
        if (j <= bnd.nyPML_1) bnd.den_ey[j] = 1.0 / (bnd.kappae_y_PML_1[j] * dyE[j]);
        else if (j >= grid.Ny + 2 - bnd.nyPML_2) { bnd.den_ey[j] = 1.0 / (bnd.kappae_y_PML_2[jj] * dyE[j]); jj--; }
        else bnd.den_ey[j] = 1.0 / dyE[j];
    }

    // The profiles are host temporaries; only b, c and den_* are kept.
    bnd.buf_sige_x_PML_1.release(); bnd.buf_alphae_x_PML_1.release(); bnd.buf_kappae_x_PML_1.release();
    bnd.buf_sigh_x_PML_1.release(); bnd.buf_alphah_x_PML_1.release(); bnd.buf_kappah_x_PML_1.release();
    bnd.buf_sige_x_PML_2.release(); bnd.buf_alphae_x_PML_2.release(); bnd.buf_kappae_x_PML_2.release();
    bnd.buf_sigh_x_PML_2.release(); bnd.buf_alphah_x_PML_2.release(); bnd.buf_kappah_x_PML_2.release();
    bnd.buf_sige_z_PML_1.release(); bnd.buf_alphae_z_PML_1.release(); bnd.buf_kappae_z_PML_1.release();
    bnd.buf_sigh_z_PML_1.release(); bnd.buf_alphah_z_PML_1.release(); bnd.buf_kappah_z_PML_1.release();
    bnd.buf_sige_z_PML_2.release(); bnd.buf_alphae_z_PML_2.release(); bnd.buf_kappae_z_PML_2.release();
    bnd.buf_sigh_z_PML_2.release(); bnd.buf_alphah_z_PML_2.release(); bnd.buf_kappah_z_PML_2.release();
    bnd.buf_sige_y_PML_1.release(); bnd.buf_alphae_y_PML_1.release(); bnd.buf_kappae_y_PML_1.release();
    bnd.buf_sigh_y_PML_1.release(); bnd.buf_alphah_y_PML_1.release(); bnd.buf_kappah_y_PML_1.release();
    bnd.buf_sige_y_PML_2.release(); bnd.buf_alphae_y_PML_2.release(); bnd.buf_kappae_y_PML_2.release();
    bnd.buf_sigh_y_PML_2.release(); bnd.buf_alphah_y_PML_2.release(); bnd.buf_kappah_y_PML_2.release();
}

void Boundary::alloc_psi(const Grid& grid, Fields& fld, bool lo_x, bool hi_x) {
    Boundary& bnd = *this;
    fld.buf_psi_Exz_1 = fdtd::make_device<fdtd::real_t>(((size_t)grid.Nx + 1u) * ((size_t)bnd.nzPML_1 + 1u) * ((size_t)(grid.Ny + 1) + 1u)); fld.psi_Exz_1 = fld.buf_psi_Exz_1.data();
    fld.buf_psi_Exz_2 = fdtd::make_device<fdtd::real_t>(((size_t)grid.Nx + 1u) * ((size_t)bnd.nzPML_2 + 1u) * ((size_t)(grid.Ny + 1) + 1u)); fld.psi_Exz_2 = fld.buf_psi_Exz_2.data();
    fld.buf_psi_Eyz_1 = fdtd::make_device<fdtd::real_t>(((size_t)(grid.Nx + 1) + 1u) * ((size_t)bnd.nzPML_1 + 1u) * ((size_t)grid.Ny + 1u)); fld.psi_Eyz_1 = fld.buf_psi_Eyz_1.data();
    fld.buf_psi_Eyz_2 = fdtd::make_device<fdtd::real_t>(((size_t)(grid.Nx + 1) + 1u) * ((size_t)bnd.nzPML_2 + 1u) * ((size_t)grid.Ny + 1u)); fld.psi_Eyz_2 = fld.buf_psi_Eyz_2.data();
    fld.buf_psi_Hxz_1 = fdtd::make_device<fdtd::real_t>(((size_t)(grid.Nx + 1) + 1u) * ((size_t)(bnd.nzPML_1 - 1) + 1u) * ((size_t)grid.Ny + 1u)); fld.psi_Hxz_1 = fld.buf_psi_Hxz_1.data();
    fld.buf_psi_Hxz_2 = fdtd::make_device<fdtd::real_t>(((size_t)(grid.Nx + 1) + 1u) * ((size_t)(bnd.nzPML_2 - 1) + 1u) * ((size_t)grid.Ny + 1u)); fld.psi_Hxz_2 = fld.buf_psi_Hxz_2.data();
    fld.buf_psi_Hyz_1 = fdtd::make_device<fdtd::real_t>(((size_t)grid.Nx + 1u) * ((size_t)(bnd.nzPML_1 - 1) + 1u) * ((size_t)(grid.Ny + 1) + 1u)); fld.psi_Hyz_1 = fld.buf_psi_Hyz_1.data();
    fld.buf_psi_Hyz_2 = fdtd::make_device<fdtd::real_t>(((size_t)grid.Nx + 1u) * ((size_t)(bnd.nzPML_2 - 1) + 1u) * ((size_t)(grid.Ny + 1) + 1u)); fld.psi_Hyz_2 = fld.buf_psi_Hyz_2.data();
    fld.buf_psi_Exy_1 = fdtd::make_device<fdtd::real_t>(((size_t)grid.Nx + 1u) * ((size_t)(grid.Nz + 1) + 1u) * ((size_t)bnd.nyPML_1 + 1u)); fld.psi_Exy_1 = fld.buf_psi_Exy_1.data();
    fld.buf_psi_Exy_2 = fdtd::make_device<fdtd::real_t>(((size_t)grid.Nx + 1u) * ((size_t)(grid.Nz + 1) + 1u) * ((size_t)bnd.nyPML_2 + 1u)); fld.psi_Exy_2 = fld.buf_psi_Exy_2.data();
    fld.buf_psi_Ezy_1 = fdtd::make_device<fdtd::real_t>(((size_t)(grid.Nx + 1) + 1u) * ((size_t)grid.Nz + 1u) * ((size_t)bnd.nyPML_1 + 1u)); fld.psi_Ezy_1 = fld.buf_psi_Ezy_1.data();
    fld.buf_psi_Ezy_2 = fdtd::make_device<fdtd::real_t>(((size_t)(grid.Nx + 1) + 1u) * ((size_t)grid.Nz + 1u) * ((size_t)bnd.nyPML_2 + 1u)); fld.psi_Ezy_2 = fld.buf_psi_Ezy_2.data();
    fld.buf_psi_Hxy_1 = fdtd::make_device<fdtd::real_t>(((size_t)(grid.Nx + 1) + 1u) * ((size_t)grid.Nz + 1u) * ((size_t)(bnd.nyPML_1 - 1) + 1u)); fld.psi_Hxy_1 = fld.buf_psi_Hxy_1.data();
    fld.buf_psi_Hxy_2 = fdtd::make_device<fdtd::real_t>(((size_t)(grid.Nx + 1) + 1u) * ((size_t)grid.Nz + 1u) * ((size_t)(bnd.nyPML_2 - 1) + 1u)); fld.psi_Hxy_2 = fld.buf_psi_Hxy_2.data();
    fld.buf_psi_Hzy_1 = fdtd::make_device<fdtd::real_t>(((size_t)grid.Nx + 1u) * ((size_t)(grid.Nz + 1) + 1u) * ((size_t)(bnd.nyPML_1 - 1) + 1u)); fld.psi_Hzy_1 = fld.buf_psi_Hzy_1.data();
    fld.buf_psi_Hzy_2 = fdtd::make_device<fdtd::real_t>(((size_t)grid.Nx + 1u) * ((size_t)(grid.Nz + 1) + 1u) * ((size_t)(bnd.nyPML_2 - 1) + 1u)); fld.psi_Hzy_2 = fld.buf_psi_Hzy_2.data();
    fld.buf_psi_Ezx_1 = fdtd::make_device<fdtd::real_t>(lo_x ? (((size_t)bnd.nxPML_1 + 1u) * ((size_t)grid.Nz + 1u) * ((size_t)(grid.Ny + 1) + 1u)) : 1u); fld.psi_Ezx_1 = fld.buf_psi_Ezx_1.data();
    fld.buf_psi_Ezx_2 = fdtd::make_device<fdtd::real_t>(hi_x ? (((size_t)bnd.nxPML_2 + 1u) * ((size_t)grid.Nz + 1u) * ((size_t)(grid.Ny + 1) + 1u)) : 1u); fld.psi_Ezx_2 = fld.buf_psi_Ezx_2.data();
    fld.buf_psi_Eyx_1 = fdtd::make_device<fdtd::real_t>(lo_x ? (((size_t)bnd.nxPML_1 + 1u) * ((size_t)(grid.Nz + 1) + 1u) * ((size_t)grid.Ny + 1u)) : 1u); fld.psi_Eyx_1 = fld.buf_psi_Eyx_1.data();
    fld.buf_psi_Eyx_2 = fdtd::make_device<fdtd::real_t>(hi_x ? (((size_t)bnd.nxPML_2 + 1u) * ((size_t)(grid.Nz + 1) + 1u) * ((size_t)grid.Ny + 1u)) : 1u); fld.psi_Eyx_2 = fld.buf_psi_Eyx_2.data();
    fld.buf_psi_Hzx_1 = fdtd::make_device<fdtd::real_t>(lo_x ? (((size_t)(bnd.nxPML_1 - 1) + 1u) * ((size_t)(grid.Nz + 1) + 1u) * ((size_t)grid.Ny + 1u)) : 1u); fld.psi_Hzx_1 = fld.buf_psi_Hzx_1.data();
    fld.buf_psi_Hzx_2 = fdtd::make_device<fdtd::real_t>(hi_x ? (((size_t)(bnd.nxPML_2 - 1) + 1u) * ((size_t)(grid.Nz + 1) + 1u) * ((size_t)grid.Ny + 1u)) : 1u); fld.psi_Hzx_2 = fld.buf_psi_Hzx_2.data();
    fld.buf_psi_Hyx_1 = fdtd::make_device<fdtd::real_t>(lo_x ? (((size_t)(bnd.nxPML_1 - 1) + 1u) * ((size_t)grid.Nz + 1u) * ((size_t)(grid.Ny + 1) + 1u)) : 1u); fld.psi_Hyx_1 = fld.buf_psi_Hyx_1.data();
    fld.buf_psi_Hyx_2 = fdtd::make_device<fdtd::real_t>(hi_x ? (((size_t)(bnd.nxPML_2 - 1) + 1u) * ((size_t)grid.Nz + 1u) * ((size_t)(grid.Ny + 1) + 1u)) : 1u); fld.psi_Hyx_2 = fld.buf_psi_Hyx_2.data();
}

// ===========================================================================
// Engine::build: launch configurations (grid and block sizes) of all kernels.
// For the 3D field kernels, thread x runs along j (y, fastest in memory), y along k (z) and z along i (x,
// slowest), matching the (i, k, j) layout of Shape3::index.
// ===========================================================================
void Engine::build(Grid& grid, MaterialGrid& rho, Source& src, Monitor& mon) {
    Engine& eng = *this;
    eng.b3 = dim3(16,4,4);   // the fastest near-universal shape in a block-shape sweep
    if (const char* e = std::getenv("FDTD_B3")) {   // test hook: field-update block shape (results must not change)
        unsigned bx = 0, by = 0, bz = 0;
        if (std::sscanf(e, "%u,%u,%u", &bx, &by, &bz) == 3 && bx * by * bz > 0 && bx * by * bz <= 1024) {
            eng.b3 = dim3(bx, by, bz); std::printf("[SPEED-1] FDTD_B3: field-update block (%u,%u,%u)\n", bx, by, bz);
        } else { std::fprintf(stderr, "FATAL: FDTD_B3 must be bx,by,bz with 1..1024 threads\n"); std::exit(EXIT_FAILURE); }
    }
    eng.gHx = dim3((grid.Ny + eng.b3.x - 1)/eng.b3.x, (grid.Nz + eng.b3.y - 1)/eng.b3.y, ((grid.Nx - 1) + eng.b3.z - 1)/eng.b3.z);
    eng.gHz = dim3((grid.Ny + eng.b3.x - 1)/eng.b3.x, ((grid.Nz - 1) + eng.b3.y - 1)/eng.b3.y, (grid.Nx + eng.b3.z - 1)/eng.b3.z);
    // With the y-lo PMC plane (g_ypmc), Hy, the component normal to the plane, is also updated at j = 1.
    eng.gHy = dim3(((grid.Ny - 1 + g_ypmc) + eng.b3.x - 1)/eng.b3.x, (grid.Nz + eng.b3.y - 1)/eng.b3.y, (grid.Nx + eng.b3.z - 1)/eng.b3.z);
    eng.gEx = dim3(((grid.Ny + 1) + eng.b3.x - 1)/eng.b3.x, ((grid.Nz + 1) + eng.b3.y - 1)/eng.b3.y, (grid.Nx + eng.b3.z - 1)/eng.b3.z);
    eng.gEz = dim3(((grid.Ny + 1) + eng.b3.x - 1)/eng.b3.x, (grid.Nz + eng.b3.y - 1)/eng.b3.y, ((grid.Nx + 1) + eng.b3.z - 1)/eng.b3.z);
    eng.gEy = dim3((grid.Ny + eng.b3.x - 1)/eng.b3.x, ((grid.Nz + 1) + eng.b3.y - 1)/eng.b3.y, ((grid.Nx + 1) + eng.b3.z - 1)/eng.b3.z);
    eng.gClampEx = dim3((grid.Ny+1 + eng.b3.x - 1)/eng.b3.x, (grid.Nz+1 + eng.b3.y - 1)/eng.b3.y, (grid.Nx + eng.b3.z - 1)/eng.b3.z);
    eng.gClampEz = dim3((grid.Ny+1 + eng.b3.x - 1)/eng.b3.x, (grid.Nz + eng.b3.y - 1)/eng.b3.y, (grid.Nx+1 + eng.b3.z - 1)/eng.b3.z);
    eng.gClampEy = dim3((grid.Ny + eng.b3.x - 1)/eng.b3.x, (grid.Nz+1 + eng.b3.y - 1)/eng.b3.y, (grid.Nx+1 + eng.b3.z - 1)/eng.b3.z);
    eng.bDrude = dim3(256,1,1);
    eng.gExDrude = dim3((rho.nDrudeEx + (int)eng.bDrude.x - 1)/(int)eng.bDrude.x, 1, 1);
    eng.gEzDrude = dim3((rho.nDrudeEz + (int)eng.bDrude.x - 1)/(int)eng.bDrude.x, 1, 1);
    eng.gEyDrude = dim3((rho.nDrudeEy + (int)eng.bDrude.x - 1)/(int)eng.bDrude.x, 1, 1);
    eng.bTfsf = dim3(16,16);
    // TF/SF face kernels. g_tfx_delta (i offset) extends the TF region down to the x PEC plane and g_tfy_delta
    // (j offset) down to the y PMC plane (both 0 without symmetry).
    eng.gTfsfHz = dim3((src.sfr - src.tfsf - g_tfx_delta + eng.bTfsf.x - 1)/eng.bTfsf.x, (src.sff - src.tfsf + 1 + eng.bTfsf.y - 1)/eng.bTfsf.y);
    eng.gTfsfHx = dim3((src.sfr - src.tfsf - g_tfx_delta + eng.bTfsf.x - 1)/eng.bTfsf.x, (src.sfu - src.tfsf + 1 - g_tfy_delta + eng.bTfsf.y - 1)/eng.bTfsf.y);
    eng.gTfsfEz = dim3((src.sff - src.tfsf + eng.bTfsf.x - 1)/eng.bTfsf.x, (src.sfu - src.tfsf + 1 - g_tfy_delta + eng.bTfsf.y - 1)/eng.bTfsf.y);
    eng.gNf = dim3((mon.nfreq + 127)/128);
    eng.bAcc2 = dim3(32, 8, 1);
    eng.gIncHx = dim3((mon.nfreq + eng.bAcc2.x - 1)/eng.bAcc2.x, (src.nz_line + eng.bAcc2.y - 1)/eng.bAcc2.y, 1);
    eng.gIncEy = dim3((mon.nfreq + eng.bAcc2.x - 1)/eng.bAcc2.x, (src.nz_line_ex + eng.bAcc2.y - 1)/eng.bAcc2.y, 1);
    eng.bAcc3 = dim3(16, 4, 4);
    eng.gXY1 = dim3((mon.nfreq + eng.bAcc3.x - 1)/eng.bAcc3.x, (mon.nyf1 + eng.bAcc3.y - 1)/eng.bAcc3.y, (mon.nxf + eng.bAcc3.z - 1)/eng.bAcc3.z);
    eng.gXY2 = dim3((mon.nfreq + eng.bAcc3.x - 1)/eng.bAcc3.x, (mon.nyf + eng.bAcc3.y - 1)/eng.bAcc3.y, (mon.nxf1 + eng.bAcc3.z - 1)/eng.bAcc3.z);
    eng.gXZ1 = dim3((mon.nfreq + eng.bAcc3.x - 1)/eng.bAcc3.x, (mon.nyf1 + eng.bAcc3.y - 1)/eng.bAcc3.y, (mon.nzf + eng.bAcc3.z - 1)/eng.bAcc3.z);
    eng.gXZ2 = dim3((mon.nfreq + eng.bAcc3.x - 1)/eng.bAcc3.x, (mon.nyf + eng.bAcc3.y - 1)/eng.bAcc3.y, (mon.nzf1 + eng.bAcc3.z - 1)/eng.bAcc3.z);
    eng.gYZ1 = dim3((mon.nfreq + eng.bAcc3.x - 1)/eng.bAcc3.x, (mon.nzf1 + eng.bAcc3.y - 1)/eng.bAcc3.y, (mon.nxf + eng.bAcc3.z - 1)/eng.bAcc3.z);
    eng.gYZ2 = dim3((mon.nfreq + eng.bAcc3.x - 1)/eng.bAcc3.x, (mon.nzf + eng.bAcc3.y - 1)/eng.bAcc3.y, (mon.nxf1 + eng.bAcc3.z - 1)/eng.bAcc3.z);
}

// MG1b: the slab's launch configurations, the formulas of build() with the slab's own extents: Hx updates the planes
// 2..Nx (whole grid / slab 0) or 1..Nx_d (a later slab), Ez / Ey the planes 1..Nx_d plus the plane Nx_d+1 in the last
// slab only (it is the global Nx+1 there; elsewhere that plane is the ghost filled by halo_E). The x-extent TF/SF
// face kernels run over the global i range tfsf+c_tfx .. sfr-1 cut to the slab; the Ez x faces belong to their owner.
// With one slab every value equals the corresponding member set by build().
void Engine::build_domain(Dom& D, const Source& src) const {
    const Engine& eng = *this;
    const Grid& grid = D.gd;
    const MaterialGrid& rho = *D.rho;
    const int nHx = (D.i0 > 0) ? grid.Nx : grid.Nx - 1;
    const int nE  = grid.Nx + (D.last ? 1 : 0);
    D.gHx = dim3((grid.Ny + eng.b3.x - 1)/eng.b3.x, (grid.Nz + eng.b3.y - 1)/eng.b3.y, (nHx + eng.b3.z - 1)/eng.b3.z);
    D.gHz = dim3((grid.Ny + eng.b3.x - 1)/eng.b3.x, ((grid.Nz - 1) + eng.b3.y - 1)/eng.b3.y, (grid.Nx + eng.b3.z - 1)/eng.b3.z);
    D.gHy = dim3(((grid.Ny - 1 + g_ypmc) + eng.b3.x - 1)/eng.b3.x, (grid.Nz + eng.b3.y - 1)/eng.b3.y, (grid.Nx + eng.b3.z - 1)/eng.b3.z);
    D.gEx = dim3(((grid.Ny + 1) + eng.b3.x - 1)/eng.b3.x, ((grid.Nz + 1) + eng.b3.y - 1)/eng.b3.y, (grid.Nx + eng.b3.z - 1)/eng.b3.z);
    D.gEz = dim3(((grid.Ny + 1) + eng.b3.x - 1)/eng.b3.x, (grid.Nz + eng.b3.y - 1)/eng.b3.y, (nE + eng.b3.z - 1)/eng.b3.z);
    D.gEy = dim3((grid.Ny + eng.b3.x - 1)/eng.b3.x, ((grid.Nz + 1) + eng.b3.y - 1)/eng.b3.y, (nE + eng.b3.z - 1)/eng.b3.z);
    D.gExDrude = dim3((rho.nDrudeEx + (int)eng.bDrude.x - 1)/(int)eng.bDrude.x, 1, 1);
    D.gEzDrude = dim3((rho.nDrudeEz + (int)eng.bDrude.x - 1)/(int)eng.bDrude.x, 1, 1);
    D.gEyDrude = dim3((rho.nDrudeEy + (int)eng.bDrude.x - 1)/(int)eng.bDrude.x, 1, 1);
    D.tf_ia = std::max(src.tfsf + g_tfx_delta, D.i0 + 1) - D.i0;   // local range (one slab: tfsf + c_tfx .. sfr - 1)
    D.tf_ib = std::min(src.sfr - 1, D.i0 + grid.Nx) - D.i0;
    D.tf_off_k = (size_t)D.i0 * ((size_t)src.sff + 1u);   // idx2(i, k, sff) of the global i = local i + i0
    D.tf_off_j = (size_t)D.i0 * ((size_t)src.sfu + 1u);   // idx2(i, j, sfu)
    const int ntf = std::max(0, D.tf_ib - D.tf_ia + 1);
    D.gTfsfHz = dim3((ntf + eng.bTfsf.x - 1)/eng.bTfsf.x, (src.sff - src.tfsf + 1 + eng.bTfsf.y - 1)/eng.bTfsf.y);
    D.gTfsfHx = dim3((ntf + eng.bTfsf.x - 1)/eng.bTfsf.x, (src.sfu - src.tfsf + 1 - g_tfy_delta + eng.bTfsf.y - 1)/eng.bTfsf.y);
    auto owns = [&](int i) { return i >= D.i0 + 1 && i <= D.i0 + grid.Nx; };
    D.ez_mask = (owns(src.tfsf) ? 1 : 0) | (owns(src.sfr) ? 2 : 0);
}

// ===========================================================================
// Boundary::promote: move the CPML coefficients and den_* arrays to device memory and refresh the raw
// pointers. Separate from Boundary::build because other setup steps run in between, in this order.
// ===========================================================================
void Boundary::promote() {
    Boundary& bnd = *this;
    bnd.buf_be_x_1.promote_to_device(); bnd.be_x_1 = bnd.buf_be_x_1.data();
    bnd.buf_ce_x_1.promote_to_device(); bnd.ce_x_1 = bnd.buf_ce_x_1.data();
    bnd.buf_bh_x_1.promote_to_device(); bnd.bh_x_1 = bnd.buf_bh_x_1.data();
    bnd.buf_ch_x_1.promote_to_device(); bnd.ch_x_1 = bnd.buf_ch_x_1.data();
    bnd.buf_be_x_2.promote_to_device(); bnd.be_x_2 = bnd.buf_be_x_2.data();
    bnd.buf_ce_x_2.promote_to_device(); bnd.ce_x_2 = bnd.buf_ce_x_2.data();
    bnd.buf_bh_x_2.promote_to_device(); bnd.bh_x_2 = bnd.buf_bh_x_2.data();
    bnd.buf_ch_x_2.promote_to_device(); bnd.ch_x_2 = bnd.buf_ch_x_2.data();
    bnd.buf_be_z_1.promote_to_device(); bnd.be_z_1 = bnd.buf_be_z_1.data();
    bnd.buf_ce_z_1.promote_to_device(); bnd.ce_z_1 = bnd.buf_ce_z_1.data();
    bnd.buf_bh_z_1.promote_to_device(); bnd.bh_z_1 = bnd.buf_bh_z_1.data();
    bnd.buf_ch_z_1.promote_to_device(); bnd.ch_z_1 = bnd.buf_ch_z_1.data();
    bnd.buf_be_z_2.promote_to_device(); bnd.be_z_2 = bnd.buf_be_z_2.data();
    bnd.buf_ce_z_2.promote_to_device(); bnd.ce_z_2 = bnd.buf_ce_z_2.data();
    bnd.buf_bh_z_2.promote_to_device(); bnd.bh_z_2 = bnd.buf_bh_z_2.data();
    bnd.buf_ch_z_2.promote_to_device(); bnd.ch_z_2 = bnd.buf_ch_z_2.data();
    bnd.buf_be_y_1.promote_to_device(); bnd.be_y_1 = bnd.buf_be_y_1.data();
    bnd.buf_ce_y_1.promote_to_device(); bnd.ce_y_1 = bnd.buf_ce_y_1.data();
    bnd.buf_bh_y_1.promote_to_device(); bnd.bh_y_1 = bnd.buf_bh_y_1.data();
    bnd.buf_ch_y_1.promote_to_device(); bnd.ch_y_1 = bnd.buf_ch_y_1.data();
    bnd.buf_be_y_2.promote_to_device(); bnd.be_y_2 = bnd.buf_be_y_2.data();
    bnd.buf_ce_y_2.promote_to_device(); bnd.ce_y_2 = bnd.buf_ce_y_2.data();
    bnd.buf_bh_y_2.promote_to_device(); bnd.bh_y_2 = bnd.buf_bh_y_2.data();
    bnd.buf_ch_y_2.promote_to_device(); bnd.ch_y_2 = bnd.buf_ch_y_2.data();
    bnd.buf_den_hx.promote_to_device(); bnd.den_hx = bnd.buf_den_hx.data();
    bnd.buf_den_hz.promote_to_device(); bnd.den_hz = bnd.buf_den_hz.data();
    bnd.buf_den_hy.promote_to_device(); bnd.den_hy = bnd.buf_den_hy.data();
    bnd.buf_den_ex.promote_to_device(); bnd.den_ex = bnd.buf_den_ex.data();
    bnd.buf_den_ez.promote_to_device(); bnd.den_ez = bnd.buf_den_ez.data();
    bnd.buf_den_ey.promote_to_device(); bnd.den_ey = bnd.buf_den_ey.data();
}

// ===========================================================================
// Source::build_lines: the 1D auxiliary incident line of the TF/SF source.
// The main line carries Exinc / Hyinc along z (the propagation axis; driven near its low-z end). Each end is
// terminated by an absorbing segment of pm cells with graded sigma (Exrinc / Hyrinc beyond the high-z end,
// Exlinc / Hylinc beyond the low-z end).
// Builds the update coefficients caexinc / cbexinc / dahyinc / dbhyinc and those of the two end segments.
// ===========================================================================
// Source::line_pml: sets pm / m1d and returns the conductivity profile of the two absorbing ends of the 1D line.
// Host only; build_lines and the geometry audit both call it.
fdtd::Line1DPml Source::line_pml(const Grid& grid, double eps_bg, fdtd::coeff_t epso, fdtd::coeff_t muo, double dline) {
    Source& src = *this;
    double sigmax1d;
    src.pm = 12; src.m1d = 4;
    (void)grid;
    sigmax1d = fdtd::Line1DPml::sigma_max(src.m1d, muo, epso, dline);   // dline: grid.dz (uniform, legacy graded) or the fine spacing
    // The sigma formulas come from the shared header source.hpp (fdtd::Line1DPml). Open space uses the
    // textbook variant (staggered sampling, no endpoint zeroing), so pbc_endpoint_zeroing = false.
    // FDTD_U5_BREAK_*: test hooks for reverse tests; never defined in production.
    fdtd::Line1DPml pml1d;
    pml1d.pm = src.pm;
    pml1d.m1d = src.m1d;
    pml1d.sigmax1d = sigmax1d;
    pml1d.muo_over_epso = muo / epso;
    pml1d.eps_bg = eps_bg;
    pml1d.pbc_endpoint_zeroing = false;
#ifdef FDTD_U5_BREAK_COARSE
    pml1d.sigmax1d = sigmax1d * 0.5;   // coarse check: proves this header is on the path
#endif
    // FDTD_LINE1D_BUG=1: test hook for the reverse test of limitations section 3 (never set in production): the
    // absorbing ends of the 1-D incident line get no conductivity, so a pulse that reaches an end comes back.
    if (std::getenv("FDTD_LINE1D_BUG")) {
        pml1d.sigmax1d = 0.0;
        std::printf("[LINE1D] *** TOOTH: FDTD_LINE1D_BUG, the 1-D incident line's absorbing ends are switched off ***\n");
    }
#ifdef FDTD_U5_BREAK_FINE
    pml1d.pbc_endpoint_zeroing = true;   // fine check: proves the flag reaches the numbers
#endif
    return pml1d;
}

void Source::build_lines(Grid& grid, Materials& mats, fdtd::coeff_t epso, fdtd::coeff_t muo) {
    Source& src = *this;
    int i;
    double sig_d, sig_ds, sig_u, sig_us;
    src.buf_Exinc = fdtd::make_device<fdtd::real_t>((size_t)(grid.Nz + 1) + 1u); src.Exinc = src.buf_Exinc.data();
    src.buf_Hyinc = fdtd::make_device<fdtd::real_t>((size_t)grid.Nz + 1u); src.Hyinc = src.buf_Hyinc.data();
    src.buf_caexinc = fdtd::make_managed<fdtd::real_t>((size_t)(grid.Nz + 1) + 1u); src.caexinc = src.buf_caexinc.data();
    src.buf_cbexinc = fdtd::make_managed<fdtd::real_t>((size_t)(grid.Nz + 1) + 1u); src.cbexinc = src.buf_cbexinc.data();
    src.buf_dahyinc = fdtd::make_managed<fdtd::real_t>((size_t)grid.Nz + 1u); src.dahyinc = src.buf_dahyinc.data();
    src.buf_dbhyinc = fdtd::make_managed<fdtd::real_t>((size_t)grid.Nz + 1u); src.dbhyinc = src.buf_dbhyinc.data();
    // The line is the z lattice of the 3D grid (Exinc[k] on the E node k, Hyinc[k] on the half node k): its E update
    // divides by the dual width, its H update by the primal width (graded_open.hpp). Uniform: both are grid.dz itself.
    // Its absorbing ends (below) stay on the coarse spacing: the graded axis is coarse at both ends.
    for (i = 1; i <= grid.Nz + 1; ++i) { src.caexinc[i] = 1.0; src.cbexinc[i] = (grid.dt / (epso * grid.zax.dE[i])) / mats.eps_bg; }
    for (i = 1; i <= grid.Nz; ++i) { src.dahyinc[i] = 1.0; src.dbhyinc[i] = grid.dt / (muo * grid.zax.dH[i]); }
    // Step NU3b (FDTD_NU_INNER): the TF region lies inside the fine block, so the line is the UNIFORM fine lattice (no
    // ramp: no reflection returns to the hard source, and the forward amplitude at the scatterer is the source's).
    const bool line_fine = src.inner && !std::getenv("FDTD_NU_BUG_LINE");
    if (src.inner && !line_fine) std::printf("[NU] *** TOOTH: FDTD_NU_BUG_LINE, the incident line keeps the graded z lattice ***\n");
    const double dline = line_fine ? grid.hmin : grid.dz;   // spacing of the line's absorbing ends (uniform: grid.dz)
    if (line_fine) {
        for (i = 1; i <= grid.Nz + 1; ++i) src.cbexinc[i] = (grid.dt / (epso * grid.hmin)) / mats.eps_bg;
        for (i = 1; i <= grid.Nz; ++i) src.dbhyinc[i] = grid.dt / (muo * grid.hmin);
    }

    fdtd::Line1DPml pml1d = src.line_pml(grid, mats.eps_bg, epso, muo, dline);
    src.buf_Exrinc = fdtd::make_device<fdtd::real_t>((size_t)src.pm + 1u); src.Exrinc = src.buf_Exrinc.data();
    src.buf_Exlinc = fdtd::make_device<fdtd::real_t>((size_t)src.pm + 1u); src.Exlinc = src.buf_Exlinc.data();
    src.buf_caexr = fdtd::make_managed<fdtd::real_t>((size_t)src.pm + 1u); src.caexr = src.buf_caexr.data();
    src.buf_cbexr = fdtd::make_managed<fdtd::real_t>((size_t)src.pm + 1u); src.cbexr = src.buf_cbexr.data();
    src.buf_caexl = fdtd::make_managed<fdtd::real_t>((size_t)src.pm + 1u); src.caexl = src.buf_caexl.data();
    src.buf_cbexl = fdtd::make_managed<fdtd::real_t>((size_t)src.pm + 1u); src.cbexl = src.buf_cbexl.data();
    src.buf_Hyrinc = fdtd::make_device<fdtd::real_t>((size_t)(src.pm - 1) + 1u); src.Hyrinc = src.buf_Hyrinc.data();
    src.buf_Hylinc = fdtd::make_device<fdtd::real_t>((size_t)(src.pm - 1) + 1u); src.Hylinc = src.buf_Hylinc.data();
    src.buf_dahyr = fdtd::make_managed<fdtd::real_t>((size_t)(src.pm - 1) + 1u); src.dahyr = src.buf_dahyr.data();
    src.buf_dbhyr = fdtd::make_managed<fdtd::real_t>((size_t)(src.pm - 1) + 1u); src.dbhyr = src.buf_dbhyr.data();
    src.buf_dahyl = fdtd::make_managed<fdtd::real_t>((size_t)(src.pm - 1) + 1u); src.dahyl = src.buf_dahyl.data();
    src.buf_dbhyl = fdtd::make_managed<fdtd::real_t>((size_t)(src.pm - 1) + 1u); src.dbhyl = src.buf_dbhyl.data();
    for (i = 1; i <= src.pm; ++i) { src.caexr[i] = 1.0; src.caexl[i] = 1.0; }
    for (i = 1; i <= src.pm - 1; ++i) { src.dahyr[i] = 1.0; src.dahyl[i] = 1.0; }
    for (i = 1; i <= src.pm; ++i) {
        sig_u = pml1d.sig_e_right(i);
        src.caexr[i] = (1.0 - sig_u * grid.dt / (2.0 * epso * mats.eps_bg)) / (1.0 + sig_u * grid.dt / (2.0 * epso * mats.eps_bg));
        src.cbexr[i] = (grid.dt / (dline * epso * mats.eps_bg)) / (1.0 + sig_u * grid.dt / (2.0 * epso * mats.eps_bg));
        if (i <= src.pm - 1) {
            sig_us = pml1d.sig_h_right(i);
            src.dahyr[i] = (1.0 - sig_us * grid.dt / (2.0 * muo)) / (1.0 + sig_us * grid.dt / (2.0 * muo));
            src.dbhyr[i] = (grid.dt / (dline * muo)) / (1.0 + sig_us * grid.dt / (2.0 * muo));
        }
    }
    for (i = 1; i <= src.pm; ++i) {
        sig_d = pml1d.sig_e_left(i);
        src.caexl[i] = (1.0 - sig_d * grid.dt / (2.0 * epso * mats.eps_bg)) / (1.0 + sig_d * grid.dt / (2.0 * epso * mats.eps_bg));
        src.cbexl[i] = (grid.dt / (dline * epso * mats.eps_bg)) / (1.0 + sig_d * grid.dt / (2.0 * epso * mats.eps_bg));
        if (i <= src.pm - 1) {
            sig_ds = pml1d.sig_h_left(i);
            src.dahyl[i] = (1.0 - sig_ds * grid.dt / (2.0 * muo)) / (1.0 + sig_ds * grid.dt / (2.0 * muo));
            src.dbhyl[i] = (grid.dt / (dline * muo)) / (1.0 + sig_ds * grid.dt / (2.0 * muo));
        }
    }
}

// ===========================================================================
// Monitor::build_buffers: wavelength / frequency table (wave, omega, lambda_nm), the running-DFT phase and
// its per-step rotation wstep = exp(-i omega dt), the source normalisation snc, the incident-field
// accumulators and the 24 face accumulators of the NTFF flux box.
// ===========================================================================
void Monitor::build_buffers(Grid& grid, Source& src, fdtd::coeff_t pi, fdtd::coeff_t c) {
    Monitor& mon = *this;
    int i;
    mon.buf_wave = fdtd::make_managed<double>((size_t)mon.nfreq + 1u); mon.wave = mon.buf_wave.data();
    mon.buf_omega = fdtd::make_managed<double>((size_t)mon.nfreq + 1u); mon.omega = mon.buf_omega.data();
    mon.buf_lambda_nm = fdtd::make_managed<double>((size_t)mon.nfreq + 1u); mon.lambda_nm = mon.buf_lambda_nm.data();
    mon.buf_phase = fdtd::make_managed<fdtd::cacc_t>((size_t)mon.nfreq + 1u); mon.phase = mon.buf_phase.data();
    mon.buf_wstep = fdtd::make_managed<fdtd::cacc_t>((size_t)mon.nfreq + 1u); mon.wstep = mon.buf_wstep.data();
    mon.buf_snc = fdtd::make_device<fdtd::cacc_t>((size_t)mon.nfreq + 1u); mon.snc = mon.buf_snc.data();
    // -----------------------------------------------------------------------
    // Optional monitor band. FDTD_LAMBDA_MIN_NM / FDTD_LAMBDA_MAX_NM change only the monitor wavelengths, not
    // the source bandwidth (src.wmin / wmax stay 300-900 nm), so the incident pulse is bitwise unchanged;
    // normalisation is per frequency through mon.snc[nf].
    //
    // The default branch must stay exactly as written. Do not rewrite it as lo + (i-1)*(hi-lo)/(n-1) with
    // lo = 300e-9 and hi = 900e-9: (900.0e-9 - 300.0e-9) is not exactly 600.0e-9 in double, and all golden
    // results would change.
    // -----------------------------------------------------------------------
    const char* e_lmin = std::getenv("FDTD_LAMBDA_MIN_NM");
    const char* e_lmax = std::getenv("FDTD_LAMBDA_MAX_NM");
    const bool  lam_custom = (e_lmin != nullptr) && (e_lmax != nullptr);
    double lam_lo = 0.0, lam_hi = 0.0;
    if (lam_custom) {
        lam_lo = std::atof(e_lmin) * 1.0e-9;
        lam_hi = std::atof(e_lmax) * 1.0e-9;
        if (!(lam_lo > 0.0) || !(lam_hi > lam_lo)) {
            // build_buffers() returns void: errors are thrown, and main turns them into an exit code.
            char msg[192];
            std::snprintf(msg, sizeof msg,
                "FDTD_LAMBDA_MIN_NM/MAX_NM are invalid: %s / %s", e_lmin, e_lmax);
            throw std::runtime_error(msg);
        }
        std::printf("LAMBDA BAND: %.4f ~ %.4f nm, nfreq=%d -> dlambda=%.4f nm  "
                    "[FDTD_LAMBDA_*_NM override; source bandwidth unchanged]\n",
                    lam_lo * 1e9, lam_hi * 1e9, mon.nfreq,
                    (lam_hi - lam_lo) * 1e9 / (double)(mon.nfreq - 1));
    }
    {   // limitations section 14: the layer is a cell count; warn when it is shallow against the longest wavelength
        const double lmax = lam_custom ? lam_hi : 900.0e-9, depth = (double)geom_pml_cells() * g_pml_spacing;
        if (g_pml_spacing > 0.0 && depth < 0.1 * lmax)
            std::printf("[PML] note: the absorbing layer is %d cells = %.4g nm deep, below 1/10 of the longest wavelength (%.4g nm); "
                        "long-wavelength errors grow as it thins (docs/limitations.md section 14). FDTD_PML_NM sets a depth in nm.\n",
                        geom_pml_cells(), depth * 1e9, lmax * 1e9);
    }
    for (i = 1; i <= mon.nfreq; ++i) {
        if (lam_custom) mon.wave[i] = lam_lo + (double)(i - 1) * (lam_hi - lam_lo) / (double)(mon.nfreq - 1);
        else            mon.wave[i] = 300.0e-9 + (double)(i - 1) * 600.0e-9 / (double)(mon.nfreq - 1);
        if (i == 1) FDTD_CONTRACT_NUMBER("openspace:lmin-nm", mon.wave[i] * 1e9);
        if (i == mon.nfreq) FDTD_CONTRACT_NUMBER("openspace:lmax-nm", mon.wave[i] * 1e9);
        mon.omega[i] = 2.0 * pi * c / mon.wave[i];
        mon.lambda_nm[i] = mon.wave[i] * 1.0e9;
        mon.phase[i] = fdtd::cacc_t(1.0, 0.0);
        mon.wstep[i] = fdtd::cacc_t(std::cos(-mon.omega[i] * grid.dt), std::sin(-mon.omega[i] * grid.dt));
    }

    mon.buf_Hyinceff_c = fdtd::make_device<fdtd::cacc_t>((size_t)mon.nfreq + 1u); mon.Hyinceff_c = mon.buf_Hyinceff_c.data();
    mon.buf_Hyincefb_c = fdtd::make_device<fdtd::cacc_t>((size_t)mon.nfreq + 1u); mon.Hyincefb_c = mon.buf_Hyincefb_c.data();
    mon.buf_Exinceff_c = fdtd::make_device<fdtd::cacc_t>((size_t)mon.nfreq + 1u); mon.Exinceff_c = mon.buf_Exinceff_c.data();
    mon.buf_Exincefb_c = fdtd::make_device<fdtd::cacc_t>((size_t)mon.nfreq + 1u); mon.Exincefb_c = mon.buf_Exincefb_c.data();
    mon.buf_Hyincefr_c = fdtd::make_device<fdtd::cacc_t>(((size_t)src.nz_line + 1u) * ((size_t)mon.nfreq + 1u)); mon.Hyincefr_c = mon.buf_Hyincefr_c.data();
    mon.buf_Hyincefl_c = fdtd::make_device<fdtd::cacc_t>(((size_t)src.nz_line + 1u) * ((size_t)mon.nfreq + 1u)); mon.Hyincefl_c = mon.buf_Hyincefl_c.data();
    mon.buf_Exincefu_c = fdtd::make_device<fdtd::cacc_t>(((size_t)src.nz_line_ex + 1u) * ((size_t)mon.nfreq + 1u)); mon.Exincefu_c = mon.buf_Exincefu_c.data();
    mon.buf_Exincefd_c = fdtd::make_device<fdtd::cacc_t>(((size_t)src.nz_line_ex + 1u) * ((size_t)mon.nfreq + 1u)); mon.Exincefd_c = mon.buf_Exincefd_c.data();
    mon.buf_Hyeff_c = fdtd::make_device<fdtd::cacc_t>(((size_t)mon.nxf + 1u) * ((size_t)mon.nyf1 + 1u) * ((size_t)mon.nfreq + 1u)); mon.Hyeff_c = mon.buf_Hyeff_c.data();
    mon.buf_Hyefb_c = fdtd::make_device<fdtd::cacc_t>(((size_t)mon.nxf + 1u) * ((size_t)mon.nyf1 + 1u) * ((size_t)mon.nfreq + 1u)); mon.Hyefb_c = mon.buf_Hyefb_c.data();
    mon.buf_Exeff_c = fdtd::make_device<fdtd::cacc_t>(((size_t)mon.nxf + 1u) * ((size_t)mon.nyf1 + 1u) * ((size_t)mon.nfreq + 1u)); mon.Exeff_c = mon.buf_Exeff_c.data();
    mon.buf_Exefb_c = fdtd::make_device<fdtd::cacc_t>(((size_t)mon.nxf + 1u) * ((size_t)mon.nyf1 + 1u) * ((size_t)mon.nfreq + 1u)); mon.Exefb_c = mon.buf_Exefb_c.data();
    mon.buf_Hxeff_c = fdtd::make_device<fdtd::cacc_t>(((size_t)mon.nxf1 + 1u) * ((size_t)mon.nyf + 1u) * ((size_t)mon.nfreq + 1u)); mon.Hxeff_c = mon.buf_Hxeff_c.data();
    mon.buf_Hxefb_c = fdtd::make_device<fdtd::cacc_t>(((size_t)mon.nxf1 + 1u) * ((size_t)mon.nyf + 1u) * ((size_t)mon.nfreq + 1u)); mon.Hxefb_c = mon.buf_Hxefb_c.data();
    mon.buf_Eyeff_c = fdtd::make_device<fdtd::cacc_t>(((size_t)mon.nxf1 + 1u) * ((size_t)mon.nyf + 1u) * ((size_t)mon.nfreq + 1u)); mon.Eyeff_c = mon.buf_Eyeff_c.data();
    mon.buf_Eyefb_c = fdtd::make_device<fdtd::cacc_t>(((size_t)mon.nxf1 + 1u) * ((size_t)mon.nyf + 1u) * ((size_t)mon.nfreq + 1u)); mon.Eyefb_c = mon.buf_Eyefb_c.data();
    mon.buf_Hyefr_c = fdtd::make_device<fdtd::cacc_t>(((size_t)mon.nzf + 1u) * ((size_t)mon.nyf1 + 1u) * ((size_t)mon.nfreq + 1u)); mon.Hyefr_c = mon.buf_Hyefr_c.data();
    mon.buf_Hyefl_c = fdtd::make_device<fdtd::cacc_t>(((size_t)mon.nzf + 1u) * ((size_t)mon.nyf1 + 1u) * ((size_t)mon.nfreq + 1u)); mon.Hyefl_c = mon.buf_Hyefl_c.data();
    mon.buf_Ezefr_c = fdtd::make_device<fdtd::cacc_t>(((size_t)mon.nzf + 1u) * ((size_t)mon.nyf1 + 1u) * ((size_t)mon.nfreq + 1u)); mon.Ezefr_c = mon.buf_Ezefr_c.data();
    mon.buf_Ezefl_c = fdtd::make_device<fdtd::cacc_t>(((size_t)mon.nzf + 1u) * ((size_t)mon.nyf1 + 1u) * ((size_t)mon.nfreq + 1u)); mon.Ezefl_c = mon.buf_Ezefl_c.data();
    mon.buf_Hzefr_c = fdtd::make_device<fdtd::cacc_t>(((size_t)mon.nzf1 + 1u) * ((size_t)mon.nyf + 1u) * ((size_t)mon.nfreq + 1u)); mon.Hzefr_c = mon.buf_Hzefr_c.data();
    mon.buf_Hzefl_c = fdtd::make_device<fdtd::cacc_t>(((size_t)mon.nzf1 + 1u) * ((size_t)mon.nyf + 1u) * ((size_t)mon.nfreq + 1u)); mon.Hzefl_c = mon.buf_Hzefl_c.data();
    mon.buf_Eyefr_c = fdtd::make_device<fdtd::cacc_t>(((size_t)mon.nzf1 + 1u) * ((size_t)mon.nyf + 1u) * ((size_t)mon.nfreq + 1u)); mon.Eyefr_c = mon.buf_Eyefr_c.data();
    mon.buf_Eyefl_c = fdtd::make_device<fdtd::cacc_t>(((size_t)mon.nzf1 + 1u) * ((size_t)mon.nyf + 1u) * ((size_t)mon.nfreq + 1u)); mon.Eyefl_c = mon.buf_Eyefl_c.data();
    mon.buf_Hzefu_c = fdtd::make_device<fdtd::cacc_t>(((size_t)mon.nxf + 1u) * ((size_t)mon.nzf1 + 1u) * ((size_t)mon.nfreq + 1u)); mon.Hzefu_c = mon.buf_Hzefu_c.data();
    mon.buf_Hzefd_c = fdtd::make_device<fdtd::cacc_t>(((size_t)mon.nxf + 1u) * ((size_t)mon.nzf1 + 1u) * ((size_t)mon.nfreq + 1u)); mon.Hzefd_c = mon.buf_Hzefd_c.data();
    mon.buf_Exefu_c = fdtd::make_device<fdtd::cacc_t>(((size_t)mon.nxf + 1u) * ((size_t)mon.nzf1 + 1u) * ((size_t)mon.nfreq + 1u)); mon.Exefu_c = mon.buf_Exefu_c.data();
    mon.buf_Exefd_c = fdtd::make_device<fdtd::cacc_t>(((size_t)mon.nxf + 1u) * ((size_t)mon.nzf1 + 1u) * ((size_t)mon.nfreq + 1u)); mon.Exefd_c = mon.buf_Exefd_c.data();
    mon.buf_Hxefu_c = fdtd::make_device<fdtd::cacc_t>(((size_t)mon.nxf1 + 1u) * ((size_t)mon.nzf + 1u) * ((size_t)mon.nfreq + 1u)); mon.Hxefu_c = mon.buf_Hxefu_c.data();
    mon.buf_Hxefd_c = fdtd::make_device<fdtd::cacc_t>(((size_t)mon.nxf1 + 1u) * ((size_t)mon.nzf + 1u) * ((size_t)mon.nfreq + 1u)); mon.Hxefd_c = mon.buf_Hxefd_c.data();
    mon.buf_Ezefu_c = fdtd::make_device<fdtd::cacc_t>(((size_t)mon.nxf1 + 1u) * ((size_t)mon.nzf + 1u) * ((size_t)mon.nfreq + 1u)); mon.Ezefu_c = mon.buf_Ezefu_c.data();
    mon.buf_Ezefd_c = fdtd::make_device<fdtd::cacc_t>(((size_t)mon.nxf1 + 1u) * ((size_t)mon.nzf + 1u) * ((size_t)mon.nfreq + 1u)); mon.Ezefd_c = mon.buf_Ezefd_c.data();
}

// ===========================================================================
// MaterialGrid::advise: cudaMemAdvise(SetPreferredLocation) hints for the three material maps, the Drude
// auxiliary arrays Q and the Drude active-cell lists. Hints only, but the call order is kept.
// ===========================================================================
void MaterialGrid::advise(Grid& grid, Materials& mats, Fields& fld, int dev) {
    MaterialGrid& rho = *this;
    CUDA_HINT(cudaMemAdvise(rho.matEx, (((size_t)grid.Nx + 1u) * ((size_t)(grid.Nz + 1) + 1u) * ((size_t)(grid.Ny + 1) + 1u))*sizeof(unsigned char), cudaMemAdviseSetPreferredLocation, dev));
    CUDA_HINT(cudaMemAdvise(rho.matEz, (((size_t)(grid.Nx + 1) + 1u) * ((size_t)grid.Nz + 1u) * ((size_t)(grid.Ny + 1) + 1u))*sizeof(unsigned char), cudaMemAdviseSetPreferredLocation, dev));
    CUDA_HINT(cudaMemAdvise(rho.matEy, (((size_t)(grid.Nx + 1) + 1u) * ((size_t)(grid.Nz + 1) + 1u) * ((size_t)grid.Ny + 1u))*sizeof(unsigned char), cudaMemAdviseSetPreferredLocation, dev));
    if (fld.Qx_re) CUDA_HINT(cudaMemAdvise(fld.Qx_re, ((size_t)mats.cq_np*(size_t)rho.nDrudeEx) * sizeof(double), cudaMemAdviseSetPreferredLocation, dev));
    if (fld.Qx_im) CUDA_HINT(cudaMemAdvise(fld.Qx_im, ((size_t)mats.cq_np*(size_t)rho.nDrudeEx) * sizeof(double), cudaMemAdviseSetPreferredLocation, dev));
    if (fld.Qz_re) CUDA_HINT(cudaMemAdvise(fld.Qz_re, ((size_t)mats.cq_np*(size_t)rho.nDrudeEz) * sizeof(double), cudaMemAdviseSetPreferredLocation, dev));
    if (fld.Qz_im) CUDA_HINT(cudaMemAdvise(fld.Qz_im, ((size_t)mats.cq_np*(size_t)rho.nDrudeEz) * sizeof(double), cudaMemAdviseSetPreferredLocation, dev));
    if (fld.Qy_re) CUDA_HINT(cudaMemAdvise(fld.Qy_re, ((size_t)mats.cq_np*(size_t)rho.nDrudeEy) * sizeof(double), cudaMemAdviseSetPreferredLocation, dev));
    if (fld.Qy_im) CUDA_HINT(cudaMemAdvise(fld.Qy_im, ((size_t)mats.cq_np*(size_t)rho.nDrudeEy) * sizeof(double), cudaMemAdviseSetPreferredLocation, dev));
    if (rho.drudeExList) {
        CUDA_HINT(cudaMemAdvise(rho.drudeExList, ((size_t)rho.nDrudeEx) * sizeof(unsigned int), cudaMemAdviseSetPreferredLocation, dev));
    }
    if (rho.drudeEzList) {
        CUDA_HINT(cudaMemAdvise(rho.drudeEzList, ((size_t)rho.nDrudeEz) * sizeof(unsigned int), cudaMemAdviseSetPreferredLocation, dev));
    }
    if (rho.drudeEyList) {
        CUDA_HINT(cudaMemAdvise(rho.drudeEyList, ((size_t)rho.nDrudeEy) * sizeof(unsigned int), cudaMemAdviseSetPreferredLocation, dev));
    }
}

// ===========================================================================
// Boundary::advise: preferred-location hints for the six den_* arrays.
// ===========================================================================
void Boundary::advise(Grid& grid, int dev) {
    Boundary& bnd = *this;
    set_managed_advise(bnd.den_hx, ((size_t)grid.Nx + 1u) * sizeof(double), dev, true);
    set_managed_advise(bnd.den_hz, ((size_t)grid.Nz + 1u) * sizeof(double), dev, true);
    set_managed_advise(bnd.den_hy, ((size_t)grid.Ny + 1u) * sizeof(double), dev, true);
    set_managed_advise(bnd.den_ex, ((size_t)grid.Nx + 1u) * sizeof(double), dev, true);
    set_managed_advise(bnd.den_ez, ((size_t)grid.Nz + 1u) * sizeof(double), dev, true);
    set_managed_advise(bnd.den_ey, ((size_t)grid.Ny + 1u) * sizeof(double), dev, true);
}

// ===========================================================================
// Source::build_pulse_table: the source pulse of every step (nmax+1 entries) in device memory, plus a
// device-side step counter, so that a step can read its pulse on the device (needed for graph replay).
// Bitwise condition: the expression is the same as the host one in Engine::step, and is likewise evaluated
// in double and then converted to real_t. The host computation stays (r.ctx.pulse still uses it).
// ===========================================================================
void Source::build_pulse_table(const Grid& grid) {
    Source& src = *this;
    std::vector<fdtd::real_t> h_pulse((size_t)grid.nmax + 1u, fdtd::real_t(0));
    for (int n = 0; n <= grid.nmax; ++n) {
        h_pulse[(size_t)n] = (fdtd::real_t)(std::exp(-std::pow(((double)n * grid.dt - 4.0 * src.tau) / src.tau, 2.0)) * std::sin(src.wcenter * ((double)n * grid.dt - 4.0 * src.tau)));
    }
    src.buf_pulse_table = fdtd::make_device<fdtd::real_t>((size_t)grid.nmax + 1u);
    src.pulse_table = src.buf_pulse_table.data();
    CUDA_CHECK(cudaMemcpy(src.pulse_table, h_pulse.data(),
                          ((size_t)grid.nmax + 1u) * sizeof(fdtd::real_t), cudaMemcpyHostToDevice));
    src.buf_step_dev = fdtd::make_device<int>(1);
    src.step_dev = src.buf_step_dev.data();
}

// Opt-in, post-run evidence for source normalization (issue #193). Copy the
// actual device table, not a re-created fp32 waveform. No time-loop arithmetic
// or source parameters change. snc is the raw injected-H pulse DFT, not the DFT
// of a propagated incident-line E field. Rows are unweighted sums (no dt factor).
static bool write_incident_diagnostics(const Grid& grid, const Source& src,
                                       const Monitor& mon, int first, int last) {
    const char* enabled = std::getenv("FDTD_INCIDENT_DIAGNOSTICS");
    if (!enabled || std::strcmp(enabled, "1") != 0) return true;
    if (first != 1 || last < first || last > grid.nmax) {
        std::fprintf(stderr, "[INCIDENT] diagnostic requires a complete pass starting at step 1\n");
        return false;
    }
    std::vector<fdtd::real_t> pulse((size_t)last + 1u);
    CUDA_CHECK(cudaMemcpy(pulse.data(), src.pulse_table, pulse.size() * sizeof(fdtd::real_t), cudaMemcpyDeviceToHost));
    FILE* f = std::fopen("incident_pulse.dat", "w");
    if (!f) return false;
    std::fprintf(f, "# step actual_device_sample pre_narrowing_double_sample\n");
    for (int n = first; n <= last; ++n) {
        const double ideal = std::exp(-std::pow(((double)n * grid.dt - 4.0 * src.tau) / src.tau, 2.0)) * std::sin(src.wcenter * ((double)n * grid.dt - 4.0 * src.tau));
        std::fprintf(f, "%d %.17e %.17e\n", n, (double)pulse[(size_t)n], ideal);
    }
    const bool pulse_error = std::ferror(f) != 0;
    const int pulse_close = std::fclose(f);
    if (pulse_error || pulse_close != 0) return false;
    f = std::fopen("incident_source.dat", "w");
    if (!f) return false;
    std::fprintf(f, "# dt_s=%.17e tau_s=%.17e wcenter_rad_s=%.17e wmin_rad_s=%.17e wmax_rad_s=%.17e steps=%d real_bytes=%zu\n",
                 grid.dt, src.tau, src.wcenter, src.wmin, src.wmax, last, sizeof(fdtd::real_t));
    std::fprintf(f, "# lambda_nm omega_rad_s snc_real snc_imag snc_abs2 wstep_real wstep_imag\n");
    for (int nf = 1; nf <= mon.nfreq; ++nf) {
        const auto z = mon.snc[nf];
        std::fprintf(f, "%.17e %.17e %.17e %.17e %.17e %.17e %.17e\n",
                     mon.lambda_nm[nf], mon.omega[nf], z.real(), z.imag(),
                     (z * thrust::conj(z)).real(), mon.wstep[nf].real(), mon.wstep[nf].imag());
    }
    const bool source_error = std::ferror(f) != 0;
    const int source_close = std::fclose(f);
    if (source_error || source_close != 0) return false;
    std::printf("[INCIDENT] retained incident_source.dat and incident_pulse.dat: %d frequencies, steps 1..%d, source unchanged\n", mon.nfreq, last);
    return true;
}

// ===========================================================================
// Source::advise: preferred-location hints for the incident-line coefficients.
void Source::advise(Grid& grid, int dev) {
    Source& src = *this;
    set_managed_advise(src.caexinc, ((size_t)(grid.Nz + 1) + 1u) * sizeof(double), dev, true);
    set_managed_advise(src.cbexinc, ((size_t)(grid.Nz + 1) + 1u) * sizeof(double), dev, true);
    set_managed_advise(src.dahyinc, ((size_t)grid.Nz + 1u) * sizeof(double), dev, true);
    set_managed_advise(src.dbhyinc, ((size_t)grid.Nz + 1u) * sizeof(double), dev, true);
    set_managed_advise(src.caexr, ((size_t)src.pm + 1u) * sizeof(double), dev, true);
    set_managed_advise(src.cbexr, ((size_t)src.pm + 1u) * sizeof(double), dev, true);
    set_managed_advise(src.caexl, ((size_t)src.pm + 1u) * sizeof(double), dev, true);
    set_managed_advise(src.cbexl, ((size_t)src.pm + 1u) * sizeof(double), dev, true);
    set_managed_advise(src.dahyr, ((size_t)(src.pm - 1) + 1u) * sizeof(double), dev, true);
    set_managed_advise(src.dbhyr, ((size_t)(src.pm - 1) + 1u) * sizeof(double), dev, true);
    set_managed_advise(src.dahyl, ((size_t)(src.pm - 1) + 1u) * sizeof(double), dev, true);
    set_managed_advise(src.dbhyl, ((size_t)(src.pm - 1) + 1u) * sizeof(double), dev, true);
}

// ===========================================================================
// MaterialGrid::promote: move the material maps and Drude lists to device memory, refresh the pointers.
// ===========================================================================
void MaterialGrid::promote() {
    MaterialGrid& rho = *this;
    rho.buf_matEx.promote_to_device(); rho.matEx = rho.buf_matEx.data();
    rho.buf_matEz.promote_to_device(); rho.matEz = rho.buf_matEz.data();
    rho.buf_matEy.promote_to_device(); rho.matEy = rho.buf_matEy.data();
    if (rho.drudeExList) { rho.buf_drudeExList.promote_to_device(); rho.drudeExList = rho.buf_drudeExList.data(); }
    if (rho.drudeEzList) { rho.buf_drudeEzList.promote_to_device(); rho.drudeEzList = rho.buf_drudeEzList.data(); }
    if (rho.drudeEyList) { rho.buf_drudeEyList.promote_to_device(); rho.drudeEyList = rho.buf_drudeEyList.data(); }
    rho.passiveEx.promote(); rho.passiveEz.promote(); rho.passiveEy.promote();
}

// ===========================================================================
// Source::promote: move the incident-line coefficients to device memory and refresh the pointers.
// ===========================================================================
void Source::promote() {
    Source& src = *this;
    src.buf_caexinc.promote_to_device(); src.caexinc = src.buf_caexinc.data();
    src.buf_cbexinc.promote_to_device(); src.cbexinc = src.buf_cbexinc.data();
    src.buf_dahyinc.promote_to_device(); src.dahyinc = src.buf_dahyinc.data();
    src.buf_dbhyinc.promote_to_device(); src.dbhyinc = src.buf_dbhyinc.data();
    src.buf_caexr.promote_to_device(); src.caexr = src.buf_caexr.data();
    src.buf_cbexr.promote_to_device(); src.cbexr = src.buf_cbexr.data();
    src.buf_caexl.promote_to_device(); src.caexl = src.buf_caexl.data();
    src.buf_cbexl.promote_to_device(); src.cbexl = src.buf_cbexl.data();
    src.buf_dahyr.promote_to_device(); src.dahyr = src.buf_dahyr.data();
    src.buf_dbhyr.promote_to_device(); src.dbhyr = src.buf_dbhyr.data();
    src.buf_dahyl.promote_to_device(); src.dahyl = src.buf_dahyl.data();
    src.buf_dbhyl.promote_to_device(); src.dbhyl = src.buf_dbhyl.data();
}

// ===========================================================================
// Monitor::promote: move phase and wstep to device memory. The caller synchronises right after.
// ===========================================================================
void Monitor::promote() {
    Monitor& mon = *this;
    mon.buf_phase.promote_to_device(); mon.phase = mon.buf_phase.data();
    mon.buf_wstep.promote_to_device(); mon.wstep = mon.buf_wstep.data();
}

// ===========================================================================
// check_geometry: the scatterer must lie completely inside the NTFF flux box (which lies inside the TF/SF
// box), with a margin of at least 2 cells. Otherwise the TF/SF surface cuts the scatterer and the flux box
// misses part of the scattered power, and the numbers are silently wrong. Below 8 cells a warning about
// near-field truncation is printed. The check runs along x (cubic grid, centred scatterer); with the x
// PEC plane (FDTD_SYM_X) only the hi side exists. Returns EXIT_FAILURE on failure.
// A free function on purpose: it tests the geometry against the measurement box, which belongs to the
// geometry layer rather than to Monitor.
// ===========================================================================
static int check_geometry(Grid& grid, Monitor& mon, double ic, double radius, double core_radius, SceneCase scene_case) {
    if (grid.graded) {   // the fine block covers the sphere + pad by construction (graded_open.hpp); report distances
        const double d_flux = grid.pEx[grid.Nx + 2 - mon.ntff], d_fine = grid.pEx[grid.gx.c + grid.gx.q];
        std::printf("Geometry: radius = %.3f nm on the graded grid: fine cells up to %.3f nm from the centre, NTFF flux box "
                    "at %.3f nm (%.3f nm beyond the surface)\n", radius * 1e9, d_fine * 1e9, d_flux * 1e9, (d_flux - radius) * 1e9);
        if (scene_case == SCENE_DRUDE_SHELL_CORE) std::printf("          core radius = %.3f nm\n", core_radius * 1e9);
        return 0;
    }
    {
        const double r_cells   = radius / grid.dx;
        const double cen       = ic;   // = (Nx+2)/2, or 1 on the x PEC plane
        const double lo_needed = cen - r_cells;
        const double hi_needed = cen + r_cells;
        const double lo_box    = (double)mon.ntff;
        const double hi_box    = (double)(grid.Nx + 2 - mon.ntff);
        // With the x PEC plane only the hi side is checked.
        const double margin    = g_sym_x ? (hi_box - hi_needed) : std::min(lo_needed - lo_box, hi_box - hi_needed);
        std::printf("Geometry: radius = %.3f nm (%.1f cells), centre cell %.1f\n",
                    radius * 1e9, r_cells, cen);
        if (scene_case == SCENE_DRUDE_SHELL_CORE)
            std::printf("          core radius = %.3f nm\n", core_radius * 1e9);
        std::printf("          NTFF flux box spans cells %.0f .. %.0f ; scatterer spans %.1f .. %.1f"
                    "  -> margin %.1f cells\n", lo_box, hi_box, lo_needed, hi_needed, margin);
        if (margin < 2.0) {
            std::fprintf(stderr,
                "\nFATAL: the scatterer does not lie fully inside the NTFF flux box (margin %.1f cells, at least 2 required).\n"
                "  The TFSF surface would cut through the scatterer, and the cross sections would be silently wrong.\n"
                "  radius = %.1f nm with grid.dy = %.1f nm requires grid.gridN >= %d.\n\n",
                margin, radius * 1e9, grid.dx * 1e9,
                (int)std::ceil(2.0 * (r_cells + mon.ntff + 2.0) - 2.0));
            return EXIT_FAILURE;
        }
        if (margin < 8.0)
            std::fprintf(stderr, "WARNING: the scatterer is only %.1f cells from the flux box; near-field truncation error is possible.\n", margin);
    }
    return 0;
}

// ===========================================================================
// bind_monitors: hand the Monitor buffers, geometry counts and launch configurations to the running-DFT
// backend (RunningDftFluxBox). The one-to-one copying is deliberate: it shows that the data (Monitor) and
// the behaviour (RunningDftFluxBox) are not merged yet.
// ===========================================================================
static void bind_monitors(RunningDftFluxBox& monitors, const Grid& grid, const MaterialGrid& rho,
                          const Boundary& bnd, const Source& src, const Monitor& mon,
                          const std::vector<Dom>& dom, const Engine& eng, MgCtx& mg) {
    const Fields& fld = *dom[0].fld;   // MG1b: the field views below are slab 0's; every slab's go into monitors.dom
    monitors.phase = mon.phase;
    monitors.wstep = mon.wstep;
    monitors.snc = mon.snc;
    monitors.Hyinceff_c = mon.Hyinceff_c;
    monitors.Hyincefb_c = mon.Hyincefb_c;
    monitors.Exinceff_c = mon.Exinceff_c;
    monitors.Exincefb_c = mon.Exincefb_c;
    monitors.Hyinc = src.Hyinc;
    monitors.Exinc = src.Exinc;
    monitors.pulse_table = src.pulse_table;   // device pulse table
    monitors.step_dev = src.step_dev;   // device step counter
    monitors.stream = eng.stream;   // same stream as the field kernels
    monitors.Hyincefr_c = mon.Hyincefr_c;
    monitors.Hyincefl_c = mon.Hyincefl_c;
    monitors.Exincefu_c = mon.Exincefu_c;
    monitors.Exincefd_c = mon.Exincefd_c;
    monitors.v_Hyeff_c = mon.v_Hyeff_c;
    monitors.v_Hyefb_c = mon.v_Hyefb_c;
    monitors.v_Exeff_c = mon.v_Exeff_c;
    monitors.v_Exefb_c = mon.v_Exefb_c;
    monitors.v_Hy = fld.v_Hy;
    monitors.v_Ex = fld.v_Ex;
    monitors.v_Hxeff_c = mon.v_Hxeff_c;
    monitors.v_Hxefb_c = mon.v_Hxefb_c;
    monitors.v_Eyeff_c = mon.v_Eyeff_c;
    monitors.v_Eyefb_c = mon.v_Eyefb_c;
    monitors.v_Hx = fld.v_Hx;
    monitors.v_Ey = fld.v_Ey;
    monitors.v_Hyefr_c = mon.v_Hyefr_c;
    monitors.v_Hyefl_c = mon.v_Hyefl_c;
    monitors.v_Ezefr_c = mon.v_Ezefr_c;
    monitors.v_Ezefl_c = mon.v_Ezefl_c;
    monitors.v_Ez = fld.v_Ez;
    monitors.v_Hzefr_c = mon.v_Hzefr_c;
    monitors.v_Hzefl_c = mon.v_Hzefl_c;
    monitors.v_Eyefr_c = mon.v_Eyefr_c;
    monitors.v_Eyefl_c = mon.v_Eyefl_c;
    monitors.v_Hz = fld.v_Hz;
    monitors.v_Hzefu_c = mon.v_Hzefu_c;
    monitors.v_Hzefd_c = mon.v_Hzefd_c;
    monitors.v_Exefu_c = mon.v_Exefu_c;
    monitors.v_Exefd_c = mon.v_Exefd_c;
    monitors.v_Hxefu_c = mon.v_Hxefu_c;
    monitors.v_Hxefd_c = mon.v_Hxefd_c;
    monitors.v_Ezefu_c = mon.v_Ezefu_c;
    monitors.v_Ezefd_c = mon.v_Ezefd_c;
    monitors.nfreq = mon.nfreq;
    monitors.Nz = grid.Nz;
    monitors.ntff = mon.ntff;
    monitors.nz_line = src.nz_line;
    monitors.nz_line_ex = src.nz_line_ex;
    monitors.nxf = mon.nxf;
    monitors.nyf1 = mon.nyf1;
    monitors.Ny = grid.Ny;
    monitors.tff = mon.tff;
    monitors.nxf1 = mon.nxf1;
    monitors.nyf = mon.nyf;
    monitors.nzf = mon.nzf;
    monitors.Nx = grid.Nx;
    monitors.nzf1 = mon.nzf1;
    monitors.gNf = eng.gNf;
    monitors.gIncHx = eng.gIncHx;
    monitors.bAcc2 = eng.bAcc2;
    monitors.gIncEy = eng.gIncEy;
    // Outer flux box (QSCA2), set up here because all geometry counts are known now. Does nothing unless
    // FDTD_QSCA2 is set.
    monitors.sca2.setup(grid.Nx, grid.Nz, grid.Ny, mon.nfreq);
    monitors.gXY1 = eng.gXY1;
    monitors.bAcc3 = eng.bAcc3;
    monitors.gXY2 = eng.gXY2;
    monitors.gXZ1 = eng.gXZ1;
    monitors.gXZ2 = eng.gXZ2;
    monitors.gYZ1 = eng.gYZ1;
    monitors.gYZ2 = eng.gYZ2;
    // MG1b: the slabs' field views and shares of the face launches (main box; plan_domains also plans sca2's)
    monitors.dom.clear();
    for (const Dom& D : dom) {
        DomAcc A; const Fields& F = *D.fld;
        A.v_Hx = F.v_Hx; A.v_Hz = F.v_Hz; A.v_Hy = F.v_Hy; A.v_Ex = F.v_Ex; A.v_Ez = F.v_Ez; A.v_Ey = F.v_Ey;
        A.i0 = D.i0; A.Nxd = D.Nx;
        // MG3: the slab's device, stream and that device's phase table / step counter (one device: q = 0, scope -1,
        // eng.stream, mon.phase, src.step_dev -- the pointers the single-device launches use)
        A.q = D.q; A.scope = D.scope; A.stream = D.stream; A.phase = mg.dev[D.q].phase; A.step_dev = mg.dev[D.q].step_dev;
        monitors.dom.push_back(A);
    }
    monitors.plan_domains();
    monitors.mg_replicate(mg);   // MG3: rep[0] = the views above; replicas on the other devices (main box and outer box)
}

// ===========================================================================
// write_result: the spectra go into an in-memory SpectraResult first; writing the file is a separate,
// optional step, so Python bindings and sweep / optimisation loops can use the object without touching
// disk. Values and file format must stay bit-identical.
// spectra_filename is taken as a reference to the array, not as char*: the body uses
// sizeof(spectra_filename), which with a pointer would silently become 8 and truncate the name.
// ===========================================================================
static int write_result(const Monitor& mon, const char* scene_name, char (&spectra_filename)[256]) {
    int nf;
    fdtd::SpectraResult spectra;
    spectra.lambda_nm.reserve((size_t)mon.nfreq);
    spectra.ext.reserve((size_t)mon.nfreq);
    spectra.abs.reserve((size_t)mon.nfreq);
    spectra.sca.reserve((size_t)mon.nfreq);
    for (nf = 1; nf <= mon.nfreq; ++nf) {
        spectra.lambda_nm.push_back(mon.lambda_nm[nf]);
        spectra.ext.push_back(mon.EXT[nf]);
        spectra.abs.push_back(mon.ABSX[nf]);
        spectra.sca.push_back(mon.SCA[nf]);
    }

    std::snprintf(spectra_filename, sizeof(spectra_filename), "fdtd_spectra_opt20_baselinecli_%s.dat", scene_name);
    if (!fdtd::write_spectra(spectra, spectra_filename)) {
        std::fprintf(stderr, "Failed to open %s\n", spectra_filename);
        return EXIT_FAILURE;
    }
    std::printf("Saved spectra to %s\nDone.\n", spectra_filename);
    CUDA_CHECK(cudaDeviceSynchronize());
    return 0;
}

// ===========================================================================
// struct Simulation: the state of one open-space run; setup(), run(), finish().
//
// Member declaration order is construction order and matters:
//   mat_table is constructed first and destroyed last (its destructor zeroes the __constant__ material table);
//   the cudaEventCreate calls of StepTiming run before cudaSetDevice in setup().
// run_status starts as Completed; run() sets Cancelled when a step callback stops the loop.
// ===========================================================================
struct Simulation {
    MaterialTableGuard mat_table;   // owner of the __constant__ material table
    // -----------------------------------------------------------------
    // Buffer ownership: every buffer is a DeviceBuffer owned by these objects, so repeated runs in one
    // process (e.g. through Python bindings) do not leak. The raw pointers are .data() aliases used
    // downstream. A DeviceBuffer never goes into kernel arguments: a pointer inside a struct loses the
    // __restrict__ benefit in nvcc and makes the H kernels 2.4-3.4 % slower.
    // -----------------------------------------------------------------
    Monitor mon{};   // running-DFT monitor data
    Fields fld{};   // fields: the only state that changes every step
    Source src{};   // TF/SF source and 1D incident line
    Boundary bnd{};   // CPML on six faces
    MaterialGrid rho{};   // material maps and Drude active-cell lists
    // The buffers that make up the evolving state (non-owning; pointers are read at capture time).
    fdtd::BufferRegistry registry;
    const fdtd::coeff_t pi = 3.14159265358979;
    const fdtd::coeff_t c = 2.99792458e8;
    // CODATA 2018 eps0. c, eps0 and mu0 must be mutually consistent: with a rounded 8.85e-12,
    // 1/sqrt(eps0 mu0) = 2.99864e8, so the update equations would propagate 0.024 % faster than the c used
    // for omega = 2 pi c / lambda and dt, while the Mie reference does not use eps0 at all. The result is an
    // effective wavelength mislabel of about 0.1 nm, largest on steep resonance edges. setup() checks this.
    const fdtd::coeff_t epso = 8.8541878128e-12;
    const fdtd::coeff_t muo = 4.0 * pi * 1.0e-7;
    Grid grid{};   // grid and time axis

    Materials mats{};   // material coefficients and centered-Q host tables
    double radius, core_radius;
    
    double ic, kc, jc;   // scatterer centre in cells along x, z, y
    SceneCase scene_case;
    const char* scene_name;
    char spectra_filename[256];


    double pulse;
    double runtime_sec;
    int n;   // time-step counter
    int nfreq_cfg;
    clock_t start_clock, end_clock;
    // StepTiming holds ScopedEvents: created on construction, destroyed on destruction, implicitly
    // converted to cudaEvent_t.
    StepTiming tim{};   // group timing (not simulation state, not in the registry)
    // Geometry parameters from the CLI; defaults come from fdtd::Config (config.hpp).
    double dy_nm_cfg, radius_nm_cfg, core_radius_nm_cfg;
    fdtd::Config cfg;
    Geometry geom;   // geometry (SDF shapes), built from scene_case
    Engine eng{};   // kernel launch configurations




    // MG1b: the x slabs (open_domain.hpp). One slab = the whole grid, pointing at fld / rho above; more slabs own
    // their own Fields / MaterialGrid. The halo copies, the split rule and the bug hooks are described there.
    std::vector<Dom> dom;
    bool mg_bug_local_i = false;   // FDTD_OPEN_MG_BUG=local_i: the host leaves the x-CPML thresholds and coefficient pointers unshifted (kb = 0)
    // MG3: the devices (FDTD_OPEN_DEVICES; one entry with one device), their streams / events / replicas
    MgCtx mg;
    dpw::Source dpw_src;   // discrete plane wave (oblique incidence), opt-in
    FieldProbe prb{};   // debug probe (not simulation state, not in the registry)
    fdtd::RunOptions run_opts;
    RunningDftFluxBox monitors;
    ChunkedGemmFluxBox chunked;   // chunked-GEMM DFT backend
    DesignDev des;                                   // --design: design samples and sources (empty without --design)
    std::vector<std::unique_ptr<RegionDft> > des_regions;   // --design: the region DFT monitors, one per region
    std::vector<int32_t> des_nf;                     // --design: monitor table indices of the design frequencies
    fdtd::IDftBackend* dft = nullptr;   // backend used by this run
    fdtd::RunStatus run_status = fdtd::RunStatus::Completed;
    // run metadata for build_info.txt (host only; nothing else reads them)
    bool graph_used = false;       // the time loop replayed a CUDA Graph (FDTD_GRAPH=1)
    int  first_step = 1, last_step = 0;   // steps of this pass: first_step..last_step (a rerun pass starts at K+1)
    void write_build_info() const;

    int setup(int argc, char** argv);
    int run(RerunTest* rerun);
    int finish();
};

// ===========================================================================
// Fields::allocate: the six field arrays and the E array sizes. The *_prev arrays of the Drude update are
// allocated later (allocate_dispersive), once the Drude cell counts are known.
// ===========================================================================
void Fields::allocate(Grid& grid) {
    Fields& fld = *this;
    fld.nExTot = ((size_t)grid.Nx + 1u) * ((size_t)(grid.Nz + 1) + 1u) * ((size_t)(grid.Ny + 1) + 1u);
    fld.nEzTot = ((size_t)(grid.Nx + 1) + 1u) * ((size_t)grid.Nz + 1u) * ((size_t)(grid.Ny + 1) + 1u);
    fld.nEyTot = ((size_t)(grid.Nx + 1) + 1u) * ((size_t)(grid.Nz + 1) + 1u) * ((size_t)grid.Ny + 1u);
    fld.buf_Hx = fdtd::make_device<fdtd::real_t>(((size_t)(grid.Nx + 1) + 1u) * ((size_t)grid.Nz + 1u) * ((size_t)grid.Ny + 1u)); fld.Hx = fld.buf_Hx.data();
    fld.buf_Hz = fdtd::make_device<fdtd::real_t>(((size_t)grid.Nx + 1u) * ((size_t)(grid.Nz + 1) + 1u) * ((size_t)grid.Ny + 1u)); fld.Hz = fld.buf_Hz.data();
    fld.buf_Hy = fdtd::make_device<fdtd::real_t>(((size_t)grid.Nx + 1u) * ((size_t)grid.Nz + 1u) * ((size_t)(grid.Ny + 1) + 1u)); fld.Hy = fld.buf_Hy.data();
    fld.buf_Ex = fdtd::make_device<fdtd::real_t>(fld.nExTot); fld.Ex = fld.buf_Ex.data();
    fld.buf_Ez = fdtd::make_device<fdtd::real_t>(fld.nEzTot); fld.Ez = fld.buf_Ez.data();
    fld.buf_Ey = fdtd::make_device<fdtd::real_t>(fld.nEyTot); fld.Ey = fld.buf_Ey.data();
    fld.Ex_prev = nullptr;
    fld.Ez_prev = nullptr;
    fld.Ey_prev = nullptr;
}

// ===========================================================================
// MaterialGrid::allocate: the three material maps (managed memory; moved to the device later by promote()).
// ===========================================================================
void MaterialGrid::allocate(Grid& grid) {
    MaterialGrid& rho = *this;
    rho.buf_matEx = fdtd::make_managed<unsigned char>(((size_t)grid.Nx + 1u) * ((size_t)(grid.Nz + 1) + 1u) * ((size_t)(grid.Ny + 1) + 1u)); rho.matEx = rho.buf_matEx.data();
    rho.buf_matEz = fdtd::make_managed<unsigned char>(((size_t)(grid.Nx + 1) + 1u) * ((size_t)grid.Nz + 1u) * ((size_t)(grid.Ny + 1) + 1u)); rho.matEz = rho.buf_matEz.data();
    rho.buf_matEy = fdtd::make_managed<unsigned char>(((size_t)(grid.Nx + 1) + 1u) * ((size_t)(grid.Nz + 1) + 1u) * ((size_t)grid.Ny + 1u)); rho.matEy = rho.buf_matEy.data();
}

// ===========================================================================
// Materials::build: Drude parameters (with the FDTD_DRUDE_GAMMA override and its range check), the
// centered-Q ADE pole coefficients (Tustin), the passivity and CFL checks, and the eight material slots with
// their ca / cb / cc host mirrors. The __constant__ table upload (mat_table.upload) is left to the caller,
// which owns the table's lifetime. Returns EXIT_FAILURE on invalid input.
// ===========================================================================
int Materials::build(Grid& grid, fdtd::coeff_t epso, fdtd::coeff_t c) {
    Materials& mats = *this;
    mats.wp = 1.5779137936666154e16;
    mats.epsr = 9.04603;
    mats.rd = 5.0e13;
    if (g_struct_on && g_struct_drude >= 0) {   // structure file: an inline "drude" material replaces the built-in values
        const fdtd::structure::Material& M = g_struct.materials[(size_t)g_struct_drude];
        mats.wp = M.wp; mats.epsr = M.eps_inf; mats.rd = M.gamma;
    }
    // FDTD_DRUDE_GAMMA overrides the Drude damping (default 5.0e13 rad/s). This scans the resonance Q with
    // geometry, resolution, dt and resonance wavelength all fixed (Mie: gamma 1.25e13..4e14 gives
    // Q 113.5..11.1 while the peak moves only from 401.11 to 401.30 nm). Unset, rd stays 5.0e13 and the
    // results must be bitwise identical.
    if (const char* e_gam = std::getenv("FDTD_DRUDE_GAMMA")) {
        const double g_in = std::atof(e_gam);
        if (!(g_in > 0.0) || g_in > 1.0e16) {
            std::fprintf(stderr,
                "\nFATAL: FDTD_DRUDE_GAMMA=%s is outside the valid range (0, 1e16] rad/s.\n\n", e_gam);
            return EXIT_FAILURE;
        }
        mats.rd = g_in;
    }
    std::printf("Drude: wp=%.10e  eps_inf=%.6f  gamma=%.6e rad/s%s\n",
                mats.wp, mats.epsr, mats.rd,
                std::getenv("FDTD_DRUDE_GAMMA") ? "   [FDTD_DRUDE_GAMMA override]" : "");
    mats.y_plrc = mats.rd * grid.dt;
    mats.a_plrc = std::exp(-mats.y_plrc);
    mats.one_minus_a = 1.0 - mats.a_plrc;
    mats.wp_over_gamma_sq = (mats.wp * mats.wp) / (mats.rd * mats.rd);
    // The PLRC coefficients are not used. Zero makes make_drude_material reduce to ca = 1,
    // cb = dt/(eps0 eps_bg)/eps_inf.
    mats.chi0 = mats.xi0 = mats.dchi0 = mats.dxi0 = 0.0; mats.Cret = 0.0;
    {   // centered-Q ADE: the Drude term as two real poles (Tidy3D pole-residue convention)
        mats.cq_np    = 2;
        mats.cq_cbvac = grid.dt / (epso * mats.eps_bg);
        double a_re[FDTD_CQ_MAXP] = {}, a_im[FDTD_CQ_MAXP] = {};
        double c_re[FDTD_CQ_MAXP] = {}, c_im[FDTD_CQ_MAXP] = {};
        a_re[0] = -mats.rd;                                a_re[1] = 0.0;
        c_re[0] = -(mats.wp*mats.wp)/(2.0*mats.rd);        c_re[1] = -c_re[0];
        // With FDTD_MATERIAL_JSON unset, the values above define the built-in Drude, and everything
        // downstream (Tustin, passivity, denE, CFL, real_only, upload) must be bitwise identical.
        if (const char* mj = std::getenv("FDTD_MATERIAL_JSON")) {
            CqFile f;
            if (!cq_load_json(mj, &f)) { std::fprintf(stderr, "FATAL: failed to load material file: %s\n", mj); return EXIT_FAILURE; }
            if (f.is_drude) {
                mats.wp = f.wp; mats.rd = f.gamma; mats.epsr = f.eps_inf;
                mats.cq_np = 2;
                a_re[0] = -mats.rd; a_im[0] = 0.0; a_re[1] = 0.0; a_im[1] = 0.0;
                c_re[0] = -(mats.wp*mats.wp)/(2.0*mats.rd); c_im[0] = 0.0;
                c_re[1] = -c_re[0];                          c_im[1] = 0.0;
                std::printf("[MATJSON] %s  model=drude  wp=%.17e  gamma=%.17e  eps_inf=%.17e\n",
                            mj, mats.wp, mats.rd, mats.epsr);
            } else {
                mats.epsr = f.eps_inf; mats.cq_np = f.np;
                for (int m = 0; m < f.np; ++m) {
                    a_re[m] = f.ar[m]; a_im[m] = f.ai[m];
                    c_re[m] = f.cr[m]; c_im[m] = f.ci[m];
                }
                g_matjson_pole_residue = true;   // read by the FDTD_VOLMON=vol guard
                std::printf("[MATJSON] %s  model=pole_residue  np=%d  eps_inf=%.17e\n", mj, f.np, f.eps_inf);
                for (int m = 0; m < f.np; ++m)
                    std::printf("[MATJSON]   pole %d  a=(%.17e,%.17e)  c=(%.17e,%.17e)\n",
                                m, a_re[m], a_im[m], c_re[m], c_im[m]);
            }
        }
        for (int m = 0; m < mats.cq_np; ++m) {   // kept for the volume monitor (host only, no effect on the update)
            mats.cq_pa_re[m] = a_re[m]; mats.cq_pa_im[m] = a_im[m]; mats.cq_pc_re[m] = c_re[m]; mats.cq_pc_im[m] = c_im[m];
        }
        double sum_beta_re = 0.0;
        for (int m = 0; m < mats.cq_np; ++m) {
            // den = 1 - a dt/2 ; alpha = (1 + a dt/2)/den ; beta = (c dt/2)/den
            const double dr = 1.0 - 0.5*a_re[m]*grid.dt, di = -0.5*a_im[m]*grid.dt;
            const double nr = 1.0 + 0.5*a_re[m]*grid.dt, ni =  0.5*a_im[m]*grid.dt;
            const double d2 = dr*dr + di*di;
            mats.cq_ar[m] = (nr*dr + ni*di)/d2;
            mats.cq_ai[m] = (ni*dr - nr*di)/d2;
            const double br = 0.5*c_re[m]*grid.dt, bi = 0.5*c_im[m]*grid.dt;
            mats.cq_br[m] = (br*dr + bi*di)/d2;
            mats.cq_bi[m] = (bi*dr - br*di)/d2;
            sum_beta_re += mats.cq_br[m];
        }
        mats.cq_denE = mats.epsr + 2.0*sum_beta_re;
        std::printf("centered-Q: np=%d  eps_inf=%.9f  denE=%.17e  cbvac=%.17e\n",
                    mats.cq_np, mats.epsr, mats.cq_denE, mats.cq_cbvac);
        for (int m = 0; m < mats.cq_np; ++m)
            std::printf("   pole %d: a=(%.10e,%.10e)  alpha=(%.17e,%.17e)  beta=(%.17e,%.17e)  |alpha|=%.17e\n",
                        m, a_re[m], a_im[m], mats.cq_ar[m], mats.cq_ai[m], mats.cq_br[m], mats.cq_bi[m],
                        std::sqrt(mats.cq_ar[m]*mats.cq_ar[m] + mats.cq_ai[m]*mats.cq_ai[m]));

        // Passivity: Tustin maps the left half-plane exactly into the unit circle, so |alpha| > 1 means a
        // non-passive pole.
        for (int m = 0; m < mats.cq_np; ++m) {
            const double am = std::sqrt(mats.cq_ar[m]*mats.cq_ar[m] + mats.cq_ai[m]*mats.cq_ai[m]);
            if (!(am <= 1.0 + 1.0e-12)) {
                std::fprintf(stderr, "FATAL: |alpha_%d| = %.17g > 1 - pole is not passive (Re(a)>0)\n", m, am);
                return EXIT_FAILURE;
            }
        }
        if (!(mats.cq_denE > 0.0)) {
            std::fprintf(stderr, "FATAL: centered-Q denominator denE = %.17g is not positive\n", mats.cq_denE);
            return EXIT_FAILURE;
        }
        // Stability: the ADE part of centered-Q is unconditionally stable, so the CFL condition reduces to
        // that of non-dispersive Yee. It is bound by the smallest eps in the grid, not by the metal's eps_inf.
        const double eps_min = std::min(std::min(mats.eps_bg, mats.eps_core), mats.epsr);
        const double S   = c * grid.dt / grid.hmin;   // hmin: the smallest cell (uniform: dx itself)
        const double nu2 = 3.0 * S * S / eps_min;
        std::printf("      stability (centered-Q): S=%.9f  eps_min=%.6f  nu^2=3S^2/eps_min=%.9f"
                    "  limit=1  margin=%.3f%%\n", S, eps_min, nu2, (1.0 - nu2)*100.0);
        if (nu2 > 1.0) {
            std::fprintf(stderr, "FATAL: centered-Q stability condition violated (3S^2/eps_min > 1)\n");
            return EXIT_FAILURE;
        }
        // All a and c real => Q_im is identically 0 and is neither allocated nor read or written.
        mats.cq_real_only = 1;
        for (int m = 0; m < mats.cq_np; ++m)
            if (mats.cq_ai[m] != 0.0 || mats.cq_bi[m] != 0.0) mats.cq_real_only = 0;
        // FDTD_FORCE_COMPLEX_PATH: test hook that forces the complex branch with real poles. alpha_im and Q_im
        // are 0, so the extra terms subtract exactly 0.0 and the results must be bitwise identical. (Setting
        // a_i = +0.0 would not do this: +0.0 == 0.0, so the detection above would still set real_only = 1.)
        if (const char* fc = std::getenv("FDTD_FORCE_COMPLEX_PATH"))
            if (std::atoi(fc) != 0) {
                mats.cq_real_only = 0;
                std::printf("[FORCE_COMPLEX] real_only forced to 0 (the poles are still all real)\n");
            }
        std::printf("      real_only=%d (1 = all poles real; Q_im is neither allocated nor read/written)\n", mats.cq_real_only);
        upload_cq_constants(mats.cq_np, mats.epsr, mats.cq_denE, mats.cq_cbvac, mats.cq_ar, mats.cq_ai, mats.cq_br, mats.cq_bi, mats.cq_real_only);
    }

    for (int m = 0; m < 8; ++m) {
        mats.materials[m] = make_vacuum_material(epso, grid.dt, mats.eps_bg);
        mats.h_mat_model[m] = (unsigned char)MODEL_VACUUM;
        mats.h_mat_is_drude[m] = 0u;
        mats.h_mat_ca[m] = mats.materials[m].ca;
        mats.h_mat_cb[m] = mats.materials[m].cb;
        mats.h_mat_cc[m] = mats.materials[m].cc;
    }
    mats.materials[MAT_VACUUM] = make_vacuum_material(epso, grid.dt, mats.eps_bg);
    mats.materials[MAT_CORE_DIELECTRIC] = make_const_dielectric_material("core_dielectric", epso, grid.dt, mats.eps_core);
    mats.materials[MAT_DRUDE_A] = make_drude_material("drude_metal_A", epso, grid.dt, mats.eps_bg, mats.epsr, mats.chi0, mats.xi0);
    mats.materials[MAT_DRUDE_B] = make_drude_material("drude_metal_B", epso, grid.dt, mats.eps_bg, mats.epsr, mats.chi0, mats.xi0);
    mats.materials[MAT_DRUDE_C] = make_drude_material("drude_metal_C", epso, grid.dt, mats.eps_bg, mats.epsr, mats.chi0, mats.xi0);
    if (g_struct_on) {   // structure file: the second and third constant eps (ids 6, 7); id 1 is eps_core above
        if (g_struct_eps[6] > 0.0) mats.materials[6] = make_const_dielectric_material("struct_eps_6", epso, grid.dt, g_struct_eps[6]);
        if (g_struct_eps[7] > 0.0) mats.materials[7] = make_const_dielectric_material("struct_eps_7", epso, grid.dt, g_struct_eps[7]);
    }
    if (g_design_eps_on) {   // --design with an eps map: slot MAT_DESIGN carries the Drude flag (skipped by the non-dispersive
                             // kernels) and model MODEL_DESIGN; its table ca / cb are never read (per-sample values on the lists)
        mats.materials[MAT_DESIGN] = make_vacuum_material(epso, grid.dt, mats.eps_bg);
        mats.materials[MAT_DESIGN].name = "design";
        mats.materials[MAT_DESIGN].model = MODEL_DESIGN;
    }
    for (int m = 0; m < 8; ++m) {
        mats.h_mat_model[m] = (unsigned char)mats.materials[m].model;
        mats.h_mat_is_drude[m] = (mats.materials[m].model == MODEL_DRUDE || mats.materials[m].model == MODEL_DESIGN) ? 1u : 0u;
        mats.h_mat_ca[m] = mats.materials[m].ca;
        mats.h_mat_cb[m] = mats.materials[m].cb;
        mats.h_mat_cc[m] = mats.materials[m].cc;
    }
    return 0;
}

// ===========================================================================
// MaterialGrid::fill: material id of every E point, taken from the Geometry (SDF shapes).
// Each E component is sampled at its own Yee position: Ex half a cell off along x, Ez along z, Ey along y.
// The local names are not axis-true: ydist is the x offset (i - ic), zdist the z offset (k - kc) and xdist
// the y offset (j - jc), in cells; material_at takes (x, z, y).
// ===========================================================================
// fill_material_maps writes the three maps through plain pointers (same layout as matEx / matEz / matEy), so the
// geometry audit can run the same sampling on host vectors.
static void fill_material_maps(const Grid& grid, double ic, double kc, double jc, const Geometry& geom,
                               unsigned char* matEx, unsigned char* matEz, unsigned char* matEy) {
    if (grid.graded) {   // graded grid: the physical Yee position of every sample (graded_open.hpp); the uniform
                         // branch below keeps its original (index - centre + offset) * spacing formula bit for bit.
        // FDTD_NU_BUG_FILL: test hook for a reverse test (never set in production): the uniform formula with the coarse
        // spacing on the graded indices (the sphere comes out far too small), which the Mie comparison must catch.
        const bool bug = std::getenv("FDTD_NU_BUG_FILL") != nullptr;
        if (bug) std::printf("[NU] *** TOOTH: FDTD_NU_BUG_FILL, material fill with the uniform formula ***\n");
        const fdtd::AxisTables X{grid.pEx.data(), grid.pHx.data(), grid.dx, grid.gx.c};
        const fdtd::AxisTables Y{grid.pEy.data(), grid.pHy.data(), grid.dy, grid.gx.c};
        const fdtd::AxisTables Z{grid.pEz.data(), grid.pHz.data(), grid.dz, grid.gx.c};
        fdtd::fill_maps_graded(geom, X, Y, Z, grid.Nx, grid.Nz, grid.Ny, matEx, matEz, matEy, bug);
        return;
    }
    int i, k, j;
    double ydist, zdist, xdist;
    for (j = 1; j <= grid.Ny + 1; ++j) for (k = 1; k <= grid.Nz + 1; ++k) for (i = 1; i <= grid.Nx; ++i) {
        unsigned char mid;
        ydist = (double)i - ic + 0.5;
        zdist = (double)k - kc;
        xdist = (double)j - jc;
        mid = geom.material_at(ydist * grid.dx, zdist * grid.dz, xdist * grid.dy);
        matEx[idx3(i,k,j,grid.Nz+1,grid.Ny+1)] = mid;
    }
    for (j = 1; j <= grid.Ny + 1; ++j) for (k = 1; k <= grid.Nz; ++k) for (i = 1; i <= grid.Nx + 1; ++i) {
        unsigned char mid;
        ydist = (double)i - ic;
        zdist = (double)k - kc + 0.5;
        xdist = (double)j - jc;
        mid = geom.material_at(ydist * grid.dx, zdist * grid.dz, xdist * grid.dy);
        matEz[idx3(i,k,j,grid.Nz,grid.Ny+1)] = mid;
    }
    for (j = 1; j <= grid.Ny; ++j) for (k = 1; k <= grid.Nz + 1; ++k) for (i = 1; i <= grid.Nx + 1; ++i) {
        unsigned char mid;
        ydist = (double)i - ic;
        zdist = (double)k - kc;
        xdist = (double)j - jc + 0.5;
        mid = geom.material_at(ydist * grid.dx, zdist * grid.dz, xdist * grid.dy);
        matEy[idx3(i,k,j,grid.Nz+1,grid.Ny)] = mid;
    }
}

void MaterialGrid::fill(Grid& grid, double ic, double kc, double jc, const Geometry& geom) {
    MaterialGrid& rho = *this;
    fill_material_maps(grid, ic, kc, jc, geom, rho.matEx, rho.matEz, rho.matEy);
}

// An 8^3 midpoint rule is used only for Yee cubes that cross the analytic
// solid-sphere boundary. Exact nearest/farthest-corner bounds skip all other
// cubes, so no material fitting or frequency solve is done at mesh generation.
static double passive_sphere_fraction(double x, double z, double y,
                                      double dx, double dz, double dy,
                                      double radius) {
    const double lo_x = std::max(std::abs(x) - dx/2.0, 0.0);
    const double lo_z = std::max(std::abs(z) - dz/2.0, 0.0);
    const double lo_y = std::max(std::abs(y) - dy/2.0, 0.0);
    const double r2 = radius * radius;
    if (lo_x*lo_x + lo_z*lo_z + lo_y*lo_y >= r2) return 0.0;
    const double hi_x = std::abs(x) + dx/2.0;
    const double hi_z = std::abs(z) + dz/2.0;
    const double hi_y = std::abs(y) + dy/2.0;
    if (hi_x*hi_x + hi_z*hi_z + hi_y*hi_y <= r2) return 1.0;
    int inside = 0;
    for (int a = 0; a < 8; ++a) for (int b = 0; b < 8; ++b)
        for (int c = 0; c < 8; ++c) {
            const double xx = x + ((a + 0.5)/8.0 - 0.5)*dx;
            const double zz = z + ((b + 0.5)/8.0 - 0.5)*dz;
            const double yy = y + ((c + 0.5)/8.0 - 0.5)*dy;
            inside += (xx*xx + zz*zz + yy*yy <= r2) ? 1 : 0;
        }
    return (double)inside / 512.0;
}

bool MaterialGrid::build_passive_interface(const Grid& grid, const Materials& mats,
                                           double ic, double kc, double jc,
                                           double radius) {
    MaterialGrid& rho = *this;
    std::vector<unsigned int> ex_ids, ez_ids, ey_ids;
    std::vector<PassiveHarmonicCoeff> ex_coeff, ez_coeff, ey_coeff;
    auto add = [&](unsigned char* map, size_t id, double x, double z, double y,
                   double u, std::vector<unsigned int>& ids,
                   std::vector<PassiveHarmonicCoeff>& values) -> bool {
        const double f = passive_sphere_fraction(x, z, y, grid.dx, grid.dz,
                                                 grid.dy, radius);
        if (!(f > 0.0 && f < 1.0)) return true;
        PassiveHarmonicCoeff p;
        if (!passive_harmonic_coeff(f, u, mats.wp, mats.rd, mats.epsr,
                                    grid.dt, p)) return false;
        map[id] = MAT_PASSIVE_INTERFACE; // provisional vacuum update
        ids.push_back((unsigned int)id);
        values.push_back(p);
        return true;
    };
    for (int j = 1; j <= grid.Ny + 1; ++j) for (int k = 1; k <= grid.Nz + 1; ++k)
        for (int i = 1; i <= grid.Nx; ++i) {
            const double x = ((double)i - ic + 0.5)*grid.dx;
            const double z = ((double)k - kc)*grid.dz;
            const double y = ((double)j - jc)*grid.dy;
            const double r2 = x*x + z*z + y*y;
            if (!add(rho.matEx, idx3(i,k,j,grid.Nz+1,grid.Ny+1), x,z,y,
                     r2 > 0.0 ? x*x/r2 : 0.0, ex_ids, ex_coeff)) return false;
        }
    for (int j = 1; j <= grid.Ny + 1; ++j) for (int k = 1; k <= grid.Nz; ++k)
        for (int i = 1; i <= grid.Nx + 1; ++i) {
            const double x = ((double)i - ic)*grid.dx;
            const double z = ((double)k - kc + 0.5)*grid.dz;
            const double y = ((double)j - jc)*grid.dy;
            const double r2 = x*x + z*z + y*y;
            if (!add(rho.matEz, idx3(i,k,j,grid.Nz,grid.Ny+1), x,z,y,
                     r2 > 0.0 ? z*z/r2 : 0.0, ez_ids, ez_coeff)) return false;
        }
    for (int j = 1; j <= grid.Ny; ++j) for (int k = 1; k <= grid.Nz + 1; ++k)
        for (int i = 1; i <= grid.Nx + 1; ++i) {
            const double x = ((double)i - ic)*grid.dx;
            const double z = ((double)k - kc)*grid.dz;
            const double y = ((double)j - jc + 0.5)*grid.dy;
            const double r2 = x*x + z*z + y*y;
            if (!add(rho.matEy, idx3(i,k,j,grid.Nz+1,grid.Ny), x,z,y,
                     r2 > 0.0 ? y*y/r2 : 0.0, ey_ids, ey_coeff)) return false;
        }
    rho.passiveEx.build(ex_ids, ex_coeff);
    rho.passiveEz.build(ez_ids, ez_coeff);
    rho.passiveEy.build(ey_ids, ey_coeff);
    std::printf("[PHI] opt-in passive harmonic interface E points: Ex=%d Ez=%d Ey=%d; 8^3 subcells\n",
                rho.passiveEx.n, rho.passiveEz.n, rho.passiveEy.n);
    return rho.passiveEx.n > 0 && rho.passiveEz.n > 0 && rho.passiveEy.n > 0;
}

// ===========================================================================
// MaterialGrid::build_drude_lists: count the Drude cells of each E component and build the active-cell
// lists. The fld.Q* = nullptr lines sit in the middle and the order is kept, which is why fld is a parameter.
// ===========================================================================
void MaterialGrid::build_drude_lists(Grid& grid, Materials& mats, Fields& fld, bool last_x) {
    MaterialGrid& rho = *this;
    const int ie = grid.Nx + (last_x ? 1 : 0);   // largest Ez / Ey x index of this grid (slab): Nx+1, or Nx before an x-slab interface
    // --design: the design samples carry the Drude flag (so the non-dispersive kernels skip them) but are not Drude
    // samples: the Drude predicate used here leaves them out (without --design the predicate is h_mat_is_drude itself).
    unsigned char pred[8];
    std::memcpy(pred, mats.h_mat_is_drude, sizeof pred);
    if (g_design_eps_on) pred[MAT_DESIGN] = 0u;
    rho.nDrudeEx = count_active_ex_if(rho.matEx, grid.Nx, grid.Nz, grid.Ny, pred);
    rho.nDrudeEz = count_active_ez_if(rho.matEz, ie, grid.Nz, grid.Ny, pred);
    rho.nDrudeEy = count_active_ey_if(rho.matEy, ie, grid.Nz, grid.Ny, pred);
    rho.drudeExList = nullptr;
    rho.drudeEzList = nullptr;
    rho.drudeEyList = nullptr;
    fld.Qx_re = fld.Qx_im = nullptr;
    fld.Qz_re = fld.Qz_im = nullptr;
    fld.Qy_re = fld.Qy_im = nullptr;
    if (rho.nDrudeEx > 0) {
        rho.buf_drudeExList = fdtd::make_managed<unsigned int>((size_t)rho.nDrudeEx); rho.drudeExList = rho.buf_drudeExList.data();
        fill_active_list_ex_if(rho.matEx, grid.Nx, grid.Nz, grid.Ny, pred, rho.drudeExList);
    }
    if (rho.nDrudeEz > 0) {
        rho.buf_drudeEzList = fdtd::make_managed<unsigned int>((size_t)rho.nDrudeEz); rho.drudeEzList = rho.buf_drudeEzList.data();
        fill_active_list_ez_if(rho.matEz, ie, grid.Nz, grid.Ny, pred, rho.drudeEzList);
    }
    if (rho.nDrudeEy > 0) {
        rho.buf_drudeEyList = fdtd::make_managed<unsigned int>((size_t)rho.nDrudeEy); rho.drudeEyList = rho.buf_drudeEyList.data();
        fill_active_list_ey_if(rho.matEy, ie, grid.Nz, grid.Ny, pred, rho.drudeEyList);
    }
}

// ===========================================================================
// Fields::allocate_dispersive: the centered-Q auxiliary arrays Q (real part always, imaginary part only when
// !cq_real_only) and the *_prev copies. Sized by the Drude cell counts, so this runs after
// build_drude_lists. Qy_*, Qz_*, Qx_* hold the Ex, Ez, Ey Drude cells (the Q names are not axis-true).
// ===========================================================================
void Fields::allocate_dispersive(MaterialGrid& rho, Materials& mats) {
    Fields& fld = *this;
    if (rho.nDrudeEx > 0) { fld.buf_Qx_re = fdtd::make_device<fdtd::real_t>((size_t)mats.cq_np*(size_t)rho.nDrudeEx); fld.Qx_re = fld.buf_Qx_re.data();
                        if (!mats.cq_real_only) { fld.buf_Qx_im = fdtd::make_device<fdtd::real_t>((size_t)mats.cq_np*(size_t)rho.nDrudeEx); fld.Qx_im = fld.buf_Qx_im.data(); } }
    if (rho.nDrudeEz > 0) { fld.buf_Qz_re = fdtd::make_device<fdtd::real_t>((size_t)mats.cq_np*(size_t)rho.nDrudeEz); fld.Qz_re = fld.buf_Qz_re.data();
                        if (!mats.cq_real_only) { fld.buf_Qz_im = fdtd::make_device<fdtd::real_t>((size_t)mats.cq_np*(size_t)rho.nDrudeEz); fld.Qz_im = fld.buf_Qz_im.data(); } }
    if (rho.nDrudeEy > 0) { fld.buf_Qy_re = fdtd::make_device<fdtd::real_t>((size_t)mats.cq_np*(size_t)rho.nDrudeEy); fld.Qy_re = fld.buf_Qy_re.data();
                        if (!mats.cq_real_only) { fld.buf_Qy_im = fdtd::make_device<fdtd::real_t>((size_t)mats.cq_np*(size_t)rho.nDrudeEy); fld.Qy_im = fld.buf_Qy_im.data(); } }
    if (rho.nDrudeEx > 0) { fld.buf_Ex_prev = fdtd::make_device<fdtd::real_t>((size_t)rho.nDrudeEx); fld.Ex_prev = fld.buf_Ex_prev.data(); }
    if (rho.nDrudeEz > 0) { fld.buf_Ez_prev = fdtd::make_device<fdtd::real_t>((size_t)rho.nDrudeEz); fld.Ez_prev = fld.buf_Ez_prev.data(); }
    if (rho.nDrudeEy > 0) { fld.buf_Ey_prev = fdtd::make_device<fdtd::real_t>((size_t)rho.nDrudeEy); fld.Ey_prev = fld.buf_Ey_prev.data(); }
}

// ===========================================================================
// Source::allocate_faces: position of the TF/SF box and the face buffers of the TF/SF kernels.
// tfsf = PML + 3 is the lo index of the TF/SF box on every axis; sfr, sff and sfu = N+2-tfsf are the hi indices
// along x, z and y, so the box is symmetric about the scatterer centre (N+2)/2 and a run along +z is the exact
// mirror image of the same run along -z. (mon.ntff is only the index offset of the NTFF flux box.)
// ===========================================================================
void Source::place_box(const Grid& grid) {
    Source& src = *this;
    src.tfsf = geom_pml_cells() + 3; src.sff = grid.Nz + 2 - src.tfsf; src.sfr = grid.Nx + 2 - src.tfsf; src.sfu = grid.Ny + 2 - src.tfsf;
    src.dfz = grid.dz; src.dfx = grid.dx; src.inner = false;
    if (grid.graded && nu_inner_env()) {   // step NU3b: TF/SF planes inside the fine block (graded_open.hpp)
        int tf = 0, nt = 0;
        fdtd::open_inner_planes(grid.gx, grid.gx.radius, tf, nt);
        src.tfsf = tf; src.sff = grid.Nz + 2 - src.tfsf; src.sfr = grid.Nx + 2 - src.tfsf; src.sfu = grid.Ny + 2 - src.tfsf;
        src.inner = true;
        src.dfz = std::getenv("FDTD_NU_BUG_FACED") ? grid.dz : grid.hmin;
        src.dfx = std::getenv("FDTD_NU_BUG_FACED") ? grid.dx : grid.hmin;
    }
}

void Source::allocate_faces(Grid& grid, Fields& fld) {
    Source& src = *this;
    src.place_box(grid);
    fld.buf_Exbb = fdtd::make_device<fdtd::real_t>(((size_t)(src.sfr - 1) + 1u) * ((size_t)src.sfu + 1u)); fld.Exbb = fld.buf_Exbb.data();
    fld.buf_Exff = fdtd::make_device<fdtd::real_t>(((size_t)(src.sfr - 1) + 1u) * ((size_t)src.sfu + 1u)); fld.Exff = fld.buf_Exff.data();
    fld.buf_Ezll = fdtd::make_device<fdtd::real_t>(((size_t)(src.sff - 1) + 1u) * ((size_t)src.sfu + 1u)); fld.Ezll = fld.buf_Ezll.data();
    fld.buf_Ezrr = fdtd::make_device<fdtd::real_t>(((size_t)(src.sff - 1) + 1u) * ((size_t)src.sfu + 1u)); fld.Ezrr = fld.buf_Ezrr.data();
    fld.buf_Hzdd = fdtd::make_device<fdtd::real_t>(((size_t)(src.sfr - 1) + 1u) * ((size_t)src.sff + 1u)); fld.Hzdd = fld.buf_Hzdd.data();
    fld.buf_Hzuu = fdtd::make_device<fdtd::real_t>(((size_t)(src.sfr - 1) + 1u) * ((size_t)src.sff + 1u)); fld.Hzuu = fld.buf_Hzuu.data();
    fld.buf_Hybb = fdtd::make_device<fdtd::real_t>(((size_t)(src.sfr - 1) + 1u) * ((size_t)src.sfu + 1u)); fld.Hybb = fld.buf_Hybb.data();
    fld.buf_Hyff = fdtd::make_device<fdtd::real_t>(((size_t)(src.sfr - 1) + 1u) * ((size_t)src.sfu + 1u)); fld.Hyff = fld.buf_Hyff.data();
}

// ===========================================================================
// Grid::from: build the grid from the Config. nmax and gridN come from the Config; dx = dz = dy from dy_nm;
// dt from the Courant number (0.5 by default; FDTD_COURANT overrides it within the 3D Yee stability range);
// Ny = Nz = Nx = gridN, halved along an axis that has a mirror-symmetry plane.
// ===========================================================================
int Grid::from(const fdtd::Config& cfg, double dy_nm_cfg, fdtd::coeff_t c) {
    Grid& grid = *this;
    FDTD_CONTRACT_NUMBER("openspace:scene", cfg.scene_code());
    FDTD_CONTRACT_NUMBER("openspace:nmax", cfg.nmax);
    FDTD_CONTRACT_NUMBER("openspace:grid-n", cfg.gridN);
    FDTD_CONTRACT_NUMBER("openspace:nfreq", cfg.nfreq);
    FDTD_CONTRACT_NUMBER("openspace:radius-nm", cfg.radius_nm);
    FDTD_CONTRACT_NUMBER("openspace:dx-nm", cfg.dy_nm);
    grid.nmax              = cfg.nmax;
    grid.gridN             = cfg.gridN;

    grid.dx = dy_nm_cfg * 1.0e-9;   // all three spacings are equal
    grid.dz = grid.dx;
    grid.dy = grid.dx;
    g_pml_spacing = grid.dx;   // FDTD_PML_NM (limitations 14): the CPML lies on these cells
    // FDTD_COURANT decouples dt from dx, so errors proportional to dt and to dx can be told apart.
    // The default path uses exactly the expression dx/(2.0*c); the bitwise golden results depend on it.
    double courant = 0.5;
    if (const char* e_cour = std::getenv("FDTD_COURANT")) {
        courant = std::atof(e_cour);
        if (!(courant > 0.0) || courant >= 0.5773502691896258) {
            std::fprintf(stderr,
                "\nFATAL: FDTD_COURANT=%s is outside the 3D Yee stability range (0, 1/sqrt(3)=0.57735).\n\n", e_cour);
            return EXIT_FAILURE;
        }
    }
    // Graded grid (step NU3, graded_open.hpp): FDTD_NU_FINE_NM = fine spacing around the scatterer; dx_nm stays the
    // coarse spacing of everything else. The time step follows the smallest cell: hmin replaces dx in the Courant
    // expression, and on a uniform grid hmin is dx itself (same double), so the expression and its value are unchanged.
    FDTD_CONTRACT_NUMBER("openspace:courant", courant);
    grid.hmin = grid.dx;
    {
        const char* e_fine = std::getenv("FDTD_NU_FINE_NM");
        const double fine_nm = e_fine ? std::atof(e_fine) : 0.0;
        if (fine_nm < 0.0 || (e_fine && !(fine_nm >= 0.0))) {
            std::fprintf(stderr, "FATAL: FDTD_NU_FINE_NM must be > 0 (or 0 = uniform grid), got %s\n", e_fine); return EXIT_FAILURE; }
        if (fine_nm == 0.0 && (std::getenv("FDTD_NU_RATIO") || std::getenv("FDTD_NU_PAD"))) {
            std::fprintf(stderr, "FATAL: FDTD_NU_RATIO / FDTD_NU_PAD need FDTD_NU_FINE_NM (the grid is uniform without it)\n"); return EXIT_FAILURE; }
        if (fine_nm > 0.0) {
            if (!(fine_nm * 1.0e-9 < grid.dx)) {
                std::fprintf(stderr, "FATAL: grading: the fine spacing FDTD_NU_FINE_NM=%g nm must be smaller than the coarse spacing dx_nm=%g nm\n",
                             fine_nm, grid.dx * 1e9); return EXIT_FAILURE; }
            grid.graded = true;
            grid.hmin = fine_nm * 1.0e-9;
        }
    }
    grid.dt = (courant == 0.5) ? (grid.hmin / (2.0 * c)) : (courant * grid.hmin / c);
    // FDTD_TIME_FS: the number of steps from a physical time (overrides the positional nmax). Unset: nothing changes.
    if (const char* e_t = std::getenv("FDTD_TIME_FS")) {
        const double T = std::atof(e_t) * 1.0e-15;
        if (!(T > 0.0) || !(T / grid.dt < 2.0e9)) { std::fprintf(stderr, "FATAL: FDTD_TIME_FS must be a positive time in fs, got %s\n", e_t); return EXIT_FAILURE; }
        grid.nmax = (int)std::ceil(T / grid.dt - 1e-9);
        std::printf("[NU] FDTD_TIME_FS=%s: nmax = ceil(T / dt) = %d steps (the positional nmax %d is not used)\n", e_t, grid.nmax, cfg.nmax);
    }
    std::printf("Grid: grid.dx=grid.dy=grid.dz=%.4f nm, grid.dt=%.6e s (Courant %.6g), grid.nmax=%d -> T=%.1f fs\n",
                grid.dx * 1e9, grid.dt, courant, grid.nmax, grid.nmax * grid.dt * 1e15);

    grid.Nx = grid.gridN;
    grid.Nz = grid.gridN;
    grid.Ny = grid.gridN;
    // x mirror symmetry (FDTD_SYM_X): PEC plane at x-lo (i = 1), normal to the incident E, through the
    // scatterer centre.
    if (const char* sz = std::getenv("FDTD_SYM_X")) g_sym_x = (std::atoi(sz) != 0);
    if (g_sym_x) {
        if (grid.gridN % 2) { std::fprintf(stderr, "FATAL: FDTD_SYM_X needs an even gridN\n"); return EXIT_FAILURE; }
        const char* bad[] = {"FDTD_INCIDENT_DIR", "FDTD_VOLMON"};   // QSCA2 and the far field support the plane
        for (const char* b : bad) if (const char* v = std::getenv(b)) if (std::atoi(v) != 0 || std::string(b) == "FDTD_INCIDENT_DIR" || std::string(b) == "FDTD_VOLMON") {
            std::fprintf(stderr, "FATAL: FDTD_SYM_X is not supported together with %s (not implemented for a symmetry plane)\n", b); return EXIT_FAILURE; }
        grid.Nx = grid.gridN / 2;
        std::printf("[SYM] x-lo is a PEC mirror plane through the scatterer centre: Nx = %d (full grid %d), EXT/ABS doubled\n", grid.Nx, grid.gridN);
    }
#ifdef FDTD_OPEN_EF32
    std::printf("[EF32] the non-dispersive open-space E update runs in float (default of the fp32 build; -DFDTD_OPEN_E64 builds the double E update)\n");
#endif
    if (const char* e = std::getenv("FDTD_OPEN_FUSED")) { g_open_fused = std::atoi(e); if (g_open_fused < 0 || g_open_fused > 3) g_open_fused = 1;
        if (g_open_fused == 3) if (const char* jb = std::getenv("FDTD_OPEN_JB")) {
            const int v = std::atoi(jb);
            if (v < 1 || v > 256 || (v & (v - 1))) { std::fprintf(stderr, "FATAL: FDTD_OPEN_JB=%s must be a power of two from 1 to 256\n", jb); return EXIT_FAILURE; }
            g_open_jb = (unsigned)v; }
        if (g_open_fused) std::printf("[SPEED-F] FDTD_OPEN_FUSED=%d: fused H and non-dispersive E kernels for whole-slab launches%s\n", g_open_fused,
                                      g_open_fused == 2 ? " (stride indexing)" : g_open_fused == 3 ? " (stride indexing, PBC thread order)" : "");
        if (g_open_fused == 3) std::printf("[SPEED-F] FDTD_OPEN_JB=%u planes per block\n", g_open_jb); }



    if (std::getenv("FDTD_DRUDE_UNFUSED")) { g_drude_fused = 0; std::printf("[SPEED-3] FDTD_DRUDE_UNFUSED=1: three-kernel Drude path\n"); }
    g_passive_harmonic = 0;
    if (const char* e = std::getenv("FDTD_PASSIVE_HARMONIC")) {
        if (std::strcmp(e, "1")) {
            std::fprintf(stderr, "FATAL: FDTD_PASSIVE_HARMONIC must be 1 when set\n"); return EXIT_FAILURE;
        }
        if (grid.graded || !g_drude_fused || std::getenv("FDTD_MATERIAL_JSON") ||
            std::getenv("FDTD_VOLMON") || std::getenv("FDTD_DRUDE_GAMMA") ||
            std::getenv("FDTD_INCIDENT_DIR") || std::getenv("FDTD_RERUN_AT")) {
            std::fprintf(stderr, "FATAL: FDTD_PASSIVE_HARMONIC needs a uniform grid, built-in Drude, fused update, no volume monitor, oblique incidence or rerun\n");
            return EXIT_FAILURE;
        }
        g_passive_harmonic = 1;
        std::printf("[PHI] FDTD_PASSIVE_HARMONIC=1: opt-in exact harmonic/parallel interface trial\n");
    }
    // y mirror symmetry (FDTD_SYM_Y): PMC plane at y-lo (j = 1), normal to the incident H, through the
    // scatterer centre. g_ypmc is the flag of this y PMC plane.
    if (const char* sy = std::getenv("FDTD_SYM_Y")) g_sym_y = (std::atoi(sy) != 0);
    if (g_sym_y) {
        if (grid.gridN % 2) { std::fprintf(stderr, "FATAL: FDTD_SYM_Y needs an even gridN\n"); return EXIT_FAILURE; }
        const char* bad[] = {"FDTD_INCIDENT_DIR", "FDTD_VOLMON"};   // QSCA2 and the far field support the plane
        for (const char* b : bad) if (const char* v = std::getenv(b)) if (std::atoi(v) != 0 || std::string(b) == "FDTD_INCIDENT_DIR" || std::string(b) == "FDTD_VOLMON") {
            std::fprintf(stderr, "FATAL: FDTD_SYM_Y is not supported together with %s (not implemented for a symmetry plane)\n", b); return EXIT_FAILURE; }
        grid.Ny = grid.gridN / 2;
        // FDTD_SYM_BUG_PMC: test hook for a reverse test (keeps the plane PEC); never set in production.
        g_ypmc = std::getenv("FDTD_SYM_BUG_PMC") ? 0 : 1;
        std::printf("[SYM] y-lo is a PMC mirror plane through the scatterer centre: Ny = %d (full grid %d), EXT/ABS doubled%s\n",
                    grid.Ny, grid.gridN, g_ypmc ? "" : "  *** TOOTH: plane kept as PEC ***");
    }
    if (!grid.graded) {   // uniform: every per-index width is the scalar spacing itself (no arithmetic)
        grid.xax = fdtd::make_uniform_axis(grid.Nx, grid.dx);
        grid.yax = fdtd::make_uniform_axis(grid.Ny, grid.dy);
        grid.zax = fdtd::make_uniform_axis(grid.Nz, grid.dz);
        return 0;
    }
    // ---- graded grid: what is not implemented is refused, never silently run uniform ----
    {
        const char* why = nullptr;
        if (g_sym_x || g_sym_y) why = "the symmetry planes FDTD_SYM_X / FDTD_SYM_Y";
        else if (std::getenv("FDTD_INCIDENT_DIR"))
            why = "the discrete plane wave (oblique incidence, FDTD_INCIDENT_DIR): its 1-D lattice assumes a cubic grid";
        else if (std::getenv("FDTD_VOLMON")) why = "the volume monitor FDTD_VOLMON";
        if (why) { std::fprintf(stderr, "FATAL: the graded grid (FDTD_NU_FINE_NM) is not implemented with %s\n", why); return EXIT_FAILURE; }
    }
    const double ratio = std::getenv("FDTD_NU_RATIO") ? std::atof(std::getenv("FDTD_NU_RATIO")) : 1.2;
    const int pad = std::getenv("FDTD_NU_PAD") ? std::atoi(std::getenv("FDTD_NU_PAD")) : (nu_inner_env() ? 8 : 2);   // legacy layout: 2
    try {
        std::vector<double> dH = fdtd::open_graded_primal(grid.gridN, cfg.radius_nm * 1.0e-9, grid.hmin, grid.dx, ratio, pad, &grid.gx);
        // FDTD_NU_BUG_CPML: test hook for a reverse test (never set in production): the refined block is moved to the
        // start of every axis, into the low CPML; the guards (graded_finish) must refuse it.
        if (std::getenv("FDTD_NU_BUG_CPML")) std::rotate(dH.begin() + 1, dH.begin() + grid.gx.C, dH.begin() + grid.gridN + 1);
        grid.xax = fdtd::make_axis_from_primal(dH, grid.dx);
        grid.yax = grid.xax;
        grid.zax = grid.xax;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "FATAL: %s\n", ex.what());
        return EXIT_FAILURE;
    }
    return 0;
}

// Graded grid: the guards (every structure that uses a scalar spacing or a plain two-cell H average stays on the
// coarse spacing), the positions relative to the scatterer centre, and a summary line. Called by setup() and the
// geometry audit right after Grid::from, before anything reads the positions. The TF/SF box, the flux box and the
// QSCA2 box are placed with the solver's own host functions on temporaries (no allocation, no CUDA call).
static void place_flux_box(const Grid& grid, Monitor& mon, Source& src);
static int graded_finish(Grid& grid) {
    if (!grid.graded) return 0;
    Source s0;
    try { s0.place_box(grid); } catch (const std::exception& ex) { std::fprintf(stderr, "FATAL: %s\n", ex.what()); return EXIT_FAILURE; }
    Monitor m0; Source s1; place_flux_box(grid, m0, s1);
    ScatteredFluxBox q0; q0.configure(grid.Nx, grid.Nz, grid.Ny, 2);
    const int P = geom_pml_cells();
    const bool inner = s0.inner;
    const std::vector<fdtd::AxisGuard> gd = inner ? fdtd::open_guards_inner_coarse(grid.gridN, P, q0.on ? q0.n2 : 0)
                                                  : fdtd::open_guards(grid.gridN, P, s0.tfsf, m0.ntff, q0.on ? q0.n2 : 0);
    const std::vector<fdtd::AxisGuard> gf = fdtd::open_guards_inner_fine(grid.gridN, s0.tfsf, m0.ntff);
    const fdtd::GridAxis* A[3] = {&grid.xax, &grid.yax, &grid.zax};
    const char* an[3] = {"x", "y", "z"};
    for (int a = 0; a < 3; ++a) {
        std::string bad = fdtd::check_open_guards(*A[a], an[a], gd);
        if (bad.empty() && inner) bad = fdtd::check_open_guards_fine(*A[a], an[a], gf, grid.gx.fine);
        if (!bad.empty()) {
            std::fprintf(stderr, "FATAL: %s; increase gridN or reduce the radius / FDTD_NU_PAD\n", bad.c_str());
            return EXIT_FAILURE;
        }
        if (!(A[a]->max_ratio() <= grid.gx.ratio * (1.0 + 1e-9))) {
            std::fprintf(stderr, "FATAL: grading: internal error, neighbour ratio above FDTD_NU_RATIO on %s\n", an[a]);
            return EXIT_FAILURE;
        }
    }
    try {
        fdtd::centred_positions(grid.xax, grid.gx.c, grid.pEx, grid.pHx);
        fdtd::centred_positions(grid.yax, grid.gx.c, grid.pEy, grid.pHy);
        fdtd::centred_positions(grid.zax, grid.gx.c, grid.pEz, grid.pHz);
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "FATAL: %s\n", ex.what());
        return EXIT_FAILURE;
    }
    const fdtd::OpenGrading& g = grid.gx;
    const double L = grid.xax.length(), Nu = L / grid.hmin;
    std::printf("[NU] graded grid: N=%d per axis, coarse %.6g nm, fine %.6g nm on %d cells (radius + %d pad each side), ramp %d cells "
                "each side (ratio <= %.6g, max neighbour ratio %.9f), %d coarse cells each end; edge %.6g nm "
                "(a uniform fine grid of the same edge would need %.1f cells per axis, %.3g times as many cells); dt=%.9e s "
                "from the smallest spacing\n",
                g.n, g.coarse * 1e9, g.fine * 1e9, 2 * g.q, g.pad, g.m, g.ratio, grid.xax.max_ratio(), g.C, L * 1e9, Nu,
                (Nu * Nu * Nu) / ((double)g.n * (double)g.n * (double)g.n), grid.dt);
    if (inner) {
        std::printf("[NU] inner layout (default; FDTD_NU_OUTER=1 = the legacy layout): TF/SF planes at E nodes %d / %d, flux box at %d / %d, "
                    "inside the fine block (%.6g / %.6g nm from the centre); the incident line is the uniform fine lattice\n",
                    s0.tfsf, grid.gridN + 2 - s0.tfsf, m0.ntff, grid.gridN + 2 - m0.ntff,
                    -grid.pEx[s0.tfsf] * 1e9, -grid.pEx[m0.ntff] * 1e9);
        const double cr = g.coarse / g.fine;
        if (cr > 3.0 + 1e-9)
            std::printf("[NU] note: coarse / fine = %.4g: the fine -> coarse transition adds an error of order 1e-4 x (%.4g - 1) to the "
                        "cross-sections (jobs 446-449, docs/limitations.md section 19); coarse / fine <= 3 keeps it at the level of the "
                        "uniform fine grid\n", cr, cr);
    } else {
        std::printf("[NU] FDTD_NU_OUTER=1: legacy layout (TF/SF and flux box on the coarse cells): the incident wave crosses the ramps "
                    "(error about 2e-3 for 4 nm / 1 nm at 300 nm, docs/limitations.md section 19)\n");
    }
    std::fflush(stdout);
    return 0;
}

// ===========================================================================
// Host-side placement helpers. setup(), run() and the geometry audit (FDTD_GEOM_AUDIT, geom_audit_openspace
// below) call the same functions, so the audit reports the indices the solver uses. None of them allocates or
// touches CUDA.
// ===========================================================================
// Scatterer centre in E-index units along x, z, y: (N+2)/2, or 1 on a symmetry plane.
static void scatterer_centre(const Grid& grid, double& ic, double& kc, double& jc) {
    // Centre cell along x; on the PEC plane with the x symmetry.
    ic = g_sym_x ? 1.0 : ((double)grid.Nx + 2.0) / 2.0;
    kc = ((double)grid.Nz + 2.0) / 2.0;
    jc = g_sym_y ? 1.0 : ((double)grid.Ny + 2.0) / 2.0;   // centre cell along y; on the PMC plane with the y symmetry
}

// i and j offsets of the TF region (the host values of c_tfx / c_tfy). With a symmetry plane the TF region starts
// at the plane (index 1). FDTD_SYM_BUG_TF is a test hook for a reverse test that keeps the x offset at 0 (tooth).
static void tf_plane_deltas(const Source& src, int& tfx, int& tfy, bool& tooth_tf) {
    tooth_tf = g_sym_x && std::getenv("FDTD_SYM_BUG_TF");
    tfx = (g_sym_x && !tooth_tf) ? 1 - src.tfsf : 0;
    tfy = g_sym_y ? 1 - src.tfsf : 0;
}

// NTFF flux box: offsets ntff / tff, the face extents (nxf / nxf1 count cells along x, nzf / nzf1 along z,
// nyf / nyf1 along y) and the incident-line lengths along z (nz_line / nz_line_ex). With a symmetry plane the
// tangential extents start at the plane (the device flags c_fbx / c_fby are set by the caller).
static void place_flux_box(const Grid& grid, Monitor& mon, Source& src) {
    mon.ntff = geom_pml_cells() + 6; mon.tff = mon.ntff - 1;
    if (grid.graded && nu_inner_env()) {   // step NU3b: the flux box inside the fine block, 3 cells inside the TF/SF planes
        int tf = 0, nt = 0;
        fdtd::open_inner_planes(grid.gx, grid.gx.radius, tf, nt);
        mon.ntff = nt; mon.tff = mon.ntff - 1;
    }
    src.nz_line = grid.Nz - mon.ntff + 1 - mon.tff; src.nz_line_ex = grid.Nz - mon.ntff + 2 - mon.tff;
    mon.nxf = grid.Nx - mon.ntff + 1 - mon.tff; mon.nxf1 = grid.Nx - mon.ntff + 2 - mon.tff;
    mon.nzf = grid.Nz - mon.ntff + 1 - mon.tff; mon.nzf1 = grid.Nz - mon.ntff + 2 - mon.tff;
    mon.nyf = grid.Ny - mon.ntff + 1 - mon.tff; mon.nyf1 = grid.Ny - mon.ntff + 2 - mon.tff;
    if (g_sym_x) { mon.nxf = grid.Nx - mon.ntff + 1; mon.nxf1 = grid.Nx - mon.ntff + 2; }   // z/y faces start at the PEC plane
    if (g_sym_y) { mon.nyf = grid.Ny - mon.ntff + 1; mon.nyf1 = grid.Ny - mon.ntff + 2; }   // x/z faces start at the PMC plane
}

// Region of the volume monitor (FDTD_VOLMON=face|vol) in (i, k, j) cell indices. Returns 1 for face, 2 for vol and
// 0 for an unknown mode.
static int volmon_region(const std::string& mode, const Grid& grid, const Monitor& mon, double ic, double kc, double jc,
                         double radius, fdtd::Region& region) {
    if (mode == "face") {
        // Exeff_c samples Ex at i = tff+1..tff+nxf, k = Nz-ntff+2, j = tff+1..tff+nyf1.
        region.i0 = 1 + mon.tff;   region.i1 = mon.nxf  + mon.tff;
        region.k0 = grid.Nz - mon.ntff + 2; region.k1 = grid.Nz - mon.ntff + 2;
        region.j0 = 1 + mon.tff;   region.j1 = mon.nyf1 + mon.tff;
        return 1;
    }
    if (mode == "vol") {
        int R = (int)std::ceil(radius / grid.dx) + 2;
        region.i0 = (int)ic - R; region.i1 = (int)ic + R;
        region.k0 = (int)kc - R; region.k1 = (int)kc + R;
        region.j0 = (int)jc - R; region.j1 = (int)jc + R;
        if (region.i0 < 1) region.i0 = 1;
        if (region.k0 < 1) region.k0 = 1;
        if (region.j0 < 1) region.j0 = 1;
        if (region.i1 > grid.Nx) region.i1 = grid.Nx;
        if (region.k1 > grid.Nz) region.k1 = grid.Nz;
        if (region.j1 > grid.Ny) region.j1 = grid.Ny;
        return 2;
    }
    return 0;
}

// --design (docs/inverse_design_m1.md): the regions against the grid, the design samples from the eps map (material
// maps, lists, per-sample coefficients), and the source arrays. Host side, one slab and one device (refused otherwise).
// Runs after the material maps are filled and before build_drude_lists (which leaves MAT_DESIGN out of the Drude lists).
static bool design_setup(const Grid& grid, const Materials& mats, MaterialGrid& rho, DesignDev& des, double epso) {
    Source sb; sb.place_box(grid);   // the TF/SF box of this grid (host only)
    const int P = geom_pml_cells();
    for (const auto& R : g_design.regions) {
        if (!R.valid()) { std::fprintf(stderr, "FATAL: --design: region \"%s\" is empty\n", R.name.c_str()); return false; }
        if (R.i0 <= sb.tfsf || R.i1 >= sb.sfr || R.k0 <= sb.tfsf || R.k1 >= sb.sff || R.j0 <= sb.tfsf || R.j1 >= sb.sfu) {
            std::fprintf(stderr, "FATAL: --design: region \"%s\" i[%d..%d] k[%d..%d] j[%d..%d] must lie strictly inside the TF/SF box: "
                         "i in [%d..%d], k in [%d..%d], j in [%d..%d] (the box faces excluded; the CPML is %d cells)\n",
                         R.name.c_str(), R.i0, R.i1, R.k0, R.k1, R.j0, R.j1, sb.tfsf + 1, sb.sfr - 1, sb.tfsf + 1, sb.sff - 1, sb.tfsf + 1, sb.sfu - 1, P);
            return false;
        }
    }
    const double dt_eps0 = grid.dt / epso;
    if (g_design_eps_on) {
        const fdtd::design::Region& R = g_design.regions[(size_t)g_design.design_region];
        const fdtd::design::EpsMap& M = g_design_eps;
        if (M.ni != R.ni() || M.nk != R.nk() || M.nj != R.nj()) {
            std::fprintf(stderr, "FATAL: --design: the eps map is %d x %d x %d samples, the design region \"%s\" is %d x %d x %d\n",
                         M.ni, M.nk, M.nj, R.name.c_str(), R.ni(), R.nk(), R.nj()); return false; }
        const std::vector<double>* maps[3] = {&M.ex, &M.ez, &M.ey};
        for (int c = 0; c < 3; ++c) for (double e : *maps[c])
            if (!(e >= g_design.eps_lo && e <= g_design.eps_hi)) {
                std::fprintf(stderr, "FATAL: --design: an eps map value %.9g is outside eps_bounds [%.9g, %.9g]\n", e, g_design.eps_lo, g_design.eps_hi); return false; }
        std::vector<unsigned int> lEx, lEz, lEy; std::vector<double> caEx, cbEx, caEz, cbEz, caEy, cbEy;
        lEx.reserve(R.count()); lEz.reserve(R.count()); lEy.reserve(R.count());
        size_t overridden = 0;
        for (int i = R.i0; i <= R.i1; ++i) for (int k = R.k0; k <= R.k1; ++k) for (int j = R.j0; j <= R.j1; ++j) {
            const size_t t = R.flat(i, k, j);
            const size_t ix = idx3(i, k, j, grid.Nz + 1, grid.Ny + 1), iz = idx3(i, k, j, grid.Nz, grid.Ny + 1), iy = idx3(i, k, j, grid.Nz + 1, grid.Ny);
            if (rho.matEx[ix] != MAT_VACUUM) ++overridden;
            if (rho.matEz[iz] != MAT_VACUUM) ++overridden;
            if (rho.matEy[iy] != MAT_VACUUM) ++overridden;
            rho.matEx[ix] = MAT_DESIGN; rho.matEz[iz] = MAT_DESIGN; rho.matEy[iy] = MAT_DESIGN;
            lEx.push_back((unsigned int)ix); caEx.push_back(1.0); cbEx.push_back(dt_eps0 / M.ex[t]);
            lEz.push_back((unsigned int)iz); caEz.push_back(1.0); cbEz.push_back(dt_eps0 / M.ez[t]);
            lEy.push_back((unsigned int)iy); caEy.push_back(1.0); cbEy.push_back(dt_eps0 / M.ey[t]);
        }
        auto up = [](fdtd::DeviceBuffer<unsigned int>& b, const std::vector<unsigned int>& v) {
            b = fdtd::make_device<unsigned int>(v.size()); CUDA_CHECK(cudaMemcpy(b.data(), v.data(), v.size() * sizeof(unsigned int), cudaMemcpyHostToDevice)); };
        auto upd = [](fdtd::DeviceBuffer<double>& b, const std::vector<double>& v) {
            b = fdtd::make_device<double>(v.size()); CUDA_CHECK(cudaMemcpy(b.data(), v.data(), v.size() * sizeof(double), cudaMemcpyHostToDevice)); };
        up(des.buf_listEx, lEx); up(des.buf_listEz, lEz); up(des.buf_listEy, lEy);
        upd(des.buf_caEx, caEx); upd(des.buf_cbEx, cbEx); upd(des.buf_caEz, caEz); upd(des.buf_cbEz, cbEz); upd(des.buf_caEy, caEy); upd(des.buf_cbEy, cbEy);
        des.nEx = (int)lEx.size(); des.nEz = (int)lEz.size(); des.nEy = (int)lEy.size();
        des.on = true;
        double emin = 1e300, emax = -1e300;
        for (int c = 0; c < 3; ++c) for (double e : *maps[c]) { emin = std::min(emin, e); emax = std::max(emax, e); }
        std::printf("[DESIGN] design region \"%s\": %d samples per component from %s, eps in [%.6g, %.6g] (bounds [%.6g, %.6g]); "
                    "%zu structure samples overridden\n", R.name.c_str(), des.nEx, g_design.resolve(g_design.eps_map).c_str(), emin, emax,
                    g_design.eps_lo, g_design.eps_hi, overridden);
    }
    if (g_design_src_on) {
        const fdtd::design::SourceList& S = g_design_src;
        if (S.nsteps != grid.nmax + 1) {
            std::fprintf(stderr, "FATAL: --design: the source basis has %d entries per function, the run needs nmax + 1 = %d\n", S.nsteps, grid.nmax + 1); return false; }
        std::vector<int> comp((size_t)S.nsrc); std::vector<unsigned int> sid((size_t)S.nsrc); std::vector<double> cb((size_t)S.nsrc);
        const fdtd::design::Region* DR = g_design_eps_on ? &g_design.regions[(size_t)g_design.design_region] : nullptr;
        for (int p = 0; p < S.nsrc; ++p) {
            const int c = S.sample[(size_t)p * 4u], i = S.sample[(size_t)p * 4u + 1u], k = S.sample[(size_t)p * 4u + 2u], j = S.sample[(size_t)p * 4u + 3u];
            const int imax = c == 0 ? grid.Nx : grid.Nx + 1, kmax = c == 1 ? grid.Nz : grid.Nz + 1, jmax = c == 2 ? grid.Ny : grid.Ny + 1;
            if (i < 1 || i > imax || k < 1 || k > kmax || j < 1 || j > jmax) {
                std::fprintf(stderr, "FATAL: --design: source %d (component %d) at (%d, %d, %d) is outside the field array\n", p, c, i, k, j); return false; }
            if (i <= P + 1 || i >= imax - P || k <= P + 1 || k >= kmax - P || j <= P + 1 || j >= jmax - P) {
                std::fprintf(stderr, "FATAL: --design: source %d at (%d, %d, %d) lies in or next to the CPML (%d cells)\n", p, i, k, j, P); return false; }
            size_t id; unsigned char mid;
            if (c == 0)      { id = idx3(i, k, j, grid.Nz + 1, grid.Ny + 1); mid = rho.matEx[id]; }
            else if (c == 1) { id = idx3(i, k, j, grid.Nz, grid.Ny + 1);     mid = rho.matEz[id]; }
            else             { id = idx3(i, k, j, grid.Nz + 1, grid.Ny);     mid = rho.matEy[id]; }
            double cbs;
            if (mid == MAT_DESIGN && DR) {
                const size_t t = DR->flat(i, k, j);
                cbs = dt_eps0 / (c == 0 ? g_design_eps.ex[t] : c == 1 ? g_design_eps.ez[t] : g_design_eps.ey[t]);
            } else if (mats.h_mat_is_drude[mid]) {
                std::fprintf(stderr, "FATAL: --design: source %d at (%d, %d, %d) sits on a dispersive sample (not supported in M1)\n", p, i, k, j); return false;
            } else cbs = mats.h_mat_cb[mid];
            comp[(size_t)p] = c; sid[(size_t)p] = (unsigned int)id; cb[(size_t)p] = cbs;
        }
        des.buf_src_comp = fdtd::make_device<int>(comp.size()); CUDA_CHECK(cudaMemcpy(des.buf_src_comp.data(), comp.data(), comp.size() * sizeof(int), cudaMemcpyHostToDevice));
        des.buf_src_id = fdtd::make_device<unsigned int>(sid.size()); CUDA_CHECK(cudaMemcpy(des.buf_src_id.data(), sid.data(), sid.size() * sizeof(unsigned int), cudaMemcpyHostToDevice));
        des.buf_src_cb = fdtd::make_device<double>(cb.size()); CUDA_CHECK(cudaMemcpy(des.buf_src_cb.data(), cb.data(), cb.size() * sizeof(double), cudaMemcpyHostToDevice));
        des.buf_src_B = fdtd::make_device<double>(S.B.size()); CUDA_CHECK(cudaMemcpy(des.buf_src_B.data(), S.B.data(), S.B.size() * sizeof(double), cudaMemcpyHostToDevice));
        des.buf_src_phi = fdtd::make_device<double>(S.phi.size()); CUDA_CHECK(cudaMemcpy(des.buf_src_phi.data(), S.phi.data(), S.phi.size() * sizeof(double), cudaMemcpyHostToDevice));
        des.nsrc = S.nsrc; des.K = S.K; des.nsteps = S.nsteps; des.src_on = true;
        std::printf("[DESIGN] %d current sources from %s, %d basis functions over %d steps\n", S.nsrc, g_design.resolve(g_design.sources).c_str(), S.K, S.nsteps - 1);
    }
    return true;
}

int Simulation::setup(int argc, char** argv) {


    register_state(registry, fld, bnd, mon, src, rho);   // register the evolving-state buffers (for snapshot / restore)

    // c, eps0 and mu0 must be mutually consistent (see the member declarations). A rounded eps0 = 8.85e-12
    // fails here with a relative difference of 2.4e-4 (threshold 1e-9).
    {
        const double c_implied = 1.0 / std::sqrt((double)epso * (double)muo);
        const double rel = std::fabs(c_implied - (double)c) / (double)c;
        std::printf("Constants: c=%.9e  eps0=%.10e  mu0=%.10e\n",
                    (double)c, (double)epso, (double)muo);
        std::printf("           1/sqrt(eps0*mu0) = %.9e   rel. diff vs c = %.3e\n",
                    c_implied, rel);
        if (rel > 1e-9) {
            std::fprintf(stderr,
                "FATAL: c, eps0 and mu0 are inconsistent (relative difference %.3e > 1e-9).\n"
                "  The vacuum speed of light in the update equations differs from the c used to label frequencies, so wavelengths would be mislabeled.\n", rel);
            return EXIT_FAILURE;
        }
    }

    int dev = 0;
    CUDA_CHECK(cudaSetDevice(dev));


    // ---------------------------------------------------------------------
    // Parameters: argv is parsed into fdtd::Config (config.hpp); here the Config values are copied into the
    // members. A Python front end can fill the Config directly and skip parse_argv.
    // ---------------------------------------------------------------------
    {
        std::string cfg_err;
        bool want_usage = false;
        bool ok = fdtd::parse_argv(argc, argv, cfg, cfg_err, want_usage);
        if (!cfg_err.empty()) std::fputs(cfg_err.c_str(), stderr);
        if (want_usage)       std::fputs(fdtd::usage_text(argv[0]).c_str(), stderr);
        if (!ok) return EXIT_FAILURE;
    }
    scene_case        = (SceneCase)cfg.scene_code();
    nfreq_cfg         = cfg.nfreq;
    radius_nm_cfg     = cfg.radius_nm;
    core_radius_nm_cfg= cfg.core_radius_nm;
    dy_nm_cfg         = cfg.dy_nm;
    if (!structure_check_reach(radius_nm_cfg)) return EXIT_FAILURE;
    if (grid.from(cfg, dy_nm_cfg, c) != 0) return EXIT_FAILURE;
    if (graded_finish(grid) != 0) return EXIT_FAILURE;   // graded grid only (guards, positions); uniform: returns 0

    // ---- MG3: device count (FDTD_OPEN_DEVICES=N, default 1). Read before the slab plan: with N > 1 the plan defaults to
    //      N slabs (FDTD_OPEN_DOMAINS, if set, must equal N). ----
    {
        int ndev = 1;
        if (const char* e = std::getenv("FDTD_OPEN_DEVICES")) {
            ndev = std::atoi(e);
            if (ndev < 1) throw std::runtime_error("FDTD_OPEN_DEVICES must be >= 1");
        }
        mg.ndev = ndev; mg.multi = ndev > 1;
        if (mg.multi) {
            int cnt = 0; CUDA_CHECK(cudaGetDeviceCount(&cnt));
            if (cnt < ndev) throw std::runtime_error("FDTD_OPEN_DEVICES=" + std::to_string(ndev) + " but only " + std::to_string(cnt) +
                                                     " CUDA device(s) are visible (CUDA_VISIBLE_DEVICES?)");
            if (std::getenv("FDTD_INCIDENT_DIR")) throw std::runtime_error("FDTD_INCIDENT_DIR (DPW) is not implemented with FDTD_OPEN_DEVICES > 1");
            if (g_sym_x) throw std::runtime_error("FDTD_SYM_X (x symmetry plane) is not implemented with FDTD_OPEN_DEVICES > 1 (no admissible split plane)");
        }
    }

    // ---- MG1b: x-slab plan (FDTD_OPEN_DOMAINS / FDTD_OPEN_SPLIT; default one slab = the original grid). The split
    //      rule needs the CPML thickness, the TF/SF and flux-box x faces and the QSCA2 face: host placements only. ----
    {
        fdtd::XSplitGeometry xg;
        xg.Nx = grid.Nx; xg.sym_x = (g_sym_x != 0);
        xg.nxPML_1 = g_sym_x ? 0 : geom_pml_cells(); xg.nxPML_2 = geom_pml_cells();
        { Source s0; s0.place_box(grid); xg.tfsf = s0.tfsf; xg.sfr = s0.sfr; }
        { Monitor m0; Source s1; place_flux_box(grid, m0, s1); xg.ntff = m0.ntff; }
        { ScatteredFluxBox q0; q0.configure(grid.Nx, grid.Nz, grid.Ny, 2); xg.n2 = q0.on ? q0.n2 : 0; }



        const auto plan = fdtd::plan_x_slabs(xg, mg.ndev);

        if (mg.multi && (int)plan.size() != mg.ndev)
            throw std::runtime_error("FDTD_OPEN_DEVICES=" + std::to_string(mg.ndev) + " needs exactly " + std::to_string(mg.ndev) +
                                     " x slabs (one per device), FDTD_OPEN_SPLIT gives " + std::to_string(plan.size()));
        dom.resize(plan.size());
        for (size_t d = 0; d < plan.size(); ++d) {
            Dom& D = dom[d];
            D.i0 = plan[d].i0; D.Nx = plan[d].Nx; D.last = (d + 1 == plan.size());
            D.gd = grid; D.gd.Nx = D.Nx;
            if (d == 0) { D.fld = &fld; D.rho = &rho; }
            else { D.own_fld.reset(new Fields()); D.own_rho.reset(new MaterialGrid()); D.fld = D.own_fld.get(); D.rho = D.own_rho.get(); }
            D.q = mg.multi ? (int)d : 0;   // MG3: slab d on device index d
        }
        // Reverse-test hooks for the multi-slab gates (never set in production): skip_h_halo drops the H halo copies;
        // local_i leaves the x-CPML thresholds AND the low-face coefficient pointers unshifted (kb = 0 instead of i0),
        // so every slab applies the low-face CPML with the real coefficients at its local i (Engine::step; the kernels
        // themselves are unchanged). no_wait (MG3) drops the cudaStreamWaitEvent before every halo copy (the copy may
        // read a plane the neighbour has not finished) and the consuming kernel's wait on the copy (it may read a ghost
        // plane not yet arrived). All are no-ops with one slab (no_wait also with one device).
        if (const char* e = std::getenv("FDTD_OPEN_MG_BUG")) {
            if (!std::strcmp(e, "skip_h_halo")) eng.mg_bug_skip_h_halo = true;
            else if (!std::strcmp(e, "local_i")) mg_bug_local_i = true;
            else if (!std::strcmp(e, "no_wait")) mg.bug_no_wait = true;
            else throw std::runtime_error("FDTD_OPEN_MG_BUG must be skip_h_halo, local_i or no_wait");
            std::printf("[mg] bug=%s\n", e);
        }
        for (Dom& D : dom) D.kb = mg_bug_local_i ? 0 : D.i0;   // the shift of the x-CPML thresholds / low-face coefficient pointers
        std::string s0 = "[", s1 = "[";
        for (size_t d = 0; d < dom.size(); ++d) { s0 += (d ? "," : "") + std::to_string(dom[d].i0); s1 += (d ? "," : "") + std::to_string(dom[d].Nx); }
        std::printf("[mg] domains=%d split i0=%s] Nx=%s]\n", (int)dom.size(), s0.c_str(), s1.c_str());
        if (dom.size() > 1 && std::getenv("FDTD_INCIDENT_DIR"))
            throw std::runtime_error("FDTD_INCIDENT_DIR (DPW oblique incidence: 1-D lattice lists and leak probe with global indices) is not routed across x slabs; FDTD_OPEN_DOMAINS > 1 refused");
    }

    // ---- MG3: the devices. Device index q = CUDA id q hosts slab q; index 0 is the current device (dev = 0) and keeps
    //      the Simulation's own arrays and Engine::stream. With one device: one entry, scope -1, nothing is ever
    //      cudaSetDevice'd. ----
    {
        mg.dev.assign(mg.ndev, MgDev());
        g_mg_devs.clear();
        for (int q = 0; q < mg.ndev; ++q) { mg.dev[q].id = mg.multi ? q : dev; mg.dev[q].scope = mg.multi ? q : -1; g_mg_devs.push_back(mg.dev[q].id); }
        mg.dev[0].stream = eng.stream; mg.dev[0].cstream = eng.stream;
        if (const char* e = std::getenv("FDTD_OPEN_MG_OVERLAP")) mg.overlap = std::atoi(e) != 0;
        if (const char* e = std::getenv("FDTD_OPEN_MG_GRAPH")) mg.graph_capture = std::atoi(e) != 0;
        if (const char* e = std::getenv("FDTD_OPEN_MG_COPY")) {
            if (!std::strcmp(e, "uva")) mg.copy_uva = true;
            else if (!std::strcmp(e, "peer")) mg.copy_uva = false;
            else throw std::runtime_error("FDTD_OPEN_MG_COPY must be peer or uva");
        }
        // FDTD_OPEN_MG_SCOPY default = auto: `step` (slices copied every step on the copy stream) on grids of at least
        // 8 M cells, `flush` below. Both are bit-identical (MG3a/b); measured on V100 x4: gridN 280 (22 M) step is 11 %
        // faster than flush, gridN 140 (2.7 M) step is 5-8 % slower (the per-step copies cost more than they hide).
        // The crossover between 2.7 M and 22 M was not measured; 8 M is the registered heuristic (manual section 10).
        mg.scopy_step = ((size_t)grid.Nx * (size_t)grid.Ny * (size_t)grid.Nz >= (size_t)8000000);
        mg.scopy_auto = true;
        if (const char* e = std::getenv("FDTD_OPEN_MG_SCOPY")) {
            mg.scopy_auto = false;
            if (!std::strcmp(e, "step")) mg.scopy_step = true;
            else if (!std::strcmp(e, "flush")) mg.scopy_step = false;
            else if (!std::strcmp(e, "auto")) mg.scopy_auto = true;
            else throw std::runtime_error("FDTD_OPEN_MG_SCOPY must be flush, step or auto");
        }
        if (mg.multi) {
            // peer access between the devices that exchange data: neighbouring slabs (halos) and device 0 with every
            // other device (monitor merges, chunked S slices, probe); canAccessPeer must be 1 both ways
            mg.peer_ok.assign((size_t)mg.ndev * mg.ndev, 1);
            for (int a = 0; a < mg.ndev; ++a) for (int b = 0; b < mg.ndev; ++b) {
                if (a == b) continue;
                int ok = 0; CUDA_CHECK(cudaDeviceCanAccessPeer(&ok, mg.dev[a].id, mg.dev[b].id)); mg.peer_ok[(size_t)a * mg.ndev + b] = ok;
            }
            auto enable_peer = [&](int a, int b) {
                if (a == b) return;
                if (!mg.peer_ok[(size_t)a * mg.ndev + b] || !mg.peer_ok[(size_t)b * mg.ndev + a])
                    throw std::runtime_error("FDTD_OPEN_DEVICES: devices " + std::to_string(mg.dev[a].id) + " and " + std::to_string(mg.dev[b].id) +
                                             " cannot access each other's memory (cudaDeviceCanAccessPeer = 0); use a node whose GPUs are peers");
                for (int q = 0; q < 2; ++q) {
                    const int me = q ? b : a, other = q ? a : b;
                    MgDevScope sc(mg.dev[me].id);
                    const cudaError_t e = cudaDeviceEnablePeerAccess(mg.dev[other].id, 0);
                    if (e == cudaErrorPeerAccessAlreadyEnabled) { (void)cudaGetLastError(); continue; }
                    CUDA_CHECK(e);
                }
            };
            for (int d = 0; d + 1 < (int)dom.size(); ++d) enable_peer(dom[d].q, dom[d + 1].q);
            for (int q = 1; q < mg.ndev; ++q) enable_peer(0, q);
            for (int q = 0; q < mg.ndev; ++q) {
                MgDev& V = mg.dev[q];
                MgDevScope sc(V.id);
                if (q > 0) CUDA_CHECK(cudaStreamCreate(&V.stream));   // blocking streams, like Engine::stream
                CUDA_CHECK(cudaStreamCreate(&V.cstream));
                CUDA_CHECK(cudaEventCreateWithFlags(&V.ev_Hb, cudaEventDisableTiming)); CUDA_CHECK(cudaEventCreateWithFlags(&V.ev_Eb, cudaEventDisableTiming));
                CUDA_CHECK(cudaEventCreateWithFlags(&V.ev_Hh, cudaEventDisableTiming)); CUDA_CHECK(cudaEventCreateWithFlags(&V.ev_Eh, cudaEventDisableTiming));
                CUDA_CHECK(cudaEventCreateWithFlags(&V.ev_join, cudaEventDisableTiming)); CUDA_CHECK(cudaEventCreateWithFlags(&V.ev_gat, cudaEventDisableTiming));
                CUDA_CHECK(cudaEventCreateWithFlags(&V.ev_prb, cudaEventDisableTiming));
            }
            // ev_sfree / ev_prb2 are always RECORDED on a device-0 stream (and waited by device q): cudaEventRecord needs
            // the event and the stream on the same device, so they belong to device 0's context
            for (int q = 0; q < mg.ndev; ++q) {
                MgDevScope sc(mg.dev[0].id);
                CUDA_CHECK(cudaEventCreateWithFlags(&mg.dev[q].ev_sfree, cudaEventDisableTiming));
                CUDA_CHECK(cudaEventCreateWithFlags(&mg.dev[q].ev_prb2, cudaEventDisableTiming));
            }
        }
        for (Dom& D : dom) { D.scope = mg.dev[D.q].scope; D.stream = mg.dev[D.q].stream; }
        eng.p_mg = &mg;
        {
            std::string mtx, ids;
            for (int a = 0; a < mg.ndev; ++a) { mtx += (a ? " ; " : ""); for (int b = 0; b < mg.ndev; ++b) mtx += (b ? "," : "") + std::to_string(mg.multi ? mg.peer_ok[(size_t)a * mg.ndev + b] : 1); }
            for (int q = 0; q < mg.ndev; ++q) ids += (q ? "," : "") + std::to_string(mg.dev[q].id);
            std::printf("[mg] devices=%d  ids=[%s]  canAccessPeer=[%s]  copy=%s\n", mg.ndev, ids.c_str(), mtx.c_str(), mg.multi ? (mg.copy_uva ? "uva" : "peer") : "d2d");
            const bool want_graph = std::getenv("FDTD_GRAPH") && std::atoi(std::getenv("FDTD_GRAPH")) != 0;
            std::printf("[mg] overlap=%s  graph=%s  scopy=%s\n", (mg.multi && mg.overlap) ? "on" : "off",
                        !want_graph ? "off" : (!mg.multi ? "capture" : (mg.graph_capture ? "capture (multi-device)" : "direct launches (FDTD_OPEN_MG_GRAPH=1 captures)")),
                        mg.multi ? (mg.scopy_step ? (mg.scopy_auto ? "step (auto: >= 8 M cells)" : "step") : (mg.scopy_auto ? "flush (auto: < 8 M cells)" : "flush")) : "n/a");
            if (mg.multi) std::printf("[mg] monitors: accumulators merged on device 0 (running: per-slab ranges; chunked: S slices per %s)\n", mg.scopy_step ? "step" : "chunk");
        }
    }

    for (Dom& D : dom) { MgDevScope sc(D.scope); D.fld->allocate(D.gd); }   // MG1b: per slab (one slab: fld.allocate(grid)); MG3: on the slab's device

    for (Dom& D : dom) { MgDevScope sc(D.scope); D.rho->allocate(D.gd); }


    mats.eps_bg = 1.0;
    mats.eps_core = 2.25;
    if (g_struct_on && g_struct_eps[1] > 0.0) mats.eps_core = g_struct_eps[1];   // structure file: the first constant eps

    scatterer_centre(grid, ic, kc, jc);

    radius = radius_nm_cfg * 1.0e-9;
    core_radius = core_radius_nm_cfg * 1.0e-9;
    if (mats.build(grid, epso, c) != 0) return EXIT_FAILURE;
    // The lifetime of the __constant__ material table is tied to mat_table, which zeroes it on destruction
    // (see MaterialTableGuard).
    mat_table.upload(mats.h_mat_model, mats.h_mat_is_drude, mats.h_mat_ca, mats.h_mat_cb, mats.h_mat_cc);
    switch (scene_case) {
        case SCENE_DRUDE_PARTICLE:      scene_name = "solid_drude_sphere"; break;
        case SCENE_DRUDE_SHELL_CORE:    scene_name = "drude_shell_dielectric_core"; break;
        case SCENE_DIELECTRIC_PARTICLE: scene_name = "dielectric_sphere"; break;
        case SCENE_VACUUM:              scene_name = "vacuum_no_scatterer"; break;
        case SCENE_STRUCTURE:           scene_name = "structure"; break;
        default:                        scene_name = "unknown"; break;
    }

    build_geometry(geom, scene_case, core_radius, radius);
    if (dom.size() == 1) rho.fill(grid, ic, kc, jc, geom);   // material ids come from the Geometry
    else {   // MG1b: the global maps on the host (same sampling, global indices), then each slab's x planes; a run of
             // x planes is one contiguous block (x slowest), planes i0 .. i0+Nx_d (Ex) / i0 .. i0+Nx_d+1 (Ez, Ey)
        const size_t pEx = ((size_t)(grid.Nz + 1) + 1u) * ((size_t)(grid.Ny + 1) + 1u);
        const size_t pEz = ((size_t)grid.Nz + 1u) * ((size_t)(grid.Ny + 1) + 1u);
        const size_t pEy = ((size_t)(grid.Nz + 1) + 1u) * ((size_t)grid.Ny + 1u);
        std::vector<unsigned char> mEx(((size_t)grid.Nx + 1u) * pEx, 0), mEz(((size_t)grid.Nx + 2u) * pEz, 0), mEy(((size_t)grid.Nx + 2u) * pEy, 0);
        fill_material_maps(grid, ic, kc, jc, geom, mEx.data(), mEz.data(), mEy.data());
        for (Dom& D : dom) {
            std::memcpy(D.rho->matEx, mEx.data() + (size_t)D.i0 * pEx, ((size_t)D.Nx + 1u) * pEx);
            std::memcpy(D.rho->matEz, mEz.data() + (size_t)D.i0 * pEz, ((size_t)D.Nx + 2u) * pEz);
            std::memcpy(D.rho->matEy, mEy.data() + (size_t)D.i0 * pEy, ((size_t)D.Nx + 2u) * pEy);
        }
    }

    if (g_passive_harmonic) {
        if (scene_case != SCENE_DRUDE_PARTICLE || dom.size() != 1 || mg.ndev != 1) {
            std::fprintf(stderr, "FATAL: FDTD_PASSIVE_HARMONIC currently needs one GPU/domain and the solid Drude sphere\n");
            return EXIT_FAILURE;
        }
        if (!rho.build_passive_interface(grid, mats, ic, kc, jc, radius)) {
            std::fprintf(stderr, "FATAL: passive harmonic interface coefficient/geometry screen failed\n");
            return EXIT_FAILURE;
        }
    }
    if (std::getenv("FDTD_SUBPIXEL") && std::atoi(std::getenv("FDTD_SUBPIXEL")) != 0) {   // step SP1 (src/subpixel.hpp)
        if (scene_case != SCENE_DIELECTRIC_PARTICLE) {
            std::fprintf(stderr, "FATAL: FDTD_SUBPIXEL=1 is implemented for the dielectric sphere (scene 3) only; the metal "
                                 "scenes keep the staircase (docs/limitations.md section 13)\n");
            return EXIT_FAILURE;
        }
        if (g_sym_x || g_sym_y || std::getenv("FDTD_VOLMON") || dom.size() != 1 || mg.ndev != 1 || std::getenv("FDTD_INCIDENT_DIR") || g_passive_harmonic) {
            std::fprintf(stderr, "FATAL: FDTD_SUBPIXEL=1 is not implemented with the symmetry planes, the volume monitor, several "
                                 "slabs or GPUs, the discrete plane wave or FDTD_PASSIVE_HARMONIC\n");
            return EXIT_FAILURE;
        }
        const double h = grid.graded ? grid.hmin : grid.dx;
        const Grid& G = grid;
        const double icc = ic, kcc = kc, jcc = jc;
        fdtd::SubpixPos pos = [&G, icc, kcc, jcc](int s, int i, int k, int j, double& x, double& y, double& z) {
            if (G.graded) {
                x = (s == 0) ? G.pHx[i] : G.pEx[i]; z = (s == 1) ? G.pHz[k] : G.pEz[k]; y = (s == 2) ? G.pHy[j] : G.pEy[j];
            } else {
                x = ((double)i - icc + (s == 0 ? 0.5 : 0.0)) * G.dx; z = ((double)k - kcc + (s == 1 ? 0.5 : 0.0)) * G.dz;
                y = ((double)j - jcc + (s == 2 ? 0.5 : 0.0)) * G.dy;
            }
        };
        const int N[3][3] = {{grid.Nx, grid.Nz + 1, grid.Ny + 1}, {grid.Nx + 1, grid.Nz, grid.Ny + 1}, {grid.Nx + 1, grid.Nz + 1, grid.Ny}};
        const char* bug = std::getenv("FDTD_SUBPIXEL_BUG");   // reverse-test hook, never set in production: "diag"
        const bool bug_diag = bug && std::string(bug) == "diag";
        if (bug_diag) std::printf("[SUBPIX] *** TOOTH: FDTD_SUBPIXEL_BUG=diag, no off-diagonal terms ***\n");
        const fdtd::SubpixList L = fdtd::build_subpixel(radius, mats.eps_core, mats.eps_bg, h, pos, N, 12, bug_diag);
        // every sample of the list must be inside the flux box (itself inside the TF region), at least 2 cells in
        Monitor mbox; Source sbox; place_flux_box(grid, mbox, sbox);
        const int lo = mbox.ntff + 2;
        for (size_t q = 0; q < L.src.size(); ++q) {
            const auto& e = L.src[q];
            const int m1 = e[1], m2 = e[2], m3 = e[3];
            if (m1 < lo || m2 < lo || m3 < lo || m1 > grid.Nx + 2 - lo || m2 > grid.Nz + 2 - lo || m3 > grid.Ny + 2 - lo) {
                std::fprintf(stderr, "FATAL: FDTD_SUBPIXEL=1: a smoothed sample lies outside the flux box\n"); return EXIT_FAILURE; }
        }
        std::vector<int4> ht(L.tgt.size()), hs(L.src.size());
        for (size_t t = 0; t < ht.size(); ++t) ht[t] = make_int4(L.tgt[t][0], L.tgt[t][1], L.tgt[t][2], L.tgt[t][3]);
        for (size_t q = 0; q < hs.size(); ++q) hs[q] = make_int4(L.src[q][0], L.src[q][1], L.src[q][2], L.src[q][3]);
        rho.buf_sp_rowp = fdtd::make_device<int>(L.rowp.size()); rho.buf_sp_tgt = fdtd::make_device<int4>(ht.size());
        rho.buf_sp_src = fdtd::make_device<int4>(hs.size()); rho.buf_sp_coef = fdtd::make_device<double>(L.coef.size());
        CUDA_CHECK(cudaMemcpy(rho.buf_sp_rowp.data(), L.rowp.data(), L.rowp.size() * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(rho.buf_sp_tgt.data(), ht.data(), ht.size() * sizeof(int4), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(rho.buf_sp_src.data(), hs.data(), hs.size() * sizeof(int4), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(rho.buf_sp_coef.data(), L.coef.data(), L.coef.size() * sizeof(double), cudaMemcpyHostToDevice));
        rho.sp_rowp = rho.buf_sp_rowp.data(); rho.sp_tgt = rho.buf_sp_tgt.data(); rho.sp_src = rho.buf_sp_src.data();
        rho.sp_coef = rho.buf_sp_coef.data(); rho.sp_n = (int)ht.size();
        rho.sp_dt_eps0 = mats.materials[MAT_VACUUM].cb * mats.eps_bg;   // dt / eps0
        std::printf("[SUBPIX] anisotropic subpixel smoothing of the dielectric sphere (FDTD_SUBPIXEL=1): %d targets, %zu terms; cut "
                    "cells Ex %d Ez %d Ey %d; filled volume vs 4/3 pi r^3: %+.2e %+.2e %+.2e; max |K_aa - 1/eps_stair| %.4f; h %.6g nm\n",
                    rho.sp_n, L.coef.size(), L.n_cut[0], L.n_cut[1], L.n_cut[2], L.vol_rel[0], L.vol_rel[1], L.vol_rel[2], L.max_dk, h * 1e9);
    }

    if (g_design_on) {   // --design (docs/inverse_design_m1.md): one slab, one device, uniform grid in this version
        if (dom.size() != 1 || mg.ndev != 1 || grid.graded) {
            std::fprintf(stderr, "FATAL: --design needs one slab, one device and a uniform grid in this version (FDTD_OPEN_DOMAINS, "
                                 "FDTD_OPEN_DEVICES, FDTD_NU_FINE_NM are refused)\n");
            return EXIT_FAILURE;
        }
        if (!design_setup(grid, mats, rho, des, epso)) return EXIT_FAILURE;
    }
    for (Dom& D : dom) { MgDevScope sc(D.scope); D.rho->build_drude_lists(D.gd, mats, *D.fld, D.last); }   // MG1b: slab-local lists (local strides); MG3: on the slab's device
    for (Dom& D : dom) { MgDevScope sc(D.scope); D.fld->allocate_dispersive(*D.rho, mats); }

    // MG1b: the TF/SF box and its face backups; MG3: every slab gets its own backup arrays (the global 2-D layout, only
    // its own i range is written and read), so no slab touches another device's memory. One slab: the MG1b call.
    for (Dom& D : dom) { MgDevScope sc(D.scope); src.allocate_faces(grid, *D.fld); }
    // Symmetry planes: the TF region starts at the plane (c_tfx / c_tfy are the i / j offsets, see
    // tf_plane_deltas). FDTD_SYM_BUG_TF is a test hook for a reverse test; never set in production.
    {
        int tfx = 0, tfy = 0; bool tooth_tf = false;
        tf_plane_deltas(src, tfx, tfy, tooth_tf);
        if (g_sym_x && !tooth_tf) {
            g_tfx_delta = tfx;
            mg_to_symbol_all(c_tfx, &g_tfx_delta, sizeof(int));   // MG3: on every device
        } else if (g_sym_x) std::printf("[SYM] *** TOOTH: TF region not extended to the mirror plane ***\n");
        if (g_sym_y) {   // y symmetry: the TF region starts at the PMC plane (j = 1)
            g_tfy_delta = tfy;
            mg_to_symbol_all(c_tfy, &g_tfy_delta, sizeof(int));
        }
    }

    // Flux box: ntff / tff, face extents and incident-line lengths (place_flux_box).
    place_flux_box(grid, mon, src); mon.nfreq = nfreq_cfg;

    if (check_geometry(grid, mon, ic, radius, core_radius, scene_case) != 0) return EXIT_FAILURE;
    if (g_sym_x) {   // x symmetry: the z- and y-normal faces start at the PEC plane
        const int fbx = 1;   // device flag c_fbx: flux-box x (i) indices start at the plane
        mg_to_symbol_all(c_fbx, &fbx, sizeof(int));
    }
    if (g_sym_y) {   // y symmetry: the x- and z-normal faces start at the PMC plane
        const int fby = 1;   // device flag c_fby: flux-box y (j) indices start at the plane
        mg_to_symbol_all(c_fby, &fby, sizeof(int));
    }

    src.wmax = 2.0 * pi * c / (300.0e-9);
    src.wmin = 2.0 * pi * c / (900.0e-9);
    src.wcenter = 0.5 * (src.wmax + src.wmin);
    src.tau = 4.0 / (src.wmax - src.wmin);
    src.build_pulse_table(grid);   // must come before bind_monitors, which copies the table pointer
    if (g_design_on) std::printf("[DESIGN] time: dt=%.17e s  pulse tau=%.17e s  t0=%.17e s  nmax=%d  (the source basis uses the same)\n",
                                 grid.dt, src.tau, 4.0 * src.tau, grid.nmax);
    if (g_design_on && !g_design.plane_wave) {   // --design "plane_wave": false: no incident wave; the host pulse is zeroed in Engine::step
        CUDA_CHECK(cudaMemset(src.pulse_table, 0, ((size_t)grid.nmax + 1u) * sizeof(fdtd::real_t)));
        std::printf("[DESIGN] plane_wave false: the incident pulse is zero (the flux-box spectra of this run are not meaningful)\n");
    }

    mon.build_buffers(grid, src, pi, c);

    src.build_lines(grid, mats, epso, muo);

    mats.DA = 1.0; mats.DB = grid.dt / muo;
    bnd.build(grid, mats, fld, epso, muo);
    // MG1b: CPML psi arrays per slab; the x-face arrays only in the slab that owns the face (everywhere under local_i)
    for (Dom& D : dom) { MgDevScope sc(D.scope); bnd.alloc_psi(D.gd, *D.fld, D.i0 == 0 || mg_bug_local_i, D.last || mg_bug_local_i); }
    // Only wave is a build-time temporary. omega must stay: the volume-monitor branch of
    // finalize_flux_and_c4 still reads mon.omega[nf].
    mon.buf_wave.release();

    for (Dom& D : dom) D.rho->advise(D.gd, mats, *D.fld, mg.dev[D.q].id);   // MG3: the slab's device
    bnd.advise(grid, dev);
    src.advise(grid, dev);

    for (Dom& D : dom) { MgDevScope sc(D.scope); D.rho->promote(); }


    src.promote();


    bnd.promote();

    mon.promote();
    CUDA_CHECK(cudaDeviceSynchronize());

    // ---- MG3: per-device replicas. Device index 0 keeps the arrays allocated above; every other device gets its own
    //      zero-initialised incident-line state and device copies of the final coefficient tables (source line, CPML
    //      b/c of all six faces, den_*), of the pulse table and of the phase / wstep tables, plus a step counter and a
    //      scratch snc. All are read every step by that device's kernels (Engine::step, k_phase_step). ----
    for (int q = 0; q < mg.ndev; ++q) {
        MgDev& V = mg.dev[q];
        if (q == 0) {
            V.Exinc = src.Exinc; V.Hyinc = src.Hyinc; V.Exlinc = src.Exlinc; V.Exrinc = src.Exrinc; V.Hylinc = src.Hylinc; V.Hyrinc = src.Hyrinc;
            V.caexinc = src.caexinc; V.cbexinc = src.cbexinc; V.dahyinc = src.dahyinc; V.dbhyinc = src.dbhyinc;
            V.caexl = src.caexl; V.cbexl = src.cbexl; V.caexr = src.caexr; V.cbexr = src.cbexr;
            V.dahyl = src.dahyl; V.dbhyl = src.dbhyl; V.dahyr = src.dahyr; V.dbhyr = src.dbhyr;
            V.pulse_table = src.pulse_table; V.step_dev = src.step_dev;
            V.be_x_1 = bnd.be_x_1; V.be_x_2 = bnd.be_x_2; V.be_z_1 = bnd.be_z_1; V.be_z_2 = bnd.be_z_2; V.be_y_1 = bnd.be_y_1; V.be_y_2 = bnd.be_y_2;
            V.bh_x_1 = bnd.bh_x_1; V.bh_x_2 = bnd.bh_x_2; V.bh_z_1 = bnd.bh_z_1; V.bh_z_2 = bnd.bh_z_2; V.bh_y_1 = bnd.bh_y_1; V.bh_y_2 = bnd.bh_y_2;
            V.ce_x_1 = bnd.ce_x_1; V.ce_x_2 = bnd.ce_x_2; V.ce_z_1 = bnd.ce_z_1; V.ce_z_2 = bnd.ce_z_2; V.ce_y_1 = bnd.ce_y_1; V.ce_y_2 = bnd.ce_y_2;
            V.ch_x_1 = bnd.ch_x_1; V.ch_x_2 = bnd.ch_x_2; V.ch_z_1 = bnd.ch_z_1; V.ch_z_2 = bnd.ch_z_2; V.ch_y_1 = bnd.ch_y_1; V.ch_y_2 = bnd.ch_y_2;
            V.den_ex = bnd.den_ex; V.den_ez = bnd.den_ez; V.den_ey = bnd.den_ey; V.den_hx = bnd.den_hx; V.den_hz = bnd.den_hz; V.den_hy = bnd.den_hy;
            V.phase = mon.phase; V.wstep = mon.wstep; V.snc = mon.snc;
            continue;
        }
        V.Exinc = mg.alloc<fdtd::real_t>(q, src.buf_Exinc.size()); V.Hyinc = mg.alloc<fdtd::real_t>(q, src.buf_Hyinc.size());
        V.Exlinc = mg.alloc<fdtd::real_t>(q, src.buf_Exlinc.size()); V.Exrinc = mg.alloc<fdtd::real_t>(q, src.buf_Exrinc.size());
        V.Hylinc = mg.alloc<fdtd::real_t>(q, src.buf_Hylinc.size()); V.Hyrinc = mg.alloc<fdtd::real_t>(q, src.buf_Hyrinc.size());
        V.caexinc = mg.dup(q, src.caexinc, src.buf_caexinc.size()); V.cbexinc = mg.dup(q, src.cbexinc, src.buf_cbexinc.size());
        V.dahyinc = mg.dup(q, src.dahyinc, src.buf_dahyinc.size()); V.dbhyinc = mg.dup(q, src.dbhyinc, src.buf_dbhyinc.size());
        V.caexl = mg.dup(q, src.caexl, src.buf_caexl.size()); V.cbexl = mg.dup(q, src.cbexl, src.buf_cbexl.size());
        V.caexr = mg.dup(q, src.caexr, src.buf_caexr.size()); V.cbexr = mg.dup(q, src.cbexr, src.buf_cbexr.size());
        V.dahyl = mg.dup(q, src.dahyl, src.buf_dahyl.size()); V.dbhyl = mg.dup(q, src.dbhyl, src.buf_dbhyl.size());
        V.dahyr = mg.dup(q, src.dahyr, src.buf_dahyr.size()); V.dbhyr = mg.dup(q, src.dbhyr, src.buf_dbhyr.size());
        V.pulse_table = mg.dup(q, src.pulse_table, src.buf_pulse_table.size()); V.step_dev = mg.alloc<int>(q, 1);
        V.be_x_1 = mg.dup(q, bnd.be_x_1, bnd.buf_be_x_1.size()); V.be_x_2 = mg.dup(q, bnd.be_x_2, bnd.buf_be_x_2.size());
        V.be_z_1 = mg.dup(q, bnd.be_z_1, bnd.buf_be_z_1.size()); V.be_z_2 = mg.dup(q, bnd.be_z_2, bnd.buf_be_z_2.size());
        V.be_y_1 = mg.dup(q, bnd.be_y_1, bnd.buf_be_y_1.size()); V.be_y_2 = mg.dup(q, bnd.be_y_2, bnd.buf_be_y_2.size());
        V.bh_x_1 = mg.dup(q, bnd.bh_x_1, bnd.buf_bh_x_1.size()); V.bh_x_2 = mg.dup(q, bnd.bh_x_2, bnd.buf_bh_x_2.size());
        V.bh_z_1 = mg.dup(q, bnd.bh_z_1, bnd.buf_bh_z_1.size()); V.bh_z_2 = mg.dup(q, bnd.bh_z_2, bnd.buf_bh_z_2.size());
        V.bh_y_1 = mg.dup(q, bnd.bh_y_1, bnd.buf_bh_y_1.size()); V.bh_y_2 = mg.dup(q, bnd.bh_y_2, bnd.buf_bh_y_2.size());
        V.ce_x_1 = mg.dup(q, bnd.ce_x_1, bnd.buf_ce_x_1.size()); V.ce_x_2 = mg.dup(q, bnd.ce_x_2, bnd.buf_ce_x_2.size());
        V.ce_z_1 = mg.dup(q, bnd.ce_z_1, bnd.buf_ce_z_1.size()); V.ce_z_2 = mg.dup(q, bnd.ce_z_2, bnd.buf_ce_z_2.size());
        V.ce_y_1 = mg.dup(q, bnd.ce_y_1, bnd.buf_ce_y_1.size()); V.ce_y_2 = mg.dup(q, bnd.ce_y_2, bnd.buf_ce_y_2.size());
        V.ch_x_1 = mg.dup(q, bnd.ch_x_1, bnd.buf_ch_x_1.size()); V.ch_x_2 = mg.dup(q, bnd.ch_x_2, bnd.buf_ch_x_2.size());
        V.ch_z_1 = mg.dup(q, bnd.ch_z_1, bnd.buf_ch_z_1.size()); V.ch_z_2 = mg.dup(q, bnd.ch_z_2, bnd.buf_ch_z_2.size());
        V.ch_y_1 = mg.dup(q, bnd.ch_y_1, bnd.buf_ch_y_1.size()); V.ch_y_2 = mg.dup(q, bnd.ch_y_2, bnd.buf_ch_y_2.size());
        V.den_ex = mg.dup(q, bnd.den_ex, bnd.buf_den_ex.size()); V.den_ez = mg.dup(q, bnd.den_ez, bnd.buf_den_ez.size()); V.den_ey = mg.dup(q, bnd.den_ey, bnd.buf_den_ey.size());
        V.den_hx = mg.dup(q, bnd.den_hx, bnd.buf_den_hx.size()); V.den_hz = mg.dup(q, bnd.den_hz, bnd.buf_den_hz.size()); V.den_hy = mg.dup(q, bnd.den_hy, bnd.buf_den_hy.size());
        V.phase = mg.dup(q, mon.phase, mon.buf_phase.size()); V.wstep = mg.dup(q, mon.wstep, mon.buf_wstep.size());
        V.snc = mg.alloc<fdtd::cacc_t>(q, mon.buf_snc.size());
        V.d_part = mg.alloc<double>(q, 256);
    }
    if (mg.multi) mg.sync_devices();

    eng.build(grid, rho, src, mon);
    for (Dom& D : dom) eng.build_domain(D, src);   // MG1b: per-slab launch configurations (one slab: those of build())
    eng.bind_domains(dom);


    FDTD_CONTRACT_NUMBER("openspace:pml", geom_pml_cells());
    std::printf("Starting OPT20 baseline CLI CUDA run: scene=%s, grid.Nx=%d, grid.Nz=%d, grid.Ny=%d, grid.nmax=%d\n", scene_name, grid.Nx, grid.Nz, grid.Ny, grid.nmax);
    start_clock = std::clock();
    return 0;
}





int Simulation::run(RerunTest* rerun) {
    // ------------------------------------------------------------
    // Time-step loop. Order within one step (Engine::step):
    //   1. incident H half-step
    //   2. Hx / Hy / Hz full updates + TFSF corrections
    //   3. pulse construction + incident E half-step
    //   4. Ex / Ey / Ez full updates + TFSF corrections
    //   5. boundary clamp
    //   6. spectra accumulation
    // ------------------------------------------------------------
    prb.probe_fp = std::fopen("probe_timeseries.csv", "w");   // debug probe output
    if (prb.probe_fp) {
        CUDA_CHECK(cudaMalloc(&prb.d_probe, sizeof(double)));
        CUDA_CHECK(cudaMalloc(&prb.d_part, 256 * sizeof(double)));
        prb.stream = eng.stream;   // probe reductions run on the simulation stream
        mg.dev[0].d_part = prb.d_part;   // MG3: device 0's partials (the other devices' were allocated in setup)
        // Probe point on the Ex grid: 5 cells beyond the sphere surface along x.
        int pi = (int)(ic + radius / grid.dx) + 5;
        if (grid.graded) {   // graded: the first Ex node outside the sphere (physical position), then 5 cells further
            pi = grid.gx.c;
            while (pi < grid.Nx && grid.pHx[pi] <= radius) ++pi;
            pi += 5;
        }
        if (pi > grid.Nx - 1) pi = grid.Nx - 1;
        prb.probe_idx = idx3(pi, (int)kc, (int)jc, grid.Nz + 1, grid.Ny + 1);
        std::fprintf(prb.probe_fp, "# step,sumE2,sumPsi2,Ex_probe  (probe i=%d k=%d j=%d)\n",
                     pi, (int)kc, (int)jc);
        std::printf("PATCH 006 diagnostics -> probe_timeseries.csv (every %d steps)\n", prb.probe_every);
    }

    // ---- Memory invariant before the time loop: every pointer the loop uses must be device-resident ----
    {
        int n_bad = 0;
        FDTD_AUDIT(fld.Ex); FDTD_AUDIT(fld.Ex_prev); FDTD_AUDIT(fld.Exbb); FDTD_AUDIT(mon.Exefb_c); FDTD_AUDIT(mon.Exefd_c); FDTD_AUDIT(mon.Exeff_c);
        FDTD_AUDIT(mon.Exefu_c); FDTD_AUDIT(fld.Exff); FDTD_AUDIT(src.Exinc); FDTD_AUDIT(mon.Exincefb_c); FDTD_AUDIT(mon.Exincefd_c); FDTD_AUDIT(mon.Exinceff_c);
        FDTD_AUDIT(mon.Exincefu_c); FDTD_AUDIT(src.Exlinc); FDTD_AUDIT(src.Exrinc); FDTD_AUDIT(fld.Ez); FDTD_AUDIT(fld.Ez_prev); FDTD_AUDIT(mon.Ezefd_c);
        FDTD_AUDIT(mon.Ezefl_c); FDTD_AUDIT(mon.Ezefr_c); FDTD_AUDIT(mon.Ezefu_c); FDTD_AUDIT(fld.Ezll); FDTD_AUDIT(fld.Ezrr); FDTD_AUDIT(fld.Ey);
        FDTD_AUDIT(fld.Ey_prev); FDTD_AUDIT(mon.Eyefb_c); FDTD_AUDIT(mon.Eyeff_c); FDTD_AUDIT(mon.Eyefl_c); FDTD_AUDIT(mon.Eyefr_c); FDTD_AUDIT(fld.Hx);
        FDTD_AUDIT(mon.Hxefb_c); FDTD_AUDIT(mon.Hxefd_c); FDTD_AUDIT(mon.Hxeff_c); FDTD_AUDIT(mon.Hxefu_c); FDTD_AUDIT(fld.Hz); FDTD_AUDIT(fld.Hzdd);
        FDTD_AUDIT(mon.Hzefd_c); FDTD_AUDIT(mon.Hzefl_c); FDTD_AUDIT(mon.Hzefr_c); FDTD_AUDIT(mon.Hzefu_c); FDTD_AUDIT(fld.Hzuu); FDTD_AUDIT(fld.Hy);
        FDTD_AUDIT(fld.Hybb); FDTD_AUDIT(mon.Hyefb_c); FDTD_AUDIT(mon.Hyeff_c); FDTD_AUDIT(mon.Hyefl_c); FDTD_AUDIT(mon.Hyefr_c); FDTD_AUDIT(fld.Hyff);
        FDTD_AUDIT(src.Hyinc); FDTD_AUDIT(mon.Hyincefb_c); FDTD_AUDIT(mon.Hyinceff_c); FDTD_AUDIT(mon.Hyincefl_c); FDTD_AUDIT(mon.Hyincefr_c); FDTD_AUDIT(src.Hylinc);
        FDTD_AUDIT(src.Hyrinc); FDTD_AUDIT(bnd.be_x_1); FDTD_AUDIT(bnd.be_x_2); FDTD_AUDIT(bnd.be_z_1); FDTD_AUDIT(bnd.be_z_2); FDTD_AUDIT(bnd.be_y_1);
        FDTD_AUDIT(bnd.be_y_2); FDTD_AUDIT(bnd.bh_x_1); FDTD_AUDIT(bnd.bh_x_2); FDTD_AUDIT(bnd.bh_z_1); FDTD_AUDIT(bnd.bh_z_2); FDTD_AUDIT(bnd.bh_y_1);
        FDTD_AUDIT(bnd.bh_y_2); FDTD_AUDIT(src.caexinc); FDTD_AUDIT(src.caexl); FDTD_AUDIT(src.caexr); FDTD_AUDIT(src.cbexinc); FDTD_AUDIT(src.cbexl);
        FDTD_AUDIT(src.cbexr); FDTD_AUDIT(bnd.ce_x_1); FDTD_AUDIT(bnd.ce_x_2); FDTD_AUDIT(bnd.ce_z_1); FDTD_AUDIT(bnd.ce_z_2); FDTD_AUDIT(bnd.ce_y_1);
        FDTD_AUDIT(bnd.ce_y_2); FDTD_AUDIT(bnd.ch_x_1); FDTD_AUDIT(bnd.ch_x_2); FDTD_AUDIT(bnd.ch_z_1); FDTD_AUDIT(bnd.ch_z_2); FDTD_AUDIT(bnd.ch_y_1);
        FDTD_AUDIT(bnd.ch_y_2); FDTD_AUDIT(src.dahyinc); FDTD_AUDIT(src.dahyl); FDTD_AUDIT(src.dahyr); FDTD_AUDIT(src.dbhyinc); FDTD_AUDIT(src.dbhyl);
        FDTD_AUDIT(src.dbhyr); FDTD_AUDIT(bnd.den_ex); FDTD_AUDIT(bnd.den_ez); FDTD_AUDIT(bnd.den_ey); FDTD_AUDIT(bnd.den_hx); FDTD_AUDIT(bnd.den_hz);
        FDTD_AUDIT(bnd.den_hy); FDTD_AUDIT(rho.matEx); FDTD_AUDIT(rho.matEz); FDTD_AUDIT(rho.matEy); FDTD_AUDIT(mon.phase); FDTD_AUDIT(fld.Qx_re);
        if (g_passive_harmonic) {
            const PassiveInterfaceComponent* p[3] = {&rho.passiveEx, &rho.passiveEz, &rho.passiveEy};
            for (const auto* q : p) {
                FDTD_AUDIT(q->list); FDTD_AUDIT(q->coeff); FDTD_AUDIT(q->old);
                FDTD_AUDIT(q->Qre); FDTD_AUDIT(q->Qim);
            }
        }
        FDTD_AUDIT(fld.Qx_im); FDTD_AUDIT(fld.Qz_re); FDTD_AUDIT(fld.Qz_im); FDTD_AUDIT(fld.Qy_re); FDTD_AUDIT(fld.Qy_im); FDTD_AUDIT(fld.psi_Exz_1); FDTD_AUDIT(fld.psi_Exz_2); FDTD_AUDIT(fld.psi_Exy_1); FDTD_AUDIT(fld.psi_Exy_2);
        FDTD_AUDIT(fld.psi_Ezx_1); FDTD_AUDIT(fld.psi_Ezx_2); FDTD_AUDIT(fld.psi_Ezy_1); FDTD_AUDIT(fld.psi_Ezy_2); FDTD_AUDIT(fld.psi_Eyx_1); FDTD_AUDIT(fld.psi_Eyx_2);
        FDTD_AUDIT(fld.psi_Eyz_1); FDTD_AUDIT(fld.psi_Eyz_2); FDTD_AUDIT(fld.psi_Hxz_1); FDTD_AUDIT(fld.psi_Hxz_2); FDTD_AUDIT(fld.psi_Hxy_1); FDTD_AUDIT(fld.psi_Hxy_2);
        FDTD_AUDIT(fld.psi_Hzx_1); FDTD_AUDIT(fld.psi_Hzx_2); FDTD_AUDIT(fld.psi_Hzy_1); FDTD_AUDIT(fld.psi_Hzy_2); FDTD_AUDIT(fld.psi_Hyx_1); FDTD_AUDIT(fld.psi_Hyx_2);
        FDTD_AUDIT(fld.psi_Hyz_1); FDTD_AUDIT(fld.psi_Hyz_2); FDTD_AUDIT(mon.snc); FDTD_AUDIT(mon.wstep);
        for (size_t d = 1; d < dom.size(); ++d) {   // MG1b: the further slabs' own arrays
            const Fields& F = *dom[d].fld; const MaterialGrid& R = *dom[d].rho;
            FDTD_AUDIT(F.Ex); FDTD_AUDIT(F.Ez); FDTD_AUDIT(F.Ey); FDTD_AUDIT(F.Hx); FDTD_AUDIT(F.Hz); FDTD_AUDIT(F.Hy);
            FDTD_AUDIT(R.matEx); FDTD_AUDIT(R.matEz); FDTD_AUDIT(R.matEy); FDTD_AUDIT(R.drudeExList); FDTD_AUDIT(R.drudeEzList); FDTD_AUDIT(R.drudeEyList);
            FDTD_AUDIT(F.Qx_re); FDTD_AUDIT(F.Qz_re); FDTD_AUDIT(F.Qy_re); FDTD_AUDIT(F.Ex_prev); FDTD_AUDIT(F.Ez_prev); FDTD_AUDIT(F.Ey_prev);
            FDTD_AUDIT(F.psi_Exz_1); FDTD_AUDIT(F.psi_Ezx_1); FDTD_AUDIT(F.psi_Ezx_2); FDTD_AUDIT(F.psi_Hzx_1); FDTD_AUDIT(F.psi_Hzx_2); FDTD_AUDIT(F.psi_Hyz_2);
        }
        if (n_bad) {
            std::fprintf(stderr,
                "\nFATAL: %d pointers used by the time loop are not in device memory.\n"
                "  On WSL, managed memory bandwidth is only 8.2 GB/s (device: 325.5),\n"
                "  and allocations are capped at 1 GB. This causes a silent slowdown or OOM on large grids.\n"
                "  Use dcalloc<T>() instead, or call promote_managed_to_device() before use.\n", n_bad);
            return EXIT_FAILURE;
        }
        std::printf("Memory audit: every time-loop pointer checked, all device-resident\n");
    }

    // ---------------------------------------------------------------------
    // Group timing needs two cudaDeviceSynchronize per step (for cudaEventElapsedTime), which keeps the host
    // from queuing kernel launches ahead of the GPU. It is off by default (see step_plan.hpp);
    // FDTD_TIMING=1 turns it on (the verify.sh speed gate exports it).
    // ---------------------------------------------------------------------
    if (const char* s_tm = std::getenv("FDTD_TIMING")) run_opts.group_timing = (std::atoi(s_tm) != 0);

    // FDTD_STOP_AT=K installs a callback that returns false at step K, to exercise the cancellation point.
    // Early stopping in inverse design, Ctrl-C from Python and auto-stop use the same path.
    if (const char* s_st = std::getenv("FDTD_STOP_AT")) {
        const int stop_at = std::atoi(s_st);
        if (stop_at > 0) {
            run_opts.callback_every = 1;
            run_opts.on_step = [stop_at](const fdtd::StepContext& ctx) -> bool {
                return ctx.step < stop_at;
            };
        }
    }
    tim.timing_mode = run_opts.group_timing ? 1 : 0;
    tim.stream = eng.stream;   // timing events on the same stream as the work
    mg.timing = mg.multi && run_opts.group_timing;   // MG3: join the devices into eng.stream before every group's stop mark

    // =====================================================================
    // Shapes (views) of all 3D arrays, built once here; kernels use no hand-written strides.
    //
    // Note: after the time loop, demote_device_to_host() replaces the pointers of the NTFF *_c accumulators.
    // The v_*_c views built here are valid only inside the time loop and must not be used after the
    // demotion (they would point to freed device memory). All current uses are inside the loop.
    // =====================================================================
    for (Dom& D : dom) D.fld->build_views(D.gd, bnd);   // MG1b: slab shapes (one slab: fld.build_views(grid, bnd))
    mon.build_views();
    for (Dom& D : dom) D.rho->build_views(D.gd);


    // Hand the DFT accumulation launches of the time loop to one backend object.
    bind_monitors(monitors, grid, rho, bnd, src, mon, dom, eng, mg);

    // -----------------------------------------------------------------------
    // Volume monitor (FDTD_VOLMON), a self-check:
    //   FDTD_VOLMON=face  region = one layer on the front (high-z) face of the flux box. The Ex accumulator
    //                     must be bit-identical to Exeff_c: tests the mechanism.
    //   FDTD_VOLMON=vol   region = bounding box of the scatterer + Drude mask. Computes the power absorbed in
    //                     the volume and compares it with the flux-box ABSX: tests the physics (two
    //                     independent paths).
    // Keep them separate: a face failure is a code bug, a vol mismatch may just be discretisation.
    // Region fields: j runs along y, k along z, i along x.
    // -----------------------------------------------------------------------
    const char* volmon_mode = std::getenv("FDTD_VOLMON");
    if (volmon_mode) {
        VolumeDftMonitor& V = monitors.volume;
        V.nfreq = mon.nfreq;
        V.phase = mon.phase;
        for (const Dom& D : dom) {   // MG1b: each slab's arrays; setup() cuts the region's flat cell range per slab
            const Fields& F = *D.fld; const MaterialGrid& R = *D.rho;
            VolumeDftMonitor::Dom vd;
            vd.Ex = F.Ex; vd.Ez = F.Ez; vd.Ey = F.Ey;
            vd.sEx = F.v_Ex.shape(); vd.sEz = F.v_Ez.shape(); vd.sEy = F.v_Ey.shape();
            vd.matEx = R.matEx; vd.matEz = R.matEz; vd.matEy = R.matEy;
            vd.sMatEx = R.v_matEx.shape(); vd.sMatEz = R.v_matEz.shape(); vd.sMatEy = R.v_matEy.shape();
            vd.i0 = D.i0; vd.Nxd = D.Nx;
            vd.q = D.q; vd.scope = D.scope; vd.stream = D.stream; vd.phase = mg.dev[D.q].phase;   // MG3: the slab's device
            V.dom.push_back(vd);
        }
        // Region (i, k, j) from volmon_region: face = the Exeff_c face, vol = scatterer bounding box + margin.
        // For vol, eps'' comes from the Drude formula or, for a pole-residue material, from the loaded poles
        // (check B in finish(); item B8 replaced the earlier FATAL guard for pole-residue materials).
        const int vm_kind = volmon_region(volmon_mode, grid, mon, ic, kc, jc, radius, V.region);
        if (vm_kind == 0) {
            std::fprintf(stderr, "FDTD_VOLMON must be face or vol, got: %s\n", volmon_mode);
            return EXIT_FAILURE;
        }
        V.drude_only = (vm_kind == 2);
        V.enabled = true;
        V.setup();
        V.mg_replicate(mg);   // MG3: rep[0] = the buffers above; replicas on the other devices
    }
    // DFT backend. The default is the running DFT, and the default path must stay bitwise identical (the
    // validation profile is the default; the production profile is covered by the acceptance suite).
    dft = &monitors;
    const char* s_be_env = std::getenv("FDTD_DFT_BACKEND");
#ifdef FDTD_PRODUCTION_CHUNKED
    if (!s_be_env) {   // production build: chunked DFT with fp32 SGEMM is the default for every feature
        s_be_env = "chunked";
        std::printf("[PROD] DFT backend default: chunked  (fastest that passes the accuracy gate; FDTD_DFT_BACKEND=running overrides)\n");
    }
#endif
    if (const char* s_be = s_be_env) {
        if (std::string(s_be) == "chunked") {
            chunked.reuse_T = (rerun != nullptr) && rerun->have;
            chunked.base = &monitors; chunked.setup(); dft = &chunked;
            // FDTD_C32_BUG_NOREG: reverse-test hook (S / ph0 left out of the registry); never set in production.
            if (!std::getenv("FDTD_C32_BUG_NOREG")) {
                registry.add("S", &chunked.buf_S);
                registry.add("ph0", &chunked.buf_ph0);
                if (chunked.outer) { registry.add("c32o_S", &chunked.outer->buf_S); registry.add("c32o_ph0", &chunked.outer->buf_ph0); }
            } else std::printf("[C32] *** TOOTH: S / ph0 not in the registry ***\n");
        }
        else if (std::string(s_be) != "running") {
            std::fprintf(stderr, "FDTD_DFT_BACKEND must be running or chunked, got: %s\n", s_be);
            return EXIT_FAILURE;
        }
    }
    std::printf("Monitor backend: %s (nfreq=%d)\n", dft->name(), dft->config().nfreq);

    // --auto-shutoff LEVEL / FDTD_AUTO_SHUTOFF (src/auto_shutoff.cuh, docs/autostop.md section 8). On by default
    // (level 1e-6); 0 = off. Every check sums E^2 over the region inside the CPML of every x slab (each on its own
    // device and stream) and the loop stops after the first check past the source at which the sum is <= level * peak.
    // A run that reaches nmax first is identical to a run without the shutoff (nothing runs between checks).
    fdtd_shutoff::Rule shut;
    std::vector<fdtd_shutoff::Accum> shut_acc;                 // one per device (Dom::scope; -1 = the only device)
    struct ShutBox { int d; const fdtd::real_t* f; fdtd_shutoff::Box b; };
    std::vector<ShutBox> shut_box;                             // one per (x slab, E component)
    {
        std::string err;
        if (!fdtd_shutoff::parse_level(std::getenv("FDTD_AUTO_SHUTOFF"), 1e-6, shut.frac, err)) { std::fprintf(stderr, "FATAL: %s\n", err.c_str()); return EXIT_FAILURE; }
        FDTD_CONTRACT_NUMBER("openspace:shutoff-level", shut.frac);
        if (shut.frac > 0.0) {
            // region: every node strictly inside the CPML slabs (two cells of margin on the low side as the energy region
            // of docs/autostop.md); i, k, j are the global indices of the x, z, y axes
            const int ilo = bnd.nxPML_1 + 2, ihi = grid.Nx - bnd.nxPML_2, klo = bnd.nzPML_1 + 2, khi = grid.Nz - bnd.nzPML_2,
                      jlo = bnd.nyPML_1 + 2, jhi = grid.Ny - bnd.nyPML_2;
            if (ihi - ilo < 2 || khi - klo < 2 || jhi - jlo < 2) { std::printf("[SHUTOFF] off: the grid is too small for a region inside the CPML\n"); shut.frac = 0.0; }
            long long max_nodes = 1;
            for (size_t d = 0; shut.frac > 0.0 && d < dom.size(); ++d) {
                const Dom& D = dom[d];
                const fdtd::View3<fdtd::real_t>* v[3] = {&D.fld->v_Ex, &D.fld->v_Ez, &D.fld->v_Ey};
                const fdtd::real_t* f[3] = {D.fld->Ex, D.fld->Ez, D.fld->Ey};
                // this slab owns the global planes i0 + 1 .. i0 + Nx (local 1 .. Nx)
                const int gi0 = std::max(ilo, D.i0 + 1), gi1 = std::min(ihi, D.i0 + D.Nx);
                for (int c = 0; c < 3 && gi1 >= gi0; ++c) {
                    fdtd_shutoff::Box b;
                    b.si = (long long)(v[c]->d2 + 1) * (v[c]->d3 + 1); b.sk = v[c]->d3 + 1; b.sj = 1; b.base = 0;
                    b.i0 = gi0 - D.i0; b.ni = gi1 - gi0 + 1; b.k0 = klo; b.nk = khi - klo + 1; b.j0 = jlo; b.nj = jhi - jlo + 1;
                    shut_box.push_back(ShutBox{(int)d, f[c], b});
                    max_nodes = std::max(max_nodes, b.count());
                }
                bool have = false; for (const auto& A : shut_acc) have |= (A.dev == D.scope);
                if (!have) { fdtd_shutoff::Accum A; A.setup(D.scope, max_nodes); shut_acc.push_back(A); }
            }
            for (auto& A : shut_acc) if (A.nb < fdtd_shutoff::blocks(max_nodes)) { A.release(); A.setup(A.dev, max_nodes); }
        }
        if (shut.frac > 0.0 && rerun) { std::printf("[SHUTOFF] off: FDTD_RERUN_AT (the rule's state is not part of the snapshot)\n"); shut.frac = 0.0; }
        if (shut.frac > 0.0) {
            // checks at chunk ends only (the chunked DFT's samples sit in slots step mod T): the interval is a multiple of T
            if (dft == &chunked && shut.every % chunked.T != 0) shut.every = ((shut.every + chunked.T - 1) / chunked.T) * chunked.T;
            // the source has ended (the pulse is centred at 4 tau and below e^-25 of its peak after 9 tau) and its front
            // has crossed the grid's diagonal once more (coarse spacings, so a graded grid is covered) plus the incident
            // line's absorbing layer, at the time step; plus one interval
            const double diag = std::sqrt(std::pow(grid.Nx * grid.dx, 2) + std::pow(grid.Ny * grid.dy, 2) + std::pow(grid.Nz * grid.dz, 2));
            shut.t_clear = (long)std::ceil(9.0 * src.tau / grid.dt) + (long)std::ceil((diag + 2.0 * src.pm * grid.dz) / ((double)c * grid.dt)) + shut.every;
            eng.p_sh = &shut;
            fdtd_shutoff::print_header(shut, "the region inside the CPML", (int)dom.size());
        } else std::printf("[SHUTOFF] off: the run goes to nmax = %d\n", grid.nmax);
    }

    {   // outer box (QSCA2) and volume accumulators are simulation state too; unallocated ones are skipped
        ScatteredFluxBox& q = monitors.sca2;
        registry.add("sca2_Hyeff2", &q.buf_Hyeff2_c); registry.add("sca2_Hyefb2", &q.buf_Hyefb2_c);
        registry.add("sca2_Exeff2", &q.buf_Exeff2_c); registry.add("sca2_Exefb2", &q.buf_Exefb2_c);
        registry.add("sca2_Hxeff2", &q.buf_Hxeff2_c); registry.add("sca2_Hxefb2", &q.buf_Hxefb2_c);
        registry.add("sca2_Eyeff2", &q.buf_Eyeff2_c); registry.add("sca2_Eyefb2", &q.buf_Eyefb2_c);
        registry.add("sca2_Hyefr2", &q.buf_Hyefr2_c); registry.add("sca2_Hyefl2", &q.buf_Hyefl2_c);
        registry.add("sca2_Ezefr2", &q.buf_Ezefr2_c); registry.add("sca2_Ezefl2", &q.buf_Ezefl2_c);
        registry.add("sca2_Hzefr2", &q.buf_Hzefr2_c); registry.add("sca2_Hzefl2", &q.buf_Hzefl2_c);
        registry.add("sca2_Eyefr2", &q.buf_Eyefr2_c); registry.add("sca2_Eyefl2", &q.buf_Eyefl2_c);
        registry.add("sca2_Hzefu2", &q.buf_Hzefu2_c); registry.add("sca2_Hzefd2", &q.buf_Hzefd2_c);
        registry.add("sca2_Exefu2", &q.buf_Exefu2_c); registry.add("sca2_Exefd2", &q.buf_Exefd2_c);
        registry.add("sca2_Hxefu2", &q.buf_Hxefu2_c); registry.add("sca2_Hxefd2", &q.buf_Hxefd2_c);
        registry.add("sca2_Ezefu2", &q.buf_Ezefu2_c); registry.add("sca2_Ezefd2", &q.buf_Ezefd2_c);
        registry.add("vol_Ex", &monitors.volume.bufEx); registry.add("vol_Ez", &monitors.volume.bufEz);
        registry.add("vol_Ey", &monitors.volume.bufEy);
    }


    eng.bind(grid, rho, bnd, src, mats, *dft, tim);
    if (g_design_on) {   // --design: the design kernels and sources in Engine::step, and one region DFT monitor per region
        eng.p_des = &des;
        std::string err;
        if (!fdtd::design::snap_frequencies(g_design, mon.lambda_nm, mon.nfreq, des_nf, err)) {
            std::fprintf(stderr, "FATAL: --design: %s\n", err.c_str()); return EXIT_FAILURE; }
        std::printf("[DESIGN] design frequencies (requested nm -> monitor table entry, snapped nm):");
        for (size_t q = 0; q < des_nf.size(); ++q) std::printf(" %.6g -> %d, %.6g", g_design.wavelengths_nm[q], des_nf[q], mon.lambda_nm[des_nf[q]]);
        std::printf("\n");
        for (const auto& R : g_design.regions) {
            std::unique_ptr<RegionDft> m(new RegionDft());
            m->region = R; m->K = (int)des_nf.size(); m->nf = des_nf;
            const Fields& F = *dom[0].fld;
            m->Ex = F.Ex; m->Ez = F.Ez; m->Ey = F.Ey; m->sEx = F.v_Ex.shape(); m->sEz = F.v_Ez.shape(); m->sEy = F.v_Ey.shape();
            m->setup();
            monitors.regions.push_back(m.get());
            des_regions.push_back(std::move(m));
        }
    }
    // Discrete plane wave (oblique incidence), opt-in. When it is not configured nothing below runs and
    // eng.p_dpw stays null.
    if (dpw_src.configure(src.tfsf, src.sff, src.sfr, src.sfu, grid.Nx, grid.Nz, grid.Ny, grid.nmax, geom_pml_cells(),
                          grid.dx, grid.dz, grid.dy, grid.dt, c, src.wcenter,
                          mats.DA, mats.DB, mats.materials[MAT_VACUUM].ca, mats.materials[MAT_VACUUM].cb)) {
        dpw_src.stream = eng.stream;
        eng.p_dpw = &dpw_src;
        // Compatible with the chunked backend (the incident DFT is the 1D lattice's own running sum, with the same
        // phase[] after k_phase_step in both backends), with CUDA Graph and with rerun.
        dpw_src.build_pulse(grid.nmax, grid.dt, src.tau, src.wcenter, src.step_dev);
        dpw_src.setup_dft(mon.phase, mon.nfreq);
        if (!std::getenv("FDTD_DPW_BUG_NOREG")) {   // FDTD_DPW_BUG_NOREG: reverse-test hook; never set in production
            static const char* nl[6] = {"dpw_Ex", "dpw_Ez", "dpw_Ey", "dpw_Hx", "dpw_Hz", "dpw_Hy"};
            static const char* na[6] = {"dpw_accEx", "dpw_accEz", "dpw_accEy", "dpw_accHx", "dpw_accHz", "dpw_accHy"};
            for (int c_ = 0; c_ < 6; ++c_) registry.add(nl[c_], &dpw_src.buf[c_]);
            for (int c_ = 0; c_ < 6; ++c_) registry.add(na[c_], &dpw_src.acc_buf[c_]);
        } else std::printf("[DPW] *** TOOTH: 1D lattice not in the registry ***\n");
        g_dpw = &dpw_src;
        {   // NTFF cut frame follows the incidence (FDTD_FF_BUG_FRAME=1: reverse-test hook keeping the fixed frame)
            // u, pol and g_ff_u / g_ff_e are stored in slot order (x, z, y): index 0 = x, 1 = z, 2 = y.
            const double* u_ = dpw_src.u; const double* p_ = dpw_src.pol;
            for (int q = 0; q < 3; ++q) g_ff_u[q] = u_[q];
            fdtd::sframe::transverse_unit(p_, u_, g_ff_e);   // e = pol minus its part along u, normalised
            const char* bf = std::getenv("FDTD_FF_BUG_FRAME");
            g_ff_frame = !(bf && std::atoi(bf) != 0);
            double up[3], ep[3]; fdtd::sframe::to_physical(g_ff_u, up); fdtd::sframe::to_physical(g_ff_e, ep);   // printed as (x, y, z)
            std::printf("[DPW] O3: NTFF cuts in the incidence frame: forward u=(%.6f,%.6f,%.6f), E-plane contains e=(%.6f,%.6f,%.6f)%s\n",
                        up[0], up[1], up[2], ep[0], ep[1], ep[2],
                        g_ff_frame ? "" : "   *** TOOTH: old fixed frame kept ***");
        }
        std::printf("[DPW] O2: EXT/ABS/SCA in the spectra file are computed with the DPW incident field (see [DPW-O2] table).\n"
                    "      NTFF cuts are taken in the incidence frame (stage O3).\n");
        std::fflush(stdout);
    }





    // Rerun pass: restore the snapshot and continue from step K+1.
    int n_start = 1;
    if (rerun && dom.size() > 1)   // MG1b: the registry names slab 0's buffers only
        throw std::runtime_error("FDTD_RERUN_AT (snapshot / restore through the buffer registry) is not implemented for FDTD_OPEN_DOMAINS > 1");
    if (rerun && rerun->have) {
        registry.restore(rerun->snap);
        n_start = rerun->snap.step + 1;
        std::printf("[C3] restored the state of step %d (%zu buffers, %.1f MB), resuming from step %d\n",
                    rerun->snap.step, rerun->snap.names.size(),
                    rerun->snap.total_bytes() / 1048576.0, n_start);
        std::fflush(stdout);
    }

    if (dft == &chunked) {   // the host chunk position must equal the device slot (n-1) % T
        // FDTD_C32_BUG_POS0: reverse-test hook.
        chunked.pos = std::getenv("FDTD_C32_BUG_POS0") ? 0 : (n_start - 1) % chunked.T;
        if (chunked.pos) std::printf("[C32] resuming inside a chunk: pos=%d of T=%d\n", chunked.pos, chunked.T);
    }
    // ---- Set the device step counter to n_start - 1 before every pass ----
    // The rerun pass continues from K+1 (n_start = snap.step + 1). Without this the device would count from 0
    // and read the wrong pulse entries, and the golden cases, which do not use rerun, would not catch it.
    #ifndef FDTD_U60_BUG_NORESET
        { const int n0__ = n_start - 1;
          CUDA_CHECK(cudaMemcpy(src.step_dev, &n0__, sizeof(int), cudaMemcpyHostToDevice));
          for (int q = 1; q < mg.ndev; ++q) CUDA_CHECK(cudaMemcpy(mg.dev[q].step_dev, &n0__, sizeof(int), cudaMemcpyHostToDevice)); }   // MG3: every device's counter
    #else
        // FDTD_U60_BUG_NORESET: test hook for a reverse test; the rerun gate must then fail.
    #endif
        // ---- CUDA Graph (FDTD_GRAPH=1; off by default: new paths go into the acceptance suite, not the default) ----
        cudaGraph_t     graph__      = nullptr;
        cudaGraphExec_t graph_exec__ = nullptr;
        {
            const char* s_g__ = std::getenv("FDTD_GRAPH");
            if (s_g__ && std::atoi(s_g__) != 0) {
                // Preconditions. If one does not hold, refuse loudly: silently falling back to the non-graph
                // path would let users believe they measured the graph.
                //   group timing    two cudaDeviceSynchronize per step, which are illegal during capture
                //   step callbacks  the host must be asked every step
                // Rerun is allowed (restore and the step_dev reset happen before the capture, and the capture
                // records no value that depends on n), and so is the chunked backend (device slot + graph_mode).
                const bool ok__ = (!run_opts.group_timing) && (run_opts.callback_every == 0);
                if (!ok__) {
                    std::fprintf(stderr,
                        "FATAL: FDTD_GRAPH requires FDTD_TIMING=0 and no C5 callback.\n");
                    throw std::runtime_error("FDTD_GRAPH preconditions not met");
                }
                // MG3: with several devices the capture is opt-in (FDTD_OPEN_MG_GRAPH=1): every compute and copy stream
                // of every device is forked from eng.stream at the start and joined back at the end, so the whole
                // multi-device step is one graph (cross-step event waits are skipped inside: successive graph launches on
                // eng.stream serialise completely). By default the step launches are issued directly (no capture).
                if (mg.multi && !mg.graph_capture) {
                    std::printf("[mg] FDTD_GRAPH=1 with FDTD_OPEN_DEVICES=%d: step launches issued directly (FDTD_OPEN_MG_GRAPH=1 captures a multi-device graph)\n", mg.ndev);
                    std::fflush(stdout);
                } else {
                if (dft == &chunked) chunked.graph_mode = true;   // must be set before the capture
                fdtd::StepContext in0__{}; in0__.step = n_start; in0__.nmax = grid.nmax;
                cudaEvent_t ev_fork__ = nullptr;
                CUDA_CHECK(cudaStreamBeginCapture(eng.stream, cudaStreamCaptureModeGlobal));
                if (mg.multi) {
                    CUDA_CHECK(cudaEventCreateWithFlags(&ev_fork__, cudaEventDisableTiming));
                    CUDA_CHECK(cudaEventRecord(ev_fork__, eng.stream));
                    for (const MgDev& V : mg.dev) {
                        if (V.stream != eng.stream) CUDA_CHECK(cudaStreamWaitEvent(V.stream, ev_fork__, 0));
                        CUDA_CHECK(cudaStreamWaitEvent(V.cstream, ev_fork__, 0));
                    }
                    mg.capturing = true;
                }
                (void)eng.step(in0__);
                if (mg.multi) {
                    mg.capturing = false;
                    for (const MgDev& V : mg.dev) {
                        if (V.stream != eng.stream) { CUDA_CHECK(cudaEventRecord(V.ev_join, V.stream)); CUDA_CHECK(cudaStreamWaitEvent(eng.stream, V.ev_join, 0)); }
                        CUDA_CHECK(cudaEventRecord(V.ev_Hb, V.cstream)); CUDA_CHECK(cudaStreamWaitEvent(eng.stream, V.ev_Hb, 0));
                    }
                }
                CUDA_CHECK(cudaStreamEndCapture(eng.stream, &graph__));
                if (ev_fork__) CUDA_CHECK(cudaEventDestroy(ev_fork__));
                CUDA_CHECK(cudaGraphInstantiate(&graph_exec__, graph__, nullptr, nullptr, 0));
                size_t nn__ = 0;
                CUDA_CHECK(cudaGraphGetNodes(graph__, nullptr, &nn__));
                // The node count is observable: an empty or partial graph shows up here.
                std::printf("[U6-b] CUDA Graph captured: %zu nodes%s\n", nn__, mg.multi ? " (multi-device)" : "");
                std::fflush(stdout);
                }
            }
        }
        graph_used = (graph_exec__ != nullptr);
        first_step = n_start;
        // FDTD_OPEN_WALLTIME=1: wall clock of the time loop (report only; one host sync before and after)
        const bool wall_on__ = std::getenv("FDTD_OPEN_WALLTIME") != nullptr;
        if (const char* e = std::getenv("FDTD_OPEN_DUMP_AT")) { std::string q(e); std::replace(q.begin(), q.end(), ',', ' '); std::istringstream is(q); int v; while (is >> v) g_dump_at.push_back(v); }
        std::chrono::steady_clock::time_point wall_t0__;
        if (wall_on__) { CUDA_CHECK(cudaDeviceSynchronize()); wall_t0__ = std::chrono::steady_clock::now(); }
        bool shut_due__ = false;   // --auto-shutoff: a check is due and waits for the end of the DFT chunk
        const bool shut_log__ = std::getenv("FDTD_AUTO_SHUTOFF_LOG") != nullptr;   // print every check
        for (n = n_start; n <= grid.nmax; ++n) {
        fdtd::StepContext in{}; in.step = n; in.nmax = grid.nmax;
        if (graph_exec__) {
            // Replay: the kernel arguments are the same every step; step number and pulse advance on the device.
            static const bool bug_noph0__ = std::getenv("FDTD_GRAPH_BUG_NOPH0") != nullptr;   // reverse-test hook
            if (dft == &chunked && !bug_noph0__) chunked.before_step();
            CUDA_CHECK(cudaGraphLaunch(graph_exec__, eng.stream));
            if (dft == &chunked) chunked.after_step();
        } else {
            const StepResult r = eng.step(in);
            pulse = r.ctx.pulse;
        }
        // --auto-shutoff: the chunked DFT may only be read at a chunk end (its samples sit in slots step mod T), so a check
        // that falls inside a chunk waits for the next chunk end (at most T - 1 steps later).
        if (eng.p_sh && shut.check_step(n)) shut_due__ = true;
        if (eng.p_sh && shut_due__ && !(dft == &chunked && chunked.pos != 0)



        ) {
            shut_due__ = false;
            // the step's work on every slab stream is complete first (host sync); then one accumulator per device, every
            // sum of that device on the stream of its first slab, read back in device order
            auto stream_of = [&](const Dom& D) { return D.stream ? D.stream : (cudaStream_t)eng.stream; };
            for (const Dom& D : dom) { MgDevScope sc(D.scope); CUDA_CHECK(cudaStreamSynchronize(stream_of(D))); }
            double S = 0.0;
            for (auto& A : shut_acc) {
                MgDevScope sc(A.dev);
                cudaStream_t st = nullptr;
                for (const Dom& D : dom) if (D.scope == A.dev) { st = stream_of(D); break; }
                A.begin(st);
                for (const ShutBox& sb : shut_box) if (dom[sb.d].scope == A.dev) A.add<fdtd::real_t>(sb.f, sb.b, st);
                CUDA_CHECK(cudaGetLastError());
                S += A.finish(st);
            }
            const fdtd_shutoff::Rule::Status st = shut.feed(n, S);
            if (shut_log__ || (n % (10 * shut.every)) == 0 || st != fdtd_shutoff::Rule::RUNNING) fdtd_shutoff::print_check(shut, n);
            if (st == fdtd_shutoff::Rule::STOPPED) { std::printf("[SHUTOFF] %s\n", fdtd_shutoff::summary(shut, n, grid.nmax).c_str()); std::fflush(stdout); break; }
            if (st == fdtd_shutoff::Rule::INVALID) { std::printf("[SHUTOFF] %s\n", fdtd_shutoff::summary(shut, n, grid.nmax).c_str()); std::fflush(stdout); eng.p_sh = nullptr; }
        }
        if ((n % 500) == 0) { std::printf("Step %d / %d\n", n, grid.nmax); std::fflush(stdout); }

        // Observation / cancellation point; one integer compare when callback_every == 0.
        if (run_opts.callback_every > 0 && (n % run_opts.callback_every) == 0 && run_opts.on_step) {
            fdtd::StepContext ctx;
            ctx.step = n; ctx.nmax = grid.nmax; ctx.pulse = pulse;
            if (!run_opts.on_step(ctx)) {
                run_status = fdtd::RunStatus::Cancelled;
                std::printf("[C5] loop stopped at step %d / %d at the callback's request\n", n, grid.nmax);
                std::fflush(stdout);
                break;
            }
        }

        // Snapshot after step K is complete, matching 'restore and continue from K+1'.
        if (rerun && !rerun->have && n == rerun->at_step) {
            rerun->snap = registry.capture(n);
            rerun->have = true;
            std::printf("[C3] checkpoint saved at step %d (%zu / %zu buffers, %.1f MB)\n",
                        n, rerun->snap.names.size(), registry.count(),
                        rerun->snap.total_bytes() / 1048576.0);
            std::fflush(stdout);
        }

        if (dump_step(n)) {   // FDTD_OPEN_DUMP_AT: the owned planes of every slab, components Ex Ey Ez Hx Hy Hz, float32, plane after plane
            CUDA_CHECK(cudaDeviceSynchronize());
            char fn[64]; std::snprintf(fn, sizeof(fn), "dump_%d.bin", n);
            FILE* fp = std::fopen(fn, "wb");
            for (int c = 0; c < 6 && fp; ++c) for (const Dom& D : dom) {
                const Fields& F = *D.fld;
                const fdtd::View3<fdtd::real_t> v = c == 0 ? F.v_Ex : c == 1 ? F.v_Ey : c == 2 ? F.v_Ez : c == 3 ? F.v_Hx : c == 4 ? F.v_Hy : F.v_Hz;
                const size_t pl = v.index(1, 0, 0);
                std::vector<fdtd::real_t> h(pl * (size_t)D.Nx);
                CUDA_CHECK(cudaMemcpy(h.data(), v.p + pl, h.size() * sizeof(fdtd::real_t), cudaMemcpyDeviceToHost));
                std::fwrite(h.data(), sizeof(fdtd::real_t), h.size(), fp);
            }
            if (fp) std::fclose(fp);
            std::printf("[dump] fields after step %d -> %s\n", n, fn);
        }
        prb.sample(n, dom, mats.cq_np, mg);
        if (eng.p_dpw) {   // DPW leakage probe (FDTD_LEAKPROBE=every)
            eng.p_dpw->probe(n, FDTD_ARG(fld.v_Ex), FDTD_ARG(fld.v_Ez), FDTD_ARG(fld.v_Ey));
            if (n == grid.nmax / 4 || n == grid.nmax / 2) eng.p_dpw->report(n == grid.nmax / 4 ? "at nmax/4" : "at nmax/2");
        }
    }



    if (wall_on__) {
        CUDA_CHECK(cudaDeviceSynchronize());
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall_t0__).count();
        const int ns = std::max(1, std::min(n, grid.nmax) - n_start + 1);
        const double cells = (double)grid.Nx * (double)grid.Ny * (double)grid.Nz;
        std::printf("[WALLTIME] loop %.4f s (%d steps, %.2f us/step, %.3f GCUPS on %.0f cells)\n", sec, ns, 1e6 * sec / ns, cells * ns / sec * 1e-9, cells);
    }
    if (eng.p_dpw) eng.p_dpw->report("final");
    last_step = std::min(n, grid.nmax);   // n = nmax + 1 after a full loop, the last completed step after a C5 stop
    if (shut.frac > 0.0 || std::getenv("FDTD_AUTO_SHUTOFF")) {   // --auto-shutoff outcome: one line, and build_info.txt
        g_shutoff_report = fdtd_shutoff::summary(shut, last_step, grid.nmax);
        std::printf("[SHUTOFF] %s\n", g_shutoff_report.c_str()); std::fflush(stdout);
    }
    eng.p_sh = nullptr;
    for (auto& A : shut_acc) { MgDevScope sc(A.dev); A.release(); }
    // The graph handles are owned by this function (no RAII wrapper; they live only here).
    if (graph_exec__) CUDA_CHECK(cudaGraphExecDestroy(graph_exec__));
    if (graph__)      CUDA_CHECK(cudaGraphDestroy(graph__));
    return 0;
}

int Simulation::finish() {

    // Calling contract: the accumulators are final only after finalize() returns (a no-op for the running
    // DFT).
    dft->finalize();
    // MG3: every device idle, then the slabs' accumulator ranges from the other devices into device 0's arrays (the
    // main box only when the running backend owns it, the outer box only without its chunked child; the volume
    // monitor always). Each element was written by exactly one slab, so this is a copy. No-op with one device.
    if (mg.multi) {
        mg.sync_devices();
        monitors.mg_merge(dft != &chunked, !(dft == &chunked && chunked.outer));
        mg.sync_devices();
    }
    if (run_status == fdtd::RunStatus::Cancelled) {
        // Being stopped is not an error, but the result is incomplete and must say so, so that a partial
        // spectrum is not taken for a complete one.
        std::printf("[C5] status = Cancelled (results incomplete)\n");
    }
    if (g_design_on) {   // --design: the region DFT files (docs/inverse_design_m1.md, section 3)
        CUDA_CHECK(cudaDeviceSynchronize());
        for (const auto& m : des_regions) {
            if (m->region.dft_out.empty()) continue;
            const size_t n = m->cells() * (size_t)m->K;
            std::vector<std::complex<double> > hx(n), hz(n), hy(n);
            CUDA_CHECK(cudaMemcpy(hx.data(), m->bufEx.data(), n * sizeof(fdtd::cacc_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hz.data(), m->bufEz.data(), n * sizeof(fdtd::cacc_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hy.data(), m->bufEy.data(), n * sizeof(fdtd::cacc_t), cudaMemcpyDeviceToHost));
            fdtd::design::RegionHeader h;
            h.ni = m->region.ni(); h.nk = m->region.nk(); h.nj = m->region.nj(); h.K = m->K; h.nsteps_run = last_step;
            h.i0 = m->region.i0; h.k0 = m->region.k0; h.j0 = m->region.j0;
            h.dx = grid.dx; h.dy = grid.dy; h.dz = grid.dz; h.dt = grid.dt; h.ic = ic; h.kc = kc; h.jc = jc;
            std::vector<double> lam, om;
            for (int32_t q : m->nf) { lam.push_back(mon.lambda_nm[q]); om.push_back(mon.omega[q]); }
            std::string err;
            const std::string path = g_design.resolve(m->region.dft_out);
            if (!fdtd::design::write_region_file(path, h, lam, om, m->nf, hx.data(), hz.data(), hy.data(), err)) {
                std::fprintf(stderr, "FATAL: --design: %s\n", err.c_str()); return EXIT_FAILURE; }
            std::printf("[DESIGN] wrote %s: region \"%s\" %d x %d x %d samples x %d frequencies x 3 components, steps 1..%d\n",
                        path.c_str(), m->region.name.c_str(), h.ni, h.nk, h.nj, h.K, last_step);
        }
        // G2 (docs/inverse_design_m1.md): a region equal to the FDTD_VOLMON=face layer with every monitor frequency selected
        // must hold the volume monitor's Ex accumulator bit for bit (which check C4/A ties to the flux-box Exeff_c).
        const VolumeDftMonitor& V = monitors.volume;
        if (V.enabled && !V.drude_only) for (const auto& m : des_regions) {
            const fdtd::design::Region& R = m->region;
            if (R.i0 != V.region.i0 || R.i1 != V.region.i1 || R.k0 != V.region.k0 || R.k1 != V.region.k1 || R.j0 != V.region.j0 || R.j1 != V.region.j1) continue;
            if (m->K != V.nfreq) { std::printf("[DESIGN/G2] region \"%s\" matches the FDTD_VOLMON=face layer but selects %d of %d frequencies: not compared\n", R.name.c_str(), m->K, V.nfreq); continue; }
            bool all = true; for (int q = 0; q < m->K; ++q) if (m->nf[(size_t)q] != q + 1) all = false;
            if (!all) { std::printf("[DESIGN/G2] region \"%s\": the frequency list is not 1..nfreq in order: not compared\n", R.name.c_str()); continue; }
            const size_t nc = m->cells();
            std::vector<std::complex<double> > a(nc * (size_t)m->K), b(nc * (size_t)(V.nfreq + 1));
            CUDA_CHECK(cudaMemcpy(a.data(), m->bufEx.data(), a.size() * sizeof(fdtd::cacc_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(b.data(), V.bufEx.data(), b.size() * sizeof(fdtd::cacc_t), cudaMemcpyDeviceToHost));
            size_t same = 0; double dmax = 0.0;
            for (size_t c = 0; c < nc; ++c) for (int q = 0; q < m->K; ++q) {
                const std::complex<double> x = a[c * (size_t)m->K + (size_t)q], y = b[c * (size_t)(V.nfreq + 1) + (size_t)q + 1u];
                if (std::memcmp(&x, &y, sizeof x) == 0) ++same; else dmax = std::max(dmax, std::abs(x - y));
            }
            std::printf("[DESIGN/G2] region \"%s\" Ex vs the FDTD_VOLMON=face accumulator: %zu/%zu bitwise identical, max |diff| %.3e %s\n",
                        R.name.c_str(), same, nc * (size_t)m->K, dmax, same == nc * (size_t)m->K ? "[OK]" : "[FAIL]");
        }
    }

    end_clock = std::clock();
    runtime_sec = (double)(end_clock - start_clock) / (double)CLOCKS_PER_SEC;
    const int steps_timed = std::max(1, last_step - first_step + 1);   // the loop may have stopped early (--auto-shutoff, C5)
    std::printf("Group timing summary (GPU event totals over %d steps):\n", steps_timed);
    // With timing off, us/step is not printed: a printed 0 would look like a measurement.
    if (!tim.timing_mode) {
        std::printf("  [FDTD_TIMING=0] per-group timing disabled (no syncs inside the time loop); us/step not reported\n");
    } else {
    std::printf("  incident_H        : %12.3f ms  (%8.4f us/step)\n", tim.t_inc_h_ms, 1000.0 * tim.t_inc_h_ms / (double)steps_timed);
    std::printf("  H_full+TFSF       : %12.3f ms  (%8.4f us/step)\n", tim.t_h_ms, 1000.0 * tim.t_h_ms / (double)steps_timed);
    std::printf("  incident_E        : %12.3f ms  (%8.4f us/step)\n", tim.t_inc_e_ms, 1000.0 * tim.t_inc_e_ms / (double)steps_timed);
    std::printf("  E_full+Drude+PLRC : %12.3f ms  (%8.4f us/step)\n", tim.t_e_ms, 1000.0 * tim.t_e_ms / (double)steps_timed);
    std::printf("  phase+accum       : %12.3f ms  (%8.4f us/step)\n", tim.t_acc_ms, 1000.0 * tim.t_acc_ms / (double)steps_timed);
    }
    // Move the DFT accumulators back to the host for the flux and NTFF post-processing.
    mon.host_phase = mon.buf_phase.demote_to_host(); mon.phase = mon.host_phase.get();
    mon.host_wstep = mon.buf_wstep.demote_to_host(); mon.wstep = mon.host_wstep.get();
    mon.host_snc = mon.buf_snc.demote_to_host(); mon.snc = mon.host_snc.get();
    if (!write_incident_diagnostics(grid, src, mon, first_step, last_step)) {
        std::fprintf(stderr, "[INCIDENT] failed to retain source diagnostics\n");
        return EXIT_FAILURE;
    }
    mon.host_Hyinceff_c = mon.buf_Hyinceff_c.demote_to_host(); mon.Hyinceff_c = mon.host_Hyinceff_c.get();
    mon.host_Hyincefb_c = mon.buf_Hyincefb_c.demote_to_host(); mon.Hyincefb_c = mon.host_Hyincefb_c.get();
    mon.host_Exinceff_c = mon.buf_Exinceff_c.demote_to_host(); mon.Exinceff_c = mon.host_Exinceff_c.get();
    mon.host_Exincefb_c = mon.buf_Exincefb_c.demote_to_host(); mon.Exincefb_c = mon.host_Exincefb_c.get();
    mon.host_Hyincefr_c = mon.buf_Hyincefr_c.demote_to_host(); mon.Hyincefr_c = mon.host_Hyincefr_c.get();
    mon.host_Hyincefl_c = mon.buf_Hyincefl_c.demote_to_host(); mon.Hyincefl_c = mon.host_Hyincefl_c.get();
    mon.host_Exincefu_c = mon.buf_Exincefu_c.demote_to_host(); mon.Exincefu_c = mon.host_Exincefu_c.get();
    mon.host_Exincefd_c = mon.buf_Exincefd_c.demote_to_host(); mon.Exincefd_c = mon.host_Exincefd_c.get();
    mon.host_Hyeff_c = mon.buf_Hyeff_c.demote_to_host(); mon.Hyeff_c = mon.host_Hyeff_c.get();
    mon.host_Hyefb_c = mon.buf_Hyefb_c.demote_to_host(); mon.Hyefb_c = mon.host_Hyefb_c.get();
    mon.host_Exeff_c = mon.buf_Exeff_c.demote_to_host(); mon.Exeff_c = mon.host_Exeff_c.get();
    mon.host_Exefb_c = mon.buf_Exefb_c.demote_to_host(); mon.Exefb_c = mon.host_Exefb_c.get();
    mon.host_Hxeff_c = mon.buf_Hxeff_c.demote_to_host(); mon.Hxeff_c = mon.host_Hxeff_c.get();
    mon.host_Hxefb_c = mon.buf_Hxefb_c.demote_to_host(); mon.Hxefb_c = mon.host_Hxefb_c.get();
    mon.host_Eyeff_c = mon.buf_Eyeff_c.demote_to_host(); mon.Eyeff_c = mon.host_Eyeff_c.get();
    mon.host_Eyefb_c = mon.buf_Eyefb_c.demote_to_host(); mon.Eyefb_c = mon.host_Eyefb_c.get();
    mon.host_Hyefr_c = mon.buf_Hyefr_c.demote_to_host(); mon.Hyefr_c = mon.host_Hyefr_c.get();
    mon.host_Hyefl_c = mon.buf_Hyefl_c.demote_to_host(); mon.Hyefl_c = mon.host_Hyefl_c.get();
    mon.host_Ezefr_c = mon.buf_Ezefr_c.demote_to_host(); mon.Ezefr_c = mon.host_Ezefr_c.get();
    mon.host_Ezefl_c = mon.buf_Ezefl_c.demote_to_host(); mon.Ezefl_c = mon.host_Ezefl_c.get();
    mon.host_Hzefr_c = mon.buf_Hzefr_c.demote_to_host(); mon.Hzefr_c = mon.host_Hzefr_c.get();
    mon.host_Hzefl_c = mon.buf_Hzefl_c.demote_to_host(); mon.Hzefl_c = mon.host_Hzefl_c.get();
    mon.host_Eyefr_c = mon.buf_Eyefr_c.demote_to_host(); mon.Eyefr_c = mon.host_Eyefr_c.get();
    mon.host_Eyefl_c = mon.buf_Eyefl_c.demote_to_host(); mon.Eyefl_c = mon.host_Eyefl_c.get();
    mon.host_Hzefu_c = mon.buf_Hzefu_c.demote_to_host(); mon.Hzefu_c = mon.host_Hzefu_c.get();
    mon.host_Hzefd_c = mon.buf_Hzefd_c.demote_to_host(); mon.Hzefd_c = mon.host_Hzefd_c.get();
    mon.host_Exefu_c = mon.buf_Exefu_c.demote_to_host(); mon.Exefu_c = mon.host_Exefu_c.get();
    mon.host_Exefd_c = mon.buf_Exefd_c.demote_to_host(); mon.Exefd_c = mon.host_Exefd_c.get();
    mon.host_Hxefu_c = mon.buf_Hxefu_c.demote_to_host(); mon.Hxefu_c = mon.host_Hxefu_c.get();
    mon.host_Hxefd_c = mon.buf_Hxefd_c.demote_to_host(); mon.Hxefd_c = mon.host_Hxefd_c.get();
    mon.host_Ezefu_c = mon.buf_Ezefu_c.demote_to_host(); mon.Ezefu_c = mon.host_Ezefu_c.get();
    mon.host_Ezefd_c = mon.buf_Ezefd_c.demote_to_host(); mon.Ezefd_c = mon.host_Ezefd_c.get();

    finalize_flux_and_c4(grid, mats, src, mon, monitors,
                         epso, muo, pi, c, radius, runtime_sec);

    if (prb.probe_fp) { std::fclose(prb.probe_fp); prb.probe_fp = nullptr; }
    { const int rc = write_result(mon, scene_name, spectra_filename);
      if (rc != 0) return rc; }
    write_build_info();
    return 0;
}

// build_info.txt: the compile-time choices, the run-time paths actually taken and the device, written into the working
// directory next to the spectra file (the open-space counterpart of the PBC scene's build_info.txt). Host only: it
// prints nothing and changes no other output. A rerun test writes it once per pass; the second pass overwrites it.
void Simulation::write_build_info() const {
    std::FILE* f = std::fopen("build_info.txt", "w");
    if (!f) return;   // metadata only: a read-only directory must not fail the run
    int dev = 0, drv = 0; cudaDeviceProp pr{};
    const bool have_dev = (cudaGetDevice(&dev) == cudaSuccess) && (cudaGetDeviceProperties(&pr, dev) == cudaSuccess);
    if (cudaDriverGetVersion(&drv) != cudaSuccess) drv = 0;
    std::fprintf(f, "scene: openspace (%s)\n", scene_name ? scene_name : "?");
    if (g_struct_on)
        std::fprintf(f, "structure: %s fnv1a64 %016llx (%zu objects, reach %.17g nm)\n", g_struct.path.c_str(),
                     (unsigned long long)g_struct.hash, g_struct.objects.size(), g_struct.reach_nm());
    std::fprintf(f, "real_t: %s\n", sizeof(fdtd::real_t) == 4 ? "fp32" : "fp64");
    std::fprintf(f, "acc_t: %s (DFT accumulators, complex %s)\n", sizeof(fdtd::acc_t) == 4 ? "fp32" : "fp64",
                 sizeof(fdtd::acc_t) == 4 ? "float" : "double");
#ifdef FDTD_BUILD_FASTMATH   // set by tools/build_v1.sh next to --use_fast_math (nvcc does not define a macro for it)
    std::fprintf(f, "fast_math: 1\n");
#else
    std::fprintf(f, "fast_math: not recorded (built without tools/build_v1.sh fp32 flags)\n");
#endif
    if (dft == &chunked)
        std::fprintf(f, "dft_backend: chunked (%s, fp%d GEMM) T=%d%s\n", sizeof(c32_t) == 4 ? "SGEMM" : "DGEMM",
                     (int)(8 * sizeof(c32_t)), chunked.T, chunked.outer ? " (outer QSCA2 box: chunked child, same T)" : "");
    else
        std::fprintf(f, "dft_backend: %s T=0\n", dft ? dft->name() : "none");
    std::fprintf(f, "cuda_graph: %s\n", graph_used ? "on" : "off");
    if (g_design_on) std::fprintf(f, "design: on  regions=%zu  design_samples=%d  sources=%d  plane_wave=%d  frequencies=%zu\n",
                                  g_design.regions.size(), des.nEx, des.nsrc, g_design.plane_wave ? 1 : 0, des_nf.size());
    else std::fprintf(f, "design: off\n");
    std::fprintf(f, "halfstep_phase: %.17g (FDTD_HALFSTEP_PHASE=%s)\n", halfstep_phase_scale(),
                 std::getenv("FDTD_HALFSTEP_PHASE") ? std::getenv("FDTD_HALFSTEP_PHASE") : "unset, default 1");
    std::fprintf(f, "sym_x_pec: %d (core FDTD_SYM_X)\nsym_y_pmc: %d (core FDTD_SYM_Y)\n", g_sym_x ? 1 : 0, g_sym_y ? 1 : 0);
    if (dpw_src.enabled) {   // stored in slot order (x, z, y); written as physical (x, y, z)
        int mp[3]; double up[3], pp[3], Jp[3];
        fdtd::sframe::to_physical(dpw_src.m, mp); fdtd::sframe::to_physical(dpw_src.u, up);
        fdtd::sframe::to_physical(dpw_src.pol, pp); fdtd::sframe::to_physical(dpw_src.J, Jp);
        std::fprintf(f, "dpw: on  m=(%d,%d,%d)  u=(%.17g,%.17g,%.17g)  pol=(%.17g,%.17g,%.17g)  J=(%.17g,%.17g,%.17g)  (x, y, z)\n",
                     mp[0], mp[1], mp[2], up[0], up[1], up[2], pp[0], pp[1], pp[2], Jp[0], Jp[1], Jp[2]);
    } else {
        std::fprintf(f, "dpw: off (normal incidence along +z, core frame)\n");
    }
    std::fprintf(f, "gridN: %d\n", grid.gridN);
    std::fprintf(f, "mg_domains: %d\n", (int)dom.size());
    std::fprintf(f, "mg_devices: %d%s\n", mg.ndev, mg.multi ? (mg.overlap ? " overlap" : " no-overlap") : "");
    std::fprintf(f, "dx: %.17g m\ndt: %.17g s\n", grid.dx, grid.dt);
    if (grid.graded)   // graded grid only (a uniform run writes exactly the lines above)
        std::fprintf(f, "graded: fine %.17g m  coarse %.17g m  ratio %.17g  pad %d  fine cells %d  ramp %d  coarse %d per end (x, y, z alike)\n",
                     grid.gx.fine, grid.gx.coarse, grid.gx.ratio, grid.gx.pad, 2 * grid.gx.q, grid.gx.m, grid.gx.C);
    std::fprintf(f, "nmax: %d\n", grid.nmax);
    std::fprintf(f, "steps_run: %d (steps %d..%d of this pass)%s\n", last_step >= first_step ? last_step - first_step + 1 : 0,
                 first_step, last_step, run_status == fdtd::RunStatus::Cancelled ? " cancelled" : "");
    std::fprintf(f, "simulated_time: %.17g s (last_step * dt)\n", (double)last_step * grid.dt);
    if (!g_shutoff_report.empty()) std::fprintf(f, "auto_shutoff: %s\n", g_shutoff_report.c_str());
    std::fprintf(f, "nfreq: %d\n", mon.nfreq);
    std::fprintf(f, "nvcc: %d.%d\n", __CUDACC_VER_MAJOR__, __CUDACC_VER_MINOR__);
    std::fprintf(f, "driver: %d\n", drv);
    if (have_dev) std::fprintf(f, "gpu: %s sm_%d%d SMs %d\n", pr.name, pr.major, pr.minor, pr.multiProcessorCount);
    else          std::fprintf(f, "gpu: unknown\n");
    std::fclose(f);
}

static int fdtd_main(int argc, char** argv, RerunTest* rerun = nullptr) {
    Simulation sim;
    { const int rc = sim.setup(argc, argv); if (rc != 0) return rc; }
    { const int rc = sim.run(rerun);        if (rc != 0) return rc; }
    return sim.finish();
}

// ===========================================================================
// Geometry audit (FDTD_GEOM_AUDIT=<path>, item B1; format in geom_audit.hpp, checker tools/geom_audit.py).
//
// Runs the host-side placement code of setup() (parse_argv, Grid::from, scatterer_centre, Source::place_box,
// tf_plane_deltas, place_flux_box, Boundary::place_faces, ScatteredFluxBox::configure, dpw::Source::place /
// build_shell / collect_lists, volmon_region, fill_material_maps, Source::line_pml), writes every index extent to
// <path> and returns before the first CUDA call, so it runs without a GPU. scene_main calls it before anything
// else; with FDTD_GEOM_AUDIT unset it is never called.
//
// Duplicated here (a kernel's index expression cannot be called from the host). Each block names its source:
//   - which indices a kernel reads or writes: update ranges (k_update_*), CPML ranges and the hi-side profile
//     index kk (k_update_*), TF/SF faces (k_correct_*_tfsf_faces), flux-box faces and the H averaging pairs
//     (k_accum_xy_* / yz_* / xz_*, identical in k_gather_all348), incident-line DFT samples
//     (k_accum_incident_*), the 1D-line recurrence (k_incident_*: node positions of Ex?inc / Hy?inc and the
//     hard source Hyinc[4]), the leak probe components (k_dpw_leak);
//   - the argument of the CPML grading power (Boundary::build);
//   - the four physical constants pi, c, eps0, mu0 (members of Simulation) and eps_bg = 1 (Simulation::setup);
//   - the material-map sizes (MaterialGrid::allocate).
// FDTD_GEOM_AUDIT_BUG=1 (reverse test of the checker): the dumped sff is one larger; nothing else changes.
// ===========================================================================
static int geom_audit_openspace(int argc, char** argv, const char* path) {
    namespace GA = fdtd::geom_audit;
    using GA::R; using GA::P; using GA::AVG;
    // Duplicated constants (Simulation members / setup()).
    const fdtd::coeff_t pi = 3.14159265358979;
    const fdtd::coeff_t c = 2.99792458e8;
    const fdtd::coeff_t epso = 8.8541878128e-12;
    const fdtd::coeff_t muo = 4.0 * pi * 1.0e-7;
    const double eps_bg = 1.0;

    fdtd::Config cfg;
    {
        std::string cfg_err; bool want_usage = false;
        const bool ok = fdtd::parse_argv(argc, argv, cfg, cfg_err, want_usage);
        if (!cfg_err.empty()) std::fputs(cfg_err.c_str(), stderr);
        if (!ok) return EXIT_FAILURE;
    }
    if (!structure_check_reach(cfg.radius_nm)) return EXIT_FAILURE;
    Grid grid;
    if (grid.from(cfg, cfg.dy_nm, c) != 0) return EXIT_FAILURE;
    if (graded_finish(grid) != 0) return EXIT_FAILURE;   // graded grid: the same guards (refusals) as a run
    double ic = 0, kc = 0, jc = 0;
    scatterer_centre(grid, ic, kc, jc);
    Source src;
    src.place_box(grid);
    int tfx = 0, tfy = 0; bool tooth_tf = false;
    tf_plane_deltas(src, tfx, tfy, tooth_tf);
    Monitor mon;
    place_flux_box(grid, mon, src);
    Boundary bnd;
    bnd.place_faces();
    ScatteredFluxBox q;
    q.configure(grid.Nx, grid.Nz, grid.Ny, cfg.nfreq);
    dpw::Source dp;
    dp.place(src.tfsf, src.sff, src.sfr, src.sfu, grid.Nx, grid.Nz, grid.Ny, geom_pml_cells());
    dp.build_shell();
    std::vector<int4> dH[3], dE[3];
    dp.collect_lists(dH, dE);
    const double radius = cfg.radius_nm * 1.0e-9, core_radius = cfg.core_radius_nm * 1.0e-9;
    fdtd::Region vm_face, vm_vol;
    volmon_region("face", grid, mon, ic, kc, jc, radius, vm_face);
    volmon_region("vol", grid, mon, ic, kc, jc, radius, vm_vol);
    const fdtd::Line1DPml pml1d = src.line_pml(grid, eps_bg, epso, muo,
        (src.inner && !std::getenv("FDTD_NU_BUG_LINE")) ? grid.hmin : grid.dz);   // the solver's line spacing (build_lines)

    const int Nx = grid.Nx, Nz = grid.Nz, Ny = grid.Ny;
    const bool bug = std::getenv("FDTD_GEOM_AUDIT_BUG") != nullptr;
    const int tfsf = src.tfsf, sfr = src.sfr, sfu = src.sfu, sff = src.sff + (bug ? 1 : 0);
    const bool lo_x = (tfx == 0), lo_y = (tfy == 0);   // LO_X / LO_Y of the TF/SF face kernels (Engine::step)

    GA::Writer w;
    w.kv("scene", std::string("openspace"));
    w.kv("audit_bug", (long long)(bug ? 1 : 0));
    w.kv("gridN", (long long)grid.gridN);
    w.kv3("N", Nx, Ny, Nz);
    w.kv("dx_nm", grid.dx * 1e9);
    w.kv3("centre", ic, jc, kc);
    w.kv3("sym", g_sym_x, g_sym_y, 0);
    w.kv3("period", 0, 0, 0);
    w.raw("yee", "{\"Ex\":[0.5,0,0],\"Ey\":[0,0.5,0],\"Ez\":[0,0,0.5],\"Hx\":[0,0.5,0.5],\"Hy\":[0.5,0,0.5],"
                 "\"Hz\":[0.5,0.5,0],\"E_node\":[0,0,0],\"Et\":[0,0,0],\"Ht\":[0.5,0.5,0.5],"
                 "\"Exinc\":[null,null,0],\"Hyinc\":[null,null,0.5]}");
    w.kv("pml_cells", (long long)geom_pml_cells());
    w.raw("cpml", "{\"x\":[" + std::to_string(bnd.nxPML_1) + "," + std::to_string(bnd.nxPML_2) + "],\"y\":[" +
                  std::to_string(bnd.nyPML_1) + "," + std::to_string(bnd.nyPML_2) + "],\"z\":[" +
                  std::to_string(bnd.nzPML_1) + "," + std::to_string(bnd.nzPML_2) + "]}");
    w.raw("tfsf", "{\"tfsf\":" + std::to_string(tfsf) + ",\"sfr\":" + std::to_string(sfr) + ",\"sfu\":" +
                  std::to_string(sfu) + ",\"sff\":" + std::to_string(sff) + ",\"tfx\":" + std::to_string(tfx) +
                  ",\"tfy\":" + std::to_string(tfy) + "}");
    w.raw("flux", "{\"ntff\":" + std::to_string(mon.ntff) + ",\"tff\":" + std::to_string(mon.tff) +
                  ",\"nxf\":" + std::to_string(mon.nxf) + ",\"nxf1\":" + std::to_string(mon.nxf1) +
                  ",\"nzf\":" + std::to_string(mon.nzf) + ",\"nzf1\":" + std::to_string(mon.nzf1) +
                  ",\"nyf\":" + std::to_string(mon.nyf) + ",\"nyf1\":" + std::to_string(mon.nyf1) +
                  ",\"nz_line\":" + std::to_string(src.nz_line) + ",\"nz_line_ex\":" + std::to_string(src.nz_line_ex) + "}");
    w.raw("qsca2", q.on ? "{\"n2\":" + std::to_string(q.n2) + ",\"t2\":" + std::to_string(q.t2) + "}" : std::string("null"));
    w.raw("dpw", "{\"enabled\":" + std::string(std::getenv("FDTD_INCIDENT_DIR") ? "1" : "0") +
                 ",\"box2\":[" + std::to_string(dp.box.x0) + "," + std::to_string(dp.box.x1) + "," +
                 std::to_string(dp.box.y0) + "," + std::to_string(dp.box.y1) + "," + std::to_string(dp.box.z0) + "," +
                 std::to_string(dp.box.z1) + "],\"leak_lo\":" + std::to_string(dp.leak_lo) + ",\"leak_hx\":" +
                 std::to_string(dp.leak_hx) + ",\"leak_hy\":" + std::to_string(dp.leak_hy) + ",\"leak_hz\":" +
                 std::to_string(dp.leak_hz) + "}");
    w.raw("line1d", "{\"pm\":" + std::to_string(src.pm) + ",\"m1d\":" + std::to_string(src.m1d) + ",\"source_Hyinc\":4}");
    if (grid.graded) {
        // Graded grid (step NU3): the layout parameters and, per axis, the positions (nm, relative to the scatterer
        // centre) of the integer (E) and half (H) nodes 0..N+1. tools/geom_audit.py then takes every sample position
        // from these tables (index -> position; the Yee offset 0 / 0.5 selects E / H) instead of index + offset, and
        // tools/graded_open.py rebuilds the tables independently and checks them and the material maps.
        const fdtd::OpenGrading& g = grid.gx;
        w.raw("graded", "{\"fine_nm\":" + GA::Writer::num(g.fine * 1e9) + ",\"coarse_nm\":" + GA::Writer::num(g.coarse * 1e9) +
                        ",\"ratio\":" + GA::Writer::num(g.ratio) + ",\"pad\":" + std::to_string(g.pad) + ",\"q\":" + std::to_string(g.q) +
                        ",\"m\":" + std::to_string(g.m) + ",\"C\":" + std::to_string(g.C) + ",\"c\":" + std::to_string(g.c) +
                        ",\"radius_nm\":" + GA::Writer::num(cfg.radius_nm) + ",\"dt\":" + GA::Writer::num(grid.dt) +
                        ",\"nmax\":" + std::to_string(grid.nmax) + ",\"fine_m\":" + GA::Writer::num(g.fine) +
                        ",\"coarse_m\":" + GA::Writer::num(g.coarse) + ",\"radius_m\":" + GA::Writer::num(cfg.radius_nm * 1.0e-9) +
                        ",\"core_radius_m\":" + GA::Writer::num(cfg.core_radius_nm * 1.0e-9) + ",\"scene\":" +
                        std::to_string(cfg.scene_code()) + "}");
        auto tab = [&](const std::vector<double>& v) {
            std::string t = "[";
            for (size_t n = 0; n < v.size(); ++n) t += (n ? "," : "") + GA::Writer::num(v[n] * 1e9);
            return t + "]";
        };
        w.raw("axes", "{\"x\":{\"E\":" + tab(grid.pEx) + ",\"H\":" + tab(grid.pHx) + "},\"y\":{\"E\":" + tab(grid.pEy) + ",\"H\":" +
                      tab(grid.pHy) + "},\"z\":{\"E\":" + tab(grid.pEz) + ",\"H\":" + tab(grid.pHz) + "}}");
    }

    // ---- domain: PEC walls at E nodes 1 and N+1 (a tangential E component on each wall) ----
    w.sample("pec.x.lo", "pec.x", "lo", "x", "Ey", P(1), R(1, Ny), R(1, Nz + 1));
    w.sample("pec.x.hi", "pec.x", "hi", "x", "Ey", P(Nx + 1), R(1, Ny), R(1, Nz + 1));
    w.sample("pec.y.lo", "pec.y", "lo", "y", "Ex", R(1, Nx), P(1), R(1, Nz + 1));
    w.sample("pec.y.hi", "pec.y", "hi", "y", "Ex", R(1, Nx), P(Ny + 1), R(1, Nz + 1));
    w.sample("pec.z.lo", "pec.z", "lo", "z", "Ex", R(1, Nx), R(1, Ny + 1), P(1));
    w.sample("pec.z.hi", "pec.z", "hi", "z", "Ex", R(1, Nx), R(1, Ny + 1), P(Nz + 1));
    // ---- cells each update kernel writes (k_update_H*_full, k_update_E*_nondispersive; PEC cells excluded) ----
    const int jE = g_ypmc ? 1 : 2;   // <XPMC> template of the Ex / Ez / Hy kernels
    w.sample("update.Hx", "update.Hx", "self", "", "Hx", R(2, Nx), R(1, Ny), R(1, Nz));
    w.sample("update.Hy", "update.Hy", "self", "", "Hy", R(1, Nx), R(jE, Ny), R(1, Nz));
    w.sample("update.Hz", "update.Hz", "self", "", "Hz", R(1, Nx), R(1, Ny), R(2, Nz));
    w.sample("update.Ex", "update.Ex", "self", "", "Ex", R(1, Nx), R(jE, Ny), R(2, Nz));
    w.sample("update.Ey", "update.Ey", "self", "", "Ey", R(2, Nx), R(1, Ny), R(2, Nz));
    w.sample("update.Ez", "update.Ez", "self", "", "Ez", R(2, Nx), R(jE, Ny), R(1, Nz));

    // ---- CPML: index ranges of the kernels and the argument of the grading power (Boundary::build) ----
    //   E lo: n <= P1 (n = 1 is the PEC wall, not updated), base (P1-n)/(P1-1)
    //   E hi: n >= N-P2+2 (n = N+1 is the wall), kk = N-n+2, base (P2-kk)/(P2-1)
    //   H lo: n <= P1-1, base ((P1-n)-0.5)/(P1-1)      H hi: n >= N-P2+2, kk = N-n+1, base ((P2-kk)-0.5)/(P2-1)
    {
        const char* an[3] = {"x", "y", "z"};
        const int NN[3] = {Nx, Ny, Nz};
        const int P1[3] = {bnd.nxPML_1, bnd.nyPML_1, bnd.nzPML_1}, P2[3] = {bnd.nxPML_2, bnd.nyPML_2, bnd.nzPML_2};
        for (int a = 0; a < 3; ++a) {
            std::vector<int> ix; std::vector<double> v;
            const std::string g = std::string("cpml.") + an[a];
            for (int n = 2; n <= P1[a]; ++n) { ix.push_back(n); v.push_back((double)(P1[a] - n) / (double)(P1[a] - 1)); }
            w.profile(g + ".E.lo", g + ".E", "lo", an[a], "Et", ix, v); ix.clear(); v.clear();
            for (int n = NN[a] - P2[a] + 2; n <= NN[a]; ++n) { const int kk = NN[a] - n + 2;
                ix.push_back(n); v.push_back((double)(P2[a] - kk) / (double)(P2[a] - 1)); }
            w.profile(g + ".E.hi", g + ".E", "hi", an[a], "Et", ix, v); ix.clear(); v.clear();
            for (int n = 1; n <= P1[a] - 1; ++n) { ix.push_back(n); v.push_back(((double)(P1[a] - n) - 0.5) / (double)(P1[a] - 1)); }
            w.profile(g + ".H.lo", g + ".H", "lo", an[a], "Ht", ix, v); ix.clear(); v.clear();
            for (int n = NN[a] - P2[a] + 2; n <= NN[a]; ++n) { const int kk = NN[a] - n + 1;
                ix.push_back(n); v.push_back(((double)(P2[a] - kk) - 0.5) / (double)(P2[a] - 1)); }
            w.profile(g + ".H.hi", g + ".H", "hi", an[a], "Ht", ix, v);
        }
    }

    // ---- TF/SF faces (k_correct_*_tfsf_faces) and the incident-line sample each correction reads ----
    {
        const int i0 = tfsf + tfx, j0 = tfsf + tfy;
        w.sample("tfsf.Hy.z.lo", "tfsf.Hy.z", "lo", "z", "Hy", R(i0, sfr - 1), R(j0, sfu), P(tfsf - 1));
        w.sample("tfsf.Hy.z.hi", "tfsf.Hy.z", "hi", "z", "Hy", R(i0, sfr - 1), R(j0, sfu), P(sff));
        w.sample("tfsf.Hy.z.inc.lo", "tfsf.Hy.z.inc", "lo", "z", "Exinc", P(0), P(0), P(tfsf));
        w.sample("tfsf.Hy.z.inc.hi", "tfsf.Hy.z.inc", "hi", "z", "Exinc", P(0), P(0), P(sff));
        w.sample("tfsf.Ex.z.lo", "tfsf.Ex.z", "lo", "z", "Ex", R(i0, sfr - 1), R(j0, sfu), P(tfsf));
        w.sample("tfsf.Ex.z.hi", "tfsf.Ex.z", "hi", "z", "Ex", R(i0, sfr - 1), R(j0, sfu), P(sff));
        w.sample("tfsf.Ex.z.inc.lo", "tfsf.Ex.z.inc", "lo", "z", "Hyinc", P(0), P(0), P(tfsf - 1));
        w.sample("tfsf.Ex.z.inc.hi", "tfsf.Ex.z.inc", "hi", "z", "Hyinc", P(0), P(0), P(sff));
        if (lo_y) w.sample("tfsf.Hz.y.lo", "tfsf.Hz.y", "lo", "y", "Hz", R(i0, sfr - 1), P(tfsf - 1), R(tfsf, sff));
        w.sample("tfsf.Hz.y.hi", "tfsf.Hz.y", "hi", "y", "Hz", R(i0, sfr - 1), P(sfu), R(tfsf, sff));
        w.sample("tfsf.Hz.y.inc", "tfsf.Hz.y.inc", "self", "", "Exinc", P(0), P(0), R(tfsf, sff));
        if (lo_x) w.sample("tfsf.Ez.x.lo", "tfsf.Ez.x", "lo", "x", "Ez", P(tfsf), R(j0, sfu), R(tfsf, sff - 1));
        w.sample("tfsf.Ez.x.hi", "tfsf.Ez.x", "hi", "x", "Ez", P(sfr), R(j0, sfu), R(tfsf, sff - 1));
        w.sample("tfsf.Ez.x.inc", "tfsf.Ez.x.inc", "self", "", "Hyinc", P(0), P(0), R(tfsf, sff - 1));
    }

    // ---- flux boxes (k_accum_* and k_gather_all348): E on the face, H averaged over the two neighbouring cells ----
    auto flux_box = [&](const std::string& tag, int ntff, int tff, int nxf, int nxf1, int nzf, int nzf1, int nyf, int nyf1) {
        const int ox = tff * (1 - g_sym_x), oy = tff * (1 - g_sym_y);   // c_fbx / c_fby
        const int zh = Nz - ntff + 2, xh = Nx - ntff + 2, yh = Ny - ntff + 2;
        for (int s = 0; s < 2; ++s) {
            const char* sd = s ? "hi" : "lo";
            const int fz = s ? zh : ntff, fx = s ? xh : ntff, fy = s ? yh : ntff;
            const GA::Ax az = s ? AVG(zh - 1, zh) : AVG(ntff - 1, ntff);
            const GA::Ax axx = s ? AVG(xh - 1, xh) : AVG(ntff - 1, ntff);
            const GA::Ax ay = s ? AVG(yh - 1, yh) : AVG(ntff - 1, ntff);
            const std::string t = tag + ".", S = std::string(".") + sd;
            w.sample(t + "z.Ex" + S, t + "z.Ex", sd, "z", "Ex", R(1 + ox, nxf + ox), R(1 + oy, nyf1 + oy), P(fz), t + "z" + S + ".ExHy");
            w.sample(t + "z.Hy" + S, t + "z.Hy", sd, "z", "Hy", R(1 + ox, nxf + ox), R(1 + oy, nyf1 + oy), az, t + "z" + S + ".ExHy");
            w.sample(t + "z.Ey" + S, t + "z.Ey", sd, "z", "Ey", R(1 + ox, nxf1 + ox), R(1 + oy, nyf + oy), P(fz), t + "z" + S + ".EyHx");
            w.sample(t + "z.Hx" + S, t + "z.Hx", sd, "z", "Hx", R(1 + ox, nxf1 + ox), R(1 + oy, nyf + oy), az, t + "z" + S + ".EyHx");
            w.sample(t + "x.Ez" + S, t + "x.Ez", sd, "x", "Ez", P(fx), R(1 + oy, nyf1 + oy), R(1 + tff, nzf + tff), t + "x" + S + ".EzHy");
            w.sample(t + "x.Hy" + S, t + "x.Hy", sd, "x", "Hy", axx, R(1 + oy, nyf1 + oy), R(1 + tff, nzf + tff), t + "x" + S + ".EzHy");
            w.sample(t + "x.Ey" + S, t + "x.Ey", sd, "x", "Ey", P(fx), R(1 + oy, nyf + oy), R(1 + tff, nzf1 + tff), t + "x" + S + ".EyHz");
            w.sample(t + "x.Hz" + S, t + "x.Hz", sd, "x", "Hz", axx, R(1 + oy, nyf + oy), R(1 + tff, nzf1 + tff), t + "x" + S + ".EyHz");
            w.sample(t + "y.Ex" + S, t + "y.Ex", sd, "y", "Ex", R(1 + ox, nxf + ox), P(fy), R(1 + tff, nzf1 + tff), t + "y" + S + ".ExHz");
            w.sample(t + "y.Hz" + S, t + "y.Hz", sd, "y", "Hz", R(1 + ox, nxf + ox), ay, R(1 + tff, nzf1 + tff), t + "y" + S + ".ExHz");
            w.sample(t + "y.Ez" + S, t + "y.Ez", sd, "y", "Ez", R(1 + ox, nxf1 + ox), P(fy), R(1 + tff, nzf + tff), t + "y" + S + ".EzHx");
            w.sample(t + "y.Hx" + S, t + "y.Hx", sd, "y", "Hx", R(1 + ox, nxf1 + ox), ay, R(1 + tff, nzf + tff), t + "y" + S + ".EzHx");
        }
    };
    flux_box("flux", mon.ntff, mon.tff, mon.nxf, mon.nxf1, mon.nzf, mon.nzf1, mon.nyf, mon.nyf1);
    if (q.on) flux_box("qsca2", q.n2, q.t2, q.nxf, q.nxf1, q.nzf, q.nzf1, q.nyf, q.nyf1);
    // incident-line DFT samples of the flux box (k_accum_incident_scalars / _lines_hy / _lines_ex)
    {
        const int ntff = mon.ntff, zh = Nz - ntff + 2;
        w.sample("flux.inc.z.Exinc.lo", "flux.inc.z.Exinc", "lo", "z", "Exinc", P(0), P(0), P(ntff), "flux.z.lo.ExHy");
        w.sample("flux.inc.z.Exinc.hi", "flux.inc.z.Exinc", "hi", "z", "Exinc", P(0), P(0), P(zh), "flux.z.hi.ExHy");
        w.sample("flux.inc.z.Hyinc.lo", "flux.inc.z.Hyinc", "lo", "z", "Hyinc", P(0), P(0), AVG(ntff - 1, ntff), "flux.z.lo.ExHy");
        w.sample("flux.inc.z.Hyinc.hi", "flux.inc.z.Hyinc", "hi", "z", "Hyinc", P(0), P(0), AVG(zh - 1, zh), "flux.z.hi.ExHy");
        w.sample("flux.inc.x.Hyinc", "flux.inc.x.Hyinc", "self", "", "Hyinc", P(0), P(0), R(ntff, ntff + src.nz_line - 1), "flux.x.hi.EzHy");
        w.sample("flux.inc.y.Exinc", "flux.inc.y.Exinc", "self", "", "Exinc", P(0), P(0), R(ntff, ntff + src.nz_line_ex - 1), "flux.y.hi.ExHz");
    }

    // ---- volume monitor regions (volmon_region; k_accum_volume samples Ex, Ez and Ey over the same indices) ----
    // (not dumped on a graded grid: FDTD_VOLMON and the DPW are refused there, Grid::from)
    for (int m = 0; m < (grid.graded ? 0 : 2); ++m) {
        const fdtd::Region& r = m ? vm_vol : vm_face;
        const std::string g = m ? "volmon.vol" : "volmon.face";
        const char* side = m ? "self" : "onesided";   // the face mode is the +z face only, by construction
        const char* nrm = m ? "" : "z";
        w.sample(g + ".Ex", g + ".Ex", side, nrm, "Ex", R(r.i0, r.i1), R(r.j0, r.j1), R(r.k0, r.k1));
        w.sample(g + ".Ez", g + ".Ez", side, nrm, "Ez", R(r.i0, r.i1), R(r.j0, r.j1), R(r.k0, r.k1));
        w.sample(g + ".Ey", g + ".Ey", side, nrm, "Ey", R(r.i0, r.i1), R(r.j0, r.j1), R(r.k0, r.k1));
    }

    // ---- discrete plane wave (dpw::Source::place): TF box, correction region, surface lists, leak probe ----
    if (!grid.graded) {   // (refused on a graded grid)
        w.sample("dpw.box", "dpw.box", "self", "", "E_node", R(dp.box.x0 / 2, dp.box.x1 / 2), R(dp.box.y0 / 2, dp.box.y1 / 2), R(dp.box.z0 / 2, dp.box.z1 / 2));
        w.sample("dpw.correction", "dpw.correction", "self", "", "E_node", R(dp.ci0, dp.ci0 + dp.cni - 1), R(dp.cj0, dp.cj0 + dp.cnj - 1), R(dp.ck0, dp.ck0 + dp.cnk - 1));
        {
            const char* hn[3] = {"Hx", "Hz", "Hy"};   // list order of collect_lists: Hx, Hz, Hy and Ex, Ez, Ey
            const char* en[3] = {"Ex", "Ez", "Ey"};
            for (int t = 0; t < 6; ++t) {
                const std::vector<int4>& L = t < 3 ? dH[t] : dE[t - 3];
                std::vector<int> flat; flat.reserve(L.size() * 3);
                for (const int4& e : L) { flat.push_back(e.x); flat.push_back(e.z); flat.push_back(e.y); }   // (i,k,j) -> (i,j,k)
                const char* cn = t < 3 ? hn[t] : en[t - 3];
                w.point_list(std::string("dpw.list.") + cn, std::string("dpw.list.") + cn, cn, flat, 3);
            }
        }
        w.sample("dpw.leak.Ex", "dpw.leak.Ex", "self", "", "Ex", R(dp.leak_lo, dp.leak_hx), R(dp.leak_lo, dp.leak_hy), R(dp.leak_lo, dp.leak_hz));
        w.sample("dpw.leak.Ez", "dpw.leak.Ez", "self", "", "Ez", R(dp.leak_lo, dp.leak_hx), R(dp.leak_lo, dp.leak_hy), R(dp.leak_lo, dp.leak_hz));
        w.sample("dpw.leak.Ey", "dpw.leak.Ey", "self", "", "Ey", R(dp.leak_lo, dp.leak_hx), R(dp.leak_lo, dp.leak_hy), R(dp.leak_lo, dp.leak_hz));
    }

    // ---- 1D incident line (k_incident_*): main line, absorbing ends (sigma from source.hpp), hard source ----
    // Line position of each node, in the E-index units of z: Exinc[k] at k, Hyinc[k] at k (+0.5 from "Hyinc");
    // Exlinc[i] at i-pm+1 (Exlinc[pm-1] is next to Exinc[1]), Hylinc[i] at i-pm+1; Exrinc[i] at Nz+i
    // (Exrinc[2] is next to Exinc[Nz+1]), Hyrinc[i] at Nz+i. Updated: Ex?inc[2..pm-1], Hy?inc[1..pm-1];
    // Exlinc[1] and Exrinc[pm] are the fixed (zero) ends.
    {
        const int pm = src.pm;
        w.sample("line1d.Exinc", "line1d.Exinc", "self", "", "Exinc", P(0), P(0), R(1, Nz + 1));
        w.sample("line1d.Hyinc", "line1d.Hyinc", "self", "", "Hyinc", P(0), P(0), R(1, Nz));
        w.sample("line1d.end.lo", "line1d.end", "lo", "z", "Exinc", P(0), P(0), P(1 - pm + 1));
        w.sample("line1d.end.hi", "line1d.end", "hi", "z", "Exinc", P(0), P(0), P(Nz + pm));
        std::vector<int> ix; std::vector<double> v;
        for (int i = 2; i <= pm - 1; ++i) { ix.push_back(i - pm + 1); v.push_back(pml1d.sig_e_left(i)); }
        w.profile("line1d.pml.E.lo", "line1d.pml.E", "lo", "z", "Exinc", ix, v); ix.clear(); v.clear();
        for (int i = 2; i <= pm - 1; ++i) { ix.push_back(Nz + i); v.push_back(pml1d.sig_e_right(i)); }
        w.profile("line1d.pml.E.hi", "line1d.pml.E", "hi", "z", "Exinc", ix, v); ix.clear(); v.clear();
        for (int i = 1; i <= pm - 1; ++i) { ix.push_back(i - pm + 1); v.push_back(pml1d.sig_h_left(i)); }
        w.profile("line1d.pml.H.lo", "line1d.pml.H", "lo", "z", "Hyinc", ix, v); ix.clear(); v.clear();
        for (int i = 1; i <= pm - 1; ++i) { ix.push_back(Nz + i); v.push_back(pml1d.sig_h_right(i)); }
        w.profile("line1d.pml.H.hi", "line1d.pml.H", "hi", "z", "Hyinc", ix, v);
        // hard source Hyinc[4] (k_incident_E_pre): one-sided by construction (the core frame propagates along +z)
        w.sample("line1d.source", "line1d.source", "lo", "z", "Hyinc", P(0), P(0), P(4));
    }

    // ---- scatterer: the material maps of fill_material_maps (the solver's own sampling), non-vacuum points ----
    {
        Geometry geom;
        build_geometry(geom, (SceneCase)cfg.scene_code(), core_radius, radius);
        // sizes as in MaterialGrid::allocate
        std::vector<unsigned char> mEx(((size_t)Nx + 1u) * ((size_t)(Nz + 1) + 1u) * ((size_t)(Ny + 1) + 1u), 0);
        std::vector<unsigned char> mEz(((size_t)(Nx + 1) + 1u) * ((size_t)Nz + 1u) * ((size_t)(Ny + 1) + 1u), 0);
        std::vector<unsigned char> mEy(((size_t)(Nx + 1) + 1u) * ((size_t)(Nz + 1) + 1u) * ((size_t)Ny + 1u), 0);
        fill_material_maps(grid, ic, kc, jc, geom, mEx.data(), mEz.data(), mEy.data());
        std::vector<int> fx, fz, fy;
        for (int j = 1; j <= Ny + 1; ++j) for (int k = 1; k <= Nz + 1; ++k) for (int i = 1; i <= Nx; ++i)
            if (int m = mEx[idx3(i, k, j, Nz + 1, Ny + 1)]) { fx.push_back(i); fx.push_back(j); fx.push_back(k); fx.push_back(m); }
        for (int j = 1; j <= Ny + 1; ++j) for (int k = 1; k <= Nz; ++k) for (int i = 1; i <= Nx + 1; ++i)
            if (int m = mEz[idx3(i, k, j, Nz, Ny + 1)]) { fz.push_back(i); fz.push_back(j); fz.push_back(k); fz.push_back(m); }
        for (int j = 1; j <= Ny; ++j) for (int k = 1; k <= Nz + 1; ++k) for (int i = 1; i <= Nx + 1; ++i)
            if (int m = mEy[idx3(i, k, j, Nz + 1, Ny)]) { fy.push_back(i); fy.push_back(j); fy.push_back(k); fy.push_back(m); }
        w.point_list("scatterer.Ex", "scatterer.Ex", "Ex", fx, 4);
        w.point_list("scatterer.Ez", "scatterer.Ez", "Ez", fz, 4);
        w.point_list("scatterer.Ey", "scatterer.Ey", "Ey", fy, 4);
    }

    if (!w.write(path)) { std::fprintf(stderr, "FATAL: cannot write the geometry audit to %s\n", path); return EXIT_FAILURE; }
    std::printf("[GEOM-AUDIT] openspace: wrote %s (no CUDA call was made)%s\n", path, bug ? "   *** TOOTH: sff+1 in the dump ***" : "");
    return 0;
}

// ---------------------------------------------------------------------------
// scene_main: acceptance hooks, off by default and bit-identical when off.
//
//   FDTD_REPEAT    run N times in one process; report free GPU memory before / after each run (leak check)
//   FDTD_RERUN_AT  checkpoint test: the first pass snapshots after step K, the second restores and
//                  continues from K+1
//
// Python bindings need many runs in one interpreter; adjoint methods need to restart from step K.
// ---------------------------------------------------------------------------
// --structure FILE (scene code 5): take the flag out of argv, read and check the file, assign the material ids and
// refuse what this version does not do. Without the flag (scene codes 1..4) argv is returned unchanged and nothing
// else happens. Returns false after printing the reason.
static bool structure_prepare(int& argc, char** argv) {
    int w = 1; const char* file = nullptr;
    for (int r = 1; r < argc; ++r) {
        if (std::strcmp(argv[r], "--structure") == 0) {
            if (r + 1 >= argc) { std::fprintf(stderr, "FATAL: --structure needs a file name\n"); return false; }
            if (file) { std::fprintf(stderr, "FATAL: --structure given twice\n"); return false; }
            file = argv[++r]; continue;
        }
        argv[w++] = argv[r];
    }
    argc = w; argv[argc] = nullptr;
    const bool code5 = argc >= 3 && std::strcmp(argv[2], "5") == 0;
    if (!file) {
        if (code5) { std::fprintf(stderr, "FATAL: scene code 5 builds the structure of a file: give --structure FILE\n"); return false; }
        return true;
    }
    if (!code5) { std::fprintf(stderr, "FATAL: --structure FILE needs scene code 5 (positional: nmax 5 gridN nfreq radius_nm ...)\n"); return false; }
    std::string err;
    if (!fdtd::structure::load(file, g_struct, err)) { std::fprintf(stderr, "FATAL: structure file %s\n", err.c_str()); return false; }
    fdtd::structure::print(g_struct, stdout);
    // Refused in this version (docs/structure_file.md): each assumes the built-in, centrosymmetric sphere.
    const char* refuse_env[] = {"FDTD_SYM_X", "FDTD_SYM_Y", "FDTD_SUBPIXEL", "FDTD_PASSIVE_HARMONIC"};
    for (const char* e : refuse_env)
        if (const char* v = std::getenv(e)) if (std::strcmp(v, "0") != 0) {
            std::fprintf(stderr, "FATAL: %s is not available with --structure in this version (it assumes the built-in sphere)\n", e); return false; }
    // Material ids.
    g_struct_ids.assign(g_struct.materials.size(), 0);
    int disp = -1, n_eps = 0; const int eps_ids[3] = {MAT_CORE_DIELECTRIC, 6, 7};
    std::vector<int> used(g_struct.materials.size(), 0);
    for (const auto& o : g_struct.objects) used[(size_t)o.mat] = 1;
    for (const auto& o : g_struct.objects) {   // first use decides the id, so the order is the order of the objects
        const fdtd::structure::Material& M = g_struct.materials[(size_t)o.mat];
        if (M.kind == fdtd::structure::Material::Vacuum || used[(size_t)o.mat] == 2) continue;
        used[(size_t)o.mat] = 2;
        if (M.dispersive()) {
            if (disp >= 0) { std::fprintf(stderr, "FATAL: structure file: two dispersive materials (\"%s\", \"%s\"); this version has one dispersive material per run\n",
                                          g_struct.materials[(size_t)disp].name.c_str(), M.name.c_str()); return false; }
            disp = o.mat; g_struct_ids[(size_t)o.mat] = MAT_DRUDE_A;
        } else {
            int same = -1;   // two names with the same eps share one id
            for (int q = 0; q < n_eps; ++q) if (g_struct_eps[eps_ids[q]] == M.eps) same = eps_ids[q];
            if (same >= 0) { g_struct_ids[(size_t)o.mat] = (unsigned char)same; continue; }
            if (n_eps == 3) { std::fprintf(stderr, "FATAL: structure file: more than three different constant eps values; this version has three\n"); return false; }
            g_struct_eps[eps_ids[n_eps]] = M.eps; g_struct_ids[(size_t)o.mat] = (unsigned char)eps_ids[n_eps]; ++n_eps;
        }
    }
    for (size_t m = 1; m < g_struct.materials.size(); ++m)
        if (!used[m]) std::printf("[STRUCT] note: material \"%s\" is defined but no object uses it\n", g_struct.materials[m].name.c_str());
    if (disp >= 0) {
        const fdtd::structure::Material& M = g_struct.materials[(size_t)disp];
        if (std::getenv("FDTD_MATERIAL_JSON")) { std::fprintf(stderr, "FATAL: FDTD_MATERIAL_JSON and a dispersive material in the structure file: give the material in one place\n"); return false; }
        if (std::getenv("FDTD_DRUDE_GAMMA")) { std::fprintf(stderr, "FATAL: FDTD_DRUDE_GAMMA with a structure file: set gamma_rad_s in the file instead\n"); return false; }
        if (M.kind == fdtd::structure::Material::File) setenv("FDTD_MATERIAL_JSON", M.file.c_str(), 1);   // the reader of the built-in path
        else g_struct_drude = disp;
    }
    std::printf("[STRUCT] material ids:");
    for (size_t m = 0; m < g_struct.materials.size(); ++m) std::printf(" %s=%u", g_struct.materials[m].name.c_str(), (unsigned)g_struct_ids[m]);
    std::printf("\n");
    g_struct_on = true;
    return true;
}

// The structure must lie inside the sphere of radius_nm about the centre: radius_nm sets the fine block of a graded grid,
// the TF/SF and flux-box margins (check_geometry) and the reference area pi radius^2 of the cross-sections (Q = sigma /
// (pi radius^2)), so every placement rule of the built-in sphere holds for the structure too.
static bool structure_check_reach(double radius_nm) {
    if (!g_struct_on) return true;
    const double r = g_struct.reach_nm();
    if (r > radius_nm) {
        std::fprintf(stderr, "FATAL: the structure reaches %.6g nm from the centre, beyond radius_nm = %.6g nm (the enclosing radius: "
                     "it sets the TF/SF and flux-box margins and the reference area); give radius_nm >= %.6g\n", r, radius_nm, r);
        return false;
    }
    std::printf("[STRUCT] reach %.6g nm <= radius_nm %.6g nm; cross-sections are normalised by pi * radius_nm^2\n", r, radius_nm);
    return true;
}

// --design FILE (docs/inverse_design_m1.md): take the flag out of argv, read the design file and its eps map / source
// list, refuse what this version does not do. Without the flag argv is returned unchanged.
static bool design_prepare(int& argc, char** argv) {
    int w = 1; const char* file = nullptr;
    for (int r = 1; r < argc; ++r) {
        if (std::strcmp(argv[r], "--design") == 0) {
            if (r + 1 >= argc) { std::fprintf(stderr, "FATAL: --design needs a file name\n"); return false; }
            if (file) { std::fprintf(stderr, "FATAL: --design given twice\n"); return false; }
            file = argv[++r]; continue;
        }
        argv[w++] = argv[r];
    }
    argc = w; argv[argc] = nullptr;
    if (!file) return true;
    std::string err;
    if (!fdtd::design::load(file, g_design, err)) { std::fprintf(stderr, "FATAL: design file %s\n", err.c_str()); return false; }



    // Refused in this version: each is lifted by its own PR with its own gates (docs/inverse_design_m1.md, section 3).
    const char* refuse_env[] = {"FDTD_SYM_X", "FDTD_SYM_Y", "FDTD_SUBPIXEL", "FDTD_PASSIVE_HARMONIC", "FDTD_INCIDENT_DIR",



                                "FDTD_OPEN_FUSED", "FDTD_NU_FINE_NM", "FDTD_RERUN_AT"};   // slabs / devices: checked in setup
    for (const char* e : refuse_env)
        if (const char* v = std::getenv(e)) if (std::strcmp(v, "0") != 0) {
            std::fprintf(stderr, "FATAL: %s is not available with --design in this version\n", e); return false; }
    if (const char* vm = std::getenv("FDTD_VOLMON"))   // "face" is the G2 reference of the region DFT; "vol" masks on the Drude flag
        if (std::strcmp(vm, "face") != 0) { std::fprintf(stderr, "FATAL: FDTD_VOLMON=%s is not available with --design (only face)\n", vm); return false; }
    if (!g_design.eps_map.empty()) {
        if (!fdtd::design::load_eps_map(g_design.resolve(g_design.eps_map), g_design_eps, err)) { std::fprintf(stderr, "FATAL: --design: %s\n", err.c_str()); return false; }
        g_design_eps_on = true;
    }
    if (!g_design.sources.empty()) {
        if (!fdtd::design::load_sources(g_design.resolve(g_design.sources), g_design_src, err)) { std::fprintf(stderr, "FATAL: --design: %s\n", err.c_str()); return false; }
        g_design_src_on = true;
    }
    g_design_on = true;
    std::printf("[DESIGN] %s: %zu region(s), %zu design frequencies, eps map %s, sources %s, plane wave %s\n", file, g_design.regions.size(),
                g_design.wavelengths_nm.size(), g_design_eps_on ? "yes" : "no", g_design_src_on ? "yes" : "no", g_design.plane_wave ? "on" : "off");
    return true;
}

int scene_main(int argc, char **argv) {
    if (!fdtd::check_build_options()) return EXIT_FAILURE;
    if (!structure_prepare(argc, argv)) return EXIT_FAILURE;
    if (!design_prepare(argc, argv)) return EXIT_FAILURE;
    // Geometry audit (item B1): host only, returns before any CUDA call. Unset: nothing changes.
    if (const char* ga = std::getenv("FDTD_GEOM_AUDIT")) return geom_audit_openspace(argc, argv, ga);
    int rerun_at = 0;
    if (const char* s_ra = std::getenv("FDTD_RERUN_AT")) rerun_at = std::atoi(s_ra);
    int reps = 1;
    if (const char* s_rp = std::getenv("FDTD_REPEAT")) reps = std::atoi(s_rp);
    if (reps < 1) reps = 1;
    if (rerun_at > 0 && reps < 2) reps = 2;

    RerunTest rt;
    rt.at_step = rerun_at;
    int rc = 0;
    for (int r = 0; r < reps; ++r) {
        size_t fr0 = 0, tt = 0;
        (void)cudaMemGetInfo(&fr0, &tt);
        try {
            rc = fdtd_main(argc, argv, rerun_at > 0 ? &rt : nullptr);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "FATAL: %s\n", e.what());
            return EXIT_FAILURE;
        }
        if (reps > 1 || rerun_at > 0) {
            size_t fr1 = 0;
            (void)cudaMemGetInfo(&fr1, &tt);
            std::printf("[repeat %d/%d] GPU free  before=%8.1f MB  after=%8.1f MB  delta=%+8.1f MB\n",
                        r + 1, reps, fr0 / 1048576.0, fr1 / 1048576.0,
                        (double)fr1 / 1048576.0 - (double)fr0 / 1048576.0);
            std::fflush(stdout);
        }
        if (rc != 0) break;
    }
    return rc;
}

}  // namespace fdtd_scene_open

// Entry point of a standalone build. The combined driver defines FDTD_SCENE_NO_MAIN so that both scenes
// can be linked into one executable.
#ifndef FDTD_SCENE_NO_MAIN
int main(int argc, char **argv) { return fdtd_scene_open::scene_main(argc, argv); }
#endif
