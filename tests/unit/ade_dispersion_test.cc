// Host-only unit test of the centered-Q (CCPR, Tustin) dispersion update: the effective discrete permittivity that
// the kernels implement, for both scenes, measured by driving the exact per-cell recurrence with a harmonic source.
//
//   g++ -O2 -std=c++17 -ffp-contract=off -I src tests/unit/ade_dispersion_test.cc -o ade_dispersion_test
//   ./ade_dispersion_test materials            (run by .github/ci/ade_checks.sh; exit 0 pass, 1 fail, 2 cannot run)
//
// What is re-typed here (the kernels are CUDA and cannot be linked into a host test; every line below names its origin):
//   open space   src/scene_openspace.cu  215-265    material JSON reader (cq_load_json)
//                src/scene_openspace.cu  6918-6964  Drude -> two real poles, Tustin alpha / beta, denE, cbvac; 6995-7009 real_only
//                src/scene_openspace.cu  1444-1480  fused kernel k_update_Ex_drude_fused: E solve, then Q with e_new
//                src/scene_openspace.cu  956-969    unfused kernel k_update_Ex_drude (E solve only)
//                src/scene_openspace.cu  1329-1338  k_save_Ex_old_active, 1724-1759 k_update_Ex_cq_memory (Q update)
//                fields and Q are real_t (float in the production build); the constants and the arithmetic are double;
//                the real-pole and the complex branch (FDTD_FORCE_COMPLEX_PATH, 6996-7007) are both driven
//   PBC          src/scene_pbc.cu        177-227    material JSON reader (identical to the open-space one)
//                src/scene_pbc.cu        2533-2612  CCPR coefficients: alpha, beta, g = 2 (1 - alpha) beta, denE, ca, cb,
//                                                   cc; the a = 0 pole enters only through denE; narrowing to real_t
//                src/scene_pbc.cu        1273-1311  k_update_E_all_plrc_cpml<MP>, the Ex branch: E solve, path A psi update
//                src/scene_pbc.cu        145-159    pq_update (path B, MP = true)
//                everything (coefficients and arithmetic) is real_t: float in the production build
//
// The measurement. A single dispersive E sample with no spatial curl: the curl term of the E update is replaced by a
// prescribed harmonic input u^n = Re(U z^n), z = exp(j w dt) (e^{+jwt} phasors in this file). Both scenes implement
// the D-form eps_inf (E^{n+1} - E^n) + 2 Re sum_p (Q_p^{n+1} - Q_p^n) = (dt/eps0) u^n, so after the transients have
// decayed E^n = Re(E z^n) and the discrete permittivity is
//     eps_meas(w) = (dt/eps0) U / ((z - 1) E).
// It is compared with
//   (T)  theory: the Tustin map s -> (2/dt)(z-1)/(z+1) = j w^, w^ = (2/dt) tan(w dt/2), applied to the continuous
//        eps(w) of the JSON file, i.e. eps_d(w) = eps_c(w^). eps_c is written from the file's numbers with the formula
//        of tools/mie.py eps_from_json (Im eps > 0 there, e^{-iwt}); here its complex conjugate (e^{+jwt}).
//   (C)  the same analytic discrete permittivity built from the coefficients the scene actually stores (for the PBC
//        fp32 build: the float-rounded alpha, g, ca, cb, cc), so that the fp32 kernel can be judged to round-off and
//        the coefficient quantisation can be reported separately.
//   (O)  the continuous eps_c(w): eps_d - eps_c must be O((w dt)^2); checked with three dt values (halving).
// It also checks src/dispersion_loss.hpp (eps'' of the loaded pole set, used by the volume absorption monitor) against
// the independent JSON formula, and against the single-pole Drude formula for drude files.
// Reverse tests (the program must exit 1 when built with one of them):
//   -DFDTD_ADE_BUG=1  sign of beta flipped        -DFDTD_ADE_BUG=2  the 1/2 of the Tustin map dropped
//   -DFDTD_ADE_BUG=3  open space: 2 Re -> Re      -DFDTD_ADE_BUG=4  PBC: g = (1 - alpha) beta (factor 2 dropped)
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>
#include "dispersion_loss.hpp"   // the volume monitor's eps'' (the one piece of solver code this test includes)

#ifndef FDTD_ADE_BUG
#define FDTD_ADE_BUG 0
#endif
#define FDTD_CQ_MAXP 8

using cd = std::complex<double>;
static const double C0 = 2.99792458e8;
static const double EPSO = 8.854187817e-12;   // src/scene_pbc.cu 2379 (the open-space scene uses the same value)
static const double PI = 3.14159265358979323846;

static int g_fail = 0, g_n = 0;
static void check(bool ok, const char* fmt, double v, double tol, const char* what) {
    ++g_n;
    if (!ok) ++g_fail;
    std::printf("  [%s] %-58s ", ok ? "ok  " : "FAIL", what);
    std::printf(fmt, v);
    std::printf("  (tol %.1e)\n", tol);
}

// ------------------------------------------------------------------------------------------------------------------
// Material JSON reader: re-typed from src/scene_openspace.cu 215-265 (== src/scene_pbc.cu 177-227).
// ------------------------------------------------------------------------------------------------------------------
struct CqFile { int np = 0; double eps_inf = 0.0;
                double ar[FDTD_CQ_MAXP] = {}, ai[FDTD_CQ_MAXP] = {}, cr[FDTD_CQ_MAXP] = {}, ci[FDTD_CQ_MAXP] = {};
                int is_drude = 0; double wp = 0.0, gamma = 0.0;
                // not in the solver: the raw file numbers and the convention, for the independent eps_c below
                int tidy = 0; double raw_ai[FDTD_CQ_MAXP] = {}, raw_ci[FDTD_CQ_MAXP] = {}; std::string name; };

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
    if (!fp) { std::fprintf(stderr, "cannot open material file %s\n", path); return 0; }
    std::fseek(fp, 0, SEEK_END); long len = std::ftell(fp); std::fseek(fp, 0, SEEK_SET);
    if (len <= 0 || len > (1 << 20)) { std::fclose(fp); return 0; }
    std::string buf((size_t)len, '\0');
    if (std::fread(&buf[0], 1, (size_t)len, fp) != (size_t)len) { std::fclose(fp); return 0; }
    std::fclose(fp);
    const char* s = buf.c_str();
    if (!cq_read_number(s, "\"eps_inf\"", &f->eps_inf)) return 0;
    const char* mdl = std::strstr(s, "\"model\"");
    if (!mdl) return 0;
    const bool drude = (std::strstr(mdl, "drude") != nullptr) && (std::strstr(mdl, "pole_residue") == nullptr
                        || std::strstr(mdl, "drude") < std::strstr(mdl, "pole_residue"));
    if (drude) {
        f->is_drude = 1;
        if (!cq_read_number(s, "\"omega_p_rad_s\"", &f->wp) || !cq_read_number(s, "\"gamma_rad_s\"", &f->gamma)) return 0;
        return 1;
    }
    const char* cv = std::strstr(s, "\"convention\"");
    if (!cv) return 0;
    const char* cve = std::strchr(cv, ',');
    const bool tidy = std::strstr(cv, "tidy3d") && (!cve || std::strstr(cv, "tidy3d") < cve);
    const bool proj = std::strstr(cv, "project") && (!cve || std::strstr(cv, "project") < cve);
    if (!tidy && !proj) return 0;
    f->tidy = tidy ? 1 : 0;
    const char* p = s; int np = 0;
    while ((p = std::strstr(p, "\"a\"")) != nullptr) {
        if (np >= FDTD_CQ_MAXP) return 0;
        const char* lb = std::strchr(p, '['); if (!lb) return 0;
        char* e1 = nullptr; const double a0 = std::strtod(lb + 1, &e1);
        const char* cm = std::strchr(e1, ','); if (!cm) return 0;
        char* e2 = nullptr; const double a1 = std::strtod(cm + 1, &e2);
        const char* pc = std::strstr(e2, "\"c\""); if (!pc) return 0;
        const char* lb2 = std::strchr(pc, '['); if (!lb2) return 0;
        char* e3 = nullptr; const double c0 = std::strtod(lb2 + 1, &e3);
        const char* cm2 = std::strchr(e3, ','); if (!cm2) return 0;
        char* e4 = nullptr; const double c1 = std::strtod(cm2 + 1, &e4);
        f->ar[np] = a0; f->ai[np] = tidy ? -a1 : a1;
        f->cr[np] = c0; f->ci[np] = tidy ? -c1 : c1;
        f->raw_ai[np] = a1; f->raw_ci[np] = c1;
        ++np; p = e4;
    }
    if (np == 0) return 0;
    f->np = np; f->is_drude = 0;
    return 1;
}

// Pole list as both scenes build it (src/scene_openspace.cu 6921-6949, src/scene_pbc.cu 2539-2558): a drude file
// becomes (a = -gamma, c = -wp^2/(2 gamma)) and (a = 0, c = +wp^2/(2 gamma)).
struct Poles { int np = 0; double eps_inf = 0; double ar[FDTD_CQ_MAXP] = {}, ai[FDTD_CQ_MAXP] = {}, cr[FDTD_CQ_MAXP] = {}, ci[FDTD_CQ_MAXP] = {}; };
static Poles poles_of(const CqFile& f) {
    Poles P;
    if (f.is_drude) {
        P.np = 2; P.eps_inf = f.eps_inf;
        P.ar[0] = -f.gamma; P.ai[0] = 0.0; P.ar[1] = 0.0; P.ai[1] = 0.0;
        P.cr[0] = -(f.wp * f.wp) / (2.0 * f.gamma); P.ci[0] = 0.0; P.cr[1] = -P.cr[0]; P.ci[1] = 0.0;
    } else {
        P.np = f.np; P.eps_inf = f.eps_inf;
        for (int m = 0; m < f.np; ++m) { P.ar[m] = f.ar[m]; P.ai[m] = f.ai[m]; P.cr[m] = f.cr[m]; P.ci[m] = f.ci[m]; }
    }
    return P;
}

// ------------------------------------------------------------------------------------------------------------------
// Independent continuous eps, e^{+jwt}: the conjugate of tools/mie.py eps_from_json (Im eps > 0, e^{-iwt}), written
// from the RAW file numbers (it does not use the reader's conversion).
// ------------------------------------------------------------------------------------------------------------------
static cd eps_c_proj(const CqFile& f, double w) {   // tools/mie.py convention: Im eps > 0 for a passive material
    const cd I(0.0, 1.0);
    if (f.is_drude) return f.eps_inf - f.wp * f.wp / (w * (w + I * f.gamma));
    cd e(f.eps_inf, 0.0);
    for (int m = 0; m < f.np; ++m) {
        cd a(f.ar[m], f.raw_ai[m]), c(f.cr[m], f.raw_ci[m]);
        if (f.tidy) { a = std::conj(a); c = std::conj(c); }
        e -= c / (I * w + a) + std::conj(c) / (I * w + std::conj(a));
    }
    return e;
}
static cd eps_c(const CqFile& f, double w) { return std::conj(eps_c_proj(f, w)); }
// theory for the discrete scheme: the Tustin map, eps_d(w) = eps_c(w^), w^ = (2/dt) tan(w dt/2)
static double w_hat(double w, double dt) { return 2.0 / dt * std::tan(0.5 * w * dt); }
static cd eps_theory(const CqFile& f, double w, double dt) { return eps_c(f, w_hat(w, dt)); }

// ------------------------------------------------------------------------------------------------------------------
// Coefficients, open space: re-typed from src/scene_openspace.cu 6951-6964 (the constants stay double on the device).
// ------------------------------------------------------------------------------------------------------------------
struct OpenCoef { int np = 0, real_only = 1; double eps_inf = 0, denE = 0, inv_denE = 0, cbvac = 0;
                  double ar[FDTD_CQ_MAXP] = {}, ai[FDTD_CQ_MAXP] = {}, br[FDTD_CQ_MAXP] = {}, bi[FDTD_CQ_MAXP] = {}; };
static void tustin(double are, double aim, double cre, double cim, double dt, double& ar, double& ai, double& br, double& bi) {
#if FDTD_ADE_BUG == 2
    const double h = 1.0;   // reverse test: the 1/2 of the Tustin map dropped
#else
    const double h = 0.5;
#endif
    const double dr = 1.0 - h*are*dt, di = -h*aim*dt;
    const double nr = 1.0 + h*are*dt, ni =  h*aim*dt;
    const double d2 = dr*dr + di*di;
    ar = (nr*dr + ni*di)/d2;
    ai = (ni*dr - nr*di)/d2;
    const double b0r = h*cre*dt, b0i = h*cim*dt;
    br = (b0r*dr + b0i*di)/d2;
    bi = (b0i*dr - b0r*di)/d2;
#if FDTD_ADE_BUG == 1
    br = -br; bi = -bi;     // reverse test: wrong sign of beta
#endif
}
static OpenCoef open_coef(const Poles& P, double dt) {
    OpenCoef k; k.np = P.np; k.eps_inf = P.eps_inf; k.cbvac = dt / (EPSO * 1.0);   // eps_bg = 1 (sphere in vacuum)
    double sum_beta_re = 0.0;
    for (int m = 0; m < P.np; ++m) { tustin(P.ar[m], P.ai[m], P.cr[m], P.ci[m], dt, k.ar[m], k.ai[m], k.br[m], k.bi[m]); sum_beta_re += k.br[m]; }
    k.denE = P.eps_inf + 2.0 * sum_beta_re;
    k.inv_denE = 1.0 / k.denE;                                      // upload_cq_constants, 272
    for (int m = 0; m < P.np; ++m) if (k.ai[m] != 0.0 || k.bi[m] != 0.0) k.real_only = 0;   // 6996-6999
    return k;
}

// One open-space E sample and its Q states. R = real_t (field and Q storage).
#if FDTD_ADE_BUG == 3
static const double TWO = 1.0;   // reverse test: 2 Re sum Q -> Re sum Q
#else
static const double TWO = 2.0;
#endif
template <class R> struct OpenCell {
    const OpenCoef& k; bool fused;
    R E = R(0), E_prev = R(0); R Qre[FDTD_CQ_MAXP] = {}, Qim[FDTD_CQ_MAXP] = {};
    OpenCell(const OpenCoef& k_, bool f) : k(k_), fused(f) {}
    static const int NS = 2 + 2 * FDTD_CQ_MAXP;     // state: E, E_prev, Qre[], Qim[] (test harness only)
    void get(double* x) const { x[0] = E; x[1] = E_prev; for (int m = 0; m < FDTD_CQ_MAXP; ++m) { x[2 + m] = Qre[m]; x[2 + FDTD_CQ_MAXP + m] = Qim[m]; } }
    void set(const double* x) { E = (R)x[0]; E_prev = (R)x[1]; for (int m = 0; m < FDTD_CQ_MAXP; ++m) { Qre[m] = (R)x[2 + m]; Qim[m] = (R)x[2 + FDTD_CQ_MAXP + m]; } }
    void q_update(double esum) {   // 1462-1480 (fused) == 1742-1757 (k_update_Ex_cq_memory)
        if (k.real_only) {
            for (int m = 0; m < FDTD_CQ_MAXP; ++m) { if (m >= k.np) break; Qre[m] = k.ar[m] * Qre[m] + k.br[m] * esum; }
        } else {
            for (int m = 0; m < FDTD_CQ_MAXP; ++m) {
                if (m >= k.np) break;
                const double qr = Qre[m], qi = Qim[m];
                const double ar = k.ar[m], ai = k.ai[m];
                Qre[m] = ar * qr - ai * qi + k.br[m] * esum;
                Qim[m] = ar * qi + ai * qr + k.bi[m] * esum;
            }
        }
    }
    // u = the curl bracket of the kernel (H differences times den_*), in real_t; dE = cbvac * u (double)
    void step(R u) {
        const double dE = k.cbvac * u;
        if (!fused) E_prev = E;                          // k_save_Ex_old_active, 1336
        const double e_old = E;                          // 1445 / 957
        double sumQ = 0.0, sumQstar = 0.0;
        for (int m = 0; m < FDTD_CQ_MAXP; ++m) {
            if (m >= k.np) break;
            const double qr = Qre[m];
            sumQ     += qr;
            sumQstar += k.ar[m] * qr + k.br[m] * e_old;
            if (!k.real_only) sumQstar -= k.ai[m] * Qim[m];
        }
        if (fused) {
            const R e_new = (R)((k.eps_inf * e_old + TWO * sumQ + dE - TWO * sumQstar) * k.inv_denE);   // 1457
            E = e_new;
            q_update(e_old + (double)e_new);                                                          // 1461
        } else {
            E = (k.eps_inf * e_old + TWO * sumQ + dE - TWO * sumQstar) * k.inv_denE;                  // 969
            q_update((double)E_prev + (double)E);                                                     // 1741
        }
    }
};

// ------------------------------------------------------------------------------------------------------------------
// Coefficients, PBC: re-typed from src/scene_pbc.cu 2560-2612; narrowing to real_t as in 2588-2598.
// ------------------------------------------------------------------------------------------------------------------
template <class R> struct PbcCoef {
    int np_eff = 0, real_only = 1; bool mp = false;
    R ca = 0, cb = 0, cc = 0;                              // material table row (EX_MAT_DRUDE)
    R crec[FDTD_CQ_MAXP] = {}, ai[FDTD_CQ_MAXP] = {}, dxi[FDTD_CQ_MAXP] = {}, dchi[FDTD_CQ_MAXP] = {}, gi[FDTD_CQ_MAXP] = {}, gi2[FDTD_CQ_MAXP] = {};
    double kappa = 0;                                      // dt/eps0: the scale of the curl input
};
template <class R> static PbcCoef<R> pbc_coef(const Poles& P, double dt, bool force_mp) {
    PbcCoef<R> k; k.kappa = dt / EPSO;
    double sum_beta_re = 0.0;
    double h_crec[FDTD_CQ_MAXP] = {}, h_ai[FDTD_CQ_MAXP] = {}, h_gr[FDTD_CQ_MAXP] = {}, h_gi[FDTD_CQ_MAXP] = {};
    int np_eff = 0, real_only = 1;
    for (int m = 0; m < P.np; ++m) {
        double ar, ai, br, bi;
        tustin(P.ar[m], P.ai[m], P.cr[m], P.ci[m], dt, ar, ai, br, bi);
        sum_beta_re += br;
        if (P.ar[m] == 0.0 && P.ai[m] == 0.0) continue;       // a = 0: alpha = 1, not stored (2574)
        const double omr = 1.0 - ar, omi = -ai;               // g = 2 (1 - alpha) beta (2576-2579)
#if FDTD_ADE_BUG == 4
        const double G = 1.0;                                 // reverse test: factor 2 dropped
#else
        const double G = 2.0;
#endif
        h_crec[np_eff] = ar; h_ai[np_eff] = ai;
        h_gr[np_eff] = G * (omr * br - omi * bi); h_gi[np_eff] = G * (omr * bi + omi * br);
        if (ai != 0.0 || bi != 0.0) real_only = 0;
        ++np_eff;
    }
    const double denE = P.eps_inf + 2.0 * sum_beta_re;
    const double ca_d = (P.eps_inf - 2.0 * sum_beta_re) / denE, cb_d = (dt / EPSO) / denE, cc_d = 1.0 / denE;
    k.ca = R(ca_d); k.cb = R(cb_d); k.cc = R(cc_d);
    for (int m = 0; m < FDTD_CQ_MAXP; ++m) {
        k.crec[m] = R(h_crec[m]); k.ai[m] = R(h_ai[m]); k.dxi[m] = R(h_gr[m]); k.dchi[m] = R(2.0 * h_gr[m]);
        k.gi[m] = R(h_gi[m]); k.gi2[m] = R(2.0 * h_gi[m]);
    }
    k.np_eff = np_eff; k.real_only = real_only;
    k.mp = (np_eff > 1) || !real_only || force_mp;           // 2610
    return k;
}

// One PBC E sample (the Ex branch of k_update_E_all_plrc_cpml<MP>) and its psi states. Path A: psi_plrc only
// (table row crec / dchi / dxi == pole 0); path B: pq_update over all effective poles.
template <class R> struct PbcCell {
    const PbcCoef<R>& k;
    R E = R(0), psi0 = R(0); R pre[FDTD_CQ_MAXP] = {}, pim[FDTD_CQ_MAXP] = {};
    explicit PbcCell(const PbcCoef<R>& k_) : k(k_) {}
    static const int NS = 2 + 2 * FDTD_CQ_MAXP;     // state: E, psi0, pre[], pim[] (test harness only)
    void get(double* x) const { x[0] = E; x[1] = psi0; for (int m = 0; m < FDTD_CQ_MAXP; ++m) { x[2 + m] = pre[m]; x[2 + FDTD_CQ_MAXP + m] = pim[m]; } }
    void set(const double* x) { E = (R)x[0]; psi0 = (R)x[1]; for (int m = 0; m < FDTD_CQ_MAXP; ++m) { pre[m] = (R)x[2 + m]; pim[m] = (R)x[2 + FDTD_CQ_MAXP + m]; } }
    void pq_update(R e_old, R e_new) {   // src/scene_pbc.cu 146-159
        for (int m = 0; m < k.np_eff; ++m) {
            R* pr_ptr = (m == 0) ? &psi0 : &pre[m - 1];
            const R pr = *pr_ptr;
            if (k.real_only) {
                *pr_ptr = k.crec[m] * pr + (k.dchi[m] - k.dxi[m]) * e_new + k.dxi[m] * e_old;
            } else {
                const R pi = pim[m];
                *pr_ptr = k.crec[m] * pr + (k.dchi[m] - k.dxi[m]) * e_new + k.dxi[m] * e_old - k.ai[m] * pi;
                pim[m] = k.ai[m] * pr + k.crec[m] * pi + (k.gi2[m] - k.gi[m]) * e_new + k.gi[m] * e_old;
            }
        }
    }
    void step(R u) {   // src/scene_pbc.cu 1273-1311; u = the curl bracket (mdHy_dz * den_ez_k + dHz_dy * den_ey_j)
        const R ex_old = E;
        const R ex_psi_old = psi0;
        R ex_new = k.ca * ex_old + k.cb * (u) + k.cc * ex_psi_old;
        if (k.mp) for (int q = 1; q < k.np_eff; ++q) ex_new += k.cc * pre[q - 1];
        E = ex_new;
        if (!k.mp) psi0 = k.crec[0] * ex_psi_old + (k.dchi[0] - k.dxi[0]) * ex_new + k.dxi[0] * ex_old;
        else pq_update(ex_old, ex_new);
    }
};

// Analytic discrete eps from the stored PBC coefficients (C): E (z - ca - cc sum_m Re-transfer_m) = cb U, so
// eps = kappa (z - ca - cc S(z)) / (cb (z - 1)), S(z) = sum_m [g_m (z+1)/(z - alpha_m) + conj(g_m) (z+1)/(z - conj(alpha_m))]/2.
template <class R> static cd eps_from_pbc_coef(const PbcCoef<R>& k, double w, double dt) {
    const cd z = std::exp(cd(0.0, w * dt));
    cd S = 0.0;
    for (int m = 0; m < k.np_eff; ++m) {
        const cd al((double)k.crec[m], (double)k.ai[m]);
        const cd g((double)k.dchi[m] - (double)k.dxi[m], (double)k.gi2[m] - (double)k.gi[m]);   // the kernel's (dchi - dxi) etc.
        const cd g2((double)k.dxi[m], (double)k.gi[m]);
        // psi^{n+1} = alpha psi^n + g E^{n+1} + g2 E^n  ->  psi = (g z + g2)/(z - alpha) E
        // Re psi: half the transfer of (alpha, g) plus half that of the conjugate system (conj alpha, conj g)
        S += 0.5 * ((g * z + g2) / (z - al) + (std::conj(g) * z + std::conj(g2)) / (z - std::conj(al)));
    }
    return k.kappa * (z - (double)k.ca - (double)k.cc * S) / ((double)k.cb * (z - 1.0));
}
// Analytic discrete eps from the open-space constants (C): eps_inf + 2 Re-transfer of beta (z+1)/(z - alpha).
static cd eps_from_open_coef(const OpenCoef& k, double w, double dt) {
    const cd z = std::exp(cd(0.0, w * dt));
    cd e = k.eps_inf;
    for (int m = 0; m < k.np; ++m) {
        const cd al(k.ar[m], k.ai[m]), be(k.br[m], k.bi[m]);
        e += be * (z + 1.0) / (z - al) + std::conj(be) * (z + 1.0) / (z - std::conj(al));
    }
    return e;
}

// Round-off scale of the pole sum: the double coefficients alpha, beta carry a relative error of order u = 2^-53,
// and a pole term beta (z+1)/(z - alpha) multiplies a relative error in alpha by |alpha|/|z - alpha| (alpha is within
// |a| dt of 1, z within w dt of 1). Near a zero of eps (Drude silver at 355 nm) the relative error of the sum is this
// bound divided by |eps|, which is why the checks below are made against it and not against a flat relative number.
static double roundoff_scale(const OpenCoef& k, double w, double dt) {
    const cd z = std::exp(cd(0.0, w * dt));
    double b = std::fabs(k.eps_inf);
    for (int m = 0; m < k.np; ++m) {
        const cd al(k.ar[m], k.ai[m]), be(k.br[m], k.bi[m]);
        const double t = 2.0 * std::abs(be) * std::abs(z + 1.0) / std::abs(z - al);
        b += t * (1.0 + std::abs(al) / std::abs(z - al));
    }
    return std::ldexp(b, -53);
}

// ------------------------------------------------------------------------------------------------------------------
// Driver. The input is u^n = cos(n th) = Re(z^n); the E samples are least-squares fitted to p cos(n th) + q sin(n th)
// over a window of at least 20 periods, E = p - j q. Phases in long double, so n th is exact to ~1e-15 at n ~ 1e7.
//   warm start: the cell starts in its periodic steady state, Re(X), where X solves (z I - A) X = B for the linear
//               map (A, B) of ONE step of the same recurrence, obtained by applying step() to unit states and to a
//               unit input. This only removes the start-up transient (which for the silver pole sets decays over ~1e6
//               steps); the measurement is still the driven recurrence. In fp32 the start state is rounded to float.
//   cold start: a 20-period raised-cosine ramp from rest, then windows until two successive fits agree.
// ------------------------------------------------------------------------------------------------------------------
template <class Cell> static std::vector<cd> steady_state(Cell& c, double th) {
    const int n = Cell::NS;
    std::vector<double> A((size_t)n * n), B(n), x(n), y(n);
    for (int j = 0; j < n; ++j) {
        std::fill(x.begin(), x.end(), 0.0); x[j] = 1.0; c.set(x.data()); c.step(0.0); c.get(y.data());
        for (int i = 0; i < n; ++i) A[(size_t)i * n + j] = y[i];
    }
    std::fill(x.begin(), x.end(), 0.0); c.set(x.data()); c.step(1.0); c.get(B.data());
    const cd z = std::exp(cd(0.0, th));
    std::vector<cd> M((size_t)n * n), X(n);
    for (int i = 0; i < n; ++i) { for (int j = 0; j < n; ++j) M[(size_t)i * n + j] = -A[(size_t)i * n + j]; M[(size_t)i * n + i] += z; X[i] = B[i]; }
    for (int col = 0; col < n; ++col) {   // Gaussian elimination with partial pivoting
        int piv = col;
        for (int r = col + 1; r < n; ++r) if (std::abs(M[(size_t)r * n + col]) > std::abs(M[(size_t)piv * n + col])) piv = r;
        if (piv != col) { for (int j = 0; j < n; ++j) std::swap(M[(size_t)col * n + j], M[(size_t)piv * n + j]); std::swap(X[col], X[piv]); }
        for (int r = col + 1; r < n; ++r) {
            const cd f = M[(size_t)r * n + col] / M[(size_t)col * n + col];
            for (int j = col; j < n; ++j) M[(size_t)r * n + j] -= f * M[(size_t)col * n + j];
            X[r] -= f * X[col];
        }
    }
    for (int r = n - 1; r >= 0; --r) { cd acc = X[r]; for (int j = r + 1; j < n; ++j) acc -= M[(size_t)r * n + j] * X[j]; X[r] = acc / M[(size_t)r * n + r]; }
    return X;
}

template <class Cell, class R> struct Driver {
    Cell& cell; double th; long n = 0; long win;
    Driver(Cell& c, double th_) : cell(c), th(th_) { win = std::max<long>(4096, (long)std::ceil(20.0 * 2.0 * PI / th)); }
    R u_of(long i, long ramp) const {
        const long double ph = (long double)th * (long double)i;
        double a = 1.0;
        if (i < ramp) { const double x = (double)i / (double)ramp; a = 0.5 - 0.5 * std::cos(PI * x); }
        return (R)(a * (double)std::cos(ph));
    }
    cd fit(long ramp) {
        double scc = 0, sss = 0, scs = 0, sec = 0, ses = 0;
        for (long i = 0; i < win; ++i, ++n) {
            const long double ph = (long double)th * (long double)n;   // E^n is the value before step n
            const double c = (double)std::cos(ph), s = (double)std::sin(ph), e = (double)cell.E;
            scc += c * c; sss += s * s; scs += c * s; sec += e * c; ses += e * s;
            cell.step(u_of(n, ramp));
        }
        const double det = scc * sss - scs * scs;
        return cd((sec * sss - ses * scs) / det, -(ses * scc - sec * scs) / det);
    }
};
// warm start from the steady state of a double-precision twin (same coefficients); returns E and the change between
// two successive windows (stationarity)
template <class Cell, class Twin, class R> static cd measure_warm(Cell& cell, Twin& twin, double th, double* stat) {
    const std::vector<cd> X = steady_state(twin, th);
    std::vector<double> x0(Cell::NS);
    for (int i = 0; i < Cell::NS; ++i) x0[i] = X[i].real();
    cell.set(x0.data());
    Driver<Cell, R> d(cell, th);
    const cd e1 = d.fit(0), e2 = d.fit(0);
    if (stat) *stat = std::abs(e2 - e1) / std::abs(e2);
    return e2;
}
template <class Cell, class R> static cd measure_cold(Cell& cell, double th, long nmax, double tol, long* used, double* change) {
    Driver<Cell, R> d(cell, th);
    const long ramp = (long)std::ceil(20.0 * 2.0 * PI / th);
    cd prev = d.fit(ramp), cur = prev; double ch = 1.0;
    while (d.n < nmax) { cur = d.fit(ramp); ch = std::abs(cur - prev) / std::abs(cur); prev = cur; if (ch <= tol) break; }
    *used = d.n; *change = ch;
    return cur;
}
// E^n = Re(E z^n)  ->  eps = kappa U / ((z - 1) E), U = 1
static cd eps_of_fit(const cd& E, double kappa, double th) { return kappa / ((std::exp(cd(0.0, th)) - 1.0) * E); }
template <class R> static PbcCoef<double> widen(const PbcCoef<R>& k) {   // same stored values, double arithmetic
    PbcCoef<double> w; w.np_eff = k.np_eff; w.real_only = k.real_only; w.mp = k.mp; w.kappa = k.kappa;
    w.ca = k.ca; w.cb = k.cb; w.cc = k.cc;
    for (int m = 0; m < FDTD_CQ_MAXP; ++m) { w.crec[m] = k.crec[m]; w.ai[m] = k.ai[m]; w.dxi[m] = k.dxi[m]; w.dchi[m] = k.dchi[m]; w.gi[m] = k.gi[m]; w.gi2[m] = k.gi2[m]; }
    return w;
}

static double rel(const cd& a, const cd& b) { return std::abs(a - b) / std::abs(b); }
// running maximum that turns a NaN into +inf (a blown-up recurrence must fail, not vanish from a std::max)
static void upd(double& w, double v) { if (!(v <= w)) w = std::isnan(v) ? INFINITY : v; }

// ------------------------------------------------------------------------------------------------------------------
struct Case { const char* file; std::vector<double> w; std::vector<double> dts; double dt_prod_open, dt_prod_pbc; };

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : "materials";
    std::printf("ADE unit test: discrete permittivity of the centered-Q (Tustin) update, open space and PBC (FDTD_ADE_BUG=%d)\n", FDTD_ADE_BUG);
    std::vector<double> w_si, w_ag;
    for (double f : {20.0, 25.0, 30.0, 31.0, 35.0, 40.0}) w_si.push_back(2.0 * PI * f * 1e12);
    for (double l : {300.0, 330.0, 355.0, 400.0, 500.0, 700.0, 900.0}) w_ag.push_back(2.0 * PI * C0 / (l * 1e-9));
    // production dt: open space dx = 1 nm, Courant 0.5 (dx / 2c); PBC 0.99 of the 3-D CFL at dx = dy = dz (1 nm metal,
    // 20 nm Si slab). The three dt of the order study halve; the ADE is unconditionally stable, so any dt is legal here.
    const double dt_open_1nm = 1e-9 / (2.0 * C0), dt_pbc_1nm = 0.99 / (C0 * std::sqrt(3.0 / (1e-9 * 1e-9)));
    const double dt_pbc_20nm = 0.99 / (C0 * std::sqrt(3.0 / (20e-9 * 20e-9)));
    std::vector<Case> cases = {
        {"si_drude.json",     w_si, {2e-16, 1e-16, 5e-17}, dt_pbc_20nm, dt_pbc_20nm},
        {"si_drude_pr.json",  w_si, {2e-16, 1e-16, 5e-17}, dt_pbc_20nm, dt_pbc_20nm},
        {"si_lorentz.json",   w_si, {2e-16, 1e-16, 5e-17}, dt_pbc_20nm, dt_pbc_20nm},
        {"Ag_Drude_1P.json",  w_ag, {2e-17, 1e-17, 5e-18}, dt_open_1nm, dt_pbc_1nm},
        {"Ag_JC1972_5P.json", w_ag, {2e-17, 1e-17, 5e-18}, dt_open_1nm, dt_pbc_1nm},
        {"Ag_SCP_M3.json",    w_ag, {2e-17, 1e-17, 5e-18}, dt_open_1nm, dt_pbc_1nm},
    };
    const double TOL64 = 1e-11;     // fp64 kernel vs the analytic eps of its own stored coefficients, relative
    const double TOLB = 64.0;       // fp64 kernel / analytic-from-coefficients vs Tustin theory, in units of the
                                    // round-off scale B of the pole sum (roundoff_scale): a few roundings per pole
    const double TOL32 = 1e-4;      // fp32 kernel vs the analytic eps of the coefficients it stores (round-off)
    const double TOL_SCENES = 1e-11;// open space vs PBC, fp64
    const double TOL_COLD = 1e-9;   // cold start: limited by the slowest transient, not by round-off
    double worst64 = 0, worst_tustin = 0, worst32o = 0, worst32p = 0, worst_sc = 0, worst_q = 0, worst_stat = 0, worst_cold = 0, worst64rel = 0, worstKC = 0, worst_e2 = 0, worst_e2d = 0;

    for (const Case& cs : cases) {
        CqFile f;
        if (!cq_load_json((dir + "/" + cs.file).c_str(), &f)) { std::printf("cannot load %s\n", cs.file); return 2; }
        const Poles P = poles_of(f);
        double min_decay = 1e300;
        for (int m = 0; m < P.np; ++m) if (P.ar[m] != 0.0 || P.ai[m] != 0.0) min_decay = std::min(min_decay, -P.ar[m]);
        std::printf("\n=== %s  (%s, %d poles, eps_inf %.6g, slowest pole decay %.3e /s)\n", cs.file, f.is_drude ? "drude" : "pole_residue", P.np, P.eps_inf, min_decay);
        // the volume monitor's eps'' (src/dispersion_loss.hpp, fed with the poles as the solver stores them) against
        // the independent JSON formula; for a drude file also against the single-pole formula it replaces
        for (double w : cs.w) {
            const double e2 = fdtd::cq_loss_eps2(P.np, P.ar, P.ai, P.cr, P.ci, w), ref = eps_c_proj(f, w).imag();
            double scale = 0.0;   // size of the terms of the sum: the round-off scale of the imaginary part
            for (int m = 0; m < P.np; ++m) scale += 2.0 * std::abs(cd(P.cr[m], P.ci[m])) / std::abs(cd(-P.ar[m], w - P.ai[m]));
            upd(worst_e2, std::fabs(e2 - ref) / (scale + std::fabs(ref)));
            if (f.is_drude) upd(worst_e2d, std::fabs(e2 - f.wp * f.wp * f.gamma / (w * (w * w + f.gamma * f.gamma))) / (scale + std::fabs(ref)));
            if (!(e2 > 0.0)) upd(worst_e2, INFINITY);
        }
        // convention: the measured loss must be positive in the project convention (Im eps > 0 there)
        std::vector<std::vector<double>> dvc(cs.dts.size());
        std::vector<double> dts = cs.dts; dts.push_back(cs.dt_prod_open); if (cs.dt_prod_pbc != cs.dt_prod_open) dts.push_back(cs.dt_prod_pbc);
        for (size_t id = 0; id < dts.size(); ++id) {
            const double dt = dts[id];
            const OpenCoef ko = open_coef(P, dt);
            const PbcCoef<double> kp = pbc_coef<double>(P, dt, false);
            const PbcCoef<double> kpB = pbc_coef<double>(P, dt, true);
            const PbcCoef<float> kp32 = pbc_coef<float>(P, dt, false);
            const bool pathA = !kp.mp;
            std::printf("  dt = %.4e s  (PBC path %s%s)\n", dt, pathA ? "A" : "B", pathA ? " and forced B" : "");
            std::printf("     lambda_nm   w dt      |eps_c|      d/c rel    open64   openU64    pbc64    pbc64B   open32     pbc32  q32-offset\n");
            for (double w : cs.w) {
                const double th = w * dt;
                const cd et = eps_theory(f, w, dt), ec = eps_c(f, w);
                // (C) analytic from stored coefficients, double: must equal the Tustin map to round-off
                const double B = roundoff_scale(ko, w, dt);
                const cd eco = eps_from_open_coef(ko, w, dt), ecp = eps_from_pbc_coef(kp, w, dt);
                double tus = std::abs(eco - et) / B; upd(tus, std::abs(ecp - et) / B);
                upd(worst_tustin, tus);
                double st[6] = {0, 0, 0, 0, 0, 0};
                OpenCell<double> co(ko, true), cu(ko, false), tw_o(ko, true), tw_u(ko, false);
                PbcCell<double> cp(kp), cpB(kpB), tw_p(kp), tw_B(kpB);
                const cd eo = eps_of_fit(measure_warm<OpenCell<double>, OpenCell<double>, double>(co, tw_o, th, &st[0]), ko.cbvac, th);
                const cd eu = eps_of_fit(measure_warm<OpenCell<double>, OpenCell<double>, double>(cu, tw_u, th, &st[1]), ko.cbvac, th);
                const cd ep = eps_of_fit(measure_warm<PbcCell<double>, PbcCell<double>, double>(cp, tw_p, th, &st[2]), kp.kappa, th);
                const cd eB = eps_of_fit(measure_warm<PbcCell<double>, PbcCell<double>, double>(cpB, tw_B, th, &st[3]), kpB.kappa, th);
                const double r_o = rel(eo, et), r_u = rel(eu, et), r_p = rel(ep, et), r_B = rel(eB, et);
                // kernel vs theory in units of the round-off scale B of the pole sum
                upd(worst64, std::abs(eo - et) / B); upd(worst64, std::abs(eu - et) / B); upd(worst64, std::abs(ep - et) / B); upd(worst64, std::abs(eB - et) / B);
                upd(worst64rel, r_o); upd(worst64rel, r_u); upd(worst64rel, r_p); upd(worst64rel, r_B);
                upd(worstKC, rel(eo, eco)); upd(worstKC, rel(eu, eco)); upd(worstKC, rel(ep, ecp)); upd(worstKC, rel(eB, eps_from_pbc_coef(kpB, w, dt)));
                upd(worst_stat, st[0]); upd(worst_stat, st[1]); upd(worst_stat, st[2]); upd(worst_stat, st[3]);
                upd(worst_sc, rel(ep, eo)); upd(worst_sc, rel(eB, eo)); upd(worst_sc, rel(eu, eo));
                if (ko.real_only) {   // FDTD_FORCE_COMPLEX_PATH (6996-7007): the complex branch with all-real poles
                    OpenCoef kc = ko; kc.real_only = 0;
                    OpenCell<double> cc(kc, true), tw_c(kc, true); double sc = 0;
                    const cd ecx = eps_of_fit(measure_warm<OpenCell<double>, OpenCell<double>, double>(cc, tw_c, th, &sc), kc.cbvac, th);
                    upd(worstKC, rel(ecx, eco)); upd(worst_sc, rel(ecx, eo));
                }
                // fp32: warm start from the double twin with the same stored coefficients
                OpenCell<float> co32(ko, true);
                const PbcCoef<double> kp32w = widen(kp32);
                PbcCell<float> cp32(kp32); PbcCell<double> tw_p32(kp32w);
                const cd eo32 = eps_of_fit(measure_warm<OpenCell<float>, OpenCell<double>, float>(co32, tw_o, th, &st[4]), ko.cbvac, th);
                const cd ep32 = eps_of_fit(measure_warm<PbcCell<float>, PbcCell<double>, float>(cp32, tw_p32, th, &st[5]), kp32.kappa, th);
                const cd ep32c = eps_from_pbc_coef(kp32, w, dt);             // analytic of the float coefficients
                const double r_o32 = rel(eo32, et), r_p32 = rel(ep32, ep32c), q_off = rel(ep32c, et);
                upd(worst32o, r_o32); upd(worst32p, r_p32);
                if (id >= cs.dts.size()) upd(worst_q, q_off);
                if (id < cs.dts.size()) dvc[id].push_back(rel(eo, ec));
                std::printf("   %9.2f %8.2e %11.4e %10.3e %9.1e %9.1e %9.1e %9.1e %9.1e %9.1e %9.1e%s\n",
                            2.0 * PI * C0 / w * 1e9, th, std::abs(ec), rel(et, ec), r_o, r_u, pathA ? r_p : NAN, r_B, r_o32, r_p32, q_off,
                            (-eo.imag() > 0.0) ? "" : "  Im(eps_proj) <= 0 !");
                if (!(-eo.imag() > 0.0)) { ++g_fail; std::printf("  FAIL the measured loss has the wrong sign\n"); }
            }
            if (id == 0) {   // cold start (ramp from rest, no steady-state help) at one frequency: same answer
                const double w = cs.w[cs.w.size() / 2], th = w * dt;
                OpenCell<double> cc(ko, true); long used = 0; double ch = 0;
                const cd e = eps_of_fit(measure_cold<OpenCell<double>, double>(cc, th, 4000000, 1e-13, &used, &ch), ko.cbvac, th);
                const double r = rel(e, eps_theory(f, w, dt));
                upd(worst_cold, r);
                std::printf("     cold start at %.2f nm: vs theory %.2e after %ld steps (last window change %.1e)\n", 2.0 * PI * C0 / w * 1e9, r, used, ch);
            }
        }
        // (O) order of eps_d - eps_c from the three halving dt (measured with the open-space fp64 kernel)
        double e[3] = {0, 0, 0};
        for (int i = 0; i < 3; ++i) for (double v : dvc[i]) upd(e[i], v);
        const double p1 = std::log2(e[0] / e[1]), p2 = std::log2(e[1] / e[2]);
        std::printf("  max |eps_d - eps_c|/|eps_c| over the band: %.3e  %.3e  %.3e  -> observed order %.3f  %.3f\n", e[0], e[1], e[2], p1, p2);
        char what[128]; std::snprintf(what, sizeof what, "%s: order of eps_d - eps_c (dt halved twice)", cs.file);
        check(std::fabs(p1 - 2.0) <= 0.1 && std::fabs(p2 - 2.0) <= 0.1, "%.3f", std::min(p1, p2), 0.1, what);
    }

    // Ag near its resonance at the production dt: where does Re eps_d = -2 fall, and how far is that from eps_c?
    {
        CqFile f; cq_load_json((dir + "/Ag_JC1972_5P.json").c_str(), &f);
        auto lam_re = [&](bool disc, double dt, double target) -> double {   // bisection on 330..400 nm (one crossing for JC 5P)
            double lo = 330.0, hi = 420.0;
            auto g = [&](double l) { const double w = 2.0 * PI * C0 / (l * 1e-9); return (disc ? eps_theory(f, w, dt) : eps_c(f, w)).real() - target; };
            if (g(lo) * g(hi) > 0) return (double)NAN;
            for (int i = 0; i < 200; ++i) { const double m = 0.5 * (lo + hi); if (g(lo) * g(m) <= 0) hi = m; else lo = m; }
            return 0.5 * (lo + hi);
        };
        const double dt = 1e-9 / (2.0 * C0);
        const double lc = lam_re(false, dt, -2.0), ld = lam_re(true, dt, -2.0);
        const double w = 2.0 * PI * C0 / (lc * 1e-9);
        const cd ec = eps_c(f, w), ed = eps_theory(f, w, dt);
        std::printf("\nAg_JC1972_5P, open-space production dt %.4e s (dx 1 nm, Courant 0.5): Re eps = -2 (Froehlich, small sphere)\n", dt);
        std::printf("  continuous %.5f nm, discrete %.5f nm, shift %+.2e nm;  at that wavelength eps_c = %.6f%+.6fi, eps_d - eps_c = %.2e%+.2ei (project convention)\n",
                    lc, ld, ld - lc, ec.real(), -ec.imag(), (ed - ec).real(), -(ed - ec).imag());
        std::printf("  relative change of Im eps there: %.2e\n", (-(ed - ec).imag()) / (-ec.imag()));
    }

    std::printf("\nsummary\n");
    check(worstKC <= TOL64, "%.2e", worstKC, TOL64, "fp64 kernels vs analytic eps of their stored coefficients");
    check(worst_tustin <= TOLB, "%.1f", worst_tustin, TOLB, "analytic eps from stored coefficients vs Tustin map [B]");
    check(worst64 <= TOLB, "%.1f", worst64, TOLB, "fp64 kernels (open fused/unfused, PBC A/B) vs Tustin map [B]");
    std::printf("  [info] fp64 kernels vs Tustin map, plain relative difference: max %.2e (largest where |eps| is small)\n", worst64rel);
    check(worst_stat <= TOL64, "%.2e", worst_stat, TOL64, "fp64 warm start is stationary (two windows)");
    check(worst_cold <= TOL_COLD, "%.2e", worst_cold, TOL_COLD, "fp64 cold start (ramp from rest) vs Tustin theory");
    check(worst_sc <= TOL_SCENES, "%.2e", worst_sc, TOL_SCENES, "open space vs PBC (both paths), fp64");
    check(worst32o <= TOL32, "%.2e", worst32o, TOL32, "open space fp32 storage vs Tustin theory");
    check(worst32p <= TOL32, "%.2e", worst32p, TOL32, "PBC fp32 vs analytic eps of its float coefficients");
    check(worst_e2 <= 1e-14, "%.2e", worst_e2, 1e-14, "volume monitor eps'' (dispersion_loss.hpp) vs JSON formula");
    check(worst_e2d <= 1e-14, "%.2e", worst_e2d, 1e-14, "  ... and vs the single-pole Drude formula (drude files)");
    std::printf("  [info] (both in units of the size of the pole terms: the Drude pair cancels to ~(gamma/w)^2 of them)\n");
    std::printf("  [info] PBC fp32 coefficient quantisation at production dt, max |eps_d(float coef) - eps_d|/|eps_d| = %.2e\n", worst_q);
    std::printf("%d checks, %d failed\n", g_n, g_fail);
    std::printf(g_fail ? "ADE unit test FAILED\n" : "ADE unit test passed\n");
    return g_fail ? 1 : 0;
}
