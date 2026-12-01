// dft_openspace_math.cpp -- host-only test of the open-space DFT monitor arithmetic (item B4). No GPU, no CUDA.
//
// The formulas below are re-typed from src/scene_openspace.cu (line numbers as of this commit); the test does not
// include that file. What is mirrored:
//   frequency table   wave_i = 300 nm + (i-1) 600 nm / (nfreq-1), omega = 2 pi c / wave               :6435-6436
//                     pi = 3.14159265358979, c = 2.99792458e8 (coeff_t)                                  :6771-6772
//   dt                dx / (2 c) (Courant 0.5, dx = 1 nm default)                                        :7135
//   phase table       phase = (1, 0), wstep = (cos(-omega dt), sin(-omega dt)), both cacc_t = complex<double> :6438-6439
//                     cacc_t is thrust::complex<acc_t>, acc_t = double in EVERY build                    src/precision.hpp:53,60
//   running DFT       each step n: phase *= wstep (k_phase_step), then acc += sample * phase           :1841-1853, :1956-1988
//                     sample = real_t field value (0.5*(Ha+Hb) for H), promoted to double
//   chunked DFT       chunk start (pos == 0): ph0 = phase BEFORE this step's k_phase_step               :3901-3908, :3892-3897
//                     gather: S[(n-1) % T] = (c32_t) sample                                              :3696, :3702-3707
//                     after each step: if (++pos == T) flush(); finalize() flushes the partial chunk      :3898, :3940-3945
//                     flush(len): W[t] = ph0 * wstep^(t+1) built in double (same recurrence),            :3642-3660
//                     narrowed to c32_t (k_c32_d2c), C = W * S^T by cublas{S,D}gemm in c32_t,             :3663-3664, :3850-3868, :3880-3886
//                     acc += (double) C (k_scatter_*)                                                    :3375-3412
//                     c32_t = float with -DFDTD_C32_FP32 (production), double otherwise                  :3636-3640
//                     rerun resume: pos = (n_start - 1) % T, S and ph0 are in the snapshot registry      :7602-7605, :7524-7525
//   half-step         H accumulators *= exp(+i s omega' dt / 2), s = FDTD_HALFSTEP_PHASE (default 1),    :5535-5612, :5570-5577
//                     omega' recomputed from lambda_nm (= wave * 1e9)                                     :5597-5599, :6437
//                     (the QSCA2 outer box applies the same factor itself: :2800-2830)
// What is NOT mirrored: the GPU's own summation order and FMA contraction inside cuBLAS (modelled here as one
// sequential fused multiply-add chain per output, the usual GEMM inner loop), so the fp32 chunked levels below are a
// host model of the device arithmetic, not a bit-exact replay.
//
// Checks (exit 0 all pass, 1 any fail). The tolerances belong to this test only (they are not an existing gate); each is
// a few times the level measured when the test was written (first run: fp64 chunk-run <= 3e-14, fp32 chunk-run
// <= 1.1e-6 (dc+sine, N 1e5, T 1024), run-direct <= 3.1e-12, fp64 drift 5.5e-12 at 1e5 steps):
//   A  running vs chunked vs a direct long-double DFT, three signals, T = 256 / 1024, N not a multiple of T
//   B  partial last chunk: included -> agrees; dropped / BUG_SHIFT / BUG_SLOT / resume at pos 0 -> must disagree
//   C  phase-recursion drift over 1e5 steps: fp64 (what the open-space scene runs) and fp32 (what the PBC scene ran)
//   D  half-step correction: E at t_n, H at t_n - dt/2, travelling wave -> E / (eta H) has phase 0 after correction
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <string>

template <class F> struct cx { F re, im; };
using cd = cx<double>;
using cf = cx<float>;
// thrust::complex operator*: (a.re b.re - a.im b.im, a.re b.im + a.im b.re)
template <class F> static inline cx<F> mul(cx<F> a, cx<F> b) { return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re}; }

static const double PI_CODE = 3.14159265358979;   // scene_openspace.cu:6771
static const double C0 = 2.99792458e8;            // scene_openspace.cu:6772
static const double DX = 1.0e-9;                  // config.hpp: dy_nm default 1.0
static const double DT = DX / (2.0 * C0);         // scene_openspace.cu:7135
static const int NF = 50;

struct Table { std::vector<double> omega, lambda_nm; std::vector<cd> wstep; };
static Table make_table() {
    Table t;
    for (int i = 1; i <= NF; ++i) {
        const double wave = 300.0e-9 + (double)(i - 1) * 600.0e-9 / (double)(NF - 1);
        const double om = 2.0 * PI_CODE * C0 / wave;
        t.omega.push_back(om);
        t.lambda_nm.push_back(wave * 1.0e9);
        t.wstep.push_back({std::cos(-om * DT), std::sin(-om * DT)});
    }
    return t;
}

// ---- signals (stored in real_t R, as the fields are) -------------------------------------------------------------
template <class R> static std::vector<R> signal(const std::string& kind, int N) {
    std::vector<R> s(N + 1, R(0));   // 1-based: s[n] is the sample accumulated at step n
    const double w0 = 2.0 * PI_CODE * C0 / 437.3e-9;          // between table frequencies (a non-bin frequency)
    const double wc = 2.0 * PI_CODE * C0 / 500.0e-9;
    for (int n = 1; n <= N; ++n) {
        const double t = n * DT;
        double v = 0;
        if (kind == "sine") v = std::sin(w0 * t + 0.3);
        else if (kind == "dc+sine") v = 0.7 + 0.3 * std::sin(w0 * t + 0.3);
        else if (kind == "pulse") { const double a = (n - N / 4.0) / (N / 20.0); v = std::exp(-a * a) * std::sin(wc * t); }
        s[n] = (R)v;
    }
    return s;
}

// ---- direct DFT: closed-form phase exp(-i omega n dt), long double --------------------------------------------------
template <class R> static std::vector<cd> direct(const Table& tb, const std::vector<R>& s) {
    std::vector<cd> X(NF);
    for (int f = 0; f < NF; ++f) {
        long double re = 0, im = 0; const long double wdt = (long double)tb.omega[f] * (long double)DT;
        for (size_t n = 1; n < s.size(); ++n) { const long double a = wdt * (long double)n; re += s[n] * cosl(a); im -= s[n] * sinl(a); }
        X[f] = {(double)re, (double)im};
    }
    return X;
}

// ---- running DFT (k_phase_step + k_accum_*): phase and accumulator in double in every build -------------------------
template <class R> static std::vector<cd> running(const Table& tb, const std::vector<R>& s) {
    std::vector<cd> X(NF, {0, 0}), ph(NF, {1.0, 0.0});
    for (size_t n = 1; n < s.size(); ++n)
        for (int f = 0; f < NF; ++f) {
            ph[f] = mul(ph[f], tb.wstep[f]);
            const double v = (double)s[n];
            X[f].re += v * ph[f].re; X[f].im += v * ph[f].im;
        }
    return X;
}

// ---- chunked DFT (ChunkedGemmFluxBox) -------------------------------------------------------------------------------
enum Bug { NONE, DROP_PARTIAL, SHIFT, SLOT, RESUME_POS0 };
template <class CT, class R>
static std::vector<cd> chunked(const Table& tb, const std::vector<R>& s, int T, Bug bug = NONE, int resume_at = 0) {
    const int N = (int)s.size() - 1;
    std::vector<cd> X(NF, {0, 0}), ph(NF, {1.0, 0.0}), ph0(NF);
    std::vector<CT> S(T, CT(0));
    std::vector<double> Wr((size_t)T * NF, 0.0), Wi((size_t)T * NF, 0.0);   // persists across flushes, as on the device
    int pos = 0;
    auto flush = [&](int len) {
        if (len == 0) return;
        for (int f = 0; f < NF; ++f) {                                        // k_c32_buildW
            cd p = ph0[f];
            for (int t = 0; t < len; ++t) {
                p = mul(p, tb.wstep[f]);
                const int ts = (bug == SHIFT) ? (t > 0 ? t - 1 : 0) : t;
                Wr[(size_t)ts * NF + f] = p.re; Wi[(size_t)ts * NF + f] = p.im;
            }
        }
        for (int f = 0; f < NF; ++f) {                                        // k_c32_d2c + GEMM (k = len) + scatter
            CT cr = 0, ci = 0;
            for (int t = 0; t < len; ++t) {
                const CT wr = (CT)Wr[(size_t)t * NF + f], wi = (CT)Wi[(size_t)t * NF + f];
                cr = std::fma(wr, S[t], cr); ci = std::fma(wi, S[t], ci);
            }
            X[f].re += (double)cr; X[f].im += (double)ci;
        }
        pos = 0;
    };
    for (int n = 1; n <= N; ++n) {
        if (resume_at && n == resume_at) pos = (bug == RESUME_POS0) ? 0 : (n - 1) % T;   // :7604 (S, ph0 restored)
        if (pos == 0) ph0 = ph;                                              // chunk start, before k_phase_step
        for (int f = 0; f < NF; ++f) ph[f] = mul(ph[f], tb.wstep[f]);         // k_phase_step
        const int slot = (bug == SLOT) ? (n % T) : ((n - 1) % T);
        S[slot] = (CT)s[n];                                                  // k_gather_all348
        if (++pos == T) flush(T);
    }
    if (bug != DROP_PARTIAL) flush(pos);                                     // finalize()
    return X;
}

static double maxabs(const std::vector<cd>& a) { double m = 0; for (auto& z : a) m = std::max(m, std::hypot(z.re, z.im)); return m; }
static double rel(const std::vector<cd>& a, const std::vector<cd>& b, const std::vector<cd>& ref) {
    double m = 0; for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::hypot(a[i].re - b[i].re, a[i].im - b[i].im));
    return m / maxabs(ref);
}

static int nfail = 0;
static void judge(const char* what, double v, double tol, bool must_exceed = false) {
    const bool ok = must_exceed ? (v > tol) : (v <= tol);
    std::printf("  [%s] %-58s %.3e  (%s %.1e)\n", ok ? "OK  " : "FAIL", what, v, must_exceed ? "must exceed" : "tol", tol);
    if (!ok) ++nfail;
}

int main() {
    const Table tb = make_table();
    std::printf("open-space DFT monitor arithmetic, host model; nfreq %d, dt %.6e s, omega*dt %.4e..%.4e rad/step\n",
                NF, DT, tb.omega[NF - 1] * DT, tb.omega[0] * DT);

    std::printf("\n[A] running vs chunked vs direct long-double DFT (relative to max|X_direct|)\n");
    std::printf("    %-8s %6s %5s  %-5s %11s %11s %11s\n", "signal", "N", "T", "prec", "run-direct", "chunk-run", "chunk-direct");
    for (const char* kind : {"sine", "dc+sine", "pulse"})
        for (int N : {30000, 100000})
            for (int T : {256, 1024}) {
                {   // fp64 build: real_t = double, c32_t = double (DGEMM)
                    auto s = signal<double>(kind, N); auto D = direct(tb, s); auto B = running(tb, s); auto C = chunked<double>(tb, s, T);
                    const double e1 = rel(B, D, D), e2 = rel(C, B, D), e3 = rel(C, D, D);
                    std::printf("    %-8s %6d %5d  %-5s %11.3e %11.3e %11.3e\n", kind, N, T, "fp64", e1, e2, e3);
                    if (e1 > 1e-11 || e2 > 1e-13 || e3 > 1e-11) { std::printf("      ^ FAIL (tol run-direct 1e-11, chunk-run 1e-13)\n"); ++nfail; }
                }
                {   // production fp32 build: real_t = float, c32_t = float (SGEMM); running keeps double phase / accumulators
                    auto s = signal<float>(kind, N); auto D = direct(tb, s); auto B = running(tb, s); auto C = chunked<float>(tb, s, T);
                    const double e1 = rel(B, D, D), e2 = rel(C, B, D), e3 = rel(C, D, D);
                    std::printf("    %-8s %6d %5d  %-5s %11.3e %11.3e %11.3e\n", kind, N, T, "fp32", e1, e2, e3);
                    if (e1 > 1e-11 || e2 > 4e-6 || e3 > 4e-6) { std::printf("      ^ FAIL (tol run-direct 1e-11, chunk-run 4e-6)\n"); ++nfail; }
                }
            }

    std::printf("\n[B] partial last chunk and the reverse-test hooks (sine, N = 30000 = 117*256 + 48, T = 256, fp64)\n");
    {
        auto s = signal<double>("sine", 30000); auto D = direct(tb, s); auto B = running(tb, s);
        judge("chunked, partial chunk flushed at finalize", rel(chunked<double>(tb, s, 256), B, D), 1e-13);
        judge("N < T (only a partial chunk: N = 200, T = 256)", [&] { auto s2 = signal<double>("sine", 200); auto D2 = direct(tb, s2);
              return rel(chunked<double>(tb, s2, 256), running(tb, s2), D2); }(), 1e-13);
        judge("N = 117*256 exactly (no partial chunk)", [&] { auto s2 = signal<double>("sine", 117 * 256); auto D2 = direct(tb, s2);
              return rel(chunked<double>(tb, s2, 256), running(tb, s2), D2); }(), 1e-13);
        judge("resume inside a chunk (rerun at n = 12345, pos = (n-1) % T)", rel(chunked<double>(tb, s, 256, NONE, 12345), B, D), 1e-13);
        judge("TOOTH partial chunk dropped", rel(chunked<double>(tb, s, 256, DROP_PARTIAL), B, D), 1e-4, true);
        judge("TOOTH BUG_SHIFT (W time index shifted)", rel(chunked<double>(tb, s, 256, SHIFT), B, D), 1e-4, true);
        judge("TOOTH BUG_SLOT (slot n % T)", rel(chunked<double>(tb, s, 256, SLOT), B, D), 1e-4, true);
        judge("TOOTH BUG_POS0 (resume with pos = 0)", rel(chunked<double>(tb, s, 256, RESUME_POS0, 12345), B, D), 1e-4, true);
    }

    std::printf("\n[C] phase recursion phase *= wstep, 1e5 steps; error vs exp(-i omega n dt) (long double), max over %d freqs\n", NF);
    {
        const int NS = 100000;
        double e64[3] = {0, 0, 0}, e32[3] = {0, 0, 0}, m64 = 0, m32 = 0, eW = 0;
        const int at[3] = {40000, 60000, 100000};
        for (int f = 0; f < NF; ++f) {
            cd p = {1, 0}; cf q = {1.f, 0.f};
            const cf w32 = {(float)std::cos(-tb.omega[f] * DT), (float)std::sin(-tb.omega[f] * DT)};
            const long double wdt = (long double)tb.omega[f] * (long double)DT;
            for (int n = 1; n <= NS; ++n) {
                p = mul(p, tb.wstep[f]); q = mul(q, w32);
                const long double a = wdt * n; const double er = (double)cosl(a), ei = -(double)sinl(a);
                // chunked production path: W entries are the double recurrence narrowed to float (never a float recurrence)
                eW = std::max(eW, std::hypot((double)(float)p.re - er, (double)(float)p.im - ei));
                for (int k = 0; k < 3; ++k) if (n == at[k]) {
                    e64[k] = std::max(e64[k], std::hypot(p.re - er, p.im - ei));
                    e32[k] = std::max(e32[k], std::hypot((double)q.re - er, (double)q.im - ei));
                }
            }
            m64 = std::max(m64, std::fabs(std::hypot(p.re, p.im) - 1.0));
            m32 = std::max(m32, std::fabs(std::hypot((double)q.re, (double)q.im) - 1.0));
        }
        std::printf("    fp64 recursion (open-space running + chunked W build): |err| %.3e / %.3e / %.3e at n = 4e4 / 6e4 / 1e5,  ||phase|-1| %.3e\n",
                    e64[0], e64[1], e64[2], m64);
        std::printf("    fp32 recursion (NOT used by the open-space scene):     |err| %.3e / %.3e / %.3e at n = 4e4 / 6e4 / 1e5,  ||phase|-1| %.3e\n",
                    e32[0], e32[1], e32[2], m32);
        std::printf("    fp32 W entries of the chunked path (fp64 recursion narrowed per entry): max |err| over all 1e5 steps %.3e\n", eW);
        judge("fp64 phase recursion error at n = 1e5", e64[2], 1e-11);
        judge("chunked fp32 W entries, max error over 1e5 steps", eW, 1e-7);
        judge("TOOTH fp32 recursion drifts (the PBC failure mode) at n = 4e4", e32[0], 1e-4, true);
    }

    std::printf("\n[D] half-step correction: E at t_n, H at t_n - dt/2 (Engine::step order), same phase table\n");
    {
        const int N = 20000; const double eta = 376.73;
        const double wc = 2.0 * PI_CODE * C0 / 500.0e-9;
        auto g = [&](double t) { const double a = (t - N / 2.0 * DT) / (N / 12.0 * DT); return std::exp(-a * a) * std::sin(wc * t); };
        for (double delay_steps : {0.0, 3.3}) {   // 0: travelling wave (E, H in phase); 3.3: H delayed by 3.3 dt (reactive part)
            std::vector<double> e(N + 1), h(N + 1);
            for (int n = 1; n <= N; ++n) { e[n] = g(n * DT); h[n] = g((n - 0.5 - delay_steps) * DT) / eta; }
            auto E = running(tb, e); auto H = running(tb, h); auto Hc = chunked<float>(tb, std::vector<float>(h.begin(), h.end()), 1024);
            double un = 0, co = 0, rv = 0, cc = 0, mag = 0, raw = 0;
            for (int f = 0; f < NF; ++f) {
                const double w = 2.0 * PI_CODE * C0 / (tb.lambda_nm[f] * 1.0e-9);   // omega recomputed from lambda_nm (:5597)
                auto corr = [&](cd z, double s_hs) { const double th = 0.5 * s_hs * w * DT; return mul(z, cd{std::cos(th), std::sin(th)}); };
                auto arg = [&](cd a, cd b) {   // arg(a / (eta b)) minus the physical phase omega * delay * dt
                    return std::remainder(std::atan2(a.im * b.re - a.re * b.im, a.re * b.re + a.im * b.im) - w * delay_steps * DT, 2 * PI_CODE); };
                const double half = 0.5 * w * DT;
                raw = std::max(raw, std::fabs(arg(E[f], H[f])));
                un = std::max(un, std::fabs(arg(E[f], H[f]) - half));        // uncorrected: offset is exactly +omega dt/2
                co = std::max(co, std::fabs(arg(E[f], corr(H[f], 1.0))));    // s = 1 (default): no offset
                rv = std::max(rv, std::fabs(arg(E[f], corr(H[f], -1.0)) - 2 * half));   // s = -1: offset doubles
                const cd hc1 = corr(Hc[f], 1.0), h1 = corr(H[f], 1.0);
                cc = std::max(cc, std::hypot(hc1.re - h1.re, hc1.im - h1.im) / maxabs(H));   // relative to max|H| as in [A]
                if (delay_steps == 0.0) { const cd q = corr(H[f], 1.0); mag = std::max(mag, std::fabs(std::hypot(E[f].re, E[f].im) / (eta * std::hypot(q.re, q.im)) - 1.0)); }
            }
            std::printf("    H delay %.1f dt: omega dt/2 = %.3e..%.3e rad\n", delay_steps, 0.5 * tb.omega[NF - 1] * DT, 0.5 * tb.omega[0] * DT);
            judge("TOOTH uncorrected E/H phase offset is visible", raw, 1e-4, true);
            judge("uncorrected phase offset - omega dt/2", un, 1e-9);
            judge("corrected (s = 1) residual phase", co, 1e-9);
            judge("s = -1 offset - omega dt (the offset doubles)", rv, 1e-9);
            judge("corrected H, chunked fp32 (T = 1024) vs running, / max|H|", cc, 4e-6);
            if (delay_steps == 0.0) judge("travelling wave |E| / (eta |H|) - 1 after correction", mag, 1e-9);
        }
    }
    std::printf("\n%s (%d failed)\n", nfail ? "FAIL" : "PASS", nfail);
    return nfail ? 1 : 0;
}
