#pragma once

#include <cmath>
#include <cstddef>
#include <stdexcept>

#ifndef FDTD_CQ_MAXP
#define FDTD_CQ_MAXP 8
#endif

#if defined(__CUDACC__)
#define FDTD_CCPR_INLINE __host__ __device__ __forceinline__
#else
#define FDTD_CCPR_INLINE inline
#endif

namespace fdtd {
namespace ccpr {

// Poles and residues use the project convention (positive Im(eps) for loss).
// a and c are in rad/s, dt in seconds, and eps_inf is relative permittivity.
struct Poles {
    int np = 0;
    double eps_inf = 0.0;
    double ar[FDTD_CQ_MAXP] = {}, ai[FDTD_CQ_MAXP] = {};
    double cr[FDTD_CQ_MAXP] = {}, ci[FDTD_CQ_MAXP] = {};
};

inline Poles drude_poles(double eps_inf, double wp, double gamma) {
    Poles p;
    p.np = 2;
    p.eps_inf = eps_inf;
    p.ar[0] = -gamma;
    p.cr[0] = -(wp * wp) / (2.0 * gamma);
    p.cr[1] = -p.cr[0];
    return p;
}

// Centered-Q coefficients used by open space. This form keeps the a = 0 pole.
struct CenteredCoefficients {
    int np = 0;
    bool real_only = true;
    double eps_inf = 0.0, denE = 0.0, inv_denE = 0.0, cbvac = 0.0;
    double beta_re_sum = 0.0;
    double ar[FDTD_CQ_MAXP] = {}, ai[FDTD_CQ_MAXP] = {};
    double br[FDTD_CQ_MAXP] = {}, bi[FDTD_CQ_MAXP] = {};
};

// eps_background is relative permittivity and eps0 is in F/m.
inline CenteredCoefficients centered_coefficients(const Poles& p, double dt, double eps0,
                                                  double eps_background = 1.0) {
    if (p.np <= 0 || p.np > FDTD_CQ_MAXP) throw std::runtime_error("CCPR: invalid pole count");
    CenteredCoefficients k;
    k.np = p.np;
    k.eps_inf = p.eps_inf;
    k.cbvac = dt / (eps0 * eps_background);
    for (int m = 0; m < p.np; ++m) {
        const double dr = 1.0 - 0.5 * p.ar[m] * dt, di = -0.5 * p.ai[m] * dt;
        const double nr = 1.0 + 0.5 * p.ar[m] * dt, ni =  0.5 * p.ai[m] * dt;
        const double d2 = dr * dr + di * di;
        k.ar[m] = (nr * dr + ni * di) / d2;
        k.ai[m] = (ni * dr - nr * di) / d2;
        const double br = 0.5 * p.cr[m] * dt, bi = 0.5 * p.ci[m] * dt;
        k.br[m] = (br * dr + bi * di) / d2;
        k.bi[m] = (bi * dr - br * di) / d2;
        k.beta_re_sum += k.br[m];
        const double am = std::sqrt(k.ar[m] * k.ar[m] + k.ai[m] * k.ai[m]);
        if (!(am <= 1.0 + 1.0e-12)) throw std::runtime_error("CCPR: |alpha| > 1 (pole not passive)");
        if (k.ai[m] != 0.0 || k.bi[m] != 0.0) k.real_only = false;
    }
    k.denE = k.eps_inf + 2.0 * k.beta_re_sum;
    if (!(k.denE > 0.0)) throw std::runtime_error("CCPR: denE <= 0");
    k.inv_denE = 1.0 / k.denE;
    return k;
}

template<class R = double> struct PqCoefficients {
    int np = 0;
    bool real_only = true;
    R ca = 0, cb = 0, cc = 0;
    R crec[FDTD_CQ_MAXP] = {}, ai[FDTD_CQ_MAXP] = {};
    R dxi[FDTD_CQ_MAXP] = {}, dchi[FDTD_CQ_MAXP] = {};
    R gi[FDTD_CQ_MAXP] = {}, gi2[FDTD_CQ_MAXP] = {};
};

template<class R = double>
inline PqCoefficients<R> pq_coefficients(const Poles& p, double dt, double eps0) {
    const auto q = centered_coefficients(p, dt, eps0);
    PqCoefficients<R> k;
    k.ca = R((q.eps_inf - 2.0 * q.beta_re_sum) / q.denE);
    k.cb = R((dt / eps0) / q.denE);
    k.cc = R(q.inv_denE);
    for (int m = 0; m < p.np; ++m) {
        // With a = 0, alpha = 1 and g = 0. Beta still enters the E solve.
        if (p.ar[m] == 0.0 && p.ai[m] == 0.0) continue;
        const double ar = q.ar[m], ai = q.ai[m], br = q.br[m], bi = q.bi[m];
        const double omr = 1.0 - ar, omi = -ai;
        const double gr = 2.0 * (omr * br - omi * bi);
        const double gi = 2.0 * (omr * bi + omi * br);
        const int j = k.np++;
        k.crec[j] = R(ar);
        k.ai[j] = R(ai);
        k.dxi[j] = R(gr);
        k.dchi[j] = R(2.0 * gr);
        k.gi[j] = R(gi);
        k.gi2[j] = R(2.0 * gi);
        if (ai != 0.0 || bi != 0.0) k.real_only = false;
    }
    if (k.np == 0) throw std::runtime_error("CCPR: no effective pole (only a = 0 poles)");
    return k;
}

// Each field quadrature carries its own real and imaginary pole histories.
template<class R> struct FieldPair { R re, im; };

namespace detail {
template<class R>
FDTD_CCPR_INLINE void pq_pole(const PqCoefficients<R>& k, int m, R e_old, R e_new,
                              R& pr, R* pi) {
    const R old_pr = pr;
    const R next_pr = k.crec[m] * old_pr + (k.dchi[m] - k.dxi[m]) * e_new + k.dxi[m] * e_old;
    if (pi) {
        pr = next_pr - k.ai[m] * *pi;
        *pi = k.ai[m] * old_pr + k.crec[m] * *pi + (k.gi2[m] - k.gi[m]) * e_new + k.gi[m] * e_old;
    } else {
        pr = next_pr;
    }
}

template<class R>
FDTD_CCPR_INLINE void pq_pole(const PqCoefficients<R>& k, int m, FieldPair<R> e_old,
                              FieldPair<R> e_new, FieldPair<R>& pr, FieldPair<R>* pi) {
    pq_pole(k, m, e_old.re, e_new.re, pr.re, pi ? &pi->re : nullptr);
    pq_pole(k, m, e_old.im, e_new.im, pr.im, pi ? &pi->im : nullptr);
}

template<class R>
FDTD_CCPR_INLINE void centered_pole(const CenteredCoefficients& k, int m, R e_old, R e_new,
                                    R& qr, R* qi) {
    const double esum = double(e_old) + double(e_new);
    if (qi) {
        const double old_qr = qr, old_qi = *qi;
        qr = k.ar[m] * old_qr - k.ai[m] * old_qi + k.br[m] * esum;
        *qi = k.ar[m] * old_qi + k.ai[m] * old_qr + k.bi[m] * esum;
    } else {
        qr = k.ar[m] * qr + k.br[m] * esum;
    }
}

template<class R>
FDTD_CCPR_INLINE void centered_pole(const CenteredCoefficients& k, int m, FieldPair<R> e_old,
                                    FieldPair<R> e_new, FieldPair<R>& qr, FieldPair<R>* qi) {
    centered_pole(k, m, e_old.re, e_new.re, qr.re, qi ? &qi->re : nullptr);
    centered_pole(k, m, e_old.im, e_new.im, qr.im, qi ? &qi->im : nullptr);
}
}  // namespace detail

// Advance after E has been updated. Pole 0's real history uses p0, and all
// other histories are pole-major with stride n. pim is unused for real poles.
template<class Field, class R>
FDTD_CCPR_INLINE void pq_update(const PqCoefficients<R>& k, std::size_t id, Field e_old, Field e_new,
                                Field* p0, Field* pre, Field* pim, std::size_t n) {
    for (int m = 0; m < k.np; ++m) {
        Field& pr = m == 0 ? p0[id] : pre[std::size_t(m - 1) * n + id];
        Field* pi = k.real_only ? nullptr : &pim[std::size_t(m) * n + id];
        detail::pq_pole(k, m, e_old, e_new, pr, pi);
    }
}

// Open-space history, including a = 0. Both arrays are pole-major.
template<class Field>
FDTD_CCPR_INLINE void centered_update(const CenteredCoefficients& k, std::size_t id, Field e_old,
                                      Field e_new, Field* qre, Field* qim, std::size_t n) {
    for (int m = 0; m < k.np; ++m) {
        const auto qid = std::size_t(m) * n + id;
        Field* qi = k.real_only ? nullptr : &qim[qid];
        detail::centered_pole(k, m, e_old, e_new, qre[qid], qi);
    }
}

}  // namespace ccpr
}  // namespace fdtd

#undef FDTD_CCPR_INLINE
