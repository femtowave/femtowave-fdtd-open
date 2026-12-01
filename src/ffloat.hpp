#pragma once
// =============================================================================
// Error-free transformations and float-float arithmetic (two fp32 values carry about 48 significand bits).
// Purpose: arithmetic of near-double accuracy on the fp32 units, for cards whose fp64 unit runs at 1/64 of fp32
// (RTX 30xx). Measured on the RTX 3060, the open-space kernels are not mainly fp64-bound: moving the fp64 parts of
// the E update to fp32 gained 8-10 % (run 42447918531; docs/auto_path.md section 5b in PR #92), so float-float is not
// needed for speed there. Nothing in the solver uses this header; it is the library and its host checks
// (tests/host/test_ffloat.cpp, run by cpu_checks.sh).
//
// Every operation is written with explicitly rounded steps: on the device the _rn intrinsics, which the compiler does
// not reassociate or contract even under --use_fast_math; on the host plain float operations, which need a build
// without -ffast-math and with -ffp-contract=off (the host check is built that way). A contracted or reassociated
// step silently destroys the exactness of TwoSum / TwoProd.
// Flush to zero: --use_fast_math implies -ftz=true (PTX add.rn.ftz.f32 etc.). The transformations stay exact as long
// as no input, result or error term is subnormal (|x| < 2^-126); with ftz a subnormal error term is flushed, which adds
// an absolute error of at most 2^-126 per operation. Field values of order 1 are far from that range.
//
//   two_sum(a, b)      s + e == a + b exactly                       (Knuth; 6 operations)
//   fast_two_sum(a, b) s + e == a + b exactly when |a| >= |b|        (Dekker; 3 operations)
//   two_prod(a, b)     p + e == a * b exactly                        (one FMA; 2 operations)
//   ff_add             accurate float-float sum (two TwoSums; Hida, Li, Bailey "ieee add")
//   ff_add_sloppy      cheaper sum, weaker bound under cancellation
//   ff_mul, ff_mul_f   float-float times float-float / times float
//   ff_from_double     split a double: hi = (float)x, lo = (float)(x - hi) (host side, for coefficients)
//   ff_to_float        hi + lo rounded once (the value written back to an fp32 field)
// =============================================================================
#include <cmath>

#if defined(__CUDACC__)
#define FF_HD __host__ __device__ __forceinline__
#else
#define FF_HD inline
#endif

namespace fdtd {
namespace ffl {

struct ff { float hi, lo; };

FF_HD float add_rn(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fadd_rn(a, b);
#else
    return a + b;
#endif
}
FF_HD float sub_rn(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fsub_rn(a, b);
#else
    return a - b;
#endif
}
FF_HD float mul_rn(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fmul_rn(a, b);
#else
    return a * b;
#endif
}
FF_HD float fma_rn(float a, float b, float c) {
#if defined(__CUDA_ARCH__)
    return __fmaf_rn(a, b, c);
#else
    return std::fma(a, b, c);
#endif
}

FF_HD void two_sum(float a, float b, float& s, float& e) {
    s = add_rn(a, b);
#ifdef FF_BUG_TWOSUM   // reverse-test hook: drop the error term (the exactness check must fail)
    e = 0.0f; (void)b;
#else
    const float bb = sub_rn(s, a);
    e = add_rn(sub_rn(a, sub_rn(s, bb)), sub_rn(b, bb));
#endif
}
FF_HD void fast_two_sum(float a, float b, float& s, float& e) {
    s = add_rn(a, b);
    e = sub_rn(b, sub_rn(s, a));
}
FF_HD void two_prod(float a, float b, float& p, float& e) {
    p = mul_rn(a, b);
    e = fma_rn(a, b, -p);
}

FF_HD ff ff_add(ff a, ff b) {
    float s1, s2, t1, t2;
    two_sum(a.hi, b.hi, s1, s2);
    two_sum(a.lo, b.lo, t1, t2);
    s2 = add_rn(s2, t1);
    fast_two_sum(s1, s2, s1, s2);
    s2 = add_rn(s2, t2);
    ff r; fast_two_sum(s1, s2, r.hi, r.lo); return r;
}
FF_HD ff ff_add_sloppy(ff a, ff b) {
    float s, e;
    two_sum(a.hi, b.hi, s, e);
    e = add_rn(e, add_rn(a.lo, b.lo));
    ff r; fast_two_sum(s, e, r.hi, r.lo); return r;
}
FF_HD ff ff_mul(ff a, ff b) {
    float p, e;
    two_prod(a.hi, b.hi, p, e);
    e = fma_rn(a.hi, b.lo, e);
    e = fma_rn(a.lo, b.hi, e);
    ff r; fast_two_sum(p, e, r.hi, r.lo); return r;
}
FF_HD ff ff_mul_f(ff a, float b) {
    float p, e;
    two_prod(a.hi, b, p, e);
    e = fma_rn(a.lo, b, e);
    ff r; fast_two_sum(p, e, r.hi, r.lo); return r;
}
FF_HD float ff_to_float(ff a) { return add_rn(a.hi, a.lo); }
inline ff ff_from_double(double x) { const float h = (float)x; return ff{h, (float)(x - (double)h)}; }
inline double ff_to_double(ff a) { return (double)a.hi + (double)a.lo; }

}  // namespace ffl
}  // namespace fdtd
