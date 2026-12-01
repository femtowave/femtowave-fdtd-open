#pragma once
// =============================================================================
// Precision layers. The three types must stay separate.
//
//   real_t   field storage and in-kernel arithmetic    float in the production profile (-DFDTD_USE_FLOAT)
//   acc_t    DFT accumulators                          always wider than real_t
//   coeff_t  host-side coefficient derivation          ALWAYS double, independent of real_t
//
// Why coeff_t is pinned to double
//
// Deriving the coefficients in float causes catastrophic cancellation, e.g. in the PLRC chi0:
//
//     chi0 = K * (x - (1 - exp(-x)));      // x = gamma*dt = 8.339102e-05
//                                          // 8.339102e-5 - 8.338755e-5 = 3.5e-9: 4.4 digits lost
//     fp64 relative error 1.2e-09
//     fp32 relative error 1.87e-01   <- 18.7 % wrong
//
// `expm1` does not help here: x and expm1(-x) have the same magnitude, so their sum cancels just the same; a series
// expansion is needed. Coefficients are computed once, so deriving them in double costs nothing.
//
// Two companion rules for fp32 fields:
//   1. For a coefficient very close to 1, store its difference from 1 and write the update in increment form:
//        ca = 0.9999617  -> store (1-ca)             float error 3.32e-04 -> 4.63e-08
//        Cret            -> store -expm1(-gamma*dt)              7.78e-06 -> 1.52e-08
//   2. Derive coefficients on the host in coeff_t and narrow to real_t only as the very last step.
//      Error ranking: direct fp32 1.87e-1 > expm1 2.8e-4 > series 2.0e-7 > double derivation, narrowed last 3.18e-8
//
// Why the DFT accumulator is a separate layer
//
// After 150,000 steps, relative to an fp64 running DFT:
//   fp32 fields + fp32 accumulator   relative error 1.056e-04   <- eats most of the error budget, silently
//   fp32 fields + fp64 accumulator   relative error 2.309e-09
// The fp64 accumulator gives no speed-up by itself, because accumulator traffic dominates. A chunked GEMM DFT
// accumulates in fp32 only over T (=256) steps and adds each chunk into fp64, which keeps the error small.
// =============================================================================

#include <thrust/complex.h>

namespace fdtd {

// ---- fields and in-kernel arithmetic -------------------------------------------
// Selected at compile time with -DFDTD_USE_FLOAT (float); the default is double.
// Check: the PLRC coefficients printed on the host must be identical in the float and double builds, because the
// coefficient derivation must not depend on real_t. A difference means the layers leak.
#ifdef FDTD_USE_FLOAT
using real_t = float;
#else
using real_t = double;
#endif

// ---- DFT accumulators -----------------------------------------------------------
// Always wider than real_t: stays double when real_t is float.
using acc_t = double;

// ---- host-side coefficient derivation -------------------------------------------
// Always double. Do not change it along with real_t.
using coeff_t = double;

using creal_t = thrust::complex<real_t>;
using cacc_t  = thrust::complex<acc_t>;

}  // namespace fdtd

// Compatibility alias: much of the code still uses cdouble; new code should use fdtd::creal_t / fdtd::cacc_t.
using cdouble = thrust::complex<double>;
