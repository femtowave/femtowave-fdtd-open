// Device compile check of src/ffloat.hpp (geom_checks.sh): built with --use_fast_math, PTX only. The PTX must carry
// the explicitly rounded instructions (add.rn.f32 / sub.rn.f32 / mul.rn.f32 / fma.rn.f32) that fast math cannot
// contract or reassociate; geom_checks.sh greps for them.
#include "ffloat.hpp"
using namespace fdtd::ffl;
extern "C" __global__ void k_ffloat_probe(const float* a, const float* b, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float s, e, p, q;
    two_sum(a[i], b[i], s, e);
    two_prod(a[i], b[i], p, q);
    ff x{a[i], e}, y{b[i], q};
    ff z = ff_add(ff_mul(x, y), ff_mul_f(x, b[i]));
    out[4 * i + 0] = s; out[4 * i + 1] = e; out[4 * i + 2] = p + q; out[4 * i + 3] = ff_to_float(z);
}
