#pragma once

// Opt-in solid-Drude-sphere interface trial. This is the exact rational
// harmonic-normal / arithmetic-tangential diagonal mixture, not D-VP-EP.
// The default scene never allocates or launches these buffers/kernels.

struct PassiveHarmonicCoeff {
    double eps_inf = 1.0, inv_den = 1.0;
    double ar[3] = {}, ai[3] = {}, br[3] = {}, bi[3] = {};
};

static inline bool passive_harmonic_coeff(double f, double u, double wp,
                                           double gamma, double metal_eps_inf,
                                           double dt, PassiveHarmonicCoeff& out) {
    if (!(f > 0.0 && f < 1.0 && u >= 0.0 && u <= 1.0 && gamma > 0.0)) return false;
    const double A = f + (1.0 - f) * metal_eps_inf;
    const double omega02 = (1.0 - f) * wp * wp / A - gamma * gamma / 4.0;
    if (!(A > 0.0 && omega02 > 0.0)) return false;
    const double omega0 = std::sqrt(omega02);
    const double tangent = 1.0 - u;
    const double strength = tangent * f * wp * wp / (2.0 * gamma);
    const double normal_k = u * f * wp * wp / (A * A);
    const std::complex<double> pole[3] = {
        {-gamma, 0.0}, {0.0, 0.0}, {-gamma / 2.0, -omega0}
    };
    const std::complex<double> residue[3] = {
        {-strength, 0.0}, {strength, 0.0}, {0.0, normal_k / (2.0 * omega0)}
    };
    out.eps_inf = u * metal_eps_inf / A
                + tangent * ((1.0 - f) + f * metal_eps_inf);
    double sum_br = 0.0;
    for (int m = 0; m < 3; ++m) {
        const std::complex<double> den = 1.0 - pole[m] * (dt / 2.0);
        const std::complex<double> alpha = (1.0 + pole[m] * (dt / 2.0)) / den;
        const std::complex<double> beta = residue[m] * (dt / 2.0) / den;
        out.ar[m] = alpha.real(); out.ai[m] = alpha.imag();
        out.br[m] = beta.real();  out.bi[m] = beta.imag();
        sum_br += beta.real();
        if (!(std::abs(alpha) <= 1.0 + 1e-12)) return false;
    }
    const double denE = out.eps_inf + 2.0 * sum_br;
    if (!(denE > 0.0 && std::isfinite(denE))) return false;
    out.inv_den = 1.0 / denE;
    return true;
}

__global__ static void k_passive_harmonic_correct(
    fdtd::real_t* __restrict__ E,
    const fdtd::real_t* __restrict__ Eold,
    fdtd::real_t* __restrict__ Qre,
    fdtd::real_t* __restrict__ Qim,
    const unsigned int* __restrict__ activeList,
    const PassiveHarmonicCoeff* __restrict__ coeff,
    int nActive)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nActive) return;
    const size_t id = (size_t)activeList[tid];
    const PassiveHarmonicCoeff p = coeff[tid];
    const double e_old = Eold[tid];
    // The non-dispersive kernel has just advanced this slot using vacuum
    // coefficients, so its change is the curl-H+CPML term of centered-Q.
    const double dE_vac = (double)E[id] - e_old;
    double sumQ = 0.0, sumQstar = 0.0;
    for (int m = 0; m < 3; ++m) {
        const size_t qid = (size_t)m * (size_t)nActive + (size_t)tid;
        const double qr = Qre[qid], qi = Qim[qid];
        sumQ += qr;
        sumQstar += p.ar[m] * qr - p.ai[m] * qi + p.br[m] * e_old;
    }
    const fdtd::real_t e_new = (fdtd::real_t)((
        p.eps_inf * e_old + 2.0 * sumQ + dE_vac - 2.0 * sumQstar) * p.inv_den);
    E[id] = e_new;
    const double esum = e_old + (double)e_new;
    for (int m = 0; m < 3; ++m) {
        const size_t qid = (size_t)m * (size_t)nActive + (size_t)tid;
        const double qr = Qre[qid], qi = Qim[qid];
        Qre[qid] = (fdtd::real_t)(p.ar[m] * qr - p.ai[m] * qi + p.br[m] * esum);
        Qim[qid] = (fdtd::real_t)(p.ar[m] * qi + p.ai[m] * qr + p.bi[m] * esum);
    }
}
