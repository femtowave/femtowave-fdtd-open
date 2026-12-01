// Host-only helper: the loss part of a pole-residue permittivity, for the open-space volume absorption monitor
// (FDTD_VOLMON=vol, check B). No device code includes it.
//
// The poles are the ones the solver stores after the reader's convention conversion (src/scene_openspace.cu,
// cq_load_json): with them the ADE solves dQ/dt = a Q + c E, so in e^{+jwt} phasors
//     eps(w) = eps_inf + sum_p [ c_p/(jw - a_p) + conj(c_p)/(jw - conj(a_p)) ]      (Im eps < 0 for a loss)
// and the project convention (Im eps > 0, tools/mie.py eps_from_json) is its complex conjugate. This returns
// eps''(w) = -Im of the pole sum, i.e. Im eps in the project convention, which is what the absorbed power
// P = (1/2) w eps0 eps'' |E|^2 needs. For the Drude pair (a = -gamma, c = -wp^2/(2 gamma)), (a = 0, c = +wp^2/(2 gamma))
// it reduces to wp^2 gamma / (w (w^2 + gamma^2)), the single-pole formula the monitor used before (checked in
// tests/unit/ade_dispersion_test.cc against the independent JSON formula of tools/mie.py).
//
// It is the loss of the CONTINUOUS eps(w). The update is the Tustin (bilinear) discretisation, whose effective
// permittivity is eps(w^), w^ = (2/dt) tan(w dt/2); at the production dt (1 nm, Courant 0.5) the relative change
// of eps'' is below 1e-6 at the silver resonance (same unit test), far below what this monitor is used to resolve.
#pragma once
#include <complex>

namespace fdtd {

inline double cq_loss_eps2(int np, const double* a_re, const double* a_im, const double* c_re, const double* c_im,
                           double w) {
    const std::complex<double> jw(0.0, w);
    std::complex<double> s(0.0, 0.0);
    for (int m = 0; m < np; ++m) {
        const std::complex<double> a(a_re[m], a_im[m]), c(c_re[m], c_im[m]);
        s += c / (jw - a) + std::conj(c) / (jw - std::conj(a));
    }
    return -s.imag();
}

}  // namespace fdtd
