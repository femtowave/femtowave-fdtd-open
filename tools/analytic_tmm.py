"""Analytic references: TMM (1D layered stack) and Mie (sphere).
Both are standard textbook formulas, written from scratch with no dependency on project code."""
import numpy as np

C0 = 2.99792458e8

def drude_eps(f_hz, eps_inf, wp, gamma):
    w = 2*np.pi*f_hz
    return eps_inf - wp**2/(w*(w + 1j*gamma))


def _near_zero_amplitudes(f_hz, eps_slab, d_m, n0, n1, n2):
    x = 2 * np.pi * f_hz / C0 * d_m
    phase = 1j * n1 * x
    round_trip = np.exp(2 * phase)
    # Evaluate (1 - exp(2 i n1 x)) / n1 without cancellation near n1 = 0.
    propagation = np.array(-2j * x)
    np.divide(-np.expm1(2 * phase), n1, out=propagation, where=n1 != 0)

    index_product = n0 * n2
    denominator = (n0 + n2) * (1 + round_trip) + (index_product + eps_slab) * propagation
    r = ((n0 - n2) * (1 + round_trip) + (index_product - eps_slab) * propagation) / denominator
    t = 4 * n0 * np.exp(phase) / denominator
    return r, t


def tmm_slab(f_hz, eps_slab, d_m, eps_in=1.0, eps_out=1.0):
    """Single nonmagnetic slab at normal incidence. Returns R, T, A."""
    n0 = np.sqrt(eps_in + 0j)
    n1 = np.sqrt(eps_slab + 0j)
    n2 = np.sqrt(eps_out + 0j)
    # Use the normalized formula where the Airy denominator can lose digits
    # to cancellation. Keep the original operation order at ordinary indices.
    near_zero = np.abs(n1) < 1e-3
    has_near_zero = np.any(near_zero)
    if has_near_zero and np.all(near_zero):
        f, eps, d, n0, n1, n2 = np.broadcast_arrays(f_hz, eps_slab, d_m, n0, n1, n2)
        r, t = _near_zero_amplitudes(f, eps, d, n0, n1, n2)
    else:
        # Use index one as a placeholder for entries filled by the limit formula.
        n = np.where(near_zero, 1.0, n1) if has_near_zero else n1
        k1 = 2 * np.pi * f_hz / C0 * n
        r01 = (n0 - n) / (n0 + n)
        t01 = 2 * n0 / (n0 + n)
        r12 = (n - n2) / (n + n2)
        t12 = 2 * n / (n + n2)
        e = np.exp(2j * k1 * d_m)
        r = (r01 + r12 * e) / (1 + r01 * r12 * e)
        t = (t01 * t12 * np.exp(1j * k1 * d_m)) / (1 + r01 * r12 * e)
        if has_near_zero:
            *inputs, mask = np.broadcast_arrays(f_hz, eps_slab, d_m, n0, n1, n2, near_zero)
            r[mask], t[mask] = _near_zero_amplitudes(*(values[mask] for values in inputs))

    R = np.abs(r)**2
    T = np.abs(t)**2 * np.real(n2)/np.real(n0)
    return R, T, 1.0-R-T

def mie(m, x, nmax=None):
    """Bohren & Huffman. m = complex refractive index (relative to background), x = ka. Returns Qext, Qsca, Qabs."""
    if nmax is None:
        nmax = int(np.ceil(x + 4*x**(1/3) + 2)) + 15
    mx = m*x
    # Downward recurrence for D_n(mx)
    nmx = int(max(nmax, abs(mx))) + 16
    D = np.zeros(nmx+1, dtype=complex)
    for n in range(nmx, 0, -1):
        D[n-1] = n/mx - 1.0/(D[n] + n/mx)
    # Upward recurrence for psi, chi
    psi = np.zeros(nmax+1); chi = np.zeros(nmax+1)
    psi[0] = np.sin(x); chi[0] = np.cos(x)
    psi_m1 = np.cos(x); chi_m1 = -np.sin(x)
    psi[1] = psi[0]/x - psi_m1
    chi[1] = chi[0]/x - chi_m1
    for n in range(1, nmax):
        psi[n+1] = (2*n+1)/x*psi[n] - psi[n-1]
        chi[n+1] = (2*n+1)/x*chi[n] - chi[n-1]
    xi = psi - 1j*chi
    Qext = 0.0; Qsca = 0.0
    for n in range(1, nmax+1):
        Dn = D[n]
        a = ((Dn/m + n/x)*psi[n] - psi[n-1]) / ((Dn/m + n/x)*xi[n] - xi[n-1])
        b = ((Dn*m + n/x)*psi[n] - psi[n-1]) / ((Dn*m + n/x)*xi[n] - xi[n-1])
        Qext += (2*n+1)*np.real(a+b)
        Qsca += (2*n+1)*(abs(a)**2 + abs(b)**2)
    Qext *= 2/x**2; Qsca *= 2/x**2
    return Qext, Qsca, Qext-Qsca

def mie_spectrum(lam_nm, radius_nm, eps_sphere, eps_bg=1.0):
    out = np.empty((len(lam_nm), 3))
    for i, lam in enumerate(lam_nm):
        nb = np.sqrt(eps_bg+0j)
        m = np.sqrt(eps_sphere[i]+0j)/nb
        x = 2*np.pi*nb.real*radius_nm/lam
        out[i] = mie(m, x)
    return out[:,0], out[:,1], out[:,2]
