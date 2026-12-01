# Selftest 2026-11-18 (CPU): S1-S3, S5-S8 pass
# (S6 film on a substrate vs Airy 1.2e-15, S7 energy with a substrate 1.6e-14, S8 --n-sub 1 reproduces the old output exactly);
# S4 is RED and stays red: |R(M=11) - R(M=9)| = 3.82e-3 against 2e-3 at 30 THz. Reported after that run:
# M = 13 / 15 / 17 give R 0.54962 / 0.54903 / 0.54917 (|R17 - R15| = 1.3e-4).
"""
rcwa2d.py — Fourier-modal reference for one periodic cylinder layer.

Conventions
-----------
SI internally; CLI lengths in um and frequencies in THz.
Fields vary as exp(-i*w*t). Light enters from the air side.
The computational +z direction points from air into the substrate:
the patterned layer occupies 0 <= z <= h; air occupies z < 0;
the infinite substrate occupies z > h.
H is scaled by the vacuum impedance. The incident electric field is x
polarized unless the Python API requests polarization="y".

The substrate is nonmagnetic, lossless, and has constant positive real
index n_sub. Its relative permittivity is n_sub**2.
R is outward power into air; T is power entering the substrate.
Both include all retained propagating diffraction orders on their
respective sides. T0 includes the normal-incidence substrate admittance
factor n_sub. A is 1-R-T without clipping.

Material
--------
    eps(w) = eps_inf - wp**2 / (w * (w + 1j*gamma))
where w, wp and gamma are angular frequencies in rad/s.
Positive Im(eps) denotes loss. Constant complex cylinder permittivity is
also supported.

Geometry and Fourier coefficients
---------------------------------
The centered circular cylinder has radius r, height h, and square period P.
It sits directly on the substrate; the surrounding material within the
patterned layer is air. There is no intervening gap.

For a non-overlapping disk, its indicator-function Fourier coefficients are

    F(G=0) = pi*r**2/P**2
    F(G)   = 2*pi*r*J1(|G|*r) / (|G|*P**2).

Thus eps_G = delta_G0 + (eps_c - 1)*F(G).
The reciprocal-permittivity convolution is constructed independently from
delta_G0 + (1/eps_c - 1)*F(G).

Harmonics satisfy |m|, |n| <= M: N = 2*M+1 per axis, N*N spatial
harmonics, and 2*N*N tangential electric components.

Factorization
-------------
--rule laurent uses the direct permittivity convolution for transverse D.

--rule nv uses a symmetrized normal-vector factorization. Define
    C = convolution(eps),
    B = convolution(1/eps),
    Delta = C - inverse(B),
    N_ab = convolution(n_a*n_b).

Then the transverse constitutive blocks are
    C_ab = delta_ab*C - (Delta*N_ab + N_ab*Delta)/2.

This is the symmetrized normal-projector version of normal-vector
factorization, not application of the scalar inverse rule to both Cartesian
directions. The normal field is radial about the cylinder center, hence
normal to the circular interface. Its periodic extension has discontinuities
at cell boundaries; its products are integrated on a midpoint FFT grid.
Symmetrization makes the transverse constitutive operator Hermitian for
real eps, preserving the discrete lossless power identity.

Longitudinal elimination uses inverse(C), as obtained from the longitudinal
Maxwell equation. This is distinct from convolution(1/eps).

Layer coupling
--------------
Forward amplitudes are referenced to the entrance and backward amplitudes
to the exit. Only exp(i*k0*q*h), with Im(q)>=0, is formed.
Different entrance and exit magnetic admittances are used for the air
and substrate interfaces. No growing transfer-matrix exponential is formed.

For n_sub == 1.0, solve dispatches directly to the retained legacy air/air
solver, preserving its floating-point operation sequence.

Limits and verification
-----------------------
* Isotropic, local, nonmagnetic materials; one patterned layer; normal
  incidence; air incidence; positive-real-index substrate; square lattice.
* Non-overlapping cylinders require 0 <= r <= P/2. As explicitly requested,
  r >= 1.01*P/sqrt(2) selects a completely filled uniform film. Intermediate
  radii are rejected rather than assigned incorrect disk coefficients.
* Exact exterior diffraction thresholds and zero longitudinal eigenvalues
  require limiting treatments and are rejected.
* Singular constitutive operators and defective modal bases are not handled
  by regularization.
* NV projector quadrature is another convergence parameter. The default
  512-point grid per axis is not a certificate of Fourier convergence.
* Dense eigensolves scale cubically in the number of retained harmonics.
* Active-media calculations are algebraic scattering solutions away from
  poles; they are included only for the gain reverse check.
* S1-S5 tolerances and the S4 truncations are unchanged. A failed S4 remains
  a failure and causes selftest to return a nonzero exit status.
* S8 compares the retained legacy solver and explicit n_sub=1.0 over the
  complete S1-S4 input sets and their derived test metrics. It is an
  in-process compatibility check, not a comparison against unavailable
  full-precision historical output files.
* The sign reverse check flips every dielectric-contrast Fourier coefficient,
  including DC, and tests the filled-film limit against an independent Airy
  expression. It does not claim to detect every possible isolated
  nonzero-order coefficient mutation.
* This source has not been executed as part of its text-only preparation.

Examples
--------
python3 tools/rcwa2d.py spectrum \
    --period-um 7 --radius-um 1.6 --height-um 2.4 \
    --drude 11.68 8.569993e13 1.887530e13 \
    --fmin-thz 20 --fmax-thz 40 --n 101 --orders 9 --rule nv > out.dat

python3 tools/rcwa2d.py spectrum \
    --period-um 7 --radius-um 1.6 --height-um 2.4 \
    --eps 4 --n-sub 1.5 \
    --fmin-thz 20 --fmax-thz 70 --n 101 --orders 9 --rule nv > glass.dat

python3 tools/rcwa2d.py selftest
"""

import argparse
from functools import lru_cache
import math
import sys

import numpy as np


C0 = 299792458.0
UM = 1.0e-6
THZ = 1.0e12

AIRY_TOL = 1.0e-10
ENERGY_TOL = 1.0e-10
SYMMETRY_TOL = 1.0e-10
CONVERGENCE_TOL = 2.0e-3
GAIN_DETECTION_TOL = 1.0e-8
PASSIVITY_TOL = 1.0e-10
REGRESSION_TOL = 1.0e-14

DEFAULT_NV_GRID = 512
FILM_RADIUS_RATIO = 1.01 / math.sqrt(2.0)


def drude_eps(frequency_thz, eps_inf, wp, gamma):
    """Drude relative permittivity for exp(-i*w*t)."""
    w = 2.0 * np.pi * np.asarray(frequency_thz) * THZ
    if np.any(w <= 0.0):
        raise ValueError("Frequency must be positive.")
    return eps_inf - wp * wp / (w * (w + 1j * gamma))


@lru_cache(maxsize=24)
def harmonics(orders):
    if orders < 0:
        raise ValueError("orders must be nonnegative.")
    a = np.arange(-orders, orders + 1, dtype=int)
    m, n = np.meshgrid(a, a, indexing="ij")
    m = m.ravel()
    n = n.ravel()
    zero = int(np.flatnonzero((m == 0) & (n == 0))[0])
    return m, n, zero


def bessel_j1(x):
    """
    NumPy-only J1 from its integer-order integral representation.

    J1(x) = (1/pi) integral_0^pi cos(theta - x*sin(theta)) dtheta.
    """
    x = np.asarray(x, dtype=float)
    shape = x.shape
    flat = x.ravel()
    if flat.size == 0:
        return np.empty_like(x)
    degree = max(128, int(math.ceil(float(np.max(np.abs(flat))))) + 64)
    nodes, weights = np.polynomial.legendre.leggauss(degree)
    theta = 0.5 * np.pi * (nodes + 1.0)
    weights = 0.5 * weights
    out = np.empty_like(flat)
    for start in range(0, flat.size, 2048):
        stop = min(start + 2048, flat.size)
        phase = theta[None, :] - flat[start:stop, None] * np.sin(theta)
        out[start:stop] = np.cos(phase) @ weights
    out[flat == 0.0] = 0.0
    return out.reshape(shape)


def geometry_kind(radius_ratio):
    if not np.isfinite(radius_ratio) or radius_ratio < 0.0:
        raise ValueError("Radius must be finite and nonnegative.")
    if radius_ratio >= FILM_RADIUS_RATIO:
        return "film"
    if radius_ratio > 0.5:
        raise ValueError(
            "Overlapping/clipped disks are unsupported: use r <= P/2 "
            "or r >= 1.01*P/sqrt(2) for a uniform film."
        )
    return "disk"


@lru_cache(maxsize=24)
def disk_convolution(orders, radius_ratio):
    """Return the disk-indicator convolution matrix."""
    kind = geometry_kind(radius_ratio)
    m, n, _ = harmonics(orders)
    size = len(m)
    if kind == "film":
        return np.eye(size)
    if radius_ratio == 0.0:
        return np.zeros((size, size))

    d = np.arange(-2 * orders, 2 * orders + 1)
    dm, dn = np.meshgrid(d, d, indexing="ij")
    arg = 2.0 * np.pi * radius_ratio * np.hypot(dm, dn)
    fill = np.pi * radius_ratio**2
    table = np.empty_like(arg, dtype=float)
    nonzero = arg != 0.0
    table[~nonzero] = fill
    table[nonzero] = (
        fill * 2.0 * bessel_j1(arg[nonzero]) / arg[nonzero]
    )
    ix = m[:, None] - m[None, :] + 2 * orders
    iy = n[:, None] - n[None, :] + 2 * orders
    return table[ix, iy]


@lru_cache(maxsize=16)
def normal_projectors(orders, grid):
    """Fourier convolutions of nx^2, nx*ny, ny^2."""
    if grid % 2 or grid < max(32, 8 * orders + 8):
        raise ValueError("nv-grid must be even and >= max(32, 8*M+8).")

    x = (np.arange(grid) + 0.5) / grid - 0.5
    xx, yy = np.meshgrid(x, x, indexing="ij")
    norm2 = xx * xx + yy * yy
    pxx = xx * xx / norm2
    pxy = xx * yy / norm2

    m, n, _ = harmonics(orders)
    dm = m[:, None] - m[None, :]
    dn = n[:, None] - n[None, :]
    phase = np.exp(1j * np.pi * (dm + dn) * (1.0 - 1.0 / grid))

    def convolution(values):
        ft = np.fft.fft2(values) / grid**2
        matrix = ft[dm % grid, dn % grid] * phase
        # Central inversion makes these coefficients real.
        matrix = matrix.real
        return 0.5 * (matrix + matrix.T)

    nxx = convolution(pxx)
    nxy = convolution(pxy)
    nyy = np.eye(len(m)) - nxx
    return nxx, nxy, nyy


def constitutive(orders, radius_ratio, eps_c, rule, nv_grid):
    """Return C and the four transverse constitutive blocks."""
    if not np.isfinite(eps_c):
        raise ValueError("Permittivity must be finite.")
    if abs(eps_c) < 1.0e-14:
        raise ValueError("Exactly/near-zero cylinder permittivity unsupported.")

    disk = disk_convolution(orders, radius_ratio)
    identity = np.eye(disk.shape[0], dtype=complex)
    c = identity + (eps_c - 1.0) * disk

    if rule == "laurent":
        zero = np.zeros_like(c)
        return c, c, zero, zero, c
    if rule != "nv":
        raise ValueError("rule must be 'laurent' or 'nv'.")

    reciprocal = identity + (1.0 / eps_c - 1.0) * disk
    delta = c - np.linalg.solve(reciprocal, identity)
    nxx, nxy, nyy = normal_projectors(orders, nv_grid)

    def correction(projector):
        return 0.5 * (delta @ projector + projector @ delta)

    cxx = c - correction(nxx)
    cxy = -correction(nxy)
    cyx = cxy.copy()
    cyy = c - correction(nyy)
    return c, cxx, cxy, cyx, cyy


def propagation_roots(eigenvalues):
    """Select roots with nonnegative imaginary part."""
    q = np.sqrt(np.asarray(eigenvalues, dtype=complex))
    flip = (q.imag < 0.0) | ((q.imag == 0.0) & (q.real < 0.0))
    q[flip] *= -1.0
    if np.any(np.abs(q) < 1.0e-12):
        raise ValueError("A zero longitudinal eigenvalue needs a limit method.")
    return q


def modal_operators(kx, ky, c, cxx, cxy, cyx, cyy):
    """
    dE_t/dz = i*k0*P*H_t; dH_t/dz = i*k0*Q*E_t.

    Component ordering: [all Ex, all Ey], [all Hx, all Hy].
    """
    count = len(kx)
    identity = np.eye(count, dtype=complex)
    cinv = np.linalg.solve(c, identity)

    def left_right(left, matrix, right):
        return left[:, None] * matrix * right[None, :]

    p = np.block([
        [
            left_right(kx, cinv, ky),
            identity - left_right(kx, cinv, kx),
        ],
        [
            left_right(ky, cinv, ky) - identity,
            -left_right(ky, cinv, kx),
        ],
    ])
    qop = np.block([
        [-np.diag(kx * ky) - cyx, np.diag(kx * kx) - cyy],
        [cxx - np.diag(ky * ky), cxy + np.diag(ky * kx)],
    ])
    return p, qop


def air_port(kx, ky):
    """Retained legacy electric basis I and forward magnetic basis in air."""
    q = np.sqrt(1.0 - kx * kx - ky * ky + 0j)
    if np.any(np.abs(q) < 1.0e-10):
        raise ValueError("Exact/near exterior diffraction threshold unsupported.")

    qop = np.block([
        [-np.diag(kx * ky), np.diag(kx * kx - 1.0)],
        [np.diag(1.0 - ky * ky), np.diag(ky * kx)],
    ])
    v0 = qop / np.concatenate((q, q))[None, :]
    propagating = (q.real > 0.0) & (np.abs(q.imag) < 1.0e-12)
    return v0, propagating


def validate_n_sub(value):
    """Require a finite positive real index; reject complex API inputs."""
    if np.iscomplexobj(value):
        raise ValueError("n_sub must be a positive real number.")
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("n_sub must be a positive real number.") from exc
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError("n_sub must be finite and positive.")
    if not np.isfinite(value * value):
        raise ValueError("n_sub**2 must be finite.")
    return value


def dielectric_port(kx, ky, index):
    """
    Electric basis I and forward magnetic basis in a dielectric half-space.

    kx, ky, q are normalized by the vacuum wavenumber k0.
    With eps=index**2, V=Q/q. At normal incidence H_y=index*E_x,
    giving the substrate power factor automatically.
    """
    index = validate_n_sub(index)
    if index == 1.0:
        return air_port(kx, ky)

    eps = index * index
    q = np.sqrt(eps - kx * kx - ky * ky + 0j)
    if np.any(np.abs(q) < 1.0e-10):
        raise ValueError("Exact/near exterior diffraction threshold unsupported.")

    qop = np.block([
        [-np.diag(kx * ky), np.diag(kx * kx - eps)],
        [np.diag(eps - ky * ky), np.diag(ky * kx)],
    ])
    v = qop / np.concatenate((q, q))[None, :]
    propagating = (q.real > 0.0) & (np.abs(q.imag) < 1.0e-12)
    return v, propagating


def layer_scattering(w, v, q, v0, k0_height, incident):
    """Retained legacy air/air scattering elimination."""
    x = np.exp(1j * q * k0_height)
    a_interface = v + v0 @ w
    b_interface = v0 @ w - v

    rhs = np.column_stack((b_interface, 2.0 * (v0 @ incident)))
    solved = np.linalg.solve(a_interface, rhs)
    reflection = solved[:, :-1]
    source = solved[:, -1]
    rx = reflection * x[None, :]

    forward = np.linalg.solve(
        np.eye(len(q), dtype=complex) - rx @ rx, source
    )
    backward = -rx @ forward

    reflected = w @ (forward + x * backward) - incident
    transmitted = w @ (x * forward + backward)
    return reflected, transmitted


def layer_scattering_ports(w, v, q, v_air, v_sub, k0_height, incident):
    """
    Bounded scattering elimination with distinct exterior admittances.

    a: forward layer modes at entrance
    b: backward layer modes at exit
    X: diag(exp(i*k0*q*h))

    Entrance:
        (V+Va*W)*a + (Va*W-V)*X*b = 2*Va*incident.
    Exit, with no incoming substrate wave:
        (Vs*W-V)*X*a + (V+Vs*W)*b = 0.

    Let Ra=(V+Va*W)^-1*(Va*W-V),
        Rs=(V+Vs*W)^-1*(Vs*W-V).
    Then (I-Ra*X*Rs*X)*a=source and b=-Rs*X*a.
    """
    x = np.exp(1j * q * k0_height)

    va_w = v_air @ w
    vs_w = v_sub @ w
    a_air = v + va_w
    b_air = va_w - v
    a_sub = v + vs_w
    b_sub = vs_w - v

    rhs = np.column_stack((b_air, 2.0 * (v_air @ incident)))
    solved = np.linalg.solve(a_air, rhs)
    reflection_air = solved[:, :-1]
    source = solved[:, -1]
    reflection_sub = np.linalg.solve(a_sub, b_sub)

    ra_x = reflection_air * x[None, :]
    rs_x = reflection_sub * x[None, :]
    forward = np.linalg.solve(
        np.eye(len(q), dtype=complex) - ra_x @ rs_x, source
    )
    backward = -rs_x @ forward

    reflected = w @ (forward + x * backward) - incident
    transmitted = w @ (x * forward + backward)
    return reflected, transmitted


def order_flux(electric, v0):
    """Forward-port z flux per order; common factor 1/(2*Z0) omitted."""
    count = len(electric) // 2
    magnetic = v0 @ electric
    return np.real(
        electric[:count] * np.conj(magnetic[count:])
        - electric[count:] * np.conj(magnetic[:count])
    )


def _legacy_air_solve(
    frequency_thz,
    period_um=7.0,
    radius_um=1.6,
    height_um=2.4,
    eps_c=4.0,
    orders=5,
    rule="nv",
    polarization="x",
    nv_grid=DEFAULT_NV_GRID,
    _contrast_sign=1,
):
    """Original air/air solve, retaining its numerical operation sequence."""
    values = (frequency_thz, period_um, radius_um, height_um)
    if not all(np.isfinite(value) for value in values):
        raise ValueError("Frequency and geometry must be finite.")
    if frequency_thz <= 0.0 or period_um <= 0.0:
        raise ValueError("Frequency and period must be positive.")
    if height_um < 0.0:
        raise ValueError("Height must be nonnegative.")
    if polarization not in ("x", "y"):
        raise ValueError("polarization must be x or y.")
    if orders < 0 or int(orders) != orders:
        raise ValueError("orders must be a nonnegative integer.")
    if _contrast_sign not in (-1, 1):
        raise ValueError("Invalid private contrast-sign mutation.")

    orders = int(orders)
    radius_ratio = radius_um / period_um
    geometry_kind(radius_ratio)
    eps_c = complex(eps_c)
    if not np.isfinite(eps_c):
        raise ValueError("Permittivity must be finite.")

    if height_um == 0.0:
        return dict(R=0.0, T=1.0, A=0.0, R0=0.0, T0=1.0)

    eps_used = 1.0 + _contrast_sign * (eps_c - 1.0)
    c, cxx, cxy, cyx, cyy = constitutive(
        orders, radius_ratio, eps_used, rule, nv_grid
    )

    m, n, zero = harmonics(orders)
    count = len(m)
    k0 = 2.0 * np.pi * frequency_thz * THZ / C0
    reciprocal_scale = 2.0 * np.pi / (period_um * UM * k0)
    kx = reciprocal_scale * m
    ky = reciprocal_scale * n

    p, qop = modal_operators(kx, ky, c, cxx, cxy, cyx, cyy)
    eigenvalues, w = np.linalg.eig(p @ qop)
    q = propagation_roots(eigenvalues)
    v = (qop @ w) / q[None, :]

    norm = np.sqrt(np.sum(np.abs(w)**2 + np.abs(v)**2, axis=0))
    w = w / norm[None, :]
    v = v / norm[None, :]

    v0, propagating = air_port(kx, ky)
    incident = np.zeros(2 * count, dtype=complex)
    incident[zero + (count if polarization == "y" else 0)] = 1.0

    reflected, transmitted = layer_scattering(
        w, v, q, v0, k0 * height_um * UM, incident
    )
    incident_flux = float(np.sum(order_flux(incident, v0)[propagating]))
    if incident_flux <= 0.0:
        raise ArithmeticError("Nonpositive incident power.")

    r_orders = order_flux(reflected, v0) / incident_flux
    t_orders = order_flux(transmitted, v0) / incident_flux
    r_total = float(np.sum(r_orders[propagating]))
    t_total = float(np.sum(t_orders[propagating]))

    result = dict(
        R=r_total,
        T=t_total,
        A=1.0 - r_total - t_total,
        R0=float(r_orders[zero]),
        T0=float(t_orders[zero]),
    )
    if not all(np.isfinite(value) for value in result.values()):
        raise FloatingPointError("Nonfinite scattering result.")
    return result


def solve(
    frequency_thz,
    period_um=7.0,
    radius_um=1.6,
    height_um=2.4,
    eps_c=4.0,
    orders=5,
    rule="nv",
    polarization="x",
    nv_grid=DEFAULT_NV_GRID,
    _contrast_sign=1,
    n_sub=1.0,
    _omit_substrate_factor=False,
):
    """
    Return R, T, A, R0, T0 for air/layer/substrate.

    New arguments follow every pre-existing positional argument.

    _contrast_sign=-1 reverses every dielectric-contrast coefficient.
    _omit_substrate_factor=True divides substrate flux by n_sub; this is
    private fault injection for the S7 reverse check, not a physical option.
    """
    n_sub = validate_n_sub(n_sub)

    # Preserve the original air/air arithmetic, including zero-height behavior.
    if n_sub == 1.0:
        return _legacy_air_solve(
            frequency_thz,
            period_um=period_um,
            radius_um=radius_um,
            height_um=height_um,
            eps_c=eps_c,
            orders=orders,
            rule=rule,
            polarization=polarization,
            nv_grid=nv_grid,
            _contrast_sign=_contrast_sign,
        )

    values = (frequency_thz, period_um, radius_um, height_um)
    if not all(np.isfinite(value) for value in values):
        raise ValueError("Frequency and geometry must be finite.")
    if frequency_thz <= 0.0 or period_um <= 0.0:
        raise ValueError("Frequency and period must be positive.")
    if height_um < 0.0:
        raise ValueError("Height must be nonnegative.")
    if polarization not in ("x", "y"):
        raise ValueError("polarization must be x or y.")
    if orders < 0 or int(orders) != orders:
        raise ValueError("orders must be a nonnegative integer.")
    if _contrast_sign not in (-1, 1):
        raise ValueError("Invalid private contrast-sign mutation.")

    orders = int(orders)
    radius_ratio = radius_um / period_um
    geometry_kind(radius_ratio)
    eps_c = complex(eps_c)
    if not np.isfinite(eps_c):
        raise ValueError("Permittivity must be finite.")

    if height_um == 0.0:
        # A vanishing patterned layer leaves the bare air/substrate interface.
        r = (1.0 - n_sub) / (1.0 + n_sub)
        t = 2.0 / (1.0 + n_sub)
        r_power = float(abs(r)**2)
        t_power = float(n_sub * abs(t)**2)
        if _omit_substrate_factor:
            t_power /= n_sub
        return dict(
            R=r_power, T=t_power, A=1.0-r_power-t_power,
            R0=r_power, T0=t_power,
        )

    eps_used = 1.0 + _contrast_sign * (eps_c - 1.0)
    c, cxx, cxy, cyx, cyy = constitutive(
        orders, radius_ratio, eps_used, rule, nv_grid
    )

    m, n, zero = harmonics(orders)
    count = len(m)
    k0 = 2.0 * np.pi * frequency_thz * THZ / C0
    reciprocal_scale = 2.0 * np.pi / (period_um * UM * k0)
    kx = reciprocal_scale * m
    ky = reciprocal_scale * n

    p, qop = modal_operators(kx, ky, c, cxx, cxy, cyx, cyy)
    eigenvalues, w = np.linalg.eig(p @ qop)
    q = propagation_roots(eigenvalues)
    v = (qop @ w) / q[None, :]

    norm = np.sqrt(np.sum(np.abs(w)**2 + np.abs(v)**2, axis=0))
    w = w / norm[None, :]
    v = v / norm[None, :]

    v_air, propagating_air = air_port(kx, ky)
    v_sub, propagating_sub = dielectric_port(kx, ky, n_sub)
    incident = np.zeros(2 * count, dtype=complex)
    incident[zero + (count if polarization == "y" else 0)] = 1.0

    reflected, transmitted = layer_scattering_ports(
        w, v, q, v_air, v_sub, k0 * height_um * UM, incident
    )
    incident_flux = float(np.sum(
        order_flux(incident, v_air)[propagating_air]
    ))
    if incident_flux <= 0.0:
        raise ArithmeticError("Nonpositive incident power.")

    # Actual reflected H is -V_air*r; outward flux uses +V_air*r.
    r_orders = order_flux(reflected, v_air) / incident_flux
    t_orders = order_flux(transmitted, v_sub) / incident_flux
    if _omit_substrate_factor:
        # V_sub includes the full oblique-order admittance, not merely a
        # scalar n_sub multiplier. This mutation removes its overall index
        # normalization while retaining its angular dependence.
        t_orders = t_orders / n_sub

    r_total = float(np.sum(r_orders[propagating_air]))
    t_total = float(np.sum(t_orders[propagating_sub]))
    result = dict(
        R=r_total,
        T=t_total,
        A=1.0 - r_total - t_total,
        R0=float(r_orders[zero]),
        T0=float(t_orders[zero]),
    )
    if not all(np.isfinite(value) for value in result.values()):
        raise FloatingPointError("Nonfinite scattering result.")
    return result


def airy_slab(frequency_thz, height_um, eps_c):
    """Independent original normal-incidence air/film/air Airy formula."""
    index = np.sqrt(complex(eps_c))
    if index.real < 0.0:
        index = -index
    phase = (
        2.0 * np.pi * frequency_thz * THZ / C0 * height_um * UM * index
    )
    propagation = np.exp(1j * phase)
    r01 = (1.0 - index) / (1.0 + index)
    denominator = 1.0 - r01**2 * propagation**2
    r = r01 * (1.0 - propagation**2) / denominator
    t = (1.0 - r01**2) * propagation / denominator
    return float(abs(r)**2), float(abs(t)**2)


def example_eps(frequency_thz):
    return complex(drude_eps(
        frequency_thz, 11.68, 8.569993e13, 1.887530e13
    ))


def selftest():
    """
    Run every check, even after a failure; return zero iff all pass.

    Finite grids are regression tests, not continuum or convergence proofs.
    S4 remains unchanged, including its fixed tolerance and truncations.
    """
    outcomes = []
    frequencies = np.linspace(20.0, 40.0, 11)
    film_radius = 7.0 * FILM_RADIUS_RATIO * (1.0 + 1.0e-12)

    def run(name, tolerance_text, function):
        try:
            passed, detail = function()
            passed = bool(passed)
            print(
                f"{name} {'PASS' if passed else 'FAIL'} "
                f"{detail}; {tolerance_text}",
                flush=True,
            )
        except Exception as exc:
            passed = False
            print(
                f"{name} FAIL value=unavailable "
                f"exception={type(exc).__name__}: {exc}; {tolerance_text}",
                flush=True,
            )
        outcomes.append(passed)

    def uniform():
        max_dr = 0.0
        max_dt = 0.0
        for rule in ("laurent", "nv"):
            for frequency in frequencies:
                eps = example_eps(frequency)
                got = solve(
                    frequency, radius_um=film_radius,
                    eps_c=eps, orders=1, rule=rule,
                )
                expected_r, expected_t = airy_slab(frequency, 2.4, eps)
                max_dr = max(max_dr, abs(got["R"] - expected_r))
                max_dt = max(max_dt, abs(got["T"] - expected_t))
        return (
            max(max_dr, max_dt) <= AIRY_TOL,
            f"max|dR|={max_dr:.12e} max|dT|={max_dt:.12e} "
            "rules=laurent,nv frequencies=11",
        )

    def lossless():
        worst = 0.0
        test_frequencies = np.concatenate((
            frequencies, np.array([47.0, 55.0, 70.0])
        ))
        for rule in ("laurent", "nv"):
            for frequency in test_frequencies:
                got = solve(frequency, eps_c=4.0, orders=2, rule=rule)
                worst = max(worst, abs(got["R"] + got["T"] - 1.0))
        return (
            worst <= ENERGY_TOL,
            f"max|R+T-1|={worst:.12e} "
            "rules=laurent,nv frequencies=14",
        )

    def symmetry():
        worst = 0.0
        keys = ("R", "T", "A", "R0", "T0")
        for rule in ("laurent", "nv"):
            for frequency in frequencies:
                kwargs = dict(
                    eps_c=example_eps(frequency), orders=2, rule=rule
                )
                x = solve(frequency, polarization="x", **kwargs)
                y = solve(frequency, polarization="y", **kwargs)
                worst = max(worst, *(abs(x[key] - y[key]) for key in keys))
        return (
            worst <= SYMMETRY_TOL,
            f"max|x-y|={worst:.12e} over=R,T,A,R0,T0 "
            "rules=laurent,nv frequencies=11",
        )

    def convergence():
        reflectances = []
        for orders in (5, 7, 9, 11):
            got = solve(
                30.0, eps_c=example_eps(30.0),
                orders=orders, rule="nv",
            )
            reflectances.append(got["R"])
        difference = abs(reflectances[-1] - reflectances[-2])
        detail = " ".join(
            f"R({orders})={value:.12e}"
            for orders, value in zip((5, 7, 9, 11), reflectances)
        )
        return (
            difference <= CONVERGENCE_TOL,
            detail + f" |R(11)-R(9)|={difference:.12e}",
        )

    def sign_reverse():
        worst = 0.0
        for frequency in frequencies:
            eps = example_eps(frequency)
            mutated = solve(
                frequency, radius_um=film_radius, eps_c=eps,
                orders=1, rule="nv", _contrast_sign=-1,
            )
            expected_r, expected_t = airy_slab(frequency, 2.4, eps)
            worst = max(
                worst,
                abs(mutated["R"] - expected_r),
                abs(mutated["T"] - expected_t),
            )
        original_check_passes = worst <= AIRY_TOL
        return (
            not original_check_passes,
            f"mutated_max_Airy_error={worst:.12e} "
            f"underlying_S1={'PASS' if original_check_passes else 'FAIL'}",
        )

    def gain_reverse():
        minimum_a = math.inf
        frequency_at_min = math.nan
        for frequency in frequencies:
            gain = solve(
                frequency, eps_c=np.conj(example_eps(frequency)),
                orders=2, rule="nv",
            )
            if gain["A"] < minimum_a:
                minimum_a = gain["A"]
                frequency_at_min = frequency
        passive_check_passes = minimum_a >= -PASSIVITY_TOL
        detected = (
            not passive_check_passes and minimum_a < -GAIN_DETECTION_TOL
        )
        return (
            detected,
            f"min_A={minimum_a:.12e} "
            f"frequency_THz={frequency_at_min:.6g} "
            f"underlying_passivity="
            f"{'PASS' if passive_check_passes else 'FAIL'}",
        )

    def substrate_uniform():
        max_dr = 0.0
        max_dt = 0.0
        n_sub = 1.5
        # Includes zero thickness and the original physical film thickness.
        # orders=1 also retains substrate-only propagating channels.
        for rule in ("laurent", "nv"):
            for material in ("lossless", "drude"):
                for height in (0.0, 2.4):
                    for frequency in frequencies:
                        eps = 4.0 if material == "lossless" else example_eps(
                            frequency
                        )
                        got = solve(
                            frequency,
                            radius_um=film_radius,
                            height_um=height,
                            eps_c=eps,
                            orders=1,
                            rule=rule,
                            n_sub=n_sub,
                        )

                        # Independent three-medium Airy formula, inline.
                        # Incident index n0=1; film index n1; exit index n2.
                        n0 = 1.0
                        n1 = np.sqrt(complex(eps))
                        if n1.imag < 0.0 or (
                            n1.imag == 0.0 and n1.real < 0.0
                        ):
                            n1 = -n1
                        n2 = n_sub
                        r01 = (n0 - n1) / (n0 + n1)
                        r12 = (n1 - n2) / (n1 + n2)
                        t01 = 2.0 * n0 / (n0 + n1)
                        t12 = 2.0 * n1 / (n1 + n2)
                        phase = (
                            2.0 * np.pi * frequency * THZ / C0
                            * height * UM * n1
                        )
                        u = np.exp(1j * phase)
                        denominator = 1.0 + r01 * r12 * u**2
                        r = (r01 + r12 * u**2) / denominator
                        t = t01 * t12 * u / denominator
                        expected_r = float(abs(r)**2)
                        expected_t = float((n2 / n0) * abs(t)**2)

                        max_dr = max(max_dr, abs(got["R"] - expected_r))
                        max_dt = max(max_dt, abs(got["T"] - expected_t))
        return (
            max(max_dr, max_dt) <= AIRY_TOL,
            f"max|dR|={max_dr:.12e} max|dT|={max_dt:.12e} "
            "n_sub=1.5 materials=eps4,drude rules=laurent,nv "
            "heights_um=0,2.4 frequencies=11",
        )

    substrate_frequencies = np.concatenate((
        frequencies, np.array([47.0, 55.0, 70.0])
    ))

    def substrate_lossless():
        worst = 0.0
        substrate_only_cases = 0
        maximum_extra_power = 0.0
        m, n, _ = harmonics(2)
        for rule in ("laurent", "nv"):
            for polarization in ("x", "y"):
                for frequency in substrate_frequencies:
                    k0 = 2.0 * np.pi * frequency * THZ / C0
                    scale = 2.0 * np.pi / (7.0 * UM * k0)
                    _, mask_air = air_port(scale * m, scale * n)
                    _, mask_sub = dielectric_port(
                        scale * m, scale * n, 1.5
                    )
                    extra = mask_sub & ~mask_air
                    if np.any(extra):
                        substrate_only_cases += 1

                    got = solve(
                        frequency, eps_c=4.0, orders=2, rule=rule,
                        polarization=polarization, n_sub=1.5,
                    )
                    worst = max(worst, abs(got["R"] + got["T"] - 1.0))

                    # Below the first air threshold only the air DC order
                    # propagates. T-T0 is then precisely power in channels
                    # that are propagating solely in the substrate.
                    if np.count_nonzero(mask_air) == 1 and np.any(extra):
                        maximum_extra_power = max(
                            maximum_extra_power, got["T"] - got["T0"]
                        )
        return (
            worst <= ENERGY_TOL
            and substrate_only_cases > 0
            and maximum_extra_power > ENERGY_TOL,
            f"max|R+T-1|={worst:.12e} n_sub=1.5 "
            f"substrate_only_cases={substrate_only_cases} "
            f"max_substrate_only_power={maximum_extra_power:.12e} "
            "rules=laurent,nv polarizations=x,y frequencies=14",
        )

    def substrate_factor_reverse():
        worst_good = 0.0
        worst_mutated = 0.0
        for rule in ("laurent", "nv"):
            for frequency in substrate_frequencies:
                kwargs = dict(
                    eps_c=4.0, orders=2, rule=rule, n_sub=1.5
                )
                good = solve(frequency, **kwargs)
                mutated = solve(
                    frequency, _omit_substrate_factor=True, **kwargs
                )
                worst_good = max(
                    worst_good, abs(good["R"] + good["T"] - 1.0)
                )
                worst_mutated = max(
                    worst_mutated,
                    abs(mutated["R"] + mutated["T"] - 1.0),
                )
        underlying_passes = worst_mutated <= ENERGY_TOL
        return (
            worst_good <= ENERGY_TOL and not underlying_passes,
            f"correct_max|R+T-1|={worst_good:.12e} "
            f"mutated_max|R+T-1|={worst_mutated:.12e} "
            f"underlying_S7={'PASS' if underlying_passes else 'FAIL'}",
        )

    def air_regression():
        """
        Compare every S1-S4 input and derived metric with the retained
        original solver. S4 need not pass its convergence gate for S8 to
        pass compatibility.

        This intentionally tests the compatibility dispatch, which preserves
        the old algorithm rather than replacing it with equivalent algebra.
        """
        keys = ("R", "T", "A", "R0", "T0")
        worst_output = 0.0
        cases = 0
        # Each metric is accumulated independently for legacy and new API.
        metrics = [
            dict(S1_R=0.0, S1_T=0.0, S2=0.0, S3=0.0),
            dict(S1_R=0.0, S1_T=0.0, S2=0.0, S3=0.0),
        ]

        def compare(frequency, **kwargs):
            nonlocal worst_output, cases
            old = _legacy_air_solve(frequency, **kwargs)
            new = solve(frequency, n_sub=1.0, **kwargs)
            worst_output = max(
                worst_output, *(abs(old[key] - new[key]) for key in keys)
            )
            cases += 1
            return old, new

        for rule in ("laurent", "nv"):
            for frequency in frequencies:
                eps = example_eps(frequency)
                pair = compare(
                    frequency, radius_um=film_radius,
                    eps_c=eps, orders=1, rule=rule,
                )
                expected_r, expected_t = airy_slab(frequency, 2.4, eps)
                for metric, got in zip(metrics, pair):
                    metric["S1_R"] = max(
                        metric["S1_R"], abs(got["R"] - expected_r)
                    )
                    metric["S1_T"] = max(
                        metric["S1_T"], abs(got["T"] - expected_t)
                    )

            for frequency in substrate_frequencies:
                pair = compare(
                    frequency, eps_c=4.0, orders=2, rule=rule
                )
                for metric, got in zip(metrics, pair):
                    metric["S2"] = max(
                        metric["S2"], abs(got["R"] + got["T"] - 1.0)
                    )

            for frequency in frequencies:
                kwargs = dict(
                    eps_c=example_eps(frequency), orders=2, rule=rule
                )
                x_pair = compare(frequency, polarization="x", **kwargs)
                y_pair = compare(frequency, polarization="y", **kwargs)
                for metric, x, y in zip(metrics, x_pair, y_pair):
                    metric["S3"] = max(
                        metric["S3"], *(abs(x[key] - y[key]) for key in keys)
                    )

        old_r = []
        new_r = []
        for orders in (5, 7, 9, 11):
            old, new = compare(
                30.0, eps_c=example_eps(30.0), orders=orders, rule="nv"
            )
            old_r.append(old["R"])
            new_r.append(new["R"])
            metrics[0][f"S4_R{orders}"] = old["R"]
            metrics[1][f"S4_R{orders}"] = new["R"]

        metrics[0]["S4_delta"] = abs(old_r[-1] - old_r[-2])
        metrics[1]["S4_delta"] = abs(new_r[-1] - new_r[-2])
        worst_metric = max(
            abs(metrics[0][key] - metrics[1][key]) for key in metrics[0]
        )
        return (
            max(worst_output, worst_metric) <= REGRESSION_TOL,
            f"max_output_difference={worst_output:.12e} "
            f"max_S1_S4_metric_difference={worst_metric:.12e} "
            f"cases={cases} baseline=retained_legacy_air_solver "
            "explicit_n_sub=1.0",
        )

    run("S1", f"tolerance={AIRY_TOL:.1e}", uniform)
    run("S2", f"tolerance={ENERGY_TOL:.1e}", lossless)
    run("S3", f"tolerance={SYMMETRY_TOL:.1e}", symmetry)
    run("S4", f"tolerance={CONVERGENCE_TOL:.1e}", convergence)
    run(
        "S5-sign",
        f"underlying_tolerance={AIRY_TOL:.1e}; expected=FAIL",
        sign_reverse,
    )
    run(
        "S5-gain",
        f"passivity_tolerance={PASSIVITY_TOL:.1e}; "
        f"detection_requires_A<-{GAIN_DETECTION_TOL:.1e}; expected=FAIL",
        gain_reverse,
    )
    run("S6", f"tolerance={AIRY_TOL:.1e}", substrate_uniform)
    run("S7", f"tolerance={ENERGY_TOL:.1e}", substrate_lossless)
    run(
        "S7-factor-reverse",
        f"underlying_tolerance={ENERGY_TOL:.1e}; expected=FAIL",
        substrate_factor_reverse,
    )
    run("S8", f"tolerance={REGRESSION_TOL:.1e}", air_regression)
    return 0 if all(outcomes) else 1


def parse_complex(value):
    try:
        result = complex(value.lower().replace("i", "j"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "Use a real number or a complex number such as 11.5+0.02j."
        ) from exc
    if not np.isfinite(result):
        raise argparse.ArgumentTypeError("Permittivity must be finite.")
    return result


def spectrum(args):
    if args.n < 1:
        raise ValueError("--n must be positive.")
    if args.fmin_thz <= 0.0 or args.fmax_thz < args.fmin_thz:
        raise ValueError("Require 0 < fmin <= fmax.")
    if args.orders < 0:
        raise ValueError("--orders must be nonnegative.")
    if not np.isfinite(args.fmin_thz) or not np.isfinite(args.fmax_thz):
        raise ValueError("Frequency bounds must be finite.")
    n_sub = validate_n_sub(args.n_sub)

    if args.drude is not None:
        eps_inf, wp, gamma = args.drude
        if not all(np.isfinite(value) for value in args.drude):
            raise ValueError("Drude parameters must be finite.")
        if wp < 0.0 or gamma < 0.0:
            raise ValueError("Drude wp and gamma must be nonnegative.")

        def material(frequency):
            return complex(drude_eps(frequency, eps_inf, wp, gamma))
    else:
        def material(frequency):
            return args.eps

    print("# freq_THz R T A R0 T0")
    for frequency in np.linspace(args.fmin_thz, args.fmax_thz, args.n):
        result = solve(
            frequency,
            period_um=args.period_um,
            radius_um=args.radius_um,
            height_um=args.height_um,
            eps_c=material(frequency),
            orders=args.orders,
            rule=args.rule,
            nv_grid=args.nv_grid,
            n_sub=n_sub,
        )
        values = [frequency] + [
            result[key] for key in ("R", "T", "A", "R0", "T0")
        ]
        print(" ".join(f"{value:.16e}" for value in values))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    spec = commands.add_parser("spectrum", help="Compute a power spectrum.")
    spec.add_argument("--period-um", type=float, required=True)
    spec.add_argument("--radius-um", type=float, required=True)
    spec.add_argument("--height-um", type=float, required=True)
    material = spec.add_mutually_exclusive_group(required=True)
    material.add_argument("--eps", type=parse_complex)
    material.add_argument(
        "--drude", type=float, nargs=3,
        metavar=("EPS_INF", "WP", "GAMMA"),
    )
    spec.add_argument("--fmin-thz", type=float, default=20.0)
    spec.add_argument("--fmax-thz", type=float, default=40.0)
    spec.add_argument("--n", type=int, default=101)
    spec.add_argument("--orders", type=int, required=True, metavar="M")
    spec.add_argument("--rule", choices=("laurent", "nv"), default="nv")
    spec.add_argument("--nv-grid", type=int, default=DEFAULT_NV_GRID)
    spec.add_argument(
        "--n-sub", type=float, default=1.0,
        help="Positive real substrate index (default: 1.0, legacy air).",
    )

    commands.add_parser("selftest", help="Run fixed-tolerance checks.")
    args = parser.parse_args(argv)
    try:
        if args.command == "selftest":
            return selftest()
        return spectrum(args)
    except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
        print(f"rcwa2d: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
