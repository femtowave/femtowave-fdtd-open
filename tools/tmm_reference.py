"""Continuum transfer-matrix reference for planar, isotropic layers."""

import numpy as np


def transfer_matrix_method(d, n_eff_list, z_eff_list, freq,
                           incident_medium, substrate_medium,
                           angle=0, polarization='TE', plot=False, return_sparams=True):
    """Compute R, T, A and, by default, the complex amplitudes S11 and S21.

    Layer thicknesses d are in metres, frequencies are in Hz, and angle is
    in degrees in the incident medium. Each layer's n and Z and each exterior
    (n, Z) pair contain arrays with one value per frequency. Z is relative to
    vacuum impedance, so Z = 1/n in nonmagnetic media. The default polarization
    is TE (electric field perpendicular to the plane of incidence).

    The transmitted power factor Re(kz_sub)/Re(kz_inc) requires transparent
    exterior media. For TE it also includes the exterior permeability ratio.
    Polarization must be 'TE' or 'TM'. This reference requires
    abs(sin(angle)) * n_inc <= 1 at every frequency. The incident wave
    must have nonzero normal flux for the power normalization.
    Evanescent waves in layers or in the substrate are allowed.
    Invalid polarization, incidence, exterior indices, array lengths or
    negative layer thicknesses raise ValueError.
    With exp(-i omega t), a passive wave has Im(kz) >= 0.
    The interface formula uses finite, nonzero n and Z. Direct transfer
    matrices can overflow for sufficiently thick absorbing or evanescent layers.
    The plot argument is accepted for compatibility. Plotting belongs to callers.
    Set return_sparams=False to return just R, T and A.
    """
    # Preserve the vacuum speed (m/s) used by the maintainer's reference implementation.
    c = 3e8
    sin_angle = np.sin(np.deg2rad(angle))

    if polarization not in ('TE', 'TM'):
        raise ValueError("polarization must be 'TE' or 'TM'")
    if not len(d) == len(n_eff_list) == len(z_eff_list):
        raise ValueError("layer thickness, index, and impedance lists must have the same length")
    if np.any(np.asarray(d) < 0):
        raise ValueError("layer thicknesses must be non-negative")

    frequency_shape = (len(freq),)
    for name, layers in (('index', n_eff_list), ('impedance', z_eff_list)):
        if any(np.shape(layer) != frequency_shape for layer in layers):
            raise ValueError(f"each layer {name} array must have one value per frequency")
    for name, medium in (('incident', incident_medium), ('substrate', substrate_medium)):
        if len(medium) != 2:
            raise ValueError(f"{name} medium must contain an index and an impedance array")
        index, impedance = medium
        if np.shape(index) != frequency_shape or np.shape(impedance) != frequency_shape:
            raise ValueError(f"{name} index and impedance arrays must have one value per frequency")
        if np.any(np.imag(index) != 0):
            raise ValueError(f"{name} index must be real (transparent exterior media required)")
    if np.any(abs(sin_angle) * np.real(incident_medium[0]) > 1):
        raise ValueError("no propagating incident wave: abs(sin(angle)) * n_inc exceeds 1")

    # Store the power fractions and complex wave amplitudes in input frequency order.
    reflectance = np.empty(len(freq))
    transmittance = np.empty(len(freq))
    absorptance = np.empty(len(freq))
    s11 = np.empty(len(freq), dtype=complex)
    s21 = np.empty(len(freq), dtype=complex)

    for i, f in enumerate(freq):
        # Assemble n and relative Z from the incident side through the substrate.
        n = np.array([incident_medium[0][i], *(layer[i] for layer in n_eff_list),
                      substrate_medium[0][i]], dtype=complex)
        z = np.array([incident_medium[1][i], *(layer[i] for layer in z_eff_list),
                      substrate_medium[1][i]], dtype=complex)

        # The in-plane wavenumber is conserved across every interface.
        k0 = 2 * np.pi * f / c
        k_parallel = k0 * n[0].real * sin_angle
        kz = np.sqrt((k0 * n)**2 - k_parallel**2)
        # Pick decaying evanescent and passive waves, including on the square-root cut.
        kz = np.where(kz.imag < 0, -kz, kz)

        # n = sqrt(eps_r * mu_r) and Z = sqrt(mu_r / eps_r).
        mu = n * z
        eps = n / z

        # M maps forward/backward amplitudes in the substrate to the incident side.
        matrix = np.eye(2, dtype=complex)
        for left in range(len(d) + 1):
            right = left + 1
            if polarization == 'TM':
                # Corrected the original PhD code's TM branch. Continuity of
                # tangential E and H calls for kz/eps_r for the TM magnetic
                # amplitude, where the original used kz/mu_r.
                denominator = eps[left] * kz[right] + eps[right] * kz[left]
                r = (eps[right] * kz[left] - eps[left] * kz[right]) / denominator
                # Scale H by 1/sqrt(eps_r) to cancel the 1/eps_r in
                # the TM power carried by a magnetic field amplitude.
                t = 2 * eps[right] * kz[left] / denominator * np.sqrt(eps[left] / eps[right])
            else:
                # For TE electric amplitudes, the tangential field ratio is proportional to kz/mu_r.
                y_left = kz[left] / mu[left]
                y_right = kz[right] / mu[right]
                r = (y_left - y_right) / (y_left + y_right)
                t = 2 * y_left / (y_left + y_right)

            # The interface matrix maps amplitudes just right of the boundary to just left.
            interface = np.array([[1, r], [r, 1]]) / t
            matrix = matrix @ interface
            if left < len(d):
                # Forward travel is exp(+i kz d). Right-to-left transfer
                # therefore uses exp(-i kz d) on the forward component.
                phase = kz[right] * d[left]
                propagation = np.diag([np.exp(-1j * phase), np.exp(1j * phase)])
                matrix = matrix @ propagation

        # Unit incident amplitude and no wave incident from the substrate give S11 and S21.
        s11[i] = matrix[1, 0] / matrix[0, 0]
        s21[i] = 1 / matrix[0, 0]
        reflectance[i] = abs(s11[i])**2
        # For nonabsorbing exterior media, normalize transmitted power by
        # kz_sub.real/kz_inc.real. TE also needs mu_inc/mu_sub because
        # its unscaled electric field carries power proportional to kz/mu_r.
        flux_ratio = kz[-1].real / kz[0].real
        if polarization != 'TM':
            flux_ratio *= mu[0].real / mu[-1].real
        transmittance[i] = abs(s21[i])**2 * flux_ratio
        # Absorption is the remaining incident power after reflection and transmission.
        absorptance[i] = 1 - reflectance[i] - transmittance[i]

    if return_sparams:
        return reflectance, transmittance, absorptance, s11, s21
    return reflectance, transmittance, absorptance
