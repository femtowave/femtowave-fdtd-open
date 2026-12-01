#!/usr/bin/env python3
"""O4 gate evaluator (pre-registered rulers; exit 0 PASS, 1 FAIL, 2 cannot judge). Band: 0 <= theta_vac <= THMAX (deg).
  o4gate.py dtmm FILE pol THMAX TOL z0,z1,eps [...] [--substrate EPS] [--spectrum] [--cross-polar]
      max(|R-Rd|, |T-Td|) vs the exact discrete-lattice TMM at the header's signed (kx, ky)
      EPS and layer eps are relative permittivities (e.g. 2.25 or 2.25+0.4j for loss).
      A semi-infinite substrate starts at the last layer's upper edge (z=0 for a bare substrate).
      With --spectrum, print the judged rows' reference omega, theta_vac_deg, R, T, A,
      where T is power entering the substrate and A = 1 - R - T.
      With --cross-polar, print the spectrum with two extra columns R_cross, T_cross
      (opposite lattice polarization powers divided by incident power).
  o4gate.py pair A B THMAX TOL                        max(|R_A-R_B|, |T_A-T_B|)
  o4gate.py cons A THMAX TOL                          max|R+T-1| (lossless)

Angles. The pbc-oblique scene keeps k_par fixed, so every row has its own vacuum angle, sin(theta) = k_par / omega
(column 4, theta_vac_deg; -1 = evanescent in vacuum). dtmm evaluates the reference at each row's own (omega, kx, ky),
i.e. at that row's angle, never at the nominal --deg. Rows are selected by their own column-4 angle; evanescent rows
(-1) are never judged. All modes refuse to judge (exit 2) a malformed angle column. dtmm also refuses a
polarisation mismatch or a judged row that is evanescent on the lattice."""
import sys, numpy as np


def rt(pol, layers, w, kp, dt, *, eps_sub=None, include_absorption=False):
    """Return lattice (R, T), or (R, T, A) on request, for incidence from vacuum.

    Frequencies, layer edges and wavevectors are in cell units. An explicit
    eps_sub extends from the rightmost layer edge to infinity, or from z=0
    for an empty layer list. The default right-hand medium is vacuum.
    """
    R, T = _rt_modes(pol, layers, _frequency_squared(w, dt), (2*np.sin(kp/2))**2, eps_sub)
    if include_absorption:
        return R, T, 1.0 - R - T
    return R, T


def _frequency_squared(w, dt):
    return (2/dt*np.sin(w*dt/2))**2


def _lattice_wavevector(kx, ky):
    # Removing each component's Yee half-cell phase leaves the signed curl symbols.
    return 2*np.sin(np.array([kx, ky])/2)


def rt_azimuth(pol, layers, w, kx, ky, dt, *, eps_sub=None):
    """Return (R, T, R_cross, T_cross) for one incident Yee lattice eigenpolarization.

    After removing the component staggering phases, the in-plane direction p
    is parallel to K = (2 sin(kx/2), 2 sin(ky/2)), and s is z_hat crossed with p.
    At normal incidence any orthogonal tangential pair can be used. Scalar
    eps(z) makes the two channels independent, so cross powers are exactly zero.
    The cross powers, like R and T, are fractions of the incident normal flux.
    See rt for layer units and the outgoing substrate boundary condition.
    """
    if pol not in ("s", "p"):
        raise ValueError("polarisation must be s or p")
    Kx, Ky = _lattice_wavevector(kx, ky)
    R, T = _rt_modes(pol, layers, _frequency_squared(w, dt), Kx**2 + Ky**2, eps_sub)
    return R, T, 0.0, 0.0


def _rt_modes(pol, layers, W2, K2, eps_sub):
    # The centered Yee curl splits into two transfer recurrences. The state
    # X[m] is E_s for s, or H_s for p. In p, tangential E is sampled at integers
    # and normal E at half-integers relative to this recurrence's index.
    layers = [(a, b, v.real if v.imag == 0 else v) for a, b, v in layers]
    if not layers and eps_sub is None:
        raise ValueError("need at least one layer or an explicit substrate")
    sub_edge = max((b for _, b, _ in layers), default=0)
    vacuum_out = eps_sub is None or eps_sub == 1

    def eps(y):
        e = eps_sub if not vacuum_out and y >= sub_edge else 1.0
        for (a, b, v) in layers:
            if a <= y < b: e = v
        return e
    lo = int(np.floor(min((a for a, _, _ in layers), default=0))) - 3
    first_sub_node = int(np.ceil(sub_edge))
    hi = first_sub_node + 3
    q = np.arccos((2 + K2 - W2)/2 + 0j)
    if q.imag < 0: q = np.conj(q)
    if vacuum_out:
        X = {hi: np.exp(1j*q*hi), hi+1: np.exp(1j*q*(hi+1))}
    else:
        q_sub = np.arccos((2 + K2 - eps_sub*W2)/2 + 0j)
        if q_sub.imag < 0:
            q_sub = -q_sub
        X = {hi: 1.0, hi+1: np.exp(1j*q_sub)}
    for m in range(hi, lo-1, -1):
        if pol == 's': X[m-1] = (2 - (eps(m)*W2 - K2))*X[m] - X[m+1]
        else: X[m-1] = X[m] - eps(m)*((X[m+1]-X[m])/eps(m+1) - (K2/eps(m+0.5) - W2)*X[m])
    M = np.array([[np.exp(1j*q*(lo-1)), np.exp(-1j*q*(lo-1))], [np.exp(1j*q*lo), np.exp(-1j*q*lo)]])
    incident, reflected = np.linalg.solve(M, [X[lo-1], X[lo]])
    R = abs(reflected/incident)**2
    if vacuum_out:
        T = 1/abs(incident)**2
    else:
        # The first substrate E sample absorbs power. Evaluate the current just
        # upstream of it, including all dissipation to its right in T. For p the
        # tangential E samples are at integers and the normal E samples are at
        # half-integers, so the first substrate E sample need not be tangential.
        m = first_sub_node - 1
        left = X[m] / incident
        if pol == 's':
            current = np.imag(np.conj(left) * (X[m+1] / incident))
        elif m + 0.5 >= sub_edge:
            current = np.imag(np.conj(left) * (left - X[m-1] / incident) / eps(m))
        else:
            current = np.imag(np.conj(left) * (X[m+1] / incident - left) / eps(m+1))
        T = current / np.sin(q.real)
    return R, T


def lattice_propagating(w, kp, dt):
    """True where the vacuum lattice wave with (omega, k_par) propagates along z (real Bloch wavenumber q)."""
    return _lattice_propagating(w, dt, (2*np.sin(kp/2))**2)


def _lattice_propagating(w, dt, K2):
    return np.abs((2 + K2 - _frequency_squared(w, dt))/2) < 1


def header(f):
    """The first line of a pbc-oblique file: kx, ky (per cell, solver frame), Courant number S, pol (None if absent)."""
    hdr = open(f).readline()
    k2 = 'ky=' if 'ky=' in hdr else 'kz='          # ky: z-propagation files; kz: files written before the z convention
    pol = hdr.split('pol=')[1].split()[0] if 'pol=' in hdr else None
    return float(hdr.split('kx=')[1].split()[0]), float(hdr.split(k2)[1].split()[0]), float(hdr.split('S=')[1].split()[0]), pol


def finite(d, sel, what):
    """omega and theta must be finite on every row (theta selects the band, so a NaN there would silently drop the
    row); the columns a gate reads (theta, R, T, R+T) must be finite on every row of the band. Rows outside the band
    are not read (evanescent rows carry theta = -1 and are never judged)."""
    if not np.all(np.isfinite(d[:, [0, 3]])): raise ValueError(f"non-finite omega or theta in {what}")
    if not np.all(np.isfinite(d[sel][:, 3:7])): raise ValueError(f"non-finite R, T or R+T in the band of {what}")


def load(f):
    d = np.loadtxt(f)                               # every '#' line (header, metadata, column names) is skipped
    kx, ky, dt, _ = header(f)
    return d, kx, ky, dt


def check_angles(d, kp, tol=1e-6):
    """Validate the physical angle or evanescent sentinel before selecting the judged rows."""
    w, theta = d[:, 0], d[:, 3]
    if not np.isfinite(kp) or not np.all(np.isfinite(w) & (w > 0)):
        raise ValueError("angle column requires finite k_par and finite positive omega")
    if not np.all(np.isfinite(theta)):
        raise ValueError("angle column contains a non-finite theta")
    sn = np.abs(kp) / w
    edge = np.abs(sn - 1) < tol
    sentinel = (theta == -1) & ((sn > 1) | edge)
    angle = ((theta >= 0) & (theta <= 90) & ((sn <= 1) | edge)
             & (np.abs(np.sin(np.radians(theta)) - sn) <= tol))
    bad = ~(sentinel | angle)
    if np.any(bad):
        i = np.flatnonzero(bad)[0]
        raise ValueError("angle column: expected a physical angle in [0, 90] deg or the -1 evanescent sentinel "
                         "(row %d: theta %.6f deg, k_par/omega %.8f)" % (i, theta[i], sn[i]))


def dtmm(f, pol, thmax, L, *, eps_sub=None, spectrum=False, cross_polar=False):
    d, kx, ky, dt = load(f)
    fpol = header(f)[3]
    if fpol is not None and fpol != pol: raise ValueError("file has pol=%s, asked to compare as %s" % (fpol, pol))
    check_angles(d, np.hypot(kx, ky))
    sel = (d[:, 3] >= 0) & (d[:, 3] <= thmax)        # the row's own angle; -1 (evanescent) is never selected
    finite(d, sel, f)
    if not sel.any(): raise ValueError("no row with 0 <= theta_vac <= %g" % thmax)
    w = d[sel, 0]
    Kx, Ky = _lattice_wavevector(kx, ky)
    if not _lattice_propagating(w, dt, Kx**2 + Ky**2).all():
        raise ValueError("a judged row is evanescent on the lattice (lower THMAX)")
    RT = np.array([rt_azimuth(pol, L, wi, kx, ky, dt, eps_sub=eps_sub) for wi in w])
    # np.max, not max(): Python's max(a, nan) returns a, so a NaN in the second term was dropped silently
    v = np.max([np.abs(d[sel, 4]-RT[:, 0]).max(), np.abs(d[sel, 5]-RT[:, 1]).max()])
    msg = f"max(|R-Rd|,|T-Td|) = {v:.3e} over {sel.sum()} freqs, theta {d[sel,3].min():.1f}-{d[sel,3].max():.1f}"
    if spectrum or cross_polar:
        R, T = RT[:, 0], RT[:, 1]
        columns = [w, d[sel, 3], R, T, 1.0 - R - T]
        if cross_polar:
            columns.extend((RT[:, 2], RT[:, 3]))
        return v, msg, np.column_stack(columns)
    return v, msg


def main(argv):
    reference = []
    spectrum_header = 'omega theta_vac_deg R T A'
    try:
        m = argv[1]
        if m == 'dtmm':
            f, pol, thmax, tol = argv[2], argv[3], float(argv[4]), float(argv[5])
            layers, eps_sub = argv[6:], None
            spectrum = '--spectrum' in layers
            if spectrum:
                layers.remove('--spectrum')
            cross_polar = '--cross-polar' in layers
            if cross_polar:
                layers.remove('--cross-polar')
                spectrum_header += ' R_cross T_cross'
            if '--substrate' in layers:
                i = layers.index('--substrate')
                eps_sub = complex(layers[i+1])
                del layers[i:i+2]
            L = []
            for layer in layers:
                lo, hi, eps = layer.split(',')
                L.append((float(lo), float(hi), complex(eps)))
            v, msg, *reference = dtmm(f, pol, thmax, L, eps_sub=eps_sub,
                                      spectrum=spectrum, cross_polar=cross_polar)
        elif m == 'pair':
            a, ax, ay, _ = load(argv[2])
            b, bx, by, _ = load(argv[3])
            thmax, tol = float(argv[4]), float(argv[5])
            # array_equal, not max|a-b| > 0: that comparison is False for NaN, so a NaN omega passed as "same grid"
            if a.shape != b.shape or not np.array_equal(a[:, 0], b[:, 0]): raise ValueError("frequency grids differ")
            check_angles(a, np.hypot(ax, ay))
            check_angles(b, np.hypot(bx, by))
            sel = (a[:, 3] >= 0) & (a[:, 3] <= thmax); finite(a, sel, argv[2]); finite(b, sel, argv[3])
            v = np.max([np.abs(a[:, 4]-b[:, 4])[sel].max(), np.abs(a[:, 5]-b[:, 5])[sel].max()])
            msg = f"max(|dR|,|dT|) = {v:.3e} over {sel.sum()} freqs"
        elif m == 'cons':
            a, ax, ay, _ = load(argv[2])
            thmax, tol = float(argv[3]), float(argv[4])
            check_angles(a, np.hypot(ax, ay))
            sel = (a[:, 3] >= 0) & (a[:, 3] <= thmax); finite(a, sel, argv[2])
            v = np.abs(a[:, 6]-1)[sel].max()
            msg = f"max|R+T-1| = {v:.3e} over {sel.sum()} freqs (R in {a[sel,4].min():.4f}..{a[sel,4].max():.4f})"
        else: raise ValueError("mode")
        if not np.isfinite(v) or (reference and not np.isfinite(reference[0]).all()):
            raise ValueError("non-finite")
    except Exception as e:
        print("CANNOT JUDGE:", e); return 2
    if reference:
        np.savetxt(sys.stdout, reference[0], fmt='%.17e', header=spectrum_header)
        msg = '# ' + msg
    print(msg, f" tol {tol:g}" + ("" if v <= tol else "  -> FAIL")); return 0 if v <= tol else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv))
