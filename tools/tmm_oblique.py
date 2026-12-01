#!/usr/bin/env python3
"""tmm_oblique.py -- reference for a layered stack at oblique incidence: complex r and t for s and p, R, T, Psi, Delta.

The flat-film reference of the grating example (#70, H1). Standard textbook formulas, written from scratch; the only
project code it calls is tools/check_material_json.py eps_of(), to read a material file.

Stack: ambient | layer 1 | ... | layer N | substrate, light from the ambient, in-plane wavevector k_par fixed.

Conventions (all stated, because ellipsometry signs differ between books):
  * time dependence e^{-i w t}; a passive material has Im(eps) > 0 (the project convention, docs/materials.md);
  * kz_j = sqrt(eps_j w^2/c^2 - k_par^2) with Im(kz) >= 0 (and Re(kz) >= 0 when Im(kz) = 0);
  * r_s, t_s: ratio of the y component of E (E perpendicular to the plane of incidence);
  * r_p: the Azzam-Bashara form, r_p = (n_j cos th_i - n_i cos th_j) / (n_j cos th_i + n_i cos th_j) at one interface,
    i.e. the ratio of the H amplitudes. At normal incidence r_p = -r_s;
  * rho = r_p / r_s = tan(Psi) e^{i Delta}, Psi in [0, 90] deg, Delta in [0, 360) deg. At normal incidence Delta = 180.
    With the n - ik convention (e^{+i w t}) used by many ellipsometers, Delta becomes 360 - Delta.
  * T is the power transmitted into the substrate, normalised to the incident power: s: Re(kz_sub)/kz_amb |t|^2;
    p: Re(kz_sub/eps_sub)/(kz_amb/eps_amb) |t|^2 (t as an H ratio).

Usage:
  tmm_oblique.py spectrum --deg THETA [--ambient M] [--layer D_NM M]... --substrate M --lmin NM --lmax NM [--n N]
                          [--absorption]
      M: a number (real or complex, e.g. 2.25 or 12.3+0.02j) or a materials/*.json file.
      Columns: lambda_nm theta_deg Rs Rp Ts Tp Psi_deg Delta_deg Re_rs Im_rs Re_rp Im_rp
      --absorption appends As Ap (A = 1 - R - T, with substrate dissipation counted in T).
  tmm_oblique.py selftest
      Checks against independent answers: Brewster angle, the normal-incidence slab of tools/analytic_tmm.py, a
      characteristic-matrix implementation for random absorbing stacks, energy conservation in lossless stacks,
      Psi / Delta of a bare substrate from the closed-form Fresnel ratio, and reverse cases that must fail.
Python: stack(eps_list, d_list_m, omega, k_par) -> dict of complex r_s, r_p, t_s, t_p and R_s, R_p, T_s, T_p.
        Pass include_absorption=True to also return A_s and A_p.
"""
import os, sys
import numpy as np

C0 = 299792458.0


def _kz(eps, k0, kp):
    kz = np.sqrt(eps * k0 * k0 - kp * kp + 0j)
    flip = (kz.imag < 0) | ((kz.imag == 0) & (kz.real < 0))
    return np.where(flip, -kz, kz)


def _reflection_recursion(kz, q, thicknesses):
    # r is the reflection seen from inside medium j looking toward the substrate.
    r = (q[-2] - q[-1]) / (q[-2] + q[-1]); t = 2 * q[-2] / (q[-2] + q[-1])
    for j in range(len(q) - 2, 0, -1):
        ph = np.exp(1j * kz[j] * thicknesses[j - 1])
        rij = (q[j - 1] - q[j]) / (q[j - 1] + q[j]); tij = 2 * q[j - 1] / (q[j - 1] + q[j])
        den = 1 + rij * r * ph * ph
        r, t = (rij + r * ph * ph) / den, tij * t * ph / den
    return r, t


def _critical_recursion(kz, q, factors, thicknesses):
    # Propagate the substrate's outgoing field pair (B, C) back to the entrance.
    # Scale each characteristic matrix by exp(i*kz*d) to keep thick passive layers bounded.
    B, C = np.ones_like(q[-1]), q[-1]
    scale = np.ones_like(B)
    for j in range(len(q) - 2, 0, -1):
        k = kz[j]
        d = thicknesses[j - 1]
        phase = 1j * k * d
        ph = np.exp(phase)
        diagonal = (1 + ph * ph) / 2
        # -i*ph*d*sinc(k*d), with sinc(x) = sin(x)/x. expm1 avoids cancellation
        # near zero and avoids ever forming the growing exponential.
        sine_over_k = np.full_like(k, -1j * d)
        np.divide(-0.5 * np.expm1(2 * phase), k, out=sine_over_k, where=k != 0)
        B, C = (diagonal * B + factors[j] * sine_over_k * C,
                k * q[j] * sine_over_k * B + diagonal * C)
        # Keep the field pair scaled at every step, carrying its scale into t.
        norm = np.maximum(np.abs(q[0] * B), np.abs(C))
        B, C = B / norm, C / norm
        scale *= ph / norm
    incident = q[0] * B + C
    return (q[0] * B - C) / incident, 2 * q[0] * scale / incident


def stack(eps_list, d_list_m, omega, k_par, *, include_absorption=False):
    """Return amplitudes and powers for an ambient, N finite layers and a semi-infinite substrate.

    Relative permittivities may be complex scalars or arrays over omega. The
    N layer thicknesses are in metres. With a lossless propagating ambient,
    the optional absorption is the power dissipated in the finite layers.
    """
    w = np.asarray(omega, dtype=float); k0 = w / C0; kp = np.asarray(k_par, dtype=float) + 0 * w
    eps = [np.asarray(e, dtype=complex) + 0 * w for e in eps_list]
    if len(d_list_m) != len(eps) - 2:
        raise ValueError("need one thickness per layer")
    kz = [_kz(e, k0, kp) for e in eps]
    near = False
    for k in kz[1:-1]:
        # Small normal wavevectors make the interface coefficients approach +/-1.
        near = near | (np.abs(k) <= 0.01 * np.maximum(np.abs(k0), np.abs(kp)))
    use_limit = np.any(near)
    if use_limit:
        near = np.broadcast_to(near, np.broadcast_shapes(*(k.shape for k in kz)))
    out = {}
    for pol in ("s", "p"):
        q = kz if pol == "s" else [k / e for k, e in zip(kz, eps)]   # s: kz; p: kz / eps
        if use_limit:
            kz_full = [np.broadcast_to(k, near.shape) for k in kz]
            q_full = [np.broadcast_to(y, near.shape) for y in q]
            factors = ([np.broadcast_to(e, near.shape)[near] for e in eps]
                       if pol == "p" else [1] * len(eps))
            r = np.empty(near.shape, dtype=complex)
            t = np.empty_like(r)
            r[near], t[near] = _critical_recursion(
                [k[near] for k in kz_full], [y[near] for y in q_full], factors, d_list_m)
            if not np.all(near):
                r[~near], t[~near] = _reflection_recursion(
                    [k[~near] for k in kz_full], [y[~near] for y in q_full], d_list_m)
            r, t = r[()], t[()]
        else:
            r, t = _reflection_recursion(kz, q, d_list_m)
        out["r_" + pol] = r; out["t_" + pol] = t
        out["R_" + pol] = np.abs(r) ** 2
        out["T_" + pol] = np.real(q[-1]) / np.real(q[0]) * np.abs(t) ** 2
        if include_absorption:
            out["A_" + pol] = 1.0 - out["R_" + pol] - out["T_" + pol]
    return out
# Note on the p sign: with q = kz/eps the interface formula (q_i - q_j)/(q_i + q_j) multiplied by n_i n_j is
# (n_j cos th_i - n_i cos th_j)/(n_j cos th_i + n_i cos th_j), the stated r_p (= -r_s at normal incidence). R, T and
# |rho| do not depend on this sign; Delta does (by 180 deg), and the selftest pins it with a closed-form Fresnel ratio.


def psi_delta(r_s, r_p):
    rho = r_p / r_s
    return np.degrees(np.arctan(np.abs(rho))), np.mod(np.degrees(np.angle(rho)), 360.0)


def _material(spec, lam_nm):
    try:
        return complex(spec) + 0 * np.asarray(lam_nm)
    except ValueError:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import json, check_material_json as cmj
        m = json.load(open(spec))
        return np.array([cmj.eps_of(m, l) for l in np.atleast_1d(lam_nm)])


def _char_matrix(eps_list, d_list_m, w, kp, pol):
    """Independent check: 2x2 characteristic (Abeles) matrices, scalar omega. For p the pair (H_y, E_x) is used, so the
    admittance is kz/eps and r is the H ratio, the stated r_p."""
    k0 = w / C0
    kz = [_kz(np.complex128(e), k0, kp) for e in eps_list]
    Y = kz if pol == "s" else [k / e for k, e in zip(kz, eps_list)]
    M = np.eye(2, dtype=complex)
    for j in range(1, len(eps_list) - 1):
        dl = kz[j] * d_list_m[j - 1]
        M = M @ np.array([[np.cos(dl), -1j * np.sin(dl) / Y[j]], [-1j * Y[j] * np.sin(dl), np.cos(dl)]])
    Y0, Ys = Y[0], Y[-1]
    B, Cc = M @ np.array([1.0, Ys])
    return (Y0 * B - Cc) / (Y0 * B + Cc)


def selftest():
    nbad = 0
    def chk(name, ok, detail):
        nonlocal nbad
        nbad += 0 if ok else 1
        print("  %s %-52s %s" % ("ok  " if ok else "FAIL", name, detail))
    lam = 600e-9; w = 2 * np.pi * C0 / lam; k0 = w / C0
    # 1. Brewster: r_p = 0 at tan(th) = n for a bare dielectric substrate
    n = 1.5; th = np.arctan(n)
    o = stack([1.0, n * n], [], w, k0 * np.sin(th))
    chk("Brewster angle of n = 1.5: |r_p|", abs(o["r_p"]) < 1e-14, "%.1e" % abs(o["r_p"]))
    # 2. normal incidence: Delta = 180, Psi = 45, r_s equals tools/analytic_tmm.py's slab
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from analytic_tmm import tmm_slab
    f = np.linspace(20e12, 40e12, 7); eps_f = 11.68 - (8.57e13) ** 2 / ((2 * np.pi * f) * (2 * np.pi * f + 1j * 1.888e13))
    o = stack([1.0, eps_f, 1.0], [2.4e-6], 2 * np.pi * f, 0.0)
    R0, T0, _ = tmm_slab(f, eps_f, 2.4e-6)
    e1 = max(np.max(np.abs(o["R_s"] - R0)), np.max(np.abs(o["T_s"] - T0)), np.max(np.abs(o["R_p"] - R0)))
    chk("normal incidence vs analytic_tmm.tmm_slab (Drude film)", e1 < 1e-12, "max |dR|,|dT| %.1e" % e1)
    ps, de = psi_delta(o["r_s"], o["r_p"])
    chk("normal incidence: Psi = 45, Delta = 180", np.allclose(ps, 45, atol=1e-9) and np.allclose(de, 180, atol=1e-9),
        "Psi %.6f Delta %.6f" % (ps[0], de[0]))
    # 3. random absorbing stacks against the characteristic-matrix implementation
    rng = np.random.default_rng(7); worst = 0.0
    for _ in range(200):
        nl = rng.integers(0, 5)
        epsl = [1.0] + [complex(rng.uniform(1, 16), rng.uniform(0, 3)) for _ in range(nl)] + [complex(rng.uniform(1, 20), rng.uniform(0, 5))]
        dl = list(rng.uniform(5e-9, 400e-9, nl)); thd = rng.uniform(0, 85); kp = k0 * np.sin(np.radians(thd))
        for pol in ("s", "p"):
            a = stack(epsl, dl, w, kp)["r_" + pol]; b = _char_matrix(epsl, dl, w, kp, pol)
            worst = max(worst, abs(a - b) / max(abs(b), 1e-300))
    chk("200 random absorbing stacks, s and p, vs Abeles matrices", worst < 1e-10, "max rel %.1e" % worst)
    # 4. lossless stacks: R + T = 1
    worst = 0.0
    for _ in range(100):
        nl = rng.integers(1, 6); epsl = [1.0] + list(rng.uniform(1, 12, nl)) + [rng.uniform(1, 12)]
        dl = list(rng.uniform(5e-9, 400e-9, nl)); kp = k0 * np.sin(np.radians(rng.uniform(0, 80)))
        o = stack(epsl, dl, w, kp)
        worst = max(worst, abs(o["R_s"] + o["T_s"] - 1), abs(o["R_p"] + o["T_p"] - 1))
    chk("100 lossless stacks: R + T = 1 (s and p)", worst < 1e-12, "max %.1e" % worst)
    # 5. bare absorbing substrate at 70 deg: rho from the closed-form Fresnel ratio
    N = np.sqrt(15.0 + 0.2j); thd = 70.0; c0 = np.cos(np.radians(thd)); s0 = np.sin(np.radians(thd))
    c1 = np.sqrt(1 - (s0 / N) ** 2)
    rs = (c0 - N * c1) / (c0 + N * c1); rp = (N * c0 - c1) / (N * c0 + c1)
    o = stack([1.0, N * N], [], w, k0 * s0)
    e5 = max(abs(o["r_s"] - rs), abs(o["r_p"] - rp))
    chk("bare substrate eps 15+0.2i at 70 deg vs Fresnel", e5 < 1e-13, "%.1e" % e5)
    ps, de = psi_delta(o["r_s"], o["r_p"]); ps0, de0 = psi_delta(rs, rp)
    chk("  its Psi / Delta", abs(ps - ps0) < 1e-10 and abs(de - de0) < 1e-10, "Psi %.4f Delta %.4f" % (ps, de))
    # 6. reverse cases: each must be caught by check 3 or 5
    def bites(fn):
        a = fn([1.0, 4 + 1j, 9 + 0.5j], [120e-9], w, k0 * np.sin(np.radians(50)))
        b = _char_matrix([1.0, 4 + 1j, 9 + 0.5j], [120e-9], w, k0 * np.sin(np.radians(50)), "p")
        return abs(a - b) / abs(b) > 1e-6
    def wrong_branch(e, d, w_, kp):   # growing branch in the substrate (a finite layer does not depend on the branch)
        global _kz
        good = _kz
        _kz = lambda eps_, k0_, kp_: -good(eps_, k0_, kp_) if np.all(np.asarray(eps_) == e[-1]) else good(eps_, k0_, kp_)
        try:
            return stack(e, d, w_, kp)["r_p"]
        finally:
            _kz = good
    def s_for_p(e, d, w_, kp): return stack(e, d, w_, kp)["r_s"]
    def no_flip(e, d, w_, kp): return -stack(e, d, w_, kp)["r_p"]
    for name, fn in (("reverse: growing branch of kz in the substrate", wrong_branch),
                     ("reverse: s answer used for p", s_for_p), ("reverse: p sign convention dropped", no_flip)):
        b = bites(fn); chk(name, b, "caught" if b else "NOT caught")
    print("tmm_oblique selftest %s (%d failures)" % ("passed" if nbad == 0 else "FAILED", nbad))
    return nbad == 0


def _opt(a, k, d=None):
    return a[a.index(k) + 1] if k in a else d


def main(a):
    if not a or a[0] in ("-h", "--help"):
        print(__doc__); return 0
    if a[0] == "selftest":
        return 0 if selftest() else 1
    if a[0] != "spectrum":
        print(__doc__); return 2
    lam = np.linspace(float(_opt(a, "--lmin")), float(_opt(a, "--lmax")), int(_opt(a, "--n", 101)))
    thd = float(_opt(a, "--deg", 0.0)); amb = _material(_opt(a, "--ambient", "1"), lam)
    layers = [(float(a[i + 1]), a[i + 2]) for i, x in enumerate(a) if x == "--layer"]
    eps = [amb] + [_material(m, lam) for _, m in layers] + [_material(_opt(a, "--substrate"), lam)]
    w = 2 * np.pi * C0 / (lam * 1e-9)
    kp = np.real(np.sqrt(amb)) * (w / C0) * np.sin(np.radians(thd))
    include_absorption = "--absorption" in a
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        o = stack(eps, [d * 1e-9 for d, _ in layers], w, kp, include_absorption=include_absorption)
    finite_power = np.isfinite([o[key] for key in ("R_s", "R_p", "T_s", "T_p")]).all(axis=0)
    if not np.all(finite_power):
        first = np.flatnonzero(~finite_power)[0]
        print("error: undefined reflected or transmitted power at wavelength %g nm" % lam[first], file=sys.stderr)
        return 1
    ps, de = psi_delta(o["r_s"], o["r_p"])
    print("# tmm_oblique  deg=%g  layers=%s  (e^{-iwt}, Im eps>0 = loss, r_p Azzam-Bashara, rho = r_p/r_s)" % (thd, layers))
    columns = "# lambda_nm theta_deg Rs Rp Ts Tp Psi_deg Delta_deg Re_rs Im_rs Re_rp Im_rp"
    print(columns + (" As Ap" if include_absorption else ""))
    for i in range(len(lam)):
        row = (lam[i], thd, o["R_s"][i], o["R_p"][i], o["T_s"][i], o["T_p"][i], ps[i], de[i],
               o["r_s"][i].real, o["r_s"][i].imag, o["r_p"][i].real, o["r_p"][i].imag)
        if include_absorption:
            row += (o["A_s"][i], o["A_p"][i])
        print(" ".join("%.10e" % v for v in row))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
