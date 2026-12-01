"""Permittivity of a material file and its derivatives with respect to the model parameters.

Rung 1 of the inverse-design verification ladder: closed-form d eps / d p for every model type the
solver reads, so that a dispersion gradient (M2) can be assembled as Re sum E_adj . (d eps / d p) E_fwd.

Models (the materials/*.json schema, docs/materials.md):
  drude          eps = eps_inf - wp^2 / (w^2 + i g w)                                   (project convention)
  pole_residue   E   = eps_inf + sum_k [ c_k / (j w - a_k) + conj(c_k) / (j w - conj(a_k)) ],   eps = conj(E)
                 for both values of "convention" ("project", "tidy3d"). Conjugating a_k and c_k only swaps the two
                 terms of a pair, so the field cannot change eps; this is the form of tools/mie.py, tools/tmm_gate.py
                 and the solver's pole reader (#69 review).
In the project convention a passive material has Im(eps) > 0.

Parameters are real. Their names, in the order of params() / with_params():
  drude          eps_inf, omega_p_rad_s, gamma_rad_s
  pole_residue   eps_inf, then per pole k: a{k}.re, a{k}.im, c{k}.re, c{k}.im
Units are those of the file (rad/s for frequencies, a and c).
"""
import copy
import numpy as np

from ._pole_residue import normalize_pole_residue


def _conj_pr(model, z):
    """conj(z) for a pole-residue sum, whatever the file's convention (see the module docstring)."""
    conv = model.get("convention", "tidy3d")
    if conv not in ("tidy3d", "project"):
        raise ValueError("unknown convention: %r" % conv)
    return np.conj(z)


def eps(model, omega, poles=None, convention="tidy3d"):
    """Evaluate eps at omega in rad/s (scalar or array), with nonnegative Im(eps) for passive media.

    Accept a Drude or CCPR material dictionary, an object with eps_inf, a and c,
    or explicit eps_inf and (a, c) pairs for CCPR.
    """
    w = np.asarray(omega, dtype=float)
    if isinstance(model, dict) and "poles" not in model and model.get("model") == "drude":
        if poles is not None:
            raise ValueError("poles: cannot be supplied with a Drude material dictionary")
        wp, g = model["omega_p_rad_s"], model["gamma_rad_s"]
        return model["eps_inf"] - wp * wp / (w * w + 1j * g * w)

    spec = normalize_pole_residue(model, poles, convention)
    e = np.full(w.shape, complex(spec["eps_inf"]))
    iw = 1j * w
    for p in spec["poles"]:
        a, c = complex(*p["a"]), complex(*p["c"])
        if spec["convention"] == "project":
            # Evaluate the two terms in the same order for both storage conventions.
            a, c = a.conjugate(), c.conjugate()
        e = e + c / (iw - a) + np.conj(c) / (iw - np.conj(a))
    return np.conj(e)


def param_names(model):
    kind = model.get("model")
    if kind == "drude":
        return ["eps_inf", "omega_p_rad_s", "gamma_rad_s"]
    if kind == "pole_residue":
        n = ["eps_inf"]
        for k in range(len(model["poles"])):
            n += ["a%d.re" % k, "a%d.im" % k, "c%d.re" % k, "c%d.im" % k]
        return n
    raise ValueError("unknown model: %r" % kind)


def params(model):
    """The real parameter vector, in param_names() order."""
    if model.get("model") == "drude":
        return np.array([model["eps_inf"], model["omega_p_rad_s"], model["gamma_rad_s"]], dtype=float)
    v = [model["eps_inf"]]
    for p in model["poles"]:
        v += [p["a"][0], p["a"][1], p["c"][0], p["c"][1]]
    return np.array(v, dtype=float)


def with_params(model, x):
    """A copy of model with the parameter vector x (param_names() order)."""
    x = [float(v) for v in x]
    m = copy.deepcopy(model)
    if len(x) != len(param_names(model)):
        raise ValueError("expected %d parameters, got %d" % (len(param_names(model)), len(x)))
    m["eps_inf"] = x[0]
    if m.get("model") == "drude":
        m["omega_p_rad_s"], m["gamma_rad_s"] = x[1], x[2]
    else:
        for k, p in enumerate(m["poles"]):
            p["a"] = [x[1 + 4 * k], x[2 + 4 * k]]; p["c"] = [x[3 + 4 * k], x[4 + 4 * k]]
    return m


def eps_grad(model, omega):
    """d eps / d p for every parameter: complex array of shape (n_params,) + omega.shape (project convention)."""
    w = np.asarray(omega, dtype=float)
    kind = model.get("model")
    one = np.ones(w.shape, dtype=complex)
    if kind == "drude":
        wp, g = model["omega_p_rad_s"], model["gamma_rad_s"]
        den = w * w + 1j * g * w
        return np.array([one, -2.0 * wp / den, wp * wp * 1j * w / den ** 2])
    if kind == "pole_residue":
        rows = [one]
        for p in model["poles"]:
            a = complex(*p["a"]); c = complex(*p["c"])
            u = 1.0 / (1j * w - a); v = 1.0 / (1j * w - np.conj(a))
            d_ar = c * u * u + np.conj(c) * v * v
            d_ai = 1j * c * u * u - 1j * np.conj(c) * v * v
            d_cr = u + v
            d_ci = 1j * u - 1j * v
            rows += [_conj_pr(model, d) for d in (d_ar, d_ai, d_cr, d_ci)]
        return np.array(rows)
    raise ValueError("unknown model: %r" % kind)
