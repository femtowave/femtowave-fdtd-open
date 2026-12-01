"""Validate and normalize the three Python forms of a CCPR material."""

import math
from numbers import Complex, Real


MAX_POLES = 8  # Default FDTD_CQ_MAXP in the open-space and periodic material readers.
_REQUIRED = {"name", "model", "convention", "eps_inf", "poles"}
_OPTIONAL = {"note", "fit"}


def _real(value, field):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{field}: expected a finite real number")
    try:
        value = float(value)
    except OverflowError:
        raise ValueError(f"{field}: expected a finite real number") from None
    if not math.isfinite(value):
        raise ValueError(f"{field}: expected a finite real number")
    return value


def _parts(value, field, pair_type):
    if isinstance(value, pair_type) and len(value) == 2:
        return [_real(value[0], f"{field}[0]"), _real(value[1], f"{field}[1]")]
    raise ValueError(f"{field}: expected a [Re, Im] pair")


def _complex_parts(value, field):
    if isinstance(value, bool) or not isinstance(value, Complex):
        raise ValueError(f"{field}: expected a complex number")
    return [_real(value.real, f"{field}.real"), _real(value.imag, f"{field}.imag")]


def _explicit_parts(value, field):
    if isinstance(value, (list, tuple)):
        return _parts(value, field, (list, tuple))
    return _complex_parts(value, field)


def _json_pairs(model):
    missing = _REQUIRED - model.keys()
    if missing:
        raise ValueError(f"pole_residue: missing required key {min(missing)!r}")
    extra = model.keys() - _REQUIRED - _OPTIONAL
    if extra:
        raise ValueError(f"pole_residue: unexpected key {min(map(repr, extra))}")
    if not isinstance(model["name"], str) or not model["name"]:
        raise ValueError("name: expected a nonempty string")
    if not isinstance(model["model"], str) or model["model"] != "pole_residue":
        raise ValueError("model: expected 'pole_residue'")
    if "note" in model and not isinstance(model["note"], str):
        raise ValueError("note: expected a string")
    if "fit" in model and not isinstance(model["fit"], dict):
        raise ValueError("fit: expected an object")
    poles = model["poles"]
    if not isinstance(poles, list):
        raise ValueError("poles: expected a list")

    def pairs():
        for k, pole in enumerate(poles):
            if not isinstance(pole, dict) or pole.keys() != {"a", "c"}:
                raise ValueError(f"poles[{k}]: expected exactly the keys 'a' and 'c'")
            yield pole["a"], pole["c"]

    return len(poles), pairs()


def normalize_pole_residue(model_or_eps_inf, poles=None, convention="tidy3d"):
    """Return the validated inline fields, preserving the requested storage convention."""
    model = model_or_eps_inf
    object_input = False
    if isinstance(model, dict):
        if poles is not None:
            raise ValueError("poles: supplied separately and in the material dictionary")
        count, pairs = _json_pairs(model)
        eps_inf, convention = model["eps_inf"], model["convention"]

        def parts(value, field):
            return _parts(value, field, list)

    elif poles is None:
        try:
            eps_inf, a, c = model.eps_inf, model.a, model.c
        except AttributeError:
            raise ValueError("expected a material dictionary, an object with eps_inf, a and c, "
                             "or eps_inf with a poles list") from None
        try:
            count, count_c = len(a), len(c)
            pairs = zip(a, c)
        except TypeError:
            raise ValueError("a and c: expected arrays of complex numbers") from None
        if count != count_c:
            raise ValueError("a and c: expected arrays of equal length")
        parts = _complex_parts
        object_input = True
    else:
        eps_inf = model
        if not isinstance(poles, (list, tuple)):
            raise ValueError("poles: expected a list of (a, c) pairs")
        count, pairs = len(poles), poles
        parts = _explicit_parts

    if not isinstance(convention, str) or convention not in ("tidy3d", "project"):
        raise ValueError("convention: expected 'tidy3d' or 'project'")
    eps_inf = _real(eps_inf, "eps_inf")
    if not 1 <= count <= MAX_POLES:
        raise ValueError(f"poles: expected 1 to {MAX_POLES} poles, got {count}")

    normalized = []
    for k, pair in enumerate(pairs):
        field = f"poles[{k}]"
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError(f"{field}: expected an (a, c) pair")
        a, c = parts(pair[0], f"{field}.a"), parts(pair[1], f"{field}.c")
        if a[0] > 0:
            raise ValueError(f"{field}.a: Re(a) must be <= 0")
        if object_input and convention == "project":
            a[1], c[1] = -a[1], -c[1]
        normalized.append({"a": a, "c": c})
    return {"convention": convention, "eps_inf": eps_inf, "poles": normalized}
