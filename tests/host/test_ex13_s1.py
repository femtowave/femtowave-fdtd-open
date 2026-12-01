#!/usr/bin/env python3
"""Host-only S1 slab-reference tests; uses temporary synthetic waveguide files."""
import contextlib
import importlib.util
import io
import math
from pathlib import Path
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
GATE = ROOT / "tools" / "wg_gate.py"
JUDGE = ROOT / "examples" / "registered/13_si_waveguide" / "judge.py"


def load_judge():
    spec = importlib.util.spec_from_file_location("ex13_s1_judge", JUDGE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_fixture(path, judge, beta_true, planes=(50, 80, 180),
                  nan_plane=None):
    """Records: plane k rel_freq P ap.real ap.imag am.real am.imag."""
    lam = judge.S1_LAMBDA_UM / judge.S1_DX_UM
    k0 = 2 * math.pi / lam
    ch = math.cos(beta_true / 2)
    lines = [
        "# femtowave waveguide "
        f"lambda0_cells={lam:.17g} beta={beta_true:.17g} "
        f"cos_half={ch:.17g} ks=50 n_eff={beta_true / k0:.17g}",
        "inc 0 1 0",
    ]
    for k in planes:
        # measure() uses ap(k1)/ap(k2), hence the negative exponent.
        ap = complex(np.exp(-1j * beta_true * (k - 50)))
        if k == nan_plane:
            ap = complex(float("nan"), ap.imag)
        lines.append(
            f"plane {k} 0 {ch:.17g} "
            f"{ap.real:.17g} {ap.imag:.17g} 0 0"
        )
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def check_case(judge, directory, name, beta_true, expected, marker,
               **fixture_options):
    path = directory / (name + ".txt")
    write_fixture(path, judge, beta_true, **fixture_options)
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        rc = judge.judge_s1(str(GATE), str(path))
    report = output.getvalue()
    assert rc == expected, (
        f"{name}: expected exit {expected}, got {rc}\n{report}"
    )
    assert marker in report, (
        f"{name}: missing verdict {marker!r}\n{report}"
    )
    if name in ("T1", "T2"):
        assert "FAIL (required)" in report, report
    elif name == "T3":
        assert "PASS (invalidates S1)" in report, report


def main():
    judge = load_judge()
    neff, beta_ref = judge.slab_reference()
    count = 0

    with tempfile.TemporaryDirectory(prefix="ex13_s1_") as tmp:
        directory = Path(tmp)
        cases = [
            ("T1", beta_ref, 0, "PASS S1 relative beta error", {}),
            ("T2", 1.02 * beta_ref, 1, "FAIL S1 relative beta error", {}),
            ("T3", 1.05 * beta_ref, 2,
             "VOID S1: corrupted reference did not fail", {}),
            ("T4", beta_ref, 2, "VOID S1: non-finite ap(80)",
             {"nan_plane": 80}),
            ("T5", beta_ref, 2,
             "VOID S1: need registered source 50 and downstream planes 80,180",
             {"planes": (50, 80, 170)}),
        ]
        for name, beta, expected, marker, options in cases:
            check_case(
                judge, directory, name, beta, expected, marker, **options
            )
            count += 1

    # T6: independent dimensional TE0 dispersion residual.
    # kx and gamma are in inverse micrometres; both sides dimensionless.
    assert judge.S1_N_CLAD < neff < judge.S1_N_CORE
    k0_um = 2 * math.pi / judge.S1_LAMBDA_UM
    kx = k0_um * math.sqrt(judge.S1_N_CORE ** 2 - neff ** 2)
    gamma = k0_um * math.sqrt(neff ** 2 - judge.S1_N_CLAD ** 2)
    u = kx * judge.S1_HEIGHT_UM / 2
    assert 0 < u < math.pi / 2, f"T6: not fundamental TE0: u={u}"
    residual = abs(math.tan(u) - gamma / kx)
    assert residual <= 1e-12, f"T6: dispersion residual {residual:.17g}"
    count += 1

    print(f"ex13 S1 tests passed ({count})")


if __name__ == "__main__":
    main()
