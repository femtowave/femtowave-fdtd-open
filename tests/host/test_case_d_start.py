#!/usr/bin/env python3
"""Issue #180: case D judges exactly the requested single start.

Stub the expensive solver and optimizer, then execute the real driver. These
checks detect a second search and ensure local convergence cannot mask red.
Numerical correctness is checked separately by the registered GPU diagnostic.
"""
import contextlib
import io
from pathlib import Path
import runpy
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
from femtowave import adjoint as adj, optimize as opt


def check(start, endpoint, objective, expected_rc):
    calls = []
    def search(fun, x, bounds, budget, maximize):
        calls.append(list(x))
        return SimpleNamespace(x=np.array([endpoint]), J=objective,
                               pairs=1, status="converged")
    args = [str(ROOT / "examples/04_inverse_design/case_d.py")]
    with tempfile.TemporaryDirectory() as out:
        args += [out, str(ROOT)]
        if start is not None:
            args += ["--start", str(start)]
        capture = io.StringIO()
        old_hook = sys.excepthook
        try:
            with patch.object(sys, "argv", args), patch("os.access", return_value=True), \
                 patch.object(adj, "forward", return_value=SimpleNamespace(J=1.0, decay=0.0)), \
                 patch.object(opt, "lbfgsb", side_effect=search), contextlib.redirect_stdout(capture):
                try:
                    runpy.run_path(args[0], run_name="__main__")
                except SystemExit as exc:
                    assert exc.code == expected_rc, capture.getvalue()
                else:
                    raise AssertionError("driver did not exit")
        finally:
            sys.excepthook = old_hook
    assert len(calls) == 1, calls
    expected_start = start if start is not None else np.random.default_rng(20261108).uniform(1.0, 4.0, 3)[0]
    assert calls[0] == [expected_start], calls
    assert ("[OK]" if expected_rc == 0 else "[FAIL]") in capture.getvalue()


# Endpoint and reference from the issue and registered case-D driver.
check(4.0, 4.0, 3.222706630, 1)
check(None, 3.027087, 3.326053338, 0)
print("case D single-start checks passed")
