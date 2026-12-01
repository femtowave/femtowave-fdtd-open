#!/usr/bin/env python3
"""Exercise the real Example 4 driver with host stubs; no solver is launched.

Each fixture fixes the decay threshold at 1e-8 and checks the numerical verdict
independently of the diagnostic count. CASE_D_SCRIPT permits baseline replay.
"""
import contextlib
import io
import os
from pathlib import Path
import runpy
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
import femtowave.adjoint as adj  # noqa: E402
import femtowave.optimize as opt  # noqa: E402

SCRIPT = Path(os.environ.get("CASE_D_SCRIPT", ROOT / "examples/04_inverse_design/case_d.py"))
DECAY = 1e-8


class DecayDiagnostics(unittest.TestCase):
    def replay(self, vacuum, pairs, objective_ok=True):
        fw_values = iter([vacuum] + [f for f, _ in pairs])
        adj_values = iter([a for _, a in pairs])
        calls = []

        def forward(case, eps, tag):
            calls.append(tag)
            return SimpleNamespace(J=1.0, decay=next(fw_values))

        def adjoint(case, fw, eps, tag):
            calls.append(tag)
            return None

        def optimize(fun_grad, x0, bounds, max_pairs, maximize):
            rules = fun_grad.__globals__
            self.assertEqual(rules["DECAY"], DECAY)
            self.assertEqual((rules["TOL_S"], rules["TOL_J"], max_pairs), (0.02, 1e-3, 30))
            self.assertEqual((rules["NMAX_FWD"], rules["NMAX_ADJ"]), (12000, 6000))
            self.assertTrue(maximize)
            self.assertEqual(bounds, [(1.0, 4.0)])
            for _ in pairs:
                fun_grad(np.array([rules["S_STAR"]]))
            return SimpleNamespace(x=[rules["S_STAR"] if objective_ok else 1.0],
                                   J=rules["J_STAR"], pairs=len(pairs), status="fixture")

        output = io.StringIO()
        with tempfile.TemporaryDirectory() as out, contextlib.ExitStack() as stack:
            stack.enter_context(patch.object(sys, "argv", [str(SCRIPT), out, str(ROOT)]))
            stack.enter_context(patch.object(sys, "excepthook"))
            real_access = os.access
            binary = str(ROOT / "bin/femtowave_fp64")
            stack.enter_context(patch("os.access", side_effect=lambda p, m: True if p == binary else real_access(p, m)))
            stack.enter_context(patch.object(adj, "forward", side_effect=forward))
            stack.enter_context(patch.object(adj, "adjoint", side_effect=adjoint))
            stack.enter_context(patch.object(adj, "_decay", side_effect=lambda _: next(adj_values)))
            stack.enter_context(patch.object(adj, "gradient", return_value=(np.zeros(1),) * 3))
            stack.enter_context(patch.object(opt, "lbfgsb", side_effect=optimize))
            stack.enter_context(contextlib.redirect_stdout(output))
            with self.assertRaises(SystemExit) as stopped:
                runpy.run_path(str(SCRIPT), run_name="__main__")
        self.assertEqual(len(calls), 1 + 2 * len(pairs))
        failed = sum(not d <= DECAY for d in [vacuum] + [d for pair in pairs for d in pair])
        # All verdict assertions execute before inspecting the changed wording.
        self.assertEqual(stopped.exception.code, 2 if failed else (0 if objective_ok else 1))
        summary = output.getvalue().splitlines()[-1]
        print(summary)
        if failed:
            self.assertIn(f"[VOID] Example 4 quick setting: {failed} individual solves did not decay below 1e-08:", summary)
        else:
            self.assertTrue(summary.startswith("[OK]" if objective_ok else "[FAIL]"))
        return summary

    def test_decay_counts_and_verdicts(self):
        cases = [
            ("both fail", 0.0, [(2 * DECAY, 2 * DECAY)]),
            ("forward fails", 0.0, [(2 * DECAY, 0.0)]),
            ("adjoint fails", 0.0, [(0.0, 2 * DECAY)]),
            ("vacuum fails", 2 * DECAY, [(0.0, 0.0)]),
            ("vacuum and pair fail", 2 * DECAY, [(2 * DECAY, 2 * DECAY)]),
            ("baseline inventory", 0.0, [(2 * DECAY, 2 * DECAY)] * 26),
            ("NaN and inf fail", 0.0, [(float("nan"), float("inf"))]),
            ("equal threshold passes", DECAY, [(DECAY, DECAY)]),
            ("below threshold passes", 0.0, [(0.0, 0.0)]),
        ]
        for name, vacuum, pairs in cases:
            with self.subTest(name=name):
                summary = self.replay(vacuum, pairs)
                if name == "both fail":
                    self.assertIn("it1_fwd", summary)
                    self.assertIn("it1_adj", summary)
        with self.subTest(name="objective failure remains red"):
            self.replay(0.0, [(0.0, 0.0)], objective_ok=False)
        with self.subTest(name="decay VOID takes precedence over objective failure"):
            self.replay(0.0, [(2 * DECAY, 2 * DECAY)], objective_ok=False)


if __name__ == "__main__":
    unittest.main()
