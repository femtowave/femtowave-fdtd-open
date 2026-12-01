#!/usr/bin/env python3
"""Exercise Example 13's precision comparison with synthetic waveguide records."""
import cmath
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
JUDGE = "examples/registered/13_si_waveguide/judge.py"
GATE = "tools/wg_gate.py"
GATE_NAME = "Example 13 FP32/FP64 setup agreement"


def write_fixture(path, *, wavelength=77.5, grid="52x40x200", steps=18000,
                  courant=0.5, source=50, last_plane=90, last_amplitude=1.0):
    beta = 0.1
    neff = beta * wavelength / (2 * math.pi)
    ch = math.cos(beta / 2)
    ap = last_amplitude * cmath.exp(-1j * beta * (last_plane - 80))
    path.write_text(
        f"# femtowave waveguide lambda0_cells={wavelength} beta={beta} "
        f"n_eff={neff} cos_half={ch} ks={source} grid={grid} steps={steps} S={courant}\n"
        "inc 0 1 0\n"
        "plane 20 0 0 0 0 0 0\n"
        f"plane 80 0 {ch} 1 0 0 0\n"
        f"plane {last_plane} 0 {ch * last_amplitude ** 2} {ap.real} {ap.imag} 0 0\n",
        encoding="ascii",
    )


class PrecisionAgreement(unittest.TestCase):
    def test_check(self):
        # The 0.000075 FP32 amplitude change passes W5 (1e-4) while
        # its squared-amplitude difference exceeds E2 (1e-4).
        cases = (
            ("lambda0_cells", {}, {"wavelength": 90}, 2, "lambda0_cells mismatch"),
            ("grid", {}, {"grid": "56x40x220"}, 2, "grid mismatch"),
            ("monitor span", {}, {"last_plane": 100}, 2, "design-frequency monitor locations mismatch"),
            ("steps", {}, {"steps": 17999}, 2, "steps mismatch"),
            ("S", {}, {"courant": 0.45}, 2, "S mismatch"),
            ("ks", {}, {"source": 51}, 2, "ks mismatch"),
            ("matched", {}, {}, 0, "ok   E2"),
            ("matched above E2 limit", {"last_amplitude": 0.999925}, {}, 1, "FAIL E2"),
        )
        with tempfile.TemporaryDirectory() as tmp:
            fp32, fp64 = Path(tmp) / "fp32.dat", Path(tmp) / "fp64.dat"
            for name, options32, options64, expected, marker in cases:
                with self.subTest(case=name):
                    write_fixture(fp32, **options32)
                    write_fixture(fp64, **options64)
                    result = subprocess.run(
                        [sys.executable, JUDGE, "check", fp32, fp64, "--gate", GATE],
                        cwd=ROOT, capture_output=True, text=True,
                    )
                    output = result.stdout + result.stderr
                    self.assertEqual(re.findall(r"^  ok +W([1-5])\b", output, re.MULTILINE),
                                     list("12345") * 2, output)
                    self.assertEqual(result.returncode, expected, output)
                    verdict = next((line.strip() for line in output.splitlines() if marker in line), None)
                    self.assertIsNotNone(verdict, output)
                    if expected == 2:
                        self.assertNotIn("E2 |T32 - T64|", output)
                    print(f"{name}: exit {result.returncode}, {verdict}", flush=True)


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(PrecisionAgreement)
    passed = unittest.TextTestRunner().run(suite).wasSuccessful()
    print(f"[{'OK' if passed else 'FAIL'}] {GATE_NAME}", flush=True)
    sys.exit(0 if passed else 1)
