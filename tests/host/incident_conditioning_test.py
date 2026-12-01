#!/usr/bin/env python3
"""Host checks: known DFT, severe cancellation, malformed evidence."""
import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"tools"))
from incident_conditioning import measure, BUDGET


class ConditioningTest(unittest.TestCase):
    def test_known_impulse(self):
        # DFT of a single impulse at step 1: exp(-i*omega*dt).
        t = 0.25
        src = np.array([[4400, 2, np.cos(2*t), -np.sin(2*t), 1,
                         np.cos(2*t), -np.sin(2*t)]])
        rows = measure(src, np.array([[1, 1, 1], [2, 0, 0]]), t, 4)
        self.assertAlmostEqual(rows[0, 1], 1)
        self.assertAlmostEqual(rows[0, 3], 1)
        self.assertLess(rows[0, 7], BUDGET)
        corrupt = src.copy(); corrupt[0, 2] += 0.1
        self.assertGreater(measure(corrupt, np.array([[1, 1, 1]]), t, 4)[0, 7], BUDGET)

    def test_cancellation_and_bad_evidence(self):
        src = np.array([[4400, 1e-12, 1e-12, 0, 1e-24, 1, -1e-12]])
        pulse = np.array([[1, 1, 1], [2, -1, -1]])
        self.assertGreater(measure(src, pulse, 1, 4)[0, 4], BUDGET)
        for col, value in ((2, np.nan), (4, 0)):
            bad = src.copy(); bad[0, col] = value
            with self.assertRaises(ValueError):
                measure(bad, pulse, 1, 4)
        with self.assertRaises(ValueError):
            measure(src, pulse[1:], 1, 4)
        with self.assertRaises(ValueError):
            measure(src, pulse, 1, 2)


if __name__ == "__main__":
    unittest.main()
